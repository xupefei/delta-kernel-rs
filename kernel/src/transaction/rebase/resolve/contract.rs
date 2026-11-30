//! The contract of [`ConflictChecks::delete_delete`]: its answer decides each row of the file
//! conflicts, and merges only mergeable files, each once.

use std::sync::LazyLock;

use crate::action_reconciliation::plan::VERSION;
use crate::engine_data::{GetData, RowVisitor, TypedGetData as _};
use crate::expressions::{ColumnName, Expression, Predicate, col, column_name, lit};
use crate::plans::{Operation, PlanBuilder, RelationRef, ScopedPlanExecutor};
use crate::schema::{ColumnNamesAndTypes, DataType, SchemaRef, lazy_schema_ref};
use crate::transaction::conflict_view::ConflictView;
use crate::transaction::declarative::FILE_ID_NAME;
use crate::transaction::occ::visit_batches;
#[cfg(doc)]
use crate::transaction::rebase::ConflictChecks;
use crate::{KernelError, KernelResult};

const REASON: &str = "reason";

/// The rows of a contract breach: `reason` is the discriminant of a [`ContractBreach`], and
/// `file_id` is the file.
static BREACH_SCHEMA: LazyLock<SchemaRef> = lazy_schema_ref! {
    not_null (REASON): LONG,
    not_null (FILE_ID_NAME): STRING,
};

/// A way in which the answer of [`ConflictChecks::delete_delete`] breaks the contract.
///
/// The discriminant is the `reason` of a breach row, so the least reason is the first breach in
/// this order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContractBreach {
    /// A row of `file_conflicts` is neither a violation nor a merge.
    Unclassified = 0,
    /// A merged file has a row of `file_conflicts` that is not mergeable.
    NotMergeable = 1,
    /// A merged file has no row of `file_conflicts`.
    NoConflict = 2,
    /// A file is merged more than once.
    MergedTwice = 3,
}

impl ContractBreach {
    const ALL: [Self; 4] = [
        Self::Unclassified,
        Self::NotMergeable,
        Self::NoConflict,
        Self::MergedTwice,
    ];

    fn from_reason(reason: i64) -> KernelResult<Self> {
        Self::ALL
            .into_iter()
            .find(|breach| *breach as i64 == reason)
            .ok_or_else(|| KernelError::internal_error(format!("Unknown contract breach {reason}")))
    }

    fn message(self, file_id: &str) -> String {
        let breach = match self {
            Self::Unclassified => {
                format!("leaves the conflict of file '{file_id}' neither a violation nor a merge")
            }
            Self::NotMergeable => {
                format!("merges file '{file_id}', whose conflict is not mergeable")
            }
            Self::NoConflict => format!("merges file '{file_id}', which has no conflict"),
            Self::MergedTwice => format!("merges file '{file_id}' more than once"),
        };
        format!("ConflictChecks::delete_delete {breach}")
    }
}

/// Checks that the answer of `delete_delete` decides every row of `file_conflicts`, and merges
/// only mergeable files, each once.
///
/// It runs one plan that finds each breach. The least breach reason is reported.
pub(super) fn ensure_contract(
    view: &dyn ConflictView,
    ex: &dyn ScopedPlanExecutor,
    violations: RelationRef,
    merges: RelationRef,
) -> KernelResult<()> {
    let file_conflicts = PlanBuilder::relation_source(view.file_conflicts(ex)?);
    let violations = PlanBuilder::relation_source(violations);
    let merges = PlanBuilder::relation_source(merges);
    let file_id = || column_name!(FILE_ID_NAME);

    let unclassified = file_conflicts
        .clone()
        .anti_join(
            violations,
            [column_name!(VERSION), file_id()],
            [column_name!(VERSION), file_id()],
        )?
        .anti_join(merges.clone(), [file_id()], [file_id()])?;
    let not_mergeable = file_conflicts
        .clone()
        .filter(Predicate::distinct(col!("mergeable"), lit(true)))?
        .semi_join(merges.clone(), [file_id()], [file_id()])?;
    let no_conflict = merges
        .clone()
        .anti_join(file_conflicts, [file_id()], [file_id()])?;
    let merged_twice = merges
        .aggregate_by([file_id()], |aggs| aggs.count_star())?
        .filter(Predicate::gt(col!("count"), lit(1i64)))?;

    // The plan returns every breach row, and the driver keeps the least.
    let breaches = PlanBuilder::union_all([
        breach_rows(unclassified, ContractBreach::Unclassified)?,
        breach_rows(not_mergeable, ContractBreach::NotMergeable)?,
        breach_rows(no_conflict, ContractBreach::NoConflict)?,
        breach_rows(merged_twice, ContractBreach::MergedTwice)?,
    ])?
    .build()?;
    let rows = ex.execute_op(Operation::QueryPlan(breaches))?;
    let first = visit_batches::<BreachVisitor>(rows)?.0;
    if let Some((reason, file_id)) = first {
        let breach = ContractBreach::from_reason(reason)?;
        return Err(KernelError::invalid_transaction_state(
            breach.message(&file_id),
        ));
    }
    Ok(())
}

/// Projects `rows` to the breach rows of `breach`, with its file IDs.
fn breach_rows(rows: PlanBuilder, breach: ContractBreach) -> KernelResult<PlanBuilder> {
    rows.project(
        Expression::struct_from([lit(breach as i64), col!(FILE_ID_NAME)]),
        BREACH_SCHEMA.clone(),
    )
}

/// Keeps the least `(reason, file_id)` row of a contract breach.
#[derive(Default)]
struct BreachVisitor(Option<(i64, String)>);

impl RowVisitor for BreachVisitor {
    fn selected_column_names_and_types(&self) -> (&'static [ColumnName], &'static [DataType]) {
        static COLUMNS: LazyLock<ColumnNamesAndTypes> =
            LazyLock::new(|| BREACH_SCHEMA.leaves(None));
        COLUMNS.as_ref()
    }

    fn visit<'a>(&mut self, row_count: usize, getters: &[&'a dyn GetData<'a>]) -> KernelResult<()> {
        let [reason, file_id] = getters else {
            return Err(KernelError::internal_error(format!(
                "Unexpected breach getter count {}",
                getters.len()
            )));
        };
        for row in 0..row_count {
            let reason: i64 = reason.get(row, REASON)?;
            let file_id: Option<String> = file_id.get_opt(row, FILE_ID_NAME)?;
            let Some(file_id) = file_id else {
                return Err(KernelError::invalid_transaction_state(
                    "ConflictChecks::delete_delete returns a NULL file_id",
                ));
            };
            let breach = (reason, file_id);
            if self.0.as_ref().is_none_or(|least| breach < *least) {
                self.0 = Some(breach);
            }
        }
        Ok(())
    }
}
