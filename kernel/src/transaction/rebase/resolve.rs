//! Resolves a declarative conflict: runs the engine's checks, then returns T on the latest
//! snapshot.
//!
//! [`ConflictedTransaction::resolve`] runs the steps in order and stops at the first failure.

mod contract;

use self::contract::ensure_contract;
use crate::plans::{Operation, PlanBuilder, RelationRef, ScopedPlanExecutor};
use crate::schema::SchemaRef;
use crate::transaction::occ::{CheckOutcome, FileCheckPlans, check_winners, ensure_checkable};
use crate::transaction::rebase::{
    CONFLICT_VIOLATIONS_SCHEMA, ConflictChecks, DV_MERGES_SCHEMA, DeleteDelete, Rebase,
};
use crate::transaction::{ConflictedTransaction, Declarative, UpdateTable};
use crate::{KernelError, KernelResult, Result};

impl ConflictedTransaction<UpdateTable, Declarative> {
    /// Checks this transaction against the winning commits. It returns [`Rebase::Failed`] for the
    /// first failed check.
    ///
    /// Before step 1, `resolve` applies the guards of base conflict detection to T, for any
    /// `checks`. It also refuses any plan of `merge_domains`, even an empty one. Then it runs
    /// these steps in order, and stops at the first failed step:
    /// 1. Kernel's winner rules: protocol, metadata, domains, `txn` app IDs and row-tracking
    ///    backfill. A winner that breaks a rule returns [`Rebase::Failed`]. Then Kernel rejects a
    ///    manifest commit.
    /// 2. The three checks of `checks`. Kernel checks the schema of each plan before it runs it.
    ///    The least winner version fails first, then read-append, read-delete and delete-delete. A
    ///    violation returns [`Rebase::Failed`].
    /// 3. The contract of [`ConflictChecks::delete_delete`]. Each row of
    ///    `ConflictView::file_conflicts` must be a violation of the same version and file, or a
    ///    merge of its file. Each merged file must have a row of `file_conflicts`, be mergeable in
    ///    each of its rows, and appear once.
    ///
    /// When no step fails, `resolve` returns `KernelError::Unsupported`. It does not rebase T.
    ///
    /// # Errors
    ///
    /// An `Err` drops T. Nothing has landed, so the connector builds T again.
    ///
    /// - `KernelError::Unsupported` when the table uses SnapshotIsolation, or when T or a winner
    ///   writes a manifest commit. Kernel can't check T against the winners in these cases.
    /// - `KernelError::InvalidTransactionState` when T removes or rewrites files and has no read.
    ///   A read predicate, read files and a whole-table read all count as reads. Without a read,
    ///   a winner's change to a row that T would have read goes unseen.
    /// - The error of reading a winner's file changes, such as an unparseable partition value. The
    ///   file-level plans read the file changes of all winners together, so this error comes before
    ///   a file-level conflict of an earlier winner.
    /// - `KernelError::Unsupported` when a winner removes the `delta.rowTracking` domain.
    /// - `KernelError::Generic` when a winner writes `delta.rowTracking` without a readable
    ///   high-water mark.
    /// - `KernelError::Unsupported` when `merge_domains` returns a plan, or when `delete_delete`
    ///   merges a file that passes the contract of step 3.
    /// - `KernelError::InvalidTransactionState` when the answer of a check breaks the contract of
    ///   step 3, or names a version that is not a winner. Nothing is written.
    /// - A schema error when a plan of `checks` has a missing column, a column of another type, a
    ///   nullable column where the schema has a non-null one, or an extra column. The error names
    ///   the method. Nothing is written.
    /// - The error of `ex` when `ex` is not the scope of the conflict. The relations of the
    ///   conflict exist only in that scope.
    pub fn resolve(
        self,
        checks: &dyn ConflictChecks,
        ex: &dyn ScopedPlanExecutor,
    ) -> Result<Rebase> {
        ensure_checkable(&self)?;
        if checks.merge_domains(&self, ex)?.is_some() {
            return Err(KernelError::unsupported(
                "A rebase cannot merge a domain that T and a winner both set",
            )
            .into());
        }

        let outcome = check_winners(&self, ex, || {
            let read_append = checked_plan(
                "read_append",
                checks.read_append(&self, ex)?,
                &CONFLICT_VIOLATIONS_SCHEMA,
            )?;
            let read_delete = checked_plan(
                "read_delete",
                checks.read_delete(&self, ex)?,
                &CONFLICT_VIOLATIONS_SCHEMA,
            )?;
            let DeleteDelete { violations, merges } = checks.delete_delete(&self, ex)?;
            let violations =
                checked_plan("delete_delete", violations, &CONFLICT_VIOLATIONS_SCHEMA)?;
            let merges = match merges {
                Some(merges) => checked_plan("delete_delete", merges, &DV_MERGES_SCHEMA)?,
                None => PlanBuilder::values(DV_MERGES_SCHEMA.clone(), Vec::new())?,
            };
            // Each engine plan runs once. The checks below read its retained relation.
            let violations = ex.execute_and_retain("violations", violations.build()?)?;
            let plans = FileCheckPlans {
                read_append,
                read_delete,
                delete_delete: PlanBuilder::relation_source(violations.clone()),
            };
            Ok((plans, (violations, merges)))
        })?;
        let (violations, merges) = match outcome {
            CheckOutcome::Conflict(conflict) => return Ok(Rebase::Failed(conflict)),
            CheckOutcome::Clear(retained) => retained,
        };

        let merges = ex.execute_and_retain("merges", merges.build()?)?;
        ensure_contract(&self, ex, violations, merges.clone())?;
        // The contract runs first, so a breach is reported before a merge is refused.
        ensure_no_merges(merges, ex)?;
        Err(KernelError::unsupported(
            "A rebase of a transaction that passes every check is not supported",
        )
        .into())
    }
}

/// Returns `plan` when its schema is `expected`, the schema of the rows that `method` returns.
///
/// A column must exist with the expected type. A non-null column in `expected` must be non-null in
/// `plan`, and `plan` can't have extra columns.
fn checked_plan(
    method: &str,
    plan: PlanBuilder,
    expected: &SchemaRef,
) -> KernelResult<PlanBuilder> {
    let actual = plan.schema();
    for field in expected.fields() {
        let name = field.name();
        let Some(actual_field) = actual.field(name) else {
            return Err(KernelError::schema(format!(
                "ConflictChecks::{method} returns no column '{name}'"
            )));
        };
        if actual_field.data_type() != field.data_type() {
            return Err(KernelError::schema(format!(
                "ConflictChecks::{method} returns column '{name}' of type {}, expected {}",
                actual_field.data_type(),
                field.data_type()
            )));
        }
        if !field.is_nullable() && actual_field.is_nullable() {
            return Err(KernelError::schema(format!(
                "ConflictChecks::{method} returns column '{name}' as nullable, expected not null"
            )));
        }
    }
    if actual.fields().count() != expected.fields().count() {
        return Err(KernelError::schema(format!(
            "ConflictChecks::{method} returns an extra column"
        )));
    }
    Ok(plan)
}

/// Returns an error when `merges` has a row. A rebase can't apply a merge of a deletion vector.
fn ensure_no_merges(merges: RelationRef, ex: &dyn ScopedPlanExecutor) -> KernelResult<()> {
    let plan = PlanBuilder::relation_source(merges).build()?;
    for batch in ex.execute_op(Operation::QueryPlan(plan))?.into_data()? {
        if !batch?.is_empty() {
            return Err(KernelError::unsupported(
                "A rebase cannot merge a deletion vector. ConflictChecks::delete_delete returned \
                 a merge",
            ));
        }
    }
    Ok(())
}
