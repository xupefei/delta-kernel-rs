//! Resolves a declarative conflict: runs the engine's checks, then returns T on the latest
//! snapshot.
//!
//! [`ConflictedTransaction::resolve`] runs the steps in order and stops at the first failure.

mod contract;
mod domains;

use self::contract::ensure_contract;
use self::domains::{
    apply_merged_domains, ensure_merged_domains, exempt_domains, read_merged_domains,
};
use crate::expressions::{Expression, col, column_name};
use crate::plans::{PlanBuilder, RelationRef, ScopedPlanExecutor};
use crate::schema::SchemaRef;
use crate::transaction::conflict_view::ConflictView;
use crate::transaction::declarative::FILE_ID_NAME;
use crate::transaction::occ::{CheckOutcome, FileCheckPlans, check_winners, ensure_checkable};
use crate::transaction::rebase::{
    CONFLICT_VIOLATIONS_SCHEMA, ConflictChecks, DV_MERGES_SCHEMA, DeleteDelete, Rebase,
};
use crate::transaction::{ConflictedTransaction, Declarative, Transaction, UpdateTable};
use crate::{KernelError, KernelResult, Result};

impl ConflictedTransaction<UpdateTable, Declarative> {
    /// Checks this transaction against the winning commits, and returns it on the latest snapshot
    /// when no check fails.
    ///
    /// Before step 1, `resolve` applies the guards of base conflict detection to T, for any
    /// `checks`. Next, it refuses T when T provided a row-tracking high-water mark and a winner
    /// moved the mark. These checks run no plan. It runs [`ConflictChecks::merge_domains`] and
    /// checks its rows before step 1, because step 1 needs the merged domains. Then it runs these
    /// steps in order, and stops at the first failed step:
    /// 1. Kernel's winner rules: protocol, metadata, domains, `txn` app IDs and row-tracking
    ///    backfill. A domain that [`ConflictChecks::merge_domains`] merges does not break the
    ///    domain rule, because step 4 merges it. A winner that breaks a rule returns
    ///    [`Rebase::Failed`]. Then Kernel rejects a manifest commit.
    /// 2. The three checks of `checks`. Kernel checks the schema of each plan before it runs it.
    ///    The least winner version fails first, then read-append, read-delete and delete-delete. A
    ///    violation returns [`Rebase::Failed`]. Then Kernel checks the row-tracking marks of the
    ///    winners.
    /// 3. The contract of [`ConflictChecks::delete_delete`]. Each row of
    ///    [`ConflictView::file_conflicts`] must be a violation of the same version and file, or a
    ///    merge of its file. Each merged file must have a row of `file_conflicts`, be mergeable in
    ///    each of its rows, and appear once.
    /// 4. This transaction on the latest snapshot. It keeps its settings, its `txnId`, its commit
    ///    timestamp, its staged changes and its non-file changes, such as `txn` versions. Each
    ///    merged domain takes its merged configuration in place of T's. When it staged read files,
    ///    its read files are those of [`ConflictView::txn_read_files`]. Its deletion vector merges
    ///    are the merges of this call. It also keeps each earlier merge whose file this call does
    ///    not merge. A provided row-tracking high-water mark is kept only when the latest
    ///    snapshot's mark is not above the read snapshot's. Its column-default, CHECK-constraint
    ///    and generated-column acknowledgements are kept only when the latest snapshot has the same
    ///    metadata and protocol as its read snapshot. Otherwise, the connector acknowledges them
    ///    again.
    ///
    /// Commit the result with [`Transaction::commit_declarative`] and the same executor scope. If
    /// another winner commits first, that commit returns `Conflicted` again. The commit merges the
    /// rows of each staged row delete into the deletion vector of its file. The merge uses the
    /// `fail_on_overlap` of each merge row. A `fail_on_overlap` of true can still return
    /// `CommitFailure::Overlap` after `resolve` returns `Rebased`. The commit merges into the
    /// deletion vector that is current at commit time.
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
    /// - `KernelError::Unsupported` when T provided a row-tracking high-water mark and the latest
    ///   snapshot's mark is above the read snapshot's.
    /// - The error of building the latest snapshot, when the conflict kept one. `resolve` returns
    ///   it with the same kind.
    /// - `KernelError::Unsupported` when the latest snapshot has a writer version, a writer feature
    ///   or a column invariant that Kernel does not support.
    /// - `KernelError::InvalidProtocol` when the latest snapshot has CHECK constraints but does not
    ///   support the `checkConstraints` writer feature.
    /// - A schema error when a generated column of the latest snapshot has an expression that is
    ///   not a string.
    /// - `KernelError::Unsupported` when T changes the schema, the table properties or the
    ///   protocol. Kernel cannot apply those changes to another snapshot.
    /// - `KernelError::InvalidTransactionState` when the answer of a check breaks the contract of
    ///   step 3, or names a version that is not a winner. Nothing is written.
    /// - `KernelError::InvalidTransactionState` when `merge_domains` returns a NULL, or merges a
    ///   `delta.*` domain or a domain twice. It also applies when T and a winner do not both set a
    ///   merged domain, or when a winner removes it. Nothing is written.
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
        self.ensure_provided_mark_holds()?;
        let merged = read_merged_domains(&self, checks, ex)?;
        ensure_merged_domains(&self, &merged)?;
        let exempt = exempt_domains(&merged);

        let outcome = check_winners(&self, ex, &exempt, || {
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
            // An engine plan may declare a not-null `fail_on_overlap`. The projection gives the
            // merges of every call one schema, so a later call can union them.
            let merges = match merges {
                Some(merges) => checked_plan("delete_delete", merges, &DV_MERGES_SCHEMA)?.project(
                    Expression::struct_from([col!(FILE_ID_NAME), col!("fail_on_overlap")]),
                    DV_MERGES_SCHEMA.clone(),
                )?,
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

        let dv_merges = accumulate_merges(
            ex,
            merges,
            self.transaction.staged_data_changes.dv_merges.clone(),
        )?;
        let read_files = if self.txn().has_read_files() {
            Some(self.txn_read_files(ex)?)
        } else {
            None
        };
        let (mut state, mut staged) = self.rebase(read_files)?;
        apply_merged_domains(&mut state, merged)?;
        staged.dv_merges = Some(dv_merges);
        let rebased = Transaction::with_staging(state, staged);
        Ok(Rebase::Rebased(Box::new(rebased)))
    }
}

/// Returns the merges of this call: `merges`, and each merge of `earlier` whose file `merges` does
/// not merge. `earlier` holds the merges of an earlier call on the same transaction. Both have the
/// schema [`DV_MERGES_SCHEMA`].
///
/// Without `earlier`, the result is `merges` itself, so a first call retains its merges once.
fn accumulate_merges(
    ex: &dyn ScopedPlanExecutor,
    merges: RelationRef,
    earlier: Option<RelationRef>,
) -> KernelResult<RelationRef> {
    let Some(earlier) = earlier else {
        return Ok(merges);
    };
    let merges = PlanBuilder::relation_source(merges);
    let file_id = || column_name!(FILE_ID_NAME);
    let kept = PlanBuilder::relation_source(earlier).anti_join(
        merges.clone(),
        [file_id()],
        [file_id()],
    )?;
    let plan = PlanBuilder::union_all([merges, kept])?.build()?;
    ex.execute_and_retain("dv_merges", plan)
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
