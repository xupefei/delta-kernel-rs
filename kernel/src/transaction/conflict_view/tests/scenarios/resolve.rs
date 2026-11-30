//! Tests of [`ConflictedTransaction::resolve`] on the scenario tables of the conflict view.
//!
//! The checks are [`FileLevelChecks`], or a [`SetChecks`] that answers with the plans of the test.

use std::cell::Cell;
use std::sync::Arc;

use rstest::rstest;

use super::*;
use super::{CONFLICT_VERSION, Scenario, base_table, conflict_for, scenario_spec, stage_t};
use crate::KernelResult;
use crate::engine::sync::plan::{ScopedSyncPlanExecutor, SyncPlanExecutor};
use crate::plans::{Operation, Plan, PlanExecutor, PlanResult, RelationRef, ScopedPlanExecutor};
use crate::schema::{DataType, StructField, StructType};
use crate::transaction::declarative::test_utils::{
    assert_error_containing, declarative_append, stage_deleted_rows,
};
use crate::transaction::occ::{Conflict, ConflictKind, FileLevelChecks, OccCheck};
use crate::transaction::rebase::{
    CONFLICT_VIOLATIONS_SCHEMA, ConflictChecks, DV_MERGES_SCHEMA, DeleteDelete,
    MERGED_DOMAINS_SCHEMA, Rebase,
};

/// A set of answers for the `ConflictChecks` methods. A file-level method without an answer uses
/// [`FileLevelChecks`]. `merge_domains` without an answer merges no domain.
#[derive(Default)]
struct SetChecks {
    read_append: Option<PlanBuilder>,
    read_delete: Option<PlanBuilder>,
    violations: Option<PlanBuilder>,
    merges: Option<PlanBuilder>,
    domains: Option<PlanBuilder>,
    /// The number of calls of the three file-level methods.
    calls: Cell<usize>,
}

impl ConflictChecks for SetChecks {
    fn read_append(
        &self,
        view: &dyn ConflictView,
        ex: &dyn ScopedPlanExecutor,
    ) -> KernelResult<PlanBuilder> {
        self.calls.set(self.calls.get() + 1);
        match &self.read_append {
            Some(plan) => Ok(plan.clone()),
            None => FileLevelChecks.read_append(view, ex),
        }
    }

    fn read_delete(
        &self,
        view: &dyn ConflictView,
        ex: &dyn ScopedPlanExecutor,
    ) -> KernelResult<PlanBuilder> {
        self.calls.set(self.calls.get() + 1);
        match &self.read_delete {
            Some(plan) => Ok(plan.clone()),
            None => FileLevelChecks.read_delete(view, ex),
        }
    }

    fn delete_delete(
        &self,
        view: &dyn ConflictView,
        ex: &dyn ScopedPlanExecutor,
    ) -> KernelResult<DeleteDelete> {
        self.calls.set(self.calls.get() + 1);
        let violations = match &self.violations {
            Some(plan) => plan.clone(),
            None => FileLevelChecks.delete_delete(view, ex)?.violations,
        };
        Ok(DeleteDelete {
            violations,
            merges: self.merges.clone(),
        })
    }

    fn merge_domains(
        &self,
        _view: &dyn ConflictView,
        _ex: &dyn ScopedPlanExecutor,
    ) -> KernelResult<Option<PlanBuilder>> {
        Ok(self.domains.clone())
    }
}

/// A set of answers that finds no violation and merges nothing.
fn no_violations() -> KernelResult<SetChecks> {
    Ok(SetChecks {
        read_append: Some(PlanBuilder::values(
            CONFLICT_VIOLATIONS_SCHEMA.clone(),
            Vec::new(),
        )?),
        read_delete: Some(PlanBuilder::values(
            CONFLICT_VIOLATIONS_SCHEMA.clone(),
            Vec::new(),
        )?),
        violations: Some(PlanBuilder::values(
            CONFLICT_VIOLATIONS_SCHEMA.clone(),
            Vec::new(),
        )?),
        ..Default::default()
    })
}

/// A winner that blindly appends `path` at `version`.
fn blind_append_winner(version: Version, path: &str) -> (Version, Vec<Value>) {
    (
        version,
        vec![
            json!({"commitInfo": {"operation": "WRITE", "isBlindAppend": true}}),
            add_json(path, None, true),
        ],
    )
}

/// The rows of a violation plan: one `(version, file_id)` row for each entry.
fn violation_rows(rows: &[(i64, &str)]) -> KernelResult<PlanBuilder> {
    let rows = rows
        .iter()
        .map(|(version, file_id)| vec![Scalar::from(*version), Scalar::from(*file_id)])
        .collect();
    PlanBuilder::values(CONFLICT_VIOLATIONS_SCHEMA.clone(), rows)
}

/// The rows of a `DV_MERGES_SCHEMA` relation: one `(file_id, fail_on_overlap)` row for each entry.
fn merges_of(rows: &[(&str, bool)]) -> KernelResult<PlanBuilder> {
    let rows = rows
        .iter()
        .map(|(file_id, fail_on_overlap)| {
            vec![Scalar::from(*file_id), Scalar::Boolean(*fail_on_overlap)]
        })
        .collect();
    PlanBuilder::values(DV_MERGES_SCHEMA.clone(), rows)
}

/// Returns the conflict of a `Rebase::Failed`, or an error for another result.
fn failed(result: Result<Rebase>) -> Result<Conflict> {
    match result? {
        Rebase::Failed(conflict) => Ok(conflict),
        Rebase::Rebased(_) => Err(KernelError::generic("Expected a failed rebase").into()),
    }
}

/// Asserts that `result` is an `InvalidTransactionState` error whose message contains `message`.
fn assert_invalid_state(result: Result<Rebase>, message: &str) -> Result<()> {
    assert_error_containing(
        result,
        |error| {
            matches!(
                error,
                Error::Kernel(KernelError::InvalidTransactionState(_))
            )
        },
        message,
    )
}

/// Asserts that `result` is an `Unsupported` error whose message contains `message`.
fn assert_unsupported(result: Result<Rebase>, message: &str) -> Result<()> {
    assert_error_containing(
        result,
        |error| matches!(error, Error::Kernel(KernelError::Unsupported(_))),
        message,
    )
}

/// A scoped executor that runs every plan on `inner`, except the breach rows of `resolve`. It
/// replaces those rows with one row whose `file_id` is NULL, to reach the reader's NULL branch.
struct NullBreachScope {
    inner: ScopedSyncPlanExecutor,
}

impl PlanExecutor for NullBreachScope {
    fn execute_op(&self, op: Operation) -> KernelResult<PlanResult> {
        if let Operation::QueryPlan(plan) = &op
            && plan.schema.field("reason").is_some()
        {
            let schema = StructType::try_new(vec![
                StructField::not_null("reason", DataType::LONG),
                StructField::nullable("file_id", DataType::STRING),
            ])?;
            let row = vec![Scalar::from(2i64), Scalar::Null(DataType::STRING)];
            let null_row = PlanBuilder::values(Arc::new(schema), vec![row])?.build()?;
            return self.inner.execute_op(Operation::QueryPlan(null_row));
        }
        self.inner.execute_op(op)
    }
}

impl ScopedPlanExecutor for NullBreachScope {
    fn execute_and_retain(&self, name: &str, plan: Plan) -> KernelResult<RelationRef> {
        self.inner.execute_and_retain(name, plan)
    }
}

/// `f` has a conflict that no answer classifies, and `g` is merged without a conflict. The
/// unclassified `f` is the least breach, so the error names `f`.
#[test]
fn resolve_reports_the_least_contract_breach() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let conflicted = conflict_for(
        &url,
        &engine,
        &executor,
        &scenario_spec(Scenario::DeletesInTwoFiles)?,
    )?;
    let checks = SetChecks {
        merges: Some(merges_of(&[("g", true)])?),
        ..no_violations()?
    };

    assert_invalid_state(
        conflicted.resolve(&checks, &executor),
        "leaves the conflict of file 'f' neither a violation nor a merge",
    )
}

/// The breach reader rejects a breach row whose `file_id` is NULL.
#[test]
fn resolve_rejects_a_null_file_id_in_a_contract_breach() -> Result<()> {
    let engine = SyncEngine::new();
    let scope = NullBreachScope {
        inner: SyncPlanExecutor::default().get_scoped(),
    };
    let (url, _dir) = base_table(&engine, &scope.inner)?;
    let conflicted = conflict_for(
        &url,
        &engine,
        &scope.inner,
        &scenario_spec(Scenario::DeletesInTwoFiles)?,
    )?;

    assert_invalid_state(
        conflicted.resolve(&no_violations()?, &scope),
        "ConflictChecks::delete_delete returns a NULL file_id",
    )
}

#[rstest]
#[case::the_snapshot_version(2)]
#[case::an_unknown_version(99)]
fn resolve_rejects_a_violation_at_a_version_that_is_not_a_winner(
    #[case] version: i64,
) -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let conflicted = conflict_for(
        &url,
        &engine,
        &executor,
        &scenario_spec(Scenario::DeletesInTwoFiles)?,
    )?;
    let checks = SetChecks {
        read_append: Some(violation_rows(&[(version, "f")])?),
        ..no_violations()?
    };

    assert_invalid_state(
        conflicted.resolve(&checks, &executor),
        &format!(
            "ConflictChecks::read_append reports version {version}, which is not a winning commit"
        ),
    )
}

#[test]
fn resolve_reports_a_violation_before_a_contract_breach() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let conflicted = conflict_for(
        &url,
        &engine,
        &executor,
        &scenario_spec(Scenario::DeletesInTwoFiles)?,
    )?;
    // The read-append violation is at the conflict version. The empty `delete_delete` answer leaves
    // `f` out, which would be a contract breach.
    let checks = SetChecks {
        read_append: Some(violation_rows(&[(version_as_i64(CONFLICT_VERSION)?, "f")])?),
        ..no_violations()?
    };

    let conflict = failed(conflicted.resolve(&checks, &executor))?;

    assert_eq!(conflict.version(), CONFLICT_VERSION);
    assert_eq!(conflict.kind(), ConflictKind::Occ(OccCheck::ReadAppend));
    Ok(())
}

#[rstest]
#[case::left_out_of_both_lists(
    Scenario::DeletesInTwoFiles,
    &[],
    "ConflictChecks::delete_delete leaves the conflict of file 'f' neither a violation nor a merge"
)]
#[case::not_mergeable(
    Scenario::RestoresARow,
    &[("f", false)],
    "ConflictChecks::delete_delete merges file 'f', whose conflict is not mergeable"
)]
#[case::no_conflict(
    Scenario::DeletesInTwoFiles,
    &[("f", false), ("g", false)],
    "ConflictChecks::delete_delete merges file 'g', which has no conflict"
)]
#[case::merged_twice(
    Scenario::DeletesInTwoFiles,
    &[("f", false), ("f", true)],
    "ConflictChecks::delete_delete merges file 'f' more than once"
)]
fn resolve_rejects_an_answer_that_breaks_the_contract(
    #[case] scenario: Scenario,
    #[case] merged: &[(&str, bool)],
    #[case] message: &str,
) -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let conflicted = conflict_for(&url, &engine, &executor, &scenario_spec(scenario)?)?;
    let checks = SetChecks {
        merges: Some(merges_of(merged)?),
        ..no_violations()?
    };

    assert_invalid_state(conflicted.resolve(&checks, &executor), message)
}

/// The merges that a rebase refuses before the winner rules.
#[derive(Debug, Clone, Copy)]
enum RefusedMerge {
    DeletionVector,
    MergedDomain,
}

#[rstest]
#[case::deletion_vector(RefusedMerge::DeletionVector, "cannot merge a deletion vector")]
#[case::merged_domain(RefusedMerge::MergedDomain, "cannot merge a domain")]
fn resolve_stops_at_a_refused_merge(
    #[case] merge: RefusedMerge,
    #[case] message: &str,
) -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let conflicted = conflict_for(
        &url,
        &engine,
        &executor,
        &scenario_spec(Scenario::DeletesInTwoFiles)?,
    )?;
    let checks = match merge {
        RefusedMerge::DeletionVector => SetChecks {
            merges: Some(merges_of(&[("f", false)])?),
            ..no_violations()?
        },
        RefusedMerge::MergedDomain => SetChecks {
            domains: Some(PlanBuilder::values(
                MERGED_DOMAINS_SCHEMA.clone(),
                Vec::new(),
            )?),
            ..no_violations()?
        },
    };

    assert_unsupported(conflicted.resolve(&checks, &executor), message)
}

#[test]
fn resolve_returns_unsupported_for_a_clean_blind_append() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    // The base table ends at version 2, so the isolation level is set at version 3.
    write_isolation_level(&url, 3, Some("WriteSerializable"))?;
    let txn = stage_t(&url, &engine, &executor, false)?;
    write_winners(&url, &[blind_append_winner(4, "h")]);
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;

    assert_unsupported(
        conflicted.resolve(&FileLevelChecks, &executor),
        "A rebase of a transaction that passes every check is not supported",
    )
}

/// The guard applies to every check, not only to `FileLevelChecks`. This test uses a check that
/// reports no violation.
#[test]
fn resolve_guards_a_check_that_reports_nothing_for_a_rewrite_without_reads() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let mut txn = declarative_append(&url, &engine)?;
    txn.ack_row_tracking_preservation();
    txn.delete_rows_ref(stage_deleted_rows(&executor, "f", &[5, 7])?);
    write_winners(&url, &scenario_spec(Scenario::DeletesInTwoFiles)?.winners);
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;

    assert_invalid_state(
        conflicted.resolve(&no_violations()?, &executor),
        "must pass the files that it read",
    )
}
