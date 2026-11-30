//! Tests of [`ConflictedTransaction::resolve`] on the scenario tables of the conflict view.
//!
//! The checks are [`FileLevelChecks`], or a [`SetChecks`] that answers with the plans of the test.
//! The `row_level` module tests a row-level check.

use std::cell::Cell;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use rstest::rstest;

use super::*;
use super::{CONFLICT_VERSION, Scenario, base_table, conflict_for, scenario_spec, stage_t};
use crate::engine::DelegatingEngine;
use crate::engine::sync::plan::{ScopedSyncPlanExecutor, SyncPlanExecutor};
use crate::plans::{Operation, Plan, PlanExecutor, PlanResult, RelationRef, ScopedPlanExecutor};
use crate::schema::{DataType, StructField, StructType, schema_ref};
use crate::transaction::declarative::test_utils::{
    ConflictCommitter, assert_error_containing, assert_no_version_written, commit_actions,
    create_test_table, declarative_append, declarative_append_with, deleted_rows, stage_add,
    stage_deleted_rows, stage_new_dv, stage_scan_rows,
};
use crate::transaction::occ::{Conflict, ConflictKind, FileLevelChecks, OccCheck, WinnerRule};
use crate::transaction::rebase::{
    CONFLICT_VIOLATIONS_SCHEMA, ConflictChecks, DV_MERGES_SCHEMA, DeleteDelete,
    MERGED_DOMAINS_SCHEMA, Rebase,
};
use crate::transaction::{CommitFailure, CommitResult, FILE_ID_SCHEMA};
use crate::unit_test_utils::metadata_action;
use crate::{
    Engine, EngineData, FileDataReadResultIterator, FileMeta, FileSize, FilteredEngineData,
    JsonHandler, KernelResult, KernelResultIterator, PredicateRef, SchemaRef,
};

mod row_level;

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

/// Stages the read files `files`, and returns them as a relation of `executor`.
fn stage_read_files(
    executor: &dyn ScopedPlanExecutor,
    files: &[&str],
) -> KernelResult<RelationRef> {
    let rows = files.iter().map(|file| vec![Scalar::from(*file)]).collect();
    let plan = PlanBuilder::values(FILE_ID_SCHEMA.clone(), rows)?.build()?;
    executor.execute_and_retain("read_files", plan)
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
    merges_with_nullability(rows, false)
}

/// Like [`merges_of`]. When `not_null` is true, the plan declares `fail_on_overlap` as not null.
fn merges_with_nullability(rows: &[(&str, bool)], not_null: bool) -> KernelResult<PlanBuilder> {
    let schema = if not_null {
        schema_ref! {
            not_null "file_id": STRING,
            not_null "fail_on_overlap": BOOLEAN,
        }
    } else {
        DV_MERGES_SCHEMA.clone()
    };
    let rows = rows
        .iter()
        .map(|(file_id, fail_on_overlap)| {
            vec![Scalar::from(*file_id), Scalar::Boolean(*fail_on_overlap)]
        })
        .collect();
    PlanBuilder::values(schema, rows)
}

/// Returns the conflict of a `Rebase::Failed`, or an error for another result.
fn failed(result: Result<Rebase>) -> Result<Conflict> {
    match result? {
        Rebase::Failed(conflict) => Ok(conflict),
        Rebase::Rebased(_) => Err(KernelError::generic("Expected a failed rebase").into()),
    }
}

/// Returns the transaction of a `Rebase::Rebased`, or an error for another result.
fn rebased_txn(result: Result<Rebase>) -> Result<Transaction<UpdateTable, Declarative>> {
    match result? {
        Rebase::Rebased(transaction) => Ok(*transaction),
        Rebase::Failed(conflict) => Err(KernelError::generic(format!(
            "Expected a rebase, got a conflict at version {}",
            conflict.version()
        ))
        .into()),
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

#[test]
fn resolve_fails_the_read_append_of_a_file_level_conflict() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let conflicted = conflict_for(
        &url,
        &engine,
        &executor,
        &scenario_spec(Scenario::DeletesInTwoFiles)?,
    )?;

    let conflict = failed(conflicted.resolve(&FileLevelChecks, &executor))?;

    assert_eq!(conflict.version(), CONFLICT_VERSION);
    assert_eq!(conflict.operation(), Some("DELETE"));
    assert_eq!(conflict.kind(), ConflictKind::Occ(OccCheck::ReadAppend));
    Ok(())
}

#[test]
fn resolve_fails_a_metadata_winner_without_running_a_check() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let txn = stage_t(&url, &engine, &executor, false)?;
    let metadata = metadata_action("test-table", &schema_ref! { nullable "id": LONG }, 0);
    let metadata = serde_json::to_value(metadata).unwrap();
    write_winners(
        &url,
        &[(CONFLICT_VERSION, vec![commit_info(None), metadata])],
    );
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;
    let checks = SetChecks::default();

    let conflict = failed(conflicted.resolve(&checks, &executor))?;

    assert_eq!(
        conflict.kind(),
        ConflictKind::Winner(WinnerRule::MetadataChanged)
    );
    assert_eq!(checks.calls.get(), 0);
    Ok(())
}

/// The metadata winner fails T before Kernel reads the deletion vector of the next winner.
#[test]
fn resolve_reports_a_metadata_winner_before_an_unreadable_winner_file() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let txn = stage_t(&url, &engine, &executor, false)?;
    let metadata = metadata_action("test-table", &schema_ref! { nullable "id": LONG }, 0);
    let metadata = serde_json::to_value(metadata).unwrap();
    write_winners(
        &url,
        &[
            (CONFLICT_VERSION, vec![commit_info(None), metadata]),
            (CONFLICT_VERSION + 1, winner_with_unreadable_dv()?),
        ],
    );
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;

    let conflict = failed(conflicted.resolve(&FileLevelChecks, &executor))?;

    assert_eq!(conflict.version(), CONFLICT_VERSION);
    assert_eq!(
        conflict.kind(),
        ConflictKind::Winner(WinnerRule::MetadataChanged)
    );
    Ok(())
}

/// SnapshotIsolation is refused before Kernel reads the deletion vector of a winner.
#[test]
fn resolve_rejects_snapshot_isolation_before_an_unreadable_winner_file() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    // The base table ends at version 2, so the isolation level is set at version 3.
    write_isolation_level(&url, 3, Some("SnapshotIsolation"))?;
    let txn = stage_t(&url, &engine, &executor, false)?;
    write_winners(&url, &[(4, winner_with_unreadable_dv()?)]);
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;

    assert_unsupported(
        conflicted.resolve(&FileLevelChecks, &executor),
        "does not support the table isolation level SnapshotIsolation",
    )
}

/// A scoped executor that runs its plans on `inner` and records each plan, and the name of each
/// retained relation. Setup runs on `inner`. The conflict relations must live in the scope that
/// runs the checks.
struct RecordingScope {
    inner: ScopedSyncPlanExecutor,
    plans: Mutex<Vec<String>>,
    retained: Mutex<Vec<String>>,
}

impl RecordingScope {
    fn new(inner: ScopedSyncPlanExecutor) -> Self {
        Self {
            inner,
            plans: Mutex::new(Vec::new()),
            retained: Mutex::new(Vec::new()),
        }
    }

    /// Returns how many relations were retained with the name `name`.
    fn retains_of(&self, name: &str) -> usize {
        let retained = self
            .retained
            .lock()
            .expect("the retain log is not poisoned");
        retained.iter().filter(|retained| *retained == name).count()
    }

    /// Returns how many plans ran.
    fn plan_count(&self) -> usize {
        self.plans
            .lock()
            .expect("the plan log is not poisoned")
            .len()
    }

    /// Returns how many recorded plans hold `probe`.
    fn runs_of(&self, probe: &str) -> usize {
        let plans = self.plans.lock().expect("the plan log is not poisoned");
        plans.iter().filter(|plan| plan.contains(probe)).count()
    }

    fn record(&self, plan: &Plan) {
        let plan = format!("{plan:?}");
        self.plans
            .lock()
            .expect("the plan log is not poisoned")
            .push(plan);
    }
}

impl PlanExecutor for RecordingScope {
    fn execute_op(&self, op: Operation) -> KernelResult<PlanResult> {
        if let Operation::QueryPlan(plan) = &op {
            self.record(plan);
        }
        self.inner.execute_op(op)
    }
}

impl ScopedPlanExecutor for RecordingScope {
    fn execute_and_retain(&self, name: &str, plan: Plan) -> KernelResult<RelationRef> {
        self.record(&plan);
        self.retained
            .lock()
            .expect("the retain log is not poisoned")
            .push(name.to_string());
        self.inner.execute_and_retain(name, plan)
    }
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

/// Each engine plan runs once. Each check plan holds a probe row that a filter removes, so no
/// violation is found and the merges run.
#[test]
fn resolve_runs_each_engine_plan_once() -> Result<()> {
    const READ_APPEND_PROBE: &str = "read-append-probe";
    const READ_DELETE_PROBE: &str = "read-delete-probe";
    const VIOLATIONS_PROBE: &str = "violations-probe";
    const MERGES_PROBE: &str = "merges-probe";
    let engine = SyncEngine::new();
    let scope = RecordingScope::new(SyncPlanExecutor::default().get_scoped());
    let (url, _dir) = base_table(&engine, &scope.inner)?;
    let conflicted = conflict_for(
        &url,
        &engine,
        &scope.inner,
        &scenario_spec(Scenario::DeletesInTwoFiles)?,
    )?;
    let checks = SetChecks {
        read_append: Some(violation_rows(&[(3, READ_APPEND_PROBE)])?.filter(Predicate::FALSE)?),
        read_delete: Some(violation_rows(&[(3, READ_DELETE_PROBE)])?.filter(Predicate::FALSE)?),
        violations: Some(violation_rows(&[(3, VIOLATIONS_PROBE)])?.filter(Predicate::FALSE)?),
        merges: Some(merges_of(&[(MERGES_PROBE, true)])?),
        ..no_violations()?
    };

    assert_invalid_state(
        conflicted.resolve(&checks, &scope),
        "leaves the conflict of file 'f' neither a violation nor a merge",
    )?;
    assert_eq!(scope.runs_of(READ_APPEND_PROBE), 1);
    assert_eq!(scope.runs_of(READ_DELETE_PROBE), 1);
    assert_eq!(scope.runs_of(VIOLATIONS_PROBE), 1);
    assert_eq!(scope.runs_of(MERGES_PROBE), 1);
    Ok(())
}

/// A first `resolve` retains its merges once, and the rebased transaction keeps that relation.
#[test]
fn first_resolve_retains_its_merges_once() -> Result<()> {
    let engine = SyncEngine::new();
    let scope = RecordingScope::new(SyncPlanExecutor::default().get_scoped());
    let (url, _dir) = base_table(&engine, &scope.inner)?;
    let conflicted = conflict_for(
        &url,
        &engine,
        &scope.inner,
        &scenario_spec(Scenario::DeletesInTwoFiles)?,
    )?;
    let checks = SetChecks {
        merges: Some(merges_of(&[("f", true)])?),
        ..no_violations()?
    };

    rebased_txn(conflicted.resolve(&checks, &scope))?;

    assert_eq!(scope.retains_of("merges"), 1);
    assert_eq!(scope.retains_of("dv_merges"), 0);
    Ok(())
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

/// The least winner version fails first, then read-append, read-delete and delete-delete.
#[rstest]
#[case::least_version_first(&[(4, "g")], &[(3, "f")], &[], 3, OccCheck::ReadDelete)]
#[case::read_append_before_read_delete(&[(3, "f")], &[(3, "f")], &[], 3, OccCheck::ReadAppend)]
#[case::read_delete_before_delete_delete(&[], &[(3, "f")], &[(3, "f")], 3, OccCheck::ReadDelete)]
fn resolve_reports_the_first_violation_in_the_stack_order(
    #[case] read_append: &[(i64, &str)],
    #[case] read_delete: &[(i64, &str)],
    #[case] delete_delete: &[(i64, &str)],
    #[case] version: Version,
    #[case] check: OccCheck,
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
        read_append: Some(violation_rows(read_append)?),
        read_delete: Some(violation_rows(read_delete)?),
        violations: Some(violation_rows(delete_delete)?),
        ..Default::default()
    };

    let conflict = failed(conflicted.resolve(&checks, &executor))?;

    assert_eq!(conflict.version(), version);
    assert_eq!(conflict.kind(), ConflictKind::Occ(check));
    Ok(())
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

/// The ways in which a check returns a plan with another schema than the one of its method.
#[derive(Debug, Clone, Copy)]
enum BadSchema {
    MissingFileId,
    FileIdOfAnotherType,
    NullableFileId,
    ExtraColumn,
}

/// Returns the schema that `case` gives the rows of `read_append`.
fn bad_violations_schema(case: BadSchema) -> KernelResult<SchemaRef> {
    let version = StructField::not_null("version", DataType::LONG);
    let fields = match case {
        BadSchema::MissingFileId => vec![version],
        BadSchema::FileIdOfAnotherType => {
            vec![version, StructField::not_null("file_id", DataType::LONG)]
        }
        BadSchema::NullableFileId => {
            vec![version, StructField::nullable("file_id", DataType::STRING)]
        }
        BadSchema::ExtraColumn => vec![
            version,
            StructField::not_null("file_id", DataType::STRING),
            StructField::nullable("extra", DataType::STRING),
        ],
    };
    Ok(Arc::new(StructType::try_new(fields)?))
}

#[rstest]
#[case::missing_column(BadSchema::MissingFileId, "returns no column 'file_id'")]
#[case::column_of_another_type(BadSchema::FileIdOfAnotherType, "returns column 'file_id' of type")]
#[case::nullable_column(BadSchema::NullableFileId, "returns column 'file_id' as nullable")]
#[case::extra_column(BadSchema::ExtraColumn, "returns an extra column")]
fn resolve_checks_the_schema_of_a_read_append_plan(
    #[case] case: BadSchema,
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
    let checks = SetChecks {
        read_append: Some(PlanBuilder::values(
            bad_violations_schema(case)?,
            Vec::new(),
        )?),
        ..Default::default()
    };

    let result = conflicted.resolve(&checks, &executor);

    let message = format!("ConflictChecks::read_append {message}");
    assert_error_containing(
        result,
        |error| matches!(error, Error::Kernel(KernelError::Schema(_))),
        &message,
    )
}

#[test]
fn resolve_checks_the_schema_of_the_merges() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let conflicted = conflict_for(
        &url,
        &engine,
        &executor,
        &scenario_spec(Scenario::DeletesInTwoFiles)?,
    )?;
    let merge_schema = schema_ref! {
        not_null "file_id": STRING,
        nullable "fail_on_overlap": STRING,
    };
    let checks = SetChecks {
        merges: Some(PlanBuilder::values(merge_schema, Vec::new())?),
        ..no_violations()?
    };

    let result = conflicted.resolve(&checks, &executor);

    assert_error_containing(
        result,
        |error| matches!(error, Error::Kernel(KernelError::Schema(_))),
        "ConflictChecks::delete_delete returns column 'fail_on_overlap' of type",
    )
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
    let files_before = table_files(&url)?;

    assert_invalid_state(conflicted.resolve(&checks, &executor), message)?;
    assert_eq!(table_files(&url)?, files_before);
    Ok(())
}

/// Builds a `merge_domains` plan with one `(domain, configuration)` row for each entry.
fn domains_of(rows: &[(&str, &str)]) -> KernelResult<PlanBuilder> {
    let rows = rows
        .iter()
        .map(|(domain, configuration)| vec![Scalar::from(*domain), Scalar::from(*configuration)])
        .collect();
    PlanBuilder::values(MERGED_DOMAINS_SCHEMA.clone(), rows)
}

/// A winner that writes the domain `domain` with `configuration` at `version`.
fn winner_sets_domain(
    version: Version,
    domain: &str,
    configuration: &str,
) -> (Version, Vec<Value>) {
    (
        version,
        vec![
            commit_info(None),
            json!({"domainMetadata": {
                "domain": domain,
                "configuration": configuration,
                "removed": false
            }}),
        ],
    )
}

/// A winner that removes the domain `domain` at `version`.
fn winner_removes_domain(version: Version, domain: &str) -> (Version, Vec<Value>) {
    (
        version,
        vec![
            commit_info(None),
            json!({"domainMetadata": {
                "domain": domain,
                "configuration": "{}",
                "removed": true
            }}),
        ],
    )
}

/// Sets the fields that a merge of the deletion vector of `add` reads: `numRecords` in its stats,
/// `baseRowId` and `defaultRowCommitVersion`.
fn set_merge_fields(add: &mut Value) {
    add["stats"] = json!(json!({"numRecords": 10}).to_string());
    add["baseRowId"] = json!(0);
    add["defaultRowCommitVersion"] = json!(1);
}

/// Returns the `delta.rowTracking` domain action of a winner that sets the high-water mark to
/// `mark`.
fn row_tracking_mark(mark: i64) -> Value {
    json!({"domainMetadata": {
        "domain": "delta.rowTracking",
        "configuration": format!("{{\"rowIdHighWaterMark\":{mark}}}"),
        "removed": false,
    }})
}

/// Returns the row-tracking high-water mark of the latest snapshot of the table at `url`.
fn read_mark(url: &Url, engine: &SyncEngine) -> Result<i64> {
    let mark = Snapshot::builder_for(url.clone())
        .build(engine)?
        .reader()
        .get_row_tracking_high_water_mark(engine)?;
    Ok(mark.ok_or_else(|| KernelError::generic("The base table has no row-tracking mark"))?)
}

/// A DV-mode DELETE of `path`, like [`dv_delete_winner`]. Its add has the fields of
/// [`set_merge_fields`].
fn dv_delete_winner_with_num_records(
    path: &str,
    before: Option<&[u64]>,
    after: &[u64],
) -> Result<Vec<Value>> {
    let mut winner = dv_delete_winner(path, before, after, false)?;
    for action in &mut winner {
        if let Some(add) = action.get_mut("add") {
            set_merge_fields(add);
        }
    }
    Ok(winner)
}

/// Builds the conflict of T on [`Scenario::OverlapsTheDelete`]. The winner at version 3 has
/// `numRecords`.
fn overlap_conflict(
    url: &Url,
    engine: &SyncEngine,
    executor: &ScopedSyncPlanExecutor,
) -> Result<ConflictedTransaction<UpdateTable, Declarative>> {
    let mut spec = scenario_spec(Scenario::OverlapsTheDelete)?;
    spec.winners = vec![(
        3,
        dv_delete_winner_with_num_records("f", Some(&[2]), &[2, 5, 8])?,
    )];
    conflict_for(url, engine, executor, &spec)
}

/// `Scenario::OverlapsTheDelete` with `fail_on_overlap` false: the commit merges T's rows into
/// the deletion vector.
#[test]
fn merge_without_fail_on_overlap_merges_the_overlapping_row() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let conflicted = overlap_conflict(&url, &engine, &executor)?;
    let checks = SetChecks {
        merges: Some(merges_of(&[("f", false)])?),
        ..no_violations()?
    };
    let rebased = rebased_txn(conflicted.resolve(&checks, &executor))?;

    let committed = rebased
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();

    assert_eq!(committed.commit_version(), 4);
    assert_eq!(deleted_rows(&url, &engine, "f")?, vec![2, 5, 7, 8]);
    Ok(())
}

/// The rows of a `DV_MERGES_SCHEMA` relation with one merge of `file_id`, whose
/// `fail_on_overlap` is `fail_on_overlap`.
fn merge_of(file_id: &str, fail_on_overlap: Scalar) -> KernelResult<PlanBuilder> {
    PlanBuilder::values(
        DV_MERGES_SCHEMA.clone(),
        vec![vec![Scalar::from(file_id), fail_on_overlap]],
    )
}

/// `Scenario::OverlapsTheDelete` with `fail_on_overlap` true, or NULL, which means true. The commit
/// fails on the row that the winner deleted.
#[rstest]
#[case::true_value(Scalar::from(true))]
#[case::null_value(Scalar::null(DataType::BOOLEAN))]
fn merge_that_fails_on_overlap_fails_the_commit_on_the_overlap(
    #[case] fail_on_overlap: Scalar,
) -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let conflicted = overlap_conflict(&url, &engine, &executor)?;
    let checks = SetChecks {
        merges: Some(merge_of("f", fail_on_overlap)?),
        ..no_violations()?
    };
    let rebased = rebased_txn(conflicted.resolve(&checks, &executor))?;

    let CommitResult::Failed(failure) = rebased.commit_declarative(&engine, &executor)? else {
        return Err(KernelError::generic("Expected a failed commit").into());
    };

    assert_eq!(
        failure,
        CommitFailure::Overlap {
            file_id: "f".to_string()
        }
    );
    assert_no_version_written(&url, 4)
}

/// The second `resolve` keeps the `false` merge of the first one for `f`. The second answer does
/// not merge `f`, so the commit merges `f` with `false`. The two answers can declare
/// `fail_on_overlap` with different nullability, and the second `resolve` unions them.
#[rstest]
#[case::no_second_answer(false, None)]
#[case::not_null_first(true, Some(false))]
#[case::nullable_first(false, Some(true))]
fn second_resolve_keeps_the_earlier_merge_of_a_file_it_does_not_merge(
    #[case] first_not_null: bool,
    #[case] second_not_null: Option<bool>,
) -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let conflicted = overlap_conflict(&url, &engine, &executor)?;
    let first = SetChecks {
        merges: Some(merges_with_nullability(&[("f", false)], first_not_null)?),
        ..no_violations()?
    };
    let rebased = rebased_txn(conflicted.resolve(&first, &executor))?;
    // The winner at version 4 deletes row 0 of `g`, a file that T does not change.
    write_winners(&url, &[(4, dv_delete_winner("g", None, &[0], false)?)]);
    let conflicted = into_conflicted(rebased.commit_declarative(&engine, &executor)?)?;
    let second = match second_not_null {
        Some(not_null) => SetChecks {
            merges: Some(merges_with_nullability(&[], not_null)?),
            ..no_violations()?
        },
        None => no_violations()?,
    };

    let rebased = rebased_txn(conflicted.resolve(&second, &executor))?;

    let committed = rebased
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();
    assert_eq!(committed.commit_version(), 5);
    assert_eq!(deleted_rows(&url, &engine, "f")?, vec![2, 5, 7, 8]);
    Ok(())
}

/// The second `resolve` merges `f` with `fail_on_overlap` true, or NULL, which means true. The
/// merge replaces the `false` merge of the first one, so the commit fails on the overlap of row 5.
///
/// A NULL merge must not leave the `false` merge of the first call in the lookup. The lookup takes
/// the first non-NULL value of each file, so the `false` would win.
#[rstest]
#[case::true_value(Scalar::from(true))]
#[case::null_value(Scalar::null(DataType::BOOLEAN))]
fn second_resolve_replaces_the_earlier_merge_of_a_file_it_merges(
    #[case] fail_on_overlap: Scalar,
) -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let conflicted = overlap_conflict(&url, &engine, &executor)?;
    let first = SetChecks {
        merges: Some(merges_of(&[("f", false)])?),
        ..no_violations()?
    };
    let rebased = rebased_txn(conflicted.resolve(&first, &executor))?;
    // The winner at version 4 changes the deletion vector of `f`, so `f` conflicts with T.
    write_winners(
        &url,
        &[(
            4,
            dv_delete_winner_with_num_records("f", Some(&[2, 5, 8]), &[2, 5, 8, 9])?,
        )],
    );
    let conflicted = into_conflicted(rebased.commit_declarative(&engine, &executor)?)?;
    let second = SetChecks {
        merges: Some(merge_of("f", fail_on_overlap)?),
        ..no_violations()?
    };
    let rebased = rebased_txn(conflicted.resolve(&second, &executor))?;

    let CommitResult::Failed(failure) = rebased.commit_declarative(&engine, &executor)? else {
        return Err(KernelError::generic("Expected a failed commit").into());
    };

    assert_eq!(
        failure,
        CommitFailure::Overlap {
            file_id: "f".to_string()
        }
    );
    assert_no_version_written(&url, 5)
}

/// `merge_domains` gives the merged value of `d`, which T and the winner at version 3 both set.
/// The rebased transaction commits that value.
#[test]
fn merge_domains_commits_the_merged_value_of_a_domain_both_set() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let txn = stage_t(&url, &engine, &executor, false)?
        .with_domain_metadata("d".to_string(), "{\"t\":1}".to_string());
    write_winners(
        &url,
        &[winner_sets_domain(CONFLICT_VERSION, "d", "{\"w\":1}")],
    );
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;
    let checks = SetChecks {
        domains: Some(domains_of(&[("d", "{\"m\":1}")])?),
        ..no_violations()?
    };
    let rebased = rebased_txn(conflicted.resolve(&checks, &executor))?;

    let committed = rebased
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();

    assert_eq!(committed.commit_version(), 4);
    let snapshot = Snapshot::builder_for(url.clone()).build(&engine)?;
    assert_eq!(
        snapshot.reader().get_domain_metadata("d", &engine)?,
        Some("{\"m\":1}".to_string())
    );
    Ok(())
}

/// Without a merged value, a domain that T sets and a winner writes is a domain conflict. An empty
/// `merge_domains` plan merges nothing either, and a winner that removes the domain conflicts too.
#[rstest]
#[case::without_a_plan(None, false)]
#[case::with_an_empty_plan(Some(Vec::new()), false)]
#[case::winner_removes_the_domain(None, true)]
fn domain_set_by_t_and_a_winner_conflicts_without_a_merged_value(
    #[case] merged: Option<Vec<(&str, &str)>>,
    #[case] winner_removes: bool,
) -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let txn = stage_t(&url, &engine, &executor, false)?
        .with_domain_metadata("d".to_string(), "{\"t\":1}".to_string());
    let winner = if winner_removes {
        winner_removes_domain(CONFLICT_VERSION, "d")
    } else {
        winner_sets_domain(CONFLICT_VERSION, "d", "{\"w\":1}")
    };
    write_winners(&url, &[winner]);
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;
    let checks = match merged {
        Some(rows) => SetChecks {
            domains: Some(domains_of(&rows)?),
            ..no_violations()?
        },
        None => no_violations()?,
    };

    let conflict = failed(conflicted.resolve(&checks, &executor))?;

    assert_eq!(conflict.version(), CONFLICT_VERSION);
    assert_eq!(
        conflict.kind(),
        ConflictKind::Winner(WinnerRule::DomainConflict)
    );
    Ok(())
}

/// A domain that T removes can't be merged. The merge is a contract breach, and nothing is written.
#[test]
fn merge_of_a_domain_that_t_removes_is_a_contract_breach() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let txn =
        stage_t(&url, &engine, &executor, false)?.with_domain_metadata_removed("d".to_string());
    write_winners(
        &url,
        &[winner_sets_domain(CONFLICT_VERSION, "d", "{\"w\":1}")],
    );
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;
    let checks = SetChecks {
        domains: Some(domains_of(&[("d", "{\"m\":1}")])?),
        ..no_violations()?
    };

    assert_invalid_state(
        conflicted.resolve(&checks, &executor),
        "merges domain 'd', which T and a winner do not both set",
    )
}

/// The conflict of a T that sets `d` with the winner at version 3, which changes the metadata and
/// sets `d`.
fn metadata_and_domain_winner_conflict(
    url: &Url,
    engine: &SyncEngine,
    executor: &ScopedSyncPlanExecutor,
) -> Result<ConflictedTransaction<UpdateTable, Declarative>> {
    let txn = stage_t(url, engine, executor, false)?
        .with_domain_metadata("d".to_string(), "{\"t\":1}".to_string());
    let metadata = metadata_action("test-table", &schema_ref! { nullable "id": LONG }, 0);
    let metadata = serde_json::to_value(metadata).unwrap();
    write_winners(
        url,
        &[(
            CONFLICT_VERSION,
            vec![
                commit_info(None),
                metadata,
                json!({"domainMetadata": {"domain": "d", "configuration": "{}", "removed": false}}),
            ],
        )],
    );
    into_conflicted(txn.commit_declarative(engine, executor)?)
}

/// The winner rules run before a merge is applied. A metadata winner fails T, even though
/// `merge_domains` gives a merged value.
#[test]
fn merge_domains_does_not_hide_a_winner_rule_conflict() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let conflicted = metadata_and_domain_winner_conflict(&url, &engine, &executor)?;
    let checks = SetChecks {
        domains: Some(domains_of(&[("d", "{\"m\":1}")])?),
        ..no_violations()?
    };

    let conflict = failed(conflicted.resolve(&checks, &executor))?;

    assert_eq!(
        conflict.kind(),
        ConflictKind::Winner(WinnerRule::MetadataChanged)
    );
    Ok(())
}

/// `resolve` checks the merged domains before the winner rules. A merge of `delta.clustering` is a
/// contract breach, even when the winner also changes the metadata.
#[test]
fn resolve_checks_the_merged_domains_before_the_winner_rules() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let conflicted = metadata_and_domain_winner_conflict(&url, &engine, &executor)?;
    let checks = SetChecks {
        domains: Some(domains_of(&[("delta.clustering", "{}")])?),
        ..no_violations()?
    };

    assert_invalid_state(
        conflicted.resolve(&checks, &executor),
        "merges the system domain 'delta.clustering'",
    )
}

/// What a winner does to a domain.
#[derive(Clone, Copy)]
enum DomainWrite {
    Set,
    Remove,
}

/// Each case breaks the contract of `merge_domains`, and nothing is written. T sets `d`. From
/// version 3, one winner for each entry of `writes` sets or removes `winner_domain`. A winner
/// writes or removes `d` only in a case that merges `d`.
#[rstest]
#[case::system_domain(
    &[("delta.clustering", "{}")],
    "w",
    &[DomainWrite::Set],
    "merges the system domain 'delta.clustering'"
)]
#[case::twice(
    &[("d", "{\"m\":1}"), ("d", "{\"m\":2}")],
    "d",
    &[DomainWrite::Set],
    "merges domain 'd' more than once"
)]
#[case::domain_that_t_does_not_set(
    &[("x", "{}")],
    "w",
    &[DomainWrite::Set],
    "merges domain 'x', which T and a winner do not both set"
)]
#[case::domain_that_no_winner_writes(
    &[("d", "{\"m\":1}")],
    "w",
    &[DomainWrite::Set],
    "merges domain 'd', which T and a winner do not both set"
)]
#[case::domain_that_a_winner_removes(
    &[("d", "{\"m\":1}")],
    "d",
    &[DomainWrite::Remove],
    "merges domain 'd', which a winner removes"
)]
#[case::domain_that_a_later_winner_removes(
    &[("d", "{\"m\":1}")],
    "d",
    &[DomainWrite::Set, DomainWrite::Remove],
    "merges domain 'd', which a winner removes"
)]
#[case::domain_that_a_later_winner_sets_again(
    &[("d", "{\"m\":1}")],
    "d",
    &[DomainWrite::Remove, DomainWrite::Set],
    "merges domain 'd', which a winner removes"
)]
fn resolve_rejects_a_merged_domain_that_breaks_the_contract(
    #[case] rows: &[(&str, &str)],
    #[case] winner_domain: &str,
    #[case] writes: &[DomainWrite],
    #[case] message: &str,
) -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let txn = stage_t(&url, &engine, &executor, false)?
        .with_domain_metadata("d".to_string(), "{\"t\":1}".to_string());
    let winners: Vec<_> = (CONFLICT_VERSION..)
        .zip(writes)
        .map(|(version, write)| match write {
            DomainWrite::Set => winner_sets_domain(version, winner_domain, "{\"w\":1}"),
            DomainWrite::Remove => winner_removes_domain(version, winner_domain),
        })
        .collect();
    write_winners(&url, &winners);
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;
    let checks = SetChecks {
        domains: Some(domains_of(rows)?),
        ..no_violations()?
    };

    assert_invalid_state(conflicted.resolve(&checks, &executor), message)
}

/// A scoped executor that runs every plan on `inner`, except the `merge_domains` plan of `resolve`.
/// That plan's rows are replaced by `row`, which holds a NULL. The executor rejects a NULL in a
/// not-null column, so this reaches the NULL branch of the reader.
struct NullDomainScope {
    inner: ScopedSyncPlanExecutor,
    /// The `(domain, configuration)` row of the replaced plan.
    row: Vec<Scalar>,
}

impl PlanExecutor for NullDomainScope {
    fn execute_op(&self, op: Operation) -> KernelResult<PlanResult> {
        if let Operation::QueryPlan(plan) = &op
            && plan.schema.fields().count() == 2
            && plan.schema.field("domain").is_some()
            && plan.schema.field("configuration").is_some()
        {
            let schema = schema_ref! {
                nullable "domain": STRING,
                nullable "configuration": STRING,
            };
            let null_row = PlanBuilder::values(schema, vec![self.row.clone()])?.build()?;
            return self.inner.execute_op(Operation::QueryPlan(null_row));
        }
        self.inner.execute_op(op)
    }
}

impl ScopedPlanExecutor for NullDomainScope {
    fn execute_and_retain(&self, name: &str, plan: Plan) -> KernelResult<RelationRef> {
        self.inner.execute_and_retain(name, plan)
    }
}

/// `merge_domains` declares `domain` and `configuration` as not null, but its row has a NULL in
/// one of them. The error names the method.
#[rstest]
#[case::null_domain(vec![Scalar::Null(DataType::STRING), Scalar::from("{}")])]
#[case::null_configuration(vec![Scalar::from("d"), Scalar::Null(DataType::STRING)])]
fn resolve_rejects_a_null_in_a_merged_domain_row(#[case] row: Vec<Scalar>) -> Result<()> {
    let engine = SyncEngine::new();
    let scope = NullDomainScope {
        inner: SyncPlanExecutor::default().get_scoped(),
        row,
    };
    let (url, _dir) = base_table(&engine, &scope.inner)?;
    let conflicted = conflict_for(
        &url,
        &engine,
        &scope.inner,
        &scenario_spec(Scenario::DeletesInTwoFiles)?,
    )?;
    let checks = SetChecks {
        domains: Some(domains_of(&[("d", "{}")])?),
        ..no_violations()?
    };

    assert_invalid_state(
        conflicted.resolve(&checks, &scope),
        "ConflictChecks::merge_domains returns a NULL domain or configuration",
    )
}

#[test]
fn resolve_fails_a_restore_with_a_read_append_at_winner_one() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    // T restores row 2 of `f`, and reads `f`. Winner 1 deletes row 3 of `f`.
    let snapshot = Snapshot::builder_for(url.clone()).build(&engine)?;
    let mut txn = declarative_append(&url, &engine)?;
    txn.ack_row_tracking_preservation();
    txn.update_deletion_vectors_ref(
        stage_new_dv(&executor, "f", &inline_dv(&[])?)?,
        stage_scan_rows(&executor, &engine, &snapshot)?,
    );
    txn.reads(Reads {
        predicate: None,
        files: Some(stage_read_files(&executor, &["f"])?),
        whole_table: false,
        partition_value_options: MapToStructOptions::default(),
    });
    let winners = scenario_spec(Scenario::DeletesInTwoFiles)?.winners;
    // Winner 1 is the first winner of the scenario.
    write_winners(&url, &winners[..1]);
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;

    let conflict = failed(conflicted.resolve(&FileLevelChecks, &executor))?;

    assert_eq!(conflict.version(), CONFLICT_VERSION);
    assert_eq!(conflict.kind(), ConflictKind::Occ(OccCheck::ReadAppend));
    Ok(())
}

#[test]
fn resolve_fails_a_winner_that_removes_a_file_t_read() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let txn = stage_t(&url, &engine, &executor, false)?;
    write_winners(
        &url,
        &[(
            CONFLICT_VERSION,
            vec![
                json!({"commitInfo": {"operation": "DELETE"}}),
                remove_json("f", Some(&inline_dv(&[2])?), true),
            ],
        )],
    );
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;

    let conflict = failed(conflicted.resolve(&FileLevelChecks, &executor))?;

    assert_eq!(conflict.version(), CONFLICT_VERSION);
    assert_eq!(conflict.kind(), ConflictKind::Occ(OccCheck::ReadDelete));
    Ok(())
}

#[test]
fn resolve_rebases_past_a_blind_append_under_write_serializable() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    // The base table ends at version 2, so the isolation level is set at version 3.
    write_isolation_level(&url, 3, Some("WriteSerializable"))?;
    let txn = stage_t(&url, &engine, &executor, false)?;
    write_winners(&url, &[blind_append_winner(4, "h")]);
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;

    let rebased = rebased_txn(conflicted.resolve(&FileLevelChecks, &executor))?;

    let committed = rebased
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();
    assert_eq!(committed.commit_version(), 5);
    assert_eq!(deleted_rows(&url, &engine, "f")?, vec![2, 5, 7]);
    Ok(())
}

#[test]
fn rebased_attempt_that_lands_is_committed_once_on_retry() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    write_isolation_level(&url, 3, Some("WriteSerializable"))?;
    let committer = ConflictCommitter::new(false, false);
    let armed = committer.io_error_after_write.clone();
    let mut stale = declarative_append_with(&url, &engine, Box::new(committer))?;
    stale.ack_row_tracking_preservation();
    stale.delete_rows_ref(stage_deleted_rows(&executor, "f", &[5, 7])?);
    stale.reads(Reads {
        predicate: None,
        files: Some(stage_read_files(&executor, &["f"])?),
        whole_table: false,
        partition_value_options: MapToStructOptions::default(),
    });
    let txn_id = stale.state.txn_id.clone();
    write_winners(&url, &[blind_append_winner(4, "h")]);
    let conflicted = into_conflicted(stale.commit_declarative(&engine, &executor)?)?;
    let rebased = rebased_txn(conflicted.resolve(&FileLevelChecks, &executor))?;

    // The rebased attempt lands at version 5, and then reports an IO error.
    armed.store(true, Ordering::SeqCst);
    let CommitResult::Retryable(retryable) = rebased.commit_declarative(&engine, &executor)? else {
        return Err(KernelError::generic("Expected a retryable commit").into());
    };
    let committed = retryable
        .transaction
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();

    assert_eq!(committed.commit_version(), 5);
    assert_eq!(commit_actions(&url, 5, "commitInfo")?[0]["txnId"], txn_id);
    assert_eq!(deleted_rows(&url, &engine, "f")?, vec![2, 5, 7]);
    assert_no_version_written(&url, 6)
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

#[test]
fn resolve_in_another_scope_fails_with_the_executor_error() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let conflicted = conflict_for(
        &url,
        &engine,
        &executor,
        &scenario_spec(Scenario::DeletesInTwoFiles)?,
    )?;
    let other_scope = SyncPlanExecutor::default().get_scoped();

    let result = conflicted.resolve(&FileLevelChecks, &other_scope);

    assert_error_containing(
        result,
        |error| matches!(error, Error::Kernel(KernelError::Generic(_))),
        "unknown relation id",
    )
}

/// A provided row-tracking mark fails the rebase when a winner moves the table's mark. `resolve`
/// refuses it before it runs a plan.
#[test]
fn resolve_rejects_a_provided_mark_that_a_winner_moved() -> Result<()> {
    let engine = SyncEngine::new();
    let scope = RecordingScope::new(SyncPlanExecutor::default().get_scoped());
    let executor = &scope.inner;
    let (url, _dir) = base_table(&engine, executor)?;
    let txn = stage_t(&url, &engine, executor, false)?.with_row_tracking_high_water_mark(25)?;
    write_winners(
        &url,
        &[(
            CONFLICT_VERSION,
            vec![
                json!({"commitInfo": {"operation": "SET TBLPROPERTIES"}}),
                row_tracking_mark(30),
            ],
        )],
    );
    let conflicted = into_conflicted(txn.commit_declarative(&engine, executor)?)?;

    assert_unsupported(
        conflicted.resolve(&FileLevelChecks, &scope),
        "T provided the row-tracking high-water mark 25, but a winning commit moved the \
         mark to 30",
    )?;
    assert_eq!(scope.plan_count(), 0);
    Ok(())
}

/// A provided mark holds when a winner writes the read snapshot's mark again.
#[test]
fn resolve_keeps_a_provided_mark_when_a_winner_writes_the_same_mark() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let read_mark = read_mark(&url, &engine)?;
    let txn = stage_t(&url, &engine, &executor, false)?.with_row_tracking_high_water_mark(25)?;
    write_winners(
        &url,
        &[(
            CONFLICT_VERSION,
            vec![
                json!({"commitInfo": {"operation": "SET TBLPROPERTIES"}}),
                row_tracking_mark(read_mark),
            ],
        )],
    );
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;

    let rebased = rebased_txn(conflicted.resolve(&FileLevelChecks, &executor))?;

    assert_eq!(
        rebased.state.provided_row_tracking_high_water_mark,
        Some(25)
    );
    Ok(())
}

/// Winner 3 moves the mark. Winner 4 is a DV-mode DELETE with no domain, so it does not hide the
/// move.
#[test]
fn resolve_rejects_a_provided_mark_that_an_earlier_winner_moved() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let txn = stage_t(&url, &engine, &executor, false)?.with_row_tracking_high_water_mark(25)?;
    write_winners(
        &url,
        &[
            (
                CONFLICT_VERSION,
                vec![
                    json!({"commitInfo": {"operation": "SET TBLPROPERTIES"}}),
                    row_tracking_mark(30),
                ],
            ),
            (
                CONFLICT_VERSION + 1,
                dv_delete_winner("g", None, &[0], false)?,
            ),
        ],
    );
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;

    // No check fails, so `resolve` reaches the mark check after both winners.
    assert_unsupported(
        conflicted.resolve(&no_violations()?, &executor),
        "T provided the row-tracking high-water mark 25, but a winning commit moved the \
         mark to 30",
    )
}

/// The read snapshot's mark is 19. A winner moves it to 21, which is below the provided mark 24.
/// `resolve` still refuses T, because the mark moved above the read snapshot's mark.
#[test]
fn resolve_rejects_a_provided_mark_that_a_winner_moved_below_it() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let txn = stage_t(&url, &engine, &executor, false)?.with_row_tracking_high_water_mark(24)?;
    write_winners(
        &url,
        &[(
            CONFLICT_VERSION,
            vec![
                json!({"commitInfo": {"operation": "SET TBLPROPERTIES"}}),
                row_tracking_mark(21),
            ],
        )],
    );
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;

    assert_unsupported(
        conflicted.resolve(&FileLevelChecks, &executor),
        "T provided the row-tracking high-water mark 24, but a winning commit moved the \
         mark to 21",
    )
}

/// Fails the domain-metadata read of one commit file. Other reads pass through.
struct FailDomainReadOfCommit {
    inner: Arc<dyn JsonHandler>,
    /// The file name of the commit, such as `00000000000000000003.json`.
    file_name: String,
}

impl JsonHandler for FailDomainReadOfCommit {
    fn parse_json(
        &self,
        json_strings: Box<dyn EngineData>,
        output_schema: SchemaRef,
    ) -> KernelResult<Box<dyn EngineData>> {
        self.inner.parse_json(json_strings, output_schema)
    }

    fn read_json_files(
        &self,
        files: &[FileMeta],
        physical_schema: SchemaRef,
        predicate: Option<PredicateRef>,
    ) -> KernelResult<FileDataReadResultIterator> {
        let reads_commit = files
            .iter()
            .any(|file| file.location.path().ends_with(&self.file_name));
        if reads_commit && physical_schema.field("domainMetadata").is_some() {
            return Err(KernelError::IOError(std::io::Error::other(
                "injected domain read failure",
            )));
        }
        self.inner
            .read_json_files(files, physical_schema, predicate)
    }

    fn write_json_file(
        &self,
        path: &Url,
        data: Box<dyn KernelResultIterator<FilteredEngineData> + '_>,
        overwrite: bool,
    ) -> KernelResult<FileSize> {
        self.inner.write_json_file(path, data, overwrite)
    }
}

/// T provides a mark, and the commit reads the row-tracking domain of the winner. An IO error in
/// that read returns `Retryable`, not `Conflicted`.
#[test]
fn io_error_reading_the_row_tracking_mark_is_retryable() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let txn = stage_t(&url, &engine, &executor, false)?.with_row_tracking_high_water_mark(25)?;
    write_winners(
        &url,
        &[(
            CONFLICT_VERSION,
            vec![json!({"commitInfo": {"operation": "WRITE"}})],
        )],
    );
    let failing = DelegatingEngine::new(Arc::new(SyncEngine::new())).with_json_handler(Arc::new(
        FailDomainReadOfCommit {
            inner: engine.json_handler(),
            file_name: format!("{CONFLICT_VERSION:020}.json"),
        },
    ));

    assert!(matches!(
        txn.commit_declarative(&failing, &executor)?,
        CommitResult::Retryable(_)
    ));
    Ok(())
}

/// A provided row-tracking mark is carried to the rebased transaction when no winner moves it.
#[test]
fn rebased_transaction_carries_the_provided_mark_when_no_winner_moves_it() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let txn = stage_t(&url, &engine, &executor, false)?.with_row_tracking_high_water_mark(25)?;
    write_winners(
        &url,
        &[(
            CONFLICT_VERSION,
            vec![json!({"commitInfo": {"operation": "WRITE"}})],
        )],
    );
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;
    let rebased = rebased_txn(conflicted.resolve(&FileLevelChecks, &executor))?;
    assert_eq!(
        rebased.state.provided_row_tracking_high_water_mark,
        Some(25)
    );

    let committed = rebased
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();
    let domains = commit_actions(&url, committed.commit_version(), "domainMetadata")?;
    let row_tracking = domains
        .iter()
        .find(|action| action["domain"] == "delta.rowTracking")
        .ok_or_else(|| KernelError::generic("The commit has no delta.rowTracking domain"))?;
    let configuration: serde_json::Value =
        serde_json::from_str(row_tracking["configuration"].as_str().unwrap_or_default())
            .map_err(|error| KernelError::generic(error.to_string()))?;
    assert_eq!(configuration["rowIdHighWaterMark"], json!(25));
    Ok(())
}

/// The rebased transaction keeps the read files of T. A later winner that removes one of them
/// fails the next conflict.
#[test]
fn rebased_transaction_keeps_its_read_files_for_a_later_conflict() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    write_isolation_level(&url, 3, Some("WriteSerializable"))?;
    let txn = stage_t(&url, &engine, &executor, false)?;
    write_winners(&url, &[blind_append_winner(4, "h")]);
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;
    let rebased = rebased_txn(conflicted.resolve(&FileLevelChecks, &executor))?;

    let files = rebased
        .staged_data_changes
        .reads
        .as_ref()
        .and_then(|reads| reads.files.clone())
        .ok_or_else(|| KernelError::generic("The rebased transaction has no read files"))?;
    assert_eq!(file_ids(&executor, files)?, vec!["f".to_string()]);

    write_winners(
        &url,
        &[(
            5,
            vec![
                json!({"commitInfo": {"operation": "DELETE"}}),
                remove_json("f", None, true),
            ],
        )],
    );
    let conflicted = into_conflicted(rebased.commit_declarative(&engine, &executor)?)?;

    let conflict = failed(conflicted.resolve(&FileLevelChecks, &executor))?;

    assert_eq!(conflict.version(), 5);
    assert_eq!(conflict.kind(), ConflictKind::Occ(OccCheck::ReadDelete));
    Ok(())
}

/// The rebased transaction commits the domains and the `txn` version of T.
#[test]
fn rebased_transaction_commits_its_domain_and_txn_changes() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = create_test_table(&[("delta.enableRowTracking", "true")])?;
    // Version 1 sets the domain that T removes.
    write_winners(
        &url,
        &[(
            1,
            vec![
                json!({"commitInfo": {"operation": "SET TBLPROPERTIES"}}),
                json!({"domainMetadata": {"domain": "r", "configuration": "{}", "removed": false}}),
            ],
        )],
    );
    let mut txn = declarative_append(&url, &engine)?
        .with_domain_metadata("d".to_string(), "{}".to_string())
        .with_domain_metadata_removed("r".to_string())
        .with_transaction_id("app".to_string(), 7);
    txn.ack_row_tracking_preservation();
    write_winners(
        &url,
        &[(2, vec![json!({"commitInfo": {"operation": "WRITE"}})])],
    );
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;
    let rebased = rebased_txn(conflicted.resolve(&FileLevelChecks, &executor))?;

    let committed = rebased
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();

    assert_eq!(committed.commit_version(), 3);
    let domains = commit_actions(&url, 3, "domainMetadata")?;
    let removed = domains
        .iter()
        .find(|action| action["domain"] == "r")
        .ok_or_else(|| KernelError::generic("The commit has no removal of domain r"))?;
    assert_eq!(removed["removed"], json!(true));
    let added = domains
        .iter()
        .find(|action| action["domain"] == "d")
        .ok_or_else(|| KernelError::generic("The commit has no domain d"))?;
    assert_eq!(added["removed"], json!(false));
    let txns = commit_actions(&url, 3, "txn")?;
    assert_eq!(txns.len(), 1);
    assert_eq!(txns[0]["appId"], json!("app"));
    assert_eq!(txns[0]["version"], json!(7));
    Ok(())
}

/// The `ConflictChecks` method whose plan has the wrong schema.
#[derive(Debug, Clone, Copy)]
enum CheckedMethod {
    ReadAppend,
    ReadDelete,
    DeleteDelete,
}

#[rstest]
#[case::read_append(CheckedMethod::ReadAppend, "read_append")]
#[case::read_delete(CheckedMethod::ReadDelete, "read_delete")]
#[case::delete_delete(CheckedMethod::DeleteDelete, "delete_delete")]
fn resolve_checks_the_schema_of_each_method(
    #[case] method: CheckedMethod,
    #[case] name: &str,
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
    let plan = PlanBuilder::values(bad_violations_schema(BadSchema::MissingFileId)?, Vec::new())?;
    let checks = match method {
        CheckedMethod::ReadAppend => SetChecks {
            read_append: Some(plan),
            ..Default::default()
        },
        CheckedMethod::ReadDelete => SetChecks {
            read_delete: Some(plan),
            ..Default::default()
        },
        CheckedMethod::DeleteDelete => SetChecks {
            violations: Some(plan),
            ..Default::default()
        },
    };

    let result = conflicted.resolve(&checks, &executor);

    let expected = format!("ConflictChecks::{name} returns no column 'file_id'");
    assert!(matches!(
        &result,
        Err(Error::Kernel(KernelError::Schema(message))) if *message == expected
    ));
    Ok(())
}

#[test]
fn resolve_fails_a_winner_that_removes_the_row_tracking_domain() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let txn = stage_t(&url, &engine, &executor, false)?;
    write_winners(
        &url,
        &[(
            CONFLICT_VERSION,
            vec![
                json!({"commitInfo": {"operation": "ALTER TABLE"}}),
                json!({"domainMetadata": {
                    "domain": "delta.rowTracking",
                    "configuration": "{\"rowIdHighWaterMark\":20}",
                    "removed": true
                }}),
            ],
        )],
    );
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;

    assert_unsupported(
        conflicted.resolve(&FileLevelChecks, &executor),
        "removes the `delta.rowTracking` domain",
    )
}

#[test]
fn resolve_fails_a_domain_that_t_and_a_winner_both_set() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let txn =
        declarative_append(&url, &engine)?.with_domain_metadata("d".to_string(), "{}".to_string());
    write_winners(
        &url,
        &[(
            CONFLICT_VERSION,
            vec![
                json!({"commitInfo": {"operation": "WRITE"}}),
                json!({"domainMetadata": {"domain": "d", "configuration": "{}", "removed": false}}),
            ],
        )],
    );
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;

    let conflict = failed(conflicted.resolve(&FileLevelChecks, &executor))?;

    assert_eq!(conflict.version(), CONFLICT_VERSION);
    assert_eq!(
        conflict.kind(),
        ConflictKind::Winner(WinnerRule::DomainConflict)
    );
    Ok(())
}

/// A rule whose acknowledgement T gives before it writes.
#[derive(Clone, Copy, Debug)]
enum Rule {
    #[cfg(feature = "check-constraints-in-dev")]
    CheckConstraint,
    ColumnDefault,
    GeneratedColumn,
}

impl Rule {
    /// The writer feature that enforces the rule.
    fn feature(self) -> &'static str {
        match self {
            #[cfg(feature = "check-constraints-in-dev")]
            Rule::CheckConstraint => "checkConstraints",
            Rule::ColumnDefault => "allowColumnDefaults",
            Rule::GeneratedColumn => "generatedColumns",
        }
    }

    /// The acknowledgement method. A write without it fails with an error that names it.
    fn ack_method(self) -> &'static str {
        match self {
            #[cfg(feature = "check-constraints-in-dev")]
            Rule::CheckConstraint => "ack_check_constraints",
            Rule::ColumnDefault => "ack_column_defaults",
            Rule::GeneratedColumn => "ack_generated_columns",
        }
    }

    fn acknowledge(self, txn: &mut Transaction<UpdateTable, Declarative>) {
        match self {
            #[cfg(feature = "check-constraints-in-dev")]
            Rule::CheckConstraint => txn.ack_check_constraints(),
            Rule::ColumnDefault => txn.ack_column_defaults(),
            Rule::GeneratedColumn => txn.ack_generated_columns(),
        }
    }

    /// Changes `metadata` so that the rule applies to its table.
    fn add_to_metadata(self, metadata: &mut Value) -> Result<()> {
        match self {
            #[cfg(feature = "check-constraints-in-dev")]
            Rule::CheckConstraint => {
                metadata["configuration"]["delta.constraints.positive"] = json!("id > 0");
                Ok(())
            }
            Rule::ColumnDefault => set_id_field_metadata(metadata, "CURRENT_DEFAULT", json!("1")),
            Rule::GeneratedColumn => {
                set_id_field_metadata(metadata, "delta.generationExpression", json!("id + 1"))
            }
        }
    }
}

/// The winner that commits after T reads the table.
#[derive(Clone, Copy, Debug)]
enum RuleWinner {
    /// The winner adds a file.
    Data,
    /// The winner changes a table property, and tags the commit as an identity-only update. Kernel
    /// lets such a winner pass its metadata rule.
    IdentityMetadata,
}

/// Sets `key` to `value` in the metadata of the field `id` of the schema of `metadata`.
fn set_id_field_metadata(metadata: &mut Value, key: &str, value: Value) -> Result<()> {
    let schema_text = metadata["schemaString"]
        .as_str()
        .ok_or_else(|| KernelError::generic("The metaData action has no schemaString"))?;
    let mut schema: Value =
        serde_json::from_str(schema_text).map_err(|e| KernelError::generic(e.to_string()))?;
    let field = schema["fields"]
        .as_array_mut()
        .and_then(|fields| fields.iter_mut().find(|field| field["name"] == "id"))
        .ok_or_else(|| KernelError::generic("The schema has no field id"))?;
    field["metadata"][key] = value;
    metadata["schemaString"] = json!(schema.to_string());
    Ok(())
}

/// Returns the first action of type `action_type` in commit `version` of the table at `url`.
fn first_action(url: &Url, version: Version, action_type: &str) -> Result<Value> {
    commit_actions(url, version, action_type)?
        .into_iter()
        .next()
        .ok_or_else(|| {
            KernelError::generic(format!("Version {version} has no {action_type} action")).into()
        })
}

/// Writes version 1 of the table at `url`. It enables the writer feature of `rule`, and adds the
/// rule to the metadata.
fn write_rule_setup(url: &Url, rule: Rule) -> Result<()> {
    let mut protocol = first_action(url, 0, "protocol")?;
    protocol["minWriterVersion"] = json!(7);
    let mut writer_features = protocol["writerFeatures"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    writer_features.push(json!(rule.feature()));
    protocol["writerFeatures"] = json!(writer_features);

    let mut metadata = first_action(url, 0, "metaData")?;
    rule.add_to_metadata(&mut metadata)?;
    write_winners(
        url,
        &[(
            1,
            vec![json!({"protocol": protocol}), json!({"metaData": metadata})],
        )],
    );
    Ok(())
}

/// Returns a winner at `version` that changes the configuration of the metadata of version `from`,
/// and tags the commit as an identity-only metadata update.
fn identity_metadata_winner(
    url: &Url,
    from: Version,
    version: Version,
) -> Result<(Version, Vec<Value>)> {
    let mut metadata = first_action(url, from, "metaData")?;
    metadata["configuration"]["test.changed"] = json!("true");
    let tags = json!({"delta.identity.schemaUpdate": "true"});
    Ok((
        version,
        vec![commit_info(Some(tags)), json!({"metaData": metadata})],
    ))
}

#[cfg(feature = "check-constraints-in-dev")]
#[rstest]
#[case::data_winner(RuleWinner::Data, false)]
#[case::data_winner_with_new_acknowledgement(RuleWinner::Data, true)]
#[case::metadata_winner(RuleWinner::IdentityMetadata, false)]
#[case::metadata_winner_with_new_acknowledgement(RuleWinner::IdentityMetadata, true)]
fn check_constraint_acknowledgement_carries_only_when_the_rule_is_unchanged(
    #[case] winner: RuleWinner,
    #[case] acknowledge_again: bool,
) -> Result<()> {
    assert_rebase_carries_a_rule_acknowledgement(Rule::CheckConstraint, winner, acknowledge_again)
}

#[rstest]
#[case::data_winner(Rule::ColumnDefault, RuleWinner::Data, false)]
#[case::data_winner_with_new_acknowledgement(Rule::ColumnDefault, RuleWinner::Data, true)]
#[case::metadata_winner(Rule::ColumnDefault, RuleWinner::IdentityMetadata, false)]
#[case::metadata_winner_with_new_acknowledgement(
    Rule::ColumnDefault,
    RuleWinner::IdentityMetadata,
    true
)]
#[case::generated_column_data_winner(Rule::GeneratedColumn, RuleWinner::Data, false)]
#[case::generated_column_data_winner_with_new_acknowledgement(
    Rule::GeneratedColumn,
    RuleWinner::Data,
    true
)]
#[case::generated_column_metadata_winner(
    Rule::GeneratedColumn,
    RuleWinner::IdentityMetadata,
    false
)]
#[case::generated_column_metadata_winner_with_new_acknowledgement(
    Rule::GeneratedColumn,
    RuleWinner::IdentityMetadata,
    true
)]
fn rebase_carries_a_rule_acknowledgement_only_when_the_rule_is_unchanged(
    #[case] rule: Rule,
    #[case] winner: RuleWinner,
    #[case] acknowledge_again: bool,
) -> Result<()> {
    assert_rebase_carries_a_rule_acknowledgement(rule, winner, acknowledge_again)
}

/// Rebases T over `winner`, and checks the acknowledgement of `rule` on the rebased transaction.
fn assert_rebase_carries_a_rule_acknowledgement(
    rule: Rule,
    winner: RuleWinner,
    acknowledge_again: bool,
) -> Result<()> {
    let (url, _dir) = create_test_table(&[])?;
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    write_rule_setup(&url, rule)?;
    let mut stale = declarative_append(&url, &engine)?;
    rule.acknowledge(&mut stale);
    let stats_schema = stale.stats_schema()?;
    stale.add_files_ref(stage_add(&executor, &stats_schema, "a", 10, Some(10))?);
    match winner {
        RuleWinner::Data => {
            let mut winning = declarative_append(&url, &engine)?;
            rule.acknowledge(&mut winning);
            let winner_stats = winning.stats_schema()?;
            winning.add_files_ref(stage_add(&executor, &winner_stats, "w", 10, Some(10))?);
            winning
                .commit_declarative(&engine, &executor)?
                .unwrap_committed();
        }
        RuleWinner::IdentityMetadata => {
            write_winners(&url, &[identity_metadata_winner(&url, 1, 2)?]);
        }
    }
    let conflicted = into_conflicted(stale.commit_declarative(&engine, &executor)?)?;

    let mut rebased = rebased_txn(conflicted.resolve(&FileLevelChecks, &executor))?;
    if acknowledge_again {
        rule.acknowledge(&mut rebased);
    }
    // Kernel checks column defaults when it builds the write state. It checks the other rules
    // when it commits.
    let result = match rebased.write_state() {
        Ok(_) => rebased.commit_declarative(&engine, &executor),
        Err(error) => Err(error.into()),
    };
    if acknowledge_again || matches!(winner, RuleWinner::Data) {
        assert_eq!(result?.unwrap_committed().commit_version(), 3);
    } else {
        assert!(
            matches!(
                &result,
                Err(Error::Kernel(KernelError::InvalidTransactionState(message)))
                    if message.contains(rule.ack_method())
            ),
            "Expected InvalidTransactionState, got {result:?}"
        );
        assert_no_version_written(&url, 3)?;
    }
    Ok(())
}

#[rstest]
#[case::data_winner(RuleWinner::Data)]
#[case::identity_metadata_winner(RuleWinner::IdentityMetadata)]
fn rebased_transaction_carries_the_row_tracking_acknowledgement(
    #[case] winner: RuleWinner,
) -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    write_isolation_level(&url, 3, Some("WriteSerializable"))?;
    let txn = stage_t(&url, &engine, &executor, false)?;
    match winner {
        RuleWinner::Data => write_winners(&url, &[blind_append_winner(4, "h")]),
        RuleWinner::IdentityMetadata => {
            write_winners(&url, &[identity_metadata_winner(&url, 3, 4)?]);
        }
    }
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;

    let rebased = rebased_txn(conflicted.resolve(&FileLevelChecks, &executor))?;
    let committed = rebased
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();

    assert_eq!(committed.commit_version(), 5);
    Ok(())
}
