//! Tests of `resolve` with [`RowLevelChecks`], which reads the changed rows of the winners.
//!
//! The row-level check scans physical files. So each test writes the data file `f`, where row
//! `i` holds `id = i`. It also writes each other file that `winner_row_changes` lists.

use std::collections::BTreeSet;

use rstest::rstest;

use super::*;
use crate::expressions::{Expression, Predicate, col, column_name, lit};
use crate::scan::state::ScanFile;
use crate::transaction::conflict_view::ConflictView;
use crate::transaction::conflict_view::test_utils::{
    execute_batches, scan_rows_of_files, string_values,
};
use crate::transaction::declarative::test_utils::{commit_actions, deleted_rows, stage_add};
use crate::transaction::rebase::{
    CONFLICT_VIOLATIONS_SCHEMA, ConflictChecks, DV_MERGES_SCHEMA, DeleteDelete,
};

/// A test-only row-level check that reads only the `id` column.
///
/// `read_append` and `read_delete` fail T only for a winner change with a row that matches T's
/// read predicate. After a whole-table read, every row matches. `delete_delete` fails every file
/// with a non-mergeable conflict row, whatever the predicate. Each merge uses `fail_on_overlap`
/// true, so an overlap fails the commit. The merges do not read `overlap`.
struct RowLevelChecks {
    /// The table root. The file IDs of the winner changes are paths relative to it.
    table_root: Url,
}

impl ConflictChecks for RowLevelChecks {
    fn read_append(
        &self,
        view: &dyn ConflictView,
        ex: &dyn ScopedPlanExecutor,
    ) -> KernelResult<PlanBuilder> {
        self.matching_changes(view, ex, "insert")
    }

    fn read_delete(
        &self,
        view: &dyn ConflictView,
        ex: &dyn ScopedPlanExecutor,
    ) -> KernelResult<PlanBuilder> {
        self.matching_changes(view, ex, "delete")
    }

    fn delete_delete(
        &self,
        view: &dyn ConflictView,
        ex: &dyn ScopedPlanExecutor,
    ) -> KernelResult<DeleteDelete> {
        let conflicts = view.file_conflicts(ex)?;
        let not_mergeable = PlanBuilder::relation_source(conflicts.clone())
            .filter(Predicate::not(Predicate::from_expr(col!("mergeable"))))?;
        let file_id = || column_name!("file_id");
        // If one `file_conflicts` row of a file is not mergeable, every row of that file is a
        // violation.
        let violations = PlanBuilder::relation_source(conflicts.clone())
            .semi_join(not_mergeable.clone(), [file_id()], [file_id()])?
            .project(
                Expression::struct_from([col!("version"), col!("file_id")]),
                CONFLICT_VIOLATIONS_SCHEMA.clone(),
            )?;
        let merges = PlanBuilder::relation_source(conflicts)
            .anti_join(not_mergeable, [file_id()], [file_id()])?
            .aggregate_by([file_id()], |aggregate| aggregate)?
            .project(
                Expression::struct_from([col!("file_id"), lit(true)]),
                DV_MERGES_SCHEMA.clone(),
            )?;
        Ok(DeleteDelete {
            violations,
            merges: Some(merges),
        })
    }
}

impl RowLevelChecks {
    /// Returns a check for the table at `table_root`.
    fn new(table_root: &Url) -> Self {
        Self {
            table_root: table_root.clone(),
        }
    }

    /// Returns the `(version, file_id)` of each `change` row of `winner_row_changes` whose data row
    /// matches T's read predicate. A NULL `row_index` stands for every row of the file.
    fn matching_changes(
        &self,
        view: &dyn ConflictView,
        ex: &dyn ScopedPlanExecutor,
        change: &str,
    ) -> KernelResult<PlanBuilder> {
        let changes = PlanBuilder::relation_source(view.winner_row_changes(ex)?)
            .filter(Predicate::eq(col!("change"), lit(change)))?;
        let files = changed_files(ex, &changes)?;
        if files.is_empty() {
            return PlanBuilder::values(CONFLICT_VIOLATIONS_SCHEMA.clone(), Vec::new());
        }
        let mut rows = scan_rows_of_files(&self.table_root, &files)?;
        // A whole-table read ignores the predicate, so every row of the changed files counts.
        if let Some(predicate) = view
            .txn()
            .read_predicate()
            .filter(|_| !view.txn().reads_whole_table())
        {
            rows = rows.filter(predicate.clone())?;
        }
        let file_id = || column_name!("file_id");
        let row_index = || column_name!("row_index");
        let indexed = changes
            .clone()
            .filter(Predicate::is_not_null(col!("row_index")))?
            .semi_join(
                rows.clone(),
                [file_id(), row_index()],
                [file_id(), row_index()],
            )?;
        let whole_file = changes
            .filter(Predicate::is_null(col!("row_index")))?
            .semi_join(rows, [file_id()], [file_id()])?;
        PlanBuilder::union_all([indexed, whole_file])?.project(
            Expression::struct_from([col!("version"), col!("file_id")]),
            CONFLICT_VIOLATIONS_SCHEMA.clone(),
        )
    }
}

/// Returns the distinct `file_id`s of `changes`. The driver lists them, because each file row of a
/// `DynamicScan` needs the file size, and the view does not give it.
fn changed_files(ex: &dyn ScopedPlanExecutor, changes: &PlanBuilder) -> KernelResult<Vec<String>> {
    let plan = changes
        .clone()
        .project(
            Expression::struct_from([col!("file_id")]),
            FILE_ID_SCHEMA.clone(),
        )?
        .build()?;
    let mut files = BTreeSet::new();
    // `execute_batches` returns `Result`, and the trait methods return `KernelResult`.
    let batches = execute_batches(ex, plan).map_err(|error| match error {
        Error::Kernel(error) => error,
        other => KernelError::generic(other.to_string()),
    })?;
    for batch in batches {
        files.extend(string_values(&batch, "file_id")?);
    }
    Ok(files.into_iter().collect())
}

/// Returns the paths of the files of the latest snapshot of the table at `url`, sorted.
fn snapshot_files(url: &Url, engine: &SyncEngine) -> Result<Vec<String>> {
    let snapshot = Snapshot::builder_for(url.clone()).build(engine)?;
    let mut paths = Vec::new();
    for metadata in snapshot.scan_builder().build()?.scan_metadata(engine)? {
        paths = metadata?.visit_scan_files(paths, |paths: &mut Vec<String>, file: ScanFile| {
            paths.push(file.path);
        })?;
    }
    paths.sort();
    Ok(paths)
}

/// The spec of `scenario`, with the merge fields of [`set_merge_fields`] on the add of `f` in
/// each winner.
fn scenario_with_merge_fields(scenario: Scenario) -> Result<Spec> {
    let mut spec = scenario_spec(scenario)?;
    for (_, actions) in &mut spec.winners {
        for action in actions {
            if let Some(add) = action.get_mut("add").filter(|add| add["path"] == "f") {
                set_merge_fields(add);
            }
        }
    }
    Ok(spec)
}

/// Returns the `baseRowId` of the add of `path` in commit `version` of the table at `url`.
fn base_row_id(url: &Url, version: Version, path: &str) -> Result<Option<i64>> {
    let adds = commit_actions(url, version, "add")?;
    let add = adds
        .iter()
        .find(|add| add["path"] == path)
        .ok_or_else(|| KernelError::generic(format!("Commit {version} has no add of {path}")))?;
    Ok(add["baseRowId"].as_i64())
}

/// No winner change matches T's read predicate, and each file conflict of `f` is mergeable. So T
/// rebases, and the rebased commit merges T's row deletes into the deletion vector of `f`. It also
/// removes `g` when T removes it.
#[rstest]
#[case::winner_deletes_other_rows(Scenario::DeletesInTwoFiles, 5, &[2, 3, 5, 7, 8], &["f", "g"])]
#[case::winners_delete_other_rows_of_f(
    Scenario::TwoDeletesOfOneFile,
    5,
    &[2, 3, 4, 5, 7, 8],
    &["f", "g"]
)]
#[case::t_also_removes_g(Scenario::TAlsoRemovesAFile, 4, &[2, 3, 5, 7, 8], &["f"])]
fn rebase_commits_when_no_winner_change_matches_t(
    #[case] scenario: Scenario,
    #[case] commit_version: Version,
    #[case] deleted: &[u64],
    #[case] files: &[&str],
) -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table_with_rows(&engine, &executor)?;
    let spec = scenario_with_merge_fields(scenario)?;
    let conflicted = conflict_for(&url, &engine, &executor, &spec)?;
    let checks = RowLevelChecks::new(&url);

    let rebased = rebased_txn(conflicted.resolve(&checks, &executor))?;

    let committed = rebased
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();
    assert_eq!(committed.commit_version(), commit_version);
    assert_eq!(deleted_rows(&url, &engine, "f")?, deleted);
    assert_eq!(snapshot_files(&url, &engine)?, files);
    Ok(())
}

/// A winner that deletes a row of `f` after the first `resolve` makes the rebased commit
/// conflict. The second `resolve` merges `f` again, and the second rebased T commits.
#[test]
fn second_rebase_merges_again_after_the_rebased_commit_conflicts() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table_with_rows(&engine, &executor)?;
    let spec = scenario_with_merge_fields(Scenario::DeletesInTwoFiles)?;
    let conflicted = conflict_for(&url, &engine, &executor, &spec)?;
    assert_eq!(conflicted.conflict_version(), CONFLICT_VERSION);
    let checks = RowLevelChecks::new(&url);
    let rebased = rebased_txn(conflicted.resolve(&checks, &executor))?;

    // The winner at version 5 deletes row 9 of `f`. The rebased commit tries version 5, so it
    // conflicts.
    let winner = dv_delete_winner_with_num_records("f", Some(&[2, 3, 8]), &[2, 3, 8, 9])?;
    write_winners(&url, &[(5, winner)]);
    let conflicted = into_conflicted(rebased.commit_declarative(&engine, &executor)?)?;
    assert_eq!(conflicted.conflict_version(), 5);

    let rebased = rebased_txn(conflicted.resolve(&checks, &executor))?;
    let committed = rebased
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();
    assert_eq!(committed.commit_version(), 6);
    assert_eq!(deleted_rows(&url, &engine, "f")?, vec![2, 3, 5, 7, 8, 9]);
    Ok(())
}

/// T deletes rows of `f`, and adds a file. Winner 1 adds `h`, and moves the row-tracking mark up by
/// 10. The stats of `h` can match T's predicate, but its rows do not, so T rebases. T's new file
/// gets a `baseRowId` above the winner's mark, and `f` keeps its `baseRowId`.
#[test]
fn rebase_past_a_winner_that_moves_the_row_tracking_mark() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, dir) = base_table_with_rows(&engine, &executor)?;
    let winner_mark = read_mark(&url, &engine)? + 10;
    write_ids_of(&dir.path().join("h"), &[0, 1, 2, 3, 4])?;
    let mut txn = stage_t(&url, &engine, &executor, false)?;
    let stats_schema = txn.stats_schema()?;
    txn.add_files_ref(stage_add(
        &executor,
        &stats_schema,
        "a.parquet",
        10,
        Some(1),
    )?);
    write_winners(
        &url,
        &[(
            CONFLICT_VERSION,
            vec![
                commit_info(None),
                add_with_stats("h", id_stats(5, 0, 9), true),
                row_tracking_mark(winner_mark),
            ],
        )],
    );
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;
    let checks = RowLevelChecks::new(&url);
    let rebased = rebased_txn(conflicted.resolve(&checks, &executor))?;

    let committed = rebased
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();

    assert_eq!(committed.commit_version(), 4);
    assert_eq!(deleted_rows(&url, &engine, "f")?, vec![2, 5, 7]);
    let new_base = base_row_id(&url, 4, "a.parquet")?
        .ok_or_else(|| KernelError::generic("T's new file has no baseRowId"))?;
    assert!(
        new_base > winner_mark,
        "baseRowId {new_base} is not above the mark {winner_mark}"
    );
    let f_base_at_2 = base_row_id(&url, 2, "f")?
        .ok_or_else(|| KernelError::generic("f has no baseRowId at version 2"))?;
    let f_base_at_4 = base_row_id(&url, 4, "f")?
        .ok_or_else(|| KernelError::generic("f has no baseRowId at version 4"))?;
    assert_eq!(f_base_at_4, f_base_at_2, "f changed its baseRowId");
    Ok(())
}
