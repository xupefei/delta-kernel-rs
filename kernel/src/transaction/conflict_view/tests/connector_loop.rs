//! Connector-loop scenarios of the conflict view.
//!
//! Each test commits T. On `Conflicted`, the loop runs a check over the view. If the check lets T
//! retry, the loop rebases T with `get_rebaseable`, stages it again and commits it again.

use rstest::rstest;

use super::scenarios::{
    Scenario, base_table, dv_delete_winner, scenario_spec, stage_t, stage_t_changes,
    t_read_predicate, winner_f_to_2_3_8, write_ids,
};
use super::*;
use crate::expressions::Predicate;
use crate::scan::state::{DvInfo, ScanFile};
use crate::transaction::conflict_view::test_utils::{changed_rows_of_file, rows_of_file};
use crate::transaction::declarative::test_utils::{deleted_rows, stage_scan_rows};
use crate::transaction::occ::{ConflictKind, OccCheck, base_occ, to_version};
use crate::transaction::{CommitFailure, ConflictedTransaction};

/// The `change` of a winner row that deletes rows, in [`RowChange`].
const DELETE: &str = "delete";
/// The `change` of a winner row that adds rows, in [`RowChange`].
const INSERT: &str = "insert";

/// The result of a check over one conflicted commit.
#[derive(Debug, PartialEq)]
enum Verdict {
    /// T may retry. `merged` lists the files that the check merges. It is empty when the check
    /// merges nothing.
    Retry { merged: Vec<String> },
    /// T fails with a conflict at `version`.
    Conflict {
        version: Version,
        kind: ConflictKind,
    },
}

/// The result of a connector loop.
#[derive(Debug, PartialEq)]
enum LoopEnd {
    /// T committed at this version.
    Committed(Version),
    /// The commit wrote nothing, because T failed with this reason.
    Failed(CommitFailure),
    /// A check rejected T. The last verdict of the loop is a `Conflict`.
    Rejected,
}

/// The end of a connector loop, and the verdict of each check that it ran.
#[derive(Debug, PartialEq)]
struct LoopRun {
    end: LoopEnd,
    verdicts: Vec<Verdict>,
}

/// A conflicted commit of T.
type Conflicted = ConflictedTransaction<UpdateTable, Declarative>;

/// A check of one conflicted commit of T.
type Check<'a> = dyn Fn(&Conflicted, &ScopedSyncPlanExecutor) -> Result<Verdict> + 'a;

/// Stages T again on its rebased transaction. The argument is the attempt number, from 1.
type Stage<'a> = dyn FnMut(&mut Transaction<UpdateTable, Declarative>, usize) -> Result<()> + 'a;

/// A `Retry` verdict that merges `files`.
fn retry(files: &[&str]) -> Verdict {
    Verdict::Retry {
        merged: files.iter().map(|file| (*file).to_string()).collect(),
    }
}

/// Commits `first`. On `Conflicted`, runs `check`. If the check lets T retry, rebases T, stages it
/// with `stage` and commits it again.
///
/// The loop stops at the first commit that is not `Conflicted`, or at a check that rejects T. A
/// `Retryable` result ends the loop with `Err`.
fn run_connector_loop(
    engine: &SyncEngine,
    executor: &ScopedSyncPlanExecutor,
    first: Transaction<UpdateTable, Declarative>,
    check: &Check<'_>,
    stage: &mut Stage<'_>,
) -> Result<LoopRun> {
    let mut verdicts = Vec::new();
    let mut txn = first;
    loop {
        let conflicted = match txn.commit_declarative(engine, executor)? {
            CommitResult::Committed(committed) => {
                let end = LoopEnd::Committed(committed.commit_version());
                return Ok(LoopRun { end, verdicts });
            }
            CommitResult::Failed(failure) => {
                return Ok(LoopRun {
                    end: LoopEnd::Failed(failure),
                    verdicts,
                });
            }
            CommitResult::Conflicted(conflicted) => conflicted,
            CommitResult::Retryable(_) => {
                return Err(
                    KernelError::generic("The loop does not handle a retryable commit").into(),
                );
            }
        };
        let verdict = check(&conflicted, executor)?;
        let rejected = matches!(verdict, Verdict::Conflict { .. });
        verdicts.push(verdict);
        if rejected {
            return Ok(LoopRun {
                end: LoopEnd::Rejected,
                verdicts,
            });
        }
        txn = conflicted.get_rebaseable()?;
        stage(&mut txn, verdicts.len())?;
    }
}

/// The base check: `base_occ` over the view. A conflict rejects T. When `base_occ` finds no
/// conflict, T retries with nothing merged.
fn base_check(conflicted: &Conflicted, executor: &ScopedSyncPlanExecutor) -> Result<Verdict> {
    Ok(match base_occ(conflicted, executor)? {
        Some(conflict) => Verdict::Conflict {
            version: conflict.version(),
            kind: conflict.kind(),
        },
        None => retry(&[]),
    })
}

/// A check that lets T retry and merges nothing. Kernel's own commit checks decide the outcome.
fn no_check(_: &Conflicted, _: &ScopedSyncPlanExecutor) -> Result<Verdict> {
    Ok(retry(&[]))
}

/// The row-level check of T's predicate. It reads the changed rows of the winners.
struct RowLevel {
    table_root: Url,
    predicate: Predicate,
}

impl RowLevel {
    /// Rejects T at a read conflict, or at a `file_conflicts` row that is not `mergeable`.
    /// Otherwise lets T retry, and merges the files of the `mergeable` rows.
    fn check(&self, conflicted: &Conflicted, executor: &ScopedSyncPlanExecutor) -> Result<Verdict> {
        if let Some(verdict) = self.read_conflict(conflicted, executor)? {
            return Ok(verdict);
        }
        let rows = read_file_conflicts(
            executor,
            PlanBuilder::relation_source(conflicted.file_conflicts(executor)?).build()?,
        )?;
        if let Some(row) = rows
            .iter()
            .filter(|row| !row.mergeable)
            .min_by_key(|row| row.version)
        {
            return Ok(Verdict::Conflict {
                version: to_version(row.version)?,
                kind: ConflictKind::Occ(OccCheck::DeleteDelete),
            });
        }
        let mut merged: Vec<String> = rows.into_iter().map(|row| row.file_id).collect();
        merged.sort();
        merged.dedup();
        Ok(Verdict::Retry { merged })
    }

    /// The read conflict at the earliest version, if any. A winner deletes a row of a file that T
    /// reads, and the row matches T's predicate, or a winner adds a row that T's predicate matches.
    /// A winner that removes a file that T reads deletes every row of it.
    fn read_conflict(
        &self,
        conflicted: &Conflicted,
        executor: &ScopedSyncPlanExecutor,
    ) -> Result<Option<Verdict>> {
        let changes = row_change_rows(
            executor,
            PlanBuilder::relation_source(conflicted.winner_row_changes(executor)?).build()?,
        )?;
        let read_files = file_ids(executor, conflicted.txn_read_files(executor)?)?;
        let mut files: Vec<&str> = changes
            .iter()
            .map(|change| change.file_id.as_str())
            .collect();
        files.sort_unstable();
        files.dedup();

        let mut hits: Vec<(i64, OccCheck)> = Vec::new();
        for file in files {
            let is_read = read_files.iter().any(|read| read == file);
            let of_file: Vec<&RowChange> = changes
                .iter()
                .filter(|change| change.file_id == file)
                .collect();
            // A whole-file change has no row index. A winner that removes a read file deletes
            // every row of it.
            for change in of_file.iter().filter(|change| change.row_index.is_none()) {
                match kind_of(&change.change, is_read) {
                    Some(OccCheck::ReadDelete) => hits.push((change.version, OccCheck::ReadDelete)),
                    Some(kind)
                        if self.has_matching_rows(
                            executor,
                            file,
                            to_version(change.version)?,
                        )? =>
                    {
                        hits.push((change.version, kind))
                    }
                    _ => {}
                }
            }
            let indexed: Vec<(&RowChange, OccCheck)> = of_file
                .iter()
                .filter(|change| change.row_index.is_some())
                .filter_map(|change| Some((*change, kind_of(&change.change, is_read)?)))
                .collect();
            if indexed.is_empty() {
                continue;
            }
            let matched: Vec<Option<i64>> = changed_rows_of_file(
                conflicted,
                executor,
                &self.table_root,
                file,
                Some(self.predicate.clone()),
            )?
            .into_iter()
            .map(|(_, row_index)| row_index)
            .collect();
            for (change, kind) in indexed {
                if matched.contains(&change.row_index) {
                    hits.push((change.version, kind));
                }
            }
        }
        match hits.into_iter().min_by_key(|(version, _)| *version) {
            Some((version, check)) => Ok(Some(Verdict::Conflict {
                version: to_version(version)?,
                kind: ConflictKind::Occ(check),
            })),
            None => Ok(None),
        }
    }

    /// Whether a row of `file`, which winner `version` adds, matches T's predicate and survives
    /// that add's deletion vector. A later winner may remove the file and move its rows, so the
    /// latest snapshot is not read.
    fn has_matching_rows(
        &self,
        executor: &ScopedSyncPlanExecutor,
        file: &str,
        version: Version,
    ) -> Result<bool> {
        let engine = SyncEngine::new();
        let deleted = added_file_deleted_rows(&self.table_root, &engine, version, file)?;
        let plan = rows_of_file(&self.table_root, file, Some(self.predicate.clone()))?.build()?;
        for batch in execute_batches(executor, plan)? {
            for row_index in longs(&batch, "row_index").into_iter().flatten() {
                let row_index =
                    u64::try_from(row_index).map_err(|e| KernelError::generic(e.to_string()))?;
                if !deleted.contains(&row_index) {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }
}

/// The row-level check of T's predicate `id IN (5, 7)` over the table at `url`.
fn row_level_check(url: &Url) -> impl Fn(&Conflicted, &ScopedSyncPlanExecutor) -> Result<Verdict> {
    let row_level = RowLevel {
        table_root: url.clone(),
        predicate: t_read_predicate(),
    };
    move |conflicted, executor| row_level.check(conflicted, executor)
}

/// The read check that a winner's row change of `change` gives: a deleted row counts only when T
/// reads its file, and an added row always counts.
fn kind_of(change: &str, is_read: bool) -> Option<OccCheck> {
    match change {
        DELETE if is_read => Some(OccCheck::ReadDelete),
        INSERT => Some(OccCheck::ReadAppend),
        _ => None,
    }
}

/// The engine, the executor and the base table of a loop test.
struct LoopTable {
    engine: SyncEngine,
    executor: ScopedSyncPlanExecutor,
    url: Url,
    _dir: TempDir,
}

/// Creates the base table of a loop test. The data files `files` hold the ids 0 to 9, so the
/// row-level check can read their rows.
fn loop_table(files: &[&str]) -> Result<LoopTable> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, dir) = base_table(&engine, &executor)?;
    for file in files {
        write_ids(&dir.path().join(file))?;
    }
    Ok(LoopTable {
        engine,
        executor,
        url,
        _dir: dir,
    })
}

/// A stage closure that stages T's changes again, as [`stage_t_changes`] does.
fn restage_t(
    executor: &ScopedSyncPlanExecutor,
    removes_g: bool,
) -> impl FnMut(&mut Transaction<UpdateTable, Declarative>, usize) -> Result<()> + '_ {
    move |txn, _attempt| stage_t_changes(txn, executor, removes_g)
}

/// A stage closure for a loop that must stop before it stages T again.
fn must_not_restage(_: &mut Transaction<UpdateTable, Declarative>, _: usize) -> Result<()> {
    Err(KernelError::generic("The loop must not stage T again").into())
}

/// Writes `winners`, with the stats and row-tracking fields that a real deletion vector update
/// writes on an add. Kernel reads `numRecords` to merge row deletes into a file that a winner
/// re-added, and it reads the row IDs of a row-tracked file.
fn write_winners_with_stats(url: &Url, winners: &[(Version, Vec<Value>)]) {
    let with_stats: Vec<(Version, Vec<Value>)> = winners
        .iter()
        .map(|(version, actions)| {
            let mut actions = actions.clone();
            for add in actions
                .iter_mut()
                .filter_map(|action| action.get_mut("add"))
            {
                if add.get("stats").is_none() {
                    add["stats"] = json!(json!({"numRecords": 10}).to_string());
                }
                // The base table adds `f` and `g` at version 1.
                if add.get("defaultRowCommitVersion").is_none() {
                    add["defaultRowCommitVersion"] = json!(1);
                }
                if add.get("baseRowId").is_none() && matches!(add["path"].as_str(), Some("f" | "g"))
                {
                    // The base table gives `f` rows 0 to 9, and `g` rows 10 to 19.
                    add["baseRowId"] = json!(if add["path"] == "g" { 10 } else { 0 });
                }
            }
            (*version, actions)
        })
        .collect();
    write_winners(url, &with_stats);
}

/// The version of the latest snapshot of the table at `url`.
fn latest_version(url: &Url, engine: &SyncEngine) -> Result<Version> {
    Ok(Snapshot::builder_for(url.clone()).build(engine)?.version())
}

/// The paths of the live files of the latest snapshot of the table at `url`, sorted.
fn live_paths(url: &Url, engine: &SyncEngine) -> Result<Vec<String>> {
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

/// The rows that the deletion vector of winner `version`'s add of `file` deletes. A later winner
/// may remove `file`, so the latest snapshot is not read.
fn added_file_deleted_rows(
    url: &Url,
    engine: &SyncEngine,
    version: Version,
    file: &str,
) -> Result<Vec<u64>> {
    let add = commit_actions(url, version, "add")?
        .into_iter()
        .find(|add| add["path"] == file)
        .ok_or_else(|| KernelError::generic(format!("Version {version} has no add of {file}")))?;
    let deletion_vector: Option<DeletionVectorDescriptor> =
        serde_json::from_value(add["deletionVector"].clone())
            .map_err(|e| KernelError::generic(e.to_string()))?;
    Ok(DvInfo { deletion_vector }
        .get_row_indexes(engine, url)?
        .unwrap_or_default())
}

#[rstest]
#[case::winner_deletes_rows_of_another_file(
    Scenario::DeletesInTwoFiles,
    5,
    &["f", "g"],
    &[2, 3, 5, 7, 8]
)]
#[case::two_winners_delete_rows_of_one_file(
    Scenario::TwoDeletesOfOneFile,
    5,
    &["f", "g"],
    &[2, 3, 4, 5, 7, 8]
)]
#[case::t_also_removes_a_file(Scenario::TAlsoRemovesAFile, 4, &["f"], &[2, 3, 5, 7, 8])]
fn row_level_check_merges_t_into_the_winners_deletion_vectors(
    #[case] scenario: Scenario,
    #[case] committed_version: Version,
    #[case] live: &[&str],
    #[case] expected: &[u64],
) -> Result<()> {
    let LoopTable {
        engine,
        executor,
        url,
        _dir,
    } = loop_table(&["f"])?;
    let spec = scenario_spec(scenario)?;
    let first = stage_t(&url, &engine, &executor, spec.t_removes_g)?;
    write_winners_with_stats(&url, &spec.winners);

    let run = run_connector_loop(
        &engine,
        &executor,
        first,
        &row_level_check(&url),
        &mut restage_t(&executor, spec.t_removes_g),
    )?;

    assert_eq!(run.end, LoopEnd::Committed(committed_version));
    assert_eq!(run.verdicts, vec![retry(&["f"])]);
    assert_eq!(deleted_rows(&url, &engine, "f")?, expected);
    assert_eq!(live_paths(&url, &engine)?, live);
    Ok(())
}

/// A second winner on `f` lands after T's first retry is staged, so the retry conflicts again.
/// The second retry merges `f` and commits.
#[test]
fn row_level_check_retries_after_a_second_winner_on_the_same_file() -> Result<()> {
    let LoopTable {
        engine,
        executor,
        url,
        _dir,
    } = loop_table(&["f"])?;
    let first = stage_t(&url, &engine, &executor, false)?;
    write_winners_with_stats(
        &url,
        &[
            winner_f_to_2_3_8()?,
            (4, dv_delete_winner("g", None, &[0], false)?),
        ],
    );

    let mut stage =
        |txn: &mut Transaction<UpdateTable, Declarative>, attempt: usize| -> Result<()> {
            if attempt == 1 {
                // The winner lands at version 5, after T's retry reads version 4.
                let second = dv_delete_winner("f", Some(&[2, 3, 8]), &[2, 3, 8, 9], false)?;
                write_winners_with_stats(&url, &[(5, second)]);
            }
            stage_t_changes(txn, &executor, false)
        };
    let run = run_connector_loop(
        &engine,
        &executor,
        first,
        &row_level_check(&url),
        &mut stage,
    )?;

    assert_eq!(run.end, LoopEnd::Committed(6));
    assert_eq!(run.verdicts, vec![retry(&["f"]), retry(&["f"])]);
    assert_eq!(deleted_rows(&url, &engine, "f")?, vec![2, 3, 5, 7, 8, 9]);
    assert_eq!(deleted_rows(&url, &engine, "g")?, vec![0]);
    Ok(())
}

#[rstest]
#[case::winner_deletes_a_row_that_t_reads(Scenario::OverlapsTheDelete, OccCheck::ReadDelete)]
#[case::winner_restores_a_row_of_t_file(Scenario::RestoresARow, OccCheck::DeleteDelete)]
#[case::winner_adds_a_row_that_t_reads(Scenario::AddsFiles, OccCheck::ReadAppend)]
fn row_level_check_rejects_t_at_the_first_winner(
    #[case] scenario: Scenario,
    #[case] check: OccCheck,
) -> Result<()> {
    let LoopTable {
        engine,
        executor,
        url,
        _dir,
    } = loop_table(&["f", "h"])?;
    let spec = scenario_spec(scenario)?;
    let first = stage_t(&url, &engine, &executor, spec.t_removes_g)?;
    write_winners_with_stats(&url, &spec.winners);

    let run = run_connector_loop(
        &engine,
        &executor,
        first,
        &row_level_check(&url),
        &mut must_not_restage,
    )?;

    assert_eq!(run.end, LoopEnd::Rejected);
    let kind = ConflictKind::Occ(check);
    assert_eq!(run.verdicts, vec![Verdict::Conflict { version: 3, kind }]);
    // T's commit was rejected, so no version after the winner is written.
    assert_eq!(latest_version(&url, &engine)?, 3);
    Ok(())
}

/// A winner adds `h` with a deletion vector of rows 5 and 7, the rows of `h` that T's predicate
/// matches. The row-level check reads only live rows, so it finds no read-append.
#[test]
fn row_level_check_skips_the_deleted_rows_of_an_added_file() -> Result<()> {
    let LoopTable {
        engine,
        executor,
        url,
        _dir,
    } = loop_table(&["f", "h"])?;
    let first = stage_t(&url, &engine, &executor, false)?;
    let winner = vec![
        commit_info(None),
        add_json("h", Some(&inline_dv(&[5, 7])?), true),
    ];
    write_winners_with_stats(&url, &[(3, winner)]);

    let run = run_connector_loop(
        &engine,
        &executor,
        first,
        &row_level_check(&url),
        &mut restage_t(&executor, false),
    )?;

    assert_eq!(run.end, LoopEnd::Committed(4));
    assert_eq!(run.verdicts, vec![retry(&[])]);
    Ok(())
}

/// A winner adds `h` with rows that T's predicate matches. A later winner removes `h`, either
/// alone, or with a compaction that moves its rows to `k` with `dataChange` false. The row-level
/// check reads the rows of `h` as winner 3 added them, so it finds the read-append at version 3.
#[rstest]
#[case::plain_removal(false)]
#[case::compaction(true)]
fn row_level_check_rejects_an_added_file_that_a_later_winner_removed(
    #[case] compaction: bool,
) -> Result<()> {
    let LoopTable {
        engine,
        executor,
        url,
        _dir,
    } = loop_table(&["f", "h", "k"])?;
    let first = stage_t(&url, &engine, &executor, false)?;
    let removal = if compaction {
        vec![
            commit_info(None),
            remove_json("h", None, false),
            add_json("k", None, false),
        ]
    } else {
        vec![commit_info(None), remove_json("h", None, true)]
    };
    write_winners_with_stats(
        &url,
        &[
            (3, vec![commit_info(None), add_json("h", None, true)]),
            (4, removal),
        ],
    );

    let run = run_connector_loop(
        &engine,
        &executor,
        first,
        &row_level_check(&url),
        &mut must_not_restage,
    )?;

    assert_eq!(run.end, LoopEnd::Rejected);
    let kind = ConflictKind::Occ(OccCheck::ReadAppend);
    assert_eq!(run.verdicts, vec![Verdict::Conflict { version: 3, kind }]);
    // T's commit was rejected, so no version after the winners is written.
    assert_eq!(latest_version(&url, &engine)?, 4);
    Ok(())
}

/// A winner adds `h` with rows that T's predicate matches. Winner 4 deletes those rows with a
/// deletion vector update, so `h` is live at version 4 without them. The row-level check reads the
/// rows of `h` as winner 3 added them, so it finds the read-append at version 3.
#[test]
fn row_level_check_rejects_an_added_file_that_a_later_winner_dv_updated() -> Result<()> {
    let LoopTable {
        engine,
        executor,
        url,
        _dir,
    } = loop_table(&["f", "h"])?;
    let first = stage_t(&url, &engine, &executor, false)?;
    write_winners_with_stats(
        &url,
        &[
            (3, vec![commit_info(None), add_json("h", None, true)]),
            (4, dv_delete_winner("h", None, &[5, 7], false)?),
        ],
    );

    let run = run_connector_loop(
        &engine,
        &executor,
        first,
        &row_level_check(&url),
        &mut must_not_restage,
    )?;

    assert_eq!(run.end, LoopEnd::Rejected);
    let kind = ConflictKind::Occ(OccCheck::ReadAppend);
    assert_eq!(run.verdicts, vec![Verdict::Conflict { version: 3, kind }]);
    // T's commit was rejected, so no version after the winners is written.
    assert_eq!(latest_version(&url, &engine)?, 4);
    Ok(())
}

/// Base OCC stops the loop at the read-append that the DV update of winner 1 causes.
#[test]
fn base_check_stops_the_loop_at_the_read_append_of_winner_one() -> Result<()> {
    let LoopTable {
        engine,
        executor,
        url,
        _dir,
    } = loop_table(&[])?;
    let spec = scenario_spec(Scenario::DeletesInTwoFiles)?;
    let first = stage_t(&url, &engine, &executor, spec.t_removes_g)?;
    write_winners_with_stats(&url, &spec.winners);

    let run = run_connector_loop(
        &engine,
        &executor,
        first,
        &base_check,
        &mut must_not_restage,
    )?;

    assert_eq!(run.end, LoopEnd::Rejected);
    let kind = ConflictKind::Occ(OccCheck::ReadAppend);
    assert_eq!(run.verdicts, vec![Verdict::Conflict { version: 3, kind }]);
    // T's commit was rejected, so no version after the winners is written.
    assert_eq!(latest_version(&url, &engine)?, 4);
    Ok(())
}

/// A blind-append winner gives no base conflict under WriteSerializable, so the retry commits.
#[test]
fn base_check_lets_the_retry_commit_after_a_blind_append_winner() -> Result<()> {
    let LoopTable {
        engine,
        executor,
        url,
        _dir,
    } = loop_table(&[])?;
    // The base table ends at version 2, so the isolation level is set at version 3.
    write_isolation_level(&url, 3, Some("WriteSerializable"))?;
    let first = stage_t(&url, &engine, &executor, false)?;
    let blind_append = json!({"commitInfo": {"operation": "WRITE", "isBlindAppend": true}});
    write_winners(&url, &[(4, vec![blind_append, add_json("h", None, true)])]);

    let run = run_connector_loop(
        &engine,
        &executor,
        first,
        &base_check,
        &mut restage_t(&executor, false),
    )?;

    assert_eq!(run.end, LoopEnd::Committed(5));
    assert_eq!(run.verdicts, vec![retry(&[])]);
    assert_eq!(deleted_rows(&url, &engine, "f")?, vec![2, 5, 7]);
    Ok(())
}

/// T restores row 2 of `f`, and its retry stages the same scan row, read at version 2. The
/// winner's deletion vector update has changed `f` since then, so the retry fails with
/// `CannotRebase`.
#[test]
fn kernel_retry_with_the_old_scan_row_fails_with_cannot_rebase() -> Result<()> {
    let LoopTable {
        engine,
        executor,
        url,
        _dir,
    } = loop_table(&[])?;
    let snapshot = Snapshot::builder_for(url.clone()).build(&engine)?;
    let read_files = stage_scan_rows(&executor, &engine, &snapshot)?;
    let restored = stage_new_dv(&executor, "f", &inline_dv(&[])?)?;
    let mut first = declarative_append(&url, &engine)?;
    first.ack_row_tracking_preservation();
    first.update_deletion_vectors_ref(restored.clone(), read_files.clone());
    write_winners_with_stats(
        &url,
        &[(3, dv_delete_winner("f", Some(&[2]), &[2, 3], false)?)],
    );

    let mut stage =
        |txn: &mut Transaction<UpdateTable, Declarative>, _attempt: usize| -> Result<()> {
            txn.update_deletion_vectors_ref(restored.clone(), read_files.clone());
            Ok(())
        };
    let run = run_connector_loop(&engine, &executor, first, &no_check, &mut stage)?;

    let failure = CommitFailure::CannotRebase {
        file_id: "f".to_string(),
    };
    assert_eq!(run.end, LoopEnd::Failed(failure));
    assert_eq!(run.verdicts, vec![retry(&[])]);
    assert_eq!(deleted_rows(&url, &engine, "f")?, vec![2, 3]);
    assert_eq!(latest_version(&url, &engine)?, 3);
    Ok(())
}

/// A winner removes `f` while T deletes rows of it. The retry stages the same row deletes, and
/// fails with `FileGone` because `f` has no live add.
#[test]
fn kernel_retry_of_row_deletes_on_a_removed_file_fails_with_file_gone() -> Result<()> {
    let LoopTable {
        engine,
        executor,
        url,
        _dir,
    } = loop_table(&[])?;
    let first = stage_t(&url, &engine, &executor, false)?;
    let mut winner = declarative_append(&url, &engine)?;
    winner.ack_row_tracking_preservation();
    stage_removes(&mut winner, &executor, &["f"])?;
    winner
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();

    let run = run_connector_loop(
        &engine,
        &executor,
        first,
        &no_check,
        &mut restage_t(&executor, false),
    )?;

    let failure = CommitFailure::FileGone {
        file_id: "f".to_string(),
    };
    assert_eq!(run.end, LoopEnd::Failed(failure));
    assert_eq!(run.verdicts, vec![retry(&[])]);
    assert_eq!(latest_version(&url, &engine)?, 3);
    Ok(())
}
