//! Connector-loop scenarios of the conflict view.
//!
//! Each test commits T. On `Conflicted`, the loop runs a check over the view. If the check lets T
//! retry, the loop rebases T with `get_rebaseable`, stages it again and commits it again.

use super::scenarios::{
    Scenario, base_table, dv_delete_winner, scenario_spec, stage_t, stage_t_changes, write_ids,
};
use super::*;
use crate::transaction::declarative::test_utils::{deleted_rows, stage_scan_rows};
use crate::transaction::occ::{ConflictKind, OccCheck, base_occ};
use crate::transaction::{CommitFailure, ConflictedTransaction};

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
