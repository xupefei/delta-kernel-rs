use std::sync::Arc;

use rstest::rstest;
use tempfile::TempDir;
use url::Url;

use crate::committer::{
    CommitMetadata, CommitResponse, Committer, FileSystemCommitter, PublishMetadata, WinningCommits,
};
use crate::engine::sync::SyncEngine;
use crate::engine_data::FilteredEngineData;
use crate::transaction::{CommitResult, Transaction, UpdateTableOperation};
use crate::unit_test_utils::{assert_result_error_with_message, copy_test_table};
use crate::{
    Engine, KernelError, KernelResult, KernelResultIterator, Result, Snapshot, SnapshotRef, Version,
};

/// Reports a conflict at every commit version and keeps the default `get_winning_commits`.
struct ConflictOnlyCommitter;

impl Committer for ConflictOnlyCommitter {
    fn commit(
        &self,
        _engine: &dyn Engine,
        _actions: Box<dyn KernelResultIterator<FilteredEngineData> + '_>,
        commit_metadata: CommitMetadata,
    ) -> KernelResult<CommitResponse> {
        Ok(CommitResponse::Conflict {
            version: commit_metadata.version(),
        })
    }

    fn is_catalog_committer(&self) -> bool {
        false
    }

    fn publish(
        &self,
        _engine: &dyn Engine,
        _publish_metadata: PublishMetadata,
    ) -> KernelResult<()> {
        Ok(())
    }
}

/// Reports a conflict at every commit version and fails `get_winning_commits` with an IO error.
struct IoErrorListingCommitter;

impl Committer for IoErrorListingCommitter {
    fn commit(
        &self,
        engine: &dyn Engine,
        actions: Box<dyn KernelResultIterator<FilteredEngineData> + '_>,
        commit_metadata: CommitMetadata,
    ) -> KernelResult<CommitResponse> {
        ConflictOnlyCommitter.commit(engine, actions, commit_metadata)
    }

    fn get_winning_commits(
        &self,
        _engine: &dyn Engine,
        _table_root: &Url,
        _conflict_version: Version,
    ) -> KernelResult<WinningCommits> {
        Err(KernelError::IOError(std::io::Error::other(
            "simulated listing error",
        )))
    }

    fn is_catalog_committer(&self) -> bool {
        false
    }

    fn publish(
        &self,
        _engine: &dyn Engine,
        _publish_metadata: PublishMetadata,
    ) -> KernelResult<()> {
        Ok(())
    }
}

/// Writes each commit with a [`FileSystemCommitter`], and then reports an IO error for it.
struct LandThenFailCommitter;

impl Committer for LandThenFailCommitter {
    fn commit(
        &self,
        engine: &dyn Engine,
        actions: Box<dyn KernelResultIterator<FilteredEngineData> + '_>,
        commit_metadata: CommitMetadata,
    ) -> KernelResult<CommitResponse> {
        match FileSystemCommitter::new().commit(engine, actions, commit_metadata)? {
            CommitResponse::Committed { .. } => Err(KernelError::IOError(std::io::Error::other(
                "simulated error after the write",
            ))),
            response => Ok(response),
        }
    }

    fn get_winning_commits(
        &self,
        engine: &dyn Engine,
        table_root: &Url,
        conflict_version: Version,
    ) -> KernelResult<WinningCommits> {
        FileSystemCommitter::new().get_winning_commits(engine, table_root, conflict_version)
    }

    fn is_catalog_committer(&self) -> bool {
        false
    }

    fn publish(
        &self,
        _engine: &dyn Engine,
        _publish_metadata: PublishMetadata,
    ) -> KernelResult<()> {
        Ok(())
    }
}

/// Copies a small path-based table without deletion vectors. The table is at version 0.
fn setup_table() -> Result<(Arc<dyn Engine>, Url, TempDir)> {
    let (url, tempdir) = copy_test_table("table-without-dv-small")?;
    Ok((Arc::new(SyncEngine::new()), url, tempdir))
}

fn latest_snapshot(engine: &dyn Engine, url: &Url) -> Result<SnapshotRef> {
    Snapshot::builder_for(url.clone()).build(engine)
}

fn write_txn(
    engine: &dyn Engine,
    snapshot: &SnapshotRef,
    committer: Box<dyn Committer>,
) -> Result<Transaction> {
    Ok(snapshot
        .clone()
        .update_table(UpdateTableOperation::Write, "test-engine", true)
        .build(engine, committer)?)
}

/// Commits an empty write on the latest version of the table and returns its version.
fn commit_winner(engine: &dyn Engine, url: &Url) -> Result<Version> {
    let snapshot = latest_snapshot(engine, url)?;
    let committed = write_txn(engine, &snapshot, Box::new(FileSystemCommitter::new()))?
        .commit(engine)?
        .unwrap_committed();
    Ok(committed.commit_version())
}

/// Writes one raw commit file for each entry of `winners`, from version 1, with one action per
/// line. `OWN` in an action is replaced with `txn_id`.
fn write_raw_winners(url: &Url, winners: &[Vec<&str>], txn_id: &str) {
    let log_dir = url.to_file_path().unwrap().join("_delta_log");
    for (version, actions) in (1u64..).zip(winners) {
        let body = actions.join("\n").replace("OWN", txn_id);
        std::fs::write(log_dir.join(format!("{version:020}.json")), body).unwrap();
    }
}

// === get_winning_commits ===

#[test]
fn get_winning_commits_lists_the_winners_when_called() -> Result<()> {
    let (engine, url, _tempdir) = setup_table()?;
    let engine = engine.as_ref();
    let txn = write_txn(
        engine,
        &latest_snapshot(engine, &url)?,
        Box::new(FileSystemCommitter::new()),
    )?;
    assert_eq!(commit_winner(engine, &url)?, 1);
    let conflicted = txn.commit(engine)?.unwrap_conflicted();
    assert_eq!(conflicted.conflict_version(), 1);
    // A winner after the conflict is listed too: the call reads the log, not the commit result.
    assert_eq!(commit_winner(engine, &url)?, 2);

    let winners = conflicted.get_winning_commits(engine)?;

    assert_eq!((winners.start_version(), winners.end_version()), (1, 2));
    let commits: Vec<_> = winners
        .iter()
        .map(|winner| (winner.version, winner.log_path.file_meta().location.clone()))
        .collect();
    let expected: Vec<_> = (1..=2)
        .map(|version| (version, url.join(&format!("_delta_log/{version:020}.json"))))
        .map(|(version, location)| (version, location.unwrap()))
        .collect();
    assert_eq!(commits, expected);
    Ok(())
}

#[rstest]
#[case::unsupported(Box::new(ConflictOnlyCommitter), |error: &KernelError| {
    matches!(error, KernelError::Unsupported(message)
        if message.contains("does not support winning commit discovery"))
})]
#[case::io(Box::new(IoErrorListingCommitter), |error: &KernelError| {
    matches!(error, KernelError::IOError(_))
})]
fn get_winning_commits_returns_the_committer_error_unchanged(
    #[case] committer: Box<dyn Committer>,
    #[case] is_expected: fn(&KernelError) -> bool,
) -> Result<()> {
    let (engine, url, _tempdir) = setup_table()?;
    let engine = engine.as_ref();
    let txn = write_txn(engine, &latest_snapshot(engine, &url)?, committer)?;
    let conflicted = txn.commit(engine)?.unwrap_conflicted();

    let error = conflicted.get_winning_commits(engine).unwrap_err();

    assert!(is_expected(&error), "unexpected error: {error}");
    Ok(())
}

// === find_landed_attempt ===

const OTHER_TXN: &str = r#"{"commitInfo":{"txnId":"other"}}"#;
const OWN_TXN: &str = r#"{"commitInfo":{"txnId":"OWN"}}"#;

#[rstest]
#[case::own_txn_id_in_the_second_winner(vec![vec![OTHER_TXN], vec![OWN_TXN]], Ok(Some(2)))]
#[case::other_txn_ids(
    vec![vec![OTHER_TXN], vec![r#"{"commitInfo":{"txnId":"third"}}"#]],
    Ok(None)
)]
#[case::no_txn_id(
    vec![vec![r#"{"txn":{"appId":"app","version":1}}"#], vec![r#"{"commitInfo":{}}"#]],
    Ok(None)
)]
#[case::own_and_other_txn_id_in_one_winner(
    vec![vec![OTHER_TXN, OWN_TXN]],
    Err("holds this txnId and another txnId")
)]
fn find_landed_attempt_matches_the_txn_id_of_each_winner(
    #[case] winners: Vec<Vec<&str>>,
    #[case] expected: KernelResult<Option<Version>, &str>,
) -> Result<()> {
    let (engine, url, _tempdir) = setup_table()?;
    let engine = engine.as_ref();
    let txn = write_txn(
        engine,
        &latest_snapshot(engine, &url)?,
        Box::new(FileSystemCommitter::new()),
    )?;
    write_raw_winners(&url, &winners, &txn.state.txn_id);
    let conflicted = txn.commit(engine)?.unwrap_conflicted();
    let winners = conflicted.get_winning_commits(engine)?;

    let landed = conflicted.find_landed_attempt(engine, &winners);

    match expected {
        Ok(version) => assert_eq!(landed?, version),
        Err(message) => assert_result_error_with_message(landed, message),
    }
    Ok(())
}

#[test]
fn find_landed_attempt_finds_an_attempt_whose_commit_call_failed() -> Result<()> {
    let (engine, url, _tempdir) = setup_table()?;
    let engine = engine.as_ref();
    let txn = write_txn(
        engine,
        &latest_snapshot(engine, &url)?,
        Box::new(LandThenFailCommitter),
    )?;
    let CommitResult::Retryable(retryable) = txn.commit(engine)? else {
        panic!("expected a retryable result");
    };
    let conflicted = retryable.transaction.commit(engine)?.unwrap_conflicted();
    assert_eq!(conflicted.conflict_version(), 1);
    let winners = conflicted.get_winning_commits(engine)?;

    // The first attempt wrote version 1 with the txnId that the retry also uses.
    assert_eq!(conflicted.find_landed_attempt(engine, &winners)?, Some(1));
    Ok(())
}
