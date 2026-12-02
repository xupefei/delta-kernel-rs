//! An engine-run OCC retry loop on a real table, through the conflict APIs of
//! `ConflictedTransaction`.
//!
//! Kernel runs no conflict check. The loop below lists the winners, stops at a landed attempt,
//! runs its own conflict check, and retries on a rebased transaction with its rows staged again.

use std::sync::Arc;

use delta_kernel::arrow::array::{AsArray as _, Int32Array, RecordBatch};
use delta_kernel::arrow::datatypes::Int32Type;
use delta_kernel::committer::{
    CommitMetadata, CommitResponse, Committer, FileSystemCommitter, PublishMetadata, WinningCommits,
};
use delta_kernel::engine::arrow_conversion::TryIntoArrow as _;
use delta_kernel::engine::arrow_data::ArrowEngineData;
use delta_kernel::schema::{DataType, StructField};
use delta_kernel::transaction::{CommitResult, Transaction, UpdateTableOperation, WinnerChanges};
use delta_kernel::{
    Engine, FilteredEngineData, KernelError, KernelResult, KernelResultIterator, Snapshot,
    SnapshotRef, Version,
};
use rstest::rstest;
use test_utils::delta_kernel_default_engine::DefaultEngine;
use test_utils::delta_kernel_default_engine::executor::tokio::TokioBackgroundExecutor;
use test_utils::{create_table_and_load_snapshot, insert_data, read_scan, test_table_setup};
use url::Url;

use crate::common::write_utils::get_simple_int_schema;

type TestEngine = DefaultEngine<TokioBackgroundExecutor>;
type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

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

#[derive(Debug, PartialEq)]
enum Outcome {
    /// This loop committed the transaction at the version.
    Committed(Version),
    /// An earlier attempt of the transaction landed at the version.
    Landed(Version),
    /// The winner at the version conflicts with the transaction.
    Conflict(Version),
}

/// What another writer commits after the transaction reads the table.
enum OtherCommit {
    /// No other writer commits.
    Nothing,
    /// Appends the row 10.
    Append,
    /// Adds a column, so the commit has a `metaData` action.
    AddColumn,
}

/// The engine's commit loop for a blind append of `rows`, with a bounded number of attempts.
async fn commit_append_with_retries(
    engine: &Arc<TestEngine>,
    mut txn: Transaction,
    rows: &[i32],
) -> TestResult<Outcome> {
    stage_rows(engine, &mut txn, rows).await?;
    for _ in 0..3 {
        let conflicted = match txn.commit(engine.as_ref())? {
            CommitResult::Committed(committed) => {
                return Ok(Outcome::Committed(committed.commit_version()));
            }
            CommitResult::Retryable(retryable) => {
                txn = retryable.transaction;
                continue;
            }
            CommitResult::Conflicted(conflicted) => conflicted,
        };
        let winners = conflicted.get_winning_commits(engine.as_ref())?;
        if let Some(version) = conflicted.find_landed_attempt(engine.as_ref(), &winners)? {
            return Ok(Outcome::Landed(version));
        }
        let changes = conflicted.winner_changes(engine.as_ref(), &winners)?;
        if let Some(winner) = changes
            .iter()
            .find(|winner| conflicts_with_blind_append(winner))
        {
            return Ok(Outcome::Conflict(winner.version));
        }
        txn = conflicted.get_rebaseable(engine.as_ref(), &winners)?;
        stage_rows(engine, &mut txn, rows).await?;
    }
    Err("the append did not commit in 3 attempts".into())
}

/// The engine's own conflict check: a blind append conflicts with a winner that changes the
/// metadata or the protocol.
fn conflicts_with_blind_append(winner: &WinnerChanges) -> bool {
    winner.changes_metadata || winner.changes_protocol
}

async fn stage_rows(engine: &TestEngine, txn: &mut Transaction, rows: &[i32]) -> TestResult {
    let schema = Arc::new(get_simple_int_schema().as_ref().try_into_arrow()?);
    let batch = RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(rows.to_vec()))])?;
    let write_context = txn.write_state()?.write_context_builder().build()?;
    let add_files = engine
        .write_parquet(&ArrowEngineData::new(batch), &write_context)
        .await?;
    txn.add_files(add_files);
    Ok(())
}

fn blind_append(
    engine: &TestEngine,
    snapshot: &SnapshotRef,
    committer: Box<dyn Committer>,
) -> TestResult<Transaction> {
    Ok(snapshot
        .clone()
        .update_table(UpdateTableOperation::Write, "test-engine", true)
        .with_blind_append()
        .build(engine, committer)?)
}

fn sorted_rows(engine: &Arc<TestEngine>, url: &Url) -> TestResult<Vec<i32>> {
    let snapshot = Snapshot::builder_for(url.clone()).build(engine.as_ref())?;
    let scan = snapshot.scan_builder().build()?;
    let mut rows: Vec<i32> = read_scan(&scan, engine.clone())?
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_primitive::<Int32Type>()
                .values()
                .to_vec()
        })
        .collect();
    rows.sort();
    Ok(rows)
}

#[rstest]
#[case::winning_append(
    Box::new(FileSystemCommitter::new()),
    OtherCommit::Append,
    Outcome::Committed(2),
    vec![1, 2, 10]
)]
#[case::winning_metadata_change(
    Box::new(FileSystemCommitter::new()),
    OtherCommit::AddColumn,
    Outcome::Conflict(1),
    vec![]
)]
#[case::landed_attempt(
    Box::new(LandThenFailCommitter),
    OtherCommit::Nothing,
    Outcome::Landed(1),
    vec![1, 2]
)]
#[tokio::test]
async fn engine_loop_commits_an_append_at_most_once(
    #[case] committer: Box<dyn Committer>,
    #[case] other_commit: OtherCommit,
    #[case] expected_outcome: Outcome,
    #[case] expected_rows: Vec<i32>,
) -> TestResult {
    let (_tempdir, table_path, engine) = test_table_setup()?;
    let snapshot =
        create_table_and_load_snapshot(&table_path, get_simple_int_schema(), engine.as_ref(), &[])?;
    let url = snapshot.table_root().clone();
    let txn = blind_append(&engine, &snapshot, committer)?;
    match other_commit {
        OtherCommit::Nothing => {}
        OtherCommit::Append => {
            let rows = vec![Arc::new(Int32Array::from(vec![10])) as _];
            insert_data(snapshot, &engine, rows)
                .await?
                .unwrap_committed();
        }
        OtherCommit::AddColumn => {
            snapshot
                .update_table(UpdateTableOperation::AlterTable, "test-engine", false)
                .add_column(StructField::nullable("extra", DataType::INTEGER))
                .build(engine.as_ref(), Box::new(FileSystemCommitter::new()))?
                .commit(engine.as_ref())?
                .unwrap_committed();
        }
    }

    let outcome = commit_append_with_retries(&engine, txn, &[1, 2]).await?;

    assert_eq!(outcome, expected_outcome);
    assert_eq!(sorted_rows(&engine, &url)?, expected_rows);
    Ok(())
}
