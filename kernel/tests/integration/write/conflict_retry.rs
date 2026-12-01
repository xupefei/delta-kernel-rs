//! An engine-run OCC retry loop on a real table, through the public conflict APIs.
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
use delta_kernel::transaction::{CommitResult, Transaction, UpdateTableOperation};
use delta_kernel::{
    Engine, FilteredEngineData, KernelError, KernelResult, KernelResultIterator, Snapshot,
    SnapshotRef, Version,
};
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
        if winners_conflict_with_blind_append(&winners)? {
            return Err("a winner conflicts with the append".into());
        }
        txn = conflicted.get_rebaseable(engine.as_ref(), &winners)?;
        stage_rows(engine, &mut txn, rows).await?;
    }
    Err("the append did not commit in 3 attempts".into())
}

/// The engine's own conflict check: a blind append conflicts only with a winner that changes the
/// metadata or the protocol.
fn winners_conflict_with_blind_append(winners: &WinningCommits) -> TestResult<bool> {
    for winner in winners {
        let path = winner.log_path.file_meta().location.to_file_path().unwrap();
        for line in std::fs::read_to_string(path)?.lines() {
            let action: serde_json::Value = serde_json::from_str(line)?;
            if action.get("metaData").is_some() || action.get("protocol").is_some() {
                return Ok(true);
            }
        }
    }
    Ok(false)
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

#[tokio::test]
async fn engine_loop_rebases_an_append_after_a_winning_append() -> TestResult {
    let (_tempdir, table_path, engine) = test_table_setup()?;
    let snapshot =
        create_table_and_load_snapshot(&table_path, get_simple_int_schema(), engine.as_ref(), &[])?;
    let url = snapshot.table_root().clone();
    let txn = blind_append(&engine, &snapshot, Box::new(FileSystemCommitter::new()))?;
    let winner = vec![Arc::new(Int32Array::from(vec![10])) as _];
    insert_data(snapshot, &engine, winner)
        .await?
        .unwrap_committed();

    let outcome = commit_append_with_retries(&engine, txn, &[1, 2]).await?;

    assert_eq!(outcome, Outcome::Committed(2));
    assert_eq!(sorted_rows(&engine, &url)?, vec![1, 2, 10]);
    Ok(())
}

#[tokio::test]
async fn engine_loop_stops_at_an_attempt_that_landed_before_its_error() -> TestResult {
    let (_tempdir, table_path, engine) = test_table_setup()?;
    let snapshot =
        create_table_and_load_snapshot(&table_path, get_simple_int_schema(), engine.as_ref(), &[])?;
    let url = snapshot.table_root().clone();
    let txn = blind_append(&engine, &snapshot, Box::new(LandThenFailCommitter))?;

    let outcome = commit_append_with_retries(&engine, txn, &[1, 2]).await?;

    assert_eq!(outcome, Outcome::Landed(1));
    assert_eq!(sorted_rows(&engine, &url)?, vec![1, 2]);
    Ok(())
}
