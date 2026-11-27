//! Declarative commit scenarios on a table with deletion vectors and row tracking.
//!
//! The base table has one file `f` of 10 rows, where row `i` has `id = i`. The deletion vector of
//! `f` deletes row 2. A transaction reads the snapshot it is built on.
//!
//! A retry is the same `Transaction` value, with its `txnId`. A transaction built again on a
//! newer snapshot is a new transaction, with a new `txnId`. Some scenarios build a new transaction
//! that stages the relations of an earlier one.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use ::test_utils::add_commit;
use futures::executor::block_on;
use rstest::rstest;
use serde_json::{Value, json};
use tempfile::TempDir;
use url::Url;

use super::test_utils::{
    ConflictCommitter, assert_no_version_written, assert_nothing_staged, commit_actions,
    create_test_table, create_test_table_with, declarative_append, declarative_append_with,
    deleted_rows, imperative_append, inline_dv, removes_ref, stage_add, stage_deleted_rows,
    stage_deleted_rows_with_overlap, stage_new_dv, stage_scan_rows, table_files,
};
use crate::actions::deletion_vector::DeletionVectorDescriptor;
use crate::committer::{
    CommitMetadata, CommitResponse, Committer, FileSystemCommitter, PublishMetadata,
};
use crate::engine::DelegatingEngine;
use crate::engine::sync::SyncEngine;
use crate::engine::sync::plan::{ScopedSyncPlanExecutor, SyncPlanExecutor};
use crate::expressions::column_name;
use crate::object_store::local::LocalFileSystem;
use crate::plans::ir::nodes::Operator;
use crate::plans::{Operation, PlanExecutor, PlanResult, RelationRef};
use crate::schema::schema_ref;
use crate::snapshot::Snapshot;
use crate::transaction::data_layout::DataLayout;
use crate::transaction::{
    CommitFailure, CommitResult, Declarative, Transaction, UpdateTable, UpdateTableOperation,
};
use crate::unit_test_utils::{assert_result_error_with_message, copy_test_table};
use crate::{
    Engine, Error, FilteredEngineData, KernelError, KernelResult, KernelResultIterator, Result,
    Version,
};

/// A committer that implements only `commit`. Its declarative commits use the trait's default
/// `commit_declarative`.
struct ImperativeOnlyCommitter {
    inner: FileSystemCommitter,
}

impl Committer for ImperativeOnlyCommitter {
    fn commit(
        &self,
        engine: &dyn Engine,
        actions: Box<dyn KernelResultIterator<FilteredEngineData> + '_>,
        commit_metadata: CommitMetadata,
    ) -> KernelResult<CommitResponse> {
        self.inner.commit(engine, actions, commit_metadata)
    }

    fn is_catalog_committer(&self) -> bool {
        self.inner.is_catalog_committer()
    }

    fn publish(&self, engine: &dyn Engine, publish_metadata: PublishMetadata) -> KernelResult<()> {
        self.inner.publish(engine, publish_metadata)
    }
}

/// A change to `f` that a later commit of `f` can reject with `FileGone`.
#[derive(Clone)]
enum ChangeToF {
    Remove(RelationRef),
    DvUpdate {
        new_dvs: RelationRef,
        existing_files: RelationRef,
    },
}

impl ChangeToF {
    /// Stages this change on `txn`.
    fn stage(&self, txn: &mut Transaction<UpdateTable, Declarative>) {
        match self {
            Self::Remove(files) => txn.remove_files_ref(files.clone()),
            Self::DvUpdate {
                new_dvs,
                existing_files,
            } => txn.update_deletion_vectors_ref(new_dvs.clone(), existing_files.clone()),
        }
    }
}

/// Commits a deletion vector of `f` that deletes `rows`, on the latest snapshot of the table at
/// `url`.
fn commit_f_deletion_vector(
    url: &Url,
    engine: &SyncEngine,
    executor: &ScopedSyncPlanExecutor,
    rows: &[u64],
) -> Result<()> {
    let snapshot = Snapshot::builder_for(url.clone()).build(engine)?;
    let mut dv = declarative_append(url, engine)?;
    dv.ack_row_tracking_preservation();
    dv.update_deletion_vectors_ref(
        stage_new_dv(executor, "f", &inline_dv(rows)?)?,
        stage_scan_rows(executor, engine, &snapshot)?,
    );
    dv.commit_declarative(engine, executor)?.unwrap_committed();
    Ok(())
}

/// The add action of `path` in commit `version`.
fn add_of(url: &Url, version: u64, path: &str) -> Result<Value> {
    commit_actions(url, version, "add")?
        .into_iter()
        .find(|add| add["path"] == path)
        .ok_or_else(|| {
            KernelError::generic(format!("Commit {version} has no add of {path}")).into()
        })
}

/// Commits an add of `f` of 10 rows, at the version after the table's latest version.
fn add_file_f(url: &Url, engine: &SyncEngine, executor: &ScopedSyncPlanExecutor) -> Result<()> {
    let mut add = declarative_append(url, engine)?;
    let stats_schema = add.stats_schema()?;
    add.add_files_ref(stage_add(executor, &stats_schema, "f", 10, Some(10))?);
    add.commit_declarative(engine, executor)?.unwrap_committed();
    Ok(())
}

/// Creates the base table at version 2. Version 1 adds `f`, and version 2 gives `f` the deletion
/// vector {2}.
fn base_table(engine: &SyncEngine, executor: &ScopedSyncPlanExecutor) -> Result<(Url, TempDir)> {
    base_table_with(&[], engine, executor)
}

/// Like [`base_table`], with the table properties `extra` added.
fn base_table_with(
    extra: &[(&str, &str)],
    engine: &SyncEngine,
    executor: &ScopedSyncPlanExecutor,
) -> Result<(Url, TempDir)> {
    let mut properties = vec![
        ("delta.enableDeletionVectors", "true"),
        ("delta.enableRowTracking", "true"),
    ];
    properties.extend_from_slice(extra);
    let (url, dir) = create_test_table(&properties)?;
    add_file_f(&url, engine, executor)?;
    commit_f_deletion_vector(&url, engine, executor, &[2])?;

    assert_eq!(deleted_rows(&url, engine, "f")?, vec![2]);
    Ok((url, dir))
}

/// Writes a metadata commit at `version` of the table at `url`. It copies the metadata of version
/// 0 and sets the configuration `properties`. Kernel rejects these properties in an ALTER TABLE, so
/// the commit is written directly.
fn write_table_properties(url: &Url, version: Version, properties: &[(&str, &str)]) -> Result<()> {
    let mut metadata = commit_actions(url, 0, "metaData")?
        .into_iter()
        .next()
        .ok_or_else(|| KernelError::generic("Version 0 has no metaData action"))?;
    for (key, value) in properties {
        metadata["configuration"][*key] = json!(value);
    }
    let store = LocalFileSystem::new();
    let body = json!({"metaData": metadata}).to_string();
    block_on(add_commit(url.as_str(), &store, version, body))
        .map_err(|e| KernelError::generic(e.to_string()))?;
    Ok(())
}

#[test]
fn first_attempt_replaces_the_deletion_vector_and_commits() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let snapshot = Snapshot::builder_for(url.clone()).build(&engine)?;

    let mut txn = declarative_append(&url, &engine)?;
    txn.ack_row_tracking_preservation();
    txn.update_deletion_vectors_ref(
        stage_new_dv(&executor, "f", &inline_dv(&[2, 5, 7])?)?,
        stage_scan_rows(&executor, &engine, &snapshot)?,
    );
    txn.commit_declarative(&engine, &executor)?
        .unwrap_committed();

    assert_eq!(deleted_rows(&url, &engine, "f")?, vec![2, 5, 7]);
    Ok(())
}

#[rstest]
#[case::dv_update(false)]
#[case::remove(true)]
fn winner_removal_of_a_file_fails_a_later_change_to_it_with_file_gone(
    #[case] stages_remove: bool,
) -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    // The transaction reads `f` at version 2, before the winner removes it.
    let read_snapshot = Snapshot::builder_for(url.clone()).build(&engine)?;
    let change = if stages_remove {
        ChangeToF::Remove(removes_ref(&executor, &["f"])?)
    } else {
        ChangeToF::DvUpdate {
            new_dvs: stage_new_dv(&executor, "f", &inline_dv(&[2, 5, 7])?)?,
            existing_files: stage_scan_rows(&executor, &engine, &read_snapshot)?,
        }
    };
    let mut txn = declarative_append(&url, &engine)?;
    txn.ack_row_tracking_preservation();
    change.stage(&mut txn);

    // A winner removes `f` at version 3.
    let mut winner = imperative_append(&url, &engine)?;
    winner.ack_row_tracking_preservation();
    for metadata in read_snapshot
        .scan_builder()
        .build()?
        .scan_metadata(&engine)?
    {
        winner.remove_files(metadata?.scan_files);
    }
    winner.commit(&engine)?.unwrap_committed();

    let CommitResult::Conflicted(conflicted) = txn.commit_declarative(&engine, &executor)? else {
        return Err(KernelError::generic("Expected a conflicted commit").into());
    };
    assert_eq!(conflicted.conflict_version(), 3);
    assert_eq!(conflicted.winning_commits().start_version(), 3);

    // A transaction built on version 3, where `f` is gone, stages the same change.
    let mut rebuilt = declarative_append(&url, &engine)?;
    rebuilt.ack_row_tracking_preservation();
    change.stage(&mut rebuilt);
    let CommitResult::Failed(failure) = rebuilt.commit_declarative(&engine, &executor)? else {
        return Err(KernelError::generic("Expected a failed commit").into());
    };
    assert_eq!(
        failure,
        CommitFailure::FileGone {
            file_id: "f".to_string()
        }
    );
    assert_no_version_written(&url, 4)
}

#[test]
fn restoring_a_row_after_a_winner_deletes_another_fails_a_rebuilt_transaction_with_cannot_rebase()
-> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    // The transaction reads `f` at version 2, where its deletion vector deletes row 2.
    let read_files = stage_scan_rows(
        &executor,
        &engine,
        &Snapshot::builder_for(url.clone()).build(&engine)?,
    )?;
    // The transaction restores row 2, so its new deletion vector deletes no rows.
    let restored = stage_new_dv(&executor, "f", &inline_dv(&[])?)?;

    let mut txn = declarative_append(&url, &engine)?;
    txn.ack_row_tracking_preservation();
    txn.update_deletion_vectors_ref(restored.clone(), read_files.clone());

    // The winner deletes row 3 at version 3.
    commit_f_deletion_vector(&url, &engine, &executor, &[2, 3])?;

    let CommitResult::Conflicted(_) = txn.commit_declarative(&engine, &executor)? else {
        return Err(KernelError::generic("Expected a conflicted commit").into());
    };

    // A transaction built on version 3 stages the same deletion vector and reads.
    let mut rebuilt = declarative_append(&url, &engine)?;
    rebuilt.ack_row_tracking_preservation();
    rebuilt.update_deletion_vectors_ref(restored, read_files);
    let CommitResult::Failed(failure) = rebuilt.commit_declarative(&engine, &executor)? else {
        return Err(KernelError::generic("Expected a failed commit").into());
    };
    assert_eq!(
        failure,
        CommitFailure::CannotRebase {
            file_id: "f".to_string()
        }
    );
    assert_eq!(deleted_rows(&url, &engine, "f")?, vec![2, 3]);
    assert_no_version_written(&url, 4)
}

#[test]
fn file_added_with_a_dv_update_after_a_winner_gets_row_ids_above_the_winner() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;

    // The transaction is built on version 2. It adds `t` of 3 rows and changes the deletion
    // vector of `f` to {2, 5}.
    let snapshot = Snapshot::builder_for(url.clone()).build(&engine)?;
    let mut txn = declarative_append(&url, &engine)?;
    txn.ack_row_tracking_preservation();
    let stats_schema = txn.stats_schema()?;
    let add_t = stage_add(&executor, &stats_schema, "t", 10, Some(3))?;
    let dv_f = stage_new_dv(&executor, "f", &inline_dv(&[2, 5])?)?;
    let read_f = stage_scan_rows(&executor, &engine, &snapshot)?;
    txn.add_files_ref(add_t.clone());
    txn.update_deletion_vectors_ref(dv_f.clone(), read_f.clone());

    // A winner adds `w` of 5 rows at version 3. Its row IDs are 10 to 14.
    let mut winner = declarative_append(&url, &engine)?;
    let winner_stats = winner.stats_schema()?;
    winner.add_files_ref(stage_add(&executor, &winner_stats, "w", 10, Some(5))?);
    winner
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();

    let CommitResult::Conflicted(conflicted) = txn.commit_declarative(&engine, &executor)? else {
        return Err(KernelError::generic("Expected a conflicted commit").into());
    };
    assert_eq!(conflicted.conflict_version(), 3);

    // A transaction built on version 3 stages the same relations. The high-water mark is 14 after
    // the winner, so `t` starts at 15.
    let mut rebuilt = declarative_append(&url, &engine)?;
    rebuilt.ack_row_tracking_preservation();
    rebuilt.add_files_ref(add_t);
    rebuilt.update_deletion_vectors_ref(dv_f, read_f);
    rebuilt
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();

    assert_eq!(add_of(&url, 3, "w")?["baseRowId"], 10);
    assert_eq!(add_of(&url, 4, "t")?["baseRowId"], 15);

    let original = add_of(&url, 1, "f")?;
    let rewritten = add_of(&url, 4, "f")?;
    assert_eq!(rewritten["baseRowId"], original["baseRowId"]);
    assert_eq!(
        rewritten["defaultRowCommitVersion"],
        original["defaultRowCommitVersion"]
    );
    assert_eq!(deleted_rows(&url, &engine, "f")?, vec![2, 5]);
    Ok(())
}

/// A table, or a committer, that a declarative commit rejects.
#[derive(Debug, Clone, Copy)]
enum Rejected {
    /// An append-only table, with a deletion vector update of `f`.
    AppendOnlyDvUpdate,
    /// A change data feed table, with an add and a remove.
    ChangeDataFeedAddAndRemove,
    /// An Iceberg compatible V3 table, with a remove of `f`.
    IcebergV3Remove,
    /// A clustered table, with an add that has no clustering statistics.
    ClusteredAddWithoutStats,
    /// A committer that does not override `commit_declarative`.
    DefaultCommitDeclarative,
}

#[rstest]
#[case::append_only_dv_update(
    Rejected::AppendOnlyDvUpdate,
    "Append-only table cannot change the deletion vector"
)]
#[case::change_data_feed_add_and_remove(
    Rejected::ChangeDataFeedAddAndRemove,
    "Cannot add and remove data in the same transaction when Change Data Feed is enabled"
)]
#[case::iceberg_compat_v3_remove(
    Rejected::IcebergV3Remove,
    "Remove actions are not yet supported on tables with icebergCompatV3 enabled"
)]
#[case::clustered_add_without_statistics(
    Rejected::ClusteredAddWithoutStats,
    "is missing statistics"
)]
#[case::committer_without_commit_declarative(
    Rejected::DefaultCommitDeclarative,
    "This committer does not support declarative commits"
)]
fn rejected_commit_fails_with_its_error_and_writes_nothing(
    #[case] rejected: Rejected,
    #[case] message: &str,
) -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = match rejected {
        Rejected::AppendOnlyDvUpdate => create_test_table(&[
            ("delta.appendOnly", "true"),
            ("delta.enableDeletionVectors", "true"),
        ])?,
        Rejected::ChangeDataFeedAddAndRemove => {
            create_test_table(&[("delta.enableChangeDataFeed", "true")])?
        }
        Rejected::IcebergV3Remove => create_test_table(&[
            ("delta.enableIcebergCompatV3", "true"),
            ("delta.columnMapping.mode", "name"),
        ])?,
        Rejected::ClusteredAddWithoutStats => create_test_table_with(
            schema_ref! { nullable "id": LONG },
            DataLayout::clustered(["id"]),
            &[],
        )?,
        Rejected::DefaultCommitDeclarative => create_test_table(&[])?,
    };
    if matches!(
        rejected,
        Rejected::AppendOnlyDvUpdate
            | Rejected::ChangeDataFeedAddAndRemove
            | Rejected::IcebergV3Remove
    ) {
        add_file_f(&url, &engine, &executor)?;
    }

    let snapshot = Snapshot::builder_for(url.clone()).build(&engine)?;
    let next_version = snapshot.version() + 1;
    let mut txn = match rejected {
        Rejected::DefaultCommitDeclarative => declarative_append_with(
            &url,
            &engine,
            Box::new(ImperativeOnlyCommitter {
                inner: FileSystemCommitter::new(),
            }),
        )?,
        _ => declarative_append(&url, &engine)?,
    };
    txn.ack_row_tracking_preservation();
    let stats_schema = txn.stats_schema()?;
    txn.add_files_ref(stage_add(&executor, &stats_schema, "a", 10, Some(1))?);
    match rejected {
        Rejected::AppendOnlyDvUpdate => txn.update_deletion_vectors_ref(
            stage_new_dv(&executor, "f", &inline_dv(&[2, 5])?)?,
            stage_scan_rows(&executor, &engine, &snapshot)?,
        ),
        Rejected::ChangeDataFeedAddAndRemove | Rejected::IcebergV3Remove => {
            txn.remove_files_ref(removes_ref(&executor, &["f"])?)
        }
        Rejected::ClusteredAddWithoutStats | Rejected::DefaultCommitDeclarative => {}
    }

    assert_result_error_with_message(txn.commit_declarative(&engine, &executor), message);
    assert_no_version_written(&url, next_version)
}

#[test]
fn row_deletes_merge_into_the_deletion_vector_and_keep_the_row_ids_of_the_file() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let before = add_of(&url, 2, "f")?;

    stage_row_deletes_of_f_as(&url, &engine, &executor, OverlapColumn::Absent)?
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();

    assert_eq!(deleted_rows(&url, &engine, "f")?, vec![2, 5, 7]);
    let removes = commit_actions(&url, 3, "remove")?;
    assert_eq!(removes.len(), 1);
    assert_eq!(removes[0]["path"], "f");
    let adds = commit_actions(&url, 3, "add")?;
    assert_eq!(adds.len(), 1);
    assert_eq!(adds[0]["path"], "f");

    let after = add_of(&url, 3, "f")?;
    assert_eq!(after["baseRowId"], before["baseRowId"]);
    assert_eq!(
        after["defaultRowCommitVersion"],
        before["defaultRowCommitVersion"]
    );
    let stats = after["stats"]
        .as_str()
        .ok_or_else(|| KernelError::generic("The add has no stats string"))?;
    let stats: Value =
        serde_json::from_str(stats).map_err(|e| KernelError::generic(e.to_string()))?;
    assert_eq!(stats["tightBounds"], false);
    Ok(())
}

/// The shape of the rows of a row delete in a test.
#[derive(Clone, Copy, Debug, PartialEq)]
enum OverlapColumn {
    /// The two-column shape, without `fail_on_overlap`.
    Absent,
    /// The three-column shape, with `fail_on_overlap` NULL.
    Null,
    /// The three-column shape, with `fail_on_overlap` true.
    True,
    /// The three-column shape, with `fail_on_overlap` false.
    False,
}

impl OverlapColumn {
    /// Whether an overlap with the deletion vector fails the commit.
    fn fails_on_overlap(self) -> bool {
        self != Self::False
    }
}

/// Starts a transaction on the latest snapshot of the table at `url`, and stages the deletion of
/// rows 5 and 7 of `f` in the shape of `column`.
fn stage_row_deletes_of_f_as(
    url: &Url,
    engine: &SyncEngine,
    executor: &ScopedSyncPlanExecutor,
    column: OverlapColumn,
) -> Result<Transaction<UpdateTable, Declarative>> {
    let mut txn = declarative_append(url, engine)?;
    txn.ack_row_tracking_preservation();
    stage_rows_5_and_7_of_f(&mut txn, executor, column)?;
    Ok(txn)
}

/// Stages the deletion of rows 5 and 7 of `f` on `txn`, in the shape of `column`.
fn stage_rows_5_and_7_of_f(
    txn: &mut Transaction<UpdateTable, Declarative>,
    executor: &ScopedSyncPlanExecutor,
    column: OverlapColumn,
) -> Result<()> {
    let rows = match column {
        OverlapColumn::Absent => stage_deleted_rows(executor, "f", &[5, 7])?,
        OverlapColumn::Null => stage_deleted_rows_with_overlap(executor, "f", &[5, 7], None)?,
        OverlapColumn::True => stage_deleted_rows_with_overlap(executor, "f", &[5, 7], Some(true))?,
        OverlapColumn::False => {
            stage_deleted_rows_with_overlap(executor, "f", &[5, 7], Some(false))?
        }
    };
    txn.delete_rows_ref(rows);
    Ok(())
}

/// A row delete of a row that is already deleted fails with `Overlap` and writes nothing, unless
/// `fail_on_overlap` is false. Then it merges the row. A winner sets the deletion vector of `f` in
/// each case. If T read `f` before that winner, the commit conflicts, and the retry runs on a
/// transaction from `get_rebaseable`.
#[rstest]
#[case::deletion_vector_already_deletes_the_row(&[2, 5, 8], false, OverlapColumn::Absent)]
#[case::winner_deletes_the_row_after_t_reads(&[2, 5], true, OverlapColumn::Absent)]
#[case::null_fail_on_overlap(&[2, 5, 8], false, OverlapColumn::Null)]
#[case::true_fail_on_overlap_after_winner(&[2, 5], true, OverlapColumn::True)]
#[case::false_fail_on_overlap(&[2, 5, 8], false, OverlapColumn::False)]
#[case::false_fail_on_overlap_after_winner(&[2, 5], true, OverlapColumn::False)]
fn row_delete_of_a_deleted_row_depends_on_fail_on_overlap(
    #[case] deleted_before_retry: &[u64],
    #[case] t_reads_before_winner: bool,
    #[case] column: OverlapColumn,
) -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let stale = if t_reads_before_winner {
        Some(stage_row_deletes_of_f_as(&url, &engine, &executor, column)?)
    } else {
        None
    };
    commit_f_deletion_vector(&url, &engine, &executor, deleted_before_retry)?;
    let mut retry = match stale {
        Some(stale) => {
            let CommitResult::Conflicted(conflicted) =
                stale.commit_declarative(&engine, &executor)?
            else {
                return Err(KernelError::generic("Expected a conflicted commit").into());
            };
            conflicted.get_rebaseable()?
        }
        None => {
            let mut txn = declarative_append(&url, &engine)?;
            txn.ack_row_tracking_preservation();
            txn
        }
    };
    stage_rows_5_and_7_of_f(&mut retry, &executor, column)?;

    if column.fails_on_overlap() {
        let CommitResult::Failed(failure) = retry.commit_declarative(&engine, &executor)? else {
            return Err(KernelError::generic("Expected a failed commit").into());
        };
        assert_eq!(
            failure,
            CommitFailure::Overlap {
                file_id: "f".to_string()
            }
        );
        assert_eq!(deleted_rows(&url, &engine, "f")?, deleted_before_retry);
        assert_no_version_written(&url, 4)
    } else {
        retry
            .commit_declarative(&engine, &executor)?
            .unwrap_committed();
        let mut merged = deleted_before_retry.to_vec();
        merged.extend([5, 7]);
        merged.sort_unstable();
        merged.dedup();
        assert_eq!(deleted_rows(&url, &engine, "f")?, merged);
        Ok(())
    }
}

/// A winner deletes rows 5 and 7 of `f` after T reads it. The retry stages the same rows with
/// `fail_on_overlap` false, so the merge changes no row of `f`. The commit has no remove or add of
/// `f`, and writes no deletion vector file.
#[test]
fn row_delete_of_rows_that_a_winner_deleted_commits_with_no_deletion_vector_update() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let stale = stage_row_deletes_of_f_as(&url, &engine, &executor, OverlapColumn::False)?;
    commit_f_deletion_vector(&url, &engine, &executor, &[2, 5, 7])?;
    let CommitResult::Conflicted(conflicted) = stale.commit_declarative(&engine, &executor)? else {
        return Err(KernelError::generic("Expected a conflicted commit").into());
    };
    let mut retry = conflicted.get_rebaseable()?;
    stage_rows_5_and_7_of_f(&mut retry, &executor, OverlapColumn::False)?;
    let before = table_files(&url)?;

    let committed = retry
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();

    assert_eq!(committed.commit_version(), 4);
    assert!(commit_actions(&url, 4, "remove")?.is_empty());
    assert!(commit_actions(&url, 4, "add")?.is_empty());
    let mut expected = before;
    expected.push(format!("_delta_log/{:020}.json", 4));
    expected.sort();
    assert_eq!(table_files(&url)?, expected);
    assert_eq!(deleted_rows(&url, &engine, "f")?, vec![2, 5, 7]);
    Ok(())
}

#[test]
fn row_deletes_extend_a_small_deletion_vector_written_by_another_engine() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = copy_test_table("table-with-dv-small")?;
    let file = "part-00000-fae5310a-a37d-4e51-827b-c3d5516560ca-c000.snappy.parquet";
    assert_eq!(deleted_rows(&url, &engine, file)?, vec![0, 9]);

    let mut txn = declarative_append(&url, &engine)?;
    txn.delete_rows_ref(stage_deleted_rows(&executor, file, &[3])?);
    txn.commit_declarative(&engine, &executor)?
        .unwrap_committed();

    assert_eq!(deleted_rows(&url, &engine, file)?, vec![0, 3, 9]);
    Ok(())
}

#[test]
fn row_deletes_merge_into_the_deletion_vector_of_a_column_mapped_table() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table_with(&[("delta.columnMapping.mode", "name")], &engine, &executor)?;

    stage_row_deletes_of_f_as(&url, &engine, &executor, OverlapColumn::Absent)?
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();

    assert_eq!(deleted_rows(&url, &engine, "f")?, vec![2, 5, 7]);
    Ok(())
}

#[test]
fn merged_deletion_vector_file_sits_under_the_random_prefix_of_the_table() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    // Kernel rejects these properties on create and in an ALTER TABLE, so version 3 sets them.
    write_table_properties(
        &url,
        3,
        &[
            ("delta.randomizeFilePrefixes", "true"),
            ("delta.randomPrefixLength", "3"),
        ],
    )?;

    stage_row_deletes_of_f_as(&url, &engine, &executor, OverlapColumn::Absent)?
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();

    let add = add_of(&url, 4, "f")?;
    let descriptor: DeletionVectorDescriptor =
        serde_json::from_value(add["deletionVector"].clone())
            .map_err(|e| KernelError::generic(e.to_string()))?;
    let table_dir = url
        .to_file_path()
        .map_err(|_| KernelError::generic("Table URL is not a file URL"))?;
    let prefix = &descriptor.path_or_inline_dv[..3];
    let dv_file = descriptor
        .absolute_path(&url)?
        .ok_or_else(|| KernelError::generic("The descriptor has no path"))?
        .to_file_path()
        .map_err(|_| KernelError::generic("Deletion vector path is not a file URL"))?;
    assert_eq!(dv_file.parent(), Some(table_dir.join(prefix).as_path()));
    assert!(dv_file.is_file());
    assert_eq!(deleted_rows(&url, &engine, "f")?, vec![2, 5, 7]);
    Ok(())
}

/// A winner changes the deletion vector of `f` after T reads it. A new transaction on the latest
/// snapshot still commits the row delete of `f`. A deletion vector update of `f` with the same read
/// fails with `CannotRebase`, as
/// `restoring_a_row_after_a_winner_deletes_another_fails_a_rebuilt_transaction_with_cannot_rebase`
/// shows. A merged row delete stages no read deletion vector, so the rebase check has nothing to
/// compare.
#[test]
fn row_delete_of_a_file_that_a_winner_changed_commits_on_the_rebuilt_transaction() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let stale = stage_row_deletes_of_f_as(&url, &engine, &executor, OverlapColumn::Absent)?;
    commit_f_deletion_vector(&url, &engine, &executor, &[2, 3])?;
    let CommitResult::Conflicted(_) = stale.commit_declarative(&engine, &executor)? else {
        return Err(KernelError::generic("Expected a conflicted commit").into());
    };

    stage_row_deletes_of_f_as(&url, &engine, &executor, OverlapColumn::Absent)?
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();

    assert_eq!(deleted_rows(&url, &engine, "f")?, vec![2, 3, 5, 7]);
    Ok(())
}

/// The in-commit timestamp of the snapshot at `version` of the table at `url`.
fn in_commit_timestamp(url: &Url, engine: &SyncEngine, version: Version) -> Result<i64> {
    let snapshot = Snapshot::builder_for(url.clone())
        .at_version(version)
        .build(engine)?;
    snapshot
        .reader()
        .get_in_commit_timestamp(engine)?
        .ok_or_else(|| {
            KernelError::generic(format!("Commit {version} has no in-commit timestamp")).into()
        })
}

/// Commits a winner at `version` that sets the clustering columns to `columns`.
fn commit_clustering_winner(url: &Url, version: Version, columns: &[&str]) -> Result<()> {
    let configuration = json!({"clusteringColumns": [columns], "domainName": "delta.clustering"});
    let body = json!({"domainMetadata": {
        "domain": "delta.clustering",
        "configuration": configuration.to_string(),
        "removed": false,
    }});
    let store = LocalFileSystem::new();
    block_on(add_commit(url.as_str(), &store, version, body.to_string()))
        .map_err(|e| KernelError::generic(e.to_string()))?;
    Ok(())
}

/// A rule whose acknowledgement T gives before it writes. The acknowledgement carries over a
/// rebase only when the latest snapshot has the metadata and the protocol of T's read snapshot.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Rule {
    #[cfg(feature = "check-constraints-in-dev")]
    CheckConstraint,
    ColumnDefault,
    GeneratedColumn,
}

/// The winner that commits after T reads the table.
#[derive(Clone, Copy, Debug, PartialEq)]
enum RuleWinner {
    /// The winner adds a file.
    Data,
    /// The winner changes a table property.
    Metadata,
    /// The winner enables the writer feature of the rule, and changes nothing else. For a CHECK
    /// constraint, the feature is on at T's read, so the winner enables `appendOnly` instead.
    Protocol,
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

    /// Whether the table's metadata for this rule is invalid without the writer feature.
    fn needs_feature_in_metadata(self) -> bool {
        match self {
            #[cfg(feature = "check-constraints-in-dev")]
            Rule::CheckConstraint => true,
            Rule::ColumnDefault | Rule::GeneratedColumn => false,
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

/// Writes the actions of commit `version` of the table at `url`, one JSON line each.
fn write_actions(url: &Url, version: Version, actions: &[Value]) -> Result<()> {
    let body = actions
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    block_on(add_commit(
        url.as_str(),
        &LocalFileSystem::new(),
        version,
        body,
    ))
    .map_err(|e| KernelError::generic(e.to_string()))?;
    Ok(())
}

/// A `metaData` action that copies the one of version `from`, changed by `change`.
fn metadata_action(
    url: &Url,
    from: Version,
    change: impl FnOnce(&mut Value) -> Result<()>,
) -> Result<Value> {
    let mut metadata = commit_actions(url, from, "metaData")?
        .into_iter()
        .next()
        .ok_or_else(|| KernelError::generic(format!("Version {from} has no metaData action")))?;
    change(&mut metadata)?;
    Ok(json!({"metaData": metadata}))
}

/// A `protocol` action that copies the one of version `from`. When `feature` is set, the action
/// also adds it to the writer features.
fn protocol_action(url: &Url, from: Version, feature: Option<&str>) -> Result<Value> {
    let mut protocol = commit_actions(url, from, "protocol")?
        .into_iter()
        .next()
        .ok_or_else(|| KernelError::generic(format!("Version {from} has no protocol action")))?;
    if let Some(feature) = feature {
        protocol["minWriterVersion"] = json!(7);
        let mut writer_features = protocol["writerFeatures"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        writer_features.push(json!(feature));
        protocol["writerFeatures"] = json!(writer_features);
    }
    Ok(json!({"protocol": protocol}))
}

/// Writes version 1 with the metadata of `rule`. The writer feature of `rule` is enabled only
/// when `feature_on` is set.
fn write_rule_setup(url: &Url, rule: Rule, feature_on: bool) -> Result<()> {
    let feature = feature_on.then_some(rule.feature());
    let actions = [
        protocol_action(url, 0, feature)?,
        metadata_action(url, 0, |m| rule.add_to_metadata(m))?,
    ];
    write_actions(url, 1, &actions)
}

/// The rebased transaction carries a CHECK constraint acknowledgement only when the winner
/// leaves the metadata and the protocol of the table unchanged.
#[cfg(feature = "check-constraints-in-dev")]
#[rstest]
#[case::data_winner(RuleWinner::Data, false)]
#[case::metadata_change(RuleWinner::Metadata, false)]
#[case::metadata_change_with_new_acknowledgement(RuleWinner::Metadata, true)]
#[case::protocol_only_upgrade(RuleWinner::Protocol, false)]
#[case::protocol_only_upgrade_with_new_acknowledgement(RuleWinner::Protocol, true)]
fn check_constraint_acknowledgement_carries_only_when_the_rule_is_unchanged(
    #[case] winner: RuleWinner,
    #[case] acknowledge_again: bool,
) -> Result<()> {
    assert_rebase_carries_a_rule_acknowledgement(Rule::CheckConstraint, winner, acknowledge_again)
}

/// The column-default and generated-column acknowledgements follow the same rule as the CHECK
/// constraint acknowledgement.
#[rstest]
#[case::column_default_data_winner(Rule::ColumnDefault, RuleWinner::Data, false)]
#[case::column_default_metadata_change(Rule::ColumnDefault, RuleWinner::Metadata, false)]
#[case::column_default_metadata_change_with_new_acknowledgement(
    Rule::ColumnDefault,
    RuleWinner::Metadata,
    true
)]
#[case::column_default_protocol_only_upgrade(Rule::ColumnDefault, RuleWinner::Protocol, false)]
#[case::column_default_protocol_only_upgrade_with_new_acknowledgement(
    Rule::ColumnDefault,
    RuleWinner::Protocol,
    true
)]
#[case::generated_column_data_winner(Rule::GeneratedColumn, RuleWinner::Data, false)]
#[case::generated_column_metadata_change(Rule::GeneratedColumn, RuleWinner::Metadata, false)]
#[case::generated_column_metadata_change_with_new_acknowledgement(
    Rule::GeneratedColumn,
    RuleWinner::Metadata,
    true
)]
#[case::generated_column_protocol_only_upgrade(Rule::GeneratedColumn, RuleWinner::Protocol, false)]
#[case::generated_column_protocol_only_upgrade_with_new_acknowledgement(
    Rule::GeneratedColumn,
    RuleWinner::Protocol,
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
    // A protocol-only winner enables the writer feature of the rule after T reads the table. The
    // metadata of a CHECK constraint needs that feature already, so its winner adds another one.
    let feature_at_read = winner != RuleWinner::Protocol || rule.needs_feature_in_metadata();
    write_rule_setup(&url, rule, feature_at_read)?;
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
        RuleWinner::Metadata => write_actions(
            &url,
            2,
            &[metadata_action(&url, 1, |m| {
                m["configuration"]["test.changed"] = json!("true");
                Ok(())
            })?],
        )?,
        RuleWinner::Protocol => {
            let feature = if feature_at_read {
                "appendOnly"
            } else {
                rule.feature()
            };
            write_actions(&url, 2, &[protocol_action(&url, 1, Some(feature))?])?
        }
    }
    let CommitResult::Conflicted(conflicted) = stale.commit_declarative(&engine, &executor)? else {
        return Err(KernelError::generic("Expected a conflicted commit").into());
    };

    let mut rebased = conflicted.get_rebaseable()?;
    if acknowledge_again {
        rule.acknowledge(&mut rebased);
    }
    rebased.add_files_ref(stage_add(&executor, &stats_schema, "a", 10, Some(10))?);
    // Kernel checks column defaults when it builds the write state. It checks the other rules
    // when it commits.
    let result = match rebased.write_state() {
        Ok(_) => rebased.commit_declarative(&engine, &executor),
        Err(error) => Err(error.into()),
    };
    if acknowledge_again || winner == RuleWinner::Data {
        assert_eq!(result?.unwrap_committed().commit_version(), 3);
    } else {
        assert!(
            matches!(
                &result,
                Err(crate::Error::Kernel(KernelError::InvalidTransactionState(message)))
                    if message.contains(rule.ack_method())
            ),
            "Expected InvalidTransactionState, got {result:?}"
        );
        assert_no_version_written(&url, 3)?;
    }
    Ok(())
}

/// A winner changes the metadata of a row-tracked table. T deletes rows, which needs the
/// row-tracking acknowledgement. The acknowledgement does not depend on the metadata, so the
/// rebased transaction carries it and commits.
#[test]
fn rebase_carries_the_row_tracking_acknowledgement_across_a_metadata_change() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let stale = stage_row_deletes_of_f_as(&url, &engine, &executor, OverlapColumn::Absent)?;
    write_actions(
        &url,
        3,
        &[metadata_action(&url, 0, |m| {
            m["configuration"]["test.changed"] = json!("true");
            Ok(())
        })?],
    )?;
    let CommitResult::Conflicted(conflicted) = stale.commit_declarative(&engine, &executor)? else {
        return Err(KernelError::generic("Expected a conflicted commit").into());
    };

    let mut rebased = conflicted.get_rebaseable()?;
    stage_rows_5_and_7_of_f(&mut rebased, &executor, OverlapColumn::Absent)?;
    let committed = rebased
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();
    assert_eq!(committed.commit_version(), 4);
    Ok(())
}

/// Fails each scan of the commit file of version 1 with an IO error. The commit reads the winner
/// facts through the executor that it receives, so only the engine's plan executor, which the
/// latest snapshot build uses, reads this file.
struct FailVersionOneScan {
    inner: Arc<dyn PlanExecutor>,
}

impl PlanExecutor for FailVersionOneScan {
    fn execute_op(&self, op: Operation) -> KernelResult<PlanResult> {
        let scans_version_one = matches!(
            &op,
            Operation::QueryPlan(plan) if plan.nodes.iter().any(|node| matches!(
                &node.op,
                Operator::ScanJson(scan) if scan.files.iter().any(|file| {
                    file.meta.location.path().ends_with("00000000000000000001.json")
                })
            ))
        );
        if scans_version_one {
            return Err(KernelError::IOError(std::io::Error::other(
                "simulated IO error building the latest snapshot",
            )));
        }
        self.inner.execute_op(op)
    }
}

/// An IO error while the latest snapshot builds makes the commit return `Retryable`.
#[test]
fn commit_returns_retryable_when_the_latest_snapshot_fails_to_build() -> Result<()> {
    let (url, _dir) = create_test_table(&[])?;
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let mut stale = declarative_append(&url, &engine)?;
    let stats_schema = stale.stats_schema()?;
    stale.add_files_ref(stage_add(&executor, &stats_schema, "a", 10, Some(10))?);
    let mut winner = declarative_append(&url, &engine)?;
    let winner_stats = winner.stats_schema()?;
    winner.add_files_ref(stage_add(&executor, &winner_stats, "w", 10, Some(10))?);
    winner
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();

    let failing = DelegatingEngine::new(Arc::new(SyncEngine::new())).with_plan_executor(Arc::new(
        FailVersionOneScan {
            inner: Arc::new(SyncPlanExecutor::default().get_scoped()),
        },
    ));
    let result = stale.commit_declarative(&failing, &executor)?;
    assert!(
        matches!(result, CommitResult::Retryable(_)),
        "Expected Retryable, got another CommitResult variant"
    );
    Ok(())
}

/// Rebases a row delete of rows 5 and 7 of `f` over a winner that changes the deletion vector of
/// `f` to {2, 3}. The first attempt of the rebased transaction lands at version 4, and then reports
/// an IO error. Returns the transaction to retry, and its `txnId`.
fn rebased_attempt_that_lands_then_fails(
    url: &Url,
    engine: &SyncEngine,
    executor: &ScopedSyncPlanExecutor,
) -> Result<(Transaction<UpdateTable, Declarative>, String)> {
    let committer = ConflictCommitter::new(false, false);
    let armed = committer.io_error_after_write.clone();
    let mut stale = declarative_append_with(url, engine, Box::new(committer))?;
    stale.ack_row_tracking_preservation();
    stale.delete_rows_ref(stage_deleted_rows(executor, "f", &[5, 7])?);
    let txn_id = stale.state.txn_id.clone();
    commit_f_deletion_vector(url, engine, executor, &[2, 3])?;
    let CommitResult::Conflicted(conflicted) = stale.commit_declarative(engine, executor)? else {
        return Err(KernelError::generic("Expected a conflicted commit").into());
    };

    let mut rebased = conflicted.get_rebaseable()?;
    rebased.delete_rows_ref(stage_deleted_rows(executor, "f", &[5, 7])?);
    armed.store(true, Ordering::SeqCst);
    let CommitResult::Retryable(retryable) = rebased.commit_declarative(engine, executor)? else {
        return Err(KernelError::generic("Expected a retryable commit").into());
    };
    Ok((retryable.transaction, txn_id))
}

/// The retry finds its `txnId` in the winner, so it returns `Committed` and writes nothing else.
#[test]
fn rebased_retry_after_a_landed_attempt_is_committed_once() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let (retry, txn_id) = rebased_attempt_that_lands_then_fails(&url, &engine, &executor)?;

    let committed = retry
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();

    assert_eq!(committed.commit_version(), 4);
    assert_eq!(commit_actions(&url, 4, "commitInfo")?[0]["txnId"], txn_id);
    assert_eq!(deleted_rows(&url, &engine, "f")?, vec![2, 3, 5, 7]);
    assert_no_version_written(&url, 5)
}

#[test]
fn rebased_retry_with_changed_staging_fails_before_any_write() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let (mut retry, _) = rebased_attempt_that_lands_then_fails(&url, &engine, &executor)?;
    retry.delete_rows_ref(stage_deleted_rows(&executor, "f", &[9])?);

    let result = retry.commit_declarative(&engine, &executor);

    assert!(
        matches!(
            &result,
            Err(Error::Kernel(KernelError::InvalidTransactionState(_)))
        ),
        "Expected InvalidTransactionState, got {result:?}"
    );
    assert_eq!(deleted_rows(&url, &engine, "f")?, vec![2, 3, 5, 7]);
    assert_no_version_written(&url, 5)
}

#[test]
fn rebased_blind_append_commits_as_a_blind_append() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let snapshot = Snapshot::builder_for(url.clone()).build(&engine)?;
    let mut stale = snapshot
        .update_table(UpdateTableOperation::Write, "test-engine", true)
        .with_blind_append()
        .with_execution_mode::<Declarative>()
        .build(&engine, Box::new(FileSystemCommitter::new()))?;
    let stats_schema = stale.stats_schema()?;
    stale.add_files_ref(stage_add(&executor, &stats_schema, "t", 10, Some(3))?);
    commit_f_deletion_vector(&url, &engine, &executor, &[2, 3])?;
    let CommitResult::Conflicted(conflicted) = stale.commit_declarative(&engine, &executor)? else {
        return Err(KernelError::generic("Expected a conflicted commit").into());
    };

    let mut rebased = conflicted.get_rebaseable()?;
    let stats_schema = rebased.stats_schema()?;
    rebased.add_files_ref(stage_add(&executor, &stats_schema, "t", 10, Some(3))?);
    rebased
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();

    assert_eq!(
        commit_actions(&url, 4, "commitInfo")?[0]["isBlindAppend"],
        true
    );
    Ok(())
}

/// A winner needs a reader feature that Kernel does not support, so Kernel can't build the latest
/// snapshot. The commit still returns the conflict with its winners, and `get_rebaseable` returns
/// the error of the latest snapshot.
#[test]
fn rebase_over_a_winner_with_an_unsupported_reader_feature_fails() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let stale = stage_row_deletes_of_f_as(&url, &engine, &executor, OverlapColumn::Absent)?;
    let mut protocol = commit_actions(&url, 0, "protocol")?
        .into_iter()
        .next()
        .ok_or_else(|| KernelError::generic("Version 0 has no protocol"))?;
    for features in ["readerFeatures", "writerFeatures"] {
        protocol[features]
            .as_array_mut()
            .ok_or_else(|| KernelError::generic(format!("The protocol has no {features}")))?
            .push(json!("futureReaderFeature"));
    }
    let store = LocalFileSystem::new();
    block_on(add_commit(
        url.as_str(),
        &store,
        3,
        json!({ "protocol": protocol }).to_string(),
    ))
    .map_err(|e| KernelError::generic(e.to_string()))?;

    let CommitResult::Conflicted(conflicted) = stale.commit_declarative(&engine, &executor)? else {
        return Err(KernelError::generic("Expected a conflicted commit").into());
    };
    let winners: Vec<Version> = conflicted
        .winning_commits()
        .commits()
        .iter()
        .map(|winner| winner.version)
        .collect();
    assert_eq!(winners, vec![3]);
    let Err(error) = conflicted.get_rebaseable() else {
        return Err(KernelError::generic("Expected the rebase to fail").into());
    };
    assert!(
        matches!(error, Error::Kernel(KernelError::Unsupported(_))),
        "Unexpected error: {error}"
    );
    Ok(())
}

/// The rebased add gets row IDs above the high-water mark that the winner moves. The winner adds
/// `w` of 5 rows, with row IDs 10 to 14, so the rebased add starts at 15.
#[test]
fn rebased_add_gets_row_ids_above_the_winner() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let mut stale = declarative_append(&url, &engine)?;
    stale.ack_row_tracking_preservation();
    let stats_schema = stale.stats_schema()?;
    stale.add_files_ref(stage_add(&executor, &stats_schema, "t", 10, Some(3))?);

    let mut winner = declarative_append(&url, &engine)?;
    let winner_stats = winner.stats_schema()?;
    winner.add_files_ref(stage_add(&executor, &winner_stats, "w", 10, Some(5))?);
    winner
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();

    let CommitResult::Conflicted(conflicted) = stale.commit_declarative(&engine, &executor)? else {
        return Err(KernelError::generic("Expected a conflicted commit").into());
    };
    let mut rebased = conflicted.get_rebaseable()?;
    let stats_schema = rebased.stats_schema()?;
    rebased.add_files_ref(stage_add(&executor, &stats_schema, "t", 10, Some(3))?);
    rebased
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();

    assert_eq!(add_of(&url, 3, "w")?["baseRowId"], 10);
    assert_eq!(add_of(&url, 4, "t")?["baseRowId"], 15);
    Ok(())
}

#[test]
fn rebased_commit_has_an_in_commit_timestamp_above_the_winner() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table_with(
        &[("delta.enableInCommitTimestamps", "true")],
        &engine,
        &executor,
    )?;
    let stale = stage_row_deletes_of_f_as(&url, &engine, &executor, OverlapColumn::Absent)?;
    commit_f_deletion_vector(&url, &engine, &executor, &[2, 3])?;
    let winner_timestamp = in_commit_timestamp(&url, &engine, 3)?;
    let CommitResult::Conflicted(conflicted) = stale.commit_declarative(&engine, &executor)? else {
        return Err(KernelError::generic("Expected a conflicted commit").into());
    };

    let mut rebased = conflicted.get_rebaseable()?;
    rebased.delete_rows_ref(stage_deleted_rows(&executor, "f", &[5, 7])?);
    rebased
        .commit_declarative(&engine, &executor)?
        .unwrap_committed();

    assert!(in_commit_timestamp(&url, &engine, 4)? > winner_timestamp);
    Ok(())
}

#[test]
fn rebase_drops_the_non_file_changes() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let stale = stage_row_deletes_of_f_as(&url, &engine, &executor, OverlapColumn::Absent)?
        .with_domain_metadata("test.domain".to_string(), "{}".to_string())
        .with_domain_metadata_removed("test.removed".to_string())
        .with_transaction_id("test-app".to_string(), 7)
        .with_operation_metrics([("numDeletedRows", Some("2"))]);
    commit_f_deletion_vector(&url, &engine, &executor, &[2, 3])?;
    let CommitResult::Conflicted(conflicted) = stale.commit_declarative(&engine, &executor)? else {
        return Err(KernelError::generic("Expected a conflicted commit").into());
    };

    let rebased = conflicted.get_rebaseable()?;
    assert!(rebased.state.user_domain_metadata_additions.is_empty());
    assert!(rebased.state.user_domain_removals.is_empty());
    assert!(rebased.state.set_transactions.is_empty());
    assert!(rebased.state.operation_metrics.is_none());
    assert_nothing_staged(&rebased);
    Ok(())
}

#[test]
fn rebase_rejects_a_transaction_that_changes_table_properties() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let snapshot = Snapshot::builder_for(url.clone()).build(&engine)?;
    let mut stale = snapshot
        .update_table(UpdateTableOperation::Write, "test-engine", true)
        .with_table_properties_added([("delta.checkpointInterval", "5")])
        .with_execution_mode::<Declarative>()
        .build(&engine, Box::new(FileSystemCommitter::new()))?;
    stale.ack_row_tracking_preservation();
    stale.delete_rows_ref(stage_deleted_rows(&executor, "f", &[5, 7])?);
    commit_f_deletion_vector(&url, &engine, &executor, &[2, 3])?;
    let CommitResult::Conflicted(conflicted) = stale.commit_declarative(&engine, &executor)? else {
        return Err(KernelError::generic("Expected a conflicted commit").into());
    };

    let Err(error) = conflicted.get_rebaseable() else {
        return Err(KernelError::generic("Expected the rebase to fail").into());
    };
    assert!(
        matches!(error, Error::Kernel(KernelError::Unsupported(_))),
        "Unexpected error: {error}"
    );
    Ok(())
}

#[test]
fn rebase_reads_the_clustering_columns_of_the_latest_snapshot() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = create_test_table_with(
        schema_ref! { nullable "id": LONG, nullable "tag": STRING },
        DataLayout::clustered(["id"]),
        &[],
    )?;
    let stale = declarative_append(&url, &engine)?
        .with_domain_metadata("test.domain".to_string(), "{}".to_string());
    let before = stale.state.physical_clustering_columns.clone();
    assert_eq!(before, Some(vec![column_name!("id")]));
    commit_clustering_winner(&url, 1, &["tag"])?;
    let CommitResult::Conflicted(conflicted) = stale.commit_declarative(&engine, &executor)? else {
        return Err(KernelError::generic("Expected a conflicted commit").into());
    };

    let rebased = conflicted.get_rebaseable()?;
    assert_eq!(
        rebased.state.physical_clustering_columns,
        Some(vec![column_name!("tag")])
    );
    Ok(())
}
