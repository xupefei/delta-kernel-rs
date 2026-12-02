use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use rstest::rstest;
use tempfile::TempDir;
use test_utils::read_actions_from_commit;
use url::Url;

use crate::committer::{
    CommitMetadata, CommitResponse, Committer, FileSystemCommitter, PublishMetadata, WinningCommits,
};
use crate::engine::sync::SyncEngine;
use crate::engine_data::FilteredEngineData;
use crate::expressions::Scalar;
use crate::schema::{DataType, StructField, schema_ref};
use crate::table_properties::COLUMN_MAPPING_MODE;
use crate::transaction::create_table::create_table;
use crate::transaction::data_layout::DataLayout;
use crate::transaction::exec_mode::StagedDataChanges as _;
use crate::transaction::{
    CommitResult, DomainChange, FileChange, FileChangeKind, FileEntry, Transaction,
    UpdateTableOperation, WinnerChanges,
};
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

/// Delegates to a [`FileSystemCommitter`] and counts the commits that it makes.
struct CountingCommitter(Arc<AtomicUsize>);

impl Committer for CountingCommitter {
    fn commit(
        &self,
        engine: &dyn Engine,
        actions: Box<dyn KernelResultIterator<FilteredEngineData> + '_>,
        commit_metadata: CommitMetadata,
    ) -> KernelResult<CommitResponse> {
        self.0.fetch_add(1, Ordering::SeqCst);
        FileSystemCommitter::new().commit(engine, actions, commit_metadata)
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

/// Writes a raw commit at version 1 that sets `delta.appendOnly=true` and keeps the schema.
fn write_append_only_winner(url: &Url) {
    let mut metadata = read_actions_from_commit(url, 0, "metaData")
        .unwrap()
        .remove(0);
    metadata["configuration"]["delta.appendOnly"] = "true".into();
    let action = serde_json::json!({ "metaData": metadata }).to_string();
    write_raw_winners(url, &[vec![action.as_str()]], "");
}

/// Writes a raw commit at version 1 with only a `protocol` action. The table features stay the
/// same, in the table-features form of the protocol.
fn write_protocol_only_winner(url: &Url) {
    let protocol = serde_json::json!({ "protocol": {
        "minReaderVersion": 1,
        "minWriterVersion": 7,
        "writerFeatures": ["appendOnly", "invariants"]
    }})
    .to_string();
    write_raw_winners(url, &[vec![protocol.as_str()]], "");
}

/// Stages a remove of every file of the transaction's read snapshot.
fn remove_all_files(engine: &dyn Engine, txn: &mut Transaction) -> Result<()> {
    txn.ack_row_tracking_preservation();
    let snapshot = txn.state.read_snapshot_opt.clone().unwrap();
    for metadata in snapshot.scan_builder().build()?.scan_metadata(engine)? {
        txn.remove_files(metadata?.scan_files);
    }
    Ok(())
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
#[case::own_txn_id_in_two_rows(vec![vec![OWN_TXN, OWN_TXN]], Ok(Some(1)))]
#[case::unreadable_winner(vec![vec!["{not json"]], Err("Json error"))]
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

// === get_rebaseable ===

#[test]
fn get_rebaseable_commits_at_the_version_after_the_last_winner() -> Result<()> {
    let (engine, url, _tempdir) = setup_table()?;
    let engine = engine.as_ref();
    let commits = Arc::new(AtomicUsize::new(0));
    let txn = write_txn(
        engine,
        &latest_snapshot(engine, &url)?,
        Box::new(CountingCommitter(commits.clone())),
    )?;
    commit_winner(engine, &url)?;
    commit_winner(engine, &url)?;
    let conflicted = txn.commit(engine)?.unwrap_conflicted();
    let winners = conflicted.get_winning_commits(engine)?;

    let rebased = conflicted.get_rebaseable(engine, &winners)?;

    assert_eq!(rebased.state.read_snapshot()?.version(), 2);
    let committed = rebased.commit(engine)?.unwrap_committed();
    assert_eq!(committed.commit_version(), 3);
    assert_eq!(commits.load(Ordering::SeqCst), 2);
    Ok(())
}

#[rstest]
#[case::blind_append(true, true)]
#[case::no_data_change(false, false)]
fn get_rebaseable_carries_the_settings_and_drops_the_staged_changes(
    #[case] data_change: bool,
    #[case] blind_append: bool,
) -> Result<()> {
    let (engine, url, _tempdir) = setup_table()?;
    let engine = engine.as_ref();
    let operation = UpdateTableOperation::Custom("vendor.write".to_string());
    let mut builder = latest_snapshot(engine, &url)?
        .update_table(operation, "test-engine", data_change)
        .with_operation_parameters([("mode", Some("Append"))])
        .with_operation_metrics([("numFiles", Some("1"))])
        .with_correlation_id("correlation")
        .with_transaction_id("app", 7)
        .without_dedup_validation();
    if blind_append {
        builder = builder.with_blind_append();
    }
    let mut txn = builder.build(engine, Box::new(FileSystemCommitter::new()))?;
    remove_all_files(engine, &mut txn)?;
    let old = &txn.state;
    let old_timestamp = old.commit_timestamp;
    let expected = (
        old.operation.clone(),
        old.operation_parameters.clone(),
        old.engine_info.clone(),
        old.txn_id.clone(),
        old.operation_id,
        old.correlation_id.clone(),
    );
    commit_winner(engine, &url)?;
    std::thread::sleep(std::time::Duration::from_millis(2));
    let conflicted = txn.into_conflicted(1);
    let winners = conflicted.get_winning_commits(engine)?;

    let rebased = conflicted.get_rebaseable(engine, &winners)?;

    let new = &rebased.state;
    let carried = (
        new.operation.clone(),
        new.operation_parameters.clone(),
        new.engine_info.clone(),
        new.txn_id.clone(),
        new.operation_id,
        new.correlation_id.clone(),
    );
    assert_eq!(carried, expected);
    assert!(new.commit_timestamp > old_timestamp);
    assert_eq!(new.data_change, data_change);
    assert_eq!(new.is_blind_append, blind_append);
    assert!(new.skip_dedup_validation);
    assert!(new.row_tracking_preservation_acknowledged);
    assert!(new.operation_metrics.is_none());
    assert!(new.set_transactions.is_empty());
    assert!(!rebased.staged_data_changes.has_removes());
    Ok(())
}

#[test]
fn get_rebaseable_drops_the_domain_metadata_changes() -> Result<()> {
    let (url, _tempdir) = copy_test_table("crc-full")?;
    let engine = SyncEngine::new();
    let txn = latest_snapshot(&engine, &url)?
        .update_table(UpdateTableOperation::Write, "test-engine", true)
        .with_domain_metadata("app.added", "configuration")
        .with_domain_metadata_removed("app.removed")
        .build(&engine, Box::new(FileSystemCommitter::new()))?;
    assert_eq!(txn.state.user_domain_metadata_additions.len(), 1);
    assert_eq!(txn.state.user_domain_removals, ["app.removed"]);
    commit_winner(&engine, &url)?;
    let conflicted = txn.into_conflicted(1);
    let winners = conflicted.get_winning_commits(&engine)?;

    let rebased = conflicted.get_rebaseable(&engine, &winners)?;

    assert!(rebased.state.user_domain_metadata_additions.is_empty());
    assert!(rebased.state.user_domain_removals.is_empty());
    Ok(())
}

#[rstest]
#[case::no_rule_change(None, true)]
#[case::metadata_change(Some(write_append_only_winner as fn(&Url)), false)]
#[case::protocol_change(Some(write_protocol_only_winner as fn(&Url)), false)]
fn get_rebaseable_keeps_the_rule_acknowledgements_only_if_metadata_and_protocol_are_unchanged(
    #[case] write_raw_winner: Option<fn(&Url)>,
    #[case] kept: bool,
) -> Result<()> {
    let (engine, url, _tempdir) = setup_table()?;
    let engine = engine.as_ref();
    let mut txn = write_txn(
        engine,
        &latest_snapshot(engine, &url)?,
        Box::new(FileSystemCommitter::new()),
    )?;
    txn.ack_column_defaults();
    txn.ack_generated_columns();
    txn.ack_row_tracking_preservation();
    #[cfg(feature = "check-constraints-in-dev")]
    txn.ack_check_constraints();
    match write_raw_winner {
        Some(write_raw_winner) => write_raw_winner(&url),
        None => _ = commit_winner(engine, &url)?,
    }
    let conflicted = txn.commit(engine)?.unwrap_conflicted();
    let winners = conflicted.get_winning_commits(engine)?;

    let rebased = conflicted.get_rebaseable(engine, &winners)?;

    assert_eq!(rebased.state.column_defaults_acknowledged, kept);
    assert_eq!(rebased.state.generated_columns_acknowledged, kept);
    assert_eq!(rebased.state.row_tracking_preservation_acknowledged, kept);
    #[cfg(feature = "check-constraints-in-dev")]
    assert_eq!(rebased.state.check_constraints_acknowledged, kept);
    Ok(())
}

#[test]
fn get_rebaseable_refuses_a_schema_change() -> Result<()> {
    let (engine, url, _tempdir) = setup_table()?;
    let engine = engine.as_ref();
    let txn = latest_snapshot(engine, &url)?
        .update_table(UpdateTableOperation::AlterTable, "test-engine", false)
        .add_column(StructField::nullable("extra", DataType::INTEGER))
        .build(engine, Box::new(FileSystemCommitter::new()))?;
    commit_winner(engine, &url)?;
    let conflicted = txn.commit(engine)?.unwrap_conflicted();
    let winners = conflicted.get_winning_commits(engine)?;

    let result = conflicted.get_rebaseable(engine, &winners);

    assert!(
        matches!(
            &result,
            Err(crate::Error::Kernel(KernelError::Unsupported(_)))
        ),
        "unexpected result: {result:?}"
    );
    assert_result_error_with_message(result, "cannot apply a schema");
    Ok(())
}

#[test]
fn get_rebaseable_refuses_a_winner_with_an_unsupported_writer_feature() -> Result<()> {
    let (engine, url, _tempdir) = setup_table()?;
    let engine = engine.as_ref();
    let txn = write_txn(
        engine,
        &latest_snapshot(engine, &url)?,
        Box::new(FileSystemCommitter::new()),
    )?;
    let protocol = serde_json::json!({ "protocol": {
        "minReaderVersion": 1,
        "minWriterVersion": 7,
        "writerFeatures": ["appendOnly", "invariants", "vendor.unknownWriterFeature"]
    }})
    .to_string();
    write_raw_winners(&url, &[vec![protocol.as_str()]], "");
    let conflicted = txn.commit(engine)?.unwrap_conflicted();
    let winners = conflicted.get_winning_commits(engine)?;

    let result = conflicted.get_rebaseable(engine, &winners);

    assert!(
        matches!(
            &result,
            Err(crate::Error::Kernel(KernelError::Unsupported(_)))
        ),
        "unexpected result: {result:?}"
    );
    Ok(())
}

#[test]
fn get_rebaseable_fails_when_an_attempt_landed() -> Result<()> {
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
    let winners = conflicted.get_winning_commits(engine)?;

    let result = conflicted.get_rebaseable(engine, &winners);

    assert!(
        matches!(
            &result,
            Err(crate::Error::Kernel(KernelError::InvalidTransactionState(
                _
            )))
        ),
        "unexpected result: {result:?}"
    );
    assert_result_error_with_message(result, "landed at version 1");
    Ok(())
}

/// The first attempt passes the append-only check on its read snapshot. The rebased commit runs
/// the check again on the winner's metadata.
#[test]
fn get_rebaseable_commit_reruns_the_pre_commit_checks_on_the_new_snapshot() -> Result<()> {
    let (engine, url, _tempdir) = setup_table()?;
    let engine = engine.as_ref();
    let mut txn = write_txn(
        engine,
        &latest_snapshot(engine, &url)?,
        Box::new(FileSystemCommitter::new()),
    )?;
    remove_all_files(engine, &mut txn)?;
    write_append_only_winner(&url);
    let conflicted = txn.commit(engine)?.unwrap_conflicted();
    let winners = conflicted.get_winning_commits(engine)?;
    let mut rebased = conflicted.get_rebaseable(engine, &winners)?;
    remove_all_files(engine, &mut rebased)?;

    let result = rebased.commit(engine);

    assert_result_error_with_message(result, "Append-only tables cannot remove files");
    Ok(())
}

// === winner_changes ===

/// Conflicts a write on the table at `url` with raw winners from version 1, and lists their
/// changes.
fn raw_winner_changes(
    engine: &dyn Engine,
    url: &Url,
    winners: &[Vec<&str>],
) -> Result<Vec<WinnerChanges>> {
    let snapshot = latest_snapshot(engine, url)?;
    let txn = write_txn(engine, &snapshot, Box::new(FileSystemCommitter::new()))?;
    write_raw_winners(url, winners, "");
    let conflicted = txn.commit(engine)?.unwrap_conflicted();
    let winners = conflicted.get_winning_commits(engine)?;
    Ok(conflicted.winner_changes(engine, &winners)?)
}

/// A file change for the file `name` under the table directory.
fn file_change(
    url: &Url,
    kind: FileChangeKind,
    name: &str,
    data_change: bool,
    partition_values: &[(&str, Scalar)],
) -> FileChange {
    let path = Url::from_file_path(url.to_file_path().unwrap().join(name)).unwrap();
    let partition_values = partition_values
        .iter()
        .map(|(column, value)| (column.to_string(), value.clone()))
        .collect();
    FileChange {
        kind,
        data_change,
        file: FileEntry {
            path,
            partition_values,
        },
    }
}

const REMOVE_A: &str = r#"{"remove":{"path":"a.parquet","partitionValues":{},"dataChange":true}}"#;
const ADD_A_WITH_DV: &str = concat!(
    r#"{"add":{"path":"a.parquet","partitionValues":{},"size":1,"modificationTime":1,"#,
    r#""dataChange":true,"deletionVector":{"storageType":"u","#,
    r#""pathOrInlineDv":"ab^-aqEH.-t@S}K{vb[*k^","offset":4,"sizeInBytes":40,"cardinality":6}}}"#,
);
const ADD_ENCODED: &str = concat!(
    r#"{"add":{"path":"a%20b.parquet","partitionValues":{},"size":1,"modificationTime":1,"#,
    r#""dataChange":false}}"#,
);
const BLIND_APPEND_INFO: &str = r#"{"commitInfo":{"operation":"WRITE","isBlindAppend":true}}"#;
const DELETE_INFO: &str = r#"{"commitInfo":{"operation":"DELETE"}}"#;
const EMPTY_INFO: &str = r#"{"commitInfo":{}}"#;

#[rstest]
#[case::dv_update(vec![vec![REMOVE_A, ADD_A_WITH_DV]], |url: &Url| vec![WinnerChanges {
    files: vec![
        file_change(url, FileChangeKind::Remove, "a.parquet", true, &[]),
        file_change(url, FileChangeKind::Add, "a.parquet", true, &[]),
    ],
    ..WinnerChanges::new(1)
}])]
#[case::metadata_and_protocol(
    vec![vec![
        r#"{"metaData":{"id":"other"}}"#,
        r#"{"protocol":{"minReaderVersion":1,"minWriterVersion":2}}"#,
    ]],
    |_: &Url| vec![WinnerChanges {
        changes_metadata: true,
        changes_protocol: true,
        ..WinnerChanges::new(1)
    }]
)]
#[case::txn_and_domains(
    vec![vec![
        r#"{"txn":{"appId":"app","version":3}}"#,
        r#"{"domainMetadata":{"domain":"app.added","configuration":"{}","removed":false}}"#,
        r#"{"domainMetadata":{"domain":"app.removed","configuration":"","removed":true}}"#,
    ]],
    |_: &Url| vec![WinnerChanges {
        app_ids: vec!["app".to_string()],
        domains: vec![
            DomainChange { domain: "app.added".to_string(), removed: false },
            DomainChange { domain: "app.removed".to_string(), removed: true },
        ],
        ..WinnerChanges::new(1)
    }]
)]
#[case::blind_append_with_an_encoded_path(
    vec![vec![BLIND_APPEND_INFO, ADD_ENCODED]],
    |url: &Url| vec![WinnerChanges {
        operation: Some("WRITE".to_string()),
        is_blind_append: true,
        files: vec![file_change(url, FileChangeKind::Add, "a b.parquet", false, &[])],
        ..WinnerChanges::new(1)
    }]
)]
#[case::empty_commit_info(vec![vec![EMPTY_INFO]], |_: &Url| vec![WinnerChanges::new(1)])]
#[case::two_winners_in_version_order(vec![vec![BLIND_APPEND_INFO], vec![DELETE_INFO]], |_: &Url| {
    vec![
        WinnerChanges {
            operation: Some("WRITE".to_string()),
            is_blind_append: true,
            ..WinnerChanges::new(1)
        },
        WinnerChanges { operation: Some("DELETE".to_string()), ..WinnerChanges::new(2) },
    ]
})]
fn winner_changes_reads_the_actions_of_each_winner(
    #[case] winners: Vec<Vec<&str>>,
    #[case] expected: fn(&Url) -> Vec<WinnerChanges>,
) -> Result<()> {
    let (engine, url, _tempdir) = setup_table()?;

    let changes = raw_winner_changes(engine.as_ref(), &url, &winners)?;

    assert_eq!(changes, expected(&url));
    Ok(())
}

#[rstest]
#[case::two_commit_infos(vec![vec![EMPTY_INFO, DELETE_INFO]], "more than one commitInfo action")]
#[case::unreadable_winner(vec![vec!["{not json"]], "Json error")]
fn winner_changes_fails_on_an_invalid_winner(
    #[case] winners: Vec<Vec<&str>>,
    #[case] message: &str,
) -> Result<()> {
    let (engine, url, _tempdir) = setup_table()?;

    let result = raw_winner_changes(engine.as_ref(), &url, &winners);

    assert_result_error_with_message(result, message);
    Ok(())
}

/// Creates a table partitioned by an integer column `id` and a string column `name`. Returns the
/// physical names of the two columns.
fn setup_partitioned_table(
    engine: &dyn Engine,
    url: &Url,
    column_mapping: &str,
) -> Result<[String; 2]> {
    let schema = schema_ref! {
        nullable "id": INTEGER,
        nullable "name": STRING,
        nullable "value": LONG,
    };
    let snapshot = create_table(url.as_str(), schema, "test-engine", true)
        .with_table_properties([(COLUMN_MAPPING_MODE, column_mapping)])
        .with_data_layout(DataLayout::partitioned(["id", "name"]))
        .build(engine, Box::new(FileSystemCommitter::new()))?
        .commit(engine)?
        .unwrap_post_commit_snapshot();
    let mode = snapshot.table_configuration().column_mapping_mode();
    let physical_name = |column| {
        let field = snapshot.schema().field(column).unwrap().clone();
        field.physical_name(mode).to_string()
    };
    Ok([physical_name("id"), physical_name("name")])
}

#[rstest]
fn winner_changes_parses_the_partition_values_with_the_column_types(
    #[values("none", "name")] column_mapping: &str,
) -> Result<()> {
    let tempdir = tempfile::tempdir().map_err(KernelError::from)?;
    let url = Url::from_directory_path(tempdir.path()).unwrap();
    let engine = SyncEngine::new();
    let [id, name] = setup_partitioned_table(&engine, &url, column_mapping)?;
    assert_eq!(id == "id", column_mapping == "none");
    let add = serde_json::json!({ "add": {
        "path": "a.parquet",
        "partitionValues": { &id: "7", &name: "x" },
        "size": 1,
        "modificationTime": 1,
        "dataChange": true,
    }});
    let remove = serde_json::json!({ "remove": {
        "path": "b.parquet",
        "partitionValues": { &id: "8", &name: null },
        "dataChange": false,
    }});
    let actions = [add.to_string(), remove.to_string()];

    let changes = raw_winner_changes(
        &engine,
        &url,
        &[actions.iter().map(String::as_str).collect()],
    )?;

    let added = [
        (id.as_str(), Scalar::Integer(7)),
        (name.as_str(), Scalar::String("x".into())),
    ];
    let removed = [
        (id.as_str(), Scalar::Integer(8)),
        (name.as_str(), Scalar::Null(DataType::STRING)),
    ];
    let files = vec![
        file_change(&url, FileChangeKind::Add, "a.parquet", true, &added),
        file_change(&url, FileChangeKind::Remove, "b.parquet", false, &removed),
    ];
    assert_eq!(
        changes,
        vec![WinnerChanges {
            files,
            ..WinnerChanges::new(1)
        }]
    );
    Ok(())
}

#[test]
fn winner_changes_fails_on_a_remove_without_partition_values_of_a_partitioned_table() -> Result<()>
{
    let tempdir = tempfile::tempdir().map_err(KernelError::from)?;
    let url = Url::from_directory_path(tempdir.path()).unwrap();
    let engine = SyncEngine::new();
    setup_partitioned_table(&engine, &url, "none")?;
    let remove = r#"{"remove":{"path":"b.parquet","dataChange":true}}"#;

    let result = raw_winner_changes(&engine, &url, &[vec![remove]]);

    assert_result_error_with_message(result, "file action without partitionValues: b.parquet");
    Ok(())
}

#[test]
fn winner_changes_rejects_the_winners_of_another_conflict() -> Result<()> {
    let (engine, url, _tempdir) = setup_table()?;
    let (_, other_url, _other_tempdir) = setup_table()?;
    let engine = engine.as_ref();
    let conflict = |url: &Url| -> Result<_> {
        let snapshot = latest_snapshot(engine, url)?;
        let txn = write_txn(engine, &snapshot, Box::new(FileSystemCommitter::new()))?;
        commit_winner(engine, url)?;
        Ok(txn.commit(engine)?.unwrap_conflicted())
    };
    let conflicted = conflict(&url)?;
    let later_winners = conflict(&url)?.get_winning_commits(engine)?;
    let other_table_winners = conflict(&other_url)?.get_winning_commits(engine)?;

    let result = conflicted.winner_changes(engine, &later_winners);
    assert!(
        matches!(result, Err(KernelError::StartVersionNotFound { .. })),
        "unexpected result: {result:?}"
    );
    let result = conflicted.winner_changes(engine, &other_table_winners);
    assert_result_error_with_message(result, "different table");
    Ok(())
}
