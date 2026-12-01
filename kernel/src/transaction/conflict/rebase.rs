//! The rebase of a conflicted transaction onto the table after the winning commits.

use crate::committer::WinningCommits;
use crate::snapshot::{Snapshot, SnapshotRef};
use crate::transaction::builder::update_table::{update_table_span, write_table_config};
use crate::transaction::{
    ConflictedTransaction, Imperative, Transaction, TransactionState, UpdateTable,
};
use crate::utils::PhantomType;
use crate::{Engine, KernelError, Result};

impl ConflictedTransaction<UpdateTable, Imperative> {
    /// Returns a new transaction on the table after the last winner, with nothing staged.
    ///
    /// Call this when the engine's own conflict checks allow a retry, and
    /// [`Self::find_landed_attempt`] finds no landed attempt. `winners` must come from
    /// [`Self::get_winning_commits`]. The new transaction reads the snapshot at
    /// [`WinningCommits::end_version`], so its commit tries the next version.
    ///
    /// The new transaction keeps the operation and its parameters, the engine info,
    /// `data_change`, the blind-append flag, the `txnId`, the commit timestamp, the committer,
    /// the dedup-validation setting, and the correlation and operation IDs. It keeps the
    /// row-tracking preservation acknowledgement. It keeps the column-default, CHECK-constraint
    /// and generated-column acknowledgements only if the winners changed neither the metadata
    /// nor the protocol, because these rules come from the metadata.
    ///
    /// Everything that the engine staged on this transaction is dropped. The engine stages again,
    /// on the new transaction, its file actions, `txn` application IDs, domain metadata changes,
    /// operation metrics and commit info. The new transaction's [`commit`](Transaction::commit)
    /// runs all its pre-commit checks again, against the new snapshot.
    ///
    /// # Errors
    ///
    /// [`KernelError::Unsupported`] if this transaction changes the schema, the table properties
    /// or the protocol. Kernel can't apply such a change to another snapshot.
    pub fn get_rebaseable(
        self,
        engine: &dyn Engine,
        winners: &WinningCommits,
    ) -> Result<Transaction<UpdateTable, Imperative>> {
        let state = self.transaction.state;
        winners.validate_for_conflict(
            state.effective_table_config.table_root(),
            self.conflict_version,
        )?;
        Ok(Transaction {
            state: rebase_state(engine, state, winners)?,
            staged_data_changes: Imperative::default(),
            _state: PhantomType::default(),
        })
    }
}

/// Builds the state of a transaction on the table after `winners`, with the settings of `old`.
/// Nothing that `old` staged carries over, so the state doesn't depend on the staging mode.
fn rebase_state(
    engine: &dyn Engine,
    old: TransactionState,
    winners: &WinningCommits,
) -> Result<TransactionState> {
    if old.should_emit_metadata || old.should_emit_protocol {
        return Err(KernelError::unsupported(
            "A rebase cannot apply a schema, table property or protocol change to another \
             snapshot",
        )
        .into());
    }
    let read_snapshot = old.read_snapshot_opt.as_ref().ok_or_else(|| {
        KernelError::internal_error("A rebase needs the read snapshot of the transaction")
    })?;
    let latest = build_latest_snapshot(engine, read_snapshot, winners)?;
    let effective_table_config = write_table_config(&latest)?;
    let physical_clustering_columns = latest.reader().get_physical_clustering_columns(engine)?;
    let read_config = read_snapshot.table_configuration();
    let same_rules = read_config.metadata() == effective_table_config.metadata()
        && read_config.protocol() == effective_table_config.protocol();
    Ok(TransactionState {
        span: update_table_span(&latest),
        operation_id: old.operation_id,
        correlation_id: old.correlation_id,
        read_snapshot_opt: Some(latest),
        effective_table_config,
        should_emit_protocol: false,
        should_emit_metadata: false,
        committer: old.committer,
        operation: old.operation,
        operation_parameters: old.operation_parameters,
        operation_metrics: None,
        engine_info: old.engine_info,
        engine_commit_info: None,
        skip_dedup_validation: old.skip_dedup_validation,
        set_transactions: Vec::new(),
        // The in-commit timestamp is computed at commit from this and the new snapshot.
        commit_timestamp: old.commit_timestamp,
        txn_id: old.txn_id,
        user_domain_metadata_additions: Vec::new(),
        system_domain_metadata_additions: Vec::new(),
        provided_row_tracking_high_water_mark: None,
        user_domain_removals: Vec::new(),
        data_change: old.data_change,
        column_defaults_acknowledged: same_rules && old.column_defaults_acknowledged,
        #[cfg(feature = "check-constraints-in-dev")]
        check_constraints_acknowledged: same_rules && old.check_constraints_acknowledged,
        generated_columns_acknowledged: same_rules && old.generated_columns_acknowledged,
        row_tracking_preservation_acknowledged: old.row_tracking_preservation_acknowledged,
        is_blind_append: old.is_blind_append,
        #[cfg(feature = "adaptive-metadata-in-dev")]
        manifest_write: None,
        physical_clustering_columns,
    })
}

/// Builds the snapshot at the last winner from `read_snapshot` and the winners' commit files.
fn build_latest_snapshot(
    engine: &dyn Engine,
    read_snapshot: &SnapshotRef,
    winners: &WinningCommits,
) -> Result<SnapshotRef> {
    let log_tail = winners
        .iter()
        .map(|winner| winner.log_path.clone())
        .collect();
    // The bound keeps the build from reading a commit after the winners.
    Snapshot::builder_from(read_snapshot.clone())
        .at_version(winners.end_version())
        .with_max_catalog_version(winners.end_version())
        .with_log_tail(log_tail)
        .build(engine)
}
