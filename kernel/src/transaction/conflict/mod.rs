//! Engine-driven retries of a transaction whose commit hit a version conflict.
//!
//! Kernel runs no conflict check. The engine lists the winning commits, checks them against its
//! transaction, and decides whether to retry.

use std::slice;
use std::sync::LazyLock;

use super::{ConflictedTransaction, ExecutionMode};
use crate::actions::COMMIT_INFO_NAME;
use crate::committer::{WinningCommit, WinningCommits};
use crate::engine_data::{GetData, RowVisitor, TypedGetData as _};
use crate::schema::{ColumnName, ColumnNamesAndTypes, DataType, SchemaRef, lazy_schema_ref};
use crate::utils::require;
use crate::{Engine, KernelError, KernelResult, Version};

pub(super) mod changes;
mod rebase;
#[cfg(test)]
mod tests;

impl<STATE, MODE: ExecutionMode> ConflictedTransaction<STATE, MODE> {
    /// Lists the commits that won the conflict, from [`Self::conflict_version`] through the latest
    /// version that the committer observes.
    ///
    /// The transaction's committer lists the commits on each call. Kernel reads only the first
    /// winner's `commitInfo.txnId`, to find an earlier attempt of this transaction.
    ///
    /// This method borrows the transaction, so the engine can call it again after an error. The
    /// engine can retry after [`KernelError::IOError`]. Other errors, such as
    /// `KernelError::ObjectStore`, are returned unchanged. A committer without winner discovery
    /// returns [`KernelError::Unsupported`].
    ///
    /// # Errors
    ///
    /// If the first winner is an earlier attempt of this transaction:
    /// - [`KernelError::AlreadyCommitted`];
    /// - [`KernelError::InvalidTransactionState`] instead, if changes were staged after the first
    ///   commit call. That attempt doesn't hold them.
    pub fn get_winning_commits(&self, engine: &dyn Engine) -> KernelResult<WinningCommits> {
        let state = &self.transaction.state;
        let table_root = state.effective_table_config.table_root();
        let winners =
            state
                .committer
                .get_winning_commits(engine, table_root, self.conflict_version)?;
        winners.validate_for_conflict(table_root, self.conflict_version)?;
        if let Some(landed) = find_landed_winner(engine, &winners, &state.txn_id)? {
            return Err(self.landed_attempt_error(landed.version));
        }
        Ok(winners)
    }

    /// The error for an earlier attempt of this transaction that landed at `version`.
    fn landed_attempt_error(&self, version: Version) -> KernelError {
        match self.transaction.state.staged_after_first_attempt {
            true => staged_after_landed_attempt(version),
            false => KernelError::already_committed(version),
        }
    }

    /// Returns the version of the first winner if it is an earlier attempt of this transaction.
    ///
    /// Every commit attempt of a transaction writes the same `commitInfo.txnId`, and an attempt
    /// can land although its commit call failed. [`commit`](super::Transaction::commit) and
    /// [`Self::get_winning_commits`] run the same check.
    ///
    /// `winners` must start at the conflict version, as those of [`Self::get_winning_commits`] do.
    /// A read error is returned unchanged.
    pub(crate) fn find_landed_attempt(
        &self,
        engine: &dyn Engine,
        winners: &WinningCommits,
    ) -> KernelResult<Option<Version>> {
        let state = &self.transaction.state;
        let table_root = state.effective_table_config.table_root();
        winners.validate_for_conflict(table_root, self.conflict_version)?;
        let landed = find_landed_winner(engine, winners, &state.txn_id)?;
        Ok(landed.map(|winner| winner.version))
    }
}

/// Returns the first winner if its `commitInfo.txnId` is `txn_id`.
///
/// Every attempt of a transaction targets its conflict version, so only the first winner can be a
/// landed attempt. Kernel reads only `commitInfo.txnId` from its JSON. A winner that holds `txn_id`
/// and another `txnId` is an error, because it may not be an attempt of the transaction.
pub(crate) fn find_landed_winner<'a>(
    engine: &dyn Engine,
    winners: &'a WinningCommits,
    txn_id: &str,
) -> KernelResult<Option<&'a WinningCommit>> {
    let Some(winner) = winners.first() else {
        return Ok(None);
    };
    let files = slice::from_ref(winner.log_path.file_meta());
    let mut txn_ids = TxnIdVisitor::default();
    for actions in engine
        .json_handler()
        .read_json_files(files, TXN_ID_SCHEMA.clone(), None)?
    {
        txn_ids.visit_rows_of(actions?.as_ref())?;
    }
    if !txn_ids.0.iter().any(|id| id == txn_id) {
        return Ok(None);
    }
    require!(
        txn_ids.0.iter().all(|id| id == txn_id),
        KernelError::generic(format!(
            "The winning commit at version {} holds this txnId and another txnId",
            winner.version
        ))
    );
    Ok(Some(winner))
}

/// The error for an earlier attempt that landed at `version` without the changes staged after the
/// first commit call.
pub(crate) fn staged_after_landed_attempt(version: Version) -> KernelError {
    KernelError::invalid_transaction_state(format!(
        "An earlier attempt of this transaction landed at version {version}, but changes were \
         staged after the first commit attempt"
    ))
}

static TXN_ID_SCHEMA: LazyLock<SchemaRef> = lazy_schema_ref! {
    nullable COMMIT_INFO_NAME: {
        nullable "txnId": STRING,
    },
};

/// Collects the `commitInfo.txnId` values of the visited actions.
#[derive(Default)]
struct TxnIdVisitor(Vec<String>);

impl RowVisitor for TxnIdVisitor {
    fn selected_column_names_and_types(&self) -> (&'static [ColumnName], &'static [DataType]) {
        static NAMES_AND_TYPES: LazyLock<ColumnNamesAndTypes> =
            LazyLock::new(|| TXN_ID_SCHEMA.leaves(None));
        NAMES_AND_TYPES.as_ref()
    }

    fn visit<'a>(&mut self, row_count: usize, getters: &[&'a dyn GetData<'a>]) -> KernelResult<()> {
        for row in 0..row_count {
            self.0.extend(getters[0].get_opt(row, "commitInfo.txnId")?);
        }
        Ok(())
    }
}
