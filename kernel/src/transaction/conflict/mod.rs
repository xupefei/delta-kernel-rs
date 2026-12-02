//! Engine-driven retries of a transaction whose commit hit a version conflict.
//!
//! Kernel runs no conflict check. The engine lists the winning commits, checks them against its
//! transaction, and decides whether to retry.

use std::slice;
use std::sync::LazyLock;

use super::{ConflictedTransaction, ExecutionMode};
use crate::actions::COMMIT_INFO_NAME;
use crate::committer::WinningCommits;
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
    /// The transaction's committer lists the commits on each call. Kernel reads no commit actions.
    /// This method borrows the transaction, so the engine can call it again after an error. The
    /// engine can retry after [`KernelError::IOError`]. Other errors, such as
    /// `KernelError::ObjectStore`, are returned unchanged. A committer without winner discovery
    /// returns [`KernelError::Unsupported`].
    pub fn get_winning_commits(&self, engine: &dyn Engine) -> KernelResult<WinningCommits> {
        let state = &self.transaction.state;
        let table_root = state.effective_table_config.table_root();
        let winners =
            state
                .committer
                .get_winning_commits(engine, table_root, self.conflict_version)?;
        winners.validate_for_conflict(table_root, self.conflict_version)?;
        Ok(winners)
    }

    /// Returns the version of the first winner that is an earlier attempt of this transaction.
    ///
    /// Every commit attempt of a transaction writes the same `commitInfo.txnId`, and an attempt
    /// can land although its commit call failed. If this returns a version, the transaction is
    /// committed at that version, and the engine must not commit it again. The version holds the
    /// staged changes of the first attempt, so don't change them before a retry.
    ///
    /// This finds only attempts whose commit returned
    /// [`CommitResult::Retryable`](super::CommitResult::Retryable) or
    /// [`CommitResult::Conflicted`](super::CommitResult::Conflicted). A commit call that
    /// returns `Err` gives no transaction, so this method can't find its attempt. The `txnId`
    /// exists only in memory. A transaction built again from the table, for example after a
    /// restart, gets a new `txnId`. A rebased transaction keeps the `txnId`, so this method still
    /// finds its attempts.
    ///
    /// `winners` must come from [`Self::get_winning_commits`]. Kernel selects only
    /// `commitInfo.txnId` from each winner's JSON, and returns a read error unchanged. A winner
    /// that holds this `txnId` and another `txnId` is an error, because it may not be an attempt
    /// of this transaction.
    pub fn find_landed_attempt(
        &self,
        engine: &dyn Engine,
        winners: &WinningCommits,
    ) -> KernelResult<Option<Version>> {
        let state = &self.transaction.state;
        let table_root = state.effective_table_config.table_root();
        winners.validate_for_conflict(table_root, self.conflict_version)?;
        for winner in winners {
            let files = slice::from_ref(winner.log_path.file_meta());
            let schema = TXN_ID_SCHEMA.clone();
            let mut txn_ids = TxnIdVisitor::default();
            for actions in engine.json_handler().read_json_files(files, schema, None)? {
                txn_ids.visit_rows_of(actions?.as_ref())?;
            }
            if txn_ids.0.contains(&state.txn_id) {
                require!(
                    txn_ids.0.iter().all(|id| *id == state.txn_id),
                    KernelError::generic(format!(
                        "The winning commit at version {} holds this txnId and another txnId",
                        winner.version
                    ))
                );
                return Ok(Some(winner.version));
            }
        }
        Ok(None)
    }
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
