use super::{LoserFacts, ensure_supported_loser, view_checks};
use crate::KernelResult;
use crate::plans::{PlanBuilder, ScopedPlanExecutor};
use crate::transaction::conflict_view::ConflictView;
use crate::transaction::rebase::{ConflictChecks, DeleteDelete};

/// Delta's file-level conflict checks, as a [`ConflictChecks`].
///
/// Each method gives the rows of the file-level checks of `detect_conflicts`. A winner
/// deletion-vector update counts as an add for `read_append`, and as a remove for `read_delete`
/// and `delete_delete`. The rows of `read_append` depend on the isolation level and on T's reads,
/// as in `detect_conflicts`.
///
/// It never merges, so each reported conflict fails T. The methods don't check the winner rules,
/// the manifest-commit winners or the row-tracking marks that `detect_conflicts` checks.
///
/// A method returns an error for a table at the SnapshotIsolation level, or for a T that writes a
/// manifest commit. The error is `Unsupported`. A method returns an error for a T that removes or
/// rewrites files and reads nothing. The error is `InvalidTransactionState`.
///
/// Kernel's commit path never calls `FileLevelChecks`. An engine with no row-level conflict check
/// of its own can use it as its [`ConflictChecks`].
#[derive(Debug, Default, Clone, Copy)]
pub struct FileLevelChecks;

impl ConflictChecks for FileLevelChecks {
    fn read_append(
        &self,
        view: &dyn ConflictView,
        ex: &dyn ScopedPlanExecutor,
    ) -> KernelResult<PlanBuilder> {
        ensure_checkable(view)?;
        view_checks::read_append(view, ex)
    }

    fn read_delete(
        &self,
        view: &dyn ConflictView,
        ex: &dyn ScopedPlanExecutor,
    ) -> KernelResult<PlanBuilder> {
        ensure_checkable(view)?;
        view_checks::read_delete(view, ex)
    }

    fn delete_delete(
        &self,
        view: &dyn ConflictView,
        ex: &dyn ScopedPlanExecutor,
    ) -> KernelResult<DeleteDelete> {
        ensure_checkable(view)?;
        Ok(DeleteDelete {
            violations: view_checks::delete_delete(view, ex)?,
            merges: None,
        })
    }
}

/// Runs the guard of base conflict detection on `view`, so that no check plan is returned for a
/// transaction that base detection rejects.
fn ensure_checkable(view: &dyn ConflictView) -> KernelResult<()> {
    ensure_supported_loser(&LoserFacts::from_view(view))
}
