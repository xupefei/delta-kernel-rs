//! The engine's conflict checks for a declarative transaction T that lost a commit race.
//!
//! A [`ConflictChecks`] returns plans over the [`ConflictView`] of T.
//! The plans name the winner versions and files that conflict with T.
//! They also name the files whose deletion vectors T may merge.
//! They give the merged configuration of each domain that both T and a winner set.

use std::sync::LazyLock;

use crate::KernelResult;
use crate::action_reconciliation::plan::VERSION;
use crate::plans::{PlanBuilder, ScopedPlanExecutor};
use crate::schema::{SchemaRef, lazy_schema_ref};
use crate::transaction::conflict_view::ConflictView;
use crate::transaction::declarative::FILE_ID_NAME;
use crate::transaction::occ::Conflict;
use crate::transaction::{Declarative, Transaction, UpdateTable};

mod resolve;

/// The engine's conflict checks for a declarative transaction T that lost a commit race.
///
/// Each method returns plans over `view`. `delete_delete` returns a [`DeleteDelete`] of two plans,
/// and `merge_domains` an optional plan. The caller runs the plans with `ex`, which must be the
/// scope of `view`. Each plan gives rows of the schema that its method's doc names. The caller
/// checks each plan's schema before it runs the plan.
///
/// An engine can delegate `read_append` and `read_delete` to [`FileLevelChecks`], and write
/// only its own `delete_delete`. [`resolve`] trusts the rows that the engine leaves out of
/// `read_append` and `read_delete`. Kernel can't check those rows without the data.
///
/// [`resolve`]: crate::transaction::ConflictedTransaction::resolve
/// [`FileLevelChecks`]: crate::transaction::occ::FileLevelChecks
pub trait ConflictChecks {
    /// Returns the winner adds that T should have read, as rows of
    /// [`CONFLICT_VIOLATIONS_SCHEMA`]. `FileLevelChecks` counts a deletion-vector update as an add
    /// of its file. A check can report fewer rows.
    fn read_append(
        &self,
        view: &dyn ConflictView,
        ex: &dyn ScopedPlanExecutor,
    ) -> KernelResult<PlanBuilder>;

    /// Returns the winner removes of files in T's read files, as rows of
    /// [`CONFLICT_VIOLATIONS_SCHEMA`]. `FileLevelChecks` counts a deletion-vector update as a
    /// removal. A check can report fewer rows.
    ///
    /// For a whole-table read (`TxnFacts::reads_whole_table`), every winner remove of a file
    /// conflicts with T, as base conflict detection does. `txn_read_files` is empty for it.
    /// Otherwise the read files are those that [`ConflictView::txn_read_files`] returns. A read
    /// predicate without read files (`TxnFacts::has_read_files` is false) never reaches `resolve`,
    /// because the commit refuses it.
    fn read_delete(
        &self,
        view: &dyn ConflictView,
        ex: &dyn ScopedPlanExecutor,
    ) -> KernelResult<PlanBuilder>;

    /// Decides, for each row of [`ConflictView::file_conflicts`], whether it is a violation or a
    /// merge. Returns a [`DeleteDelete`], whose violations are rows of
    /// [`CONFLICT_VIOLATIONS_SCHEMA`] and whose merges are rows of [`DV_MERGES_SCHEMA`].
    fn delete_delete(
        &self,
        view: &dyn ConflictView,
        ex: &dyn ScopedPlanExecutor,
    ) -> KernelResult<DeleteDelete>;

    /// Returns an optional plan of the merged configuration of each domain that both T and a
    /// winner set, as rows of [`MERGED_DOMAINS_SCHEMA`].
    ///
    /// `None` and an empty plan merge no domain, so each such domain conflicts. `None` is the
    /// default. A domain that a plan merges takes the merged configuration. It must be a domain
    /// that T sets and that no winner removes, and it can't be a `delta.*` domain.
    fn merge_domains(
        &self,
        _view: &dyn ConflictView,
        _ex: &dyn ScopedPlanExecutor,
    ) -> KernelResult<Option<PlanBuilder>> {
        Ok(None)
    }
}

/// The result of [`ConflictChecks::delete_delete`]. It splits each row of
/// [`ConflictView::file_conflicts`] into a violation or a merge.
///
/// Each row of [`ConflictView::file_conflicts`] must match a row of `violations` by version and
/// `file_id`, or have its file in `merges`. Each file in `merges` must have a row of
/// [`ConflictView::file_conflicts`], must be `mergeable` in all such rows, and must appear once.
pub struct DeleteDelete {
    /// The violations, as rows of [`CONFLICT_VIOLATIONS_SCHEMA`].
    pub violations: PlanBuilder,
    /// The merges, as rows of [`DV_MERGES_SCHEMA`]. `None` merges no file.
    pub merges: Option<PlanBuilder>,
}

/// The result of a rebase of a declarative transaction.
#[non_exhaustive]
pub enum Rebase {
    /// The rebased transaction, on the latest snapshot.
    Rebased(Box<Transaction<UpdateTable, Declarative>>),
    /// The first conflict. A winner rule conflict comes before a file conflict. Among file
    /// conflicts, the least winner version comes first, then read-append, read-delete and
    /// delete-delete. The transaction can't commit.
    Failed(Conflict),
}

/// The rows of a violation: the winner at `version` conflicts with the transaction on `file_id`.
///
/// `file_id` is a file that the winner adds or removes.
pub static CONFLICT_VIOLATIONS_SCHEMA: LazyLock<SchemaRef> = lazy_schema_ref! {
    not_null (VERSION): LONG,
    not_null (FILE_ID_NAME): STRING,
};

/// The rows of a merge: merge the deleted rows of `file_id` into the current deletion vector of
/// that file.
///
/// `fail_on_overlap` says whether the merge fails when the current deletion vector already deletes
/// one of the deleted rows. NULL means true.
pub static DV_MERGES_SCHEMA: LazyLock<SchemaRef> = lazy_schema_ref! {
    not_null (FILE_ID_NAME): STRING,
    nullable "fail_on_overlap": BOOLEAN,
};

/// The rows of a merged domain: the configuration that the transaction commits for `domain`, in
/// place of the values of the transaction and of the winner.
pub static MERGED_DOMAINS_SCHEMA: LazyLock<SchemaRef> = lazy_schema_ref! {
    not_null "domain": STRING,
    not_null "configuration": STRING,
};

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::schema::DataType;

    #[rstest]
    #[case::violations(
        &CONFLICT_VIOLATIONS_SCHEMA,
        &[("version", DataType::LONG, false), ("file_id", DataType::STRING, false)],
    )]
    #[case::dv_merges(
        &DV_MERGES_SCHEMA,
        &[("file_id", DataType::STRING, false), ("fail_on_overlap", DataType::BOOLEAN, true)],
    )]
    #[case::merged_domains(
        &MERGED_DOMAINS_SCHEMA,
        &[("domain", DataType::STRING, false), ("configuration", DataType::STRING, false)],
    )]
    fn schema_has_the_documented_columns(
        #[case] schema: &LazyLock<SchemaRef>,
        #[case] expected: &[(&str, DataType, bool)],
    ) {
        let columns: Vec<(&str, DataType, bool)> = schema
            .fields()
            .map(|field| {
                (
                    field.name().as_str(),
                    field.data_type().clone(),
                    field.is_nullable(),
                )
            })
            .collect();
        assert_eq!(columns, expected);
    }
}
