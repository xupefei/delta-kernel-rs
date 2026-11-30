//! Merges the staged row deletes of a declarative commit into deletion vectors.
//!
//! The merge reads the `delete_rows` rows of the staged file lookup. For each file, it unions the
//! staged rows with the file's current deletion vector. It runs these plans in order:
//!
//! 1. `dv_merge` loads each current deletion vector. It computes the merged bitmap, and the number
//!    of staged rows that the current deletion vector already deletes.
//! 2. A failure plan keeps the invalid rows and the overlapping rows. The driver reads them and
//!    keeps the least `file_id` of each kind, so the error does not depend on the row order.
//!
//! The merge does not write the merged bitmaps.

use std::sync::Arc;

use delta_kernel_derive::{ToSchema, TryFromStructData};
use url::Url;

use super::lookup::PARSED_STATS_NAME;
use super::{DELETE_ROWS_CHANGE, FILE_ID_NAME};
use crate::expressions::{
    BinaryExpressionOp, Expression, Predicate, StructData, TryFromStructRows, UnaryExpressionOp,
    col, column_name, lit,
};
use crate::plans::{
    Plan, PlanBuilder, PlanExecutorCapabilities, PlanExecutorExt, RelationRef, ScopedPlanExecutor,
};
use crate::schema::{DataType, StructField, ToSchema, schema};
use crate::{KernelError, KernelResult};

/// The result of [`merge_row_deletes`].
#[derive(Debug)]
pub(super) enum DvMergeOutcome {
    /// No staged row overlaps a current deletion vector, and every staged row is valid.
    Merged,
    /// A staged row of `file_id` is already deleted by the file's current deletion vector.
    Overlap { file_id: String },
}

/// Merges the `delete_rows` rows of `lookup` into the deletion vector of each file.
///
/// Returns an error when a staged row is invalid. A row is invalid when its `deleted` bitmap is
/// NULL or empty, when its file has a NULL `numRecords`, or when a row index is at or above the
/// file's `numRecords`. Returns [`DvMergeOutcome::Overlap`] when a staged row is already deleted
/// and its `fail_on_overlap` holds. A NULL `fail_on_overlap` counts as true.
///
/// Returns [`KernelError::Unsupported`] before any read when `executor` does not have full
/// capabilities.
pub(super) fn merge_row_deletes(
    executor: &dyn ScopedPlanExecutor,
    lookup: &RelationRef,
    table_root: &Url,
) -> KernelResult<DvMergeOutcome> {
    if executor.capabilities() != PlanExecutorCapabilities::Full {
        return Err(KernelError::unsupported(
            "Merging staged row deletes needs a plan executor with full capabilities",
        ));
    }
    let merged = executor.execute_and_retain(MERGED_NAME, merge_plan(lookup, table_root)?)?;
    let failing = executor.execute_plan_into::<LeastFailingRows>(failing_rows_plan(&merged)?)?;
    if let Some(file_id) = failing.invalid {
        return Err(invalid_rows_error(&file_id));
    }
    if let Some(file_id) = failing.overlap {
        return Ok(DvMergeOutcome::Overlap { file_id });
    }
    Ok(DvMergeOutcome::Merged)
}

/// The name of the retained `dv_merge` relation.
const MERGED_NAME: &str = "dv_merge";
/// The column of the bitmap of each file's current deletion vector.
const CURRENT_BITMAP: &str = "current_bitmap";
/// The column of the bitmap of each file's current and staged deleted rows.
const MERGED_BITMAP: &str = "merged_bitmap";
/// The column of the number of staged rows that the current deletion vector already deletes.
const OVERLAP_COUNT: &str = "overlap_count";

/// The plan `dv_merge`: each `delete_rows` row, with its `numRecords`, its current deletion vector,
/// the merged bitmap and the overlap count.
///
/// The `stats` are parsed after the filter, so a malformed `stats` of another file in the lookup
/// batch does not reach this plan.
fn merge_plan(lookup: &RelationRef, table_root: &Url) -> KernelResult<Plan> {
    let parsed_stats = schema! { nullable "numRecords": LONG };
    PlanBuilder::relation_source(lookup.clone())
        .filter(Predicate::eq(col!("change"), lit(DELETE_ROWS_CHANGE)))?
        .project_patch(|patch| {
            patch.append(
                StructField::nullable(PARSED_STATS_NAME, parsed_stats.clone()),
                Expression::parse_json(col!("stats"), Arc::new(parsed_stats.clone())),
            )
        })?
        .load_deletion_vectors(
            table_root.clone(),
            column_name!("deletionVector"),
            CURRENT_BITMAP,
        )?
        .project_patch(|patch| {
            patch
                .append(
                    StructField::nullable(MERGED_BITMAP, DataType::BINARY),
                    Expression::bitmap_union([col!(CURRENT_BITMAP), col!("deleted")]),
                )
                .append(
                    StructField::nullable(OVERLAP_COUNT, DataType::LONG),
                    overlap_count(),
                )
        })?
        .build()
}

/// The number of staged rows that the current deletion vector already deletes. It is the number
/// of staged rows, minus the staged rows that the current deletion vector does not delete.
fn overlap_count() -> Expression {
    let new_rows = Expression::bitmap_and_not([col!("deleted"), col!(CURRENT_BITMAP)]);
    Expression::binary(
        BinaryExpressionOp::Minus,
        cardinality(col!("deleted")),
        cardinality(new_rows),
    )
}

/// The plan of the rows that fail: the invalid rows and the overlapping rows of `merged`.
fn failing_rows_plan(merged: &RelationRef) -> KernelResult<Plan> {
    PlanBuilder::relation_source(merged.clone())
        .project(
            Expression::struct_from([
                col!(FILE_ID_NAME),
                Expression::from(invalid_predicate()),
                Expression::coalesce([Expression::from(overlap_predicate()), lit(false)]),
            ]),
            FailingRow::schema_ref().clone(),
        )?
        .filter(Predicate::or(
            Predicate::from_expr(col!("invalid")),
            Predicate::from_expr(col!("overlap")),
        ))?
        .build()
}

/// Whether a staged row is invalid, as [`merge_row_deletes`] says. The predicate is never NULL.
fn invalid_predicate() -> Predicate {
    let num_records = col!(PARSED_STATS_NAME, "numRecords");
    Predicate::or_from([
        Predicate::is_null(col!("deleted")),
        Predicate::eq(cardinality(col!("deleted")), lit(0i64)),
        Predicate::is_null(num_records.clone()),
        Predicate::ge(
            Expression::unary(UnaryExpressionOp::BitmapMax, col!("deleted")),
            num_records,
        ),
    ])
}

/// Whether a staged row overlaps the current deletion vector and its `fail_on_overlap` holds. A
/// NULL `fail_on_overlap` counts as true.
fn overlap_predicate() -> Predicate {
    Predicate::and(
        Predicate::eq(
            Expression::coalesce([col!("fail_on_overlap"), lit(true)]),
            lit(true),
        ),
        Predicate::gt(col!(OVERLAP_COUNT), lit(0i64)),
    )
}

/// The `BitmapCardinality` of `bitmap`.
fn cardinality(bitmap: Expression) -> Expression {
    Expression::unary(UnaryExpressionOp::BitmapCardinality, bitmap)
}

/// A row of the failure plan. It names a file and says whether the file has an invalid staged row,
/// and whether it has an overlapping one.
#[derive(ToSchema, TryFromStructData)]
struct FailingRow {
    file_id: String,
    invalid: bool,
    overlap: bool,
}

/// The least `file_id` of the invalid rows, and of the overlapping rows. The rows stream into this
/// state one at a time, so they are not held in memory.
#[derive(Debug, Default)]
struct LeastFailingRows {
    invalid: Option<String>,
    overlap: Option<String>,
}

impl TryFromStructRows for LeastFailingRows {
    type Row = FailingRow;
    type State = Self;

    fn new_state() -> Self::State {
        Self::default()
    }

    fn push(state: &mut Self::State, row: StructData) -> KernelResult<()> {
        let row = FailingRow::try_from(row)?;
        if row.invalid {
            keep_least(&mut state.invalid, &row.file_id);
        }
        if row.overlap {
            keep_least(&mut state.overlap, &row.file_id);
        }
        Ok(())
    }

    fn finish(state: Self::State) -> KernelResult<Self> {
        Ok(state)
    }
}

/// Replaces `least` with `file_id` when `least` is absent or greater than `file_id`.
fn keep_least(least: &mut Option<String>, file_id: &str) {
    if least.as_deref().is_none_or(|least| file_id < least) {
        *least = Some(file_id.to_string());
    }
}

/// The error for a file with an invalid staged row.
fn invalid_rows_error(file_id: &str) -> KernelError {
    KernelError::invalid_transaction_state(format!(
        "delete_rows_ref cannot delete rows of file '{file_id}': the deleted rows must be a \
         non-empty bitmap, each row index must be below the file's numRecords, and the file must \
         have numRecords"
    ))
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use rstest::rstest;
    use tempfile::TempDir;

    use super::*;
    use crate::Result;
    use crate::engine::sync::plan::{ScopedSyncPlanExecutor, SyncPlanExecutor};
    use crate::expressions::Scalar;
    use crate::plans::{Operation, PlanExecutor, PlanResult};
    use crate::transaction::declarative::lookup::STAGED_FILE_LOOKUP_SCHEMA;
    use crate::transaction::declarative::test_utils::{bitmap_scalar, dv_scalar, inline_dv};
    use crate::unit_test_utils::assert_result_error_with_message;

    /// A staged row of the lookup, with the state that the merge reads.
    struct StagedRows {
        file_id: &'static str,
        /// The staged positions. `None` is NULL.
        deleted: Option<Vec<u64>>,
        num_records: Option<i64>,
        /// The positions of the current inline deletion vector. `None` means no deletion vector.
        current: Option<Vec<u64>>,
        fail_on_overlap: Option<bool>,
    }

    impl StagedRows {
        /// A staged row of `file_id` that deletes `deleted`, in a file of 10 rows with no
        /// deletion vector.
        fn new(file_id: &'static str, deleted: &[u64]) -> Self {
            Self {
                file_id,
                deleted: Some(deleted.to_vec()),
                num_records: Some(10),
                current: None,
                fail_on_overlap: Some(true),
            }
        }
    }

    /// Returns one row of [`STAGED_FILE_LOOKUP_SCHEMA`]. The scan columns that the merge does not
    /// read are null.
    fn lookup_row(row: &StagedRows) -> KernelResult<Vec<Scalar>> {
        STAGED_FILE_LOOKUP_SCHEMA
            .fields()
            .map(|field| {
                let value: Option<Scalar> = match field.name().as_str() {
                    "file_id" => Some(Scalar::from(row.file_id)),
                    "change" => Some(Scalar::from(DELETE_ROWS_CHANGE)),
                    "deleted" => row.deleted.as_deref().map(bitmap_scalar).transpose()?,
                    "fail_on_overlap" => row.fail_on_overlap.map(Scalar::from),
                    "num_records" => row.num_records.map(Scalar::from),
                    "stats" => row.num_records.map(|num_records| {
                        Scalar::from(format!(r#"{{"numRecords":{num_records}}}"#))
                    }),
                    "deletionVector" => row
                        .current
                        .as_deref()
                        .map(|positions| dv_scalar(&inline_dv(positions)?))
                        .transpose()?,
                    "live_adds" => Some(Scalar::from(1i64)),
                    _ => None,
                };
                Ok(value.unwrap_or_else(|| Scalar::Null(field.data_type().clone())))
            })
            .collect()
    }

    /// Retains a lookup of `rows` in `executor`.
    fn retain_lookup(
        executor: &dyn ScopedPlanExecutor,
        rows: &[StagedRows],
    ) -> KernelResult<RelationRef> {
        retain_lookup_batches(executor, &[rows])
    }

    /// Retains a lookup in `executor` with one batch for each element of `batches`.
    fn retain_lookup_batches(
        executor: &dyn ScopedPlanExecutor,
        batches: &[&[StagedRows]],
    ) -> KernelResult<RelationRef> {
        let mut inputs = Vec::with_capacity(batches.len());
        for rows in batches {
            let rows = rows
                .iter()
                .map(lookup_row)
                .collect::<KernelResult<Vec<_>>>()?;
            inputs.push(PlanBuilder::values(
                STAGED_FILE_LOOKUP_SCHEMA.clone(),
                rows,
            )?);
        }
        let plan = PlanBuilder::union_all(inputs)?.build()?;
        executor.execute_and_retain("lookup", plan)
    }

    /// Returns a table root in a new temporary directory. The merge writes its deletion vectors
    /// there.
    fn table_root() -> Result<(TempDir, Url)> {
        let dir = tempfile::tempdir().map_err(KernelError::from)?;
        let root = Url::from_directory_path(dir.path())
            .map_err(|()| KernelError::generic("The temporary directory is not a URL"))?;
        Ok((dir, root))
    }

    /// Returns the names of the files in `dir`, sorted.
    fn file_names(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    /// Retains a lookup of `rows` in `executor`, and merges it.
    fn merge(
        executor: &dyn ScopedPlanExecutor,
        root: &Url,
        rows: &[StagedRows],
    ) -> KernelResult<DvMergeOutcome> {
        let lookup = retain_lookup(executor, rows)?;
        merge_row_deletes(executor, &lookup, root)
    }

    #[rstest]
    #[case::fail_on_overlap(Some(true))]
    #[case::fail_on_overlap_null(None)]
    fn overlap_fails_the_merge(#[case] fail_on_overlap: Option<bool>) -> Result<()> {
        let (dir, root) = table_root()?;
        let executor = SyncPlanExecutor::default().get_scoped();
        let before = file_names(dir.path());
        let mut row = StagedRows::new("f", &[5, 7]);
        row.current = Some(vec![2, 5, 8]);
        row.fail_on_overlap = fail_on_overlap;

        let outcome = merge(&executor, &root, &[row])?;

        assert!(
            matches!(&outcome, DvMergeOutcome::Overlap { file_id } if file_id == "f"),
            "Expected an overlap of f, got {outcome:?}"
        );
        assert_eq!(file_names(dir.path()), before);
        Ok(())
    }

    #[test]
    fn two_overlapping_files_fail_with_the_least_file_id() -> Result<()> {
        let (dir, root) = table_root()?;
        let executor = SyncPlanExecutor::default().get_scoped();
        let before = file_names(dir.path());
        let mut b = StagedRows::new("b", &[5, 7]);
        b.current = Some(vec![5]);
        let mut a = StagedRows::new("a", &[5, 7]);
        a.current = Some(vec![7]);

        let outcome = merge(&executor, &root, &[b, a])?;

        assert!(
            matches!(&outcome, DvMergeOutcome::Overlap { file_id } if file_id == "a"),
            "Expected an overlap of a, got {outcome:?}"
        );
        assert_eq!(file_names(dir.path()), before);
        Ok(())
    }

    #[test]
    fn only_the_overlapping_file_fails_the_merge() -> Result<()> {
        let (_dir, root) = table_root()?;
        let executor = SyncPlanExecutor::default().get_scoped();
        let f = StagedRows::new("f", &[5]);
        let mut g = StagedRows::new("g", &[5]);
        g.current = Some(vec![5]);

        let outcome = merge(&executor, &root, &[f, g])?;

        assert!(
            matches!(&outcome, DvMergeOutcome::Overlap { file_id } if file_id == "g"),
            "Expected an overlap of g, got {outcome:?}"
        );
        Ok(())
    }

    #[derive(Debug, Clone, Copy)]
    enum Invalid {
        EmptyDeleted,
        NullDeleted,
        NullNumRecords,
        PositionAtNumRecords,
    }

    impl Invalid {
        fn apply(self, row: &mut StagedRows) {
            match self {
                Self::EmptyDeleted => row.deleted = Some(Vec::new()),
                Self::NullDeleted => row.deleted = None,
                Self::NullNumRecords => row.num_records = None,
                Self::PositionAtNumRecords => row.deleted = Some(vec![10]),
            }
        }
    }

    #[rstest]
    #[case::empty_deleted(Invalid::EmptyDeleted)]
    #[case::null_deleted(Invalid::NullDeleted)]
    #[case::null_num_records(Invalid::NullNumRecords)]
    #[case::position_at_num_records(Invalid::PositionAtNumRecords)]
    fn invalid_staged_rows_fail_and_name_the_file(#[case] invalid: Invalid) -> Result<()> {
        let (_dir, root) = table_root()?;
        let executor = SyncPlanExecutor::default().get_scoped();
        let mut row = StagedRows::new("f", &[5]);
        invalid.apply(&mut row);

        let result = merge(&executor, &root, &[row]);

        assert_result_error_with_message(result, "delete_rows_ref cannot delete rows of file 'f'");
        Ok(())
    }

    #[test]
    fn invalid_row_wins_over_an_overlapping_file() -> Result<()> {
        let (_dir, root) = table_root()?;
        let executor = SyncPlanExecutor::default().get_scoped();
        let mut invalid = StagedRows::new("a", &[5]);
        invalid.deleted = Some(Vec::new());
        let mut overlapping = StagedRows::new("b", &[5]);
        overlapping.current = Some(vec![5]);

        let result = merge(&executor, &root, &[overlapping, invalid]);

        assert_result_error_with_message(result, "delete_rows_ref cannot delete rows of file 'a'");
        Ok(())
    }

    /// A scoped executor that reports I/O-only capabilities and runs every plan on its inner
    /// executor. It stands in for an engine that cannot run relational plans.
    struct IoOnlyScope(ScopedSyncPlanExecutor);

    impl PlanExecutor for IoOnlyScope {
        fn execute_op(&self, op: Operation) -> KernelResult<PlanResult> {
            self.0.execute_op(op)
        }

        fn capabilities(&self) -> PlanExecutorCapabilities {
            PlanExecutorCapabilities::IoOnly
        }
    }

    impl ScopedPlanExecutor for IoOnlyScope {
        fn execute_and_retain(&self, name: &str, plan: Plan) -> KernelResult<RelationRef> {
            self.0.execute_and_retain(name, plan)
        }
    }

    #[test]
    fn io_only_executor_is_unsupported_and_writes_no_file() -> Result<()> {
        let (dir, root) = table_root()?;
        let executor = IoOnlyScope(SyncPlanExecutor::default().get_scoped());
        let before = file_names(dir.path());

        let result = merge(&executor, &root, &[StagedRows::new("f", &[5])]);

        assert_result_error_with_message(result, "full capabilities");
        assert_eq!(file_names(dir.path()), before);
        Ok(())
    }
}
