//! Test helpers of the conflict view scenarios.

use url::Url;

use crate::arrow::array::{AsArray, RecordBatch};
use crate::arrow::datatypes::Int64Type;
use crate::engine::arrow_data::EngineDataArrowExt;
use crate::expressions::{Expression, Predicate, col, column_name};
use crate::plans::ir::nodes::{DynamicScan, FileType};
use crate::plans::{Operation, Plan, PlanBuilder, ScopedPlanExecutor};
use crate::schema::{MetadataColumnSpec, StructField, schema_ref};
use crate::transaction::conflict_view::ConflictView;
use crate::transaction::{ConflictedTransaction, Declarative, UpdateTable};
use crate::{KernelError, Result};

/// Returns the record batches that `plan` produces.
pub(crate) fn execute_batches(
    executor: &dyn ScopedPlanExecutor,
    plan: Plan,
) -> Result<Vec<RecordBatch>> {
    executor
        .execute_op(Operation::QueryPlan(plan))?
        .into_data()?
        .map(|batch| Ok(batch?.try_into_record_batch()?))
        .collect()
}

/// Returns the values of the INT64 column `name` of `batch`.
pub(crate) fn longs(batch: &RecordBatch, name: &str) -> Vec<Option<i64>> {
    batch
        .column_by_name(name)
        .unwrap()
        .as_primitive::<Int64Type>()
        .iter()
        .collect()
}

/// Returns the rows of `file` of the table at `table_root`, with their `id` and `row_index`.
///
/// `file` is a data file of the table, and its path is also its `file_id`. The file must have a
/// nullable `id` LONG column. A row is kept when it matches `predicate`, if one is given.
pub(crate) fn rows_of_file(
    table_root: &Url,
    file: &str,
    predicate: Option<Predicate>,
) -> Result<PlanBuilder> {
    let path = table_root
        .to_file_path()
        .map_err(|_| KernelError::generic("Table URL is not a file URL"))?
        .join(file);
    let size = i64::try_from(std::fs::metadata(&path).map_err(KernelError::from)?.len())
        .map_err(|e| KernelError::generic(e.to_string()))?;

    let file_schema = schema_ref! {
        not_null "path": STRING,
        not_null "file_id": STRING,
        not_null "size": LONG,
        not_null "filemod": LONG,
    };
    let scan_schema = schema_ref! {
        nullable "id": LONG,
        not_null "file_id": STRING,
        (StructField::create_metadata_column("row_index", MetadataColumnSpec::RowIndex)),
    };
    let scan = DynamicScan::try_new(
        &file_schema,
        scan_schema,
        FileType::Parquet,
        table_root.clone(),
        ["file_id"],
        column_name!("path"),
        column_name!("size"),
        column_name!("filemod"),
        None,
    )?;
    let mut rows = PlanBuilder::values(
        file_schema,
        vec![vec![file.into(), file.into(), size.into(), 0i64.into()]],
    )?
    .dynamic_scan(scan)?;
    if let Some(predicate) = predicate {
        rows = rows.filter(predicate)?;
    }
    Ok(rows)
}

/// Returns the `(id, row_index)` of the rows of `file` that the winners of `conflicted` change.
///
/// A row is kept when the winner row changes hold its `(file_id, row_index)`, and when it matches
/// `predicate`, if one is given. A winner row with a NULL `row_index` matches no row of `file`.
/// The result is sorted. See [`rows_of_file`] for the file.
pub(crate) fn changed_rows_of_file(
    conflicted: &ConflictedTransaction<UpdateTable, Declarative>,
    executor: &dyn ScopedPlanExecutor,
    table_root: &Url,
    file: &str,
    predicate: Option<Predicate>,
) -> Result<Vec<(Option<i64>, Option<i64>)>> {
    let winner_rows = PlanBuilder::relation_source(conflicted.winner_row_changes(executor)?)
        .project(
            Expression::struct_from([col!("file_id"), col!("row_index")]),
            schema_ref! { not_null "file_id": STRING, nullable "row_index": LONG },
        )?;
    let plan = rows_of_file(table_root, file, predicate)?
        .semi_join(
            winner_rows,
            [column_name!("file_id"), column_name!("row_index")],
            [column_name!("file_id"), column_name!("row_index")],
        )?
        .build()?;

    let mut changed = Vec::new();
    for batch in execute_batches(executor, plan)? {
        changed.extend(
            longs(&batch, "id")
                .into_iter()
                .zip(longs(&batch, "row_index")),
        );
    }
    changed.sort();
    Ok(changed)
}
