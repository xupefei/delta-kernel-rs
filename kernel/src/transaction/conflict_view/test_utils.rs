//! Test helpers of the conflict view scenarios.

use url::Url;

use crate::arrow::array::{AsArray, RecordBatch};
use crate::arrow::compute::cast;
use crate::arrow::datatypes::{DataType as ArrowDataType, Int64Type};
use crate::engine::arrow_data::EngineDataArrowExt;
use crate::expressions::{Expression, Predicate, col, column_name};
use crate::plans::ir::nodes::{DynamicScan, FileType};
use crate::plans::{Operation, Plan, PlanBuilder, ScopedPlanExecutor};
use crate::schema::{MetadataColumnSpec, StructField, schema_ref};
use crate::transaction::conflict_view::ConflictView;
use crate::transaction::{ConflictedTransaction, Declarative, UpdateTable};
use crate::{KernelError, KernelResult, Result};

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

/// Returns the non-NULL values of the string column `name` of `batch`, in any Arrow string layout.
pub(crate) fn string_values(batch: &RecordBatch, name: &str) -> KernelResult<Vec<String>> {
    let column = batch
        .column_by_name(name)
        .ok_or_else(|| KernelError::generic(format!("The batch has no column '{name}'")))?;
    let utf8 = cast(column, &ArrowDataType::Utf8)?;
    Ok(utf8
        .as_string::<i32>()
        .iter()
        .flatten()
        .map(str::to_string)
        .collect())
}

/// Returns the `id`, `file_id` and `row_index` of each row of `files`, which are paths relative to
/// `table_root`. The scan applies no deletion vector, so it also returns deleted rows.
pub(crate) fn scan_rows_of_files(
    table_root: &Url,
    files: &[impl AsRef<str>],
) -> KernelResult<PlanBuilder> {
    let root = table_root
        .to_file_path()
        .map_err(|()| KernelError::generic("Table URL is not a file URL"))?;
    let mut rows = Vec::with_capacity(files.len());
    for file in files {
        let file = file.as_ref();
        let size = i64::try_from(std::fs::metadata(root.join(file))?.len())
            .map_err(|e| KernelError::generic(e.to_string()))?;
        rows.push(vec![file.into(), file.into(), size.into(), 0i64.into()]);
    }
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
    PlanBuilder::values(file_schema, rows)?.dynamic_scan(scan)
}

/// Returns the `(id, row_index)` of the rows of `file` that the winners of `conflicted` change.
///
/// `file` is a data file of the table at `table_root`, and its path is also its `file_id`. The
/// file must have a nullable `id` LONG column, and its rows are read with their row index. A row
/// is kept when the winner row changes hold its `(file_id, row_index)`, and when it matches
/// `predicate`, if one is given. A winner row with a NULL `row_index` matches no row of `file`.
/// The result is sorted.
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
    let mut rows = scan_rows_of_files(table_root, &[file])?;
    if let Some(predicate) = predicate {
        rows = rows.filter(predicate)?;
    }
    let plan = rows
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
