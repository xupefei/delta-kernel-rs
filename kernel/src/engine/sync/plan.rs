//! A synchronous [`PlanExecutor`] for tests, backed by the sync storage helpers.
//!
//! The query path evaluates a [`Plan`] eagerly, materializing every node's output in full before
//! its consumers run. Streaming is not needed because this executor only serves tests, which never
//! approach memory limits.
//
// TODO: The `IoOperation` paths will eventually be used to replace SyncEngine with an
// PlanBasedEngine (backed by this PlanExecutor)

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use bytes::Bytes;
use itertools::Itertools;
use roaring::RoaringTreemap;
use url::Url;

use super::aggs::eval_aggregate;
use super::json::try_create_from_json;
use super::parquet::{parquet_footer, try_create_from_parquet};
use super::prefix_sum::eval_prefix_sum;
use super::storage::SyncStorageHandler;
use super::{put_bytes, read_files_arrow};
use crate::actions::deletion_vector::{
    DeletionVectorDescriptor, DeletionVectorPath, check_bitmap_positions, encode_bitmap_data,
    parse_bitmap_data, read_dv_file,
};
use crate::actions::deletion_vector_writer::{KernelDeletionVector, StreamingDeletionVectorWriter};
use crate::actions::visitors::visit_deletion_vector_at;
use crate::arrow::array::{
    Array, ArrayRef, BinaryArray, BooleanArray, Int64Array, ListArray, RecordBatch, StringArray,
    UInt64Array,
};
use crate::arrow::compute::{filter_record_batch, take_record_batch};
use crate::arrow::datatypes::{DataType as ArrowDataType, Field, Schema as ArrowSchema};
use crate::arrow::row::{OwnedRow, RowConverter, SortField};
use crate::engine::arrow_conversion::{TryFromArrow as _, TryIntoArrow as _};
use crate::engine::arrow_data::{ArrowEngineData, EngineDataArrowExt};
use crate::engine::arrow_expression::evaluate_expression::{
    check_binary_total_len, extract_column_ref,
};
use crate::engine::arrow_expression::{ArrowEvaluationHandler, extract_column};
use crate::engine::arrow_utils::{
    as_logical_binary, coerce_columns_to_schema, fix_record_batch_nested_null_masks, to_json_bytes,
    to_parquet_bytes, validate_file_values_for_write,
};
use crate::engine::data_file_writer_options;
use crate::engine_data::{EngineData, GetData, RowVisitor, TypedGetData as _};
use crate::expressions::{ArrayData, ColumnName, PredicateRef, Scalar};
use crate::object_store::DynObjectStore;
use crate::plans::ir::nodes::{
    DynamicScan, ExplodeBitmap, FILE_META_SCHEMA, FileType, LoadDeletionVectors, Operator, Project,
    RelationId, RelationRef, ScanFile, ScanJson, ScanParquet, SemiJoin, Values,
    WriteDeletionVectors, WriteJson, WriteParquet,
};
use crate::plans::ir::plan::{Plan, PlanNode};
use crate::plans::{IoOperation, Operation, PlanExecutor, PlanResult, ScopedPlanExecutor};
use crate::schema::{
    ArrayType, ColumnNamesAndTypes, DataType, SchemaRef, StructType, ToSchema, schema_ref,
};
use crate::utils::random_alphanumeric_prefix;
use crate::{
    EvaluationHandler as _, FileMeta, FilteredEngineData, KernelError, KernelResult,
    KernelResultIterator, StorageHandler,
};

/// A synchronous, test-only [`PlanExecutor`].
///
/// Scans read files through the sync module's Arrow read core, which also backs the
/// [`JsonHandler`] and [`ParquetHandler`] traits. [`IoOperation`]s use the sync storage handler.
///
/// All I/O is performed synchronously via [`futures::executor::block_on`]; cloud-backed stores are
/// not supported (see [`super`] module docs).
///
/// [`JsonHandler`]: crate::JsonHandler
/// [`ParquetHandler`]: crate::ParquetHandler
#[derive(Clone)]
pub struct SyncPlanExecutor {
    storage: Arc<SyncStorageHandler>,
}

// Distinct IDs prevent a ref from another scope from resolving to a local relation.
static NEXT_RELATION_ID: AtomicU64 = AtomicU64::new(0);

/// A synchronous plan executor that retains relations for its own lifetime.
pub struct ScopedSyncPlanExecutor {
    executor: SyncPlanExecutor,
    relation_store: RelationStore,
}

type RelationStore = Mutex<HashMap<RelationId, RetainedRelation>>;

struct RetainedRelation {
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
}

impl SyncPlanExecutor {
    /// Create a `SyncPlanExecutor` over `store`, or over a per-URL [`LocalFileSystem`] when `None`.
    ///
    /// [`LocalFileSystem`]: crate::object_store::local::LocalFileSystem
    pub fn new(store: Option<Arc<DynObjectStore>>) -> Self {
        Self {
            storage: Arc::new(SyncStorageHandler::new(store)),
        }
    }

    /// Returns an executor that retains relations until the scope is dropped.
    pub fn get_scoped(&self) -> ScopedSyncPlanExecutor {
        ScopedSyncPlanExecutor {
            executor: self.clone(),
            relation_store: Mutex::new(HashMap::new()),
        }
    }
}

impl ScopedSyncPlanExecutor {
    /// Retains an Arrow batch and returns a ref readable until this scope is dropped.
    /// `name` is prepended to the relation ID as a debug hint.
    ///
    /// Returns an error if `schema` differs from the batch schema or retention fails.
    pub fn create_ref(
        &self,
        name: &str,
        schema: SchemaRef,
        record_batch: RecordBatch,
    ) -> KernelResult<RelationRef> {
        retain_relation(&self.relation_store, name, schema, vec![record_batch])
    }
}

// Convenience constructor for tests that don't customize the object store.
impl Default for SyncPlanExecutor {
    fn default() -> Self {
        Self::new(None)
    }
}

impl PlanExecutor for SyncPlanExecutor {
    fn execute_op(&self, op: Operation) -> KernelResult<PlanResult> {
        self.execute_op_with_relation_store(op, None)
    }
}

impl PlanExecutor for ScopedSyncPlanExecutor {
    fn execute_op(&self, op: Operation) -> KernelResult<PlanResult> {
        self.executor
            .execute_op_with_relation_store(op, Some(&self.relation_store))
    }
}

impl ScopedPlanExecutor for ScopedSyncPlanExecutor {
    fn execute_and_retain(&self, name: &str, plan: Plan) -> KernelResult<RelationRef> {
        let schema = Arc::clone(&plan.schema);
        let batches = self.executor.eval_plan(plan, Some(&self.relation_store))?;
        retain_relation(&self.relation_store, name, schema, batches)
    }
}

impl SyncPlanExecutor {
    fn execute_op_with_relation_store(
        &self,
        op: Operation,
        relation_store: Option<&RelationStore>,
    ) -> KernelResult<PlanResult> {
        match op {
            Operation::IoOperation(io_op) => self.execute_io(io_op),
            Operation::QueryPlan(query) => self.execute_query(query, relation_store),
        }
    }

    fn execute_io(&self, op: IoOperation) -> KernelResult<PlanResult> {
        match op {
            IoOperation::FileListing { url, end } => {
                // `StorageHandler::list_from` returns a non-`Send` iterator, so we collect into
                // a `Vec` first to convert into a `Send` iterator.
                // TODO(#2619): Evaluate whether StorageHandler should just return `Send` iterators
                let metas: Vec<KernelResult<FileMeta>> =
                    self.storage.list_from(&url, end.as_ref())?.collect();
                Ok(PlanResult::FileMeta(Box::new(metas.into_iter())))
            }
            IoOperation::ReadBytes { files } => {
                // `StorageHandler::read_files` returns a non-`Send` iterator, so we collect into
                // a `Vec` first to convert into a `Send` iterator.
                // TODO(#2619): Evaluate whether StorageHandler should just return `Send` iterators
                let bytes: Vec<KernelResult<Bytes>> = self.storage.read_files(files)?.collect();
                Ok(PlanResult::Bytes(Box::new(bytes.into_iter())))
            }
            IoOperation::WriteBytes {
                url,
                data,
                overwrite,
            } => {
                self.storage.put(&url, data, overwrite)?;
                Ok(PlanResult::Unit)
            }
            IoOperation::HeadFile { url } => {
                let meta = self.storage.head(&url)?;
                Ok(PlanResult::FileMeta(Box::new(std::iter::once(Ok(meta)))))
            }
            IoOperation::AtomicCopy {
                source,
                destination,
            } => {
                self.storage.copy_atomic(&source, &destination)?;
                Ok(PlanResult::Unit)
            }
            IoOperation::ParquetFooter { file } => {
                let footer = parquet_footer(self.storage.store(), &file)?;
                Ok(PlanResult::ParquetFooter(footer))
            }
        }
    }

    /// Evaluates `query` by materializing each node's output in slice (topological) order, then
    /// streams the terminal (last) node's batches to the caller.
    fn execute_query(
        &self,
        query: Plan,
        relation_store: Option<&RelationStore>,
    ) -> KernelResult<PlanResult> {
        let terminal = self.eval_plan(query, relation_store)?;
        let batches = terminal
            .into_iter()
            .map(|batch| Ok(Box::new(ArrowEngineData::new(batch)) as _));
        Ok(PlanResult::Data(Box::new(batches)))
    }

    fn eval_plan(
        &self,
        plan: Plan,
        relation_store: Option<&RelationStore>,
    ) -> KernelResult<Vec<RecordBatch>> {
        let mut outputs: Vec<Vec<RecordBatch>> = Vec::with_capacity(plan.nodes.len());
        for node in plan.nodes {
            let output = self.eval_node(node, &outputs, relation_store)?;
            // Every consumer, including the caller of the final node, sees nested children with
            // their ancestors' null masks applied. Project can introduce new nullable structs.
            outputs.push(
                output
                    .into_iter()
                    .map(fix_record_batch_nested_null_masks)
                    .try_collect()?,
            );
        }
        outputs
            .pop()
            .ok_or_else(|| KernelError::generic("plan has no nodes"))
    }

    /// Evaluates a single plan node. `node.inputs` are indices into `outputs`, the
    /// already-materialized results of every prior node, in the node's declared input order.
    fn eval_node(
        &self,
        node: PlanNode,
        results: &[Vec<RecordBatch>],
        relation_store: Option<&RelationStore>,
    ) -> KernelResult<Vec<RecordBatch>> {
        let PlanNode { op, inputs } = node;
        match op {
            Operator::ScanJson(ScanJson {
                files,
                file_constant_columns,
                schema,
            }) => self.eval_scan(FileType::Json, files, file_constant_columns, schema),
            Operator::ScanParquet(ScanParquet {
                files,
                file_constant_columns,
                schema,
            }) => self.eval_scan(FileType::Parquet, files, file_constant_columns, schema),
            Operator::Values(values) => Ok(vec![values_to_record_batch(values)?]),
            Operator::RelationSource(relation_ref) => {
                self.eval_relation_source(&relation_ref, relation_store)
            }
            Operator::UnionAll(_) => Ok(Vec::from_iter(
                inputs.iter().flat_map(|&i| results[i].iter().cloned()),
            )),
            Operator::Project(project) => eval_project(project, &results[inputs[0]]),
            Operator::Filter(filter) => eval_filter(filter.predicate, &results[inputs[0]]),
            Operator::DynamicScan(dynamic_scan) => {
                self.eval_dynamic_scan(dynamic_scan, &results[inputs[0]])
            }
            Operator::Aggregate(aggregate) => eval_aggregate(&aggregate, &results[inputs[0]]),
            Operator::PrefixSum(prefix_sum) => eval_prefix_sum(&prefix_sum, &results[inputs[0]]),
            Operator::LoadDeletionVectors(load) => {
                self.eval_load_deletion_vectors(&load, &results[inputs[0]])
            }
            Operator::ExplodeBitmap(explode) => {
                self.eval_explode_bitmap(&explode, &results[inputs[0]])
            }
            Operator::WriteDeletionVectors(write) => {
                self.eval_write_deletion_vectors(&write, &results[inputs[0]])
            }
            Operator::WriteJson(write) => {
                self.eval_write_json(&write, inputs.iter().flat_map(|&i| results[i].iter()))
            }
            Operator::WriteParquet(write) => {
                self.eval_write_parquet(&write, inputs.iter().flat_map(|&i| results[i].iter()))
            }
            Operator::SemiJoin(join) => {
                eval_semi_join(join, &results[inputs[0]], &results[inputs[1]])
            }
        }
    }

    fn eval_write_json<'a>(
        &self,
        write: &WriteJson,
        input: impl Iterator<Item = &'a RecordBatch> + Clone + Send,
    ) -> KernelResult<Vec<RecordBatch>> {
        let WriteJson {
            schema,
            file_path,
            overwrite,
            // This executor preserves input order even when `ordered` is false.
            ordered: _ordered,
        } = write;
        let arrow_schema: ArrowSchema = schema
            .as_ref()
            .try_into_arrow()
            .map_err(|err| KernelError::schema(format!("Unsupported write schema: {err}")))?;
        for batch in input.clone() {
            if batch.schema().as_ref() != &arrow_schema {
                return Err(KernelError::schema(
                    "Write input batch schema does not match the declared schema",
                ));
            }
        }
        if input.clone().all(|batch| batch.num_rows() == 0) {
            return Err(KernelError::generic(
                "Write requires at least one input row",
            ));
        }
        let bytes = to_json_bytes(input.map(|batch| {
            Ok(FilteredEngineData::with_all_rows_selected(Box::new(
                ArrowEngineData::new(batch.clone()),
            )))
        }))?;
        Ok(vec![self.write_file_result(
            file_path,
            bytes.into(),
            *overwrite,
        )?])
    }

    fn eval_write_parquet<'a>(
        &self,
        write: &WriteParquet,
        input: impl Iterator<Item = &'a RecordBatch>,
    ) -> KernelResult<Vec<RecordBatch>> {
        let input = input.cloned().collect::<Vec<_>>();
        if input.iter().all(|batch| batch.num_rows() == 0) {
            return Err(KernelError::generic(
                "Write requires at least one input row",
            ));
        }
        let stats = if write.stats_agg.is_empty() {
            vec![]
        } else {
            eval_aggregate(&write.to_aggregate()?, &input)?
        };
        let output_schema = Arc::new(write.output_schema.as_ref().try_into_arrow()?);
        let schema: Arc<ArrowSchema> = Arc::new(write.write_schema.as_ref().try_into_arrow()?);
        let options = data_file_writer_options(&schema, &write.write_schema)?;
        // Input order is preserved even when `ordered` is false.
        let batches = input.into_iter().map(|batch| {
            validate_file_values_for_write(&batch, &write.write_schema)?;
            Ok(batch)
        });
        let bytes = to_parquet_bytes(schema, options, batches)?;
        let meta = self.write_file_result(&write.file_path, bytes.into(), write.overwrite)?;
        let columns = meta
            .columns()
            .iter()
            .chain(stats.iter().flat_map(|batch| batch.columns()))
            .cloned()
            .collect_vec();
        Ok(vec![RecordBatch::try_new(output_schema, columns)?])
    }

    fn write_file_result(
        &self,
        file_path: &url::Url,
        bytes: Bytes,
        overwrite: bool,
    ) -> KernelResult<RecordBatch> {
        put_bytes(self.storage.store(), file_path, bytes, overwrite)?;
        let meta = self.storage.head(file_path)?;
        let size = i64::try_from(meta.size)
            .map_err(|_| KernelError::generic("Written file size exceeds LONG range"))?;
        values_to_record_batch(Values::new(
            FILE_META_SCHEMA.clone(),
            vec![vec![
                meta.location.to_string().into(),
                size.into(),
                meta.last_modified.into(),
            ]],
        ))
    }

    /// Reads `files` as `file_type`, broadcasting each file's [`ScanFile::file_constants`] into the
    /// output columns named by `file_constant_columns` (see [`ScanParquet`]). Columns not sourced
    /// from a file constant are read from the file itself.
    ///
    /// Files are read one at a time so each batch stays associated with the file whose constants
    /// must be broadcast onto it.
    fn eval_scan(
        &self,
        file_type: FileType,
        files: Vec<ScanFile>,
        file_constant_columns: Vec<String>,
        schema: SchemaRef,
    ) -> KernelResult<Vec<RecordBatch>> {
        // The engine reads only the non-constant columns; constants are spliced in afterwards.
        let read_fields = schema
            .fields()
            .filter(|f| !file_constant_columns.contains(f.name()))
            .cloned();
        let read_schema = Arc::new(StructType::try_new(read_fields)?);
        let output_schema: Arc<ArrowSchema> = Arc::new(schema.as_ref().try_into_arrow()?);

        let store = self.storage.store();
        let mut batches = Vec::new();
        for file in files {
            let metas = [file.meta.clone()];
            let read_schema = read_schema.clone();
            // The two constructors have distinct `impl Iterator` types, so box to unify the arms.
            let data: Box<dyn KernelResultIterator<ArrowEngineData>> = match file_type {
                FileType::Json => Box::new(read_files_arrow(
                    store,
                    &metas,
                    read_schema,
                    None,
                    try_create_from_json,
                )),
                FileType::Parquet => Box::new(read_files_arrow(
                    store,
                    &metas,
                    read_schema,
                    None,
                    try_create_from_parquet,
                )),
            };
            for batch in data {
                let batch: RecordBatch = batch?.into();
                let columns = splice_file_constants(
                    batch,
                    &schema,
                    &file_constant_columns,
                    &file.file_constants,
                )?;
                // Reconcile writer-chosen map/list field names to `output_schema`'s before
                // `try_new` asserts the schema. See `coerce_columns_to_schema`.
                let columns = coerce_columns_to_schema(columns, &output_schema)?;
                batches.push(RecordBatch::try_new(output_schema.clone(), columns)?);
            }
        }
        Ok(batches)
    }

    /// Reads files named by `input` rows.
    fn eval_dynamic_scan(
        &self,
        dynamic_scan: DynamicScan,
        input: &[RecordBatch],
    ) -> KernelResult<Vec<RecordBatch>> {
        let files = dynamic_scan_files(&dynamic_scan, input)?;
        self.eval_scan(
            dynamic_scan.file_type,
            files,
            dynamic_scan.file_constant_columns,
            dynamic_scan.schema,
        )
    }

    /// Appends the deletion vector of each input row as a BINARY `bitmapData` column.
    ///
    /// Input columns pass through unchanged, as `eval_filter` does. The descriptor columns keep
    /// the input's Arrow types, which can differ from the kernel schema in string layout or in the
    /// nullability of descriptor fields. See [`validate_input_batch`].
    fn eval_load_deletion_vectors(
        &self,
        load: &LoadDeletionVectors,
        input: &[RecordBatch],
    ) -> KernelResult<Vec<RecordBatch>> {
        let input_schema = load.input_schema()?;
        load.validate_input(&input_schema)?;
        let arrow_input_schema: ArrowSchema = input_schema.as_ref().try_into_arrow()?;
        let storage: Arc<dyn StorageHandler> = self.storage.clone();
        input
            .iter()
            .map(|batch| {
                validate_input_batch(batch, &arrow_input_schema, Some(&load.dv_column))?;
                let mut encoded = Vec::with_capacity(batch.num_rows());
                // Descriptors in one batch often share a file, so each file is read once.
                let mut files = HashMap::new();
                for descriptor in dv_descriptors(batch, &load.dv_column)? {
                    let bitmap = match &descriptor {
                        Some(descriptor) => {
                            read_checked_dv(descriptor, &storage, &load.table_root, &mut files)?
                        }
                        None => RoaringTreemap::new(),
                    };
                    encoded.push(encode_bitmap_data(&bitmap)?);
                }
                check_binary_total_len("LoadDeletionVectors", encoded.iter().map(Vec::len))?;
                append_column(
                    batch,
                    Field::new(&load.output, ArrowDataType::Binary, false),
                    Arc::new(BinaryArray::from_iter_values(encoded)),
                )
            })
            .collect()
    }

    /// Emits one row per position of each input row's bitmap. Each output row repeats the input
    /// columns of its source row. A row with a NULL bitmap or NULL ancestor emits nothing.
    fn eval_explode_bitmap(
        &self,
        explode: &ExplodeBitmap,
        input: &[RecordBatch],
    ) -> KernelResult<Vec<RecordBatch>> {
        // Run the node and batch checks before the first row is emitted. A struct literal skips
        // `ExplodeBitmap::try_new`, so the node is validated here too.
        let input_schema = explode.input_schema()?;
        explode.validate_input(&input_schema)?;
        let arrow_input_schema: ArrowSchema = input_schema.as_ref().try_into_arrow()?;
        let mut batches = Vec::new();
        for batch in input {
            validate_input_batch(batch, &arrow_input_schema, None)?;
            let bitmaps = parse_nullable_bitmap_column(batch, &explode.bitmap_column)?;
            // `parse_bitmap_data` rejects positions above `i64::MAX`, so each position fits LONG.
            let mut pairs = bitmaps
                .iter()
                .enumerate()
                .flat_map(|(row, bitmap)| {
                    bitmap
                        .iter()
                        .flat_map(|bitmap| bitmap.iter())
                        .map(move |position| (row as u64, position as i64))
                })
                .peekable();
            let mut source_rows = Vec::new();
            let mut positions = Vec::new();
            while let Some((row, position)) = pairs.next() {
                source_rows.push(row);
                positions.push(position);
                if positions.len() == EXPLODE_BITMAP_BATCH_ROWS || pairs.peek().is_none() {
                    batches.push(explode_batch(
                        batch,
                        &explode.output,
                        &source_rows,
                        &positions,
                    )?);
                    source_rows.clear();
                    positions.clear();
                }
            }
        }
        Ok(batches)
    }

    /// Writes the bitmap of each input row into one new DV file, and appends each row's
    /// descriptor. No file is written when the input has no rows.
    fn eval_write_deletion_vectors(
        &self,
        write: &WriteDeletionVectors,
        input: &[RecordBatch],
    ) -> KernelResult<Vec<RecordBatch>> {
        // Run every step that can fail before the write, so an error leaves no file. A struct
        // literal skips `WriteDeletionVectors::try_new`, so the node is validated here too.
        let input_schema = write.input_schema()?;
        write.validate_input(&input_schema)?;
        let arrow_input_schema: ArrowSchema = input_schema.as_ref().try_into_arrow()?;
        for batch in input {
            validate_input_batch(batch, &arrow_input_schema, None)?;
        }
        let output_field = write.schema.fields().last().ok_or_else(|| {
            KernelError::internal_error("write deletion vectors schema has no output column")
        })?;
        let descriptor_field: Field = output_field.try_into_arrow()?;
        let descriptor_schema = schema_ref! {
            not_null (write.output.clone()): (DeletionVectorDescriptor::to_schema()),
        };
        let row_count: usize = input.iter().map(RecordBatch::num_rows).sum();
        if row_count == 0 {
            return Ok(vec![]);
        }
        let mut bitmaps = Vec::with_capacity(row_count);
        for batch in input {
            bitmaps.extend(parse_bitmap_column(batch, &write.bitmap_column)?);
        }

        let prefix = write
            .random_prefix_length
            .map(random_alphanumeric_prefix)
            .unwrap_or_default();
        let dv_path = DeletionVectorPath::new(write.table_root.clone(), prefix);
        let mut dv_bytes = Vec::new();
        let mut dv_writer = StreamingDeletionVectorWriter::new(&mut dv_bytes);
        let results = bitmaps
            .into_iter()
            .map(|bitmap| dv_writer.write_deletion_vector(KernelDeletionVector::from(bitmap)))
            .collect::<KernelResult<Vec<_>>>()?;
        dv_writer.finalize()?;

        let mut descriptors = results
            .into_iter()
            .map(|result| Scalar::from(result.to_descriptor(&dv_path)));
        // No input data can make the steps below fail. The checks above fix the input columns and
        // the output field, and the descriptors match the row count.
        let batches = input
            .iter()
            .map(|batch| {
                let rows = descriptors
                    .by_ref()
                    .take(batch.num_rows())
                    .map(|descriptor| vec![descriptor])
                    .collect();
                let descriptor_column =
                    values_to_record_batch(Values::new(Arc::clone(&descriptor_schema), rows))?;
                append_column(
                    batch,
                    descriptor_field.clone(),
                    Arc::clone(descriptor_column.column(0)),
                )
            })
            .collect::<KernelResult<Vec<_>>>()?;

        // `put_bytes` with `overwrite = false` creates the file only if it does not exist. The file
        // is stored last, so an error above leaves no file. `write_file_result` is create-only only
        // when its caller passes `overwrite = false`.
        put_bytes(
            self.storage.store(),
            &dv_path.absolute_path()?,
            Bytes::from(dv_bytes),
            false,
        )?;
        Ok(batches)
    }

    fn eval_relation_source(
        &self,
        relation_ref: &RelationRef,
        relation_store: Option<&RelationStore>,
    ) -> KernelResult<Vec<RecordBatch>> {
        let relation_store = relation_store.ok_or_else(|| {
            KernelError::unsupported("RelationSource requires an executor that can store relations")
        })?;
        let retained_relations = relation_store
            .lock()
            .map_err(|_| KernelError::internal_error("retained relations mutex poisoned"))?;
        let retained = retained_relations.get(relation_ref.id()).ok_or_else(|| {
            KernelError::generic(format!(
                "RelationSource references unknown relation id {}",
                relation_ref.id()
            ))
        })?;
        // TODO(#3485): schema equality currently does not consider field order.
        if &retained.schema != relation_ref.schema() {
            return Err(KernelError::generic(format!(
                "RelationSource schema does not match retained relation id {}",
                relation_ref.id()
            )));
        }
        // RecordBatch clones share their Arrow arrays and is relatively cheap.
        Ok(retained.batches.clone())
    }
}

fn retain_relation(
    relation_store: &RelationStore,
    name: &str,
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
) -> KernelResult<RelationRef> {
    validate_relation_batches(&schema, &batches)?;
    let counter = NEXT_RELATION_ID
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .map_err(|_| KernelError::internal_error("relation id space exhausted"))?;
    let id = format!("{name}-{counter}");
    relation_store
        .lock()
        .map_err(|_| KernelError::internal_error("retained relations mutex poisoned"))?
        .insert(
            id.clone(),
            RetainedRelation {
                schema: schema.clone(),
                batches,
            },
        );
    Ok(RelationRef::new(id, schema))
}

fn validate_relation_batches(schema: &SchemaRef, batches: &[RecordBatch]) -> KernelResult<()> {
    let arrow_schema: ArrowSchema = schema.as_ref().try_into_arrow()?;
    for batch in batches {
        if batch.schema().as_ref() != &arrow_schema {
            return Err(KernelError::generic(
                "record batch schema does not match relation schema",
            ));
        }
    }
    Ok(())
}

fn dynamic_scan_files(
    dynamic_scan: &DynamicScan,
    input: &[RecordBatch],
) -> KernelResult<Vec<ScanFile>> {
    let mut files = Vec::new();
    for batch in input {
        let path = extract_column_ref(batch, dynamic_scan.path_column.path())?;
        let path = path.as_any().downcast_ref::<StringArray>().ok_or_else(|| {
            KernelError::generic(format!(
                "Expected STRING Load path, got {:?}",
                path.data_type()
            ))
        })?;
        let size = extract_column_ref(batch, dynamic_scan.file_size_column.path())?;
        let size = size.as_any().downcast_ref::<Int64Array>().ok_or_else(|| {
            KernelError::generic(format!(
                "Expected LONG Load file size, got {:?}",
                size.data_type()
            ))
        })?;
        let last_modified = extract_column_ref(batch, dynamic_scan.last_modified_column.path())?;
        let last_modified = last_modified
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| {
                KernelError::generic(format!(
                    "Expected LONG Load last modified, got {:?}",
                    last_modified.data_type()
                ))
            })?;
        let dv = dynamic_scan
            .dv_column
            .as_ref()
            .map(|dv_column| NestedColumn::try_new(batch, dv_column))
            .transpose()?;

        for row in 0..batch.num_rows() {
            if path.is_null(row) {
                return Err(KernelError::generic("DynamicScan path must not be null"));
            }
            if let Some(dv) = &dv
                && dv.is_present(row)
            {
                return Err(KernelError::unsupported(
                    "SyncPlanExecutor DynamicScan with deletion vectors",
                ));
            }
            let path = path.value(row);
            let location = dynamic_scan.base_url.join(path)?;
            if size.is_null(row) {
                return Err(KernelError::generic(
                    "DynamicScan file size must not be null",
                ));
            }
            let size = size.value(row);
            if size <= 0 {
                return Err(KernelError::generic(
                    "DynamicScan file size must be positive",
                ));
            }
            let size = u64::try_from(size)
                .map_err(|_| KernelError::generic("DynamicScan file size must fit in a u64"))?;
            if last_modified.is_null(row) {
                return Err(KernelError::generic(
                    "DynamicScan last-modified time must not be null",
                ));
            }
            let last_modified = last_modified.value(row);
            let file_constants = dynamic_scan
                .file_constant_columns
                .iter()
                .map(|name| scalar_value(extract_column_ref(batch, &[name])?.as_ref(), row))
                .try_collect()?;
            files.push(ScanFile {
                meta: FileMeta {
                    location,
                    last_modified,
                    size,
                },
                file_constants,
            });
        }
    }
    Ok(files)
}

/// A column of a batch and its ancestor columns. Row `i` is present when the column and every
/// ancestor are non-NULL at `i`.
struct NestedColumn<'a> {
    column: &'a ArrayRef,
    ancestors: Vec<&'a ArrayRef>,
}

impl<'a> NestedColumn<'a> {
    fn try_new(batch: &'a RecordBatch, name: &ColumnName) -> KernelResult<Self> {
        let path = name.path();
        let column = extract_column_ref(batch, path)?;
        let ancestors = (1..path.len())
            .map(|len| extract_column_ref(batch, &path[..len]))
            .try_collect()?;
        Ok(Self { column, ancestors })
    }

    fn is_present(&self, row: usize) -> bool {
        self.column.is_valid(row) && self.ancestors.iter().all(|ancestor| ancestor.is_valid(row))
    }
}

/// Leaf names and types of a deletion vector descriptor, in the order that
/// `visit_deletion_vector_at` reads them.
static DV_LEAVES: LazyLock<ColumnNamesAndTypes> =
    LazyLock::new(|| DeletionVectorDescriptor::to_schema().leaves(None::<&str>));

/// Parses the `bitmapData` of each row of `bitmap_column`. A row yields `None` when the column or
/// one of its ancestors is NULL. The column may hold any BINARY layout.
fn parse_nullable_bitmap_column(
    batch: &RecordBatch,
    bitmap_column: &ColumnName,
) -> KernelResult<Vec<Option<RoaringTreemap>>> {
    let column = NestedColumn::try_new(batch, bitmap_column)?;
    let bitmaps = as_logical_binary(column.column, format!("bitmap column `{bitmap_column}`"))?;
    (0..bitmaps.len())
        .map(|row| {
            if !column.is_present(row) {
                return Ok(None);
            }
            parse_bitmap_data(bitmaps.value(row)).map(Some)
        })
        .collect()
}

/// Parses the `bitmapData` of each row of `bitmap_column`. The column may hold any BINARY layout.
/// A NULL value, or a NULL ancestor, is an error, because the node requires the column and its
/// ancestors to be non-nullable.
fn parse_bitmap_column(
    batch: &RecordBatch,
    bitmap_column: &ColumnName,
) -> KernelResult<Vec<RoaringTreemap>> {
    parse_nullable_bitmap_column(batch, bitmap_column)?
        .into_iter()
        .map(|bitmap| {
            bitmap.ok_or_else(|| {
                KernelError::generic(format!(
                    "bitmap column `{bitmap_column}` holds a NULL bitmap"
                ))
            })
        })
        .collect()
}

/// Caps the rows of each batch that `ExplodeBitmap` emits. One input batch can expand far beyond
/// its own size, so the cap bounds the memory of each output batch.
const EXPLODE_BITMAP_BATCH_ROWS: usize = 65_536;

/// Builds one batch of `ExplodeBitmap` output. Each input column is repeated for the source row of
/// each output row, and `positions` becomes the last column. The input columns keep their Arrow
/// types, because `take` copies them without a cast.
fn explode_batch(
    input: &RecordBatch,
    output: &str,
    source_rows: &[u64],
    positions: &[i64],
) -> KernelResult<RecordBatch> {
    let indices = UInt64Array::from_iter_values(source_rows.iter().copied());
    let repeated = take_record_batch(input, &indices)?;
    append_column(
        &repeated,
        Field::new(output, ArrowDataType::Int64, false),
        Arc::new(Int64Array::from_iter_values(positions.iter().copied())),
    )
}

/// Decodes the deletion vector descriptor of each row in `dv_column`. A row yields `None` when
/// the column or one of its ancestors is NULL, or when every descriptor field is NULL.
fn dv_descriptors(
    batch: &RecordBatch,
    dv_column: &ColumnName,
) -> KernelResult<Vec<Option<DeletionVectorDescriptor>>> {
    let dv = NestedColumn::try_new(batch, dv_column)?;
    let leaf_columns: Vec<ColumnName> = DV_LEAVES
        .as_ref()
        .0
        .iter()
        .map(|leaf| dv_column.join(leaf))
        .collect();
    let mut visitor = DvDescriptorVisitor {
        present: (0..batch.num_rows())
            .map(|row| dv.is_present(row))
            .collect(),
        descriptors: Vec::with_capacity(batch.num_rows()),
    };
    ArrowEngineData::new(batch.clone()).visit_rows(&leaf_columns, &mut visitor)?;
    Ok(visitor.descriptors)
}

/// Checks that `batch` has the Arrow form of `expected`, the Arrow schema of a node's input: the
/// same top-level names, nullability and types, in the same order.
///
/// Nested struct fields match by name, type and nullability, except the children of `dv_column`.
/// A stored descriptor can hold NULL in a field that its kernel schema marks NOT NULL. STRING and
/// BINARY accept any Arrow layout of their kind, such as `Utf8View` for `Utf8`.
fn validate_input_batch(
    batch: &RecordBatch,
    expected: &ArrowSchema,
    dv_column: Option<&ColumnName>,
) -> KernelResult<()> {
    let actual = batch.schema();
    let matches =
        actual.fields().len() == expected.fields().len()
            && actual.fields().iter().zip(expected.fields()).all(
                |(actual_field, expected_field)| {
                    actual_field.name() == expected_field.name()
                        && actual_field.is_nullable() == expected_field.is_nullable()
                        && arrow_layout_matches(
                            expected_field.data_type(),
                            actual_field.data_type(),
                            &ColumnName::new([expected_field.name()]),
                            dv_column,
                        )
                },
            );
    if !matches {
        return Err(KernelError::schema(
            "Input batch schema does not match the node's input schema",
        ));
    }
    Ok(())
}

/// Returns whether `actual` has the layout of `expected`, the type of the column at `path`.
/// Struct fields match by name and type, and by nullability unless the struct is `dv_column`.
/// Other types must be equal, except for the string and binary layouts.
fn arrow_layout_matches(
    expected: &ArrowDataType,
    actual: &ArrowDataType,
    path: &ColumnName,
    dv_column: Option<&ColumnName>,
) -> bool {
    match (expected, actual) {
        (
            ArrowDataType::Utf8,
            ArrowDataType::Utf8 | ArrowDataType::LargeUtf8 | ArrowDataType::Utf8View,
        )
        | (
            ArrowDataType::Binary,
            ArrowDataType::Binary | ArrowDataType::LargeBinary | ArrowDataType::BinaryView,
        ) => true,
        (ArrowDataType::Struct(expected), ArrowDataType::Struct(actual)) => {
            let is_dv_column = dv_column == Some(path);
            expected.len() == actual.len()
                && expected.iter().zip(actual.iter()).all(|(e, a)| {
                    let child_path = path.join(&ColumnName::new([e.name()]));
                    e.name() == a.name()
                        && (is_dv_column || e.is_nullable() == a.is_nullable())
                        && arrow_layout_matches(
                            e.data_type(),
                            a.data_type(),
                            &child_path,
                            dv_column,
                        )
                })
        }
        _ => expected == actual,
    }
}

/// Collects the descriptor of each row. `present` holds the rows whose DV column and ancestors
/// are non-NULL. Other rows have no DV, whatever their descriptor fields hold.
struct DvDescriptorVisitor {
    present: Vec<bool>,
    descriptors: Vec<Option<DeletionVectorDescriptor>>,
}

impl RowVisitor for DvDescriptorVisitor {
    fn selected_column_names_and_types(&self) -> (&'static [ColumnName], &'static [DataType]) {
        DV_LEAVES.as_ref()
    }

    fn visit<'a>(&mut self, row_count: usize, getters: &[&'a dyn GetData<'a>]) -> KernelResult<()> {
        for row in 0..row_count {
            let descriptor = if self.present[row] {
                visit_descriptor_at(row, getters)?
            } else {
                None
            };
            self.descriptors.push(descriptor);
        }
        Ok(())
    }
}

/// Decodes the descriptor at `row`, whose DV column and ancestors are non-NULL.
///
/// A NULL `storageType` means no DV when every other field is also NULL. Otherwise the load
/// fails: a NULL `storageType` with another field set, or a NULL required field.
fn visit_descriptor_at<'a>(
    row: usize,
    getters: &[&'a dyn GetData<'a>],
) -> KernelResult<Option<DeletionVectorDescriptor>> {
    let storage_type: Option<String> = getters[0].get_opt(row, "storageType")?;
    let path_or_inline_dv: Option<String> = getters[1].get_opt(row, "pathOrInlineDv")?;
    let offset: Option<i32> = getters[2].get_opt(row, "offset")?;
    let size_in_bytes: Option<i32> = getters[3].get_opt(row, "sizeInBytes")?;
    let cardinality: Option<i64> = getters[4].get_opt(row, "cardinality")?;

    if storage_type.is_none() {
        let set_fields = flagged_names(&[
            ("pathOrInlineDv", path_or_inline_dv.is_some()),
            ("offset", offset.is_some()),
            ("sizeInBytes", size_in_bytes.is_some()),
            ("cardinality", cardinality.is_some()),
        ]);
        if set_fields.is_empty() {
            return Ok(None);
        }
        return Err(KernelError::deletion_vector(format!(
            "deletion vector descriptor has a NULL storageType but sets: {set_fields}"
        )));
    }

    let null_fields = flagged_names(&[
        ("pathOrInlineDv", path_or_inline_dv.is_none()),
        ("sizeInBytes", size_in_bytes.is_none()),
        ("cardinality", cardinality.is_none()),
    ]);
    if !null_fields.is_empty() {
        return Err(KernelError::deletion_vector(format!(
            "deletion vector descriptor has a NULL required field: {null_fields}"
        )));
    }
    visit_deletion_vector_at(row, getters)
}

/// Joins the names whose flag is set, in order, with ", ".
fn flagged_names(flags: &[(&str, bool)]) -> String {
    flags
        .iter()
        .filter_map(|(name, flag)| flag.then_some(*name))
        .join(", ")
}

/// Returns `batch` with `column` appended under `field`. The output keeps the input's schema
/// metadata.
fn append_column(batch: &RecordBatch, field: Field, column: ArrayRef) -> KernelResult<RecordBatch> {
    let input_schema = batch.schema();
    let mut fields = input_schema.fields().to_vec();
    fields.push(Arc::new(field));
    let output_schema = ArrowSchema::new_with_metadata(fields, input_schema.metadata().clone());
    let mut columns = batch.columns().to_vec();
    columns.push(column);
    Ok(RecordBatch::try_new(Arc::new(output_schema), columns)?)
}

/// Reads `descriptor` and checks that its bitmap holds as many rows as the descriptor's
/// `cardinality` and that no position is above `i64::MAX`.
fn read_checked_dv(
    descriptor: &DeletionVectorDescriptor,
    storage: &Arc<dyn StorageHandler>,
    table_root: &Url,
    files: &mut HashMap<Url, Bytes>,
) -> KernelResult<RoaringTreemap> {
    let bitmap = descriptor.read_with_file(table_root, |path| {
        if let Some(bytes) = files.get(path) {
            return Ok(bytes.clone());
        }
        let bytes = read_dv_file(storage.as_ref(), path)?;
        files.insert(path.clone(), bytes.clone());
        Ok(bytes)
    })?;
    check_bitmap_positions(&bitmap)?;
    if i64::try_from(bitmap.len()).ok() != Some(descriptor.cardinality) {
        return Err(KernelError::deletion_vector(format!(
            "deletion vector holds {} rows, but its descriptor records cardinality {}",
            bitmap.len(),
            descriptor.cardinality
        )));
    }
    Ok(bitmap)
}

fn eval_project(project: Project, input: &[RecordBatch]) -> KernelResult<Vec<RecordBatch>> {
    let Some(first_batch) = input.first() else {
        return Ok(vec![]);
    };
    let input_schema = Arc::new(StructType::try_from_arrow(first_batch.schema().as_ref())?);
    let evaluator = ArrowEvaluationHandler.new_expression_evaluator(
        input_schema,
        project.expr,
        project.schema.as_ref().clone().into(),
    )?;
    input
        .iter()
        .map(|batch| {
            evaluator
                .evaluate(&ArrowEngineData::new(batch.clone()))?
                .try_into_record_batch()
        })
        .collect()
}

fn eval_filter(predicate: PredicateRef, input: &[RecordBatch]) -> KernelResult<Vec<RecordBatch>> {
    let Some(first_batch) = input.first() else {
        return Ok(vec![]);
    };
    let input_schema = Arc::new(StructType::try_from_arrow(first_batch.schema().as_ref())?);
    let evaluator = ArrowEvaluationHandler.new_predicate_evaluator(input_schema, predicate)?;
    input
        .iter()
        .map(|batch| {
            let mask = evaluator
                .evaluate(&ArrowEngineData::new(batch.clone()))?
                .try_into_record_batch()?;
            let mask = mask
                .column(0)
                .as_any()
                .downcast_ref::<BooleanArray>()
                .ok_or_else(|| {
                    KernelError::generic("Filter predicate did not produce a boolean array")
                })?;
            Ok(filter_record_batch(batch, mask)?)
        })
        .collect()
}

fn eval_semi_join(
    join: SemiJoin,
    probe: &[RecordBatch],
    build: &[RecordBatch],
) -> KernelResult<Vec<RecordBatch>> {
    let mut build_keys = HashSet::new();
    for batch in build {
        build_keys.extend(encode_keys_as_rows(batch, &join.build_keys)?);
    }

    probe
        .iter()
        .map(|batch| {
            let keep = encode_keys_as_rows(batch, &join.probe_keys)?
                .into_iter()
                .map(|key| join.inverted != build_keys.contains(&key));
            Ok(filter_record_batch(batch, &BooleanArray::from_iter(keep))?)
        })
        .collect()
}

/// Builds output columns in `schema` order: each column named in `file_constant_columns` is
/// broadcast from `constants` (at the matching slot), and every other column is drained in turn
/// from `batch`, which holds exactly the non-constant columns in schema order.
fn splice_file_constants(
    batch: RecordBatch,
    schema: &SchemaRef,
    file_constant_columns: &[String],
    constants: &[Scalar],
) -> KernelResult<Vec<ArrayRef>> {
    let (_, read_columns, rows) = batch.into_parts();
    let mut read_columns = read_columns.into_iter();
    schema
        .fields()
        .map(
            |field| match file_constant_columns.iter().position(|c| c == field.name()) {
                Some(slot) => constants[slot].to_array(rows),
                None => read_columns.next().ok_or_else(|| {
                    KernelError::generic("scan output has fewer columns than schema")
                }),
            },
        )
        .collect()
}

/// Encodes `columns` of `batch` as one comparable/hashable [`OwnedRow`] key per input row.
///
/// Empty `columns` (e.g. ungrouped aggregation) yields a vec of empty keys that self-compare equal
pub(super) fn encode_keys_as_rows(
    batch: &RecordBatch,
    columns: &[ColumnName],
) -> KernelResult<Vec<OwnedRow>> {
    if columns.is_empty() {
        let key = RowConverter::new(vec![])?.parser().parse(&[]).owned();
        return Ok(vec![key; batch.num_rows()]);
    }
    let arrays: Vec<_> = columns
        .iter()
        .map(|name| extract_column(batch, name))
        .try_collect()?;
    // Constructing RowConverter requires a `SortField`. We initialize default, unsorted field for
    // each column.
    let sort_fields = arrays
        .iter()
        .map(|array| SortField::new(array.data_type().clone()))
        .collect();
    let converter = RowConverter::new(sort_fields)?;
    let rows = converter.convert_columns(&arrays)?;
    Ok(rows.iter().map(|row| row.owned()).collect())
}

fn scalar_value(array: &dyn Array, row: usize) -> KernelResult<Scalar> {
    if array.is_null(row) {
        return Ok(Scalar::Null(DataType::try_from_arrow(array.data_type())?));
    }
    if let Some(strings) = array.as_any().downcast_ref::<StringArray>() {
        return Ok(Scalar::String(strings.value(row).to_string()));
    }
    if let Some(longs) = array.as_any().downcast_ref::<Int64Array>() {
        return Ok(Scalar::Long(longs.value(row)));
    }
    Err(KernelError::unsupported(format!(
        "Scalar conversion from array type {:?}",
        array.data_type()
    )))
}

/// Materialize a [`Values`] node's literal rows into a [`RecordBatch`]. An empty relation (the
/// [`PlanBuilder::build`] output for an absent input) yields zero-row data.
///
/// [`PlanBuilder::build`]: crate::plans::PlanBuilder::build
fn values_to_record_batch(values: Values) -> KernelResult<RecordBatch> {
    let Values { schema, rows } = values;
    let columns: Vec<ArrayRef> = schema
        .fields()
        .enumerate()
        .map(|(col, field)| -> KernelResult<ArrayRef> {
            let element_type = ArrayType::new(field.data_type().clone(), true);
            let column = ArrayData::try_new(element_type, rows.iter().map(|row| row[col].clone()))?;
            // This produces a single array row. The array contains n elements, one for each
            // attribute of the column.
            let list = Scalar::Array(column).to_array(1)?;
            let list = list.as_any().downcast_ref::<ListArray>().ok_or_else(|| {
                KernelError::generic("Values: Scalar::Array did not lower to a ListArray")
            })?;
            let (_field, _offsets, values, _nulls) = list.clone().into_parts();
            Ok(values)
        })
        .try_collect()?;
    let schema = Arc::new(schema.as_ref().try_into_arrow()?);
    Ok(RecordBatch::try_new(schema, columns)?)
}

#[cfg(test)]
mod tests {
    use std::num::NonZero;

    use rstest::rstest;
    use test_utils::assert_batches_sorted_eq;
    use url::Url;

    use super::*;
    use crate::actions::deletion_vector::{
        DeletionVectorDescriptor, DeletionVectorPath, DeletionVectorStorageType, parse_bitmap_data,
    };
    use crate::actions::deletion_vector_writer::{
        DeletionVectorWriteResult, KernelDeletionVector, StreamingDeletionVectorWriter,
    };
    use crate::arrow::array::{AsArray, Int32Array, StructArray};
    use crate::arrow::buffer::{BooleanBuffer, NullBuffer};
    use crate::arrow::compute::cast;
    use crate::arrow::datatypes::{DataType as ArrowDataType, Field, Fields, Int32Type, Int64Type};
    use crate::engine::arrow_utils::parse_json_impl;
    #[cfg(feature = "arrow-60")]
    use crate::engine::file_groups;
    use crate::engine::sync::get_bytes;
    use crate::expressions::{
        Expression, Predicate, StructData, col, column_name, expr, lit, null_lit,
    };
    use crate::object_store::memory::InMemory;
    use crate::parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use crate::plans::ir::nodes::{Agg, StatsAgg};
    use crate::plans::{PlanBuilder, file_meta_from_batches};
    use crate::schema::{
        MapType, MetadataColumnSpec, MetadataValue, StructField, schema, schema_ref,
    };
    use crate::unit_test_utils::assert_result_error_with_message;

    fn write_plan(
        inputs: impl IntoIterator<Item = PlanBuilder>,
        path: &Url,
        overwrite: bool,
        ordered: bool,
        file_type: FileType,
    ) -> KernelResult<Plan> {
        let inputs = Vec::from_iter(inputs);
        match file_type {
            FileType::Json => PlanBuilder::write_json(inputs, path.clone(), overwrite, ordered),
            FileType::Parquet => {
                let schema = inputs[0].schema().clone();
                PlanBuilder::write_parquet(
                    inputs,
                    WriteParquet::new(schema, path.clone())
                        .with_overwrite(overwrite)
                        .with_ordered(ordered),
                )
            }
        }?
        .build()
    }

    fn write_and_check_output(
        executor: &ScopedSyncPlanExecutor,
        plan: Plan,
        expected_rows: &[&str],
        expected_stats: &[&str],
    ) -> KernelResult<Vec<RecordBatch>> {
        assert!(
            FILE_META_SCHEMA
                .fields()
                .eq(plan.schema.fields().take(FILE_META_SCHEMA.num_fields()))
        );
        let output_schema: ArrowSchema = plan.schema.as_ref().try_into_arrow()?;
        let (file_type, path, schema) = match &plan.nodes.last().unwrap().op {
            Operator::WriteJson(write) => (FileType::Json, &write.file_path, &write.schema),
            Operator::WriteParquet(write) => {
                (FileType::Parquet, &write.file_path, &write.write_schema)
            }
            _ => panic!("expected a write"),
        };
        let (path, schema) = (path.clone(), schema.clone());
        let read_schema: ArrowSchema = schema.as_ref().try_into_arrow()?;
        let result = executor.execute_op(Operation::QueryPlan(plan))?;
        let data = result.into_data()?.map(|data| {
            let batch = data?.try_into_record_batch()?;
            assert_eq!(batch.schema().as_ref(), &output_schema);
            let columns = (FILE_META_SCHEMA.num_fields()..batch.num_columns()).collect_vec();
            if columns.is_empty() {
                assert!(expected_stats.is_empty());
            } else {
                assert_batches_sorted_eq!(expected_stats, &[batch.project(&columns)?]);
            }
            Ok(Box::new(ArrowEngineData::new(batch)) as Box<dyn crate::EngineData>)
        });
        let meta = file_meta_from_batches(data)?;
        let executor = &executor.executor;
        assert_eq!(meta, executor.storage.head(&path)?);
        assert_eq!(
            meta.size,
            get_bytes(executor.storage.store(), &path)?.len() as u64
        );
        let scan = match file_type {
            FileType::Json => PlanBuilder::scan_json([meta], &[], schema),
            FileType::Parquet => PlanBuilder::scan_parquet([meta], &[], schema),
        }?
        .build()?;
        let batches = executor.eval_plan(scan, None)?;
        for batch in &batches {
            assert_eq!(batch.schema().as_ref(), &read_schema);
        }
        assert_batches_sorted_eq!(expected_rows, &batches);
        Ok(batches)
    }

    #[rstest]
    fn write_writes_all_inputs_and_honors_options(
        #[values(FileType::Json, FileType::Parquet)] file_type: FileType,
        #[values(false, true)] ordered: bool,
        #[values(false, true)] in_memory: bool,
        #[values(false, true)] overwrite: bool,
    ) -> KernelResult<()> {
        let dir = tempfile::tempdir()?;
        let path = if in_memory {
            Url::parse("memory:///nested/output")?
        } else {
            Url::from_file_path(dir.path().join("nested/output")).unwrap()
        };
        let executor = SyncPlanExecutor::new(in_memory.then(|| Arc::new(InMemory::new()) as _));
        let schema = schema_ref! { not_null "id": LONG };
        let first = PlanBuilder::union_all([
            PlanBuilder::values(schema.clone(), vec![vec![0i64.into()]])?,
            PlanBuilder::values(schema.clone(), vec![vec![7i64.into()], vec![6i64.into()]])?,
        ])?
        .filter(Predicate::from_expr(expr!(col("id") > 1i64)))?;
        let second = PlanBuilder::union_all([
            PlanBuilder::values(schema.clone(), vec![vec![3i64.into()], vec![4i64.into()]])?,
            PlanBuilder::values(schema.clone(), vec![vec![2i64.into()]])?,
        ])?;
        let empty = PlanBuilder::values(schema.clone(), vec![vec![0i64.into()]])?
            .filter(Predicate::FALSE)?;
        #[rustfmt::skip]
        let expected_rows = &[
            "+----+",
            "| id |",
            "+----+",
            "| 2  |",
            "| 3  |",
            "| 4  |",
            "| 6  |",
            "| 6  |",
            "| 7  |",
            "| 7  |",
            "+----+",
        ];
        let batches = write_and_check_output(
            &executor.get_scoped(),
            write_plan(
                [
                    empty.clone(),
                    first.clone(),
                    empty.clone(),
                    second,
                    first,
                    empty,
                ],
                &path,
                overwrite,
                ordered,
                file_type,
            )?,
            expected_rows,
            &[],
        )?;

        let original_bytes = get_bytes(executor.storage.store(), &path)?;
        if ordered {
            let mut ids = batches
                .iter()
                .flat_map(|batch| {
                    batch["id"]
                        .as_primitive::<Int64Type>()
                        .values()
                        .iter()
                        .copied()
                })
                .collect::<Vec<_>>();
            // Each input's rows must stay together; their order within the group is unrestricted.
            assert_eq!(ids.len(), 7);
            ids[..2].sort_unstable();
            ids[2..5].sort_unstable();
            ids[5..].sort_unstable();
            assert_eq!(ids, [6, 7, 2, 3, 4, 6, 7]);
        }
        let replacement = PlanBuilder::values(schema.clone(), vec![vec![9i64.into()]])?;
        let replacement = write_plan([replacement], &path, overwrite, ordered, file_type)?;
        if overwrite {
            #[rustfmt::skip]
            let expected_rows = &[
                "+----+",
                "| id |",
                "+----+",
                "| 9  |",
                "+----+",
            ];
            write_and_check_output(&executor.get_scoped(), replacement, expected_rows, &[])?;
        } else {
            let result = executor.execute_op(Operation::QueryPlan(replacement));
            assert!(matches!(result, Err(KernelError::FileAlreadyExists(_))));
            assert_eq!(get_bytes(executor.storage.store(), &path)?, original_bytes);
        }

        Ok(())
    }

    #[rstest]
    fn write_rejects_empty_input(
        #[values(FileType::Json, FileType::Parquet)] file_type: FileType,
    ) -> KernelResult<()> {
        let executor = SyncPlanExecutor::new(Some(Arc::new(InMemory::new())));
        let input =
            PlanBuilder::values(schema_ref! { not_null "id": LONG }, vec![vec![1i64.into()]])?
                .filter(Predicate::FALSE)?;
        let path = Url::parse("memory:///output")?;
        let original = Bytes::from_static(b"original contents");
        executor.storage.put(&path, original.clone(), false)?;
        let plan = write_plan([input], &path, true, false, file_type)?;
        assert!(matches!(
            executor.execute_op(Operation::QueryPlan(plan)),
            Err(KernelError::Generic(message)) if message.contains("at least one input row")
        ));
        assert_eq!(get_bytes(executor.storage.store(), &path)?, original);
        Ok(())
    }

    #[rstest]
    #[case::wrong_type(schema_ref! { not_null "id": STRING }, "bad".into())]
    #[case::missing_field(schema_ref! { not_null "other": LONG }, 1i64.into())]
    #[case::wrong_nullability(schema_ref! { nullable "id": LONG }, 1i64.into())]
    fn write_json_rejects_mismatched_batch_without_writing(
        #[case] schema: SchemaRef,
        #[case] value: Scalar,
        #[values(false, true)] valid_prefix: bool,
    ) -> KernelResult<()> {
        let executor = SyncPlanExecutor::new(Some(Arc::new(InMemory::new())));
        let path = Url::parse("memory:///output")?;
        let original = Bytes::from_static(b"original contents");
        executor.storage.put(&path, original.clone(), false)?;
        let inputs = (0..=usize::from(valid_prefix))
            .map(|_| {
                PlanBuilder::values(schema_ref! { not_null "id": LONG }, vec![vec![1i64.into()]])
            })
            .collect::<KernelResult<Vec<_>>>()?;
        let mut plan = write_plan(inputs, &path, true, false, FileType::Json)?;
        let last_input = *plan.nodes.last().unwrap().inputs.last().unwrap();
        let Operator::Values(values) = &mut plan.nodes[last_input].op else {
            panic!("expected Values");
        };
        values.schema = schema;
        values.rows = vec![vec![value]];
        assert!(matches!(
            executor.execute_op(Operation::QueryPlan(plan)),
            Err(KernelError::Schema(_))
        ));
        assert_eq!(get_bytes(executor.storage.store(), &path)?, original);
        Ok(())
    }

    #[rustfmt::skip]
    #[rstest]
    #[case::scalar_without_stats(
        &["amount"], vec![],
        &[
            "+--------+",
            "| amount |",
            "+--------+",
            "|        |",
            "|        |",
            "| 10     |",
            "| 10     |",
            "+--------+",
        ],
        &[],
    )]
    #[case::struct_with_count(
        &["amount", "stats"], vec![StatsAgg::new("count", Agg::CountStar)],
        &[
            "+--------+-----------------+",
            "| amount | stats           |",
            "+--------+-----------------+",
            "|        |                 |",
            "|        |                 |",
            "| 10     | {numRecords: 2} |",
            "| 10     | {numRecords: 2} |",
            "+--------+-----------------+",
        ],
        &[
            "+-------+",
            "| count |",
            "+-------+",
            "| 4     |",
            "+-------+",
        ],
    )]
    #[case::nested_with_scalar_and_struct_stats(
        &["amount", "stats", "items", "region"],
        vec![
            StatsAgg::new("count", Agg::CountStar),
            StatsAgg::new("amount_count", Agg::count(column_name!("amount"))),
            StatsAgg::new("amount_sum", Agg::sum(column_name!("amount"))),
            StatsAgg::new("region_count", Agg::count(column_name!("region"))),
            StatsAgg::new("first_stats", Agg::first_non_null(column_name!("stats"))),
        ],
        &[
            "+--------+-----------------+----------------------+--------+",
            "| amount | stats           | items                | region |",
            "+--------+-----------------+----------------------+--------+",
            "|        |                 |                      | FR     |",
            "|        |                 |                      | FR     |",
            "| 10     | {numRecords: 2} | {x: [{number: 1}, ]} | US     |",
            "| 10     | {numRecords: 2} | {x: [{number: 1}, ]} | US     |",
            "+--------+-----------------+----------------------+--------+",
        ],
        &[
            "+-------+--------------+------------+--------------+-----------------+",
            "| count | amount_count | amount_sum | region_count | first_stats     |",
            "+-------+--------------+------------+--------------+-----------------+",
            "| 4     | 2            | 20         | 4            | {numRecords: 2} |",
            "+-------+--------------+------------+--------------+-----------------+",
        ],
    )]
    fn write_parquet_writes_all_columns_and_preserves_struct_stats(
        #[case] schema_fields: &[&str],
        #[case] stats_agg: Vec<StatsAgg>,
        #[case] expected_write: &[&str],
        #[case] expected_stats: &[&str],
        #[values(false, true)] input_has_field_ids: bool,
    ) -> KernelResult<()> {
        let executor = SyncPlanExecutor::new(Some(Arc::new(InMemory::new())));
        let path = Url::parse("memory:///output.parquet")?;
        let stats_type = |with_ids: bool| schema! {
            (StructField::nullable("numRecords", DataType::LONG)
                .with_metadata(with_ids.then_some(("parquet.field.id", 2i64)))),
        };
        let items_type = |with_ids: bool| MapType::new(DataType::STRING, ArrayType::new(schema! {
            (StructField::not_null("number", DataType::LONG)
                .with_metadata([("numeric", 7i64)])
                .add_metadata(with_ids.then_some(("parquet.field.id", 7i64)))),
        }, true), true);
        let input_schema = schema_ref! {
            nullable "amount": LONG,
            nullable "stats": (stats_type(input_has_field_ids)),
            nullable "items": (items_type(input_has_field_ids)),
            nullable "region": STRING,
        }.project(schema_fields)?;
        let write_schema = schema_ref! {
            (StructField::nullable("amount", DataType::LONG)
                .with_metadata([("parquet.field.id", 1i64)])),
            (StructField::nullable("stats", stats_type(true))
                .with_metadata([("parquet.field.id", 3i64)])),
            (StructField::nullable("items", items_type(true)).with_metadata([("delta.columnMapping.nested.ids",
                MetadataValue::Other(serde_json::json!({
                    "items.key": 4, "items.value": 5, "items.value.element": 6,
                })),
            )])),
            nullable "region": STRING,
        }.project(schema_fields)?;
        let batch = parse_json_impl(&StringArray::from(vec![
            r#"{"amount":10,"stats":{"numRecords":2},"items":{"x":[{"number":1},null]},"region":"US"}"#,
            r#"{"region":"FR"}"#,
        ]), input_schema.clone())?;
        let scoped = executor.get_scoped();
        let rows = PlanBuilder::relation_source(scoped.create_ref("rows", input_schema, batch)?);
        let plan = PlanBuilder::write_parquet(
            [rows.clone(), rows],
            WriteParquet::new(write_schema, path.clone()).with_stats_agg(stats_agg),
        )?
        .build()?;
        write_and_check_output(&scoped, plan, expected_write, expected_stats)?;
        let reader =
            ParquetRecordBatchReaderBuilder::try_new(get_bytes(executor.storage.store(), &path)?)?;
        let fields = reader.parquet_schema().root_schema().get_fields();
        assert_eq!(fields.len(), schema_fields.len());
        assert_eq!(fields[0].get_basic_info().id(), 1);
        if let Some(stats) = fields.get(1) {
            assert_eq!(stats.get_basic_info().id(), 3);
            assert_eq!(stats.get_fields()[0].get_basic_info().id(), 2);
        }
        if let Some(items) = fields.get(2) {
            let entries = items.get_fields()[0].get_fields();
            assert_eq!(entries[0].get_basic_info().id(), 4);
            assert_eq!(entries[1].get_basic_info().id(), 5);
            let element = &entries[1].get_fields()[0].get_fields()[0];
            assert_eq!(element.get_basic_info().id(), 6);
            assert_eq!(element.get_fields()[0].get_basic_info().id(), 7);
        }
        Ok(())
    }

    #[rustfmt::skip]
    #[rstest]
    #[case::populated_first(false, &[
        "+----+-------+",
        "| id | score |",
        "+----+-------+",
        "| 1  | 7     |",
        "| 1  | 7     |",
        "+----+-------+",
    ])]
    #[case::empty_first(true, &[
        "+----+-------+",
        "| id | score |",
        "+----+-------+",
        "| 1  | 7     |",
        "+----+-------+",
    ])]
    fn write_parquet_statistics_match_the_declared_schema(
        #[case] empty_first: bool,
        #[case] expected_rows: &[&str],
        #[values(false, true)] different_metadata: bool,
    ) -> KernelResult<()> {
        let executor = SyncPlanExecutor::new(Some(Arc::new(InMemory::new())));
        let path = Url::parse("memory:///output.parquet")?;
        let input = |tag| {
            PlanBuilder::values(
                schema_ref! {
                    nullable "id": LONG,
                    (StructField::nullable("score", DataType::LONG).with_metadata([("tag", tag)])),
                },
                vec![vec![1i64.into(), 7i64.into()]],
            )
        };
        let first = input("A")?.filter(if empty_first {
            Predicate::FALSE
        } else {
            Predicate::TRUE
        })?;
        let write = PlanBuilder::write_parquet(
            [first, input(if different_metadata { "B" } else { "A" })?],
            WriteParquet::new(schema_ref! { nullable "id": LONG, nullable "score": LONG }, path.clone())
                .with_stats_agg([StatsAgg::new("peak", Agg::max(column_name!("score")))]),
        );
        if different_metadata {
            assert!(matches!(write, Err(KernelError::Schema(_))));
            assert!(executor.storage.head(&path).is_err());
        } else {
            let expected_stats = &[
                "+------+",
                "| peak |",
                "+------+",
                "| 7    |",
                "+------+",
            ];
            write_and_check_output(&executor.get_scoped(), write?.build()?, expected_rows, expected_stats)?;
        }
        Ok(())
    }

    #[rustfmt::skip]
    #[rstest]
    #[case::valid(
        r#"{"file":{"uri":"data.bin","size":3,"checksum":"CRC32:12345678"}}"#, None,
        &[
            "+----------------------------------------------------------------------------------------+",
            "| file                                                                                   |",
            "+----------------------------------------------------------------------------------------+",
            "| {uri: data.bin, offset: , size: 3, content_type: , checksum: CRC32:12345678, inline: } |",
            "+----------------------------------------------------------------------------------------+",
        ],
    )]
    #[case::null(r#"{}"#, None, &[
        "+------+",
        "| file |",
        "+------+",
        "|      |",
        "+------+",
    ])]
    #[case::missing_locator(r#"{"file":{"size":0}}"#, Some("neither `uri` nor `inline` is set"), &[])]
    #[case::negative_size(r#"{"file":{"uri":"data.bin","size":-1}}"#, Some("`size` is negative"), &[])]
    #[case::malformed_checksum(r#"{"file":{"uri":"data.bin","size":3,"checksum":"MD5:xyz"}}"#, Some("`checksum` digest"), &[])]
    fn write_parquet_validates_file_values_and_preserves_annotation(
        #[case] file: &str,
        #[case] problem: Option<&str>,
        #[case] expected_file: &[&str],
        #[values(false, true)] valid_prefix: bool,
    ) -> KernelResult<()> {
        let executor = SyncPlanExecutor::new(Some(Arc::new(InMemory::new())));
        let path = Url::parse("memory:///output.parquet")?;
        let original = Bytes::from_static(b"original contents");
        executor.storage.put(&path, original.clone(), false)?;
        let schema = schema_ref! {
            (StructField::nullable("file", DataType::file_type())
                .with_metadata([("parquet.field.id", 10i64)])),
        };
        let batch = parse_json_impl(&StringArray::from(vec![file]), schema.clone())?;
        let scoped = executor.get_scoped();
        let prefix = parse_json_impl(&StringArray::from(vec!["{}"]), schema.clone())?;
        let inputs = [&prefix, &batch]
            .into_iter()
            .skip(usize::from(!valid_prefix))
            .map(|batch| {
                scoped
                    .create_ref("file", schema.clone(), batch.clone())
                    .map(PlanBuilder::relation_source)
            })
            .collect::<KernelResult<Vec<_>>>()?;
        let write = PlanBuilder::write_parquet(
            inputs,
            WriteParquet::new(schema.clone(), path.clone()).with_overwrite(true),
        )?
        .build()?;
        let result = scoped.execute_op(Operation::QueryPlan(write));
        let problem = if cfg!(feature = "arrow-60") {
            problem
        } else {
            Some("requires the `arrow-60` feature")
        };
        if let Some(problem) = problem {
            let error = result.err().expect("FILE write must fail");
            assert!(error.to_string().contains(problem), "{error}");
            assert_eq!(get_bytes(executor.storage.store(), &path)?, original);
            return Ok(());
        }
        assert!(!expected_file.is_empty());
        #[cfg(feature = "arrow-60")]
        {
            let data = result?.into_data()?;
            let file = file_meta_from_batches(data)?;
            let reader = ParquetRecordBatchReaderBuilder::try_new(get_bytes(
                executor.storage.store(),
                &file.location,
            )?)?;
            let groups = file_groups(reader.parquet_schema().root_schema());
            assert_eq!(groups.len(), 1);
            assert_eq!(groups[0].path, "file");
            assert_eq!(groups[0].id, Some(10));
            assert_eq!(
                groups[0].sub_field_ids,
                (11..17).map(Some).collect::<Vec<_>>()
            );
            let scan = PlanBuilder::scan_parquet([file], &[], schema)?.build()?;
            let actual = executor.eval_plan(scan, None)?;
            assert_eq!(actual.len(), 1);
            assert_eq!(actual[0].schema(), batch.schema());
            assert_eq!(actual[0].num_rows(), 1 + usize::from(valid_prefix));
            if valid_prefix { assert!(actual[0]["file"].is_null(0)); }
            assert_batches_sorted_eq!(expected_file, &[actual[0].slice(usize::from(valid_prefix), 1)]);
        }
        Ok(())
    }

    #[test]
    fn scoped_executor_creates_ref_from_arrow_batch() -> KernelResult<()> {
        let executor = SyncPlanExecutor::default();
        let scoped = executor.get_scoped();
        let schema = schema_ref! { nullable "id": LONG };
        let batch = RecordBatch::try_new(
            Arc::new(schema.as_ref().try_into_arrow()?),
            vec![Arc::new(Int64Array::from(vec![1, 2]))],
        )?;

        let wrong_schema = schema_ref! { nullable "other": LONG };
        let error = scoped
            .create_ref("arrow-batch", wrong_schema, batch.clone())
            .expect_err("a mismatched schema must be rejected");
        assert!(
            error
                .to_string()
                .contains("record batch schema does not match")
        );

        let relation_ref = scoped.create_ref("arrow-batch", schema, batch.clone())?;
        assert!(relation_ref.id().starts_with("arrow-batch-"));
        let query = PlanBuilder::relation_source(relation_ref.clone()).build()?;
        let scoped_batches: Vec<RecordBatch> = scoped
            .execute_op(Operation::QueryPlan(query))?
            .into_data()?
            .map(|data| data.try_into_record_batch())
            .collect::<KernelResult<_>>()?;
        assert_eq!(scoped_batches, vec![batch]);

        let query = PlanBuilder::relation_source(relation_ref).build()?;
        let error = executor
            .execute_op(Operation::QueryPlan(query))
            .err()
            .expect("the unscoped executor must reject a scope's relation");
        assert!(
            error
                .to_string()
                .contains("requires an executor that can store relations")
        );
        Ok(())
    }

    #[test]
    fn aggregate_respects_nested_parent_nulls_from_relation() -> KernelResult<()> {
        let schema = schema_ref! { nullable "nested": { nullable "value": LONG } };
        let nested = StructArray::new(
            vec![Arc::new(Field::new("value", ArrowDataType::Int64, true))].into(),
            vec![Arc::new(Int64Array::from(vec![99, 7]))],
            Some(NullBuffer::from(vec![false, true])),
        );
        let batch = RecordBatch::try_new(
            Arc::new(schema.as_ref().try_into_arrow()?),
            vec![Arc::new(nested)],
        )?;
        let scoped = SyncPlanExecutor::default().get_scoped();
        let source = scoped.create_ref("nested", schema, batch)?;

        let path = column_name!("nested.value");
        let aggregate = PlanBuilder::relation_source(source)
            .aggregate_ungrouped(|aggs| {
                aggs.aggregate_as(Agg::count(path.clone()), "count")
                    .aggregate_as(Agg::first_non_null(path.clone()), "first")
                    .aggregate_as(Agg::min(path.clone()), "min")
                    .aggregate_as(Agg::sum(path.clone()), "sum")
                    .aggregate_as(
                        Agg::min_non_null_by(path.clone(), path.clone(), path),
                        "selected",
                    )
            })?
            .build()?;
        let batches = scoped
            .executor
            .eval_plan(aggregate, Some(&scoped.relation_store))?;
        let values: Vec<_> = batches[0]
            .columns()
            .iter()
            .map(|column| {
                column
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .iter()
                    .next()
                    .unwrap()
            })
            .collect();
        assert_eq!(values, [Some(1), Some(7), Some(7), Some(7), Some(7)]);
        Ok(())
    }

    #[test]
    fn aggregate_respects_nested_parent_nulls_from_project() -> KernelResult<()> {
        let nested = Expression::struct_with_nullability_from(
            [col!("value")],
            Expression::from(Predicate::eq(col!("value"), lit(7i64))),
        );
        let plan = PlanBuilder::values(
            schema_ref! { not_null "value": LONG },
            vec![vec![99i64.into()], vec![7i64.into()]],
        )?
        .project(
            Expression::struct_from([nested]),
            schema_ref! { nullable "nested": { nullable "value": LONG } },
        )?
        .aggregate_ungrouped(|aggs| {
            aggs.aggregate_as(Agg::count(column_name!("nested.value")), "count")
                .aggregate_as(Agg::first_non_null(column_name!("nested.value")), "first")
        })?
        .build()?;
        let batches = SyncPlanExecutor::default().eval_plan(plan, None)?;
        let count = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let first = batches[0]
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(count.iter().collect::<Vec<_>>(), [Some(1)]);
        assert_eq!(first.iter().collect::<Vec<_>>(), [Some(7)]);
        Ok(())
    }

    #[test]
    fn filter_respects_nested_parent_nulls_from_relation() -> KernelResult<()> {
        let schema = schema_ref! { nullable "nested": { nullable "value": LONG } };
        let nested = StructArray::new(
            vec![Arc::new(Field::new("value", ArrowDataType::Int64, true))].into(),
            vec![Arc::new(Int64Array::from(vec![99, 7]))],
            Some(NullBuffer::from(vec![false, true])),
        );
        let batch = RecordBatch::try_new(
            Arc::new(schema.as_ref().try_into_arrow()?),
            vec![Arc::new(nested)],
        )?;
        let scoped = SyncPlanExecutor::default().get_scoped();
        let source = scoped.create_ref("nested", schema, batch)?;
        let plan = PlanBuilder::relation_source(source)
            .filter(Predicate::is_not_null(col!("nested.value")))?
            .project(
                Expression::struct_from([col!("nested.value")]),
                schema_ref! { nullable "value": LONG },
            )?
            .build()?;
        let output = scoped
            .executor
            .eval_plan(plan, Some(&scoped.relation_store))?;
        let values = output[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(values.iter().collect::<Vec<_>>(), [Some(7)]);
        Ok(())
    }

    #[test]
    fn project_parse_json_preserves_null_root_and_coalesce_fallback() -> KernelResult<()> {
        let stats_schema = schema_ref! { nullable "numRecords": LONG };
        let output_schema = schema_ref! { nullable "stats_parsed": (stats_schema.clone()) };
        let plan = PlanBuilder::values(
            schema_ref! { nullable "stats": STRING },
            vec![
                vec![Scalar::null(DataType::STRING)],
                vec!["{}".into()],
                vec![r#"{"numRecords":7}"#.into()],
            ],
        )?
        .project(
            Expression::struct_from([Expression::parse_json(col!("stats"), stats_schema.clone())]),
            output_schema,
        )?
        .project(
            Expression::struct_from([
                col!("stats_parsed"),
                Predicate::is_null(col!("stats_parsed")).into(),
                Expression::coalesce([
                    col!("stats_parsed"),
                    Expression::parse_json(lit(r#"{"numRecords":42}"#), stats_schema.clone()),
                ]),
            ]),
            schema_ref! {
                nullable "parsed": (stats_schema.clone()),
                not_null "missing": BOOLEAN,
                nullable "with_fallback": (stats_schema),
            },
        )?
        .build()?;
        let batches = SyncPlanExecutor::default().eval_plan(plan, None)?;
        assert_eq!(batches.len(), 1);
        let batch = &batches[0];
        assert_eq!(batch.num_rows(), 3);
        let parsed = batch.column(0).as_struct();
        assert_eq!(parsed.null_count(), 1);
        assert!(parsed.is_null(0));
        assert_eq!(
            parsed.column(0).as_ref(),
            &Int64Array::from(vec![None, None, Some(7)]),
        );
        assert_eq!(
            batch.column(1).as_ref(),
            &BooleanArray::from(vec![true, false, false]),
        );
        let with_fallback = batch.column(2).as_struct();
        assert_eq!(with_fallback.null_count(), 0);
        assert_eq!(
            with_fallback.column(0).as_ref(),
            &Int64Array::from(vec![Some(42), None, Some(7)]),
        );
        Ok(())
    }

    /// A top-level CASE guard nulls every output field while a nested CASE guard nulls only
    /// its own struct. For `(keep, nested_keep, value) = (true, false, 10)`, the result is
    /// `(10, true, NULL, NULL)`; a FALSE or NULL `keep` produces an all-NULL row.
    #[test]
    fn project_preserves_root_nulls_and_nested_guard_scope() -> KernelResult<()> {
        let output_schema = schema_ref! {
            nullable "value": LONG,
            nullable "keep": BOOLEAN,
            nullable "nested": { nullable "value": LONG },
            nullable "nothing": VOID,
        };
        let nested = Expression::struct_with_nullability_from([col!("value")], col!("nested_keep"));
        let plan = PlanBuilder::values(
            schema_ref! {
                nullable "keep": BOOLEAN,
                nullable "nested_keep": BOOLEAN,
                not_null "value": LONG,
            },
            vec![
                vec![true.into(), true.into(), 7i64.into()],
                vec![false.into(), true.into(), 8i64.into()],
                vec![Scalar::null(DataType::BOOLEAN), true.into(), 9i64.into()],
                vec![true.into(), false.into(), 10i64.into()],
                vec![true.into(), Scalar::null(DataType::BOOLEAN), 11i64.into()],
            ],
        )?
        .project(
            Expression::struct_with_nullability_from(
                [
                    col!("value"),
                    col!("keep"),
                    nested,
                    null_lit(DataType::VOID),
                ],
                col!("keep"),
            ),
            output_schema.clone(),
        )?
        .build()?;
        let batches = SyncPlanExecutor::default()
            .execute_op(Operation::QueryPlan(plan))?
            .into_data()?
            .map(|data| data.try_into_record_batch())
            .collect::<KernelResult<Vec<_>>>()?;
        assert_eq!(batches.len(), 1);
        let batch = &batches[0];
        assert_eq!(batch.num_rows(), 5);
        assert_eq!(
            batch.schema().as_ref(),
            &output_schema.as_ref().try_into_arrow()?
        );
        assert_eq!(
            batch.column(0).as_ref(),
            &Int64Array::from(vec![Some(7), None, None, Some(10), Some(11)])
        );
        assert_eq!(
            batch.column(1).as_ref(),
            &BooleanArray::from(vec![Some(true), None, None, Some(true), Some(true)])
        );
        let nested = batch
            .column(2)
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap();
        assert_eq!(
            (0..5).map(|row| nested.is_valid(row)).collect::<Vec<_>>(),
            [true, false, false, false, false]
        );
        assert_eq!(
            nested.column(0).as_ref(),
            &Int64Array::from(vec![Some(7), None, None, None, None])
        );
        assert_eq!(batch.column(3).logical_null_count(), 5);
        Ok(())
    }

    #[test]
    fn project_returns_logical_values_from_nullable_struct() -> KernelResult<()> {
        let nested = Expression::struct_with_nullability_from(
            [col!("value")],
            Expression::from(Predicate::eq(col!("value"), lit(7i64))),
        );
        let plan = PlanBuilder::values(
            schema_ref! { not_null "value": LONG },
            vec![vec![99i64.into()], vec![7i64.into()]],
        )?
        .project(
            Expression::struct_from([nested]),
            schema_ref! { nullable "nested": { nullable "value": LONG } },
        )?
        .project(
            Expression::struct_from([col!("nested.value")]),
            schema_ref! { nullable "value": LONG },
        )?
        .build()?;
        let output = SyncPlanExecutor::default().eval_plan(plan, None)?;
        let values = output[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(values.iter().collect::<Vec<_>>(), [None, Some(7)]);
        Ok(())
    }

    #[test]
    fn scoped_executor_rejects_batches_that_differ_from_plan_schema() -> KernelResult<()> {
        let scoped = SyncPlanExecutor::default().get_scoped();
        let batch_schema = schema_ref! { nullable "id": LONG };
        let mut plan = PlanBuilder::values(batch_schema, vec![vec![1i64.into()]])?.build()?;
        plan.schema = schema_ref! { nullable "other": LONG };

        let error = scoped
            .execute_and_retain("wrong-schema", plan)
            .expect_err("a mismatched plan schema must be rejected");
        assert!(
            error
                .to_string()
                .contains("record batch schema does not match")
        );
        assert!(scoped.relation_store.lock().unwrap().is_empty());
        Ok(())
    }

    #[test]
    fn scoped_executor_retains_and_reuses_filtered_relations() -> KernelResult<()> {
        let executor = SyncPlanExecutor::default();
        let scoped = executor.get_scoped();
        let schema = schema_ref! { nullable "id": LONG };
        let source = PlanBuilder::values(
            schema.clone(),
            vec![vec![1i64.into()], vec![2i64.into()], vec![3i64.into()]],
        )?
        .filter(Predicate::from_expr(expr!(col("id") > 1i64)))?
        .build()?;
        let first = scoped.execute_and_retain("filtered", source)?;
        assert_eq!(first.schema(), &schema);
        assert!(first.id().starts_with("filtered-"));

        let second_source = PlanBuilder::relation_source(first.clone())
            .filter(Predicate::from_expr(expr!(col("id") < 3i64)))?
            .build()?;
        let second = scoped.execute_and_retain("refiltered", second_source)?;
        assert_ne!(first.id(), second.id());
        assert_eq!(second.schema(), &schema);

        let query = PlanBuilder::relation_source(second).build()?;
        let batches: Vec<RecordBatch> = scoped
            .execute_op(Operation::QueryPlan(query))?
            .into_data()?
            .map(|data| data.try_into_record_batch())
            .collect::<KernelResult<_>>()?;
        assert_eq!(batches.len(), 1);
        let ids = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(ids.len(), 1);
        assert_eq!(ids.value(0), 2);
        Ok(())
    }

    #[test]
    fn scoped_executors_isolate_relations_and_release_batches_on_drop() -> KernelResult<()> {
        let executor = SyncPlanExecutor::default();
        let first_scope = executor.get_scoped();
        let second_scope = executor.get_scoped();
        let schema = schema_ref! { nullable "id": LONG };
        let first = first_scope.execute_and_retain(
            "shared",
            PlanBuilder::values(schema.clone(), vec![vec![1i64.into()]])?.build()?,
        )?;
        let second = second_scope.execute_and_retain(
            "shared",
            PlanBuilder::values(schema.clone(), vec![vec![2i64.into()]])?.build()?,
        )?;
        assert_ne!(first.id(), second.id());

        let foreign = PlanBuilder::relation_source(first.clone()).build()?;
        let error = second_scope
            .execute_op(Operation::QueryPlan(foreign))
            .err()
            .expect("a scope must reject another scope's relation");
        assert!(error.to_string().contains("unknown relation id"));

        let unscoped = PlanBuilder::relation_source(first.clone()).build()?;
        let error = executor
            .execute_op(Operation::QueryPlan(unscoped))
            .err()
            .expect("the unscoped executor must reject a scope's relation");
        assert!(
            error
                .to_string()
                .contains("requires an executor that can store relations")
        );

        let weak_column = {
            let retained_relations = first_scope.relation_store.lock().unwrap();
            let batch = &retained_relations.get(first.id()).unwrap().batches[0];
            Arc::downgrade(batch.column(0))
        };
        drop(first_scope);
        assert!(weak_column.upgrade().is_none());

        let query = PlanBuilder::relation_source(second).build()?;
        let batches: Vec<RecordBatch> = second_scope
            .execute_op(Operation::QueryPlan(query))?
            .into_data()?
            .map(|data| data.try_into_record_batch())
            .collect::<KernelResult<_>>()?;
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
        Ok(())
    }

    #[test]
    fn scoped_executor_rejects_relation_ref_with_wrong_schema() -> KernelResult<()> {
        let executor = SyncPlanExecutor::default();
        let scoped = executor.get_scoped();
        let schema = schema_ref! { nullable "id": LONG };
        let retained = scoped.execute_and_retain(
            "wrong-schema",
            PlanBuilder::values(schema, vec![vec![1i64.into()]])?.build()?,
        )?;
        let wrong_schema = schema_ref! { nullable "other": LONG };
        let query =
            PlanBuilder::relation_source(RelationRef::new(retained.id(), wrong_schema)).build()?;
        let error = scoped
            .execute_op(Operation::QueryPlan(query))
            .err()
            .expect("a relation ref with the wrong schema must fail");
        assert!(error.to_string().contains("schema does not match"));
        Ok(())
    }

    #[test]
    fn scoped_executor_retains_empty_relation_with_schema() -> KernelResult<()> {
        let executor = SyncPlanExecutor::default();
        let scoped = executor.get_scoped();
        let schema = schema_ref! { nullable "id": LONG };
        let empty = PlanBuilder::values(schema.clone(), vec![])?.build()?;
        let retained = scoped.execute_and_retain("empty", empty)?;
        assert_eq!(retained.schema(), &schema);

        let query = PlanBuilder::relation_source(retained).build()?;
        let batches: Vec<RecordBatch> = scoped
            .execute_op(Operation::QueryPlan(query))?
            .into_data()?
            .map(|data| data.try_into_record_batch())
            .collect::<KernelResult<_>>()?;
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
        Ok(())
    }

    #[test]
    fn encode_keys_as_rows_synthesizes_empty_keys_when_ungrouped() -> KernelResult<()> {
        let batch = RecordBatch::try_from_iter([(
            "x",
            Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
        )])?;
        let keys = encode_keys_as_rows(&batch, &[])?;
        assert_eq!(keys.len(), 3);
        assert!(keys.iter().all(|key| key == &keys[0]));
        Ok(())
    }

    fn null_dv() -> Scalar {
        Scalar::null(DeletionVectorDescriptor::to_schema())
    }

    fn present_dv() -> Scalar {
        Scalar::Struct(
            StructData::try_new(
                DeletionVectorDescriptor::schema_ref().clone(),
                vec![
                    Scalar::from("i"),
                    Scalar::from("inline"),
                    Scalar::Null(DataType::INTEGER),
                    Scalar::from(1_i32),
                    Scalar::from(1_i64),
                ],
            )
            .unwrap(),
        )
    }

    fn dynamic_scan_files_result(
        path: Scalar,
        size: Scalar,
        last_modified: Scalar,
        dv: Scalar,
    ) -> KernelResult<Vec<ScanFile>> {
        let input_schema = schema_ref! {
            nullable "path": STRING,
            nullable "size": LONG,
            nullable "filemod": LONG,
            nullable "dv": (DeletionVectorDescriptor::to_schema()),
        };
        let input = values_to_record_batch(Values::new(
            input_schema,
            vec![vec![path, size, last_modified, dv]],
        ))
        .unwrap();
        let dynamic_scan = DynamicScan {
            schema: schema_ref! {},
            file_type: FileType::Parquet,
            base_url: Url::parse("memory:///").unwrap(),
            file_constant_columns: vec![],
            path_column: column_name!("path"),
            file_size_column: column_name!("size"),
            last_modified_column: column_name!("filemod"),
            dv_column: Some(column_name!("dv")),
        };

        dynamic_scan_files(&dynamic_scan, &[input])
    }

    #[test]
    fn dynamic_scan_executor_rejects_non_null_deletion_vector() {
        let err = dynamic_scan_files_result(
            "file.parquet".into(),
            1_i64.into(),
            0_i64.into(),
            present_dv(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("with deletion vectors"), "{err}");
    }

    #[rstest]
    #[case::path(
        Scalar::Null(DataType::STRING),
        1_i64.into(),
        0_i64.into(),
        "path must not be null"
    )]
    #[case::size(
        "file.parquet".into(),
        Scalar::Null(DataType::LONG),
        0_i64.into(),
        "file size must not be null"
    )]
    #[case::last_modified(
        "file.parquet".into(),
        1_i64.into(),
        Scalar::Null(DataType::LONG),
        "last-modified time must not be null"
    )]
    fn dynamic_scan_executor_rejects_null_required_field(
        #[case] path: Scalar,
        #[case] size: Scalar,
        #[case] last_modified: Scalar,
        #[case] needle: &str,
    ) {
        let err = dynamic_scan_files_result(path, size, last_modified, null_dv()).unwrap_err();
        assert!(err.to_string().contains(needle), "{err}");
    }

    #[rstest]
    #[case::zero(0_i64.into(), "file size must be positive")]
    #[case::negative((-1_i64).into(), "file size must be positive")]
    fn dynamic_scan_executor_rejects_invalid_size(#[case] size: Scalar, #[case] needle: &str) {
        let err = dynamic_scan_files_result("file.parquet".into(), size, 0_i64.into(), null_dv())
            .unwrap_err();
        assert!(err.to_string().contains(needle), "{err}");
    }

    #[test]
    fn dynamic_scan_executor_accepts_i64_max_file_size() {
        let err = dynamic_scan_files_result(
            "file.parquet".into(),
            i64::MAX.into(),
            Scalar::Null(DataType::LONG),
            null_dv(),
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("last-modified time must not be null"),
            "got a size validation error before last-modified validation: {err}"
        );
    }

    #[test]
    fn dynamic_scan_threads_last_modified_into_file_meta() {
        let files = dynamic_scan_files_result(
            "file.parquet".into(),
            1_i64.into(),
            1_700_000_000_123_i64.into(),
            null_dv(),
        )
        .unwrap();

        assert_eq!(files[0].meta.last_modified, 1_700_000_000_123);
    }

    #[test]
    fn dynamic_scan_executor_accepts_no_dv_column() {
        let input_schema = schema_ref! {
            nullable "path": STRING,
            nullable "size": LONG,
            nullable "filemod": LONG,
        };
        let input = values_to_record_batch(Values::new(
            input_schema,
            vec![vec!["file.parquet".into(), 1_i64.into(), 42_i64.into()]],
        ))
        .unwrap();
        let dynamic_scan = DynamicScan {
            schema: schema_ref! {},
            file_type: FileType::Parquet,
            base_url: Url::parse("memory:///").unwrap(),
            file_constant_columns: vec![],
            path_column: column_name!("path"),
            file_size_column: column_name!("size"),
            last_modified_column: column_name!("filemod"),
            dv_column: None,
        };
        let files = dynamic_scan_files(&dynamic_scan, &[input]).unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].meta.last_modified, 42);
    }

    #[test]
    fn dynamic_scan_treats_dv_under_null_ancestor_as_null() {
        let metadata_type = schema! {
            nullable "dv": (DeletionVectorDescriptor::to_schema()),
        };
        let input_schema = schema_ref! {
            not_null "path": STRING,
            not_null "size": LONG,
            not_null "filemod": LONG,
            nullable "metadata": (metadata_type.clone()),
        };
        let metadata_schema: ArrowSchema = (&metadata_type).try_into_arrow().unwrap();
        let metadata = StructArray::new(
            metadata_schema.fields().clone(),
            vec![present_dv().to_array(1).unwrap()],
            Some(NullBuffer::new(BooleanBuffer::from(vec![false]))),
        );
        let arrow_schema = Arc::new(input_schema.as_ref().try_into_arrow().unwrap());
        let input = RecordBatch::try_new(
            arrow_schema,
            vec![
                Arc::new(StringArray::from(vec!["file.parquet"])),
                Arc::new(Int64Array::from(vec![1_i64])),
                Arc::new(Int64Array::from(vec![0_i64])),
                Arc::new(metadata),
            ],
        )
        .unwrap();
        let dynamic_scan = DynamicScan {
            schema: schema_ref! {},
            file_type: FileType::Parquet,
            base_url: Url::parse("memory:///").unwrap(),
            file_constant_columns: vec![],
            path_column: column_name!("path"),
            file_size_column: column_name!("size"),
            last_modified_column: column_name!("filemod"),
            dv_column: Some(column_name!("metadata.dv")),
        };

        assert_eq!(
            dynamic_scan_files(&dynamic_scan, &[input]).unwrap().len(),
            1
        );
    }

    /// Returns an inline (`i`) descriptor whose payload holds the bitmap of `rows`.
    fn inline_dv(rows: &[u64], cardinality: i64) -> DeletionVectorDescriptor {
        let payload = encode_bitmap_data(&RoaringTreemap::from_iter(rows.iter().copied())).unwrap();
        DeletionVectorDescriptor::try_new(
            DeletionVectorStorageType::Inline,
            z85::encode(&payload),
            None,
            payload.len() as i32,
            cardinality,
        )
        .unwrap()
    }

    /// Writes one DV per entry of `rows` into the file at `path`, in order, and returns each
    /// write result. All DVs share the file, so each result carries its own offset.
    fn write_dvs(path: &Url, rows: &[&[u64]]) -> KernelResult<Vec<DeletionVectorWriteResult>> {
        let mut bytes = Vec::new();
        let mut writer = StreamingDeletionVectorWriter::new(&mut bytes);
        let results = rows
            .iter()
            .map(|indexes| {
                let mut dv = KernelDeletionVector::new();
                dv.add_deleted_row_indexes(indexes.iter().copied());
                writer.write_deletion_vector(dv)
            })
            .collect::<KernelResult<Vec<_>>>()?;
        writer.finalize()?;
        std::fs::write(path.to_file_path().unwrap(), bytes)?;
        Ok(results)
    }

    /// Returns a new temporary table root and a random DV file path under it. Keep the returned
    /// `TempDir` alive while the test reads the files.
    fn temp_dv_table() -> KernelResult<(tempfile::TempDir, Url, DeletionVectorPath)> {
        let dir = tempfile::tempdir()?;
        let table_root = Url::from_directory_path(dir.path()).unwrap();
        let dv_path = DeletionVectorPath::new_with_uuid(
            table_root.clone(),
            String::new(),
            uuid::Uuid::new_v4(),
        );
        Ok((dir, table_root, dv_path))
    }

    /// Runs a [`LoadDeletionVectors`] plan over one row per descriptor and returns each row's
    /// bitmap.
    fn load_bitmaps(
        table_root: &Url,
        descriptors: Vec<Scalar>,
    ) -> KernelResult<Vec<RoaringTreemap>> {
        let schema = schema_ref! { nullable "dv": (DeletionVectorDescriptor::to_schema()) };
        let rows = descriptors.into_iter().map(|dv| vec![dv]).collect();
        load_bitmaps_from_rows(table_root, schema, column_name!("dv"), rows)
    }

    /// Runs `plan` and checks that each output batch matches the plan's schema.
    fn run_plan_checked(plan: Plan) -> KernelResult<Vec<RecordBatch>> {
        let expected: ArrowSchema = plan.schema.as_ref().try_into_arrow()?;
        let batches: Vec<RecordBatch> = SyncPlanExecutor::default()
            .execute_op(Operation::QueryPlan(plan))?
            .into_data()?
            .map(|data| data?.try_into_record_batch())
            .collect::<KernelResult<_>>()?;
        for batch in &batches {
            assert_eq!(batch.schema().as_ref(), &expected);
        }
        Ok(batches)
    }

    /// Runs a [`LoadDeletionVectors`] plan over `rows` of `schema` and returns the bitmap of each
    /// row. Also checks that the output batches match the node's schema.
    fn load_bitmaps_from_rows(
        table_root: &Url,
        schema: SchemaRef,
        dv_column: ColumnName,
        rows: Vec<Vec<Scalar>>,
    ) -> KernelResult<Vec<RoaringTreemap>> {
        let plan = PlanBuilder::values(schema, rows)?
            .load_deletion_vectors(table_root.clone(), dv_column, "bitmap")?
            .build()?;
        Ok(bitmaps_of(&run_plan_checked(plan)?))
    }

    /// Returns every file under `dir`, at any depth.
    fn files_under(dir: &std::path::Path) -> KernelResult<Vec<std::path::PathBuf>> {
        let mut files = Vec::new();
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if path.is_dir() {
                files.extend(files_under(&path)?);
            } else {
                files.push(path);
            }
        }
        Ok(files)
    }

    /// A non-nullable `bitmap` BINARY column, the input of `write_deletion_vectors`.
    fn bitmap_schema() -> SchemaRef {
        schema_ref! { not_null "bitmap": BINARY }
    }

    /// A one-row batch whose `bitmap` column holds `bitmap` in the Arrow `layout`.
    fn bitmap_batch_in_layout(
        layout: &ArrowDataType,
        bitmap: &RoaringTreemap,
    ) -> KernelResult<RecordBatch> {
        let encoded = encode_bitmap_data(bitmap)?;
        let column = cast(&BinaryArray::from_iter_values([encoded]), layout)?;
        Ok(RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![Field::new(
                "bitmap",
                layout.clone(),
                false,
            )])),
            vec![column],
        )?)
    }

    /// Returns a builder that writes one DV per entry of `bitmaps`, each entry holding row indexes.
    fn dv_write_builder(
        table_root: &Url,
        prefix: Option<NonZero<usize>>,
        bitmaps: &[&[u64]],
    ) -> KernelResult<PlanBuilder> {
        let rows = bitmaps
            .iter()
            .map(|indexes| {
                let bitmap =
                    encode_bitmap_data(&RoaringTreemap::from_iter(indexes.iter().copied()))?;
                Ok(vec![Scalar::Binary(bitmap)])
            })
            .collect::<KernelResult<Vec<_>>>()?;
        PlanBuilder::values(bitmap_schema(), rows)?.write_deletion_vectors(
            table_root.clone(),
            prefix,
            column_name!("bitmap"),
            "dv",
        )
    }

    /// Decodes the `dv` descriptor of every row in `batches`.
    fn written_descriptors(batches: &[RecordBatch]) -> KernelResult<Vec<DeletionVectorDescriptor>> {
        let mut descriptors = Vec::new();
        for batch in batches {
            for descriptor in dv_descriptors(batch, &column_name!("dv"))? {
                descriptors.push(descriptor.ok_or_else(|| {
                    KernelError::generic("written descriptor column holds a NULL row")
                })?);
            }
        }
        Ok(descriptors)
    }

    /// Parses the `bitmap` column of `batches`, one bitmap per row.
    fn bitmaps_of(batches: &[RecordBatch]) -> Vec<RoaringTreemap> {
        batches
            .iter()
            .flat_map(|batch| {
                let bitmaps = batch.column_by_name("bitmap").unwrap().as_binary::<i32>();
                (0..bitmaps.len())
                    .map(|row| parse_bitmap_data(bitmaps.value(row)).unwrap())
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    #[test]
    fn load_deletion_vectors_null_descriptor_yields_empty_bitmap() -> KernelResult<()> {
        let root = Url::parse("memory:///").unwrap();
        let bitmaps = load_bitmaps(
            &root,
            vec![null_dv(), Scalar::from(inline_dv(&[3, 4, 7], 3))],
        )?;
        assert_eq!(
            bitmaps,
            vec![RoaringTreemap::new(), RoaringTreemap::from_iter([3, 4, 7])]
        );
        Ok(())
    }

    #[test]
    fn load_deletion_vectors_null_ancestor_yields_empty_bitmap() -> KernelResult<()> {
        let metadata_type = schema! { nullable "dv": (DeletionVectorDescriptor::to_schema()) };
        let input_schema = schema_ref! { nullable "metadata": (metadata_type.clone()) };
        // The child DV is present, so only the NULL ancestor hides it from the load.
        let dv = Scalar::from(inline_dv(&[3, 4], 2)).to_array(1)?;
        let metadata_arrow: ArrowSchema = (&metadata_type).try_into_arrow()?;
        let metadata = StructArray::new(
            metadata_arrow.fields().clone(),
            vec![dv],
            Some(NullBuffer::new(BooleanBuffer::from(vec![false]))),
        );
        let arrow_schema: ArrowSchema = input_schema.as_ref().try_into_arrow()?;
        let input = RecordBatch::try_new(Arc::new(arrow_schema), vec![Arc::new(metadata)])?;
        let load = LoadDeletionVectors::try_new(
            &input_schema,
            Url::parse("memory:///").unwrap(),
            column_name!("metadata.dv"),
            "bitmap",
        )?;
        let batches = SyncPlanExecutor::default().eval_load_deletion_vectors(&load, &[input])?;
        assert_eq!(bitmaps_of(&batches), vec![RoaringTreemap::new()]);
        Ok(())
    }

    #[test]
    fn load_deletion_vectors_reads_relative_dvs_at_distinct_offsets() -> KernelResult<()> {
        let (_dir, table_root, dv_path) = temp_dv_table()?;
        let results = write_dvs(&dv_path.absolute_path()?, &[&[0, 9], &[2, 3, 4]])?;
        assert_ne!(results[0].offset, results[1].offset);
        let descriptors = results
            .into_iter()
            .map(|result| Scalar::from(result.to_descriptor(&dv_path)))
            .collect();
        let bitmaps = load_bitmaps(&table_root, descriptors)?;
        assert_eq!(
            bitmaps,
            vec![
                RoaringTreemap::from_iter([0, 9]),
                RoaringTreemap::from_iter([2, 3, 4]),
            ]
        );
        Ok(())
    }

    /// The node output is built with `from_iter_values`, which panics past `i32::MAX` bytes. The
    /// node runs this check first, so a batch above the limit fails with an error.
    #[test]
    fn load_deletion_vectors_binary_total_len_rejects_above_i32_max() {
        let err =
            check_binary_total_len("LoadDeletionVectors", [i32::MAX as usize, 1]).unwrap_err();
        assert!(
            matches!(err, KernelError::InvalidExpressionEvaluation(_)),
            "{err}"
        );
        assert!(err.to_string().contains("LoadDeletionVectors"), "{err}");
    }

    #[test]
    fn load_deletion_vectors_reads_absolute_dv_at_offset() -> KernelResult<()> {
        let (_dir, table_root, dv_path) = temp_dv_table()?;
        let file = dv_path.absolute_path()?;
        let results = write_dvs(&file, &[&[0, 9], &[2, 3, 4]])?;
        let second = &results[1];
        let dv = DeletionVectorDescriptor::try_new(
            DeletionVectorStorageType::PersistedAbsolute,
            file.to_string(),
            Some(second.offset),
            second.size_in_bytes,
            second.cardinality,
        )?;
        let bitmaps = load_bitmaps(&table_root, vec![Scalar::from(dv)])?;
        assert_eq!(bitmaps, vec![RoaringTreemap::from_iter([2, 3, 4])]);
        Ok(())
    }

    #[test]
    fn load_deletion_vectors_reads_table_with_dv_small() -> KernelResult<()> {
        let table_root = Url::from_directory_path(
            std::fs::canonicalize("./tests/data/table-with-dv-small/").unwrap(),
        )
        .unwrap();
        let dv = DeletionVectorDescriptor::try_new(
            DeletionVectorStorageType::PersistedRelative,
            "vBn[lx{q8@P<9BNH/isA",
            Some(1),
            36,
            2,
        )?;
        let bitmaps = load_bitmaps(&table_root, vec![Scalar::from(dv)])?;
        // Matches the positions that `test_deletion_vector_read` expects for this table.
        assert_eq!(bitmaps, vec![RoaringTreemap::from_iter([0, 9])]);
        Ok(())
    }

    #[test]
    fn load_deletion_vectors_rejects_bad_crc() -> KernelResult<()> {
        let (_dir, table_root, dv_path) = temp_dv_table()?;
        let file = dv_path.absolute_path()?;
        let results = write_dvs(&file, &[&[1, 2]])?;
        let path = file.to_file_path().unwrap();
        let mut bytes = std::fs::read(&path)?;
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        std::fs::write(&path, bytes)?;
        let dv = results[0].clone().to_descriptor(&dv_path);
        let result = load_bitmaps(&table_root, vec![Scalar::from(dv)]);
        let err = result.as_ref().unwrap_err();
        assert!(
            matches!(err.without_backtrace(), KernelError::DeletionVector(_)),
            "expected DeletionVector error, got {err}"
        );
        assert_result_error_with_message(result, "CRC32 checksum mismatch");
        Ok(())
    }

    #[test]
    fn load_deletion_vectors_rejects_missing_file() -> KernelResult<()> {
        let (_dir, table_root, dv_path) = temp_dv_table()?;
        let dv = DeletionVectorDescriptor::try_new(
            DeletionVectorStorageType::PersistedRelative,
            dv_path.encoded_relative_path(),
            Some(1),
            8,
            1,
        )?;
        let result = load_bitmaps(&table_root, vec![Scalar::from(dv)]);
        let err = result.as_ref().unwrap_err();
        assert!(
            matches!(err.without_backtrace(), KernelError::FileNotFound(_)),
            "expected FileNotFound, got {err}"
        );
        Ok(())
    }

    /// Tests whether a [`KernelError`] has the expected variant.
    type ErrorVariantCheck = fn(&KernelError) -> bool;

    #[rstest]
    #[case::cardinality_mismatch(
        Scalar::from(inline_dv(&[3, 4, 7], 2)),
        "records cardinality 2",
        |err: &KernelError| matches!(err, KernelError::DeletionVector(_)),
    )]
    #[case::position_above_i64_max(
        Scalar::from(inline_dv(&[1u64 << 63], 1)),
        "is above i64::MAX",
        |err: &KernelError| matches!(err, KernelError::DeletionVector(_)),
    )]
    #[case::unknown_storage_type(
        dv_struct([
            Scalar::from("x"),
            Scalar::from("inline"),
            Scalar::Null(DataType::INTEGER),
            Scalar::from(1_i32),
            Scalar::from(1_i64),
        ]),
        "Unsupported deletion vector format option: x",
        |err: &KernelError| matches!(err, KernelError::InternalError(_)),
    )]
    fn load_deletion_vectors_rejects_invalid_descriptor(
        #[case] dv: Scalar,
        #[case] needle: &str,
        #[case] is_expected_variant: ErrorVariantCheck,
    ) {
        let root = Url::parse("memory:///").unwrap();
        let result = load_bitmaps(&root, vec![dv]);
        let Err(err) = &result else {
            panic!("expected an error, got {result:?}");
        };
        assert!(
            is_expected_variant(err.without_backtrace()),
            "unexpected error: {err}"
        );
        assert_result_error_with_message(result, needle);
    }

    /// Returns a non-NULL descriptor struct with `values` in the descriptor schema's order.
    fn dv_struct(values: [Scalar; 5]) -> Scalar {
        Scalar::Struct(
            StructData::try_new(
                DeletionVectorDescriptor::schema_ref().clone(),
                values.to_vec(),
            )
            .unwrap(),
        )
    }

    /// Returns the five descriptor fields in schema order, where `None` is a NULL.
    fn dv_fields(
        storage_type: Option<&str>,
        path_or_inline_dv: Option<&str>,
        offset: Option<i32>,
        size_in_bytes: Option<i32>,
        cardinality: Option<i64>,
    ) -> [Scalar; 5] {
        [
            storage_type.map_or(Scalar::Null(DataType::STRING), Scalar::from),
            path_or_inline_dv.map_or(Scalar::Null(DataType::STRING), Scalar::from),
            offset.map_or(Scalar::Null(DataType::INTEGER), Scalar::from),
            size_in_bytes.map_or(Scalar::Null(DataType::INTEGER), Scalar::from),
            cardinality.map_or(Scalar::Null(DataType::LONG), Scalar::from),
        ]
    }

    /// Loads the bitmap of one row whose descriptor fields are `fields`, in the descriptor
    /// schema's order. The fields are nullable in the batch, so a NULL `storageType` reaches the
    /// load. A [`dv_struct`] cannot hold one, because its schema marks `storageType` non-nullable.
    fn load_bitmap_from_fields(fields: [Scalar; 5]) -> KernelResult<Vec<RoaringTreemap>> {
        let kernel_schema: ArrowSchema =
            (&DeletionVectorDescriptor::to_schema()).try_into_arrow()?;
        let child_fields: Fields = kernel_schema
            .fields()
            .iter()
            .map(|field| Field::new(field.name(), field.data_type().clone(), true))
            .collect();
        let children: Vec<ArrayRef> = fields.iter().map(|value| value.to_array(1)).try_collect()?;
        load_bitmap_from_columns(child_fields, children)
    }

    /// Loads the bitmap of one row whose `dv` struct has the child `fields` and `columns`. Use it
    /// to test the Arrow layout of a descriptor, which the schema-based helpers cannot express.
    fn load_bitmap_from_columns(
        fields: Fields,
        columns: Vec<ArrayRef>,
    ) -> KernelResult<Vec<RoaringTreemap>> {
        let dv = StructArray::try_new(fields.clone(), columns, None)?;
        let schema = ArrowSchema::new(vec![Field::new("dv", ArrowDataType::Struct(fields), true)]);
        let batch = RecordBatch::try_new(Arc::new(schema), vec![Arc::new(dv)])?;
        let input_schema = schema_ref! { nullable "dv": (DeletionVectorDescriptor::to_schema()) };
        let load = LoadDeletionVectors::try_new(
            &input_schema,
            Url::parse("memory:///").unwrap(),
            column_name!("dv"),
            "bitmap",
        )?;
        let batches = SyncPlanExecutor::default().eval_load_deletion_vectors(&load, &[batch])?;
        Ok(bitmaps_of(&batches))
    }

    #[test]
    fn load_deletion_vectors_all_null_descriptor_fields_yield_empty_bitmap() -> KernelResult<()> {
        let bitmaps = load_bitmap_from_fields(dv_fields(None, None, None, None, None))?;
        assert_eq!(bitmaps, vec![RoaringTreemap::new()]);
        Ok(())
    }

    #[rstest]
    #[case::null_storage_type_with_path(
        dv_fields(None, Some("inline"), None, None, None),
        "NULL storageType but sets: pathOrInlineDv"
    )]
    #[case::null_storage_type_with_size(
        dv_fields(None, None, None, Some(1), None),
        "NULL storageType but sets: sizeInBytes"
    )]
    #[case::null_storage_type_with_offset(
        dv_fields(None, None, Some(1), None, None),
        "NULL storageType but sets: offset"
    )]
    #[case::null_storage_type_with_cardinality(
        dv_fields(None, None, None, None, Some(1)),
        "NULL storageType but sets: cardinality"
    )]
    #[case::null_path_with_storage_type(
        dv_fields(Some("i"), None, None, Some(1), Some(1)),
        "NULL required field: pathOrInlineDv"
    )]
    #[case::null_cardinality_with_storage_type(
        dv_fields(Some("i"), Some("inline"), None, Some(1), None),
        "NULL required field: cardinality"
    )]
    fn load_deletion_vectors_rejects_half_null_descriptor(
        #[case] fields: [Scalar; 5],
        #[case] needle: &str,
    ) {
        let result = load_bitmap_from_fields(fields);
        let err = result.as_ref().unwrap_err();
        assert!(
            matches!(err.without_backtrace(), KernelError::DeletionVector(_)),
            "expected DeletionVector error, got {err}"
        );
        assert_result_error_with_message(result, needle);
    }

    /// `DeletionVectorDescriptor::try_new` rejects an inline `offset`, but the scan reads one from
    /// data. The load must read such a row the same way, as the inline bitmap.
    #[test]
    fn load_deletion_vectors_reads_inline_dv_with_offset() -> KernelResult<()> {
        let inline = inline_dv(&[3, 4, 7], 3);
        let bitmaps = load_bitmap_from_fields(dv_fields(
            Some("i"),
            Some(inline.path_or_inline_dv.as_str()),
            Some(1),
            Some(inline.size_in_bytes),
            Some(inline.cardinality),
        ))?;
        assert_eq!(bitmaps, vec![RoaringTreemap::from_iter([3, 4, 7])]);
        Ok(())
    }

    #[rstest]
    #[case::utf8_view(ArrowDataType::Utf8View)]
    #[case::large_utf8(ArrowDataType::LargeUtf8)]
    fn load_deletion_vectors_reads_storage_type_in_string_layout(
        #[case] layout: ArrowDataType,
    ) -> KernelResult<()> {
        let dv = inline_dv(&[3, 4, 7], 3);
        let fields: Fields = vec![
            Field::new("storageType", layout.clone(), true),
            Field::new("pathOrInlineDv", ArrowDataType::Utf8, true),
            Field::new("offset", ArrowDataType::Int32, true),
            Field::new("sizeInBytes", ArrowDataType::Int32, true),
            Field::new("cardinality", ArrowDataType::Int64, true),
        ]
        .into();
        let columns: Vec<ArrayRef> = vec![
            cast(&StringArray::from(vec![Some("i")]), &layout)?,
            Arc::new(StringArray::from(vec![Some(dv.path_or_inline_dv.as_str())])),
            Arc::new(Int32Array::new_null(1)),
            Arc::new(Int32Array::from(vec![Some(dv.size_in_bytes)])),
            Arc::new(Int64Array::from(vec![Some(dv.cardinality)])),
        ];
        let bitmaps = load_bitmap_from_columns(fields, columns)?;
        assert_eq!(bitmaps, vec![RoaringTreemap::from_iter([3, 4, 7])]);
        Ok(())
    }

    /// Returns a one-row batch whose only column is `name`, holding `dv`.
    fn dv_column_batch(
        name: &str,
        dv: DeletionVectorDescriptor,
        nullable: bool,
    ) -> KernelResult<RecordBatch> {
        let column = Scalar::from(dv).to_array(1)?;
        let field = Field::new(name, column.data_type().clone(), nullable);
        Ok(RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![field])),
            vec![column],
        )?)
    }

    #[test]
    fn load_deletion_vectors_struct_literal_rejects_root_without_trailing_slash() -> KernelResult<()>
    {
        let input_schema = schema_ref! { nullable "dv": (DeletionVectorDescriptor::to_schema()) };
        let load = LoadDeletionVectors {
            table_root: Url::parse("file:///data/t").unwrap(),
            dv_column: column_name!("dv"),
            output: "bitmap".to_string(),
            schema: Arc::new(
                input_schema.add([StructField::not_null("bitmap", DataType::BINARY)])?,
            ),
        };
        // A relative DV under the root. A read would fail with a storage error, so the root
        // error shows that the check runs before the read.
        let dv = DeletionVectorDescriptor::try_new(
            DeletionVectorStorageType::PersistedRelative,
            "vBn[lx{q8@P<9BNH/isA",
            Some(1),
            36,
            2,
        )?;
        let batch = dv_column_batch("dv", dv, true)?;
        let result = SyncPlanExecutor::default().eval_load_deletion_vectors(&load, &[batch]);
        assert_result_error_with_message(result, "must be hierarchical and end in `/`");
        Ok(())
    }

    #[rstest]
    #[case::column_name_differs("other", true, true)]
    #[case::nullable_batch_for_not_null_input("dv", false, true)]
    fn load_deletion_vectors_rejects_input_batch_that_differs_from_node_schema(
        #[case] batch_column: &str,
        #[case] node_nullable: bool,
        #[case] batch_nullable: bool,
    ) -> KernelResult<()> {
        let input_schema = if node_nullable {
            schema_ref! { nullable "dv": (DeletionVectorDescriptor::to_schema()) }
        } else {
            schema_ref! { not_null "dv": (DeletionVectorDescriptor::to_schema()) }
        };
        let load = LoadDeletionVectors::try_new(
            &input_schema,
            Url::parse("memory:///").unwrap(),
            column_name!("dv"),
            "bitmap",
        )?;
        let batch = dv_column_batch(batch_column, inline_dv(&[3, 4, 7], 3), batch_nullable)?;
        let err = SyncPlanExecutor::default()
            .eval_load_deletion_vectors(&load, &[batch])
            .expect_err("the load must reject a batch that differs from the node's input schema");
        assert!(
            matches!(err.without_backtrace(), KernelError::Schema(_)),
            "unexpected error: {err}"
        );
        Ok(())
    }

    #[test]
    fn load_deletion_vectors_struct_literal_rejects_nullable_nested_field_declared_not_null()
    -> KernelResult<()> {
        let input_schema = schema_ref! {
            nullable "dv": (DeletionVectorDescriptor::to_schema()),
            nullable "meta": { not_null "id": LONG }
        };
        let load = LoadDeletionVectors {
            table_root: Url::parse("memory:///").unwrap(),
            dv_column: column_name!("dv"),
            output: "bitmap".to_string(),
            schema: Arc::new(
                input_schema.add([StructField::not_null("bitmap", DataType::BINARY)])?,
            ),
        };
        let dv = Scalar::from(inline_dv(&[3, 4, 7], 3)).to_array(1)?;
        let meta = Scalar::Struct(StructData::try_new(
            Arc::new(StructType::try_new([StructField::nullable(
                "id",
                DataType::LONG,
            )])?),
            vec![Scalar::from(1i64)],
        )?)
        .to_array(1)?;
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                Field::new("dv", dv.data_type().clone(), true),
                Field::new("meta", meta.data_type().clone(), true),
            ])),
            vec![dv, meta],
        )?;
        let err = SyncPlanExecutor::default()
            .eval_load_deletion_vectors(&load, &[batch])
            .expect_err("the load must reject a nullable field that the node declares NOT NULL");
        assert!(
            matches!(err.without_backtrace(), KernelError::Schema(_)),
            "unexpected error: {err}"
        );
        Ok(())
    }

    /// The load re-encodes each bitmap, so the bytes after a stored bitmap never reach the output.
    #[test]
    fn load_deletion_vectors_reencodes_payload_with_trailing_bytes() -> KernelResult<()> {
        let bitmap = RoaringTreemap::from_iter([3, 4, 7]);
        let stored = [encode_bitmap_data(&bitmap)?, vec![0u8, 0]].concat();
        let dv = DeletionVectorDescriptor::try_new(
            DeletionVectorStorageType::Inline,
            z85::encode(&stored),
            None,
            stored.len() as i32,
            3,
        )?;
        let schema = schema_ref! { nullable "dv": (DeletionVectorDescriptor::to_schema()) };
        let plan = PlanBuilder::values(schema, vec![vec![Scalar::from(dv)]])?
            .load_deletion_vectors(
                Url::parse("memory:///").unwrap(),
                column_name!("dv"),
                "bitmap",
            )?
            .build()?;
        let batches = run_plan_checked(plan)?;
        assert_eq!(bitmaps_of(&batches), vec![bitmap.clone()]);
        let outputs: Vec<Vec<u8>> = batches
            .iter()
            .flat_map(|batch| {
                let column = batch.column_by_name("bitmap").unwrap().as_binary::<i32>();
                column
                    .iter()
                    .flatten()
                    .map(<[u8]>::to_vec)
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(outputs, vec![encode_bitmap_data(&bitmap)?]);
        Ok(())
    }

    #[test]
    fn load_deletion_vectors_reads_nested_dv_under_present_ancestor() -> KernelResult<()> {
        let metadata = schema! { nullable "dv": (DeletionVectorDescriptor::to_schema()) };
        let input_schema = schema_ref! { nullable "metadata": (metadata.clone()) };
        let metadata_row = Scalar::Struct(StructData::try_new(
            Arc::new(metadata),
            vec![Scalar::from(inline_dv(&[3, 4], 2))],
        )?);
        let bitmaps = load_bitmaps_from_rows(
            &Url::parse("memory:///").unwrap(),
            input_schema,
            column_name!("metadata.dv"),
            vec![vec![metadata_row]],
        )?;
        assert_eq!(bitmaps, vec![RoaringTreemap::from_iter([3, 4])]);
        Ok(())
    }

    #[test]
    fn load_deletion_vectors_reads_relative_dv_with_random_prefix() -> KernelResult<()> {
        let (dir, table_root, _) = temp_dv_table()?;
        let prefix = "ab";
        std::fs::create_dir(dir.path().join(prefix))?;
        let dv_path = DeletionVectorPath::new(table_root.clone(), prefix.to_string());
        let results = write_dvs(&dv_path.absolute_path()?, &[&[5, 6]])?;
        let descriptor = results[0].clone().to_descriptor(&dv_path);
        assert!(descriptor.path_or_inline_dv.starts_with(prefix));
        let bitmaps = load_bitmaps(&table_root, vec![Scalar::from(descriptor)])?;
        assert_eq!(bitmaps, vec![RoaringTreemap::from_iter([5, 6])]);
        Ok(())
    }

    #[rstest]
    #[case::no_prefix(None, 0)]
    #[case::prefix_of_two(NonZero::new(2), 2)]
    fn write_deletion_vectors_writes_one_file_at_contract_path(
        #[case] prefix: Option<NonZero<usize>>,
        #[case] prefix_len: usize,
    ) -> KernelResult<()> {
        let (dir, table_root, _) = temp_dv_table()?;
        let plan = dv_write_builder(&table_root, prefix, &[&[0, 9], &[2, 3, 4], &[7]])?.build()?;
        let batches = run_plan_checked(plan)?;

        let files = files_under(dir.path())?;
        let [file] = files.as_slice() else {
            panic!("expected one DV file, found {files:?}");
        };
        let relative = file.strip_prefix(dir.path()).unwrap();
        let directory = relative.parent().unwrap().to_string_lossy().into_owned();
        assert_eq!(directory.len(), prefix_len);
        assert!(directory.chars().all(|c| c.is_ascii_alphanumeric()));
        let file_name = relative.file_name().unwrap().to_string_lossy().into_owned();
        let uuid_text = file_name
            .strip_prefix("deletion_vector_")
            .and_then(|name| name.strip_suffix(".bin"))
            .expect("DV file name has the contract form");
        let dv_uuid = uuid::Uuid::parse_str(uuid_text).expect("DV file name holds a UUID");

        let expected_path = format!("{directory}{}", z85::encode(dv_uuid.as_bytes()));
        let descriptors = written_descriptors(&batches)?;
        assert_eq!(descriptors.len(), 3);
        for descriptor in &descriptors {
            assert_eq!(
                descriptor.storage_type,
                DeletionVectorStorageType::PersistedRelative
            );
            assert_eq!(descriptor.path_or_inline_dv, expected_path);
        }
        Ok(())
    }

    #[test]
    fn write_deletion_vectors_descriptors_read_back_their_bitmaps() -> KernelResult<()> {
        let (_dir, table_root, _) = temp_dv_table()?;
        let bitmaps: [&[u64]; 3] = [&[0, 9], &[2, 3, 4], &[7]];
        let plan = dv_write_builder(&table_root, None, &bitmaps)?.build()?;
        let batches = run_plan_checked(plan)?;

        let executor = SyncPlanExecutor::default();
        let descriptors = written_descriptors(&batches)?;
        assert_eq!(descriptors.len(), bitmaps.len());
        for (descriptor, indexes) in descriptors.iter().zip(bitmaps) {
            let bitmap = descriptor.read(executor.storage.clone(), &table_root)?;
            assert_eq!(bitmap, RoaringTreemap::from_iter(indexes.iter().copied()));
            assert_eq!(descriptor.cardinality, indexes.len() as i64);
        }
        // The first DV follows the version byte. Each later DV starts further into the file.
        assert_eq!(descriptors[0].offset, Some(1));
        assert!(descriptors.windows(2).all(|w| w[0].offset < w[1].offset));
        Ok(())
    }

    #[test]
    fn write_deletion_vectors_spans_batches_including_an_empty_one() -> KernelResult<()> {
        let (_dir, table_root, _) = temp_dv_table()?;
        let schema = bitmap_schema();
        let write = WriteDeletionVectors::try_new(
            &schema,
            table_root.clone(),
            None,
            column_name!("bitmap"),
            "dv",
        )?;
        let arrow_schema: ArrowSchema = schema.as_ref().try_into_arrow()?;
        let batch = |bitmaps: &[&[u64]]| -> KernelResult<RecordBatch> {
            let values = bitmaps
                .iter()
                .map(|indexes| {
                    encode_bitmap_data(&RoaringTreemap::from_iter(indexes.iter().copied()))
                })
                .collect::<KernelResult<Vec<_>>>()?;
            let column = BinaryArray::from_iter_values(values);
            Ok(RecordBatch::try_new(
                Arc::new(arrow_schema.clone()),
                vec![Arc::new(column)],
            )?)
        };
        let input = vec![batch(&[&[0, 9], &[2, 3, 4]])?, batch(&[])?, batch(&[&[7]])?];

        let executor = SyncPlanExecutor::default();
        let outputs = executor.eval_write_deletion_vectors(&write, &input)?;
        assert_eq!(
            outputs
                .iter()
                .map(RecordBatch::num_rows)
                .collect::<Vec<_>>(),
            vec![2, 0, 1]
        );

        let descriptors = written_descriptors(&outputs)?;
        let expected: [&[u64]; 3] = [&[0, 9], &[2, 3, 4], &[7]];
        assert_eq!(descriptors.len(), expected.len());
        for (descriptor, indexes) in descriptors.iter().zip(expected) {
            let bitmap = descriptor.read(executor.storage.clone(), &table_root)?;
            assert_eq!(bitmap, RoaringTreemap::from_iter(indexes.iter().copied()));
        }
        Ok(())
    }

    #[test]
    fn write_deletion_vectors_then_load_yields_the_written_bitmaps() -> KernelResult<()> {
        let (_dir, table_root, _) = temp_dv_table()?;
        let bitmaps: [&[u64]; 2] = [&[1, 5], &[0, 9, 10]];
        let plan = dv_write_builder(&table_root, NonZero::new(2), &bitmaps)?
            .load_deletion_vectors(table_root.clone(), column_name!("dv"), "loaded")?
            .build()?;
        let batches = run_plan_checked(plan)?;
        let mut rows = 0;
        for batch in &batches {
            let written = batch.column_by_name("bitmap").unwrap().as_binary::<i32>();
            let loaded = batch.column_by_name("loaded").unwrap().as_binary::<i32>();
            for row in 0..batch.num_rows() {
                assert_eq!(
                    parse_bitmap_data(loaded.value(row))?,
                    parse_bitmap_data(written.value(row))?
                );
            }
            rows += batch.num_rows();
        }
        assert_eq!(rows, bitmaps.len());
        Ok(())
    }

    #[test]
    fn write_deletion_vectors_without_rows_writes_no_file() -> KernelResult<()> {
        let (dir, table_root, _) = temp_dv_table()?;
        let write = WriteDeletionVectors::try_new(
            &bitmap_schema(),
            table_root,
            None,
            column_name!("bitmap"),
            "dv",
        )?;
        let empty_input: ArrowSchema = bitmap_schema().as_ref().try_into_arrow()?;
        let input = [RecordBatch::new_empty(Arc::new(empty_input))];

        let batches = SyncPlanExecutor::default().eval_write_deletion_vectors(&write, &input)?;

        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
        assert!(files_under(dir.path())?.is_empty());
        Ok(())
    }

    #[rstest]
    #[case::too_short(vec![1, 2], "at least 4 bytes")]
    #[case::invalid_magic(vec![0, 0, 0, 0, 1, 2, 3, 4], "Invalid magic")]
    #[case::position_above_i64_max(
        encode_bitmap_data(&RoaringTreemap::from_iter([1u64 << 63])).unwrap(),
        "is above i64::MAX",
    )]
    fn write_deletion_vectors_rejects_malformed_bitmap_without_writing(
        #[case] malformed: Vec<u8>,
        #[case] needle: &str,
    ) -> KernelResult<()> {
        let (dir, table_root, _) = temp_dv_table()?;
        // The first row is valid, so only the second row causes the failure.
        let valid = encode_bitmap_data(&RoaringTreemap::from_iter([1u64]))?;
        let plan = PlanBuilder::values(
            bitmap_schema(),
            vec![vec![Scalar::Binary(valid)], vec![Scalar::Binary(malformed)]],
        )?
        .write_deletion_vectors(table_root, None, column_name!("bitmap"), "dv")?
        .build()?;

        let result = run_plan_checked(plan);
        let Err(err) = &result else {
            panic!("expected an error, got {result:?}");
        };
        assert!(
            matches!(err.without_backtrace(), KernelError::DeletionVector(_)),
            "unexpected error: {err}"
        );
        assert_result_error_with_message(result, needle);
        assert!(files_under(dir.path())?.is_empty());
        Ok(())
    }

    /// Returns a builder that explodes the `bitmap` column of rows `(id, positions)`, where each
    /// row's bitmap holds `positions`.
    fn explode_builder(rows: Vec<(i64, Vec<u64>)>) -> KernelResult<PlanBuilder> {
        let schema = schema_ref! { not_null "id": LONG, not_null "bitmap": BINARY };
        let rows = rows
            .into_iter()
            .map(|(id, positions)| {
                let bitmap =
                    encode_bitmap_data(&RoaringTreemap::from_iter(positions.iter().copied()))?;
                Ok(vec![Scalar::from(id), Scalar::Binary(bitmap)])
            })
            .collect::<KernelResult<Vec<_>>>()?;
        PlanBuilder::values(schema, rows)?.explode_bitmap(column_name!("bitmap"), "row_index")
    }

    /// Returns the LONG values of `column` across `batches`, in batch order.
    fn long_values(batches: &[RecordBatch], column: &str) -> Vec<i64> {
        batches
            .iter()
            .flat_map(|batch| {
                let values = batch
                    .column_by_name(column)
                    .unwrap()
                    .as_primitive::<Int64Type>();
                values.values().to_vec()
            })
            .collect()
    }

    #[test]
    fn explode_bitmap_repeats_input_columns_per_position() -> KernelResult<()> {
        let plan = explode_builder(vec![(1, vec![0, 9]), (2, vec![2, 3, 4])])?.build()?;
        let batches = run_plan_checked(plan)?;
        let mut rows: Vec<(i64, i64)> = long_values(&batches, "id")
            .into_iter()
            .zip(long_values(&batches, "row_index"))
            .collect();
        rows.sort();
        assert_eq!(rows, vec![(1, 0), (1, 9), (2, 2), (2, 3), (2, 4)]);
        Ok(())
    }

    #[test]
    fn explode_bitmap_emits_no_rows_for_null_or_empty_bitmaps() -> KernelResult<()> {
        let wrapper_type = schema! { nullable "bitmap": BINARY };
        let schema = schema_ref! {
            not_null "id": LONG,
            nullable "wrapper": (wrapper_type.clone()),
        };
        let wrapper = |bitmap: Scalar| {
            Scalar::Struct(
                StructData::try_new(Arc::new(wrapper_type.clone()), vec![bitmap]).unwrap(),
            )
        };
        let rows = vec![
            // NULL ancestor.
            vec![Scalar::from(1_i64), Scalar::null(wrapper_type.clone())],
            // NULL bitmap.
            vec![Scalar::from(2_i64), wrapper(Scalar::null(DataType::BINARY))],
            // Empty bitmap.
            vec![
                Scalar::from(3_i64),
                wrapper(Scalar::Binary(encode_bitmap_data(&RoaringTreemap::new())?)),
            ],
            // Non-empty bitmap, which still emits its row.
            vec![
                Scalar::from(4_i64),
                wrapper(Scalar::Binary(encode_bitmap_data(
                    &RoaringTreemap::from_iter([5_u64]),
                )?)),
            ],
        ];
        let plan = PlanBuilder::values(schema, rows)?
            .explode_bitmap(column_name!("wrapper.bitmap"), "row_index")?
            .build()?;
        let batches = run_plan_checked(plan)?;
        assert_eq!(long_values(&batches, "id"), vec![4]);
        assert_eq!(long_values(&batches, "row_index"), vec![5]);
        Ok(())
    }

    #[rstest]
    #[case::large_binary(ArrowDataType::LargeBinary)]
    #[case::binary_view(ArrowDataType::BinaryView)]
    fn write_deletion_vectors_accepts_bitmap_in_any_binary_layout(
        #[case] layout: ArrowDataType,
    ) -> KernelResult<()> {
        let (_dir, table_root, _) = temp_dv_table()?;
        let write = WriteDeletionVectors::try_new(
            &bitmap_schema(),
            table_root.clone(),
            None,
            column_name!("bitmap"),
            "dv",
        )?;
        let input = bitmap_batch_in_layout(&layout, &RoaringTreemap::from_iter([2u64, 8]))?;

        let executor = SyncPlanExecutor::default();
        let outputs = executor.eval_write_deletion_vectors(&write, &[input])?;

        let descriptors = written_descriptors(&outputs)?;
        let [descriptor] = descriptors.as_slice() else {
            panic!("expected one descriptor, found {}", descriptors.len());
        };
        let bitmap = descriptor.read(executor.storage.clone(), &table_root)?;
        assert_eq!(bitmap, RoaringTreemap::from_iter([2, 8]));
        Ok(())
    }

    /// A nullable `bitmap` column whose second row is NULL. The node requires a NOT NULL column,
    /// so the schema check rejects the batch.
    fn nullable_bitmap_input() -> KernelResult<RecordBatch> {
        let valid = encode_bitmap_data(&RoaringTreemap::from_iter([1u64]))?;
        Ok(RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![Field::new(
                "bitmap",
                ArrowDataType::Binary,
                true,
            )])),
            vec![Arc::new(BinaryArray::from_opt_vec(vec![
                Some(valid.as_slice()),
                None,
            ]))],
        )?)
    }

    /// A batch with an extra column that the write node's input schema does not have.
    fn mismatched_batch_input() -> KernelResult<RecordBatch> {
        let bitmap = encode_bitmap_data(&RoaringTreemap::from_iter([1u64]))?;
        Ok(RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                Field::new("bitmap", ArrowDataType::Binary, false),
                Field::new("extra", ArrowDataType::Int32, true),
            ])),
            vec![
                Arc::new(BinaryArray::from_iter_values([bitmap])),
                Arc::new(Int32Array::from(vec![7])),
            ],
        )?)
    }

    /// A batch whose BINARY column is named `bitmap_renamed`, not `bitmap`.
    fn renamed_bitmap_input() -> KernelResult<RecordBatch> {
        let bitmap = encode_bitmap_data(&RoaringTreemap::from_iter([1u64]))?;
        Ok(RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![Field::new(
                "bitmap_renamed",
                ArrowDataType::Binary,
                false,
            )])),
            vec![Arc::new(BinaryArray::from_iter_values([bitmap]))],
        )?)
    }

    /// A batch whose `bitmap` column is INT rather than BINARY.
    fn wrong_type_input() -> KernelResult<RecordBatch> {
        Ok(RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![Field::new(
                "bitmap",
                ArrowDataType::Int32,
                false,
            )])),
            vec![Arc::new(Int32Array::from(vec![7]))],
        )?)
    }

    #[rstest]
    #[case::nullable_bitmap_column(
        nullable_bitmap_input(),
        |err: &KernelError| matches!(err, KernelError::Schema(_)),
    )]
    #[case::renamed_bitmap_column(
        renamed_bitmap_input(),
        |err: &KernelError| matches!(err, KernelError::Schema(_)),
    )]
    #[case::mismatched_batch(
        mismatched_batch_input(),
        |err: &KernelError| matches!(err, KernelError::Schema(_)),
    )]
    #[case::wrong_type(
        wrong_type_input(),
        |err: &KernelError| matches!(err, KernelError::Schema(_)),
    )]
    fn write_deletion_vectors_rejects_invalid_input_without_writing(
        #[case] input: KernelResult<RecordBatch>,
        #[case] is_expected_variant: ErrorVariantCheck,
    ) -> KernelResult<()> {
        let (dir, table_root, _) = temp_dv_table()?;
        let write = WriteDeletionVectors::try_new(
            &bitmap_schema(),
            table_root,
            None,
            column_name!("bitmap"),
            "dv",
        )?;

        let result = SyncPlanExecutor::default().eval_write_deletion_vectors(&write, &[input?]);

        let Err(err) = &result else {
            panic!("expected an error, got {result:?}");
        };
        assert!(
            is_expected_variant(err.without_backtrace()),
            "unexpected error: {err}"
        );
        assert!(files_under(dir.path())?.is_empty());
        Ok(())
    }

    #[test]
    fn write_deletion_vectors_rejects_root_without_trailing_slash_without_writing()
    -> KernelResult<()> {
        let dir = tempfile::tempdir()?;
        // `Url::join` drops the last segment of a root without a trailing `/`. Without the check,
        // the file would land in `dir` rather than under the table.
        let table_root = Url::from_file_path(dir.path().join("t")).unwrap();
        // A struct literal skips `WriteDeletionVectors::try_new`, so the node validates its root.
        let write = WriteDeletionVectors {
            table_root,
            random_prefix_length: None,
            bitmap_column: column_name!("bitmap"),
            output: "dv".to_string(),
            schema: schema_ref! {
                not_null "bitmap": BINARY,
                not_null "dv": (DeletionVectorDescriptor::to_schema()),
            },
        };
        let input =
            bitmap_batch_in_layout(&ArrowDataType::Binary, &RoaringTreemap::from_iter([1u64]))?;

        let result = SyncPlanExecutor::default().eval_write_deletion_vectors(&write, &[input]);

        let Err(err) = &result else {
            panic!("expected an error, got {result:?}");
        };
        assert!(
            matches!(err.without_backtrace(), KernelError::Generic(_)),
            "unexpected error: {err}"
        );
        assert_result_error_with_message(result, "must be hierarchical and end in `/`");
        assert!(files_under(dir.path())?.is_empty());
        Ok(())
    }

    #[rstest]
    #[case::output_not_last_field(
        "other",
        StructField::not_null("dv", DeletionVectorDescriptor::to_schema())
    )]
    #[case::descriptor_type_mismatch("dv", StructField::not_null("dv", DataType::LONG))]
    fn write_deletion_vectors_rejects_output_not_last_field_without_writing(
        #[case] output: &str,
        #[case] last_field: StructField,
    ) -> KernelResult<()> {
        let (dir, table_root, _) = temp_dv_table()?;
        // A struct literal skips `WriteDeletionVectors::try_new`, so the node checks the output.
        let write = WriteDeletionVectors {
            table_root,
            random_prefix_length: None,
            bitmap_column: column_name!("bitmap"),
            output: output.to_string(),
            schema: Arc::new(StructType::try_new([
                StructField::not_null("bitmap", DataType::BINARY),
                last_field,
            ])?),
        };
        let input =
            bitmap_batch_in_layout(&ArrowDataType::Binary, &RoaringTreemap::from_iter([1u64]))?;

        let result = SyncPlanExecutor::default().eval_write_deletion_vectors(&write, &[input]);

        let Err(err) = &result else {
            panic!("expected an error, got {result:?}");
        };
        assert!(
            matches!(err.without_backtrace(), KernelError::Schema(_)),
            "unexpected error: {err}"
        );
        assert!(files_under(dir.path())?.is_empty());
        Ok(())
    }

    #[rstest]
    #[case::large_binary(ArrowDataType::LargeBinary)]
    #[case::binary_view(ArrowDataType::BinaryView)]
    fn explode_bitmap_accepts_bitmap_in_any_binary_layout(
        #[case] layout: ArrowDataType,
    ) -> KernelResult<()> {
        let node = ExplodeBitmap::try_new(&bitmap_schema(), column_name!("bitmap"), "row_index")?;
        let input = bitmap_batch_in_layout(&layout, &RoaringTreemap::from_iter([2u64, 8]))?;

        let outputs = SyncPlanExecutor::default().eval_explode_bitmap(&node, &[input])?;

        assert_eq!(long_values(&outputs, "row_index"), vec![2, 8]);
        Ok(())
    }

    #[rstest]
    #[case::output_name_differs("other", StructField::not_null("row_index", DataType::LONG))]
    #[case::output_nullable("row_index", StructField::nullable("row_index", DataType::LONG))]
    fn explode_bitmap_rejects_output_field_mismatch_before_emitting_rows(
        #[case] output: &str,
        #[case] last_field: StructField,
    ) -> KernelResult<()> {
        // A struct literal skips `ExplodeBitmap::try_new`, so the node validates its output.
        let node = ExplodeBitmap {
            bitmap_column: column_name!("bitmap"),
            output: output.to_string(),
            schema: Arc::new(StructType::try_new([
                StructField::not_null("bitmap", DataType::BINARY),
                last_field,
            ])?),
        };
        let input = bitmap_batch_in_layout(
            &ArrowDataType::Binary,
            &RoaringTreemap::from_iter([2u64, 8]),
        )?;

        let result = SyncPlanExecutor::default().eval_explode_bitmap(&node, &[input]);

        let Err(err) = &result else {
            panic!("expected an error, got {result:?}");
        };
        assert!(
            matches!(err.without_backtrace(), KernelError::Schema(_)),
            "unexpected error: {err}"
        );
        Ok(())
    }

    #[rstest]
    #[case::renamed_bitmap_column(renamed_bitmap_input())]
    #[case::nullable_bitmap_column(nullable_bitmap_input())]
    fn explode_bitmap_rejects_input_batch_that_differs_from_node_schema(
        #[case] input: KernelResult<RecordBatch>,
    ) -> KernelResult<()> {
        let node = ExplodeBitmap::try_new(&bitmap_schema(), column_name!("bitmap"), "row_index")?;

        let result = SyncPlanExecutor::default().eval_explode_bitmap(&node, &[input?]);

        let Err(err) = &result else {
            panic!("expected an error, got {result:?}");
        };
        assert!(
            matches!(err.without_backtrace(), KernelError::Schema(_)),
            "unexpected error: {err}"
        );
        Ok(())
    }

    #[rstest]
    #[case::invalid_magic(vec![0, 0, 0, 0, 1, 2, 3, 4], "Invalid magic")]
    #[case::position_above_i64_max(
        encode_bitmap_data(&RoaringTreemap::from_iter([1u64 << 63])).unwrap(),
        "is above i64::MAX",
    )]
    fn explode_bitmap_rejects_invalid_bitmap(
        #[case] bitmap: Vec<u8>,
        #[case] needle: &str,
    ) -> KernelResult<()> {
        let plan = PlanBuilder::values(bitmap_schema(), vec![vec![Scalar::Binary(bitmap)]])?
            .explode_bitmap(column_name!("bitmap"), "row_index")?
            .build()?;
        let result = run_plan_checked(plan);
        assert!(matches!(
            result.as_ref().unwrap_err().without_backtrace(),
            KernelError::DeletionVector(msg) if msg.contains(needle)
        ));
        Ok(())
    }

    #[test]
    fn explode_bitmap_keeps_each_input_batch_columns_separate() -> KernelResult<()> {
        let schema = schema_ref! { not_null "id": LONG, not_null "bitmap": BINARY };
        let node = ExplodeBitmap::try_new(&schema, column_name!("bitmap"), "row_index")?;
        let arrow_schema: ArrowSchema = schema.as_ref().try_into_arrow()?;
        let batch = |id: i64, positions: &[u64]| -> KernelResult<RecordBatch> {
            let bitmap = encode_bitmap_data(&RoaringTreemap::from_iter(positions.iter().copied()))?;
            Ok(RecordBatch::try_new(
                Arc::new(arrow_schema.clone()),
                vec![
                    Arc::new(Int64Array::from(vec![id])),
                    Arc::new(BinaryArray::from_iter_values([bitmap])),
                ],
            )?)
        };
        let input = vec![batch(1, &[0, 9])?, batch(2, &[2, 3, 4])?, batch(3, &[7])?];

        let outputs = SyncPlanExecutor::default().eval_explode_bitmap(&node, &input)?;

        assert_eq!(outputs.len(), 3);
        assert_eq!(long_values(&outputs, "id"), vec![1, 1, 2, 2, 2, 3]);
        assert_eq!(long_values(&outputs, "row_index"), vec![0, 9, 2, 3, 4, 7]);
        Ok(())
    }

    #[rstest]
    #[case::with_remainder(5, vec![EXPLODE_BITMAP_BATCH_ROWS, EXPLODE_BITMAP_BATCH_ROWS, 5])]
    #[case::exact_multiple(0, vec![EXPLODE_BITMAP_BATCH_ROWS, EXPLODE_BITMAP_BATCH_ROWS])]
    fn explode_bitmap_splits_large_output_into_bounded_batches(
        #[case] extra_positions: u64,
        #[case] expected_sizes: Vec<usize>,
    ) -> KernelResult<()> {
        let positions: Vec<u64> =
            (0..2 * EXPLODE_BITMAP_BATCH_ROWS as u64 + extra_positions).collect();
        let plan = explode_builder(vec![(7, positions.clone())])?.build()?;
        let batches = run_plan_checked(plan)?;
        let sizes: Vec<usize> = batches.iter().map(RecordBatch::num_rows).collect();
        assert_eq!(sizes, expected_sizes);
        let mut row_indexes = long_values(&batches, "row_index");
        row_indexes.sort();
        let expected: Vec<i64> = positions.iter().map(|&p| p as i64).collect();
        assert_eq!(row_indexes, expected);
        assert!(long_values(&batches, "id").iter().all(|&id| id == 7));
        Ok(())
    }

    /// A data file's rows are read with `DynamicScan` and their `RowIndex`, and a semi join on
    /// (`file_id`, `row_index`) with the exploded DV keeps exactly the rows that the DV deletes.
    #[test]
    fn dv_semi_join_keeps_rows_deleted_by_table_dv() -> KernelResult<()> {
        const FILE: &str = "part-00000-fae5310a-a37d-4e51-827b-c3d5516560ca-c000.snappy.parquet";
        let table_root = Url::from_directory_path(
            std::fs::canonicalize("./tests/data/table-with-dv-small/").unwrap(),
        )
        .unwrap();
        // The descriptor of the file's `add` action in the table's log, which deletes rows 0 and 9.
        let dv = DeletionVectorDescriptor::try_new(
            DeletionVectorStorageType::PersistedRelative,
            "vBn[lx{q8@P<9BNH/isA",
            Some(1),
            36,
            2,
        )?;
        let file_schema = schema_ref! {
            not_null "path": STRING,
            not_null "file_id": STRING,
            not_null "size": LONG,
            not_null "filemod": LONG,
            nullable "dv": (DeletionVectorDescriptor::to_schema()),
        };
        let file = PlanBuilder::values(
            file_schema,
            vec![vec![
                Scalar::from(FILE),
                Scalar::from(FILE),
                Scalar::from(635_i64),
                Scalar::from(1_677_811_178_336_i64),
                Scalar::from(dv),
            ]],
        )?;
        let loaded =
            file.load_deletion_vectors(table_root.clone(), column_name!("dv"), "bitmap")?;
        let deleted = loaded
            .clone()
            .explode_bitmap(column_name!("bitmap"), "row_index")?;

        let scan_output = schema_ref! {
            nullable "value": INTEGER,
            not_null "file_id": STRING,
            (StructField::create_metadata_column("row_index", MetadataColumnSpec::RowIndex)),
        };
        let scan = DynamicScan::try_new(
            loaded.schema(),
            scan_output,
            FileType::Parquet,
            table_root,
            ["file_id"],
            column_name!("path"),
            column_name!("size"),
            column_name!("filemod"),
            None,
        )?;
        let rows = loaded.dynamic_scan(scan)?;
        let plan = rows
            .semi_join(
                deleted,
                [column_name!("file_id"), column_name!("row_index")],
                [column_name!("file_id"), column_name!("row_index")],
            )?
            .build()?;
        let batches = run_plan_checked(plan)?;

        for batch in &batches {
            let file_ids = batch.column_by_name("file_id").unwrap().as_string::<i32>();
            assert!(file_ids.iter().all(|id| id == Some(FILE)));
        }
        let mut row_indexes = long_values(&batches, "row_index");
        row_indexes.sort();
        assert_eq!(row_indexes, vec![0, 9]);
        // The data file holds the values 0 to 9, and the DV deletes the rows with values 0 and 9.
        let mut values: Vec<i32> = batches
            .iter()
            .flat_map(|batch| {
                let values = batch
                    .column_by_name("value")
                    .unwrap()
                    .as_primitive::<Int32Type>();
                values.values().to_vec()
            })
            .collect();
        values.sort();
        assert_eq!(values, vec![0, 9]);
        Ok(())
    }
}
