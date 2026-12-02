//! The changes of the winning commits, for the engine's own conflict checks.

use std::collections::HashMap;
use std::slice;
use std::sync::{Arc, LazyLock};

use delta_kernel_derive::internal_api;
use url::Url;

use crate::actions::visitors::SelectionVectorVisitor;
use crate::actions::{
    ADD_NAME, COMMIT_INFO_NAME, DOMAIN_METADATA_NAME, METADATA_NAME, PROTOCOL_NAME, REMOVE_NAME,
    SET_TRANSACTION_NAME,
};
use crate::committer::WinningCommits;
use crate::engine_data::{GetData, RowVisitor, TypedGetData as _};
use crate::expressions::{Scalar, col};
use crate::scan::transform_spec::parse_partition_value_raw;
use crate::schema::{ColumnName, ColumnNamesAndTypes, DataType, SchemaRef, lazy_schema_ref};
use crate::transaction::{ConflictedTransaction, ExecutionMode};
use crate::utils::require;
use crate::{Engine, KernelError, KernelResult, PredicateRef, Version};

/// The changes of one winning commit, read from its commit file. Returned by
/// [`ConflictedTransaction::winner_changes`].
#[internal_api]
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WinnerChanges {
    /// The commit version.
    pub version: Version,
    /// The `commitInfo.operation`, such as `WRITE`. `None` if the commit has no `commitInfo` or
    /// no operation.
    pub operation: Option<String>,
    /// The `commitInfo.isBlindAppend` flag. `false` if the commit has no `commitInfo` or no flag.
    pub is_blind_append: bool,
    /// Whether the commit has a `protocol` action, which replaces the table's protocol. The new
    /// protocol can equal the old one.
    pub changes_protocol: bool,
    /// Whether the commit has a `metaData` action, which replaces the table's schema, partition
    /// columns and properties. The new metadata can equal the old one.
    pub changes_metadata: bool,
    /// The application IDs of the commit's `txn` actions, in file order.
    pub app_ids: Vec<String>,
    /// The commit's `domainMetadata` actions, in file order.
    pub domains: Vec<DomainChange>,
    /// The commit's `add` and `remove` actions, in file order.
    pub files: Vec<FileChange>,
}

/// A `domainMetadata` action of a winning commit.
#[internal_api]
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DomainChange {
    /// The domain name.
    pub domain: String,
    /// `true` if the action removes the domain.
    pub removed: bool,
}

/// An `add` or `remove` action of a winning commit.
///
/// A deletion-vector update shows as a remove and an add of the same path.
#[internal_api]
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FileChange {
    /// Whether the action adds the file to the table or removes it.
    pub kind: FileChangeKind,
    /// The action's `dataChange` flag. `false` means that the action rearranges data without a
    /// logical change, as a compaction does.
    pub data_change: bool,
    /// The file that the action adds or removes.
    pub file: FileEntry,
}

/// The kind of a [`FileChange`].
#[internal_api]
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FileChangeKind {
    /// An `add` action.
    Add,
    /// A `remove` action.
    Remove,
}

/// A data file of the table.
///
/// It doesn't carry the file's size, record count, statistics, deletion vector or row-tracking
/// fields.
#[internal_api]
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FileEntry {
    /// The absolute URL of the file: the action's URI-encoded `path`, resolved against the table
    /// root.
    pub path: Url,
    /// The partition values, by physical partition column name. A null value, or a column that
    /// the action doesn't list, is [`Scalar::Null`] of the column's type.
    pub partition_values: HashMap<String, Scalar>,
}

impl<STATE, MODE: ExecutionMode> ConflictedTransaction<STATE, MODE> {
    /// Returns the changes of each winning commit, in version order.
    ///
    /// `winners` must come from [`Self::get_winning_commits`]. Kernel reads each winner's commit
    /// file with the engine's JSON handler, and selects only the fields of [`WinnerChanges`]. A
    /// read error is returned unchanged.
    ///
    /// Kernel parses the partition values with the partition columns and types of the
    /// transaction's table configuration. After a winner that changes the metadata, they may not
    /// match that winner's own partitioning.
    ///
    /// # Errors
    ///
    /// The call fails for a winner with more than one `commitInfo` action, because its operation
    /// and blind-append flag are ambiguous. It also fails for a file action on a partitioned
    /// table without `partitionValues`, and for a partition value that doesn't parse.
    #[internal_api]
    #[cfg_attr(not(feature = "internal-api"), allow(dead_code))]
    pub(crate) fn winner_changes(
        &self,
        engine: &dyn Engine,
        winners: &WinningCommits,
    ) -> KernelResult<Vec<WinnerChanges>> {
        let table_config = &self.transaction.state.effective_table_config;
        winners.validate_for_conflict(table_config.table_root(), self.conflict_version)?;
        let is_commit_info = engine
            .evaluation_handler()
            .new_predicate_evaluator(CHANGES_SCHEMA.clone(), IS_COMMIT_INFO.clone())?;
        let partition_schema = table_config.build_partition_values_parsed_schema();
        winners
            .iter()
            .map(|winner| {
                let mut visitor = ChangesVisitor {
                    table_root: winners.table_root(),
                    partition_schema: partition_schema.as_ref(),
                    changes: WinnerChanges::new(winner.version),
                };
                let mut commit_info_rows = SelectionVectorVisitor::default();
                let files = slice::from_ref(winner.log_path.file_meta());
                let json = engine.json_handler();
                for actions in json.read_json_files(files, CHANGES_SCHEMA.clone(), None)? {
                    let actions = actions?;
                    visitor.visit_rows_of(actions.as_ref())?;
                    let rows = is_commit_info.evaluate(actions.as_ref())?;
                    commit_info_rows.visit_rows_of(rows.as_ref())?;
                }
                let selection = commit_info_rows.selection_vector;
                let commit_info_count = selection.iter().filter(|row| **row).count();
                require!(
                    commit_info_count <= 1,
                    KernelError::generic(format!(
                        "The winning commit at version {} has more than one commitInfo action",
                        winner.version
                    ))
                );
                Ok(visitor.changes)
            })
            .collect()
    }
}

impl WinnerChanges {
    pub(super) fn new(version: Version) -> Self {
        Self {
            version,
            operation: None,
            is_blind_append: false,
            changes_protocol: false,
            changes_metadata: false,
            app_ids: Vec::new(),
            domains: Vec::new(),
            files: Vec::new(),
        }
    }
}

/// The action fields that [`ChangesVisitor`] reads. The `metaData` and `protocol` fields are
/// required by the protocol, so a non-null value marks the action. A `remove` can omit its
/// partition values.
static CHANGES_SCHEMA: LazyLock<SchemaRef> = lazy_schema_ref! {
    nullable ADD_NAME: {
        not_null "path": STRING,
        not_null "partitionValues": { STRING => nullable STRING },
        not_null "dataChange": BOOLEAN,
    },
    nullable REMOVE_NAME: {
        not_null "path": STRING,
        nullable "partitionValues": { STRING => nullable STRING },
        not_null "dataChange": BOOLEAN,
    },
    nullable METADATA_NAME: { not_null "id": STRING },
    nullable PROTOCOL_NAME: { not_null "minReaderVersion": INTEGER },
    nullable SET_TRANSACTION_NAME: { not_null "appId": STRING },
    nullable DOMAIN_METADATA_NAME: {
        not_null "domain": STRING,
        not_null "removed": BOOLEAN,
    },
    nullable COMMIT_INFO_NAME: {
        nullable "operation": STRING,
        nullable "isBlindAppend": BOOLEAN,
    },
};

/// Every `commitInfo` field is optional, so only the struct itself marks the action.
static IS_COMMIT_INFO: LazyLock<PredicateRef> =
    LazyLock::new(|| Arc::new(col!(COMMIT_INFO_NAME).is_not_null()));

/// Collects the changes of one commit file.
struct ChangesVisitor<'a> {
    table_root: &'a Url,
    partition_schema: Option<&'a SchemaRef>,
    changes: WinnerChanges,
}

impl ChangesVisitor<'_> {
    /// Reads the `add` or `remove` action of `row`, from the getters of its fields in schema
    /// order.
    fn file_change<'a>(
        &self,
        row: usize,
        kind: FileChangeKind,
        [path_name, values_name, data_change_name]: [&str; 3],
        getters: &[&'a dyn GetData<'a>],
    ) -> KernelResult<Option<FileChange>> {
        let Some(path) = getters[0].get_str(row, path_name)? else {
            return Ok(None);
        };
        let partition_values = match self.partition_schema {
            None => HashMap::new(),
            Some(schema) => {
                let raw: Option<HashMap<String, String>> = getters[1].get_opt(row, values_name)?;
                let raw = raw.ok_or_else(|| {
                    KernelError::generic(format!(
                        "A winning commit has a file action without partitionValues: {path}"
                    ))
                })?;
                schema
                    .fields()
                    .map(|field| {
                        let value =
                            parse_partition_value_raw(raw.get(field.name()), field.data_type())?;
                        Ok((field.name().clone(), value))
                    })
                    .collect::<KernelResult<_>>()?
            }
        };
        Ok(Some(FileChange {
            kind,
            data_change: getters[2].get(row, data_change_name)?,
            file: FileEntry {
                path: self.table_root.join(path)?,
                partition_values,
            },
        }))
    }
}

impl RowVisitor for ChangesVisitor<'_> {
    fn selected_column_names_and_types(&self) -> (&'static [ColumnName], &'static [DataType]) {
        static NAMES_AND_TYPES: LazyLock<ColumnNamesAndTypes> =
            LazyLock::new(|| CHANGES_SCHEMA.leaves(None));
        NAMES_AND_TYPES.as_ref()
    }

    fn visit<'a>(&mut self, row_count: usize, getters: &[&'a dyn GetData<'a>]) -> KernelResult<()> {
        require!(
            getters.len() == 13,
            KernelError::internal_error(format!(
                "Wrong number of ChangesVisitor getters: {}",
                getters.len()
            ))
        );
        let add_names = ["add.path", "add.partitionValues", "add.dataChange"];
        let remove_names = ["remove.path", "remove.partitionValues", "remove.dataChange"];
        for row in 0..row_count {
            let add = self.file_change(row, FileChangeKind::Add, add_names, &getters[0..3])?;
            let remove =
                self.file_change(row, FileChangeKind::Remove, remove_names, &getters[3..6])?;
            let changes = &mut self.changes;
            changes.files.extend(add.into_iter().chain(remove));
            changes.changes_metadata |= getters[6].get_str(row, "metaData.id")?.is_some();
            changes.changes_protocol |= getters[7]
                .get_int(row, "protocol.minReaderVersion")?
                .is_some();
            if let Some(app_id) = getters[8].get_opt(row, "txn.appId")? {
                changes.app_ids.push(app_id);
            }
            if let Some(domain) = getters[9].get_opt(row, "domainMetadata.domain")? {
                let removed = getters[10].get(row, "domainMetadata.removed")?;
                changes.domains.push(DomainChange { domain, removed });
            }
            if let Some(operation) = getters[11].get_opt(row, "commitInfo.operation")? {
                changes.operation = Some(operation);
            }
            if let Some(is_blind_append) = getters[12].get_opt(row, "commitInfo.isBlindAppend")? {
                changes.is_blind_append = is_blind_append;
            }
        }
        Ok(())
    }
}
