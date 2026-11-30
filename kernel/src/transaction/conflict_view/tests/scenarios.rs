//! Scenario tests of the conflict view.
//!
//! The base table has files `f` and `g`. The deletion vector of `f` deletes row 2. T reads
//! version 2, so the first winner is version 3. T deletes rows 5 and 7 of `f`, and reads
//! `id IN (5, 7)` from `f`.
//!
//! The winners are commit files. Kernel's commit path does not write the `noRowsCopied` and
//! `restoresDeletedRows` tags, so the winners write them directly.

use std::path::Path;
use std::sync::Arc;

use rstest::rstest;

use super::*;
use crate::arrow::array::Int64Array;
use crate::arrow::datatypes::{
    DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema,
};
use crate::engine::sync::plan::SyncPlanExecutor;
use crate::parquet::arrow::ArrowWriter;
use crate::plans::ir::nodes::{DynamicScan, FileType};
use crate::schema::{MetadataColumnSpec, StructField, schema_ref};
use crate::transaction::declarative::DELETE_ROWS_CHANGE;
use crate::transaction::declarative::lookup::STAGED_FILE_LOOKUP_SCHEMA;
use crate::transaction::declarative::test_utils::{
    conflict_without_commit, create_test_table, declarative_append, stage_add, stage_new_dv,
    stage_removes, stage_scan_rows,
};
use crate::transaction::occ::{Conflict, ConflictKind, OccCheck, WinnerRule, detect_conflicts};
use crate::transaction::{DELETE_ROWS_SCHEMA, FILE_ID_SCHEMA};
use crate::unit_test_utils::metadata_action;

/// The version of the first winner's conflict. T reads version 2.
const CONFLICT_VERSION: Version = 3;

/// The scenarios of the conflict view.
#[derive(Debug, Clone, Copy)]
enum Scenario {
    /// Winner 1 deletes rows 3 and 8 of `f`. Winner 2 deletes a row of `g`.
    DeletesInTwoFiles,
    /// Two winners delete rows of `f`, one after the other.
    TwoDeletesOfOneFile,
    /// Winner 1 deletes rows 5 and 8 of `f`. T deletes rows 5 and 7, so row 5 is in both.
    OverlapsTheDelete,
    /// Winner 1 restores row 2 of `f`, and deletes row 3.
    RestoresARow,
    /// Winner 1 adds `h`, with a row `id = 7`, and `h2`, whose stats (ids 0 to 4) exclude 5 and 7.
    AddsFiles,
    /// As `DeletesInTwoFiles` for `f`, and T also removes `g`.
    TAlsoRemovesAFile,
}

/// The winners of a scenario, and the rows that its views must return.
struct Spec {
    winners: Vec<(Version, Vec<Value>)>,
    /// Whether T also removes `g`.
    t_removes_g: bool,
    row_changes: Vec<RowChange>,
    file_conflicts: Vec<FileConflictRow>,
}

/// A winner that is a DV-mode DELETE of `path`, from the deletion vector `before` to `after`.
/// `before` is `None` when the file has no deletion vector.
fn dv_delete_winner(
    path: &str,
    before: Option<&[u64]>,
    after: &[u64],
    restores: bool,
) -> Result<Vec<Value>> {
    let before = before.map(inline_dv).transpose()?;
    Ok(vec![
        json!({"commitInfo": {
            "operation": "DELETE",
            "tags": {
                "noRowsCopied": "true",
                "restoresDeletedRows": restores.to_string(),
            },
        }}),
        remove_json(path, before.as_ref(), true),
        add_json(path, Some(&inline_dv(after)?), true),
    ])
}

/// A winner that deletes rows 3 and 8 of `f`: its deletion vector goes from {2} to {2, 3, 8}.
fn winner_f_to_2_3_8() -> Result<(Version, Vec<Value>)> {
    Ok((3, dv_delete_winner("f", Some(&[2]), &[2, 3, 8], false)?))
}

/// The winners, T's changes and the expected rows of each scenario.
fn scenario_spec(scenario: Scenario) -> Result<Spec> {
    Ok(match scenario {
        Scenario::DeletesInTwoFiles => Spec {
            winners: vec![
                winner_f_to_2_3_8()?,
                (4, dv_delete_winner("g", None, &[0], false)?),
            ],
            t_removes_g: false,
            row_changes: vec![
                row_change(3, "f", "delete", Some(3)),
                row_change(3, "f", "delete", Some(8)),
            ],
            file_conflicts: vec![mergeable_row("f", 3)],
        },
        Scenario::TwoDeletesOfOneFile => Spec {
            winners: vec![
                winner_f_to_2_3_8()?,
                (
                    4,
                    dv_delete_winner("f", Some(&[2, 3, 8]), &[2, 3, 4, 8], false)?,
                ),
            ],
            t_removes_g: false,
            row_changes: vec![
                row_change(3, "f", "delete", Some(3)),
                row_change(3, "f", "delete", Some(8)),
                row_change(4, "f", "delete", Some(4)),
            ],
            file_conflicts: vec![mergeable_row("f", 3), mergeable_row("f", 4)],
        },
        Scenario::OverlapsTheDelete => Spec {
            winners: vec![(3, dv_delete_winner("f", Some(&[2]), &[2, 5, 8], false)?)],
            t_removes_g: false,
            row_changes: vec![
                row_change(3, "f", "delete", Some(5)),
                row_change(3, "f", "delete", Some(8)),
            ],
            file_conflicts: vec![FileConflictRow {
                overlap: Some(true),
                ..mergeable_row("f", 3)
            }],
        },
        Scenario::RestoresARow => Spec {
            winners: vec![(3, dv_delete_winner("f", Some(&[2]), &[3], true)?)],
            t_removes_g: false,
            row_changes: vec![
                row_change(3, "f", "delete", Some(3)),
                row_change(3, "f", "insert", Some(2)),
            ],
            file_conflicts: vec![FileConflictRow {
                winner_restores_rows: Some(true),
                mergeable: false,
                ..mergeable_row("f", 3)
            }],
        },
        Scenario::AddsFiles => Spec {
            winners: vec![(
                3,
                vec![
                    commit_info(None),
                    add_with_stats(
                        "h",
                        json!({
                            "numRecords": 1,
                            "minValues": {"id": 7},
                            "maxValues": {"id": 7},
                            "nullCount": {"id": 0},
                        })
                        .to_string(),
                        true,
                    ),
                    add_with_stats(
                        "h2",
                        json!({
                            "numRecords": 5,
                            "minValues": {"id": 0},
                            "maxValues": {"id": 4},
                            "nullCount": {"id": 0},
                        })
                        .to_string(),
                        true,
                    ),
                ],
            )],
            t_removes_g: false,
            row_changes: vec![row_change(3, "h", "insert", None)],
            file_conflicts: vec![],
        },
        Scenario::TAlsoRemovesAFile => Spec {
            winners: vec![winner_f_to_2_3_8()?],
            t_removes_g: true,
            row_changes: vec![
                row_change(3, "f", "delete", Some(3)),
                row_change(3, "f", "delete", Some(8)),
            ],
            file_conflicts: vec![mergeable_row("f", 3)],
        },
    })
}

/// The expected `txn_file_changes` rows: T's delete of rows 5 and 7 of `f`, and its remove of
/// `g` when `removes_g`.
fn expected_txn_file_changes(removes_g: bool) -> Vec<TxnFileChangeRow> {
    let mut rows = vec![TxnFileChangeRow {
        file_id: "f".to_string(),
        change_kind: "row_delete".to_string(),
        deleted: Some(vec![5, 7]),
        restores_rows: None,
        fail_on_overlap: Some(true),
    }];
    if removes_g {
        rows.push(TxnFileChangeRow {
            file_id: "g".to_string(),
            change_kind: "remove".to_string(),
            deleted: None,
            restores_rows: None,
            fail_on_overlap: None,
        });
    }
    rows
}

/// Creates the base table at version 2. Version 1 adds `f` and `g`, and version 2 gives `f` the
/// deletion vector {2}.
fn base_table(engine: &SyncEngine, executor: &ScopedSyncPlanExecutor) -> Result<(Url, TempDir)> {
    let (url, dir) = create_test_table(&[
        ("delta.enableDeletionVectors", "true"),
        ("delta.enableRowTracking", "true"),
    ])?;
    let mut add = declarative_append(&url, engine)?;
    let stats_schema = add.stats_schema()?;
    add.add_files_ref(stage_add(executor, &stats_schema, "f", 10, Some(10))?);
    add.add_files_ref(stage_add(executor, &stats_schema, "g", 10, Some(10))?);
    add.commit_declarative(engine, executor)?.unwrap_committed();

    let snapshot = Snapshot::builder_for(url.clone()).build(engine)?;
    let mut dv = declarative_append(&url, engine)?;
    dv.ack_row_tracking_preservation();
    dv.update_deletion_vectors_ref(
        stage_new_dv(executor, "f", &inline_dv(&[2])?)?,
        stage_scan_rows(executor, engine, &snapshot)?,
    );
    dv.commit_declarative(engine, executor)?.unwrap_committed();
    Ok((url, dir))
}

/// Stages T on the table at `url`. T deletes rows 5 and 7 of `f`, and reads `id IN (5, 7)` from
/// `f`. It also removes `g` when `removes_g`. Returns T and its file lookup.
fn stage_t(
    url: &Url,
    engine: &SyncEngine,
    executor: &ScopedSyncPlanExecutor,
    removes_g: bool,
) -> Result<(Transaction<UpdateTable, Declarative>, RelationRef)> {
    let deleted = encode_bitmap_data(&RoaringTreemap::from_iter([5, 7]))?;
    let mut txn = declarative_append(url, engine)?;

    let delete_rows = PlanBuilder::values(
        DELETE_ROWS_SCHEMA.clone(),
        vec![vec!["f".into(), Scalar::Binary(deleted.clone())]],
    )?
    .build()?;
    txn.delete_rows_ref(executor.execute_and_retain("delete_rows", delete_rows)?);

    let read_files =
        PlanBuilder::values(FILE_ID_SCHEMA.clone(), vec![vec!["f".into()]])?.build()?;
    let id_in_5_or_7 = Predicate::or(
        Predicate::eq(col!("id"), lit(5i64)),
        Predicate::eq(col!("id"), lit(7i64)),
    );
    txn.reads(Reads {
        predicate: Some(id_in_5_or_7.into()),
        files: Some(executor.execute_and_retain("read_files", read_files)?),
        whole_table: false,
        partition_value_options: MapToStructOptions::default(),
    });

    let mut lookup_rows = vec![lookup_row(vec![
        ("file_id", "f".into()),
        ("change", DELETE_ROWS_CHANGE.into()),
        ("deleted", Scalar::Binary(deleted)),
        ("fail_on_overlap", true.into()),
    ])];
    if removes_g {
        stage_removes(&mut txn, executor, &["g"])?;
        lookup_rows.push(lookup_row(vec![
            ("file_id", "g".into()),
            ("change", "remove".into()),
        ]));
    }
    let lookup = executor.execute_and_retain(
        "lookup",
        PlanBuilder::values(STAGED_FILE_LOOKUP_SCHEMA.clone(), lookup_rows)?.build()?,
    )?;
    Ok((txn, lookup))
}

/// Builds T's conflict state for `spec` on the table at `url`.
///
/// T reads version 2, so the winners must be written after T is staged.
fn conflict_for(
    url: &Url,
    engine: &SyncEngine,
    executor: &ScopedSyncPlanExecutor,
    spec: &Spec,
) -> Result<ConflictedTransaction<UpdateTable, Declarative>> {
    let (txn, lookup) = stage_t(url, engine, executor, spec.t_removes_g)?;
    write_winners(url, &spec.winners);
    conflict_without_commit(txn, engine, executor, &lookup, CONFLICT_VERSION)
}

/// Checks each view of `conflicted` against the rows of `spec`.
fn assert_views(
    conflicted: &ConflictedTransaction<UpdateTable, Declarative>,
    executor: &ScopedSyncPlanExecutor,
    spec: Spec,
) -> Result<()> {
    let txn_changes = conflicted.txn_file_changes(executor)?;
    assert_eq!(
        txn_file_change_rows(executor, PlanBuilder::relation_source(txn_changes).build()?)?,
        expected_txn_file_changes(spec.t_removes_g)
    );

    let read_files = conflicted.txn_read_files(executor)?;
    assert_eq!(file_ids(executor, read_files)?, vec!["f"]);

    let row_changes = conflicted.winner_row_changes(executor)?;
    assert_eq!(
        row_change_rows(executor, PlanBuilder::relation_source(row_changes).build()?)?,
        spec.row_changes
    );

    let file_conflicts = conflicted.file_conflicts(executor)?;
    assert_eq!(
        read_file_conflicts(
            executor,
            PlanBuilder::relation_source(file_conflicts).build()?
        )?,
        spec.file_conflicts
    );
    Ok(())
}

#[rstest]
#[case::deletes_in_two_files(Scenario::DeletesInTwoFiles)]
#[case::two_deletes_of_one_file(Scenario::TwoDeletesOfOneFile)]
#[case::overlaps_the_delete(Scenario::OverlapsTheDelete)]
#[case::restores_a_row(Scenario::RestoresARow)]
#[case::adds_files(Scenario::AddsFiles)]
#[case::t_also_removes_a_file(Scenario::TAlsoRemovesAFile)]
fn conflict_view_matches_the_scenario(#[case] scenario: Scenario) -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let spec = scenario_spec(scenario)?;
    let conflicted = conflict_for(&url, &engine, &executor, &spec)?;
    assert_views(&conflicted, &executor, spec)
}

/// Writes `file` as a parquet file with one nullable `id` column, which holds the values 0 to 9.
fn write_ids(file: &Path) -> KernelResult<()> {
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "id",
        ArrowDataType::Int64,
        true,
    )]));
    let ids: Vec<i64> = (0..10).collect();
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(ids))])?;
    let out = std::fs::File::create(file).map_err(KernelError::from)?;
    let mut writer = ArrowWriter::try_new(out, schema, None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

#[test]
fn winner_delete_rows_select_dynamic_scan_rows_by_row_index() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, dir) = base_table(&engine, &executor)?;
    let file = dir.path().join("f");
    write_ids(&file)?;
    let size = i64::try_from(std::fs::metadata(&file).map_err(KernelError::from)?.len())
        .map_err(|e| KernelError::generic(e.to_string()))?;
    let conflicted = conflict_for(
        &url,
        &engine,
        &executor,
        &scenario_spec(Scenario::DeletesInTwoFiles)?,
    )?;

    let winner_deletes = PlanBuilder::relation_source(conflicted.winner_row_changes(&executor)?)
        .filter(Predicate::eq(col!("change"), lit("delete")))?
        .project(
            Expression::struct_from([col!("file_id"), col!("row_index")]),
            schema_ref! { not_null "file_id": STRING, nullable "row_index": LONG },
        )?;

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
        url,
        ["file_id"],
        column_name!("path"),
        column_name!("size"),
        column_name!("filemod"),
        None,
    )?;
    let plan = PlanBuilder::values(
        file_schema,
        vec![vec!["f".into(), "f".into(), size.into(), 0i64.into()]],
    )?
    .dynamic_scan(scan)?
    .semi_join(
        winner_deletes,
        [column_name!("file_id"), column_name!("row_index")],
        [column_name!("file_id"), column_name!("row_index")],
    )?
    .build()?;

    let mut deleted = Vec::new();
    for batch in execute_batches(&executor, plan)? {
        deleted.extend(
            longs(&batch, "id")
                .into_iter()
                .zip(longs(&batch, "row_index")),
        );
    }
    deleted.sort();
    assert_eq!(deleted, vec![(Some(3), Some(3)), (Some(8), Some(8))]);
    Ok(())
}

/// The version, operation and kind of a conflict, for comparison.
type ConflictSummary = (Version, Option<String>, ConflictKind);

fn conflict_summary(conflict: Option<Conflict>) -> Option<ConflictSummary> {
    conflict.map(|conflict| {
        (
            conflict.version(),
            conflict.operation().map(str::to_string),
            conflict.kind(),
        )
    })
}

/// The winner's deletion vector update re-adds `f`, so the conflict checks report a read-append
/// conflict at winner 1.
#[test]
fn dv_update_winner_reports_a_read_append_conflict_at_winner_one() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let spec = scenario_spec(Scenario::DeletesInTwoFiles)?;
    let conflicted = conflict_for(&url, &engine, &executor, &spec)?;
    let detected = conflict_summary(detect_conflicts(
        &conflicted,
        conflicted.conflict.winners.commits(),
        &executor,
    )?);
    let expected = (
        CONFLICT_VERSION,
        Some("DELETE".to_string()),
        ConflictKind::Occ(OccCheck::ReadAppend),
    );
    assert_eq!(detected, Some(expected));
    Ok(())
}

/// A winner that changes the table metadata breaks the metadata rule.
#[test]
fn metadata_winner_reports_a_metadata_conflict() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let (txn, lookup) = stage_t(&url, &engine, &executor, false)?;
    let metadata = metadata_action("test-table", &schema_ref! { nullable "id": LONG }, 0);
    let metadata = serde_json::to_value(metadata).unwrap();
    write_winners(
        &url,
        &[(CONFLICT_VERSION, vec![commit_info(None), metadata])],
    );
    let conflicted = conflict_without_commit(txn, &engine, &executor, &lookup, CONFLICT_VERSION)?;
    let detected = conflict_summary(detect_conflicts(
        &conflicted,
        conflicted.conflict.winners.commits(),
        &executor,
    )?);
    let expected = (
        CONFLICT_VERSION,
        Some("WRITE".to_string()),
        ConflictKind::Winner(WinnerRule::MetadataChanged),
    );
    assert_eq!(detected, Some(expected));
    Ok(())
}

/// Under WriteSerializable, a blind-append winner gives no conflict when T changes no metadata.
#[test]
fn blind_append_winner_under_write_serializable_gives_no_conflict() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    // The base table ends at version 2, so the isolation level is set at version 3.
    write_isolation_level(&url, 3, Some("WriteSerializable"))?;
    let (txn, lookup) = stage_t(&url, &engine, &executor, false)?;
    let conflict_version = 4;
    let blind_append = json!({"commitInfo": {"operation": "WRITE", "isBlindAppend": true}});
    write_winners(
        &url,
        &[(
            conflict_version,
            vec![blind_append, add_json("h", None, true)],
        )],
    );
    let conflicted = conflict_without_commit(txn, &engine, &executor, &lookup, conflict_version)?;
    assert_eq!(
        detect_conflicts(
            &conflicted,
            conflicted.conflict.winners.commits(),
            &executor
        )?,
        None
    );
    Ok(())
}
