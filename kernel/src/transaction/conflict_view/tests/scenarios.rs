//! Scenario tests of the conflict view.
//!
//! The base table has files `f` and `g`. The deletion vector of `f` deletes row 2. T reads
//! version 2, so the first winner is version 3. T deletes rows 5 and 7 of `f`, and reads
//! `id IN (5, 7)` from `f`.
//!
//! The winners are commit files. Kernel's commit path does not write the `noRowsCopied` and
//! `restoresDeletedRows` tags, so the winners write them directly.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use rstest::rstest;

use super::*;
use crate::arrow::array::Int64Array;
use crate::arrow::datatypes::{
    DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema,
};
use crate::engine::sync::plan::SyncPlanExecutor;
use crate::parquet::arrow::ArrowWriter;
use crate::schema::schema_ref;
use crate::transaction::conflict_view::test_utils::{changed_rows_of_file, execute_batches, longs};
use crate::transaction::declarative::test_utils::{
    create_test_table, declarative_append, stage_add, stage_deleted_rows, stage_new_dv,
    stage_removes, stage_scan_rows,
};
use crate::transaction::occ::view_checks::read_delete;
use crate::transaction::occ::{
    Conflict, ConflictKind, FileLevelChecks, OccCheck, WinnerRule, detect_conflicts,
};
use crate::transaction::{ConflictChecks, DeleteDelete, FILE_ID_SCHEMA};
use crate::unit_test_utils::{assert_result_error_with_message, metadata_action};

mod resolve;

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
                    add_with_stats("h", id_stats(1, 7, 7), true),
                    add_with_stats("h2", id_stats(5, 0, 4), true),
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
/// `f`. It also removes `g` when `removes_g`.
fn stage_t(
    url: &Url,
    engine: &SyncEngine,
    executor: &ScopedSyncPlanExecutor,
    removes_g: bool,
) -> Result<Transaction<UpdateTable, Declarative>> {
    let mut txn = declarative_append(url, engine)?;
    txn.ack_row_tracking_preservation();
    txn.delete_rows_ref(stage_deleted_rows(executor, "f", &[5, 7])?);
    txn.reads(t_reads(executor)?);
    if removes_g {
        stage_removes(&mut txn, executor, &["g"])?;
    }
    Ok(txn)
}

/// Builds T's conflict state for `spec` on the table at `url`.
///
/// T reads version 2, so the winners are written after T is staged and before T commits. The
/// commit attempts version 3, which the first winner has taken, so the commit conflicts.
fn conflict_for(
    url: &Url,
    engine: &SyncEngine,
    executor: &ScopedSyncPlanExecutor,
    spec: &Spec,
) -> Result<ConflictedTransaction<UpdateTable, Declarative>> {
    let txn = stage_t(url, engine, executor, spec.t_removes_g)?;
    write_winners(url, &spec.winners);
    into_conflicted(txn.commit_declarative(engine, executor)?)
}

/// Returns the paths of every file under the local table at `url`, sorted. A test compares them
/// before and after a call that must write nothing.
fn table_files(url: &Url) -> KernelResult<Vec<PathBuf>> {
    fn collect(dir: &Path, files: &mut Vec<PathBuf>) -> KernelResult<()> {
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if path.is_dir() {
                collect(&path, files)?;
            } else {
                files.push(path);
            }
        }
        Ok(())
    }
    let root = url
        .to_file_path()
        .map_err(|()| KernelError::generic("Table URL is not a file URL"))?;
    let mut files = Vec::new();
    collect(&root, &mut files)?;
    files.sort();
    Ok(files)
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

/// Writes `file` as a parquet file with one nullable `id` column that holds `ids`.
fn write_ids_of(file: &Path, ids: &[i64]) -> KernelResult<()> {
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "id",
        ArrowDataType::Int64,
        true,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from(ids.to_vec()))],
    )?;
    let out = std::fs::File::create(file).map_err(KernelError::from)?;
    let mut writer = ArrowWriter::try_new(out, schema, None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

/// Creates the base table of [`base_table`], and writes the data file `f` with ten rows. Row `i`
/// holds `id = i`.
fn base_table_with_rows(
    engine: &SyncEngine,
    executor: &ScopedSyncPlanExecutor,
) -> Result<(Url, TempDir)> {
    let (url, dir) = base_table(engine, executor)?;
    write_ids_of(&dir.path().join("f"), &(0..10).collect::<Vec<i64>>())?;
    Ok((url, dir))
}

/// The `stats` JSON of a file of `records` rows, whose `id` ranges from `min` to `max`.
fn id_stats(records: i64, min: i64, max: i64) -> String {
    json!({
        "numRecords": records,
        "minValues": {"id": min},
        "maxValues": {"id": max},
        "nullCount": {"id": 0},
    })
    .to_string()
}

/// T's reads: `id IN (5, 7)` over the read files {`f`}.
fn t_reads(executor: &dyn ScopedPlanExecutor) -> KernelResult<Reads> {
    let read_files =
        PlanBuilder::values(FILE_ID_SCHEMA.clone(), vec![vec!["f".into()]])?.build()?;
    Ok(Reads {
        predicate: Some(Arc::new(Predicate::or(
            Predicate::eq(col!("id"), lit(5i64)),
            Predicate::eq(col!("id"), lit(7i64)),
        ))),
        files: Some(executor.execute_and_retain("read_files", read_files)?),
        ..Default::default()
    })
}

#[test]
fn winner_delete_rows_select_dynamic_scan_rows_by_row_index() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table_with_rows(&engine, &executor)?;
    let conflicted = conflict_for(
        &url,
        &engine,
        &executor,
        &scenario_spec(Scenario::DeletesInTwoFiles)?,
    )?;

    let deleted = changed_rows_of_file(&conflicted, &executor, &url, "f", None)?;
    assert_eq!(deleted, vec![(Some(3), Some(3)), (Some(8), Some(8))]);
    Ok(())
}

#[test]
fn changed_rows_of_file_keep_the_rows_that_match_the_predicate() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table_with_rows(&engine, &executor)?;
    let conflicted = conflict_for(
        &url,
        &engine,
        &executor,
        &scenario_spec(Scenario::DeletesInTwoFiles)?,
    )?;

    let predicate = Predicate::eq(col!("id"), lit(8i64));
    let changed = changed_rows_of_file(&conflicted, &executor, &url, "f", Some(predicate))?;
    assert_eq!(changed, vec![(Some(8), Some(8))]);
    Ok(())
}

/// A conflicting row delete commits through `commit_declarative`, and `file_conflicts` reports the
/// winner's change to `f`.
#[rstest]
#[case::winner_deletes_other_rows(Scenario::DeletesInTwoFiles)]
#[case::winner_deletes_a_staged_row(Scenario::OverlapsTheDelete)]
fn row_delete_commit_reports_the_winner_change_in_file_conflicts(
    #[case] scenario: Scenario,
) -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let spec = scenario_spec(scenario)?;
    let txn = stage_t(&url, &engine, &executor, spec.t_removes_g)?;
    write_winners(&url, &spec.winners);

    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;

    assert_eq!(conflicted.conflict_version(), CONFLICT_VERSION);
    let file_conflicts = conflicted.file_conflicts(&executor)?;
    assert_eq!(
        read_file_conflicts(
            &executor,
            PlanBuilder::relation_source(file_conflicts).build()?
        )?,
        spec.file_conflicts
    );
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
    let detected = conflict_summary(detect_conflicts(&conflicted, &executor)?);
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
    let txn = stage_t(&url, &engine, &executor, false)?;
    let metadata = metadata_action("test-table", &schema_ref! { nullable "id": LONG }, 0);
    let metadata = serde_json::to_value(metadata).unwrap();
    write_winners(
        &url,
        &[(CONFLICT_VERSION, vec![commit_info(None), metadata])],
    );
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;
    let detected = conflict_summary(detect_conflicts(&conflicted, &executor)?);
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
    let txn = stage_t(&url, &engine, &executor, false)?;
    let conflict_version = 4;
    let blind_append = json!({"commitInfo": {"operation": "WRITE", "isBlindAppend": true}});
    write_winners(
        &url,
        &[(
            conflict_version,
            vec![blind_append, add_json("h", None, true)],
        )],
    );
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;
    assert_eq!(detect_conflicts(&conflicted, &executor)?, None);
    Ok(())
}

/// The actions of a winner that removes `g` and adds it with a deletion vector that can't load.
/// The inline vector declares one row, but its bitmap holds two, so loading it fails.
fn winner_with_unreadable_dv() -> Result<Vec<Value>> {
    let valid = inline_dv(&[0, 1])?;
    let unreadable = DeletionVectorDescriptor::try_new(
        DeletionVectorStorageType::Inline,
        valid.path_or_inline_dv,
        None,
        valid.size_in_bytes,
        1,
    )?;
    Ok(vec![
        commit_info(None),
        remove_json("g", None, true),
        add_json("g", Some(&unreadable), true),
    ])
}

/// The metadata rule reports a conflict at winner 3 before winner 4's deletion vector is read.
#[test]
fn metadata_conflict_comes_before_an_unreadable_winner_file() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let txn = stage_t(&url, &engine, &executor, false)?;
    let metadata = metadata_action("test-table", &schema_ref! { nullable "id": LONG }, 0);
    let metadata = serde_json::to_value(metadata).unwrap();
    write_winners(
        &url,
        &[
            (CONFLICT_VERSION, vec![commit_info(None), metadata]),
            (CONFLICT_VERSION + 1, winner_with_unreadable_dv()?),
        ],
    );
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;
    let detected = conflict_summary(detect_conflicts(&conflicted, &executor)?);
    let expected = (
        CONFLICT_VERSION,
        Some("WRITE".to_string()),
        ConflictKind::Winner(WinnerRule::MetadataChanged),
    );
    assert_eq!(detected, Some(expected));
    Ok(())
}

/// Under SnapshotIsolation, `detect_conflicts` returns `Unsupported` before it reads the winner's
/// deletion vector.
#[test]
fn snapshot_isolation_is_unsupported_before_an_unreadable_winner_file() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    // The base table ends at version 2, so the isolation level is set at version 3.
    write_isolation_level(&url, 3, Some("SnapshotIsolation"))?;
    let txn = stage_t(&url, &engine, &executor, false)?;
    write_winners(&url, &[(4, winner_with_unreadable_dv()?)]);
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;
    let err = detect_conflicts(&conflicted, &executor).unwrap_err();
    assert!(
        matches!(err.without_backtrace(), KernelError::Unsupported(_)),
        "unexpected error: {err}"
    );
    Ok(())
}

/// The `(version, file_id)` rows of the read-delete check of `conflicted`, sorted.
fn read_delete_rows(
    executor: &dyn ScopedPlanExecutor,
    conflicted: &ConflictedTransaction<UpdateTable, Declarative>,
) -> Result<Vec<(i64, String)>> {
    let plan = read_delete(conflicted, executor)?.build()?;
    let mut rows = Vec::new();
    for batch in execute_batches(executor, plan)? {
        let versions = longs(&batch, "version");
        let file_ids = strings(&batch, "file_id");
        for row in 0..batch.num_rows() {
            rows.push((versions[row].unwrap(), file_ids[row].clone().unwrap()));
        }
    }
    rows.sort();
    Ok(rows)
}

/// Winner 3 rewrites `f` into `h` and copies its rows. Winner 4 updates the deletion vector of
/// `h`. T reads `f`, so T's read files are `f` and `h`, and winner 4 deletes a row of `h`.
/// Winner 3 removes `f`, and winner 4 updates the deletion vector of `h`. Both are read-delete
/// rows, so `read_delete` lists `(3, f)` and `(4, h)`.
#[test]
fn read_files_grow_when_a_winner_rewrites_a_read_file_and_copies_rows() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let rewrite = vec![
        commit_info(None),
        remove_json("f", Some(&inline_dv(&[2])?), true),
        add_with_stats("h", stats_for("id", 0, 4), true),
    ];
    let winners = [(3, rewrite), (4, dv_delete_winner("h", None, &[1], false)?)];
    let txn = stage_t(&url, &engine, &executor, false)?;
    write_winners(&url, &winners);
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;

    let mut read_files = file_ids(&executor, conflicted.txn_read_files(&executor)?)?;
    read_files.sort();
    assert_eq!(read_files, vec!["f", "h"]);
    let row_changes = conflicted.winner_row_changes(&executor)?;
    assert_eq!(
        row_change_rows(
            &executor,
            PlanBuilder::relation_source(row_changes).build()?
        )?,
        vec![
            row_change(3, "f", "delete", None),
            row_change(4, "h", "delete", Some(1)),
        ]
    );
    let detected = conflict_summary(detect_conflicts(&conflicted, &executor)?);
    let expected = (
        CONFLICT_VERSION,
        Some("WRITE".to_string()),
        ConflictKind::Occ(OccCheck::ReadAppend),
    );
    assert_eq!(detected, Some(expected));
    assert_eq!(
        read_delete_rows(&executor, &conflicted)?,
        vec![(3, "f".to_string()), (4, "h".to_string())]
    );
    Ok(())
}

/// Winner 3 rewrites `f` and adds `h`, and winner 4 updates the deletion vector of `h`. Winner 3
/// also updates the deletion vector of `g`, which T did not read. `h` joins T's read files unless
/// winner 3 sets `noRowsCopied` to true. Only an add of a rewriter joins, so `g` never does.
#[rstest]
#[case::remove_tag_absent(None, false, true)]
#[case::remove_tag_false(Some("false"), false, true)]
#[case::remove_tag_true(Some("true"), false, false)]
#[case::dv_update_tag_absent(None, true, true)]
#[case::dv_update_tag_false(Some("false"), true, true)]
#[case::dv_update_tag_true(Some("true"), true, false)]
fn read_files_grow_through_a_rewrite_unless_it_copies_no_rows(
    #[case] no_rows_copied: Option<&str>,
    #[case] dv_update: bool,
    #[case] grows: bool,
) -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let mut rewrite = vec![
        commit_info(no_rows_copied.map(|value| json!({"noRowsCopied": value}))),
        remove_json("f", Some(&inline_dv(&[2])?), true),
    ];
    if dv_update {
        rewrite.push(add_json("f", Some(&inline_dv(&[2, 3])?), true));
    }
    rewrite.push(add_with_stats("h", stats_for("id", 0, 4), true));
    rewrite.push(remove_json("g", None, true));
    rewrite.push(add_json("g", Some(&inline_dv(&[0])?), true));
    let winners = [(3, rewrite), (4, dv_delete_winner("h", None, &[1], false)?)];
    let txn = stage_t(&url, &engine, &executor, false)?;
    write_winners(&url, &winners);
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;

    let mut read_files = file_ids(&executor, conflicted.txn_read_files(&executor)?)?;
    read_files.sort();
    let expected = if grows { vec!["f", "h"] } else { vec!["f"] };
    assert_eq!(read_files, expected);
    Ok(())
}

/// Winner 3 rewrites `f` into `h` and copies its rows. Winner 4 rewrites `h` into `k` and copies
/// its rows. Winner 5 updates the deletion vector of `k`. Each round adds one file, so the set
/// needs two rounds to reach `f`, `h` and `k`.
#[test]
fn read_files_grow_through_a_chain_of_rewrites() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let winners = [
        (
            3,
            vec![
                commit_info(None),
                remove_json("f", Some(&inline_dv(&[2])?), true),
                add_with_stats("h", stats_for("id", 0, 4), true),
            ],
        ),
        (
            4,
            vec![
                commit_info(None),
                remove_json("h", None, true),
                add_with_stats("k", stats_for("id", 0, 4), true),
            ],
        ),
        (5, dv_delete_winner("k", None, &[1], false)?),
    ];
    let txn = stage_t(&url, &engine, &executor, false)?;
    write_winners(&url, &winners);
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;

    let mut read_files = file_ids(&executor, conflicted.txn_read_files(&executor)?)?;
    read_files.sort();
    assert_eq!(read_files, vec!["f", "h", "k"]);
    let row_changes = conflicted.winner_row_changes(&executor)?;
    assert_eq!(
        row_change_rows(
            &executor,
            PlanBuilder::relation_source(row_changes).build()?
        )?,
        vec![
            row_change(3, "f", "delete", None),
            row_change(4, "h", "delete", None),
            row_change(5, "k", "delete", Some(1)),
        ]
    );
    Ok(())
}

/// T's two scans both return `f`. Winner 3 rewrites `f` into `h` and copies its rows, so `h`
/// joins T's read files, and the duplicate `f` counts once.
#[test]
fn read_files_grow_when_t_lists_a_read_file_twice() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let mut txn = declarative_append(&url, &engine)?;
    let plan = PlanBuilder::values(
        FILE_ID_SCHEMA.clone(),
        vec![vec!["f".into()], vec!["f".into()]],
    )?
    .build()?;
    txn.reads(Reads {
        predicate: None,
        files: Some(executor.execute_and_retain("read_files", plan)?),
        whole_table: false,
        ..Default::default()
    });
    let rewrite = vec![
        commit_info(None),
        remove_json("f", Some(&inline_dv(&[2])?), true),
        add_with_stats("h", stats_for("id", 0, 4), true),
    ];
    let conflicted = conflict_after_winners(&url, &engine, &executor, txn, &[(3, rewrite)])?;

    let mut read_files = file_ids(&executor, conflicted.txn_read_files(&executor)?)?;
    read_files.sort();
    assert_eq!(read_files, vec!["f", "h"]);
    Ok(())
}

/// A T whose scan returned no file has no read files, and no winner can grow the set.
#[test]
fn read_files_of_a_scan_with_no_file_are_empty() -> Result<()> {
    let (url, _dir) = create_test_table(&[])?;
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let mut txn = declarative_append(&url, &engine)?;
    let plan = PlanBuilder::values(FILE_ID_SCHEMA.clone(), Vec::new())?.build()?;
    txn.reads(Reads {
        predicate: None,
        files: Some(executor.execute_and_retain("read_files", plan)?),
        whole_table: false,
        ..Default::default()
    });
    // The winner rewrites `a.parquet`, which T did not read, and adds `h`. Its add stays out.
    let winners = [(
        1,
        vec![
            commit_info(None),
            remove_json("a.parquet", None, true),
            add_json("h", None, true),
        ],
    )];
    let conflicted = conflict_after_winners(&url, &engine, &executor, txn, &winners)?;

    let read_files = conflicted.txn_read_files(&executor)?;
    assert_eq!(file_ids(&executor, read_files)?, Vec::<String>::new());
    Ok(())
}

#[test]
fn file_level_plans_give_the_base_rows_on_deletes_in_two_files() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let spec = scenario_spec(Scenario::DeletesInTwoFiles)?;
    let conflicted = conflict_for(&url, &engine, &executor, &spec)?;

    // Winner 2 of `DeletesInTwoFiles`, at version 4, adds a deletion vector to `g`, which T
    // doesn't read. Read-append still lists it.
    let read_append = FileLevelChecks.read_append(&conflicted, &executor)?;
    assert_eq!(
        version_file_rows(&executor, read_append)?,
        vec![(3, "f".to_string()), (4, "g".to_string())]
    );
    let read_delete = FileLevelChecks.read_delete(&conflicted, &executor)?;
    assert_eq!(
        version_file_rows(&executor, read_delete)?,
        vec![(3, "f".to_string())]
    );
    let DeleteDelete { violations, merges } =
        FileLevelChecks.delete_delete(&conflicted, &executor)?;
    assert!(merges.is_none());
    assert_eq!(
        version_file_rows(&executor, violations)?,
        vec![(3, "f".to_string())]
    );
    Ok(())
}

#[rstest]
#[case::deletes_in_two_files(Scenario::DeletesInTwoFiles)]
#[case::two_deletes_of_one_file(Scenario::TwoDeletesOfOneFile)]
#[case::restores_a_row(Scenario::RestoresARow)]
#[case::t_also_removes_a_file(Scenario::TAlsoRemovesAFile)]
fn delete_delete_violations_cover_every_file_conflict(#[case] scenario: Scenario) -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    let conflicted = conflict_for(&url, &engine, &executor, &scenario_spec(scenario)?)?;

    let file_conflicts = version_file_rows(
        &executor,
        PlanBuilder::relation_source(conflicted.file_conflicts(&executor)?),
    )?;
    assert!(!file_conflicts.is_empty());
    let DeleteDelete { violations, merges } =
        FileLevelChecks.delete_delete(&conflicted, &executor)?;
    assert!(merges.is_none());
    let violations = version_file_rows(&executor, violations)?;
    for row in &file_conflicts {
        assert!(
            violations.contains(row),
            "file conflict {row:?} is not a violation"
        );
    }
    Ok(())
}

#[test]
fn file_level_checks_fail_a_rewrite_without_reads_like_base_detection() -> Result<()> {
    let engine = SyncEngine::new();
    let executor = SyncPlanExecutor::default().get_scoped();
    let (url, _dir) = base_table(&engine, &executor)?;
    // T deletes rows of `f` and reads nothing, so it has no read files and no read predicate.
    let mut txn = declarative_append(&url, &engine)?;
    txn.ack_row_tracking_preservation();
    txn.delete_rows_ref(stage_deleted_rows(&executor, "f", &[5, 7])?);
    write_winners(&url, &scenario_spec(Scenario::DeletesInTwoFiles)?.winners);
    let conflicted = into_conflicted(txn.commit_declarative(&engine, &executor)?)?;

    let message = "must pass the files that it read";
    assert_result_error_with_message(detect_conflicts(&conflicted, &executor), message);
    assert_result_error_with_message(FileLevelChecks.read_append(&conflicted, &executor), message);
    assert_result_error_with_message(FileLevelChecks.read_delete(&conflicted, &executor), message);
    assert_result_error_with_message(
        FileLevelChecks.delete_delete(&conflicted, &executor),
        message,
    );
    Ok(())
}
