//! The merged domains of a declarative rebase: the rows of [`ConflictChecks::merge_domains`],
//! their checks, and the application of their values to T.

use std::collections::HashSet;
use std::sync::LazyLock;

use super::checked_plan;
use crate::actions::DomainMetadata;
use crate::engine_data::{GetData, RowVisitor, TypedGetData as _};
use crate::expressions::ColumnName;
use crate::plans::{Operation, ScopedPlanExecutor};
use crate::schema::{ColumnNamesAndTypes, DataType};
use crate::transaction::TransactionState;
use crate::transaction::conflict_view::ConflictView;
use crate::transaction::occ::visit_batches;
use crate::transaction::rebase::{ConflictChecks, MERGED_DOMAINS_SCHEMA};
use crate::{KernelError, KernelResult};

/// The prefix of the domains that Kernel owns. A `merge_domains` plan can't merge them.
const SYSTEM_DOMAIN_PREFIX: &str = "delta.";

/// The rows of `merge_domains`, read on the driver as `(domain, configuration)`.
///
/// A missing plan and an empty plan both merge no domain.
pub(super) fn read_merged_domains(
    view: &dyn ConflictView,
    checks: &dyn ConflictChecks,
    ex: &dyn ScopedPlanExecutor,
) -> KernelResult<Vec<(String, String)>> {
    let Some(plan) = checks.merge_domains(view, ex)? else {
        return Ok(Vec::new());
    };
    let plan = checked_plan("merge_domains", plan, &MERGED_DOMAINS_SCHEMA)?.build()?;
    let rows = ex.execute_op(Operation::QueryPlan(plan))?;
    Ok(visit_batches::<MergedDomainsVisitor>(rows)?.0)
}

/// The merged domains that `check_winners` exempts from `DomainConflict`. They are checked by
/// [`ensure_merged_domains`] first, so no winner removes one of them.
pub(super) fn exempt_domains(merged: &[(String, String)]) -> HashSet<String> {
    merged.iter().map(|(domain, _)| domain.clone()).collect()
}

/// Returns an error when a merged domain is a `delta.*` domain, appears twice, or is not in
/// [`mergeable_domains`].
pub(super) fn ensure_merged_domains(
    view: &dyn ConflictView,
    merged: &[(String, String)],
) -> KernelResult<()> {
    let mergeable = mergeable_domains(view);
    let mut seen = HashSet::new();
    for (domain, _) in merged {
        if domain.starts_with(SYSTEM_DOMAIN_PREFIX) {
            return Err(KernelError::invalid_transaction_state(format!(
                "ConflictChecks::merge_domains merges the system domain '{domain}'"
            )));
        }
        if !seen.insert(domain.as_str()) {
            return Err(KernelError::invalid_transaction_state(format!(
                "ConflictChecks::merge_domains merges domain '{domain}' more than once"
            )));
        }
        if !mergeable.contains(domain.as_str()) {
            let reason = if a_winner_removes(view, domain) {
                "a winner removes"
            } else {
                "T and a winner do not both set"
            };
            return Err(KernelError::invalid_transaction_state(format!(
                "ConflictChecks::merge_domains merges domain '{domain}', which {reason}"
            )));
        }
    }
    Ok(())
}

/// Sets the configuration of each merged domain in `state` to its merged value. T stages each
/// merged domain, which [`ensure_merged_domains`] checks.
pub(super) fn apply_merged_domains(
    state: &mut TransactionState,
    merged: Vec<(String, String)>,
) -> KernelResult<()> {
    for (domain, configuration) in merged {
        let staged = state
            .user_domain_metadata_additions
            .iter_mut()
            .find(|metadata| metadata.domain() == domain)
            .ok_or_else(|| {
                KernelError::internal_error(format!(
                    "The rebased transaction has no domain metadata for '{domain}'"
                ))
            })?;
        *staged = DomainMetadata::new(domain, configuration);
    }
    Ok(())
}

/// Returns the domains that T sets and that a winner writes, when no winner removes them.
fn mergeable_domains(view: &dyn ConflictView) -> HashSet<&str> {
    let winner_domains = view
        .winner_facts()
        .iter()
        .flat_map(|winner| winner.domains.iter());
    let written: HashSet<&str> = winner_domains
        .clone()
        .filter(|domain| !domain.removed)
        .map(|domain| domain.domain.as_str())
        .collect();
    let removed: HashSet<&str> = winner_domains
        .filter(|domain| domain.removed)
        .map(|domain| domain.domain.as_str())
        .collect();
    view.txn()
        .domain_changes()
        .iter()
        .filter(|change| change.configuration().is_some())
        .map(|change| change.domain())
        .filter(|domain| written.contains(domain) && !removed.contains(domain))
        .collect()
}

/// Whether a winner removes `domain`.
fn a_winner_removes(view: &dyn ConflictView, domain: &str) -> bool {
    view.winner_facts()
        .iter()
        .flat_map(|winner| winner.domains.iter())
        .any(|change| change.removed && change.domain == domain)
}

/// Keeps each `(domain, configuration)` row of `merge_domains`.
#[derive(Default)]
struct MergedDomainsVisitor(Vec<(String, String)>);

impl RowVisitor for MergedDomainsVisitor {
    fn selected_column_names_and_types(&self) -> (&'static [ColumnName], &'static [DataType]) {
        static COLUMNS: LazyLock<ColumnNamesAndTypes> =
            LazyLock::new(|| MERGED_DOMAINS_SCHEMA.leaves(None));
        COLUMNS.as_ref()
    }

    fn visit<'a>(&mut self, row_count: usize, getters: &[&'a dyn GetData<'a>]) -> KernelResult<()> {
        let [domain, configuration] = getters else {
            return Err(KernelError::internal_error(format!(
                "Unexpected merged domain getter count {}",
                getters.len()
            )));
        };
        for row in 0..row_count {
            let domain: Option<String> = domain.get_opt(row, "domain")?;
            let configuration: Option<String> = configuration.get_opt(row, "configuration")?;
            let (Some(domain), Some(configuration)) = (domain, configuration) else {
                return Err(KernelError::invalid_transaction_state(
                    "ConflictChecks::merge_domains returns a NULL domain or configuration",
                ));
            };
            self.0.push((domain, configuration));
        }
        Ok(())
    }
}
