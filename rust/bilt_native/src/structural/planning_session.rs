//! Request ownership for structural discovery and execution planning.
//! Python supplies child models, symbolic verdicts, and execution feedback.

use super::candidate_search::{canonical, Edge};
use super::dependency_plan;
use super::forward_producers::ForwardHints;
use super::settlement::{PlannedBlock, RouteRequest};
use super::{
    NativeCandidateSearch, NativeExpandedIncidence, NativeForwardProducers, NativeIncidence,
    NativeLocalCandidateSearch, NativeStructuralExpansion, NativeTargetSettlement,
};
use crate::structural::expanded_incidence::RowDirection;
use indexmap::IndexMap;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type QualifiedAssignment = (usize, usize, String);
type QualifiedBlock = (Vec<QualifiedAssignment>, bool);
type LocalProgress = (
    Option<RouteRequest>,
    Vec<PlannedBlock>,
    Option<usize>,
    Vec<usize>,
);
pub(super) type ExpandedPlan = (Vec<QualifiedBlock>, Option<String>, bool, Vec<String>);

/// Keep the ranked source rows attached to the candidate that exposed them.
#[pyclass(frozen, module = "bilt._native")]
pub(crate) struct NativeLocalMatching {
    // Preserve match order for iteration and original row IDs for settlement.
    sources: IndexMap<usize, usize>,
}

#[pymethods]
impl NativeLocalMatching {
    #[new]
    fn new(assignments: Vec<Edge>) -> PyResult<Self> {
        let count = assignments.len();
        let sources: IndexMap<_, _> = assignments.into_iter().collect();
        if sources.len() != count {
            return Err(PyValueError::new_err(
                "Settlement candidate has duplicate outputs.",
            ));
        }
        Ok(Self { sources })
    }

    fn source(&self, output: usize) -> Option<usize> {
        self.sources.get(&output).copied()
    }

    fn outputs(&self) -> Vec<usize> {
        self.sources.keys().copied().collect()
    }

    fn __len__(&self) -> usize {
        self.sources.len()
    }
}

#[pyclass(module = "bilt._native")]
pub(crate) struct NativePlanningSession {
    root: NativeIncidence,
    available: Vec<String>,
    supplied: Vec<usize>,
    scope: Option<Py<NativeStructuralExpansion>>,
    incidence: Option<NativeExpandedIncidence>,
    forward: Option<NativeForwardProducers>,
    preferred: Option<NativeForwardProducers>,
    local_search: Option<NativeLocalCandidateSearch>,
    preferred_search: Option<NativeLocalCandidateSearch>,
    expanded_search: Option<NativeCandidateSearch>,
    settlement: Option<NativeTargetSettlement>,
    completed_resolution_entries: usize,
}

#[pymethods]
impl NativePlanningSession {
    #[new]
    fn new(root: &NativeIncidence, available: Vec<String>) -> Self {
        let supplied = available
            .iter()
            .filter_map(|name| root.topology.attribute_rank(name))
            .collect();
        Self {
            root: NativeIncidence {
                topology: root.topology.clone(),
            },
            available,
            supplied,
            scope: None,
            incidence: None,
            forward: None,
            preferred: None,
            local_search: None,
            preferred_search: None,
            expanded_search: None,
            settlement: None,
            completed_resolution_entries: 0,
        }
    }

    fn start_scope(
        &mut self,
        py: Python<'_>,
        output: String,
    ) -> PyResult<Py<NativeStructuralExpansion>> {
        let scope = Py::new(
            py,
            NativeStructuralExpansion::new(&self.root, self.available.clone(), output)?,
        )?;
        self.scope = Some(scope.clone_ref(py));
        self.incidence = None;
        self.forward = None;
        self.preferred = None;
        self.expanded_search = None;
        Ok(scope)
    }

    fn validation_issues(
        &mut self,
        py: Python<'_>,
        output: &str,
    ) -> PyResult<(Vec<usize>, Vec<String>)> {
        self.incidence(py)?.validation_issues(output)
    }

    fn coupled_ancestors(
        &mut self,
        py: Python<'_>,
        output: &str,
    ) -> PyResult<Vec<Vec<(String, usize)>>> {
        Ok(self.incidence(py)?.coupled_ancestors(output))
    }

    /// None starts an inference pass; subsequent calls accept the
    /// equations approved by Python's symbolic block classifier.
    fn advance_hints(
        &mut self,
        py: Python<'_>,
        well_determined: bool,
        accepted: Option<Vec<(String, usize)>>,
    ) -> PyResult<ForwardHints> {
        if accepted.is_none() {
            let forward = if well_determined {
                self.incidence(py)?.forward_producers(true)
            } else if let Some(incidence) = &self.incidence {
                incidence.forward_producers(false)
            } else {
                self.scope(py)?.forward_producers()?.ok_or_else(|| {
                    PyValueError::new_err("Producer hints require a completed scope.")
                })?
            };
            *self.producers(well_determined) = Some(forward);
        }
        let forward = self
            .producers(well_determined)
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("No producer inference is active."))?;
        if let Some(accepted) = accepted {
            forward.accept(accepted)?;
        }
        Ok(forward.propagate())
    }

    fn preferred_child_boundaries(
        &self,
        py: Python<'_>,
        output: &str,
    ) -> PyResult<Vec<(String, Vec<String>)>> {
        let Some(forward) = &self.preferred else {
            return Ok(Vec::new());
        };
        Ok(self.scope(py)?.preferred_child_boundaries(forward, output))
    }

    fn start_local_search(
        &mut self,
        py: Python<'_>,
        target: Option<usize>,
        preferred: bool,
    ) -> PyResult<()> {
        let scope = self.scope.as_ref().map(|scope| scope.borrow(py));
        let forward = if preferred {
            &self.preferred
        } else {
            &self.forward
        };
        let candidates = self.root.start_local_search(
            self.supplied.clone(),
            target,
            scope.as_deref().zip(forward.as_ref()),
        )?;
        drop(scope);
        *self.local(preferred) = Some(candidates);
        Ok(())
    }

    fn next_local_candidate(
        &mut self,
        preferred: bool,
        rejected: Vec<Edge>,
    ) -> PyResult<Option<NativeLocalMatching>> {
        self.local(preferred)
            .as_mut()
            .and_then(|search| search.next_candidate(rejected))
            .map(NativeLocalMatching::new)
            .transpose()
    }

    fn start_plan(
        &mut self,
        matching: &NativeLocalMatching,
        targets: Vec<usize>,
        boundaries: Vec<(usize, Vec<usize>)>,
        options: (bool, Option<usize>),
        inputs_only: bool,
    ) -> PyResult<LocalProgress> {
        let rows = self
            .root
            .topology
            .settlement_rows(&matching.sources, &self.root.topology.self_reading_rows())
            .map_err(PyValueError::new_err)?;
        let settlement = NativeTargetSettlement::new(
            rows,
            self.supplied.clone(),
            targets,
            boundaries,
            options.0,
            options.1,
        )?;
        if let Some(previous) = self.settlement.replace(settlement) {
            self.completed_resolution_entries += previous.resolution_entries();
        }
        self.plan_progress(inputs_only)
    }

    fn resume_plan(
        &mut self,
        inputs: Option<Vec<usize>>,
        inputs_only: bool,
    ) -> PyResult<LocalProgress> {
        self.settlement_mut()?.resume_child_route(inputs)?;
        self.plan_progress(inputs_only)
    }

    fn resolution_entries(&self) -> usize {
        self.completed_resolution_entries
            + self
                .settlement
                .as_ref()
                .map_or(0, NativeTargetSettlement::resolution_entries)
    }

    fn start_expanded_search(&mut self, py: Python<'_>, output: &str) -> PyResult<()> {
        let incidence = self.incidence(py)?;
        let attribute = incidence
            .attributes
            .binary_search_by(|name| name.as_str().cmp(output))
            .ok();
        self.expanded_search =
            match attribute.and_then(|id| incidence.well_determined().0.binary_search(&id).ok()) {
                Some(target) => Some(NativeCandidateSearch::from_graph(
                    incidence.indexed_matching_graph()?,
                    Some(target),
                )),
                None => None,
            };
        Ok(())
    }

    #[pyo3(signature = (rejected, *, inputs_only=false))]
    fn next_expanded_plan(
        &mut self,
        py: Python<'_>,
        rejected: Vec<Edge>,
        inputs_only: bool,
    ) -> Option<ExpandedPlan> {
        let incidence = self.incidence.as_ref()?;
        let search = self.expanded_search.as_mut()?;
        let (attributes, rows) = incidence.well_determined();
        let failed = rejected
            .into_iter()
            .filter_map(|(attribute, offset)| {
                let attribute_node = attributes.binary_search(&attribute).ok()?;
                let row_node = rows
                    .binary_search(&incidence.attributes.len().checked_add(offset)?)
                    .ok()?;
                Some(canonical((attribute_node, attributes.len() + row_node)))
            })
            .collect();
        let target = attributes[search.target()?];
        let (_, matching) = search.advance(&failed)?;
        let mut sources = vec![None; incidence.attributes.len()];
        let mut dependencies = vec![None; sources.len()];
        for &(first, second) in matching {
            let (attribute, row) = (first.min(second), first.max(second));
            let id = attributes[attribute];
            let source = rows[row - attributes.len()] - incidence.attributes.len();
            let row = &incidence.rows[source];
            let reads_output = matches!(
                row.direction,
                RowDirection::Transform {
                    reads_output: true,
                    ..
                }
            );
            sources[id] = Some(source);
            dependencies[id] = Some(
                row.attributes
                    .iter()
                    .copied()
                    .filter(|&input| input != id || reads_output)
                    .collect(),
            );
        }
        let (blocks, missing) = dependency_plan(&dependencies, &[], &[target]);
        let source = |id: usize| sources[id].expect("ordered expanded source");
        let required = if inputs_only && missing.is_none() {
            let rows = blocks.iter().flat_map(|(ids, _)| ids).copied().map(source);
            self.scope.as_ref()?.borrow(py).required_inputs(rows)
        } else {
            Vec::new()
        };
        Some((
            blocks
                .into_iter()
                .filter(|(_, cyclic)| !inputs_only || *cyclic)
                .map(|(ids, cyclic)| {
                    let steps = ids
                        .into_iter()
                        .map(|id| (id, source(id), incidence.attributes[id].clone()))
                        .collect();
                    (steps, cyclic)
                })
                .collect(),
            missing.map(|id| incidence.attributes[id].clone()),
            sources[target].is_some(),
            required,
        ))
    }
}

impl NativePlanningSession {
    fn scope<'a>(&'a self, py: Python<'a>) -> PyResult<PyRef<'a, NativeStructuralExpansion>> {
        self.scope
            .as_ref()
            .map(|scope| scope.borrow(py))
            .ok_or_else(|| PyValueError::new_err("No structural scope is active."))
    }

    fn incidence(&mut self, py: Python<'_>) -> PyResult<&NativeExpandedIncidence> {
        if self.incidence.is_none() {
            let incidence = self.scope(py)?.incidence()?;
            self.incidence = Some(incidence);
        }
        Ok(self
            .incidence
            .as_ref()
            .expect("scope incidence was established"))
    }

    fn producers(&mut self, preferred: bool) -> &mut Option<NativeForwardProducers> {
        if preferred {
            &mut self.preferred
        } else {
            &mut self.forward
        }
    }

    fn local(&mut self, preferred: bool) -> &mut Option<NativeLocalCandidateSearch> {
        if preferred {
            &mut self.preferred_search
        } else {
            &mut self.local_search
        }
    }

    fn plan_progress(&mut self, inputs_only: bool) -> PyResult<LocalProgress> {
        let settlement = self.settlement_mut()?;
        if let Some(action) = settlement.next_action()? {
            return Ok((Some(action), Vec::new(), None, Vec::new()));
        }
        let (blocks, missing, required) = settlement.ordered_blocks(inputs_only);
        Ok((None, blocks, missing, required))
    }

    fn settlement_mut(&mut self) -> PyResult<&mut NativeTargetSettlement> {
        self.settlement
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("No target settlement is active."))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structural::expanded_incidence::ExpandedIncidenceRow;

    #[test]
    fn local_matching_preserves_order_and_shared_sources_for_sparse_ranks() {
        let matching = NativeLocalMatching::new(vec![(9, 0), (2, 7), (4, 0)]).unwrap();
        assert_eq!(matching.outputs(), [9, 2, 4]);
        assert_eq!(matching.source(9), Some(0));
        assert_eq!(matching.source(2), Some(7));
        assert_eq!(matching.source(4), Some(0));
        assert_eq!(matching.source(3), None);
        assert_eq!(matching.source(usize::MAX), None);
    }

    #[test]
    fn local_matching_rejects_duplicate_outputs_before_indexing_can_hide_them() {
        assert!(NativeLocalMatching::new(vec![(2, 1), (2, 4)]).is_err());
    }

    #[test]
    fn qualified_inputs_include_acyclic_reads_but_exclude_unselected_rows() {
        // The final consumer shares p with the coupled block. A downstream
        // equation also touches x, but only that equation reads unused.
        let names = [
            "p", "q", "x", "y", "result", "bias", "unused", "side", "", "", "", "",
        ];
        let root = NativeIncidence::new(
            names.len(),
            (0..8).collect(),
            vec![
                (8, vec![0, 2, 3], None, false),
                (9, vec![1, 2, 3], None, false),
                (10, vec![0, 2, 4, 5], Some(4), false),
                (11, vec![2, 6, 7], None, false),
            ],
            Some(
                names
                    .iter()
                    .enumerate()
                    .map(|(id, name)| (name.to_string(), id))
                    .collect(),
            ),
            vec![],
        )
        .unwrap();
        let supplied = ["p", "q", "bias", "unused"].map(str::to_owned).into();
        let mut session = NativePlanningSession::new(&root, supplied);
        Python::initialize();
        Python::attach(|py| {
            let scope = session.start_scope(py, "result".into()).unwrap();
            assert_eq!(scope.borrow_mut(py).advance(None), None);
            session.start_expanded_search(py, "result").unwrap();
            let (blocks, missing, matched, inputs) =
                session.next_expanded_plan(py, vec![], true).unwrap();
            assert!(matched);
            assert_eq!(missing, None);
            assert_eq!(inputs, ["bias", "p", "q"]);
            assert_eq!(blocks.len(), 1);
            assert!(blocks[0].1);
            assert_eq!(blocks[0].0.len(), 2);
        });
    }

    #[test]
    fn qualified_retry_uses_full_ids_and_orders_the_coupled_block_first() {
        let root = NativeIncidence::new(0, vec![], vec![], None, vec![]).unwrap();
        let mut session = NativePlanningSession::new(&root, vec![]);
        // An unrelated underdetermined region shifts both the attribute IDs
        // and row offsets relative to the compact matching graph.
        session.incidence = Some(NativeExpandedIncidence::new(
            ["a", "b", "inner.x", "inner.y", "result"]
                .map(str::to_owned)
                .into(),
            vec![
                ExpandedIncidenceRow {
                    attributes: vec![0, 1],
                    direction: RowDirection::Equation,
                },
                ExpandedIncidenceRow {
                    attributes: vec![2, 3],
                    direction: RowDirection::Equation,
                },
                ExpandedIncidenceRow {
                    attributes: vec![2, 3],
                    direction: RowDirection::Equation,
                },
                ExpandedIncidenceRow {
                    attributes: vec![2, 3, 4],
                    direction: RowDirection::Transform {
                        output: Some(4),
                        reads_output: false,
                    },
                },
            ],
        ));

        Python::initialize();
        Python::attach(|py| session.start_expanded_search(py, "result")).unwrap();
        let expected = |x, y| {
            (
                vec![
                    (
                        vec![(2, x, "inner.x".into()), (3, y, "inner.y".into())],
                        true,
                    ),
                    (vec![(4, 3, "result".into())], false),
                ],
                None,
                true,
                vec![],
            )
        };
        let incidence = session.incidence.as_ref().unwrap();
        let compact_pairs = incidence.indexed_matching_graph().unwrap().match_pairs();
        let compact_source = compact_pairs
            .into_iter()
            .map(canonical)
            .find_map(|(attribute, row)| (attribute == 0).then_some(row))
            .unwrap();
        let first_source = compact_source - 2;
        let first = Python::attach(|py| session.next_expanded_plan(py, vec![], false)).unwrap();
        assert_eq!(first, expected(first_source, 3 - first_source));
        assert_eq!(
            Python::attach(|py| session.next_expanded_plan(py, vec![(2, first_source)], false)),
            Some(expected(3 - first_source, first_source))
        );
    }
}
