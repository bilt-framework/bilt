//! Resumable execution search over an indexed, request-local matching graph.
//! Realisation feedback is supplied by the caller between candidates.

use super::NativeMatchingGraph;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::{HashMap, HashSet};

type Edge = (usize, usize);
type LocalRows = HashMap<usize, (usize, Vec<usize>)>;

fn canonical((a, b): Edge) -> Edge {
    (a.min(b), a.max(b))
}

#[pyclass(module = "bilt._native")]
pub(crate) struct NativeCandidateSearch {
    target: Option<usize>,
    pending: Vec<NativeMatchingGraph>,
    visited: HashSet<Vec<Edge>>,
    current: Option<(NativeMatchingGraph, Vec<Edge>)>,
    local_rows: Option<LocalRows>,
}

#[pymethods]
impl NativeCandidateSearch {
    #[new]
    #[pyo3(signature = (graph, target))]
    fn new(graph: &NativeMatchingGraph, target: Option<usize>) -> Self {
        Self {
            target,
            pending: vec![graph.clone()],
            visited: HashSet::new(),
            current: None,
            local_rows: None,
        }
    }

    /// Local rows carry original-operation identity and *all* unknown inputs,
    /// including parameters which are not candidate edges (e.g. transforms).
    /// Expanded search leaves this unset and explores all matched directions.
    fn set_local_rows(&mut self, rows: LocalRows) -> PyResult<()> {
        self.configure_local_rows(rows)
            .map_err(PyValueError::new_err)
    }

    fn next_candidate(&mut self, failed: Vec<Edge>) -> Option<Vec<Edge>> {
        let failed: HashSet<_> = failed.into_iter().map(canonical).collect();
        if let Some((graph, matching)) = self.current.take() {
            let edges = graph.edges();
            if edges.iter().any(|&edge| failed.contains(&canonical(edge))) {
                // Feedback may reject an edge not selected in this matching.
                // Retry the same graph first with every failed direction removed.
                self.pending.push(graph);
            } else {
                for edge in self.branch_edges(&graph, &edges, &matching) {
                    let mut alternative = graph.clone();
                    alternative.drop_edge(edge.0, edge.1);
                    self.pending.push(alternative);
                }
            }
        }
        while let Some(mut graph) = self.pending.pop() {
            for &(a, b) in &failed {
                graph.drop_edge(a, b);
            }
            if self.target.is_some_and(|target| graph.degree(target) == 0) {
                continue;
            }
            let mut signature: Vec<_> = graph.edges().into_iter().map(canonical).collect();
            signature.sort_unstable();
            if !self.visited.insert(signature) {
                continue;
            }
            let matching = graph.match_pairs();
            self.current = Some((graph, matching.clone()));
            return Some(matching);
        }
        None
    }
}

impl NativeCandidateSearch {
    // Keep validation independent of Python so native tests do not link libpython.
    fn configure_local_rows(&mut self, rows: LocalRows) -> Result<(), &'static str> {
        // The sidecar must identify exactly one operation endpoint per edge.
        if self
            .current
            .iter()
            .map(|(graph, _)| graph)
            .chain(&self.pending)
            .any(|graph| {
                graph
                    .edges()
                    .iter()
                    .any(|(a, b)| rows.contains_key(a) == rows.contains_key(b))
            })
        {
            return Err("Invalid local candidate row table.");
        }
        self.local_rows = Some(rows);
        Ok(())
    }

    fn branch_edges(
        &self,
        graph: &NativeMatchingGraph,
        edges: &[Edge],
        matching: &[Edge],
    ) -> Vec<Edge> {
        let Some(rows) = &self.local_rows else {
            let selected: HashSet<_> = matching.iter().copied().map(canonical).collect();
            return edges
                .iter()
                .copied()
                .filter(|&edge| selected.contains(&canonical(edge)))
                .collect();
        };
        let orient = |(a, b): Edge| {
            if rows.contains_key(&a) {
                (b, a)
            } else {
                (a, b)
            }
        };
        let selected: HashMap<_, _> = matching
            .iter()
            .copied()
            .map(|edge| {
                let (attribute, row) = orient(edge);
                (attribute, rows[&row].0)
            })
            .collect();

        // Preserve the original source-identity semantics even if more than
        // one candidate row refers to the same operation.
        let eligible: Vec<_> = edges
            .iter()
            .copied()
            .filter(|&edge| {
                let (attribute, row) = orient(edge);
                selected.get(&attribute) == Some(&rows[&row].0)
            })
            .collect();
        let Some(target) = self.target else {
            return eligible;
        };

        let mut matched_edges = HashMap::new();
        let mut matched_operations = HashMap::new();
        for &edge in &eligible {
            let (attribute, row) = orient(edge);
            matched_edges.insert(attribute, edge);
            matched_operations.insert(row, attribute);
        }

        let mut relevant = HashSet::new();
        let mut visited = HashSet::new();
        let mut pending = vec![target];
        while let Some(attribute) = pending.pop() {
            if !visited.insert(attribute) {
                continue;
            }
            if let Some(&edge) = matched_edges.get(&attribute) {
                relevant.insert(edge);
                let (_, row) = orient(edge);
                pending.extend(
                    rows[&row]
                        .1
                        .iter()
                        .copied()
                        .filter(|&input| input != attribute),
                );
            } else {
                // An unassigned dependency may be incident to a producer
                // currently matched to another output. Free that producer.
                pending.extend(
                    graph
                        .neighbors(attribute)
                        .iter()
                        .filter_map(|row| matched_operations.get(row).copied()),
                );
            }
        }
        // Preserve the stable graph edge order (and hence LIFO branch order).
        eligible
            .into_iter()
            .filter(|edge| relevant.contains(edge))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph(count: usize, edges: Vec<(usize, usize, i128)>) -> NativeMatchingGraph {
        NativeMatchingGraph::from_edges(count, edges).unwrap()
    }

    fn routes(search: &mut NativeCandidateSearch) -> Vec<Vec<Edge>> {
        let mut found = Vec::new();
        while let Some(candidate) = search.next_candidate(vec![]) {
            let mut candidate: Vec<_> = candidate.into_iter().map(canonical).collect();
            candidate.sort_unstable();
            found.push(candidate);
        }
        found
    }

    #[test]
    fn missing_and_isolated_targets_have_no_candidates() {
        let graph = graph(3, vec![(0, 1, 1)]);
        for target in [2, 3] {
            assert!(NativeCandidateSearch::new(&graph, Some(target))
                .next_candidate(vec![])
                .is_none());
        }
    }

    #[test]
    fn retries_failed_directions_and_preserves_original_topology() {
        let graph = graph(3, vec![(0, 1, 2), (0, 2, 1)]);
        let mut search = NativeCandidateSearch::new(&graph, Some(0));
        assert_eq!(
            search
                .next_candidate(vec![])
                .unwrap()
                .into_iter()
                .map(canonical)
                .collect::<Vec<_>>(),
            vec![(0, 1)]
        );
        assert_eq!(
            search
                .next_candidate(vec![(1, 0)])
                .unwrap()
                .into_iter()
                .map(canonical)
                .collect::<Vec<_>>(),
            vec![(0, 2)]
        );
        assert!(search.next_candidate(vec![(0, 1), (0, 2)]).is_none());
        assert_eq!(graph.edges(), vec![(0, 1), (0, 2)]);
        assert!(NativeCandidateSearch::new(&graph, Some(0))
            .next_candidate(vec![(0, 1), (0, 2)])
            .is_none());
    }

    #[test]
    fn local_pruning_ignores_unrelated_edges_but_expanded_search_branches() {
        let graph = graph(4, vec![(0, 2, 1), (1, 3, 1)]);
        let mut local = NativeCandidateSearch::new(&graph, Some(0));
        local
            .configure_local_rows(HashMap::from([(2, (2, vec![])), (3, (3, vec![]))]))
            .unwrap();
        assert_eq!(routes(&mut local), vec![vec![(0, 2), (1, 3)]]);
        assert_eq!(
            routes(&mut NativeCandidateSearch::new(&graph, Some(0))),
            vec![vec![(0, 2), (1, 3)], vec![(0, 2)]]
        );
        assert_eq!(
            routes(&mut NativeCandidateSearch::new(&graph, None)).len(),
            4
        );
    }

    #[test]
    fn omitted_target_can_reuse_a_matched_producer() {
        let graph = graph(3, vec![(0, 2, 0), (1, 2, 2)]);
        let mut local = NativeCandidateSearch::new(&graph, Some(0));
        local
            .configure_local_rows(HashMap::from([(2, (2, vec![0, 1]))]))
            .unwrap();
        assert_eq!(routes(&mut local), vec![vec![(1, 2)], vec![(0, 2)]]);
    }

    #[test]
    fn local_pruning_follows_dependencies_not_present_in_candidate_edges() {
        let graph = graph(5, vec![(0, 2, 1), (1, 3, 2), (1, 4, 1)]);
        let mut local = NativeCandidateSearch::new(&graph, Some(0));
        local
            .configure_local_rows(HashMap::from([
                (2, (2, vec![1])),
                (3, (3, vec![])),
                (4, (4, vec![])),
            ]))
            .unwrap();
        assert!(routes(&mut local).contains(&vec![(0, 2), (1, 4)]));
    }

    #[test]
    fn failure_of_an_unselected_edge_retries_before_branching() {
        let graph = graph(3, vec![(0, 1, 2), (0, 2, 1)]);
        let mut search = NativeCandidateSearch::new(&graph, Some(0));
        for failed in [vec![], vec![(0, 2)]] {
            let matching = search.next_candidate(failed).unwrap();
            assert_eq!(
                matching.into_iter().map(canonical).collect::<Vec<_>>(),
                vec![(0, 1)]
            );
        }
        assert!(search.next_candidate(vec![(0, 2)]).is_none());
    }

    fn target_route(matching: &[Edge], rows: &LocalRows) -> Vec<(usize, Option<usize>)> {
        let assignments: HashMap<_, _> = matching.iter().copied().collect();
        let mut route = HashMap::new();
        let mut pending = vec![0];
        while let Some(attribute) = pending.pop() {
            if route.contains_key(&attribute) {
                continue;
            }
            let row = assignments.get(&attribute).copied();
            route.insert(attribute, row);
            if let Some(row) = row {
                pending.extend(
                    rows[&row]
                        .1
                        .iter()
                        .copied()
                        .filter(|&input| input != attribute),
                );
            }
        }
        let mut route: Vec<_> = route.into_iter().collect();
        route.sort_unstable();
        route
    }

    #[test]
    fn exhaustive_small_incidence_patterns_preserve_target_routes() {
        for a in 1..8 {
            for b in 1..8 {
                for c in 1..8 {
                    let mut edges = Vec::new();
                    let mut rows = HashMap::new();
                    for (row, mask) in [a, b, c].into_iter().enumerate() {
                        let row = row + 3;
                        let inputs: Vec<_> = (0..3).filter(|&id| mask & (1 << id) != 0).collect();
                        edges.extend(inputs.iter().map(|&input| (input, row, 0)));
                        rows.insert(row, (row, inputs));
                    }
                    let graph = graph(6, edges);
                    let expected: HashSet<_> =
                        routes(&mut NativeCandidateSearch::new(&graph, Some(0)))
                            .iter()
                            .map(|m| target_route(m, &rows))
                            .collect();
                    let mut local = NativeCandidateSearch::new(&graph, Some(0));
                    local.configure_local_rows(rows.clone()).unwrap();
                    let actual: HashSet<_> = routes(&mut local)
                        .iter()
                        .map(|m| target_route(m, &rows))
                        .collect();
                    assert_eq!(actual, expected, "masks {a} {b} {c}");
                }
            }
        }
    }
}
