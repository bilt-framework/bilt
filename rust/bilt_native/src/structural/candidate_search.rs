//! Resumable execution search over an indexed, request-local matching graph.
//! Realisation feedback is supplied by the caller between candidates.

use super::incidence::Incidence;
use super::NativeMatchingGraph;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

pub(super) type Edge = (usize, usize);
type LocalRows = HashMap<usize, (usize, Vec<usize>)>;

pub(super) fn canonical((a, b): Edge) -> Edge {
    (a.min(b), a.max(b))
}

pub(crate) struct NativeCandidateSearch {
    target: Option<usize>,
    pending: Vec<NativeMatchingGraph>,
    visited: HashSet<Vec<Edge>>,
    current: Option<(NativeMatchingGraph, Vec<Edge>)>,
    local_rows: Option<LocalRows>,
}

impl NativeCandidateSearch {
    #[cfg(test)]
    fn new(graph: &NativeMatchingGraph, target: Option<usize>) -> Self {
        Self::from_graph(graph.clone(), target)
    }

    #[cfg(test)]
    fn next_candidate(&mut self, failed: Vec<Edge>) -> Option<Vec<Edge>> {
        self.advance(&failed.into_iter().map(canonical).collect())
            .map(|(_, matching)| matching.to_vec())
    }
}

impl NativeCandidateSearch {
    pub(super) fn from_graph(graph: NativeMatchingGraph, target: Option<usize>) -> Self {
        Self {
            target,
            pending: vec![graph],
            visited: HashSet::new(),
            current: None,
            local_rows: None,
        }
    }

    pub(super) fn target(&self) -> Option<usize> {
        self.target
    }

    fn graph(&self) -> Option<&NativeMatchingGraph> {
        self.current
            .as_ref()
            .map(|(graph, _)| graph)
            .or_else(|| self.pending.last())
    }

    pub(super) fn advance(
        &mut self,
        failed: &HashSet<Edge>,
    ) -> Option<(&NativeMatchingGraph, &[Edge])> {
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
            for &(a, b) in failed {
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
            self.current = Some((graph, matching));
            return self
                .current
                .as_ref()
                .map(|(graph, matching)| (graph, matching.as_slice()));
        }
        None
    }

    // Keep validation independent of Python so native tests do not link libpython.
    #[cfg(test)]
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

/// Local search owns the indexed topology and translates between model IDs
/// and matching-graph endpoints. Its branch metadata is needed only on retry.
pub(crate) struct NativeLocalCandidateSearch {
    topology: Arc<Incidence>,
    search: NativeCandidateSearch,
    rejected: Vec<Edge>,
    failed: HashSet<Edge>,
}

impl NativeLocalCandidateSearch {
    pub(super) fn new(
        topology: Arc<Incidence>,
        graph: NativeMatchingGraph,
        target: Option<usize>,
    ) -> Self {
        Self {
            topology,
            search: NativeCandidateSearch::from_graph(graph, target),
            rejected: Vec::new(),
            failed: HashSet::new(),
        }
    }

    fn local_rows(&self, graph: &NativeMatchingGraph) -> LocalRows {
        graph
            .iter_payloads()
            .filter_map(|(node, source, _)| {
                let identity = self.topology.source_id(source)?;
                let inputs = self
                    .topology
                    .row(source)
                    .attributes
                    .iter()
                    .copied()
                    .filter(|&attribute| graph.payload(attribute).is_some())
                    .collect();
                Some((node, (identity, inputs)))
            })
            .collect()
    }

    fn failed_edges(&self, graph: &NativeMatchingGraph, rejected: &[Edge]) -> HashSet<Edge> {
        let mut outputs_by_source = HashMap::<usize, Vec<usize>>::new();
        for &(source, output) in rejected {
            if let Some(node) = self.topology.attribute_node(output) {
                outputs_by_source.entry(source).or_default().push(node);
            }
        }
        let mut failed = HashSet::new();
        // Search branches remove edges but retain the same node payloads.
        // Expanding failures by source therefore includes aliases in every branch.
        for (node, source, child_output) in graph.iter_payloads() {
            let Some(outputs) = self
                .topology
                .source_id(source)
                .and_then(|id| outputs_by_source.get(&id))
            else {
                continue;
            };
            failed.extend(
                outputs
                    .iter()
                    .copied()
                    .filter(|output| child_output.is_none_or(|port| port == *output))
                    .map(|output| canonical((node, output))),
            );
        }
        failed
    }
}

impl NativeLocalCandidateSearch {
    /// Reject canonical (source row, attribute rank) pairs and return
    /// (attribute rank, source row) assignments for the local planner.
    pub(super) fn next_candidate(&mut self, rejected: Vec<Edge>) -> Option<Vec<Edge>> {
        let graph = self.search.graph()?;
        if rejected != self.rejected {
            self.failed = self.failed_edges(graph, &rejected);
            self.rejected = rejected;
        }
        if self.search.local_rows.is_none() && self.search.current.is_some() {
            self.search.local_rows = Some(self.local_rows(graph));
        }
        let (graph, matching) = self.search.advance(&self.failed)?;
        Some(
            matching
                .iter()
                .map(|&(first, second)| {
                    self.topology
                        .rank_pair(graph, first, second)
                        .expect("local candidate graph contains model endpoints")
                })
                .collect(),
        )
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
    fn ranking_that_omits_target_still_explores_its_alternative() {
        let graph = graph(3, vec![(2, 0, 1), (2, 1, 2)]);
        let mut search = NativeCandidateSearch::new(&graph, Some(0));
        assert_eq!(routes(&mut search), vec![vec![(1, 2)], vec![(0, 2)]]);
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
    fn indexed_local_search_matches_the_existing_retry_order() {
        let nodes = [("", 0), ("x", 1), ("", 0), ("y", 3), ("", 4)]
            .map(|(name, source)| (name.to_owned(), source))
            .to_vec();
        let model = super::super::NativeIncidence::new(
            5,
            vec![1, 3],
            vec![
                (0, vec![1, 3], None, false),
                (2, vec![1, 3], None, false),
                (4, vec![1], Some(1), false),
            ],
            Some(nodes),
            vec![],
        )
        .unwrap();
        let graph = graph(
            5,
            vec![(0, 1, 2), (0, 3, 0), (2, 1, 2), (2, 3, 0), (4, 1, 1)],
        );
        let mut reference = NativeCandidateSearch::new(&graph, Some(1));
        reference
            .configure_local_rows(HashMap::from([
                (0, (0, vec![1, 3])),
                (2, (0, vec![1, 3])),
                (4, (4, vec![])),
            ]))
            .unwrap();
        let mut local =
            NativeLocalCandidateSearch::new(Arc::clone(&model.topology), graph.clone(), Some(1));

        for (rejections, failed_edges) in [(vec![], vec![]), (vec![(0, 0)], vec![(0, 1), (2, 1)])] {
            let map = |mut matching: Vec<Edge>| {
                matching.sort_unstable();
                matching
            };
            let expected = reference.next_candidate(failed_edges).map(|matching| {
                map(matching
                    .into_iter()
                    .map(|(a, b)| model.topology.rank_pair(&graph, a, b).unwrap())
                    .collect())
            });
            assert_eq!(local.next_candidate(rejections).map(map), expected);
        }
        let rejected = vec![(0, 0)];
        while let Some(matching) = reference.next_candidate(vec![(0, 1), (2, 1)]) {
            let mut actual = local.next_candidate(rejected.clone()).unwrap();
            let mut expected: Vec<_> = matching
                .into_iter()
                .map(|(a, b)| model.topology.rank_pair(&graph, a, b).unwrap())
                .collect();
            actual.sort_unstable();
            expected.sort_unstable();
            assert_eq!(actual, expected);
        }
        assert!(local.next_candidate(rejected).is_none());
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
