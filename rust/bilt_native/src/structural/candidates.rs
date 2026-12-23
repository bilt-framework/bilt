//! Request-local execution matching graph. Keep the stable node and edge
//! allocation order of rustworkx's Python graph, and use its same weighted
//! matching kernel directly. Python source objects live only in the sidecar.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rustworkx_core::max_weight_matching::max_weight_matching;
use rustworkx_core::petgraph::stable_graph::{NodeIndex, StableUnGraph};
use rustworkx_core::petgraph::visit::{EdgeRef, IntoEdgeReferences};
use std::convert::Infallible;

type Payload = (usize, Option<usize>);
type WeightedEdge = (usize, usize, i128);

#[pyclass(module = "bilt._native")]
#[derive(Clone)]
pub(crate) struct NativeMatchingGraph {
    graph: StableUnGraph<Payload, i128>,
}

impl NativeMatchingGraph {
    pub(super) fn payload(&self, node: usize) -> Option<Payload> {
        if node >= self.graph.node_bound() {
            return None;
        }
        self.graph.node_weight(NodeIndex::new(node)).copied()
    }

    pub(super) fn iter_payloads(&self) -> impl Iterator<Item = (usize, usize, Option<usize>)> + '_ {
        self.graph.node_indices().map(|node| {
            let (source, output) = self.graph[node];
            (node.index(), source, output)
        })
    }

    pub(super) fn empty(node_count: usize) -> Self {
        let mut graph = StableUnGraph::with_capacity(node_count, 0);
        for id in 0..node_count {
            graph.add_node((id, None));
        }
        Self { graph }
    }

    pub(super) fn insert_edge(&mut self, first: usize, second: usize, weight: i128) {
        self.graph
            .add_edge(NodeIndex::new(first), NodeIndex::new(second), weight);
    }

    pub(super) fn insert_child(&mut self, row: usize, output: usize) {
        let candidate = self.graph.add_node((row, Some(output)));
        self.graph.add_edge(candidate, NodeIndex::new(output), 0);
    }

    pub(super) fn drop_node(&mut self, node: usize) {
        self.graph.remove_node(NodeIndex::new(node));
    }

    pub(super) fn drop_edge(&mut self, first: usize, second: usize) {
        if let Some(edge) = self.find_edge(first, second) {
            self.graph.remove_edge(edge);
        }
    }

    fn find_edge(
        &self,
        first: usize,
        second: usize,
    ) -> Option<rustworkx_core::petgraph::stable_graph::EdgeIndex> {
        // Check before converting usize to petgraph's default index type.
        if first >= self.graph.node_bound() || second >= self.graph.node_bound() {
            return None;
        }
        self.graph
            .find_edge(NodeIndex::new(first), NodeIndex::new(second))
    }

    /// Promote only existing edges incident to attributes with a preferred row.
    /// Candidate payloads identify the model rows even when a child node reuses an index.
    pub(super) fn prefer_sources<S>(
        &mut self,
        producers: impl Iterator<Item = (usize, S)>,
        matches: impl Fn(&S, Payload) -> bool,
    ) {
        let mut preferred = Vec::new();
        for (attribute, source) in producers {
            if attribute >= self.graph.node_bound() {
                continue;
            }
            let node = NodeIndex::new(attribute);
            preferred.extend(self.graph.edges(node).filter_map(|edge| {
                let candidate = if edge.source() == node {
                    edge.target()
                } else {
                    edge.source()
                };
                matches(&source, self.graph[candidate]).then(|| edge.id())
            }));
        }
        for edge in preferred {
            self.graph[edge] = 2;
        }
    }

    pub(super) fn from_edges(
        node_count: usize,
        edges: Vec<WeightedEdge>,
    ) -> Result<Self, &'static str> {
        if node_count >= u32::MAX as usize {
            return Err("Matching node count exceeds index capacity.");
        }
        let mut graph = Self::empty(node_count);
        for (first, second, weight) in edges {
            if first >= node_count || second >= node_count || first == second {
                return Err("Invalid matching edge endpoint.");
            }
            // The planner uses a simple graph and small nonnegative weights.
            if !(0..=2).contains(&weight) || graph.find_edge(first, second).is_some() {
                return Err("Invalid matching weight or duplicate edge.");
            }
            graph.insert_edge(first, second, weight);
        }
        Ok(graph)
    }

    pub(super) fn match_pairs(&self) -> Vec<(usize, usize)> {
        let result = max_weight_matching(
            &self.graph,
            true,
            |edge| Ok::<_, Infallible>(*edge.weight()),
            false,
        )
        .unwrap_or_else(|never| match never {});
        result.into_iter().collect()
    }
}

use rustworkx_core::petgraph::visit::NodeIndexable;

#[pymethods]
impl NativeMatchingGraph {
    #[new]
    fn new(node_count: usize, edges: Vec<WeightedEdge>) -> PyResult<Self> {
        Self::from_edges(node_count, edges).map_err(PyValueError::new_err)
    }

    pub(super) fn payloads(&self) -> Vec<(usize, usize, Option<usize>)> {
        self.iter_payloads().collect()
    }

    pub(super) fn edges(&self) -> Vec<(usize, usize)> {
        self.graph
            .edge_references()
            .map(|edge| (edge.source().index(), edge.target().index()))
            .collect()
    }

    pub(super) fn weighted_edges(&self) -> Vec<WeightedEdge> {
        self.graph
            .edge_references()
            .map(|edge| (edge.source().index(), edge.target().index(), *edge.weight()))
            .collect()
    }

    fn matching(&self) -> Vec<(usize, usize)> {
        self.match_pairs()
    }

    fn copy(&self) -> Self {
        self.clone()
    }

    fn remove_edges(&mut self, edges: Vec<(usize, usize)>) {
        for (first, second) in edges {
            self.drop_edge(first, second);
        }
    }

    pub(super) fn neighbors(&self, node: usize) -> Vec<usize> {
        if node >= self.graph.node_bound() {
            return Vec::new();
        }
        self.graph
            .neighbors(NodeIndex::new(node))
            .map(NodeIndex::index)
            .collect()
    }

    pub(super) fn degree(&self, node: usize) -> usize {
        if node >= self.graph.node_bound() {
            return 0;
        }
        self.graph.neighbors(NodeIndex::new(node)).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maximises_cardinality_before_weight_and_picks_ready_producers() {
        let graph =
            NativeMatchingGraph::from_edges(4, vec![(0, 2, 1), (1, 2, 0), (0, 3, 0)]).unwrap();
        let pairs = graph.match_pairs();
        assert_eq!(pairs.len(), 2);
        assert!(pairs.iter().any(|&(a, b)| (a.min(b), a.max(b)) == (0, 3)));
        let mut graph = NativeMatchingGraph::from_edges(3, vec![(0, 1, 0), (0, 2, 1)]).unwrap();
        assert_eq!(
            graph
                .match_pairs()
                .iter()
                .map(|&(a, b)| a.max(b))
                .collect::<Vec<_>>(),
            vec![2]
        );
        graph.prefer_sources([(0, 1)].into_iter(), |&source, (row, _)| source == row);
        assert_eq!(
            graph
                .match_pairs()
                .iter()
                .map(|&(a, b)| a.max(b))
                .collect::<Vec<_>>(),
            vec![1]
        );
        graph.remove_edges(vec![(0, 1)]);
        assert_eq!(
            graph
                .match_pairs()
                .iter()
                .map(|&(a, b)| a.max(b))
                .collect::<Vec<_>>(),
            vec![2]
        );
    }

    #[test]
    fn copies_are_independent_and_invalid_edges_are_rejected() {
        let graph = NativeMatchingGraph::from_edges(3, vec![(0, 1, 1), (0, 2, 2)]).unwrap();
        let mut copy = graph.copy();
        copy.remove_edges(vec![(0, 1)]);
        assert_eq!(graph.weighted_edges(), vec![(0, 1, 1), (0, 2, 2)]);
        assert_eq!(copy.edges(), vec![(0, 2)]);
        assert!(NativeMatchingGraph::from_edges(1, vec![(0, 1, 0)]).is_err());
        assert!(NativeMatchingGraph::from_edges(2, vec![(0, 1, 0), (1, 0, 1)]).is_err());
        assert!(NativeMatchingGraph::from_edges(2, vec![(0, 1, 3)]).is_err());
    }
}
