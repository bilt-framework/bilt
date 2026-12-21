//! Identity-based graph queries. These are syntactic, not coordinate-aware
//! dependencies or proofs of mathematical dependence.

use super::atoms::AtomPayload;
use super::dag::{AtomId, ExprId, ExpressionDag};
use std::collections::HashSet;

impl ExpressionDag {
    /// Visit distinct reachable expressions in the same stack order as the
    /// Python walker. Storage is proportional to the reachable subgraph,
    /// not the entire forest for every root.
    pub(crate) fn walk_unique(&self, root: ExprId) -> impl Iterator<Item = ExprId> + '_ {
        let mut pending = vec![root];
        let mut seen = HashSet::new();
        std::iter::from_fn(move || {
            while let Some(id) = pending.pop() {
                if seen.insert(id) {
                    pending.extend(self.nodes()[id.0].children.iter().copied());
                    return Some(id);
                }
            }
            None
        })
    }

    pub(crate) fn contains(&self, root: ExprId, target: ExprId) -> bool {
        target.0 <= root.0 && self.walk_unique(root).any(|id| id == target)
    }

    /// One list of distinct symbol atom identities per requested root.
    /// Do not conflate symbols with the same spelling or infer algebraic
    /// independence from these syntactic dependencies.
    pub(crate) fn root_symbol_atoms(&self) -> Vec<Vec<AtomId>> {
        self.roots()
            .iter()
            .map(|&root| {
                let mut seen = HashSet::new();
                self.walk_unique(root)
                    .map(|id| self.nodes()[id.0].head)
                    .filter(|head| {
                        matches!(
                            &self.atoms()[head.0],
                            AtomPayload::Symbol(_) | AtomPayload::OpaqueSymbol
                        ) && seen.insert(*head)
                    })
                    .collect()
            })
            .collect()
    }

    /// Determine which expressions contain a selected atom at a leaf.
    /// One topological pass, sharing the result across all roots and queries.
    pub(crate) fn leaf_dependency_mask(&self, selected_atoms: &[AtomId]) -> Vec<bool> {
        let mut selected = vec![false; self.atoms().len()];
        for atom in selected_atoms {
            selected[atom.0] = true;
        }
        let mut dependent = Vec::with_capacity(self.nodes().len());
        for node in self.nodes() {
            let value = if node.children.is_empty() {
                selected[node.head.0]
            } else {
                node.children.iter().any(|child| dependent[child.0])
            };
            dependent.push(value);
        }
        dependent
    }

    /// Count target occurrences for all roots in one child-before-parent
    /// pass. Every edge contributes, including repeated child references.
    /// None means this root's count exceeds u64, never a truncated count.
    pub(crate) fn occurrence_counts(&self, target: ExprId) -> Vec<Option<u64>> {
        let mut counts = vec![Some(0u64); self.nodes().len()];
        counts[target.0] = Some(1);
        for (index, node) in self.nodes().iter().enumerate().skip(target.0 + 1) {
            counts[index] = node
                .children
                .iter()
                .try_fold(0u64, |count, child| count.checked_add(counts[child.0]?));
        }
        self.roots().iter().map(|root| counts[root.0]).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symbolic::atoms::Operator;

    #[test]
    fn traversal_and_dependencies_preserve_identity_and_root_order() {
        let graph = ExpressionDag::from_tables(
            vec![
                AtomPayload::Symbol("x".into()),
                AtomPayload::Symbol("x".into()),
                AtomPayload::OpaqueSymbol,
                AtomPayload::Opaque,
                AtomPayload::Operator(Operator::Add),
            ],
            vec![
                (0, vec![]),
                (1, vec![]),
                (2, vec![]),
                (3, vec![]),
                (4, vec![0, 0, 1]),
                (4, vec![2, 3, 4, 4]),
                (0, vec![]),
            ],
            vec![5, 4, 5, 6],
        )
        .unwrap();

        let order: Vec<_> = graph.walk_unique(ExprId(5)).map(|id| id.0).collect();
        assert_eq!(order, vec![5, 4, 1, 0, 3, 2]);
        assert!(graph.contains(ExprId(5), ExprId(0)));
        assert!(!graph.contains(ExprId(5), ExprId(6)));
        assert!(!graph.contains(ExprId(6), ExprId(0)));
        assert_eq!(
            graph.root_symbol_atoms(),
            vec![
                vec![AtomId(1), AtomId(0), AtomId(2)],
                vec![AtomId(1), AtomId(0)],
                vec![AtomId(1), AtomId(0), AtomId(2)],
                vec![AtomId(0)],
            ]
        );
        assert_eq!(
            graph.occurrence_counts(ExprId(0)),
            vec![Some(4), Some(2), Some(4), Some(0)]
        );
    }

    #[test]
    fn leaf_dependencies_follow_children_not_non_leaf_heads() {
        let graph = ExpressionDag::from_tables(
            vec![
                AtomPayload::Symbol("x".into()),
                AtomPayload::Symbol("y".into()),
                AtomPayload::OpaqueSymbol,
                AtomPayload::Operator(Operator::Add),
            ],
            vec![
                (0, vec![]),
                (1, vec![]),
                (0, vec![1]),
                (2, vec![]),
                (3, vec![2, 2]),
                (3, vec![0, 3, 4]),
            ],
            vec![5, 4, 5],
        )
        .unwrap();
        assert_eq!(
            graph.leaf_dependency_mask(&[AtomId(0), AtomId(2)]),
            vec![true, false, false, true, false, true]
        );
        assert_eq!(graph.leaf_dependency_mask(&[]), vec![false; 6]);
    }

    #[test]
    fn overflow_is_reported_only_for_affected_roots() {
        let mut nodes = vec![(0, vec![])];
        for index in 0..65 {
            nodes.push((0, vec![index, index]));
        }
        nodes.push((0, vec![]));
        let roots = vec![63, 64, 65, 66, 0];
        let graph = ExpressionDag::from_tables(vec![AtomPayload::Opaque], nodes, roots).unwrap();
        assert_eq!(
            graph.occurrence_counts(ExprId(0)),
            vec![Some(1u64 << 63), None, None, Some(0), Some(1)]
        );
    }

    #[test]
    fn empty_forest_has_no_dependencies() {
        let graph = ExpressionDag::from_tables(vec![], vec![], vec![]).unwrap();
        assert!(graph.root_symbol_atoms().is_empty());
    }
}
