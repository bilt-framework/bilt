//! A request-owned snapshot of an already hash-consed symbolic DAG.
//!
//! Source atom and expression identities are represented by distinct arena
//! indices. Importing does not perform a second structural interning pass:
//! nodes with equal payloads may still have distinct Python identities.

use super::atoms::AtomPayload;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct AtomId(pub(crate) usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ExprId(pub(crate) usize);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct ExprNode {
    pub(crate) head: AtomId,
    pub(crate) children: Vec<ExprId>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum DagError {
    UnknownAtom { node: usize, atom: usize },
    ChildNotEarlier { node: usize, child: usize },
    UnknownRoot(usize),
}

impl std::fmt::Display for DagError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownAtom { node, atom } => {
                write!(
                    formatter,
                    "Expression {node} references absent atom {atom}."
                )
            }
            Self::ChildNotEarlier { node, child } => write!(
                formatter,
                "Expression {node} references child {child} which must precede it."
            ),
            Self::UnknownRoot(root) => write!(formatter, "Absent root expression {root}."),
        }
    }
}

/// Compact, immutable graph with children in dependency order; no Python
/// objects, callbacks, process-global caches or recursive pointer ownership.
#[derive(Debug)]
pub(crate) struct ExpressionDag {
    atoms: Vec<AtomPayload>,
    nodes: Vec<ExprNode>,
    roots: Vec<ExprId>,
}

impl ExpressionDag {
    pub(crate) fn from_tables(
        atoms: Vec<AtomPayload>,
        rows: Vec<(usize, Vec<usize>)>,
        roots: Vec<usize>,
    ) -> Result<Self, DagError> {
        let mut nodes = Vec::with_capacity(rows.len());
        for (node, (head, children)) in rows.into_iter().enumerate() {
            if head >= atoms.len() {
                return Err(DagError::UnknownAtom { node, atom: head });
            }
            if let Some(&child) = children.iter().find(|&&child| child >= node) {
                return Err(DagError::ChildNotEarlier { node, child });
            }
            nodes.push(ExprNode {
                head: AtomId(head),
                children: children.into_iter().map(ExprId).collect(),
            });
        }
        if let Some(&root) = roots.iter().find(|&&root| root >= nodes.len()) {
            return Err(DagError::UnknownRoot(root));
        }
        Ok(Self {
            atoms,
            nodes,
            roots: roots.into_iter().map(ExprId).collect(),
        })
    }

    pub(crate) fn atoms(&self) -> &[AtomPayload] {
        &self.atoms
    }

    pub(crate) fn nodes(&self) -> &[ExprNode] {
        &self.nodes
    }

    pub(crate) fn roots(&self) -> &[ExprId] {
        &self.roots
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symbolic::atoms::Operator;

    #[test]
    fn retain_sharing_multiplicity_and_root_order() {
        let dag = ExpressionDag::from_tables(
            vec![
                AtomPayload::Symbol("x".into()),
                AtomPayload::Operator(Operator::Add),
            ],
            vec![(0, vec![]), (1, vec![0, 0])],
            vec![1, 0, 1],
        )
        .unwrap();
        assert_eq!(dag.atoms().len(), 2);
        assert_eq!(dag.nodes().len(), 2);
        assert_eq!(dag.nodes()[1].children, vec![ExprId(0), ExprId(0)]);
        assert_eq!(dag.roots(), &[ExprId(1), ExprId(0), ExprId(1)]);
    }

    #[test]
    fn equal_payloads_do_not_merge_distinct_imported_identities() {
        let dag = ExpressionDag::from_tables(
            vec![
                AtomPayload::Symbol("x".into()),
                AtomPayload::Symbol("x".into()),
            ],
            vec![(0, vec![]), (1, vec![]), (0, vec![])],
            vec![0, 1, 2],
        )
        .unwrap();
        assert_eq!(dag.nodes().len(), 3);
        assert_ne!(dag.nodes()[0].head, dag.nodes()[1].head);
        assert_eq!(dag.nodes()[0], dag.nodes()[2]);
        assert_ne!(dag.roots()[0], dag.roots()[2]);
    }

    #[test]
    fn reject_invalid_graph_references() {
        let result = ExpressionDag::from_tables(vec![], vec![(0, vec![])], vec![0]);
        assert_eq!(
            result.unwrap_err(),
            DagError::UnknownAtom { node: 0, atom: 0 }
        );
        for child in [0, 1, 10] {
            let result = ExpressionDag::from_tables(
                vec![AtomPayload::Opaque],
                vec![(0, vec![child])],
                vec![0],
            );
            assert_eq!(
                result.unwrap_err(),
                DagError::ChildNotEarlier { node: 0, child }
            );
        }
        let result = ExpressionDag::from_tables(vec![], vec![], vec![0]);
        assert_eq!(result.unwrap_err(), DagError::UnknownRoot(0));
    }
}
