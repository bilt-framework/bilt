//! Exact syntactic linear tensor-operator validation on imported expressions.
//! Both affine classification and standalone tensor validation use this pass.

use super::atoms::{AtomPayload, Operator};
use super::dag::{ExprId, ExpressionDag};

pub(super) type OperatorFailure = (&'static str, usize);

impl ExpressionDag {
    /// First rejection in left-to-right source order, per binary equality.
    pub(super) fn equality_operator_errors(
        &self,
        depends: &[bool],
        roots: &[ExprId],
    ) -> Option<Vec<Option<OperatorFailure>>> {
        let errors = self.linear_operator_errors(depends);
        roots
            .iter()
            .map(|root| {
                let node = &self.nodes()[root.0];
                let [left, right] = node.children.as_slice() else {
                    return None;
                };
                if self.atoms()[node.head.0] != AtomPayload::Operator(Operator::Eq) {
                    return None;
                }
                Some(errors[left.0].or(errors[right.0]))
            })
            .collect()
    }

    pub(super) fn linear_operator_errors(&self, depends: &[bool]) -> Vec<Option<OperatorFailure>> {
        use AtomPayload::Operator as Op;
        use Operator::{Add, GroupSum, Isel, Mean, Mul, Neg, Sel, Sum};
        let mut errors = Vec::with_capacity(self.nodes().len());
        for (index, node) in self.nodes().iter().enumerate() {
            let unsupported = Some(("unsupported", index));
            let error = if !depends[index] || node.children.is_empty() {
                None
            } else {
                match &self.atoms()[node.head.0] {
                    Op(Add | Neg) => node.children.iter().find_map(|child| errors[child.0]),
                    Op(Mul) => {
                        let mut dependent = node.children.iter().filter(|child| depends[child.0]);
                        match (dependent.next(), dependent.next()) {
                            (Some(child), None) => errors[child.0],
                            _ => unsupported,
                        }
                    }
                    Op(Sum | Mean | GroupSum | Isel | Sel)
                        if !node.children[1..].iter().any(|child| depends[child.0]) =>
                    {
                        let selector = &self.nodes()[node.children.last().unwrap().0];
                        let literal = match &self.atoms()[node.head.0] {
                            Op(Isel) => {
                                selector.children.is_empty()
                                    && matches!(
                                        self.atoms()[selector.head.0],
                                        AtomPayload::Integer(_) | AtomPayload::OpaqueInteger
                                    )
                            }
                            Op(Sel) => {
                                selector.children.is_empty()
                                    && matches!(
                                        self.atoms()[selector.head.0],
                                        AtomPayload::Coordinate
                                    )
                            }
                            _ => true,
                        };
                        if literal {
                            errors[node.children[0].0]
                        } else {
                            Some(("selection", index))
                        }
                    }
                    _ => unsupported,
                }
            };
            errors.push(error);
        }
        errors
    }
}
