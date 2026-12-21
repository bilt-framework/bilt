//! Block-scoped pointwise affine extraction. Keep the input DAG immutable;
//! generated expressions use the same atom identities and a local interner.

use super::atoms::{AtomPayload, Operator};
use super::dag::{AtomId, ExprId, ExprNode, ExpressionDag};
use std::collections::{BTreeMap, HashMap};

type NodeRow = (usize, Vec<usize>);
type AffineRow = (Vec<(usize, usize)>, usize);
pub(super) type AffineRows = (Vec<NodeRow>, Vec<AffineRow>);
type OperatorFailure = (&'static str, usize);
pub(super) type ClassifiedRows = (
    Option<AffineRows>,
    Vec<&'static str>,
    Vec<Option<OperatorFailure>>,
);

#[derive(Clone, Copy)]
enum AffineFailure {
    Unsupported,
    Fallback,
}

impl AffineFailure {
    fn kind(self) -> &'static str {
        match self {
            Self::Unsupported => "unsupported",
            Self::Fallback => "fallback",
        }
    }
}

#[derive(Clone)]
struct Form {
    coefficients: BTreeMap<usize, ExprId>,
    constant: ExprId,
}

impl Form {
    fn constant(constant: ExprId) -> Self {
        Self {
            coefficients: BTreeMap::new(),
            constant,
        }
    }
}

/// The last six roots identify the canonical Python leaves for 0, 1 and
/// the four construction operators. This avoids inventing atom identities
/// or comparing opaque Python payloads in Rust.
struct Builder<'a> {
    graph: &'a ExpressionDag,
    nodes: Vec<ExprNode>,
    interned: HashMap<ExprNode, ExprId>,
    simplified: HashMap<ExprId, ExprId>,
    zero: ExprId,
    one: ExprId,
    add: AtomId,
    mul: AtomId,
    neg: AtomId,
    inv: AtomId,
}

impl<'a> Builder<'a> {
    fn new(graph: &'a ExpressionDag) -> Option<Self> {
        let roots = graph.roots();
        let [zero, one, add, mul, neg, inv] = roots.get(roots.len().checked_sub(6)?..)? else {
            return None;
        };
        let node = |id: &ExprId| &graph.nodes()[id.0];
        let operator = |id: &ExprId, op| {
            let node = node(id);
            (node.children.is_empty() && graph.atoms()[node.head.0] == AtomPayload::Operator(op))
                .then_some(node.head)
        };
        let mut builder = Self {
            graph,
            nodes: Vec::new(),
            interned: graph
                .nodes()
                .iter()
                .enumerate()
                .map(|(index, node)| (node.clone(), ExprId(index)))
                .collect(),
            simplified: HashMap::new(),
            zero: *zero,
            one: *one,
            add: operator(add, Operator::Add)?,
            mul: operator(mul, Operator::Mul)?,
            neg: operator(neg, Operator::Neg)?,
            inv: operator(inv, Operator::Inv)?,
        };
        // Duplicate structural rows can occur if Python's weak interner was
        // reset while old trees were retained. Preserve its reference path
        // rather than merging source identities here.
        if builder.interned.len() != graph.nodes().len()
            || !builder.is_number(*zero, 0)
            || !builder.is_number(*one, 1)
        {
            return None;
        }
        // The sentinel leaves and original nodes retain their input IDs.
        builder.simplified.insert(*zero, *zero);
        builder.simplified.insert(*one, *one);
        Some(builder)
    }

    fn node(&self, id: ExprId) -> &ExprNode {
        let source_len = self.graph.nodes().len();
        if id.0 < source_len {
            &self.graph.nodes()[id.0]
        } else {
            &self.nodes[id.0 - source_len]
        }
    }

    fn intern(&mut self, head: AtomId, children: Vec<ExprId>) -> ExprId {
        let node = ExprNode { head, children };
        if let Some(id) = self.interned.get(&node) {
            return *id;
        }
        let id = ExprId(self.graph.nodes().len() + self.nodes.len());
        self.interned.insert(node.clone(), id);
        self.nodes.push(node);
        id
    }

    fn is_number(&self, id: ExprId, target: u8) -> bool {
        let node = self.node(id);
        node.children.is_empty()
            && match &self.graph.atoms()[node.head.0] {
                AtomPayload::Integer(value) => value == if target == 0 { "0x0" } else { "0x1" },
                AtomPayload::Float(bits) => f64::from_bits(*bits) == f64::from(target),
                _ => false,
            }
    }

    fn is_minus_one(&self, id: ExprId) -> bool {
        let node = self.node(id);
        node.head == self.neg && node.children.len() == 1 && self.is_number(node.children[0], 1)
    }

    // This mirrors the existing Python simplify operation, not a stronger
    // algebraic normal form. In particular it preserves term/factor order,
    // treats other operators as opaque, and performs no numeric folding.
    // A bounded recursion depth hands pathological inputs back to Python
    // instead of risking a Rust stack overflow.
    fn simplify(&mut self, id: ExprId, depth: usize) -> Option<ExprId> {
        if let Some(&result) = self.simplified.get(&id) {
            return Some(result);
        }
        if depth >= 256 {
            return None;
        }
        let node = self.node(id);
        let head = node.head;
        let result = if head == self.add || head == self.mul {
            let children = node.children.clone();
            self.simplify_nary(head, &children, depth + 1)?
        } else if head == self.neg || head == self.inv {
            let [child] = node.children.as_slice() else {
                return None;
            };
            self.simplify_unary(head, *child, depth + 1)?
        } else {
            id
        };
        self.simplified.insert(id, result);
        Some(result)
    }

    fn simplify_nary(&mut self, head: AtomId, children: &[ExprId], depth: usize) -> Option<ExprId> {
        let mut flattened = Vec::new();
        for &child in children {
            let simplified = self.simplify(child, depth)?;
            let node = self.node(simplified);
            if node.head == head {
                // Limit expansion of highly shared, deeply nested inputs;
                // the caller can replay its existing Python implementation.
                if flattened.len().saturating_add(node.children.len()) > 65_536 {
                    return None;
                }
                flattened.extend_from_slice(&node.children);
            } else {
                if flattened.len() >= 65_536 {
                    return None;
                }
                flattened.push(simplified);
            }
        }
        let result = match flattened.as_slice() {
            [] => return None,
            [only] => *only,
            _ => self.intern(head, flattened),
        };
        Some(result)
    }

    fn simplify_unary(&mut self, head: AtomId, child: ExprId, depth: usize) -> Option<ExprId> {
        let child = self.simplify(child, depth)?;
        let node = self.node(child);
        if node.head == head {
            return node.children.first().copied();
        }
        Some(self.intern(head, vec![child]))
    }

    fn add(&mut self, left: ExprId, right: ExprId) -> Option<ExprId> {
        if self.is_number(left, 0) {
            Some(right)
        } else if self.is_number(right, 0) {
            Some(left)
        } else {
            self.simplify_nary(self.add, &[left, right], 0)
        }
    }

    fn negate(&mut self, id: ExprId) -> Option<ExprId> {
        if self.is_number(id, 0) {
            Some(id)
        } else {
            self.simplify_unary(self.neg, id, 0)
        }
    }

    fn subtract(&mut self, left: ExprId, right: ExprId) -> Option<ExprId> {
        if left == right {
            Some(self.zero)
        } else if self.is_number(right, 0) {
            Some(left)
        } else if self.is_number(left, 0) {
            self.negate(right)
        } else {
            let negative = self.negate(right)?;
            self.add(left, negative)
        }
    }

    fn multiply(&mut self, left: ExprId, right: ExprId) -> Option<ExprId> {
        if self.is_number(left, 0) || self.is_number(right, 0) {
            Some(self.zero)
        } else if self.is_number(left, 1) {
            Some(right)
        } else if self.is_number(right, 1) {
            Some(left)
        } else if self.is_minus_one(left) {
            self.negate(right)
        } else if self.is_minus_one(right) {
            self.negate(left)
        } else {
            self.simplify_nary(self.mul, &[left, right], 0)
        }
    }

    fn combine(&mut self, mut left: Form, right: &Form, subtract: bool) -> Option<Form> {
        for (&column, &value) in &right.coefficients {
            let previous = left.coefficients.get(&column).copied().unwrap_or(self.zero);
            let coefficient = if subtract {
                self.subtract(previous, value)?
            } else {
                self.add(previous, value)?
            };
            if self.is_number(coefficient, 0) {
                left.coefficients.remove(&column);
            } else {
                left.coefficients.insert(column, coefficient);
            }
        }
        left.constant = if subtract {
            self.subtract(left.constant, right.constant)?
        } else {
            self.add(left.constant, right.constant)?
        };
        Some(left)
    }

    fn scale(&mut self, form: &Form, factor: ExprId) -> Option<Form> {
        if self.is_number(factor, 0) {
            return Some(Form::constant(self.zero));
        }
        let mut coefficients = BTreeMap::new();
        for (&column, &value) in &form.coefficients {
            let coefficient = self.multiply(value, factor)?;
            if !self.is_number(coefficient, 0) {
                coefficients.insert(column, coefficient);
            }
        }
        Some(Form {
            coefficients,
            constant: self.multiply(form.constant, factor)?,
        })
    }

    fn affine(
        &mut self,
        node: &ExprNode,
        columns: &[Option<usize>],
        depends: &[bool],
        forms: &[Result<Form, AffineFailure>],
    ) -> Result<Form, AffineFailure> {
        use AffineFailure::{Fallback, Unsupported};
        if node.children.is_empty() {
            let mut form = Form::constant(self.zero);
            form.coefficients
                .insert(columns[node.head.0].ok_or(Fallback)?, self.one);
            return Ok(form);
        }
        if node.head == self.add {
            let mut result = Form::constant(self.zero);
            for child in &node.children {
                result = self
                    .combine(
                        result,
                        forms[child.0].as_ref().map_err(|error| *error)?,
                        false,
                    )
                    .ok_or(Fallback)?;
            }
            Ok(result)
        } else if node.head == self.neg {
            let [child] = node.children.as_slice() else {
                return Err(Fallback);
            };
            let form = forms[child.0].as_ref().map_err(|error| *error)?;
            let factor = self.negate(self.one).ok_or(Fallback)?;
            self.scale(form, factor).ok_or(Fallback)
        } else if node.head == self.mul {
            let mut dependent = node.children.iter().filter(|child| depends[child.0]);
            let child = dependent.next().ok_or(Fallback)?;
            if dependent.next().is_some() {
                return Err(Unsupported);
            }
            // Match Python's order: analyse the dependent factor first.
            let form = forms[child.0].as_ref().map_err(|error| *error)?;
            let mut factor = self.one;
            for &other in &node.children {
                if other != *child {
                    factor = self.multiply(factor, other).ok_or(Fallback)?;
                }
            }
            self.scale(form, factor).ok_or(Fallback)
        } else {
            Err(Unsupported)
        }
    }

    fn equation_row(
        &mut self,
        left: &Result<Form, AffineFailure>,
        right: &Result<Form, AffineFailure>,
    ) -> Result<AffineRow, AffineFailure> {
        let form = self
            .combine(
                left.as_ref().map_err(|error| *error)?.clone(),
                right.as_ref().map_err(|error| *error)?,
                true,
            )
            .ok_or(AffineFailure::Fallback)?;
        let rhs = self.negate(form.constant).ok_or(AffineFailure::Fallback)?;
        Ok((
            form.coefficients
                .into_iter()
                .map(|(column, id)| (column, id.0))
                .collect(),
            rhs.0,
        ))
    }

    /// Export only generated nodes reachable from coefficient/RHS roots.
    /// Imported IDs are unchanged; generated IDs are compacted in postorder.
    fn export(self, rows: Vec<AffineRow>) -> AffineRows {
        let source_len = self.graph.nodes().len();
        let mut needed = vec![false; self.nodes.len()];
        for (coefficients, rhs) in &rows {
            for id in coefficients.iter().map(|(_, id)| *id).chain([*rhs]) {
                if id >= source_len {
                    needed[id - source_len] = true;
                }
            }
        }
        for (index, node) in self.nodes.iter().enumerate().rev() {
            if needed[index] {
                for &child in &node.children {
                    if child.0 >= source_len {
                        needed[child.0 - source_len] = true;
                    }
                }
            }
        }
        let mut remap = vec![0; self.nodes.len()];
        let mut exported = Vec::new();
        let translated = |id: usize, remap: &[usize]| {
            if id < source_len {
                id
            } else {
                remap[id - source_len]
            }
        };
        for (index, node) in self.nodes.into_iter().enumerate() {
            if needed[index] {
                remap[index] = source_len + exported.len();
                exported.push((
                    node.head.0,
                    node.children
                        .into_iter()
                        .map(|id| translated(id.0, &remap))
                        .collect(),
                ));
            }
        }
        let rows = rows
            .into_iter()
            .map(|(coefficients, rhs)| {
                (
                    coefficients
                        .into_iter()
                        .map(|(column, id)| (column, translated(id, &remap)))
                        .collect(),
                    translated(rhs, &remap),
                )
            })
            .collect();
        (exported, rows)
    }
}

impl ExpressionDag {
    /// Classify the entire equality forest using one dependency mask. A
    /// definite affine rejection is distinct from an implementation limit.
    /// Keep verdicts per row so callers can reuse and reorder source rows.
    pub(super) fn classify_rows(&self, columns: &[Option<usize>]) -> Option<ClassifiedRows> {
        let mut builder = Builder::new(self)?;
        let selected: Vec<_> = columns
            .iter()
            .enumerate()
            .filter_map(|(index, column)| column.map(|_| AtomId(index)))
            .collect();
        let depends = self.leaf_dependency_mask(&selected);
        let mut forms = Vec::with_capacity(self.nodes().len());
        for (index, node) in self.nodes().iter().enumerate() {
            let form = if depends[index] {
                builder.affine(node, columns, &depends, &forms)
            } else {
                Ok(Form::constant(ExprId(index)))
            };
            forms.push(form);
        }
        let roots = &self.roots()[..self.roots().len() - 6];
        let mut rows = Vec::new();
        let mut statuses = Vec::with_capacity(roots.len());
        for &root in roots {
            let node = &self.nodes()[root.0];
            let [left, right] = node.children.as_slice() else {
                return None;
            };
            if self.atoms()[node.head.0] != AtomPayload::Operator(Operator::Eq) {
                return None;
            }
            match builder.equation_row(&forms[left.0], &forms[right.0]) {
                Ok(row) => {
                    rows.push(row);
                    statuses.push("affine");
                }
                Err(error) => statuses.push(error.kind()),
            }
        }
        if rows.len() == roots.len() {
            return Some((Some(builder.export(rows)), statuses, Vec::new()));
        }
        // Tensor classification needs no generated expressions: retain entire
        // source equalities for lowering, and identify the first offending
        // source subtree in each row for diagnostics.
        let errors = self.linear_operator_errors(&depends);
        let row_errors = roots
            .iter()
            .map(|root| {
                self.nodes()[root.0]
                    .children
                    .iter()
                    .find_map(|child| errors[child.0])
            })
            .collect();
        Some((None, statuses, row_errors))
    }

    fn linear_operator_errors(&self, depends: &[bool]) -> Vec<Option<OperatorFailure>> {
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
                                        AtomPayload::Integer(_)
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

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> ExpressionDag {
        // x * a + y = p; x - y = q; x = x
        ExpressionDag::from_tables(
            vec![
                AtomPayload::Symbol("x".into()),
                AtomPayload::Symbol("y".into()),
                AtomPayload::Symbol("a".into()),
                AtomPayload::Symbol("p".into()),
                AtomPayload::Symbol("q".into()),
                AtomPayload::Operator(Operator::Mul),
                AtomPayload::Operator(Operator::Add),
                AtomPayload::Operator(Operator::Neg),
                AtomPayload::Operator(Operator::Eq),
                AtomPayload::Integer("0x0".into()),
                AtomPayload::Integer("0x1".into()),
                AtomPayload::Operator(Operator::Inv),
            ],
            vec![
                (0, vec![]),
                (1, vec![]),
                (2, vec![]),
                (3, vec![]),
                (4, vec![]),
                (5, vec![0, 2]),
                (6, vec![5, 1]),
                (8, vec![6, 3]),
                (7, vec![1]),
                (6, vec![0, 8]),
                (8, vec![9, 4]),
                (8, vec![0, 0]),
                (9, vec![]),
                (10, vec![]),
                (6, vec![]),
                (5, vec![]),
                (7, vec![]),
                (11, vec![]),
            ],
            vec![7, 10, 11, 12, 13, 14, 15, 16, 17],
        )
        .unwrap()
    }

    #[test]
    fn return_sparse_ordered_rows_and_only_reachable_generated_nodes() {
        let graph = fixture();
        let mut columns = vec![None; graph.atoms().len()];
        // Reverse columns relative to source order.
        columns[0] = Some(1);
        columns[1] = Some(0);
        let (nodes, rows) = graph.classify_rows(&columns).unwrap().0.unwrap();
        assert_eq!(nodes, vec![(7, vec![13])]);
        assert_eq!(
            rows,
            vec![
                (vec![(0, 13), (1, 2)], 3),
                (vec![(0, 18), (1, 13)], 4),
                (vec![], 12),
            ]
        );
        // Changing the unknown set makes x * a unsupported. Prior results
        // and the input DAG remain unaffected.
        columns[2] = Some(2);
        assert!(graph.classify_rows(&columns).unwrap().0.is_none());
        assert_eq!(graph.nodes().len(), 18);
    }

    #[test]
    fn tensor_verdicts_distinguish_source_rejections_from_affine_limits() {
        let graph = ExpressionDag::from_tables(
            vec![
                AtomPayload::Symbol("x".into()),
                AtomPayload::Symbol("selector".into()),
                AtomPayload::NamedAxis,
                AtomPayload::Operator(Operator::Sum),
                AtomPayload::Operator(Operator::Isel),
                AtomPayload::Operator(Operator::Mul),
                AtomPayload::Operator(Operator::Neg),
                AtomPayload::Operator(Operator::Eq),
                AtomPayload::Integer("0x0".into()),
                AtomPayload::Integer("0x1".into()),
                AtomPayload::Operator(Operator::Add),
                AtomPayload::Operator(Operator::Inv),
            ],
            vec![
                (0, vec![]),
                (1, vec![]),
                (2, vec![]),
                (8, vec![]),
                (9, vec![]),
                (3, vec![0, 2]),    // sum(x)
                (4, vec![0, 2, 4]), // literal selection
                (4, vec![0, 2, 1]), // nonliteral selection
                (5, vec![0, 0]),    // nonlinear product
                (6, vec![0, 3]),    // malformed negation
                (7, vec![5, 3]),
                (7, vec![6, 3]),
                (7, vec![7, 3]),
                (7, vec![8, 3]),
                (7, vec![9, 3]),
                (10, vec![]),
                (5, vec![]),
                (6, vec![]),
                (11, vec![]),
            ],
            vec![10, 11, 12, 13, 14, 3, 4, 15, 16, 17, 18],
        )
        .unwrap();
        let mut columns = vec![None; graph.atoms().len()];
        columns[0] = Some(0);
        let (affine, statuses, errors) = graph.classify_rows(&columns).unwrap();
        assert!(affine.is_none());
        assert_eq!(
            statuses,
            vec![
                "unsupported",
                "unsupported",
                "unsupported",
                "unsupported",
                "fallback"
            ]
        );
        assert_eq!(
            errors,
            vec![
                None,
                None,
                Some(("selection", 7)),
                Some(("unsupported", 8)),
                None
            ]
        );
        // Selecting the dynamic selector as an unknown changes the reason.
        columns[1] = Some(1);
        assert_eq!(
            graph.classify_rows(&columns).unwrap().2[2],
            Some(("unsupported", 7))
        );
    }

    #[test]
    fn malformed_or_missing_arithmetic_roots_request_replay() {
        let graph =
            ExpressionDag::from_tables(vec![AtomPayload::Opaque], vec![(0, vec![])], vec![0])
                .unwrap();
        assert!(graph.classify_rows(&[None]).is_none());
    }
}
