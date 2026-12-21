//! Shared symbolic arithmetic for affine and inverse-rule isolation. Keep the input DAG immutable;
//! generated expressions use the same atom identities and a local interner.

use super::atoms::{AtomPayload, Operator};
use super::dag::{AtomId, ExprId, ExprNode, ExpressionDag};
use super::linear_operator::OperatorFailure;
use std::collections::{BTreeMap, HashMap};

type NodeRow = (usize, Vec<usize>);
type AffineRow = (Vec<(usize, usize)>, usize);
pub(super) type AffineRows = (Vec<NodeRow>, Vec<AffineRow>);
type RowFailure = (&'static str, usize);
pub(super) type AffineIsolation = (Option<(Vec<NodeRow>, usize)>, Option<RowFailure>);
pub(super) type InverseIsolation = (Vec<NodeRow>, usize, &'static str);
pub(super) type ClassifiedRows = (
    Option<AffineRows>,
    Vec<Option<RowFailure>>,
    Vec<Option<OperatorFailure>>,
);

#[derive(Clone, Copy)]
enum AffineFailure {
    Nonlinear(ExprId),
    Unsupported(ExprId),
    Fallback,
}

impl AffineFailure {
    fn diagnostic(self, root: ExprId) -> RowFailure {
        match self {
            Self::Nonlinear(id) => ("nonlinear", id.0),
            Self::Unsupported(id) => ("unsupported", id.0),
            Self::Fallback => ("fallback", root.0),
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

    /// Extend saturated occurrence counts as generated nodes are appended.
    /// Zero, one, and multiple suffice for inverse-rule validation.
    fn extend_target_counts(&self, target: ExprId, counts: &mut Vec<u8>) {
        for index in counts.len()..self.graph.nodes().len() + self.nodes.len() {
            let id = ExprId(index);
            let count = if id == target {
                1
            } else {
                self.node(id)
                    .children
                    .iter()
                    .fold(0u8, |n, child| (n + counts[child.0]).min(2))
            };
            counts.push(count);
        }
    }

    /// Solve by peeling one inverse operation at a time. The boolean says
    /// whether the returned expression is the RHS or an unsupported source.
    /// None requests the reference for resource limits or malformed shapes.
    fn isolate_inverse(
        &mut self,
        mut lhs: ExprId,
        mut rhs: ExprId,
        target: ExprId,
        counts: &mut Vec<u8>,
    ) -> Option<(ExprId, bool)> {
        // A finite budget also protects atypical non-symbol targets from
        // pathological normalisation. Ordinary inversion strictly descends.
        for _ in 0..=self.graph.nodes().len() {
            lhs = self.simplify(lhs, 0)?;
            rhs = self.simplify(rhs, 0)?;
            if lhs == target {
                return Some((rhs, true));
            }

            let node = self.node(lhs);
            let head = node.head;
            if head == self.neg || head == self.inv {
                let [child] = node.children.as_slice() else {
                    return None;
                };
                lhs = *child;
                rhs = self.intern(head, vec![rhs]);
            } else if head == self.add || head == self.mul {
                self.extend_target_counts(target, counts);
                let mut selected = None;
                let mut others = Vec::with_capacity(node.children.len());
                for &child in &node.children {
                    if counts[child.0] > 0 {
                        if selected.replace(child).is_some() {
                            return None;
                        }
                    } else {
                        others.push(child);
                    }
                }
                lhs = self.simplify(selected?, 0)?;
                if !others.is_empty() {
                    // Match make_sub/make_div exactly, not the affine
                    // add/multiply helpers that also simplify zero and one.
                    let other = self.intern(head, others);
                    let inverse = if head == self.add { self.neg } else { self.inv };
                    let other = self.intern(inverse, vec![other]);
                    let combined = self.intern(head, vec![rhs, other]);
                    rhs = self.simplify(combined, 0)?;
                }
            } else {
                return Some((lhs, false));
            }
        }
        None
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

    fn divide(&mut self, numerator: ExprId, denominator: ExprId) -> Option<ExprId> {
        if self.is_number(numerator, 0) {
            Some(self.zero)
        } else if self.is_number(denominator, 1) {
            Some(numerator)
        } else if self.is_minus_one(denominator) {
            self.negate(numerator)
        } else {
            let reciprocal = self.intern(self.inv, vec![denominator]);
            self.simplify_nary(self.mul, &[numerator, reciprocal], 0)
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
        id: ExprId,
        node: &ExprNode,
        columns: &[Option<usize>],
        depends: &[bool],
        forms: &[Result<Form, AffineFailure>],
    ) -> Result<Form, AffineFailure> {
        use AffineFailure::{Fallback, Nonlinear, Unsupported};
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
                return Err(Nonlinear(id));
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
        } else if matches!(
            self.graph.atoms()[node.head.0],
            AtomPayload::Operator(Operator::Inv | Operator::Pow)
        ) {
            Err(Nonlinear(id))
        } else {
            Err(Unsupported(id))
        }
    }

    fn forms(
        &mut self,
        columns: &[Option<usize>],
        depends: &[bool],
    ) -> Vec<Result<Form, AffineFailure>> {
        let mut forms = Vec::with_capacity(self.graph.nodes().len());
        for (index, node) in self.graph.nodes().iter().enumerate() {
            let form = if depends[index] {
                self.affine(ExprId(index), node, columns, depends, &forms)
            } else {
                Ok(Form::constant(ExprId(index)))
            };
            forms.push(form);
        }
        forms
    }

    fn relation_form(
        &mut self,
        left: &Result<Form, AffineFailure>,
        right: &Result<Form, AffineFailure>,
    ) -> Result<Form, AffineFailure> {
        self.combine(
            left.as_ref().map_err(|error| *error)?.clone(),
            right.as_ref().map_err(|error| *error)?,
            true,
        )
        .ok_or(AffineFailure::Fallback)
    }

    fn equation_row(
        &mut self,
        left: &Result<Form, AffineFailure>,
        right: &Result<Form, AffineFailure>,
    ) -> Result<AffineRow, AffineFailure> {
        let form = self.relation_form(left, right)?;
        let rhs = self.negate(form.constant).ok_or(AffineFailure::Fallback)?;
        Ok((
            form.coefficients
                .into_iter()
                .map(|(column, id)| (column, id.0))
                .collect(),
            rhs.0,
        ))
    }

    /// Export only generated nodes reachable from requested result roots.
    /// Imported IDs are unchanged; generated IDs are compacted in postorder.
    fn export_nodes(self, roots: impl Iterator<Item = usize>) -> (Vec<NodeRow>, Vec<usize>) {
        let source_len = self.graph.nodes().len();
        let mut needed = vec![false; self.nodes.len()];
        for id in roots {
            if id >= source_len {
                needed[id - source_len] = true;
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
        for (index, node) in self.nodes.into_iter().enumerate() {
            if needed[index] {
                remap[index] = source_len + exported.len();
                exported.push((
                    node.head.0,
                    node.children
                        .into_iter()
                        .map(|id| translate_id(id.0, source_len, &remap))
                        .collect(),
                ));
            }
        }
        (exported, remap)
    }

    fn export(self, rows: Vec<AffineRow>) -> AffineRows {
        let source_len = self.graph.nodes().len();
        let roots = rows
            .iter()
            .flat_map(|(coefficients, rhs)| coefficients.iter().map(|(_, id)| *id).chain([*rhs]));
        let (generated, remap) = self.export_nodes(roots);
        let rows = rows
            .into_iter()
            .map(|(coefficients, rhs)| {
                (
                    coefficients
                        .into_iter()
                        .map(|(column, id)| (column, translate_id(id, source_len, &remap)))
                        .collect(),
                    translate_id(rhs, source_len, &remap),
                )
            })
            .collect();
        (generated, rows)
    }
}

fn translate_id(id: usize, source_len: usize, remap: &[usize]) -> usize {
    if id < source_len {
        id
    } else {
        remap[id - source_len]
    }
}

impl ExpressionDag {
    /// Isolate one occurrence in a raw binary relation, including initial
    /// and final normalisation. The caller retains its relation head and target.
    pub(super) fn isolate_inverse(
        &self,
        target: ExprId,
        swap_sides: bool,
    ) -> Option<InverseIsolation> {
        let mut builder = Builder::new(self)?;
        let [root] = &self.roots()[..self.roots().len() - 6] else {
            return None;
        };
        let mut counts = Vec::new();
        builder.extend_target_counts(target, &mut counts);
        // The original conditional guard must precede simplification.
        if self.walk_unique(*root).any(|id| {
            counts[id.0] > 0
                && matches!(
                    self.atoms()[self.nodes()[id.0].head.0],
                    AtomPayload::Operator(Operator::Conditional | Operator::Where)
                )
        }) {
            return Some((Vec::new(), root.0, "masked"));
        }
        let [left, right] = self.nodes()[root.0].children.as_slice() else {
            return None;
        };
        let (lhs, rhs) = if swap_sides {
            (*right, *left)
        } else {
            (*left, *right)
        };
        // Check the source query as well as the normalized orientation. A
        // composite target may disappear or gain occurrences in simplification.
        if counts[lhs.0] != 1 || counts[rhs.0] != 0 {
            return None;
        }
        let lhs = builder.simplify(lhs, 0)?;
        let rhs = builder.simplify(rhs, 0)?;
        builder.extend_target_counts(target, &mut counts);
        if counts[lhs.0] != 1 || counts[rhs.0] != 0 {
            return None;
        }
        let (expression, solved) = builder.isolate_inverse(lhs, rhs, target, &mut counts)?;
        let expression = if solved {
            builder.simplify(expression, 0)?
        } else {
            expression
        };
        let (generated, remap) = builder.export_nodes(std::iter::once(expression.0));
        Some((
            generated,
            translate_id(expression.0, self.nodes().len(), &remap),
            if solved { "isolated" } else { "unsupported" },
        ))
    }

    /// Isolate a repeated symbolic target from one already-simplified binary
    /// relation. Reuse exactly the coefficient construction used for blocks;
    /// preserve the caller's relation head (including non-equalities).
    pub(super) fn isolate_affine(&self, columns: &[Option<usize>]) -> Option<AffineIsolation> {
        let mut builder = Builder::new(self)?;
        let [root] = &self.roots()[..self.roots().len() - 6] else {
            return None;
        };
        let [left, right] = self.nodes()[root.0].children.as_slice() else {
            return None;
        };
        let selected: Vec<_> = columns
            .iter()
            .enumerate()
            .filter_map(|(index, column)| column.map(|_| AtomId(index)))
            .collect();
        let depends = self.leaf_dependency_mask(&selected);
        let forms = builder.forms(columns, &depends);
        let form = match builder.relation_form(&forms[left.0], &forms[right.0]) {
            Ok(form) => form,
            Err(AffineFailure::Fallback) => return None,
            Err(error) => return Some((None, Some(error.diagnostic(*root)))),
        };
        let coefficient = form.coefficients.get(&0).copied().unwrap_or(builder.zero);
        if builder.is_number(coefficient, 0) {
            return Some((None, Some(("cancelled", root.0))));
        }
        let numerator = builder.negate(form.constant)?;
        let rhs = builder.divide(numerator, coefficient)?;
        let (generated, remap) = builder.export_nodes(std::iter::once(rhs.0));
        Some((
            Some((generated, translate_id(rhs.0, self.nodes().len(), &remap))),
            None,
        ))
    }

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
        let forms = builder.forms(columns, &depends);
        let roots = &self.roots()[..self.roots().len() - 6];
        let mut rows = Vec::new();
        let mut failures = Vec::with_capacity(roots.len());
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
                    failures.push(None);
                }
                Err(error) => failures.push(Some(error.diagnostic(root))),
            }
        }
        if rows.len() == roots.len() {
            return Some((Some(builder.export(rows)), failures, Vec::new()));
        }
        // Tensor classification needs no generated expressions: retain entire
        // source equalities for lowering, and identify the first offending
        // source subtree in each row for diagnostics.
        let row_errors = self.equality_operator_errors(&depends, roots)?;
        Some((None, failures, row_errors))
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
        let (affine, failures, errors) = graph.classify_rows(&columns).unwrap();
        assert!(affine.is_none());
        assert_eq!(
            failures,
            vec![
                Some(("unsupported", 5)),
                Some(("unsupported", 6)),
                Some(("unsupported", 7)),
                Some(("nonlinear", 8)),
                Some(("fallback", 14))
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
    fn scalar_isolation_reuses_affine_forms_and_detects_cancellation() {
        let graph = fixture();
        let relation = |root| {
            let mut roots = vec![root];
            roots.extend(
                graph.roots()[graph.roots().len() - 6..]
                    .iter()
                    .map(|id| id.0),
            );
            ExpressionDag::from_tables(
                graph
                    .atoms()
                    .iter()
                    .map(|atom| {
                        let (kind, value) = atom.specification();
                        AtomPayload::from_spec(kind, value).unwrap()
                    })
                    .collect(),
                graph
                    .nodes()
                    .iter()
                    .map(|node| {
                        (
                            node.head.0,
                            node.children.iter().map(|child| child.0).collect(),
                        )
                    })
                    .collect(),
                roots,
            )
            .unwrap()
        };
        // x*a + y = p, isolate x. Only reachable generated RHS nodes
        // are exported, not intermediate coefficient/constant forms.
        let mut columns = vec![None; graph.atoms().len()];
        columns[0] = Some(0);
        let isolated = relation(7).isolate_affine(&columns).unwrap();
        assert_eq!(isolated.1, None);
        let (nodes, rhs) = isolated.0.unwrap();
        assert!(rhs >= graph.nodes().len());
        assert_eq!(nodes.last().unwrap().0, 5); // multiply by reciprocal
        assert_eq!(rhs, graph.nodes().len() + nodes.len() - 1);

        let cancelled = relation(11).isolate_affine(&columns).unwrap();
        assert_eq!(cancelled, (None, Some(("cancelled", 11))));
        assert!(graph.isolate_affine(&columns).is_none()); // not a single relation
    }

    #[test]
    fn inverse_isolation_exports_rhs_and_checks_single_occurrence() {
        let graph = fixture();
        let relation = |root| {
            let mut roots = vec![root];
            roots.extend(
                graph.roots()[graph.roots().len() - 6..]
                    .iter()
                    .map(|id| id.0),
            );
            ExpressionDag::from_tables(
                graph
                    .atoms()
                    .iter()
                    .map(|atom| {
                        let (kind, value) = atom.specification();
                        AtomPayload::from_spec(kind, value).unwrap()
                    })
                    .collect(),
                graph
                    .nodes()
                    .iter()
                    .map(|node| {
                        (
                            node.head.0,
                            node.children.iter().map(|child| child.0).collect(),
                        )
                    })
                    .collect(),
                roots,
            )
            .unwrap()
        };
        let (generated, rhs, verdict) = relation(7).isolate_inverse(ExprId(0), false).unwrap();
        assert_eq!(verdict, "isolated");
        assert_eq!(rhs, graph.nodes().len() + generated.len() - 1);
        assert_eq!(generated.last().unwrap().0, 5); // multiply by reciprocal
        assert!(relation(7).isolate_inverse(ExprId(0), true).is_none());
        assert!(relation(11).isolate_inverse(ExprId(0), false).is_none());
    }

    #[test]
    fn malformed_or_missing_arithmetic_roots_request_replay() {
        let graph =
            ExpressionDag::from_tables(vec![AtomPayload::Opaque], vec![(0, vec![])], vec![0])
                .unwrap();
        assert!(graph.classify_rows(&[None]).is_none());
    }
}
