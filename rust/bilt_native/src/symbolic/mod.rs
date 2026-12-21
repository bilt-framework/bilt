mod affine;
mod analysis;
mod atoms;
mod dag;
mod linear_operator;

use affine::{AffineIsolation, ClassifiedRows, InverseIsolation};
use atoms::AtomPayload;
use dag::{AtomId, ExprId, ExpressionDag};
use linear_operator::OperatorFailure;
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;

/// The Python boundary for the immutable native expression graph.
/// Indexed accessors are for tests/inspection, not cross-language traversal.
#[pyclass(frozen, module = "bilt._native")]
pub(crate) struct NativeDag {
    graph: ExpressionDag,
}

fn decode_atoms(atoms: Vec<(String, String)>) -> PyResult<Vec<AtomPayload>> {
    atoms
        .into_iter()
        .map(|(kind, value)| AtomPayload::from_spec(&kind, value).map_err(PyValueError::new_err))
        .collect()
}

impl NativeDag {
    fn expression_id(&self, index: usize) -> PyResult<ExprId> {
        self.graph
            .nodes()
            .get(index)
            .map(|_| ExprId(index))
            .ok_or_else(|| PyIndexError::new_err("Expression index outside native DAG."))
    }

    fn validate_affine_columns(&self, columns: &[Option<usize>]) -> PyResult<()> {
        if columns.len() != self.graph.atoms().len()
            || columns.iter().enumerate().any(|(index, column)| {
                column.is_some()
                    && !matches!(
                        self.graph.atoms()[index],
                        AtomPayload::Symbol(_) | AtomPayload::OpaqueSymbol
                    )
            })
        {
            return Err(PyValueError::new_err("Invalid affine column mapping."));
        }
        Ok(())
    }
}

#[pymethods]
impl NativeDag {
    #[new]
    fn new(
        atoms: Vec<(String, String)>,
        nodes: Vec<(usize, Vec<usize>)>,
        roots: Vec<usize>,
    ) -> PyResult<Self> {
        let graph = ExpressionDag::from_tables(decode_atoms(atoms)?, nodes, roots)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self { graph })
    }

    #[getter]
    fn atom_count(&self) -> usize {
        self.graph.atoms().len()
    }

    #[getter]
    fn node_count(&self) -> usize {
        self.graph.nodes().len()
    }

    #[getter]
    fn roots(&self) -> Vec<usize> {
        self.graph.roots().iter().map(|root| root.0).collect()
    }

    fn atom(&self, index: usize) -> PyResult<(&'static str, String)> {
        self.graph
            .atoms()
            .get(index)
            .map(AtomPayload::specification)
            .ok_or_else(|| PyIndexError::new_err("Atom index outside native DAG."))
    }

    fn node(&self, index: usize) -> PyResult<(usize, Vec<usize>)> {
        let node = self
            .graph
            .nodes()
            .get(index)
            .ok_or_else(|| PyIndexError::new_err("Expression index outside native DAG."))?;
        Ok((
            node.head.0,
            node.children.iter().map(|child| child.0).collect(),
        ))
    }

    /// Make a larger immutable snapshot, retaining the source ID prefix.
    fn extend(
        &self,
        atoms: Vec<(String, String)>,
        nodes: Vec<(usize, Vec<usize>)>,
        roots: Vec<usize>,
    ) -> PyResult<Self> {
        let graph = self
            .graph
            .extend(decode_atoms(atoms)?, nodes, roots)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self { graph })
    }

    /// Return a compact immutable native graph and source identity maps.
    fn project(&self, roots: Vec<usize>) -> PyResult<(Self, Vec<usize>, Vec<usize>)> {
        let roots = roots
            .into_iter()
            .map(|root| self.expression_id(root))
            .collect::<PyResult<Vec<_>>>()?;
        let (graph, atoms, nodes) = self.graph.project(&roots);
        Ok((Self { graph }, atoms, nodes))
    }

    fn subtrees(&self, root: usize) -> PyResult<Vec<usize>> {
        let root = self.expression_id(root)?;
        Ok(self.graph.walk_unique(root).map(|id| id.0).collect())
    }

    fn contains(&self, root: usize, target: usize) -> PyResult<bool> {
        Ok(self
            .graph
            .contains(self.expression_id(root)?, self.expression_id(target)?))
    }

    fn root_symbol_atoms(&self) -> Vec<Vec<usize>> {
        self.graph
            .root_symbol_atoms()
            .into_iter()
            .map(|atoms| atoms.into_iter().map(|id| id.0).collect())
            .collect()
    }

    fn leaf_dependency_mask(&self, selected_atoms: Vec<usize>) -> PyResult<Vec<bool>> {
        let atom_count = self.graph.atoms().len();
        if selected_atoms.iter().any(|&id| id >= atom_count) {
            return Err(PyIndexError::new_err("Atom index outside native DAG."));
        }
        let selected: Vec<_> = selected_atoms.into_iter().map(AtomId).collect();
        Ok(self.graph.leaf_dependency_mask(&selected))
    }

    fn operator_errors(
        &self,
        selected_atoms: Vec<usize>,
        roots: Vec<usize>,
        equalities: bool,
    ) -> PyResult<Vec<Option<OperatorFailure>>> {
        if selected_atoms
            .iter()
            .any(|&id| id >= self.graph.atoms().len())
        {
            return Err(PyIndexError::new_err("Atom index outside native DAG."));
        }
        let roots = roots
            .into_iter()
            .map(|root| self.expression_id(root))
            .collect::<PyResult<Vec<_>>>()?;
        let selected: Vec<_> = selected_atoms.into_iter().map(AtomId).collect();
        let depends = self.graph.leaf_dependency_mask(&selected);
        if equalities {
            self.graph
                .equality_operator_errors(&depends, &roots)
                .ok_or_else(|| {
                    PyValueError::new_err("Linear operator rows require binary equalities.")
                })
        } else {
            let errors = self.graph.linear_operator_errors(&depends);
            Ok(roots.iter().map(|root| errors[root.0]).collect())
        }
    }

    fn classify_rows(&self, columns: Vec<Option<usize>>) -> PyResult<Option<ClassifiedRows>> {
        self.validate_affine_columns(&columns)?;
        Ok(self.graph.classify_rows(&columns))
    }

    fn isolate_inverse(
        &self,
        target: usize,
        swap_sides: bool,
    ) -> PyResult<Option<InverseIsolation>> {
        Ok(self
            .graph
            .isolate_inverse(self.expression_id(target)?, swap_sides))
    }

    fn isolate_affine(&self, columns: Vec<Option<usize>>) -> PyResult<Option<AffineIsolation>> {
        self.validate_affine_columns(&columns)?;
        if columns.iter().flatten().any(|&column| column != 0) {
            return Err(PyValueError::new_err(
                "Scalar isolation only supports target column zero.",
            ));
        }
        Ok(self.graph.isolate_affine(&columns))
    }

    fn occurrence_counts(&self, target: usize) -> PyResult<Vec<Option<u64>>> {
        Ok(self.graph.occurrence_counts(self.expression_id(target)?))
    }
}
