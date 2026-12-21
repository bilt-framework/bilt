mod atoms;
mod dag;

use atoms::AtomPayload;
use dag::ExpressionDag;
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;

/// The Python boundary for the immutable native expression graph.
/// Indexed accessors are for tests/inspection, not cross-language traversal.
#[pyclass(frozen, module = "bilt._native")]
pub(crate) struct NativeDag {
    graph: ExpressionDag,
}

#[pymethods]
impl NativeDag {
    #[new]
    fn new(
        atoms: Vec<(String, String)>,
        nodes: Vec<(usize, Vec<usize>)>,
        roots: Vec<usize>,
    ) -> PyResult<Self> {
        let atoms = atoms
            .into_iter()
            .map(|(kind, value)| {
                AtomPayload::from_spec(&kind, value).map_err(PyValueError::new_err)
            })
            .collect::<PyResult<Vec<_>>>()?;
        let graph = ExpressionDag::from_tables(atoms, nodes, roots)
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
}
