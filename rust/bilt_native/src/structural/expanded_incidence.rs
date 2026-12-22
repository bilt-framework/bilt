//! The definitive topology of a completed qualified expansion.

use super::matching::{decompose_dense, Partition};
use super::NativeMatchingGraph;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(super) struct ExpandedIncidenceRow {
    pub(super) attributes: Vec<usize>,
    pub(super) direction: RowDirection,
}

pub(super) enum RowDirection {
    Equation,
    Transform(Option<usize>),
}

#[pyclass(module = "bilt._native")]
pub(crate) struct NativeExpandedIncidence {
    attributes: Vec<String>,
    rows: Vec<ExpandedIncidenceRow>,
    partition: Partition,
}

impl NativeExpandedIncidence {
    pub(super) fn new(attributes: Vec<String>, rows: Vec<ExpandedIncidenceRow>) -> Self {
        let partition = decompose_dense(
            attributes.len(),
            rows.iter().map(|row| row.attributes.as_slice()),
        );
        Self {
            attributes,
            rows,
            partition,
        }
    }
}

#[pymethods]
impl NativeExpandedIncidence {
    fn attributes(&self) -> Vec<String> {
        self.attributes.clone()
    }

    fn partition(&self) -> Partition {
        self.partition.clone()
    }

    /// Compact the well-determined region, preserving attribute and source
    /// order and the previous candidate edge insertion order.
    pub(super) fn matching_graph(&self) -> PyResult<(NativeMatchingGraph, Vec<String>)> {
        let well = &self.partition.1;
        if well.len() >= u32::MAX as usize {
            return Err(PyValueError::new_err(
                "Matching node count exceeds index capacity.",
            ));
        }
        let attribute_count = self.attributes.len();
        let split = well.partition_point(|&id| id < attribute_count);
        let (attributes, rows) = well.split_at(split);
        let mut candidate_ids = vec![None; attribute_count];
        let mut names = Vec::with_capacity(attributes.len());
        for (candidate, &attribute) in attributes.iter().enumerate() {
            candidate_ids[attribute] = Some(candidate);
            names.push(self.attributes[attribute].clone());
        }
        let mut graph = NativeMatchingGraph::empty(well.len());
        for (index, &row_id) in rows.iter().enumerate() {
            let row = &self.rows[row_id - attribute_count];
            let node = split + index;
            let candidates = match &row.direction {
                RowDirection::Equation => row.attributes.as_slice(),
                RowDirection::Transform(output) => output.as_slice(),
            };
            for &attribute in candidates {
                if let Some(candidate) = candidate_ids[attribute] {
                    graph.insert_edge(node, candidate, 1);
                }
            }
        }
        Ok((graph, names))
    }
}
