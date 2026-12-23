//! The definitive topology of a completed qualified expansion.

use super::coupling::{coupling, Component};
use super::matching::{decompose_dense, Partition};
use super::{NativeForwardProducers, NativeMatchingGraph};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::borrow::Cow;
use std::sync::Arc;

pub(super) struct ExpandedIncidenceRow {
    pub(super) attributes: Vec<usize>,
    pub(super) direction: RowDirection,
}

pub(super) enum RowDirection {
    Equation,
    Transform {
        output: Option<usize>,
        reads_output: bool,
    },
}

#[pyclass(module = "bilt._native")]
#[derive(Clone)]
pub(crate) struct NativeExpandedIncidence {
    pub(super) attributes: Arc<[String]>,
    pub(super) rows: Arc<[ExpandedIncidenceRow]>,
    partition: Arc<Partition>,
}

impl NativeExpandedIncidence {
    pub(super) fn new(attributes: Vec<String>, rows: Vec<ExpandedIncidenceRow>) -> Self {
        let partition = decompose_dense(
            attributes.len(),
            rows.iter().map(|row| row.attributes.as_slice()),
        );
        Self {
            attributes: attributes.into(),
            rows: rows.into(),
            partition: Arc::new(partition),
        }
    }

    pub(super) fn well_determined(&self) -> (&[usize], &[usize]) {
        let well = &self.partition.1;
        well.split_at(well.partition_point(|&id| id < self.attributes.len()))
    }

    /// Project the complete closed square region with all transform inputs
    /// intact. Map the proof back to full incidence IDs for the caller.
    fn prove_coupling(&self, target: usize) -> Option<Vec<Component>> {
        let (attributes, rows) = self.well_determined();
        if attributes.len() < 2 || attributes.len() != rows.len() {
            return None;
        }
        let dense = attributes.len() == self.attributes.len();
        let compact = |id| {
            if dense {
                Some(id)
            } else {
                attributes.binary_search(&id).ok()
            }
        };
        let target = compact(target)?;
        let mut region = Vec::with_capacity(rows.len());
        for &row in rows {
            let row = &self.rows[row - self.attributes.len()];
            let direction = match row.direction {
                RowDirection::Equation => None,
                RowDirection::Transform { output, .. } => Some(compact(output?)?),
            };
            let dependencies = if dense {
                Cow::Borrowed(row.attributes.as_slice())
            } else {
                Cow::Owned(
                    row.attributes
                        .iter()
                        .map(|&id| compact(id))
                        .collect::<Option<Vec<_>>>()?,
                )
            };
            region.push((dependencies, direction));
        }

        let mut blocks = coupling(&region, target);
        for (attribute, row) in blocks.iter_mut().flatten() {
            *attribute = attributes[*attribute];
            *row = rows[*row] - self.attributes.len();
        }
        Some(blocks)
    }

    pub(super) fn indexed_matching_graph(&self) -> PyResult<NativeMatchingGraph> {
        let (attributes, rows) = self.well_determined();
        let well_count = attributes.len() + rows.len();
        if well_count >= u32::MAX as usize {
            return Err(PyValueError::new_err(
                "Matching node count exceeds index capacity.",
            ));
        }
        let attribute_count = self.attributes.len();
        let mut candidate_ids = vec![None; attribute_count];
        for (candidate, &attribute) in attributes.iter().enumerate() {
            candidate_ids[attribute] = Some(candidate);
        }
        let mut graph = NativeMatchingGraph::empty(well_count);
        for (index, &row_id) in rows.iter().enumerate() {
            let row = &self.rows[row_id - attribute_count];
            let node = attributes.len() + index;
            let candidates = match &row.direction {
                RowDirection::Equation => row.attributes.as_slice(),
                RowDirection::Transform { output, .. } => output.as_slice(),
            };
            for &attribute in candidates {
                if let Some(candidate) = candidate_ids[attribute] {
                    graph.insert_edge(node, candidate, 1);
                }
            }
        }
        Ok(graph)
    }
}

#[pymethods]
impl NativeExpandedIncidence {
    fn attributes(&self) -> Vec<String> {
        self.attributes.to_vec()
    }

    fn partition(&self) -> Partition {
        (*self.partition).clone()
    }

    /// Report overconstrained source offsets or underconstrained attribute
    /// names, with overconstraint taking precedence.
    pub(super) fn validation_issues(&self, target: &str) -> PyResult<(Vec<usize>, Vec<String>)> {
        let target = self
            .attributes
            .binary_search_by(|name| name.as_str().cmp(target))
            .map_err(|_| PyValueError::new_err(format!("Unknown expansion target '{target}'.")))?;
        let (under, _, over) = self.partition.as_ref();
        let attribute_count = self.attributes.len();
        if !over.is_empty() {
            let rows = &over[over.partition_point(|&id| id < attribute_count)..];
            return Ok((
                rows.iter().map(|&id| id - attribute_count).collect(),
                Vec::new(),
            ));
        }
        if under.binary_search(&target).is_err() {
            return Ok((Vec::new(), Vec::new()));
        }
        let attributes = &under[..under.partition_point(|&id| id < attribute_count)];
        Ok((
            Vec::new(),
            attributes
                .iter()
                .map(|&id| self.attributes[id].clone())
                .collect(),
        ))
    }

    fn well_determined_region(&self) -> (Vec<String>, Vec<usize>) {
        let (attributes, rows) = self.well_determined();
        (
            attributes
                .iter()
                .map(|&id| self.attributes[id].clone())
                .collect(),
            rows.iter().map(|&id| id - self.attributes.len()).collect(),
        )
    }

    /// Return target ancestors with their qualified names and source-row
    /// offsets in the full expansion snapshot.
    pub(super) fn coupled_ancestors(&self, target: &str) -> Vec<Vec<(String, usize)>> {
        self.attributes
            .binary_search_by(|name| name.as_str().cmp(target))
            .ok()
            .and_then(|target| self.prove_coupling(target))
            .unwrap_or_default()
            .into_iter()
            .map(|block| {
                block
                    .into_iter()
                    .map(|(attribute, row)| (self.attributes[attribute].clone(), row))
                    .collect()
            })
            .collect()
    }

    #[pyo3(signature = (well_determined=false))]
    pub(super) fn forward_producers(&self, well_determined: bool) -> NativeForwardProducers {
        let pending = if well_determined {
            self.well_determined()
                .1
                .iter()
                .map(|&id| id - self.attributes.len())
                .collect()
        } else {
            (0..self.rows.len()).collect()
        };
        NativeForwardProducers::from_rows(
            Arc::clone(&self.attributes),
            Arc::clone(&self.rows),
            pending,
        )
    }

    /// Compact the well-determined region, preserving attribute and source
    /// order and the previous candidate edge insertion order.
    pub(super) fn matching_graph(&self) -> PyResult<(NativeMatchingGraph, Vec<String>)> {
        let names = self
            .well_determined()
            .0
            .iter()
            .map(|&attribute| self.attributes[attribute].clone())
            .collect();
        Ok((self.indexed_matching_graph()?, names))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_the_target_and_projects_original_source_offsets() {
        let attributes = ["a", "b", "x"].map(String::from).to_vec();
        let equation = |attributes| ExpandedIncidenceRow {
            attributes,
            direction: RowDirection::Equation,
        };
        let incidence = NativeExpandedIncidence::new(
            attributes.clone(),
            vec![equation(vec![0, 1]), equation(vec![2])],
        );
        assert_eq!(incidence.validation_issues("x").unwrap(), (vec![], vec![]));
        assert_eq!(
            incidence.validation_issues("b").unwrap(),
            (vec![], vec!["a".into(), "b".into()])
        );
        assert_eq!(
            incidence.well_determined_region(),
            (vec!["x".into()], vec![1])
        );
        assert!(incidence.validation_issues("missing").is_err());

        let competing = NativeExpandedIncidence::new(
            attributes,
            vec![equation(vec![2]), equation(vec![0, 1]), equation(vec![2])],
        );
        assert_eq!(
            competing.validation_issues("b").unwrap(),
            (vec![0, 2], vec![])
        );
    }

    #[test]
    fn forward_producers_share_source_offsets_in_full_and_well_determined_regions() {
        let equation = |attributes| ExpandedIncidenceRow {
            attributes,
            direction: RowDirection::Equation,
        };
        let incidence = NativeExpandedIncidence::new(
            ["a", "b", "x", "y"].map(String::from).to_vec(),
            vec![
                equation(vec![0, 1]),
                equation(vec![2]),
                equation(vec![2, 3]),
            ],
        );
        let expected = vec!["x".into(), "y".into()];
        let mut full = incidence.forward_producers(false);
        let mut well = incidence.forward_producers(true);
        assert_eq!(full.propagate(), (expected.clone(), vec![0]));
        assert_eq!(well.propagate(), (expected, vec![]));
        for forward in [full, well] {
            assert_eq!(
                forward.producer_rows().collect::<Vec<_>>(),
                [("x", 1), ("y", 2)]
            );
        }
    }

    #[test]
    fn projects_rectangular_coupling_back_to_original_rows() {
        let mut incidence = NativeExpandedIncidence::new(
            ["a", "b", "c", "d"].map(String::from).to_vec(),
            vec![
                ExpandedIncidenceRow {
                    attributes: vec![0, 3],
                    direction: RowDirection::Equation,
                },
                ExpandedIncidenceRow {
                    attributes: vec![1, 2],
                    direction: RowDirection::Transform {
                        output: Some(1),
                        reads_output: false,
                    },
                },
                ExpandedIncidenceRow {
                    attributes: vec![1, 2],
                    direction: RowDirection::Transform {
                        output: Some(2),
                        reads_output: false,
                    },
                },
            ],
        );
        assert_eq!(
            incidence.prove_coupling(1),
            Some(vec![vec![(1, 1), (2, 2)]])
        );
        assert!(incidence.prove_coupling(0).is_none());

        // Exercise the defensive check on a projected region with an
        // external dependency whose producer was omitted.
        Arc::get_mut(&mut incidence.rows).unwrap()[1]
            .attributes
            .insert(0, 0);
        assert!(incidence.prove_coupling(1).is_none());
    }
}
