//! Request-local forward propagation and child-boundary projection.
//! Symbolic classification and source objects stay in Python.

use super::expanded_incidence::{ExpandedIncidenceRow, RowDirection};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::Arc;

type Assignment = (usize, usize);
pub(super) type ForwardHints = (Vec<String>, Vec<usize>);
const UNASSIGNED: usize = usize::MAX;

#[pyclass(module = "bilt._native")]
pub(crate) struct NativeForwardProducers {
    attributes: Arc<[String]>,
    rows: Arc<[ExpandedIncidenceRow]>,
    producers: Vec<usize>,
    pending: Vec<usize>,
}

impl NativeForwardProducers {
    pub(super) fn from_rows(
        attributes: Arc<[String]>,
        rows: Arc<[ExpandedIncidenceRow]>,
        pending: Vec<usize>,
    ) -> Self {
        // Expanded rows already exclude the supplied inputs.
        let producers = vec![UNASSIGNED; attributes.len()];
        Self {
            attributes,
            rows,
            producers,
            pending,
        }
    }

    pub(super) fn producer_row(&self, name: &str) -> Option<usize> {
        let attribute = self
            .attributes
            .binary_search_by(|value| value.as_str().cmp(name))
            .ok()?;
        let row = self.producers[attribute];
        (row != UNASSIGNED).then_some(row)
    }

    pub(super) fn producer_rows(&self) -> impl Iterator<Item = (&str, usize)> {
        self.attributes
            .iter()
            .zip(&self.producers)
            .filter(|&(_, &row)| row != UNASSIGNED)
            .map(|(name, &row)| (name.as_str(), row))
    }

    /// Preserve the ordered sweep policy: earlier rows can unlock later
    /// rows in the same sweep, and previously deferred rows retry in order.
    fn propagate_ready(&mut self) -> Vec<Assignment> {
        let mut assignments = Vec::new();
        loop {
            let previous = self.pending.len();
            let mut deferred = Vec::new();
            for offset in self.pending.drain(..) {
                let row = &self.rows[offset];
                let mut unknown = row
                    .attributes
                    .iter()
                    .copied()
                    .filter(|&id| self.producers[id] == UNASSIGNED);
                let Some(output) = unknown.next() else {
                    continue;
                };
                let can_produce = match row.direction {
                    RowDirection::Equation => true,
                    RowDirection::Transform {
                        output: declared,
                        reads_output,
                    } => declared == Some(output) && !reads_output,
                };
                if !can_produce || unknown.next().is_some() {
                    deferred.push(offset);
                    continue;
                }
                self.producers[output] = offset;
                assignments.push((output, offset));
            }
            self.pending = deferred;
            if self.pending.is_empty() || self.pending.len() == previous {
                return assignments;
            }
        }
    }
}

#[pymethods]
impl NativeForwardProducers {
    fn assignments(&self) -> Vec<(String, usize)> {
        self.producer_rows()
            .map(|(name, row)| (name.to_owned(), row))
            .collect()
    }

    pub(super) fn propagate(&mut self) -> ForwardHints {
        let assignments = self.propagate_ready();
        let coupled_rows = self
            .pending
            .iter()
            .copied()
            .filter(|&row| matches!(self.rows[row].direction, RowDirection::Equation));
        (
            assignments
                .into_iter()
                .map(|(id, _)| self.attributes[id].clone())
                .collect(),
            coupled_rows.collect(),
        )
    }

    pub(super) fn accept(&mut self, outputs: Vec<(String, usize)>) -> PyResult<()> {
        let assignments = outputs
            .into_iter()
            .map(|(name, row)| {
                let attribute = self.attributes.binary_search(&name).map_err(|_| {
                    PyValueError::new_err("Accepted producer references an unknown attribute.")
                })?;
                if !self
                    .rows
                    .get(row)
                    .is_some_and(|source| source.attributes.contains(&attribute))
                {
                    return Err(PyValueError::new_err(
                        "Accepted producer row does not contain its output.",
                    ));
                }
                Ok((attribute, row))
            })
            .collect::<PyResult<Vec<_>>>()?;
        for (attribute, row) in assignments {
            self.producers[attribute] = row;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn forward(attributes: &[&str], rows: Vec<ExpandedIncidenceRow>) -> NativeForwardProducers {
        let pending = (0..rows.len()).collect();
        let attributes = attributes.iter().map(|name| (*name).to_owned()).collect();
        NativeForwardProducers::from_rows(attributes, rows.into(), pending)
    }

    fn equation(attributes: Vec<usize>) -> ExpandedIncidenceRow {
        ExpandedIncidenceRow {
            attributes,
            direction: RowDirection::Equation,
        }
    }

    fn transform(
        attributes: Vec<usize>,
        output: Option<usize>,
        reads_output: bool,
    ) -> ExpandedIncidenceRow {
        ExpandedIncidenceRow {
            attributes,
            direction: RowDirection::Transform {
                output,
                reads_output,
            },
        }
    }

    #[test]
    fn preserves_sweep_order_and_original_row_offsets() {
        let rows = vec![
            equation(vec![0, 1]),
            equation(vec![0]),
            equation(vec![1]),
            equation(vec![1, 2]),
        ];
        let mut hints = forward(&["a", "b", "c"], rows);
        assert_eq!(hints.propagate_ready(), vec![(0, 1), (1, 2), (2, 3)]);
        assert!(hints.pending.is_empty());
    }

    #[test]
    fn directed_transforms_wait_for_inputs_and_never_run_backwards() {
        let rows = vec![
            transform(vec![0], None, false),
            transform(vec![1], Some(1), true),
            transform(vec![2, 3], Some(2), false),
            equation(vec![0, 3]),
        ];
        let mut hints = forward(&["a", "b", "c", "d"], rows);
        assert_eq!(hints.propagate(), (vec![], vec![3]));
        hints.accept(vec![("d".into(), 3)]).unwrap();
        assert_eq!(hints.propagate(), (vec!["c".into(), "a".into()], vec![]));
        assert_eq!(hints.pending, vec![1]);
        assert_eq!(hints.producer_row("d"), Some(3));
        assert!(hints.accept(vec![("unknown".into(), 0)]).is_err());
        assert!(hints.accept(vec![("c".into(), 0)]).is_err());
    }

    #[test]
    fn accepted_coupled_outputs_unlock_remaining_rows() {
        let rows = vec![
            equation(vec![0, 1]),
            equation(vec![0, 1]),
            equation(vec![1, 2]),
        ];
        let mut hints = forward(&["a", "b", "c"], rows);
        assert_eq!(hints.propagate(), (vec![], vec![0, 1, 2]));
        hints
            .accept(vec![("a".into(), 0), ("b".into(), 1)])
            .unwrap();
        assert_eq!(hints.propagate(), (vec!["c".into()], vec![]));
        assert!(hints.pending.is_empty());
    }
}
