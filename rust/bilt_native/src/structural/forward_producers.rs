//! Request-local forward propagation and child-boundary projection.
//! Symbolic classification and source objects stay in Python.

use super::expanded_incidence::{ExpandedIncidenceRow, RowDirection};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::Arc;

type Assignment = (usize, usize);
type ForwardHints = (Vec<(String, usize)>, Vec<usize>);
type BoundaryRow = Option<(Vec<usize>, Option<usize>)>;
type Boundary = (usize, Vec<usize>);

#[pyclass(module = "bilt._native")]
pub(crate) struct NativeForwardProducers {
    attributes: Arc<[String]>,
    rows: Arc<[ExpandedIncidenceRow]>,
    reached: Vec<bool>,
    pending: Vec<usize>,
}

impl NativeForwardProducers {
    pub(super) fn from_rows(
        attributes: Arc<[String]>,
        rows: Arc<[ExpandedIncidenceRow]>,
        pending: Vec<usize>,
    ) -> Self {
        // Expanded rows already exclude the supplied inputs.
        let reached = vec![false; attributes.len()];
        Self {
            attributes,
            rows,
            reached,
            pending,
        }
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
                    .filter(|&id| !self.reached[id]);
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
                self.reached[output] = true;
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
                .map(|(id, row)| (self.attributes[id].clone(), row))
                .collect(),
            coupled_rows.collect(),
        )
    }

    fn accept(&mut self, outputs: Vec<String>) -> PyResult<()> {
        let ids = outputs
            .iter()
            .map(|name| {
                self.attributes.binary_search(name).map_err(|_| {
                    PyValueError::new_err("Accepted producer references an unknown attribute.")
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        for id in ids {
            self.reached[id] = true;
        }
        Ok(())
    }
}

/// Return preferred input ports of immediate children reached by the target.
/// IDs are sorted by the caller's names, preserving traversal order.
#[pyfunction]
pub(crate) fn project_child_boundaries(
    rows: Vec<BoundaryRow>,
    child_ports: Vec<Vec<usize>>,
    target: usize,
) -> PyResult<Vec<Boundary>> {
    project(&rows, &child_ports, target).map_err(PyValueError::new_err)
}

fn project(
    rows: &[BoundaryRow],
    child_ports: &[Vec<usize>],
    target: usize,
) -> Result<Vec<Boundary>, &'static str> {
    if target >= rows.len()
        || rows.iter().flatten().any(|(inputs, owner)| {
            inputs.iter().any(|&id| id >= rows.len())
                || owner.is_some_and(|id| id >= child_ports.len())
        })
        || child_ports.iter().flatten().any(|&id| id >= rows.len())
    {
        return Err("Child boundary table references an unknown ID.");
    }
    let mut boundaries = Vec::new();
    let mut visited = vec![false; rows.len()];
    let mut pending = vec![target];
    while let Some(port) = pending.pop() {
        if std::mem::replace(&mut visited[port], true) {
            continue;
        }
        let Some((inputs, owner)) = &rows[port] else {
            continue;
        };
        pending.extend(inputs.iter().copied().filter(|&id| id != port));
        if let Some(child) = owner {
            let ports = &child_ports[*child];
            if ports.contains(&port) {
                if let Some(boundary) = project_boundary(rows, port, ports, *child) {
                    boundaries.push((port, boundary));
                }
            }
        }
    }
    Ok(boundaries)
}

fn project_boundary(
    rows: &[BoundaryRow],
    output: usize,
    ports: &[usize],
    child: usize,
) -> Option<Vec<usize>> {
    let mut pending: Vec<_> = rows[output]
        .as_ref()?
        .0
        .iter()
        .copied()
        .filter(|&id| id != output)
        .collect();
    let mut visited = vec![false; rows.len()];
    let mut boundary = Vec::new();
    while let Some(port) = pending.pop() {
        if port == output {
            return None;
        }
        if std::mem::replace(&mut visited[port], true) {
            continue;
        }
        if ports.contains(&port) {
            boundary.push(port);
            continue;
        }
        let (inputs, owner) = rows[port].as_ref()?;
        if *owner != Some(child) {
            return None;
        }
        pending.extend(inputs.iter().copied().filter(|&id| id != port));
    }
    boundary.sort_unstable();
    Some(boundary)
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
        ];
        let mut hints = forward(&["a", "b", "c", "d"], rows);
        assert_eq!(hints.propagate(), (vec![], vec![]));
        hints.accept(vec!["d".into()]).unwrap();
        assert_eq!(hints.propagate(), (vec![("c".into(), 2)], vec![]));
        assert_eq!(hints.pending, vec![0, 1]);
        assert!(hints.accept(vec!["unknown".into()]).is_err());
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
        hints.accept(vec!["a".into(), "b".into()]).unwrap();
        assert_eq!(hints.propagate(), (vec![("c".into(), 2)], vec![]));
        assert!(hints.pending.is_empty());
    }

    #[test]
    fn projection_stops_at_child_ports_and_rejects_escape_or_cycle() {
        // 0 parent target, 1 child output, 2 child internal, 3 child input.
        let mut rows = vec![
            Some((vec![1], None)),
            Some((vec![2], Some(0))),
            Some((vec![3], Some(0))),
            None,
        ];
        let ports = vec![vec![1, 3]];
        assert_eq!(project(&rows, &ports, 0).unwrap(), vec![(1, vec![3])]);
        rows[2] = Some((vec![1], Some(0)));
        assert!(project(&rows, &ports, 0).unwrap().is_empty());
        rows[2] = Some((vec![3], None));
        assert!(project(&rows, &ports, 0).unwrap().is_empty());
        rows[2] = None;
        assert!(project(&rows, &ports, 0).unwrap().is_empty());
    }

    #[test]
    fn validates_ids_without_python_runtime() {
        assert!(project(&[Some((vec![0], Some(2)))], &[vec![0]], 0).is_err());
    }
}
