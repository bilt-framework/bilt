//! Request-local forward propagation and child-boundary projection.
//! Source identities, qualified names and symbolic classification stay in Python.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type ForwardRow = (Vec<usize>, Option<(usize, Vec<usize>)>);
type Assignment = (usize, usize);
type BoundaryRow = Option<(Vec<usize>, Option<usize>)>;
type Boundary = (usize, Vec<usize>);

#[pyclass(module = "bilt._native")]
pub(crate) struct NativeForwardProducers {
    rows: Vec<ForwardRow>,
    reached: Vec<bool>,
    pending: Vec<usize>,
}

impl NativeForwardProducers {
    fn from_rows(
        attribute_count: usize,
        rows: Vec<ForwardRow>,
        available: Vec<usize>,
    ) -> Result<Self, &'static str> {
        if available.iter().any(|&id| id >= attribute_count)
            || rows.iter().any(|(attributes, direction)| {
                attributes.iter().any(|&id| id >= attribute_count)
                    || direction.as_ref().is_some_and(|(output, inputs)| {
                        *output >= attribute_count || inputs.iter().any(|&id| id >= attribute_count)
                    })
            })
        {
            return Err("Forward producer table references an unknown attribute ID.");
        }
        let pending = (0..rows.len()).collect();
        let mut reached = vec![false; attribute_count];
        for id in available {
            reached[id] = true;
        }
        Ok(Self {
            rows,
            reached,
            pending,
        })
    }

    /// Preserve the ordered sweep policy: earlier rows can unlock later
    /// rows in the same sweep, and previously deferred rows retry in order.
    fn propagate_ready(&mut self) -> Vec<Assignment> {
        let mut assignments = Vec::new();
        loop {
            let previous = self.pending.len();
            let mut deferred = Vec::new();
            for row in self.pending.drain(..) {
                let (attributes, direction) = &self.rows[row];
                let mut unknown = attributes.iter().copied().filter(|&id| !self.reached[id]);
                let Some(output) = unknown.next() else {
                    continue;
                };
                if unknown.any(|id| id != output)
                    || direction.as_ref().is_some_and(|(declared, inputs)| {
                        *declared != output || inputs.iter().any(|&id| !self.reached[id])
                    })
                {
                    deferred.push(row);
                    continue;
                }
                self.reached[output] = true;
                assignments.push((output, row));
            }
            self.pending = deferred;
            if self.pending.is_empty() || self.pending.len() == previous {
                return assignments;
            }
        }
    }

    fn accept_outputs(&mut self, outputs: &[usize]) -> Result<(), &'static str> {
        if outputs.iter().any(|&id| id >= self.reached.len()) {
            return Err("Accepted producer references an unknown attribute ID.");
        }
        for &output in outputs {
            self.reached[output] = true;
        }
        Ok(())
    }
}

#[pymethods]
impl NativeForwardProducers {
    #[new]
    fn new(attribute_count: usize, rows: Vec<ForwardRow>, available: Vec<usize>) -> PyResult<Self> {
        Self::from_rows(attribute_count, rows, available).map_err(PyValueError::new_err)
    }

    fn propagate(&mut self) -> (Vec<Assignment>, Vec<usize>) {
        (self.propagate_ready(), self.pending.clone())
    }

    fn accept(&mut self, outputs: Vec<usize>) -> PyResult<()> {
        self.accept_outputs(&outputs).map_err(PyValueError::new_err)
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

    #[test]
    fn preserves_sweep_order_and_supplied_values() {
        let rows = vec![
            (vec![1, 2], None),
            (vec![0, 1], None),
            (vec![0, 2], None),
            (vec![2, 3], None),
        ];
        let mut hints = NativeForwardProducers::from_rows(4, rows, vec![0]).unwrap();
        assert_eq!(hints.propagate_ready(), vec![(1, 1), (2, 2), (3, 3)]);
        assert!(hints.pending.is_empty());
    }

    #[test]
    fn directed_transforms_wait_for_declared_inputs_and_never_run_backwards() {
        let rows = vec![
            (vec![0, 1], Some((0, vec![1]))),
            (vec![2], Some((2, vec![2]))),
            (vec![3], Some((3, vec![4]))),
        ];
        let mut hints = NativeForwardProducers::from_rows(5, rows, vec![0]).unwrap();
        assert!(hints.propagate_ready().is_empty());
        assert_eq!(hints.pending, vec![0, 1, 2]);
        hints.accept_outputs(&[4]).unwrap();
        assert_eq!(hints.propagate_ready(), vec![(3, 2)]);
        assert_eq!(hints.pending, vec![0, 1]);
        assert!(hints.accept_outputs(&[5]).is_err());
    }

    #[test]
    fn accepted_coupled_outputs_unlock_remaining_rows() {
        let rows = vec![(vec![0, 1], None), (vec![0, 1], None), (vec![1, 2], None)];
        let mut hints = NativeForwardProducers::from_rows(3, rows, vec![]).unwrap();
        assert!(hints.propagate_ready().is_empty());
        hints.accept_outputs(&[0, 1]).unwrap();
        assert_eq!(hints.propagate_ready(), vec![(2, 2)]);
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
        assert!(NativeForwardProducers::from_rows(1, vec![(vec![1], None)], vec![]).is_err());
        assert!(
            NativeForwardProducers::from_rows(1, vec![(vec![0], Some((0, vec![1])))], vec![])
                .is_err()
        );
        assert!(project(&[Some((vec![0], Some(2)))], &[vec![0]], 0).is_err());
    }
}
