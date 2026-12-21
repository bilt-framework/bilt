//! Immutable bipartite model topology. A row identifies an equation, a
//! directed transform, or an unresolved child. All IDs are local to this
//! model owner; no Python objects or request-dependent state are stored.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::BTreeMap;

type RowSpec = (usize, Vec<usize>, Option<usize>, bool);
type ChildBoundary = (usize, Vec<usize>, Vec<usize>);
type Scope = (Vec<usize>, Vec<ChildBoundary>, Vec<usize>);

enum RowKind {
    Equation,
    Transform(usize),
    Child,
}

struct Row {
    node: usize,
    attributes: Vec<usize>,
    kind: RowKind,
}

struct Incidence {
    rows: Vec<Row>,
    // Indexed by the original interleaved node IDs. None identifies a row,
    // Some contains the row indices incident to the attribute.
    attribute_rows: Vec<Option<Vec<usize>>>,
}

impl Incidence {
    fn new(
        node_count: usize,
        attributes: Vec<usize>,
        specs: Vec<RowSpec>,
    ) -> Result<Self, &'static str> {
        if attributes.len().checked_add(specs.len()) != Some(node_count) {
            return Err("Incidence node count does not match attribute and row tables.");
        }
        let mut attribute_rows = vec![None; node_count];
        for id in attributes {
            let entry = attribute_rows
                .get_mut(id)
                .ok_or("Invalid incidence attribute ID.")?;
            if entry.replace(Vec::new()).is_some() {
                return Err("Duplicate incidence attribute ID.");
            }
        }
        let mut occupied = attribute_rows
            .iter()
            .map(Option::is_some)
            .collect::<Vec<_>>();
        let mut seen_on_row = vec![usize::MAX; node_count];
        let mut rows = Vec::with_capacity(specs.len());
        for (node, attributes, output, child) in specs {
            let flag = occupied.get_mut(node).ok_or("Invalid incidence row ID.")?;
            if std::mem::replace(flag, true) {
                return Err("Incidence row and attribute IDs must be distinct.");
            }
            let kind = match (output, child) {
                (None, false) => RowKind::Equation,
                (None, true) => RowKind::Child,
                (Some(output), false) if attributes.contains(&output) => RowKind::Transform(output),
                _ => return Err("Invalid incidence transform output or child row."),
            };
            let index = rows.len();
            for &attribute in &attributes {
                let incident = attribute_rows
                    .get_mut(attribute)
                    .and_then(Option::as_mut)
                    .ok_or("Incidence row references a non-attribute ID.")?;
                if std::mem::replace(&mut seen_on_row[attribute], index) == index {
                    return Err("Duplicate attribute on an incidence row.");
                }
                incident.push(index);
            }
            rows.push(Row {
                node,
                attributes,
                kind,
            });
        }
        Ok(Self {
            rows,
            attribute_rows,
        })
    }

    fn contains_attributes(&self, ids: &[usize]) -> bool {
        ids.iter()
            .all(|&id| self.attribute_rows.get(id).is_some_and(Option::is_some))
    }

    /// Preserve original row/attribute edge insertion order for the
    /// transitional rustworkx matching view.
    fn edges(&self) -> Vec<(usize, usize)> {
        self.rows
            .iter()
            .flat_map(|row| {
                row.attributes
                    .iter()
                    .map(move |&attribute| (row.node, attribute))
            })
            .collect()
    }

    fn scope(&self, supplied: &[usize], targets: &[usize]) -> Scope {
        let mut known = vec![false; self.attribute_rows.len()];
        for &id in supplied {
            known[id] = true;
        }
        let mut visible = vec![false; self.attribute_rows.len()];
        let mut attributes = Vec::new();
        for &id in targets {
            if !std::mem::replace(&mut visible[id], true) {
                attributes.push(id);
            }
        }
        let mut visited = known.clone();
        let mut seen_rows = vec![false; self.rows.len()];
        let mut selected = Vec::new();
        let mut required_ports: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut pending = targets.to_vec();
        while let Some(attribute) = pending.pop() {
            if std::mem::replace(&mut visited[attribute], true) {
                continue;
            }
            for &index in self.attribute_rows[attribute]
                .as_deref()
                .unwrap_or_default()
            {
                let row = &self.rows[index];
                match row.kind {
                    RowKind::Child => {
                        // A touched child is opaque, not an equation connecting
                        // all of its ports. The caller decides when to expand it.
                        required_ports.entry(index).or_default().push(attribute);
                        continue;
                    }
                    RowKind::Transform(output) if attribute != output => continue,
                    _ => {}
                }
                if std::mem::replace(&mut seen_rows[index], true) {
                    continue;
                }
                selected.push(index);
                for &connected in &row.attributes {
                    if !std::mem::replace(&mut visible[connected], true) {
                        attributes.push(connected);
                    }
                    if !visited[connected] {
                        pending.push(connected);
                    }
                }
            }
        }

        // Only touched rows and attributes are exported; the complete
        // topology is retained for subsequent, possibly disjoint queries.
        selected.sort_unstable();
        let selected = selected
            .into_iter()
            .map(|index| self.rows[index].node)
            .collect();
        let boundaries = required_ports
            .into_iter()
            .map(|(index, mut required)| {
                let row = &self.rows[index];
                required.sort_unstable();
                let available = row
                    .attributes
                    .iter()
                    .copied()
                    .filter(|&id| known[id])
                    .collect();
                (row.node, available, required)
            })
            .collect();
        attributes.sort_unstable();
        (selected, boundaries, attributes)
    }
}

#[pyclass(frozen, module = "bilt._native")]
pub(crate) struct NativeIncidence {
    topology: Incidence,
}

#[pymethods]
impl NativeIncidence {
    #[new]
    fn new(node_count: usize, attributes: Vec<usize>, rows: Vec<RowSpec>) -> PyResult<Self> {
        let topology =
            Incidence::new(node_count, attributes, rows).map_err(PyValueError::new_err)?;
        Ok(Self { topology })
    }

    fn edges(&self) -> Vec<(usize, usize)> {
        self.topology.edges()
    }

    fn scope(&self, supplied: Vec<usize>, targets: Vec<usize>) -> PyResult<Scope> {
        if !self.topology.contains_attributes(&supplied)
            || !self.topology.contains_attributes(&targets)
        {
            return Err(PyValueError::new_err(
                "Incidence scope references a non-attribute ID.",
            ));
        }
        Ok(self.topology.scope(&supplied, &targets))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scope_respects_direction_children_and_supplied_boundary() {
        // Equation 0: 1, 2. Transform 3: 2 -> 4.
        // Child 5: 4, 6, 7. Equation 8: 6, 9.
        let graph = Incidence::new(
            10,
            vec![1, 2, 4, 6, 7, 9],
            vec![
                (0, vec![1, 2], None, false),
                (3, vec![2, 4], Some(4), false),
                (5, vec![4, 6, 7], None, true),
                (8, vec![6, 9], None, false),
            ],
        )
        .unwrap();
        assert_eq!(
            graph.edges(),
            vec![
                (0, 1),
                (0, 2),
                (3, 2),
                (3, 4),
                (5, 4),
                (5, 6),
                (5, 7),
                (8, 6),
                (8, 9)
            ]
        );
        assert_eq!(graph.scope(&[1], &[2]), (vec![0], vec![], vec![1, 2]));
        assert_eq!(
            graph.scope(&[2, 7], &[4]),
            (vec![3], vec![(5, vec![7], vec![4])], vec![2, 4])
        );
        assert_eq!(
            graph.scope(&[4], &[9]),
            (vec![8], vec![(5, vec![4], vec![6])], vec![6, 9])
        );
        assert_eq!(graph.scope(&[4], &[4]), (vec![], vec![], vec![4]));
        assert_eq!(
            graph.scope(&[7], &[4, 6, 6]),
            (
                vec![0, 3, 8],
                vec![(5, vec![7], vec![4, 6])],
                vec![1, 2, 4, 6, 9]
            )
        );
    }

    #[test]
    fn rejects_malformed_topology() {
        assert!(Incidence::new(2, vec![0], vec![(0, vec![0], None, false)]).is_err());
        assert!(Incidence::new(2, vec![0], vec![(1, vec![1], None, false)]).is_err());
        assert!(Incidence::new(2, vec![0], vec![(1, vec![0, 0], None, false)]).is_err());
        assert!(Incidence::new(2, vec![0], vec![(1, vec![0], Some(1), false)]).is_err());
        assert!(Incidence::new(2, vec![0], vec![(1, vec![0], Some(0), true)]).is_err());
        let graph = Incidence::new(2, vec![0], vec![(1, vec![0], None, false)]).unwrap();
        assert!(!graph.contains_attributes(&[1]));
        assert!(!graph.contains_attributes(&[2]));
    }

    #[test]
    fn scope_is_iterative_for_large_shared_topology() {
        let size = 20_000;
        let rows = (0..size)
            .map(|index| (size + 1 + index, vec![index, index + 1], None, false))
            .collect();
        let graph = Incidence::new(2 * size + 1, (0..=size).collect(), rows).unwrap();
        let (selected, boundaries, visible) = graph.scope(&[0], &[size]);
        assert_eq!(selected.len(), size);
        assert!(boundaries.is_empty());
        assert_eq!(visible.len(), size + 1);
        assert_eq!(graph.scope(&[size], &[size]), (vec![], vec![], vec![size]));
    }
}
