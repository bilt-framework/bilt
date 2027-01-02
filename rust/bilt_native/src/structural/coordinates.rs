//! Bounded scalar residuals use dense unknown IDs followed by residual IDs.
//! Structural determinacy and the chosen execution matching remain distinct.

use super::{matching::decompose_dense, ordered_dependencies, NativeMatchingGraph};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type CoordinateBlocks = Vec<Vec<(usize, usize)>>;

/// Materialize bounded incidence one residual at a time. The Python iterator
/// applies named-axis relations and never needs a second graph or edge list.
#[pyclass(frozen, module = "bilt._native")]
pub(crate) struct NativeCoordinateIncidence {
    unknowns: usize,
    rows: Vec<Vec<usize>>,
}

#[pymethods]
impl NativeCoordinateIncidence {
    #[new]
    fn new(unknowns: usize, rows: &Bound<'_, PyAny>, max_edges: usize) -> PyResult<Self> {
        let mut incidence = Self {
            unknowns,
            rows: Vec::new(),
        };
        let mut remaining = max_edges;
        for item in rows.try_iter()? {
            let row: Vec<usize> = item?.extract()?;
            if row.iter().any(|&id| id >= unknowns) {
                return Err(PyValueError::new_err("Unknown coordinate ID."));
            }
            remaining = remaining.checked_sub(row.len()).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "Expanding structural incidence exceeds the {max_edges} edge limit."
                ))
            })?;
            incidence.rows.push(row);
        }
        Ok(incidence)
    }

    fn known_only(&self) -> Vec<usize> {
        self.rows
            .iter()
            .enumerate()
            .filter_map(|(i, row)| row.is_empty().then_some(i))
            .collect()
    }

    /// Inspection only. Planning uses the stored rows directly.
    fn rows(&self) -> Vec<Vec<usize>> {
        self.rows.clone()
    }

    fn blocks(
        &self,
        keys: Vec<(usize, usize)>,
        targets: Vec<usize>,
    ) -> PyResult<Option<CoordinateBlocks>> {
        if keys.len() != self.unknowns || targets.iter().any(|&id| id >= self.unknowns) {
            return Err(PyValueError::new_err("Unknown coordinate ID."));
        }
        if targets.is_empty() {
            return Ok(Some(Vec::new()));
        }
        Ok(plan(&self.rows, &keys, &targets))
    }
}

fn plan(
    rows: &[Vec<usize>],
    keys: &[(usize, usize)],
    targets: &[usize],
) -> Option<CoordinateBlocks> {
    let count = keys.len();
    let (under, _, over) = decompose_dense(count, rows.iter());
    let mut invalid = vec![false; count + rows.len()];
    for id in under.into_iter().chain(over) {
        invalid[id] = true;
    }
    if targets.iter().any(|&id| invalid[id]) {
        return None;
    }

    // Keep insertion order and the same maximum-cardinality matcher as
    // the coordinate planner. Never use an arbitrary DM mate for execution.
    let mut graph = NativeMatchingGraph::empty(count + rows.len());
    for (row, inputs) in rows.iter().enumerate() {
        for &input in inputs {
            graph.insert_edge(count + row, input, 1);
        }
    }
    let mut dependencies = vec![None; count];
    let mut residual = vec![0; count];
    for (a, b) in graph.match_pairs() {
        let (output, row) = (a.min(b), a.max(b) - count);
        residual[output] = row;
        dependencies[output] = Some(
            rows[row]
                .iter()
                .copied()
                .filter(|&id| id != output)
                .collect(),
        );
    }
    // The first member is selected by numeric coordinate order. Independent
    // blocks use that member's display order, including multi-digit indices.
    let (blocks, missing) = ordered_dependencies(&dependencies, &[], targets, |members| {
        let first = members
            .iter()
            .copied()
            .min_by_key(|&id| keys[id].0)
            .unwrap();
        keys[first].1
    });
    if missing.is_some() {
        return None;
    }
    Some(
        blocks
            .into_iter()
            .map(|(mut members, _)| {
                members.sort_unstable_by_key(|&id| keys[id].0);
                members.into_iter().map(|id| (id, residual[id])).collect()
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_target_closure_and_distinct_orderings() {
        let keys = [(1, 0), (0, 2), (2, 1), (3, 3), (4, 4)];
        let rows = [vec![0, 1], vec![0, 1], vec![2], vec![0, 3], vec![]];
        let blocks = plan(&rows, &keys, &[3, 2]).unwrap();
        let ids: Vec<Vec<_>> = blocks
            .iter()
            .map(|block| block.iter().map(|p| p.0).collect())
            .collect();
        assert_eq!(ids, [vec![2], vec![1, 0], vec![3]]);
        assert!(plan(&rows, &keys, &[4]).is_none());
        assert!(plan(&[vec![0], vec![0]], &keys, &[0]).is_none());
    }
}
