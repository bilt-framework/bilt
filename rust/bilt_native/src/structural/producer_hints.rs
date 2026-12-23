//! Candidate coupled producer hints from a partial primitive matching.
//! Unlike a coupling proof, this is only a preference for execution search.

use super::{components, target_closure, NativeMatchingGraph};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Assignment = (usize, usize);

/// Retain graph-derived state while the caller tests candidate closures for
/// symbolic support. Only one closure crosses the Python boundary at a time.
#[pyclass(module = "bilt._native")]
pub(crate) struct NativeProducerHints {
    assigned: Vec<Option<usize>>,
    dependencies: Vec<Option<Vec<usize>>>,
    components: std::vec::IntoIter<Vec<usize>>,
}

impl NativeProducerHints {
    fn from_rows(attribute_count: usize, rows: Vec<Vec<usize>>) -> Result<Self, &'static str> {
        let node_count = attribute_count
            .checked_add(rows.len())
            .filter(|&count| count < u32::MAX as usize)
            .ok_or("Producer hint table exceeds index capacity.")?;
        if rows.iter().flatten().any(|&id| id >= attribute_count) {
            return Err("Producer hint row references an unknown attribute ID.");
        }
        let mut graph = NativeMatchingGraph::empty(node_count);
        for (row, dependencies) in rows.iter().enumerate() {
            let mut candidates = dependencies.clone();
            candidates.sort_unstable();
            candidates.dedup();
            for output in candidates {
                // Preserve row/edge allocation and the unweighted execution
                // matcher's tie policy for partial, rectangular regions.
                graph.insert_edge(attribute_count + row, output, 1);
            }
        }
        let mut assigned = vec![None; attribute_count];
        for (a, b) in graph.match_pairs() {
            assigned[a.min(b)] = Some(a.max(b) - attribute_count);
        }
        Ok(Self::from_assignment(&rows, assigned))
    }

    fn from_assignment(rows: &[Vec<usize>], assigned: Vec<Option<usize>>) -> Self {
        let dependencies: Vec<Option<Vec<usize>>> = assigned
            .iter()
            .enumerate()
            .map(|(output, row)| {
                row.map(|row| {
                    rows[row]
                        .iter()
                        .copied()
                        .filter(|&id| id != output)
                        .collect()
                })
            })
            .collect();
        // SCC discovery works only on the matched attributes, just as the
        // previous hint graph did. The full dependencies remain necessary to
        // reject a cycle whose ancestors include an unmatched attribute.
        let unmatched: Vec<_> = assigned.iter().map(Option::is_none).collect();
        let selected: Vec<_> = (0..assigned.len()).filter(|&id| !unmatched[id]).collect();
        let mut consumers = vec![Vec::new(); assigned.len()];
        for &consumer in &selected {
            for &producer in dependencies[consumer].as_deref().unwrap_or_default() {
                if !unmatched[producer] {
                    consumers[producer].push(consumer);
                }
            }
        }
        let (groups, _) = components(&dependencies, &unmatched, &selected, &consumers);
        Self {
            assigned,
            dependencies,
            components: groups.into_iter(),
        }
    }

    fn next_closed_candidate(&mut self) -> Option<Vec<Assignment>> {
        let supplied = vec![false; self.assigned.len()];
        for component in self.components.by_ref() {
            if component.len() < 2 {
                continue;
            }
            if let Ok(mut closure) = target_closure(&self.dependencies, &supplied, &component) {
                closure.sort_unstable();
                return Some(
                    closure
                        .into_iter()
                        .map(|id| {
                            (
                                id,
                                self.assigned[id].expect("closed dependency has a producer"),
                            )
                        })
                        .collect(),
                );
            }
        }
        None
    }
}

#[pymethods]
impl NativeProducerHints {
    #[new]
    fn new(attribute_count: usize, rows: Vec<Vec<usize>>) -> PyResult<Self> {
        Self::from_rows(attribute_count, rows).map_err(PyValueError::new_err)
    }

    fn next_candidate(&mut self) -> Option<Vec<Assignment>> {
        self.next_closed_candidate()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect(mut hints: NativeProducerHints) -> Vec<Vec<Assignment>> {
        let mut candidates = Vec::new();
        while let Some(candidate) = hints.next_closed_candidate() {
            candidates.push(candidate);
        }
        candidates
    }

    #[test]
    fn square_cycle_is_ready_and_unmatched_cycle_dependencies_are_not() {
        let hints = NativeProducerHints::from_rows(2, vec![vec![0, 1], vec![0, 1]]).unwrap();
        let candidates = collect(hints);
        assert_eq!(candidates.len(), 1);
        assert_eq!(
            candidates[0].iter().map(|&(id, _)| id).collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert_ne!(candidates[0][0].1, candidates[0][1].1);

        let hints = NativeProducerHints::from_assignment(
            &[vec![0, 1, 2], vec![0, 1]],
            vec![Some(0), Some(1), None],
        );
        assert!(collect(hints).is_empty());
    }

    #[test]
    fn includes_acyclic_ancestors_but_excludes_downstream_and_unrelated_rows() {
        let rows = vec![vec![0], vec![0, 1, 2], vec![1, 2], vec![1, 3], vec![4]];
        let hints = NativeProducerHints::from_assignment(&rows, (0..5).map(Some).collect());
        assert_eq!(collect(hints), vec![vec![(0, 0), (1, 1), (2, 2)]]);
    }

    #[test]
    fn continues_after_symbolic_rejection_without_rebuilding_graph() {
        let rows = vec![vec![0, 1], vec![0, 1], vec![2, 3], vec![2, 3]];
        let mut hints = NativeProducerHints::from_rows(4, rows).unwrap();
        let first = hints.next_closed_candidate().unwrap();
        let second = hints.next_closed_candidate().unwrap();
        assert_eq!(first.len(), 2);
        assert_eq!(second.len(), 2);
        assert!(first
            .iter()
            .all(|(id, _)| second.iter().all(|(other, _)| id != other)));
        assert!(hints.next_closed_candidate().is_none());
        assert!(hints.next_closed_candidate().is_none());
    }

    #[test]
    fn rejects_invalid_ids_before_graph_construction() {
        assert!(NativeProducerHints::from_rows(1, vec![vec![1]]).is_err());
        assert!(NativeProducerHints::from_rows(usize::MAX, vec![vec![]]).is_err());
        assert!(collect(NativeProducerHints::from_rows(0, vec![]).unwrap()).is_empty());
    }

    fn reference_closures(rows: &[Vec<usize>], assigned: &[Option<usize>]) -> Vec<Vec<Assignment>> {
        let count = assigned.len();
        let mut reaches = vec![vec![false; count]; count];
        for (output, row) in assigned.iter().enumerate() {
            if let Some(row) = row {
                for &input in &rows[*row] {
                    reaches[output][input] = true;
                }
            }
        }
        for k in 0..count {
            let reachable = reaches[k].clone();
            for row in &mut reaches {
                if row[k] {
                    for (found, &through_k) in row.iter_mut().zip(&reachable) {
                        *found |= through_k;
                    }
                }
            }
        }

        let mut expected = Vec::new();
        for (id, reachable) in reaches.iter().enumerate() {
            let cycle: Vec<_> = (0..count)
                .filter(|&other| reachable[other] && reaches[other][id])
                .collect();
            if cycle.len() < 2 || cycle[0] != id {
                continue;
            }
            let closure: Option<Vec<_>> = (0..count)
                .filter(|&input| reachable[input])
                .map(|input| assigned[input].map(|row| (input, row)))
                .collect();
            if let Some(closure) = closure {
                expected.push(closure);
            }
        }
        expected.sort_unstable();
        expected
    }

    fn three_by_three_rows(mask: usize) -> Vec<Vec<usize>> {
        (0..3)
            .map(|row| {
                (0..3)
                    .filter(|&id| mask & (1 << (3 * row + id)) != 0)
                    .collect()
            })
            .collect()
    }

    #[test]
    fn exhaustive_three_by_three_partial_assignment_closures() {
        for mask in 0..512 {
            let rows = three_by_three_rows(mask);
            for subset in 0..8 {
                let assigned: Vec<_> = (0..3)
                    .map(|id| (subset & (1 << id) != 0 && rows[id].contains(&id)).then_some(id))
                    .collect();
                let expected = reference_closures(&rows, &assigned);
                let mut actual = collect(NativeProducerHints::from_assignment(&rows, assigned));
                actual.sort_unstable();
                assert_eq!(actual, expected, "mask {mask}, subset {subset}");
            }
        }
    }

    #[test]
    fn square_and_rectangular_hints_match_legacy_row_assignment() {
        use rustworkx_core::max_weight_matching::max_weight_matching;
        use rustworkx_core::petgraph::stable_graph::{NodeIndex, StableUnGraph};
        use std::convert::Infallible;

        for mask in 0..512 {
            let rows = three_by_three_rows(mask);
            for (count, rows) in [(3, &rows[..]), (4, &rows[..]), (3, &rows[..2])] {
                // The legacy Python reference builds an unweighted stable
                // graph and preserves its insertion order for matching ties.
                let mut reference = StableUnGraph::<(), ()>::default();
                for _ in 0..count + rows.len() {
                    reference.add_node(());
                }
                for (row, dependencies) in rows.iter().enumerate() {
                    for &port in dependencies {
                        reference.add_edge(NodeIndex::new(count + row), NodeIndex::new(port), ());
                    }
                }
                let mut assigned = vec![None; count];
                for (a, b) in
                    max_weight_matching(&reference, true, |_| Ok::<_, Infallible>(1), false)
                        .unwrap()
                {
                    assigned[a.min(b)] = Some(a.max(b) - count);
                }
                let expected = reference_closures(rows, &assigned);
                let mut actual =
                    collect(NativeProducerHints::from_rows(count, rows.to_vec()).unwrap());
                actual.sort_unstable();
                assert_eq!(
                    actual,
                    expected,
                    "mask {mask}, {count} attributes, {} rows",
                    rows.len()
                );
            }
        }
    }
}
