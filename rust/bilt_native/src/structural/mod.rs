//! Backend-independent planning of already settled producer assignments.
//! Names are caller-owned IDs ordered lexicographically for producer rows.
//! No symbolic expressions, model objects or backend work enter this pass.

mod candidate_search;
mod candidates;
mod coordinates;
mod coupling;
mod expanded_incidence;
mod expansion;
mod forward_producers;
mod incidence;
mod matching;
mod planning_session;
mod producer_hints;
mod settlement;
pub(crate) use candidate_search::{NativeCandidateSearch, NativeLocalCandidateSearch};
pub(crate) use candidates::NativeMatchingGraph;
pub(crate) use coordinates::NativeCoordinateIncidence;
pub(crate) use coupling::coupled_components;
pub(crate) use expanded_incidence::NativeExpandedIncidence;
pub(crate) use expansion::NativeStructuralExpansion;
pub(crate) use forward_producers::NativeForwardProducers;
pub(crate) use incidence::{NativeIncidence, NativeLocalScope, NativeScopeCache};
pub(crate) use matching::decompose_incidence;
pub(crate) use planning_session::{NativeLocalMatching, NativePlanningSession};
pub(crate) use producer_hints::NativeProducerHints;
pub(crate) use settlement::NativeTargetSettlement;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

type Block = (Vec<usize>, bool);
type PlanResult = (Vec<Block>, Option<usize>);

/// Validate the complete ID table at the binding, then distinguish a missing
/// producer (ordinary route rejection) from an invalid graph (caller error).
#[pyfunction]
pub(crate) fn plan_dependencies(
    rows: Vec<Option<Vec<usize>>>,
    available: Vec<usize>,
    targets: Vec<usize>,
) -> PyResult<PlanResult> {
    if !valid_ids(&rows, &available, &targets) {
        return Err(PyValueError::new_err(
            "Dependency plan references an unknown attribute ID.",
        ));
    }
    Ok(dependency_plan(&rows, &available, &targets))
}

fn valid_ids(rows: &[Option<Vec<usize>>], available: &[usize], targets: &[usize]) -> bool {
    available
        .iter()
        .chain(targets)
        .chain(rows.iter().flatten().flatten())
        .all(|&id| id < rows.len())
}

/// A row at index i supplies the dependencies of producer i. None denotes
/// no producer. Supplied attributes always terminate dependency traversal,
/// even when a candidate producer also exists for them.
fn dependency_plan(
    rows: &[Option<Vec<usize>>],
    available: &[usize],
    targets: &[usize],
) -> PlanResult {
    ordered_dependencies(rows, available, targets, |members| members[0])
}

fn ordered_dependencies(
    rows: &[Option<Vec<usize>>],
    available: &[usize],
    targets: &[usize],
    priority: impl Fn(&[usize]) -> usize,
) -> PlanResult {
    let mut supplied = vec![false; rows.len()];
    for &id in available {
        supplied[id] = true;
    }

    let selected = match target_closure(rows, &supplied, targets) {
        Ok(selected) => selected,
        Err(missing) => return (Vec::new(), Some(missing)),
    };
    if selected.is_empty() {
        return (Vec::new(), None);
    }
    if let [id] = selected.as_slice() {
        let cyclic = rows[*id].as_deref().unwrap_or_default().contains(id);
        return (vec![(vec![*id], cyclic)], None);
    }

    // Rows are consumer-to-producer arcs. The transpose supplies the
    // producer-to-consumer arcs for component discovery and scheduling.
    let mut consumers = vec![Vec::new(); rows.len()];
    for &consumer in &selected {
        for &producer in rows[consumer].as_deref().unwrap_or_default() {
            if !supplied[producer] {
                consumers[producer].push(consumer);
            }
        }
    }
    let (components, membership) = components(rows, &supplied, &selected, &consumers);
    (
        order_blocks(rows, &consumers, components, &membership, priority),
        None,
    )
}

/// Preserve the previous stack traversal order for missing-route diagnostics.
/// Unreachable rows are never selected, and repeated targets/edges are harmless.
fn target_closure(
    rows: &[Option<Vec<usize>>],
    supplied: &[bool],
    targets: &[usize],
) -> Result<Vec<usize>, usize> {
    let mut seen = supplied.to_vec();
    let mut selected = Vec::new();
    let mut pending = targets.to_vec();
    while let Some(id) = pending.pop() {
        if std::mem::replace(&mut seen[id], true) {
            continue;
        }
        let dependencies = rows[id].as_ref().ok_or(id)?;
        selected.push(id);
        pending.extend_from_slice(dependencies);
    }
    Ok(selected)
}

/// Iterative Kosaraju decomposition over the selected graph. Explicit stacks
/// avoid exhausting either language's call stack for large chains or cycles.
fn components(
    rows: &[Option<Vec<usize>>],
    supplied: &[bool],
    selected: &[usize],
    consumers: &[Vec<usize>],
) -> (Vec<Vec<usize>>, Vec<usize>) {
    let mut seen = supplied.to_vec();
    let mut finish = Vec::with_capacity(selected.len());
    let mut pending = Vec::new();
    for &root in selected {
        pending.push((root, false));
        while let Some((id, expanded)) = pending.pop() {
            if expanded {
                finish.push(id);
            } else if !std::mem::replace(&mut seen[id], true) {
                pending.push((id, true));
                pending.extend(
                    rows[id]
                        .as_deref()
                        .unwrap_or_default()
                        .iter()
                        .map(|&child| (child, false)),
                );
            }
        }
    }

    let mut membership = vec![usize::MAX; rows.len()];
    let mut components = Vec::new();
    let mut pending = Vec::new();
    for &root in finish.iter().rev() {
        if membership[root] != usize::MAX {
            continue;
        }
        let component = components.len();
        let mut members = Vec::new();
        pending.push(root);
        while let Some(id) = pending.pop() {
            if membership[id] == usize::MAX {
                membership[id] = component;
                members.push(id);
                pending.extend_from_slice(&consumers[id]);
            }
        }
        members.sort_unstable();
        components.push(members);
    }
    (components, membership)
}

/// Condense SCCs, deduplicate inter-component edges, and schedule with the
/// caller-provided priority as the tie-breaker. Members are sorted, not executed
/// sequentially inside a coupled block. A self-loop is cyclic.
fn order_blocks(
    rows: &[Option<Vec<usize>>],
    consumers: &[Vec<usize>],
    components: Vec<Vec<usize>>,
    membership: &[usize],
    priority: impl Fn(&[usize]) -> usize,
) -> Vec<Block> {
    let mut outgoing = vec![Vec::new(); components.len()];
    let mut indegree = vec![0; components.len()];
    for (component, members) in components.iter().enumerate() {
        for &member in members {
            for &consumer in &consumers[member] {
                let next = membership[consumer];
                if next != component {
                    outgoing[component].push(next);
                }
            }
        }
        outgoing[component].sort_unstable();
        outgoing[component].dedup();
        for &next in &outgoing[component] {
            indegree[next] += 1;
        }
    }
    let mut ready = BinaryHeap::new();
    for (component, members) in components.iter().enumerate() {
        if indegree[component] == 0 {
            ready.push(Reverse((priority(members), component)));
        }
    }
    let mut components = components;
    let mut blocks = Vec::with_capacity(components.len());
    while let Some(Reverse((_, component))) = ready.pop() {
        let members = std::mem::take(&mut components[component]);
        let cyclic = members.len() > 1
            || rows[members[0]]
                .as_deref()
                .unwrap_or_default()
                .contains(&members[0]);
        for &next in &outgoing[component] {
            indegree[next] -= 1;
            if indegree[next] == 0 {
                ready.push(Reverse((priority(&components[next]), next)));
            }
        }
        blocks.push((members, cyclic));
    }
    debug_assert_eq!(blocks.len(), components.len());
    blocks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_and_orders_with_coupling_and_duplicate_edges() {
        // 0 supplied; 1 and 2 feed a cycle (3, 4); 5 consumes it;
        // 6 is an unselected row with a missing producer.
        let rows = vec![
            None,
            Some(vec![0]),
            Some(vec![0]),
            Some(vec![1, 2, 4]),
            Some(vec![3, 1, 1]),
            Some(vec![3, 4]),
            Some(vec![7]),
            None,
        ];
        assert_eq!(
            dependency_plan(&rows, &[0], &[5, 5, 0]),
            (
                vec![
                    (vec![1], false),
                    (vec![2], false),
                    (vec![3, 4], true),
                    (vec![5], false)
                ],
                None
            )
        );
        assert_eq!(dependency_plan(&rows, &[0], &[6]), (vec![], Some(7)));
    }

    #[test]
    fn supplied_boundary_cuts_cycles_and_self_loops_remain_cyclic() {
        let rows = vec![Some(vec![1]), Some(vec![0]), Some(vec![2])];
        assert_eq!(
            dependency_plan(&rows, &[1], &[0]),
            (vec![(vec![0], false)], None)
        );
        assert_eq!(dependency_plan(&rows, &[1], &[1]), (vec![], None));
        assert_eq!(
            dependency_plan(&rows, &[], &[2]),
            (vec![(vec![2], true)], None)
        );
        assert_eq!(
            dependency_plan(&rows, &[], &[0, 2]),
            (vec![(vec![0, 1], true), (vec![2], true)], None)
        );
    }

    #[test]
    fn diagnostics_report_the_first_missing_producer_in_stack_order() {
        let rows = [Some(vec![1, 2]), None, None];
        assert_eq!(dependency_plan(&rows, &[], &[0]), (vec![], Some(2)));
        assert_eq!(dependency_plan(&rows, &[2], &[0]), (vec![], Some(1)));
        assert_eq!(dependency_plan(&rows, &[], &[1]), (vec![], Some(1)));
        assert_eq!(dependency_plan(&rows, &[1], &[1]), (vec![], None));
    }

    #[test]
    fn small_dependency_graphs_match_tarjan_and_ready_set_ordering() {
        use rustworkx_core::petgraph::{algo::tarjan_scc, graphmap::DiGraphMap};
        use std::collections::BTreeSet;

        for mask in 0..512 {
            let rows: Vec<_> = (0..3)
                .map(|id| {
                    Some(
                        (0..3)
                            .filter(|&dep| mask & (1 << (id * 3 + dep)) != 0)
                            .collect::<Vec<_>>(),
                    )
                })
                .collect();
            for supplied in [vec![], vec![0], vec![1, 2]] {
                for targets in [[0, 0], [2, 1], [1, 1]] {
                    let mut selected = BTreeSet::new();
                    let mut pending = targets.to_vec();
                    while let Some(id) = pending.pop() {
                        if !supplied.contains(&id) && selected.insert(id) {
                            pending.extend(rows[id].as_ref().unwrap());
                        }
                    }
                    let mut graph = DiGraphMap::<usize, ()>::new();
                    for &id in &selected {
                        graph.add_node(id);
                        for &dep in rows[id].as_ref().unwrap() {
                            if selected.contains(&dep) {
                                graph.add_edge(dep, id, ());
                            }
                        }
                    }
                    let mut groups = tarjan_scc(&graph);
                    for group in &mut groups {
                        group.sort_unstable();
                    }
                    groups.sort_unstable();
                    let mut ready = BTreeSet::from_iter(supplied.iter().copied());
                    let mut expected = Vec::new();
                    while !groups.is_empty() {
                        let index = groups
                            .iter()
                            .position(|group| {
                                group.iter().all(|&id| {
                                    rows[id]
                                        .as_ref()
                                        .unwrap()
                                        .iter()
                                        .all(|dep| ready.contains(dep) || group.contains(dep))
                                })
                            })
                            .unwrap();
                        let members = groups.remove(index);
                        let cyclic =
                            members.len() > 1 || graph.contains_edge(members[0], members[0]);
                        ready.extend(members.iter().copied());
                        expected.push((members, cyclic));
                    }
                    assert_eq!(
                        dependency_plan(&rows, &supplied, &targets),
                        (expected, None)
                    );
                }
            }
        }
    }

    #[test]
    fn deep_chain_and_cycle_are_iterative() {
        let size: usize = 20_000;
        let mut rows: Vec<_> = (0..size)
            .map(|id| Some(vec![id.saturating_sub(1)]))
            .collect();
        rows[0] = Some(vec![]);
        let (blocks, missing) = dependency_plan(&rows, &[], &[size - 1]);
        assert_eq!(missing, None);
        assert_eq!(blocks.len(), size);
        assert_eq!(blocks[0], (vec![0], false));
        assert_eq!(blocks[size - 1], (vec![size - 1], false));
        rows[0] = Some(vec![size - 1]);
        let (blocks, missing) = dependency_plan(&rows, &[], &[size - 1]);
        assert_eq!(missing, None);
        assert_eq!(blocks, vec![((0..size).collect(), true)]);
    }

    #[test]
    fn rejects_invalid_ids_without_indexing_them() {
        assert!(!valid_ids(&[Some(vec![1])], &[], &[0]));
        assert!(!valid_ids(&[], &[0], &[]));
        assert!(!valid_ids(&[], &[], &[0]));
    }
}
