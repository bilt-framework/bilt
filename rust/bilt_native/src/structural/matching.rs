//! Maximum-cardinality bipartite matching and coarse Dulmage–Mendelsohn
//! decomposition. Execution matching has a separate weighted objective;
//! these arbitrary maximum matchings must not select execution routes.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::{HashMap, HashSet, VecDeque};

pub(super) type Partition = (Vec<usize>, Vec<usize>, Vec<usize>);

struct Bipartite {
    ids: Vec<usize>,
    attributes: Vec<bool>,
    adjacent: Vec<Vec<usize>>,
}

impl Bipartite {
    /// Compact sparse external IDs without allocating up to their maximum.
    /// Remove supplied attributes on import rather than copying a graph.
    fn new(
        nodes: Vec<usize>,
        attributes: Vec<usize>,
        edges: Vec<(usize, usize)>,
        supplied: Vec<usize>,
    ) -> Result<Self, &'static str> {
        let all: HashSet<_> = nodes.iter().copied().collect();
        if all.len() != nodes.len() {
            return Err("Duplicate incidence node ID.");
        }
        let attributes: HashSet<_> = attributes.into_iter().collect();
        if !attributes.is_subset(&all) {
            return Err("Attribute nodes must belong to the graph.");
        }
        let supplied: HashSet<_> = supplied.into_iter().collect();
        if !supplied.is_subset(&attributes) {
            return Err("Supplied nodes must be attributes.");
        }
        let ids: Vec<_> = nodes
            .into_iter()
            .filter(|id| !supplied.contains(id))
            .collect();
        let indices: HashMap<_, _> = ids
            .iter()
            .enumerate()
            .map(|(index, &id)| (id, index))
            .collect();
        let mut adjacent = vec![Vec::new(); ids.len()];
        for (first, second) in edges {
            if !all.contains(&first) || !all.contains(&second) {
                return Err("Incidence edges must reference existing nodes.");
            }
            if supplied.contains(&first) || supplied.contains(&second) {
                continue;
            }
            if attributes.contains(&first) == attributes.contains(&second) {
                return Err("Every edge must connect an attribute to an operation.");
            }
            let (first, second) = (indices[&first], indices[&second]);
            adjacent[first].push(second);
            adjacent[second].push(first);
        }
        let attributes = ids.iter().map(|id| attributes.contains(id)).collect();
        Ok(Self {
            ids,
            attributes,
            adjacent,
        })
    }

    /// Hopcroft–Karp: a phase finds vertex-disjoint shortest augmenting
    /// paths, using explicit stacks rather than recursive DFS.
    fn maximum_matching(&self) -> Vec<Option<usize>> {
        let mut mates = vec![None; self.ids.len()];
        let mut distance = vec![usize::MAX; self.ids.len()];
        loop {
            let shortest = self.layers(&mates, &mut distance);
            if shortest == usize::MAX {
                return mates;
            }
            let mut cursor = vec![0; self.ids.len()];
            let mut path = Vec::new();
            for root in 0..self.ids.len() {
                if self.attributes[root] && mates[root].is_none() && distance[root] == 0 {
                    path.push(root);
                    self.augment(&mut mates, &mut distance, &mut cursor, &mut path, shortest);
                }
            }
        }
    }

    fn layers(&self, mates: &[Option<usize>], distance: &mut [usize]) -> usize {
        distance.fill(usize::MAX);
        let mut queue = VecDeque::new();
        for (id, &attribute) in self.attributes.iter().enumerate() {
            if attribute && mates[id].is_none() {
                distance[id] = 0;
                queue.push_back(id);
            }
        }
        let mut shortest = usize::MAX;
        while let Some(left) = queue.pop_front() {
            let next_distance = distance[left] + 1;
            if next_distance > shortest {
                continue;
            }
            for &right in &self.adjacent[left] {
                match mates[right] {
                    None => shortest = next_distance,
                    Some(next) if next_distance < shortest && distance[next] == usize::MAX => {
                        distance[next] = next_distance;
                        queue.push_back(next);
                    }
                    _ => {}
                }
            }
        }
        shortest
    }

    fn augment(
        &self,
        mates: &mut [Option<usize>],
        distance: &mut [usize],
        cursor: &mut [usize],
        path: &mut Vec<usize>,
        shortest: usize,
    ) {
        while let Some(&left) = path.last() {
            let next_distance = distance[left] + 1;
            let Some(&right) = self.adjacent[left].get(cursor[left]) else {
                distance[left] = usize::MAX;
                path.pop();
                continue;
            };
            cursor[left] += 1;
            match mates[right] {
                Some(next) if next_distance < shortest && distance[next] == next_distance => {
                    path.push(next);
                }
                None if next_distance == shortest => {
                    // Flip every edge on this path from the free operation
                    // back to the free attribute. Each old mate is the
                    // incoming edge from the preceding attribute.
                    let mut right = right;
                    while let Some(left) = path.pop() {
                        let old = mates[left].replace(right);
                        mates[right] = Some(left);
                        if let Some(old) = old {
                            right = old;
                        }
                    }
                    return;
                }
                _ => {}
            }
        }
    }

    /// Reach unmatched edges going out of the chosen side and matched
    /// edges going back. Starting from unmatched attributes yields the
    /// underdetermined region; starting from operations yields the reverse
    /// alternating traversal and the overdetermined region.
    fn alternating_reachable(&self, mates: &[Option<usize>], from_attributes: bool) -> Vec<bool> {
        let mut reached = vec![false; self.ids.len()];
        let mut pending = Vec::new();
        for (id, &attribute) in self.attributes.iter().enumerate() {
            if attribute == from_attributes && mates[id].is_none() {
                reached[id] = true;
                pending.push(id);
            }
        }
        while let Some(id) = pending.pop() {
            if self.attributes[id] == from_attributes {
                for &next in &self.adjacent[id] {
                    if mates[id] != Some(next) && !std::mem::replace(&mut reached[next], true) {
                        pending.push(next);
                    }
                }
            } else if let Some(next) = mates[id] {
                if !std::mem::replace(&mut reached[next], true) {
                    pending.push(next);
                }
            }
        }
        reached
    }

    fn partition(&self) -> Partition {
        let mates = self.maximum_matching();
        let under = self.alternating_reachable(&mates, true);
        let over = self.alternating_reachable(&mates, false);
        let (mut under_ids, mut well_ids, mut over_ids) = (Vec::new(), Vec::new(), Vec::new());
        for (index, &id) in self.ids.iter().enumerate() {
            debug_assert!(!(under[index] && over[index]));
            if under[index] {
                under_ids.push(id);
            } else if over[index] {
                over_ids.push(id);
            } else {
                well_ids.push(id);
            }
        }
        (under_ids, well_ids, over_ids)
    }
}

/// Perfect matching of a dense, square incidence table. Each row's
/// candidate IDs are validated by its caller. Return the source row per
/// attribute, or None if no perfect assignment exists.
pub(super) fn perfect_square_matching(candidates: &[&[usize]]) -> Option<Vec<usize>> {
    let size = candidates.len();
    let mut adjacent = vec![Vec::new(); 2 * size];
    for (row, attributes) in candidates.iter().enumerate() {
        for &attribute in *attributes {
            adjacent[attribute].push(size + row);
            adjacent[size + row].push(attribute);
        }
    }
    let graph = Bipartite {
        ids: (0..2 * size).collect(),
        attributes: (0..2 * size).map(|id| id < size).collect(),
        adjacent,
    };
    graph.maximum_matching()[..size]
        .iter()
        .map(|mate| mate.map(|row| row - size))
        .collect()
}

#[pyfunction]
pub(crate) fn decompose_incidence(
    nodes: Vec<usize>,
    attributes: Vec<usize>,
    edges: Vec<(usize, usize)>,
    supplied: Vec<usize>,
) -> PyResult<Partition> {
    Bipartite::new(nodes, attributes, edges, supplied)
        .map(|graph| graph.partition())
        .map_err(PyValueError::new_err)
}

/// Dense IDs from finalized expansion: attributes first, then source rows.
pub(super) fn decompose_dense(
    attribute_count: usize,
    rows: impl ExactSizeIterator<Item = impl AsRef<[usize]>>,
) -> Partition {
    let node_count = attribute_count + rows.len();
    let mut adjacent = vec![Vec::new(); node_count];
    for (index, attributes) in rows.enumerate() {
        let row = attribute_count + index;
        for &attribute in attributes.as_ref() {
            adjacent[attribute].push(row);
            adjacent[row].push(attribute);
        }
    }
    Bipartite {
        ids: (0..node_count).collect(),
        attributes: (0..node_count).map(|id| id < attribute_count).collect(),
        adjacent,
    }
    .partition()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn partition(attributes: &[usize], nodes: &[usize], edges: &[(usize, usize)]) -> Partition {
        Bipartite::new(nodes.to_vec(), attributes.to_vec(), edges.to_vec(), vec![])
            .unwrap()
            .partition()
    }

    #[test]
    fn partitions_square_and_rectangular_components() {
        assert_eq!(
            partition(&[0, 1], &[0, 1, 2, 3], &[(2, 0), (2, 1), (3, 0), (3, 1)]),
            (vec![], vec![0, 1, 2, 3], vec![])
        );
        assert_eq!(
            partition(
                &[0, 1, 2],
                &[0, 1, 2, 3, 4, 5],
                &[(3, 0), (3, 1), (4, 2), (5, 2)]
            ),
            (vec![0, 1, 3], vec![], vec![2, 4, 5])
        );
        assert_eq!(partition(&[0], &[0, 12], &[]), (vec![0], vec![], vec![12]));
        assert_eq!(partition(&[], &[], &[]), (vec![], vec![], vec![]));
    }

    #[test]
    fn connected_graph_has_all_three_regions() {
        assert_eq!(
            partition(
                &[0, 1, 2, 3],
                &[0, 1, 2, 3, 4, 5, 6, 7],
                &[(4, 0), (4, 1), (4, 2), (5, 2), (5, 3), (6, 3), (7, 3)]
            ),
            (vec![0, 1, 4], vec![2, 5], vec![3, 6, 7])
        );
    }

    #[test]
    fn sparse_ids_and_supplied_attributes_are_handled_without_dense_allocation() {
        let large = usize::MAX - 1;
        let graph = Bipartite::new(
            vec![12, 30, large, 500],
            vec![12, 30],
            vec![(large, 12), (large, 30), (500, 12)],
            vec![12],
        )
        .unwrap();
        assert_eq!(graph.partition(), (vec![], vec![30, large], vec![500]));
    }

    #[test]
    fn invalid_graphs_are_rejected() {
        assert!(Bipartite::new(vec![0], vec![1], vec![], vec![]).is_err());
        assert!(Bipartite::new(vec![0, 1], vec![0, 1], vec![(0, 1)], vec![]).is_err());
        assert!(Bipartite::new(vec![0], vec![0], vec![(0, 1)], vec![]).is_err());
        assert!(Bipartite::new(vec![0, 0], vec![0], vec![], vec![]).is_err());
        assert!(Bipartite::new(vec![0], vec![], vec![], vec![0]).is_err());
    }

    /// A vertex is exposed in some maximum matching exactly when deleting
    /// it leaves the optimum unchanged. Its neighbors belong to its DM region.
    #[test]
    fn small_graphs_match_exhaustive_cardinality_and_partition() {
        fn maximum(edges: &[(usize, usize)], left: usize, used: u8) -> usize {
            if left == 3 {
                return 0;
            }
            let mut best = maximum(edges, left + 1, used);
            for &(a, b) in edges {
                let bit = 1 << (b - 3);
                if a == left && used & bit == 0 {
                    best = best.max(1 + maximum(edges, left + 1, used | bit));
                }
            }
            best
        }

        let ids = [17, 2, 8, 27, 4, 90];
        for mask in 0..512 {
            let edges: Vec<_> = (0..9)
                .filter(|index| mask & (1 << index) != 0)
                .map(|index| (index / 3, 3 + index % 3))
                .collect();
            for supplied in [vec![], vec![1], vec![0, 2]] {
                let active: Vec<_> = edges
                    .iter()
                    .copied()
                    .filter(|(a, _)| !supplied.contains(a))
                    .collect();
                let graph = Bipartite::new(
                    ids.to_vec(),
                    ids[..3].to_vec(),
                    edges.iter().map(|&(a, b)| (ids[a], ids[b])).collect(),
                    supplied.iter().map(|&id| ids[id]).collect(),
                )
                .unwrap();
                let best = maximum(&active, 0, 0);
                let mates = graph.maximum_matching();
                assert_eq!(mates.iter().flatten().count() / 2, best);
                for (id, mate) in mates.iter().enumerate() {
                    if let Some(mate) = mate {
                        assert_eq!(mates[*mate], Some(id));
                        assert!(graph.adjacent[id].contains(mate));
                    }
                }

                let exposed = |id| {
                    let remaining: Vec<_> = active
                        .iter()
                        .copied()
                        .filter(|&(a, b)| a != id && b != id)
                        .collect();
                    maximum(&remaining, 0, 0) == best
                };
                let mut under = Vec::new();
                let mut well = Vec::new();
                let mut over = Vec::new();
                for id in (0..6).filter(|id| !supplied.contains(id)) {
                    let is_under = if id < 3 {
                        exposed(id)
                    } else {
                        active.iter().any(|&(a, b)| b == id && exposed(a))
                    };
                    let is_over = if id >= 3 {
                        exposed(id)
                    } else {
                        active.iter().any(|&(a, b)| a == id && exposed(b))
                    };
                    assert!(!(is_under && is_over));
                    if is_under {
                        under.push(ids[id]);
                    } else if is_over {
                        over.push(ids[id]);
                    } else {
                        well.push(ids[id]);
                    }
                }
                assert_eq!(
                    graph.partition(),
                    (under, well, over),
                    "mask {mask}, supplied {supplied:?}"
                );
            }
        }
    }

    #[test]
    fn long_augmenting_path_is_iterative() {
        let size = 20_000;
        // Greedy first phase selects all but the last attribute. The
        // remaining augmenting path passes through the entire chain.
        let mut edges = Vec::new();
        for left in 0..size - 1 {
            edges.push((left, size + left));
            edges.push((left, size + left + 1));
        }
        edges.push((size - 1, size));
        let graph =
            Bipartite::new((0..size * 2).collect(), (0..size).collect(), edges, vec![]).unwrap();
        let (under, well, over) = graph.partition();
        assert!(under.is_empty() && over.is_empty());
        assert_eq!(well.len(), size * 2);
    }
}
