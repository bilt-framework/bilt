//! Immutable bipartite model topology. A row identifies an equation, a
//! directed transform, or an unresolved child. All IDs are local to this
//! model owner; no Python objects or request-dependent state are stored.

use super::candidates::NativeMatchingGraph;
use super::matching::decompose_incidence;
use super::settlement::Row as SettlementRow;
use super::{NativeForwardProducers, NativeLocalCandidateSearch, NativeStructuralExpansion};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

type RowSpec = (usize, Vec<usize>, Option<usize>, bool);
type ChildBoundary = (usize, Vec<usize>, Vec<usize>);
pub(super) type Scope = (Vec<usize>, Vec<ChildBoundary>, Vec<usize>);
type NamedNodes = Vec<(String, usize)>;

enum RowKind {
    Equation,
    Transform(usize),
    Child,
}

pub(super) struct Row {
    node: usize,
    pub(super) attributes: Vec<usize>,
    planning_attributes: Vec<usize>,
    kind: RowKind,
    pub(super) reads_output: bool,
}

impl Row {
    pub(super) fn transform_output(&self) -> Option<usize> {
        match self.kind {
            RowKind::Transform(output) => Some(output),
            _ => None,
        }
    }
}

pub(super) struct Incidence {
    rows: Vec<Row>,
    // Indexed by the original interleaved node IDs. None identifies a row,
    // Some contains the row indices incident to the attribute.
    attribute_rows: Vec<Option<Vec<usize>>>,
    attribute_ranks: Vec<Option<usize>>,
    row_indices: Vec<Option<usize>>,
    attribute_nodes: Vec<usize>,
    named_nodes: Option<NamedNodes>,
    attribute_ids: HashMap<String, usize>,
    child_rows: HashMap<String, usize>,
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
        let mut attribute_ranks = vec![None; node_count];
        for (rank, &id) in attributes.iter().enumerate() {
            let entry = attribute_rows
                .get_mut(id)
                .ok_or("Invalid incidence attribute ID.")?;
            if entry.replace(Vec::new()).is_some() {
                return Err("Duplicate incidence attribute ID.");
            }
            attribute_ranks[id] = Some(rank);
        }
        let mut occupied = attribute_rows
            .iter()
            .map(Option::is_some)
            .collect::<Vec<_>>();
        let mut seen_on_row = vec![usize::MAX; node_count];
        let mut row_indices = vec![None; node_count];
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
            let mut planning_attributes: Vec<_> = attributes
                .iter()
                .map(|&attribute| attribute_ranks[attribute].expect("validated attribute ID"))
                .collect();
            planning_attributes.sort_unstable();
            row_indices[node] = Some(index);
            rows.push(Row {
                node,
                attributes,
                planning_attributes,
                kind,
                reads_output: false,
            });
        }
        Ok(Self {
            rows,
            attribute_rows,
            attribute_ranks,
            row_indices,
            attribute_nodes: attributes,
            named_nodes: None,
            attribute_ids: HashMap::new(),
            child_rows: HashMap::new(),
        })
    }

    fn set_named_nodes(&mut self, nodes: NamedNodes) -> Result<(), &'static str> {
        if nodes.len() != self.row_indices.len() {
            return Err("Incidence names must match the node table.");
        }
        for row in &self.rows {
            let (name, source) = &nodes[row.node];
            if !self.row_indices.get(*source).is_some_and(Option::is_some) {
                return Err("Incidence source identity must reference a row.");
            }
            if matches!(row.kind, RowKind::Child)
                && row.attributes.iter().any(|&port| {
                    nodes[port]
                        .0
                        .strip_prefix(name)
                        .and_then(|suffix| suffix.strip_prefix('.'))
                        .is_none()
                })
            {
                return Err("Incidence child ports must be qualified by their instance name.");
            }
        }
        let attribute_ids: HashMap<_, _> = nodes
            .iter()
            .enumerate()
            .filter(|(node, _)| self.attribute_ranks[*node].is_some())
            .map(|(node, (name, _))| (name.clone(), node))
            .collect();
        if attribute_ids.len() != self.attribute_nodes.len() {
            return Err("Incidence attribute names must be unique.");
        }
        self.attribute_ids = attribute_ids;
        self.child_rows = self
            .rows
            .iter()
            .enumerate()
            .filter(|(_, row)| matches!(row.kind, RowKind::Child))
            .map(|(index, row)| (nodes[row.node].0.clone(), index))
            .collect();
        self.named_nodes = Some(nodes);
        Ok(())
    }

    pub(super) fn attribute_id(&self, name: &str) -> Option<usize> {
        self.attribute_ids.get(name).copied()
    }

    pub(super) fn named_source(&self, node: usize) -> Option<(&str, usize)> {
        let (name, source) = self.named_nodes.as_ref()?.get(node)?;
        Some((name, *source))
    }

    pub(super) fn attribute_node(&self, rank: usize) -> Option<usize> {
        self.attribute_nodes.get(rank).copied()
    }

    pub(super) fn attribute_rank(&self, name: &str) -> Option<usize> {
        self.attribute_ranks[self.attribute_id(name)?]
    }

    pub(super) fn self_reading_rows(&self) -> Vec<usize> {
        self.rows
            .iter()
            .filter(|row| row.reads_output)
            .map(|row| row.node)
            .collect()
    }

    pub(super) fn source_id(&self, node: usize) -> Option<usize> {
        self.row_indices.get(node).copied().flatten()?;
        Some(self.named_source(node).map_or(node, |(_, source)| source))
    }

    pub(super) fn child_instance_id(&self, name: &str) -> Option<usize> {
        self.child_rows.get(name).copied()
    }

    pub(super) fn is_child_port(&self, child: &str, port: &str) -> bool {
        self.child_instance_id(child)
            .zip(self.attribute_id(port))
            .is_some_and(|(row, id)| self.rows[row].attributes.contains(&id))
    }

    pub(super) fn has_names(&self) -> bool {
        self.named_nodes.is_some()
    }

    pub(super) fn row(&self, node: usize) -> &Row {
        &self.rows[self.row_indices[node].expect("scope contains only known rows")]
    }

    pub(super) fn rank_pair(
        &self,
        graph: &NativeMatchingGraph,
        first: usize,
        second: usize,
    ) -> Option<(usize, usize)> {
        let first = graph.payload(first)?.0;
        let second = graph.payload(second)?.0;
        let rank = |node| self.attribute_ranks.get(node).copied().flatten();
        let is_row = |node| self.row_indices.get(node).is_some_and(Option::is_some);
        match (rank(first), rank(second)) {
            (Some(attribute), None) if is_row(second) => Some((attribute, second)),
            (None, Some(attribute)) if is_row(first) => Some((attribute, first)),
            _ => None,
        }
    }

    pub(super) fn settlement_rows(
        &self,
        assignments: Vec<(usize, usize)>,
        self_reading: &[usize],
    ) -> Result<Vec<Option<SettlementRow>>, &'static str> {
        let mut rows = vec![None; self.attribute_nodes.len()];
        for (output, source) in assignments {
            let index = self
                .row_indices
                .get(source)
                .copied()
                .flatten()
                .ok_or("Settlement candidate references an unknown source row.")?;
            let row = &self.rows[index];
            if row.planning_attributes.binary_search(&output).is_err()
                || matches!(row.kind, RowKind::Transform(id) if self.attribute_ranks[id] != Some(output))
            {
                return Err("Settlement candidate has an invalid output for its source row.");
            }
            let spec = match row.kind {
                RowKind::Child => (source, Vec::new(), row.planning_attributes.clone(), true),
                _ => {
                    let include_output =
                        matches!(row.kind, RowKind::Transform(_)) && self_reading.contains(&source);
                    let dependencies = row
                        .planning_attributes
                        .iter()
                        .copied()
                        .filter(|&id| include_output || id != output)
                        .collect();
                    (source, dependencies, Vec::new(), false)
                }
            };
            if rows[output].replace(spec).is_some() {
                return Err("Settlement candidate has duplicate outputs.");
            }
        }
        Ok(rows)
    }

    pub(super) fn contains_attributes(&self, ids: &[usize]) -> bool {
        ids.iter()
            .all(|&id| self.attribute_rows.get(id).is_some_and(Option::is_some))
    }

    /// Preserve original row/attribute edge insertion order for inspection
    /// and matching parity checks.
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

    /// Build the execution candidate graph, preserving the former stable
    /// graph's edge insertion/removal order (including child node reuse).
    fn candidates(&self, supplied: &[usize], self_reading: &[usize]) -> NativeMatchingGraph {
        let mut known = vec![false; self.attribute_rows.len()];
        for &id in supplied {
            known[id] = true;
        }
        let mut self_reads = vec![false; known.len()];
        for &id in self_reading {
            self_reads[id] = true;
        }
        let mut graph = NativeMatchingGraph::empty(known.len());
        for row in &self.rows {
            let missing = row.attributes.iter().filter(|&&id| !known[id]).count();
            for &attribute in &row.attributes {
                let ready = match row.kind {
                    RowKind::Equation => missing == 1 && !known[attribute],
                    RowKind::Transform(output) => {
                        attribute == output && missing == 1 && !self_reads[row.node]
                    }
                    RowKind::Child => false,
                };
                graph.insert_edge(row.node, attribute, i128::from(ready));
            }
        }
        for row in &self.rows {
            match row.kind {
                RowKind::Transform(output) => {
                    // StableGraph visits outgoing neighbours in reverse insertion order.
                    for &attribute in row.attributes.iter().rev() {
                        if attribute != output {
                            graph.drop_edge(row.node, attribute);
                        }
                    }
                }
                RowKind::Child => {
                    graph.drop_node(row.node);
                    for &attribute in &row.attributes {
                        if !known[attribute] {
                            graph.insert_child(row.node, attribute);
                        }
                    }
                }
                RowKind::Equation => {}
            }
        }
        for &id in supplied {
            graph.drop_node(id);
        }
        graph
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

type ScopeKey = (usize, Vec<usize>, Vec<usize>);

/// Scope results share the immutable topology and expire with the caller's batch.
#[pyclass(frozen, module = "bilt._native")]
pub(crate) struct NativeScopeCache {
    entries: Mutex<HashMap<ScopeKey, NativeLocalScope>>,
}

#[pymethods]
impl NativeScopeCache {
    #[new]
    pub(super) fn new() -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
        }
    }

    /// Number of distinct native queries retained in this batch.
    pub(super) fn entry_count(&self) -> usize {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }
}

impl NativeScopeCache {
    /// Inputs are already validated model IDs. Query order is immaterial because
    /// the walk emits rows, boundaries and attributes in deterministic order.
    pub(super) fn scope_for(
        &self,
        topology: &Arc<Incidence>,
        mut supplied: Vec<usize>,
        mut targets: Vec<usize>,
    ) -> NativeLocalScope {
        for ids in [&mut supplied, &mut targets] {
            ids.sort_unstable();
            ids.dedup();
        }
        // The cached value retains the Arc, so the address cannot be reused
        // for another topology while this key is live.
        let key = (Arc::as_ptr(topology) as usize, supplied, targets);
        let mut entries = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(scope) = entries.get(&key) {
            return scope.clone();
        }
        let scope = NativeLocalScope::from_topology(topology, &key.1, &key.2);
        entries.insert(key, scope.clone());
        scope
    }
}

/// Immutable, reusable scope evidence whose IDs belong to the retained model.
#[pyclass(frozen, module = "bilt._native")]
#[derive(Clone)]
pub(crate) struct NativeLocalScope {
    topology: Arc<Incidence>,
    scope: Arc<Scope>,
}

#[pymethods]
impl NativeLocalScope {
    fn snapshot(&self) -> Scope {
        (*self.scope).clone()
    }
}

impl NativeLocalScope {
    pub(super) fn from_topology(
        topology: &Arc<Incidence>,
        supplied: &[usize],
        targets: &[usize],
    ) -> Self {
        let mut scope = topology.scope(supplied, targets);
        scope
            .2
            .sort_unstable_by_key(|&id| topology.attribute_ranks[id]);
        Self {
            topology: Arc::clone(topology),
            scope: Arc::new(scope),
        }
    }

    pub(super) fn named_parts(&self) -> Option<(&Incidence, &NamedNodes, &Scope)> {
        Some((
            &self.topology,
            self.topology.named_nodes.as_ref()?,
            &self.scope,
        ))
    }
}

#[pyclass(frozen, module = "bilt._native")]
pub(crate) struct NativeIncidence {
    pub(super) topology: Arc<Incidence>,
}

#[pymethods]
impl NativeIncidence {
    #[new]
    #[pyo3(signature = (node_count, attributes, rows, named_nodes=None, self_reading_transforms=Vec::new()))]
    pub(super) fn new(
        node_count: usize,
        attributes: Vec<usize>,
        rows: Vec<RowSpec>,
        named_nodes: Option<NamedNodes>,
        self_reading_transforms: Vec<usize>,
    ) -> PyResult<Self> {
        let mut topology =
            Incidence::new(node_count, attributes, rows).map_err(PyValueError::new_err)?;
        if let Some(nodes) = named_nodes {
            topology
                .set_named_nodes(nodes)
                .map_err(PyValueError::new_err)?;
        }
        for id in self_reading_transforms {
            let row = topology
                .row_indices
                .get(id)
                .and_then(|&index| index)
                .map(|index| &mut topology.rows[index])
                .filter(|row| matches!(row.kind, RowKind::Transform(_)))
                .ok_or_else(|| {
                    PyValueError::new_err("Self-reading incidence row must be a transform.")
                })?;
            row.reads_output = true;
        }
        Ok(Self {
            topology: Arc::new(topology),
        })
    }

    fn edges(&self) -> Vec<(usize, usize)> {
        self.topology.edges()
    }

    fn decompose(&self, supplied: Vec<usize>) -> PyResult<(Vec<usize>, Vec<usize>, Vec<usize>)> {
        let attributes = self
            .topology
            .attribute_rows
            .iter()
            .enumerate()
            .filter_map(|(id, rows)| rows.as_ref().map(|_| id))
            .collect();
        decompose_incidence(
            (0..self.topology.attribute_rows.len()).collect(),
            attributes,
            self.topology.edges(),
            supplied,
        )
    }

    pub(super) fn matching_graph(
        &self,
        supplied: Vec<usize>,
        self_reading: Vec<usize>,
    ) -> PyResult<NativeMatchingGraph> {
        if !self.topology.contains_attributes(&supplied)
            || self_reading.iter().any(|&id| {
                !self
                    .topology
                    .rows
                    .iter()
                    .any(|row| row.node == id && matches!(row.kind, RowKind::Transform(_)))
            })
        {
            return Err(PyValueError::new_err("Invalid matching boundary IDs."));
        }
        Ok(self.topology.candidates(&supplied, &self_reading))
    }

    fn scope(&self, supplied: Vec<usize>, targets: Vec<usize>) -> PyResult<Scope> {
        self.query_scope(&supplied, &targets)
    }

    #[pyo3(signature = (supplied, targets, cache=None))]
    fn indexed_scope(
        &self,
        supplied: Vec<usize>,
        targets: Vec<usize>,
        cache: Option<&NativeScopeCache>,
    ) -> PyResult<NativeLocalScope> {
        self.validate_scope_ids(&supplied, &targets)?;
        Ok(match cache {
            Some(cache) => cache.scope_for(&self.topology, supplied, targets),
            None => NativeLocalScope::from_topology(&self.topology, &supplied, &targets),
        })
    }
}

impl NativeIncidence {
    pub(super) fn start_local_search(
        &self,
        mut supplied: Vec<usize>,
        target: Option<usize>,
        preferences: Option<(&NativeStructuralExpansion, &NativeForwardProducers)>,
    ) -> PyResult<NativeLocalCandidateSearch> {
        let node = |rank| {
            self.topology
                .attribute_node(rank)
                .ok_or_else(|| PyValueError::new_err("Invalid matching boundary rank."))
        };
        for rank in &mut supplied {
            *rank = node(*rank)?;
        }
        let target = target.map(node).transpose()?;
        let self_reading = self.topology.self_reading_rows();
        let mut graph = self.topology.candidates(&supplied, &self_reading);
        if let Some((expansion, forward)) = preferences {
            if !expansion.has_root(&self.topology) {
                return Err(PyValueError::new_err(
                    "Matching preferences belong to a different model.",
                ));
            }
            expansion.prefer_producers(forward, &mut graph);
        }
        Ok(NativeLocalCandidateSearch::new(
            Arc::clone(&self.topology),
            graph,
            target,
        ))
    }

    fn query_scope(&self, supplied: &[usize], targets: &[usize]) -> PyResult<Scope> {
        self.validate_scope_ids(supplied, targets)?;
        Ok(self.topology.scope(supplied, targets))
    }

    fn validate_scope_ids(&self, supplied: &[usize], targets: &[usize]) -> PyResult<()> {
        if !self.topology.contains_attributes(supplied)
            || !self.topology.contains_attributes(targets)
        {
            return Err(PyValueError::new_err(
                "Incidence scope references a non-attribute ID.",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scope_cache_keys_use_topology_and_canonical_input_and_target_sets() {
        let model = || {
            NativeIncidence::new(
                4,
                vec![0, 1, 2],
                vec![(3, vec![0, 1, 2], None, false)],
                None,
                vec![],
            )
            .unwrap()
        };
        let first = model();
        let second = model();
        let cache = NativeScopeCache::new();
        let query = |model: &NativeIncidence, supplied, targets| {
            model
                .indexed_scope(supplied, targets, Some(&cache))
                .unwrap()
        };

        let original = query(&first, vec![0, 1, 0], vec![2, 2]);
        let reordered = query(&first, vec![1, 0], vec![2]);
        assert!(Arc::ptr_eq(&original.scope, &reordered.scope));
        assert_eq!(original.snapshot(), (vec![3], vec![], vec![0, 1, 2]));

        let other_owner = query(&second, vec![0, 1], vec![2]);
        let other_inputs = query(&first, vec![0], vec![2]);
        let other_targets = query(&first, vec![0, 1], vec![1, 2]);
        for distinct in [other_owner, other_inputs, other_targets] {
            assert!(!Arc::ptr_eq(&original.scope, &distinct.scope));
        }
        assert_eq!(cache.entry_count(), 4);
    }

    #[test]
    fn scope_cache_reuses_empty_and_supplied_results_until_the_batch_ends() {
        let model = NativeIncidence::new(1, vec![0], vec![], None, vec![]).unwrap();
        let cache = NativeScopeCache::new();
        for (targets, expected) in [(vec![], vec![]), (vec![0], vec![0])] {
            let original = model
                .indexed_scope(vec![0], targets.clone(), Some(&cache))
                .unwrap();
            let repeated = model
                .indexed_scope(vec![0], targets.clone(), Some(&cache))
                .unwrap();
            let uncached = model.indexed_scope(vec![0], targets, None).unwrap();
            assert!(Arc::ptr_eq(&original.scope, &repeated.scope));
            assert!(!Arc::ptr_eq(&original.scope, &uncached.scope));
            assert_eq!(original.snapshot(), (vec![], vec![], expected));
        }
        assert_eq!(cache.entry_count(), 2);
        assert!(model.indexed_scope(vec![1], vec![0], Some(&cache)).is_err());
        assert!(model.indexed_scope(vec![0], vec![1], Some(&cache)).is_err());
        assert_eq!(cache.entry_count(), 2);

        let topology = Arc::downgrade(&model.topology);
        drop(model);
        assert!(topology.upgrade().is_some());
        drop(cache);
        assert!(topology.upgrade().is_none());
    }

    #[test]
    fn ranks_matching_rows_for_settlement_without_changing_graph_ids() {
        let incidence = Incidence::new(
            6,
            vec![5, 2, 1, 4],
            vec![
                (0, vec![2, 1], Some(1), false),
                (3, vec![1, 4, 5], None, true),
            ],
        )
        .unwrap();
        let graph = incidence.candidates(&[], &[0]);
        let child_candidate = graph
            .payloads()
            .into_iter()
            .find(|&(_, source, output)| source == 3 && output == Some(4))
            .unwrap()
            .0;
        let transform = incidence.rank_pair(&graph, 1, 0).unwrap();
        let child = incidence.rank_pair(&graph, child_candidate, 4).unwrap();
        assert_eq!((transform, child), ((2, 0), (3, 3)));
        let rows = incidence
            .settlement_rows(vec![transform, child], &[0])
            .unwrap();
        assert_eq!(
            rows,
            vec![
                None,
                None,
                Some((0, vec![1, 2], vec![], false)),
                Some((3, vec![], vec![0, 2, 3], true))
            ],
        );
    }

    #[test]
    fn local_candidates_respect_transform_direction_child_ports_and_ready_weights() {
        let graph = Incidence::new(
            7,
            vec![1, 2, 4, 6],
            vec![
                (0, vec![1, 2], None, false),
                (3, vec![2, 4], Some(4), false),
                (5, vec![4, 6], None, true),
            ],
        )
        .unwrap();
        let candidate = graph.candidates(&[1], &[]);
        let weights = candidate.weighted_edges();
        assert!(weights.contains(&(0, 2, 1)));
        assert!(weights.contains(&(3, 4, 0)));
        assert!(!weights.iter().any(|&(a, b, _)| a == 3 && b == 2));
        let ports: Vec<_> = candidate
            .payloads()
            .into_iter()
            .filter(|&(_, source, _)| source == 5)
            .collect();
        assert_eq!(
            ports
                .iter()
                .map(|&(_, _, output)| output.unwrap())
                .collect::<Vec<_>>(),
            vec![4, 6]
        );
        let ready = graph.candidates(&[2, 6], &[]);
        assert!(ready.weighted_edges().contains(&(3, 4, 1)));
        let self_reading = graph.candidates(&[2, 6], &[3]);
        assert!(self_reading.weighted_edges().contains(&(3, 4, 0)));
        assert_eq!(
            graph.edges(),
            vec![(0, 1), (0, 2), (3, 2), (3, 4), (5, 4), (5, 6)]
        );
    }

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
    fn small_interleaved_incidence_matches_scope_and_candidate_oracles() {
        use std::collections::BTreeSet;

        fn scope_oracle(rows: &[RowSpec], supplied: &[usize], targets: &[usize]) -> Scope {
            let mut visible: BTreeSet<_> = targets.iter().copied().collect();
            let enabled = |deps: &[usize], output: Option<usize>, ports: &BTreeSet<usize>| {
                deps.iter().any(|port| {
                    ports.contains(port)
                        && !supplied.contains(port)
                        && output.is_none_or(|id| id == *port)
                })
            };
            loop {
                let previous = visible.len();
                for (_, deps, output, child) in rows {
                    if !child && enabled(deps, *output, &visible) {
                        visible.extend(deps);
                    }
                }
                if visible.len() == previous {
                    break;
                }
            }

            let selected = rows
                .iter()
                .filter_map(|(row, deps, output, child)| {
                    (!child && enabled(deps, *output, &visible)).then_some(*row)
                })
                .collect();
            let boundaries = rows
                .iter()
                .filter_map(|(row, deps, _, child)| {
                    if !child {
                        return None;
                    }
                    let available = deps
                        .iter()
                        .copied()
                        .filter(|id| supplied.contains(id))
                        .collect();
                    let required: Vec<_> = visible
                        .iter()
                        .copied()
                        .filter(|id| deps.contains(id) && !supplied.contains(id))
                        .collect();
                    (!required.is_empty()).then_some((*row, available, required))
                })
                .collect();
            (selected, boundaries, visible.into_iter().collect())
        }

        let attributes = [4, 0, 2];
        let mut variants = Vec::new();
        for mask in 0..8 {
            let ports: Vec<_> = attributes
                .into_iter()
                .enumerate()
                .filter_map(|(rank, id)| (mask & (1 << rank) != 0).then_some(id))
                .collect();
            variants.push((ports.clone(), None, false));
            variants.push((ports.clone(), None, true));
            variants.extend(ports.iter().map(|&id| (ports.clone(), Some(id), false)));
        }

        for (first, (left, forced_left, child_left)) in variants.iter().enumerate() {
            for (right, forced_right, child_right) in &variants {
                let rows = vec![
                    (3, left.clone(), *forced_left, *child_left),
                    (1, right.clone(), *forced_right, *child_right),
                ];
                let topology = Incidence::new(5, attributes.to_vec(), rows.clone()).unwrap();
                let self_reading = if first % 2 == 0 && forced_left.is_some() {
                    vec![3]
                } else {
                    vec![]
                };
                for supplied in [vec![], vec![0], vec![2, 4]] {
                    for targets in [vec![], vec![0], vec![2, 2], vec![4, 0]] {
                        assert_eq!(
                            topology.scope(&supplied, &targets),
                            scope_oracle(&rows, &supplied, &targets)
                        );
                    }
                    let graph = topology.candidates(&supplied, &self_reading);
                    let actual: BTreeSet<_> = graph
                        .weighted_edges()
                        .into_iter()
                        .map(|(a, b, weight)| {
                            let (row, child_port) = graph.payload(a).unwrap();
                            let (port, _) = graph.payload(b).unwrap();
                            (row, port, child_port, weight)
                        })
                        .collect();
                    let mut expected = BTreeSet::new();
                    for (row, ports, output, child) in &rows {
                        for &port in ports {
                            if supplied.contains(&port) || output.is_some_and(|id| id != port) {
                                continue;
                            }
                            let ready = !child
                                && !self_reading.contains(row)
                                && ports
                                    .iter()
                                    .all(|&dep| dep == port || supplied.contains(&dep));
                            expected.insert((*row, port, child.then_some(port), i128::from(ready)));
                        }
                    }
                    assert_eq!(graph.weighted_edges().len(), expected.len());
                    assert_eq!(actual, expected);
                }
            }
        }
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
