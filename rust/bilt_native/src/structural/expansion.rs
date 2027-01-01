//! Request-local qualified structural expansion state.
//! The native session drains ready scopes and requests child models as needed.

use super::expanded_incidence::{ExpandedIncidenceRow, NativeExpandedIncidence, RowDirection};
use super::incidence::Incidence;
use super::{
    NativeForwardProducers, NativeIncidence, NativeLocalScope, NativeMatchingGraph,
    NativeScopeCache,
};
use pyo3::exceptions::{PyIndexError, PyKeyError, PyValueError};
use pyo3::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

type Path = Vec<String>;
pub(super) type ChildRequest = (Path, usize);
type SnapshotRow = (Path, usize, Vec<String>);
type SnapshotBoundary = (Path, usize, Vec<String>, Vec<String>);
type Snapshot = (
    Vec<String>,
    Vec<String>,
    Vec<SnapshotRow>,
    Vec<SnapshotBoundary>,
    Vec<Path>,
    usize,
);

struct Context {
    path: Path,
    prefix: String,
    topology: Arc<Incidence>,
    supplied: Vec<usize>,
    ancestors: Vec<usize>,
}

impl Context {
    fn new(
        path: Path,
        topology: Arc<Incidence>,
        available: &HashSet<String>,
        ancestors: Vec<usize>,
    ) -> PyResult<Self> {
        if !topology.has_names() {
            return Err(PyValueError::new_err(
                "Expansion requires named local incidence.",
            ));
        }
        let prefix = prefix(&path);
        let supplied = available
            .iter()
            .filter_map(|name| topology.attribute_id(name.strip_prefix(&prefix)?))
            .collect();
        Ok(Self {
            path,
            prefix,
            topology,
            supplied,
            ancestors,
        })
    }
}

struct ExpandedRow {
    context: usize,
    source_id: usize,
    attributes: BTreeSet<String>,
    output: Option<String>,
    reads_output: bool,
}

impl ExpandedRow {
    fn dependencies<'a>(&'a self, output: &'a str) -> impl Iterator<Item = &'a str> {
        self.attributes
            .iter()
            .map(String::as_str)
            .filter(move |&name| name != output)
    }
}

enum PreferredSource {
    Local(usize),
    Child(usize),
}

struct Boundary {
    source_id: usize,
    available: BTreeSet<String>,
    required: BTreeSet<String>,
}

enum ExpandError {
    UnknownPath(Path),
    Recursive(Path),
}

impl ExpandError {
    fn into_pyerr(self) -> PyErr {
        match self {
            Self::UnknownPath(path) => PyKeyError::new_err(path.join(".")),
            Self::Recursive(path) => PyValueError::new_err(format!(
                "Recursive subsystem containment at '{}' is not supported.",
                path.join(".")
            )),
        }
    }
}

#[pyclass(module = "bilt._native")]
pub(crate) struct NativeStructuralExpansion {
    available: HashSet<String>,
    attributes: BTreeSet<String>,
    contexts: Vec<Context>,
    context_indices: HashMap<Path, usize>,
    rows: Vec<ExpandedRow>,
    seen_rows: HashSet<(usize, usize)>,
    boundaries: BTreeMap<Path, Boundary>,
    pending: Vec<(usize, usize)>,
    scheduled: HashSet<(usize, usize)>,
    query_count: usize,
}

#[pymethods]
impl NativeStructuralExpansion {
    #[new]
    pub(super) fn new(
        root: &NativeIncidence,
        available: Vec<String>,
        output: String,
    ) -> PyResult<Self> {
        let available = available.into_iter().collect();
        let root = Context::new(
            Vec::new(),
            Arc::clone(&root.topology),
            &available,
            Vec::new(),
        )?;
        let mut expansion = Self {
            available,
            attributes: BTreeSet::new(),
            contexts: vec![root],
            context_indices: HashMap::from([(Vec::new(), 0)]),
            rows: Vec::new(),
            seen_rows: HashSet::new(),
            boundaries: BTreeMap::new(),
            pending: Vec::new(),
            scheduled: HashSet::new(),
            query_count: 0,
        };
        expansion.add_attributes([output]);
        Ok(expansion)
    }

    /// Finish all queries for open contexts before requesting the first child.
    #[pyo3(signature = (cache=None))]
    pub(super) fn advance(&mut self, cache: Option<&NativeScopeCache>) -> Option<ChildRequest> {
        while let Some((context, targets)) = self.next_query() {
            let model = &self.contexts[context];
            let local = match cache {
                Some(cache) => cache.scope_for(&model.topology, model.supplied.clone(), targets),
                None => NativeLocalScope::from_topology(&model.topology, &model.supplied, &targets),
            };
            self.merge_indexed_scope(context, &local);
        }
        self.boundaries
            .first_key_value()
            .map(|(path, boundary)| (path.clone(), boundary.source_id))
    }

    fn boundary_source_id(&self, path: Vec<String>) -> PyResult<usize> {
        self.boundaries
            .get(&path)
            .map(|boundary| boundary.source_id)
            .ok_or_else(|| PyKeyError::new_err(path.join(".")))
    }

    /// Validate a requested child against the active ancestor chain.
    fn check_expand(&self, path: Vec<String>, implementation_id: usize) -> PyResult<()> {
        self.validate_expand(&path, implementation_id)
            .map_err(ExpandError::into_pyerr)
    }

    /// Register the child model and continue expansion.
    #[pyo3(signature = (path, implementation_id, model, cache=None))]
    fn open_context(
        &mut self,
        path: Vec<String>,
        implementation_id: usize,
        model: &NativeIncidence,
        cache: Option<&NativeScopeCache>,
    ) -> PyResult<Option<ChildRequest>> {
        if self.context_indices.contains_key(&path) {
            return Ok(self.advance(cache));
        }
        self.validate_expand(&path, implementation_id)
            .map_err(ExpandError::into_pyerr)?;
        let parent = &path[..path.len() - 1];
        let parent_id = self.context_indices[parent];
        let mut ancestors = self.contexts[parent_id].ancestors.clone();
        ancestors.push(implementation_id);
        let context_id = self.contexts.len();
        self.contexts.push(Context::new(
            path.clone(),
            Arc::clone(&model.topology),
            &self.available,
            ancestors,
        )?);
        self.context_indices.insert(path.clone(), context_id);
        self.boundaries.remove(&path);

        let attributes = self.attributes.iter().cloned().collect::<Vec<_>>();
        for attribute in attributes {
            self.schedule(context_id, &attribute);
        }
        Ok(self.advance(cache))
    }

    pub(super) fn incidence(&self) -> PyResult<NativeExpandedIncidence> {
        if !self.boundaries.is_empty() || !self.pending.is_empty() {
            return Err(PyValueError::new_err(
                "Cannot build definitive structural incidence with unresolved subsystem boundaries or queries.",
            ));
        }
        let (attributes, rows) = self.indexed_rows()?;
        Ok(NativeExpandedIncidence::new(attributes, rows))
    }

    /// Prepare ordering hints without computing a structural partition.
    pub(super) fn forward_producers(&self) -> PyResult<Option<NativeForwardProducers>> {
        if !self.boundaries.is_empty() || !self.pending.is_empty() {
            return Ok(None);
        }
        let (attributes, rows) = self.indexed_rows()?;
        let pending = (0..rows.len()).collect();
        Ok(Some(NativeForwardProducers::from_rows(
            attributes.into(),
            rows.into(),
            pending,
        )))
    }

    fn rows(&self, offsets: Vec<usize>) -> PyResult<Vec<SnapshotRow>> {
        offsets
            .into_iter()
            .map(|offset| {
                self.rows
                    .get(offset)
                    .map(|row| self.snapshot_row(row))
                    .ok_or_else(|| PyIndexError::new_err(offset))
            })
            .collect()
    }

    fn snapshot(&self) -> Snapshot {
        (
            self.attributes.iter().cloned().collect(),
            self.available.iter().cloned().collect(),
            self.rows.iter().map(|row| self.snapshot_row(row)).collect(),
            self.boundaries
                .iter()
                .map(|(path, boundary)| {
                    (
                        path.clone(),
                        boundary.source_id,
                        boundary.available.iter().cloned().collect(),
                        boundary.required.iter().cloned().collect(),
                    )
                })
                .collect(),
            self.contexts
                .iter()
                .skip(1)
                .map(|context| context.path.clone())
                .collect(),
            self.query_count,
        )
    }
}

impl NativeStructuralExpansion {
    /// Indexed incidence omits supplies. Read them from the original qualified
    /// rows selected by the target closure, including its acyclic producers.
    pub(super) fn required_inputs(&self, rows: impl Iterator<Item = usize>) -> Vec<String> {
        rows.flat_map(|offset| &self.rows[offset].attributes)
            .filter(|name| self.available.contains(*name))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .cloned()
            .collect()
    }

    /// Follow the selected producer rows and project their dependencies onto
    /// immediate child ports. The original rows include supplied inputs.
    pub(super) fn preferred_child_boundaries(
        &self,
        forward: &NativeForwardProducers,
        output: &str,
    ) -> Vec<(String, Vec<String>)> {
        let mut boundaries = Vec::new();
        let mut visited = HashSet::new();
        let mut pending = vec![output];
        while let Some(port) = pending.pop() {
            if !visited.insert(port) {
                continue;
            }
            let Some(row) = self.producer(forward, port) else {
                continue;
            };
            pending.extend(row.dependencies(port));
            if let Some(child) = self.contexts[row.context].path.first() {
                if self.contexts[0].topology.is_child_port(child, port) {
                    if let Some(boundary) = self.project_boundary(forward, port, child) {
                        boundaries.push((port.to_owned(), boundary));
                    }
                }
            }
        }
        boundaries
    }

    /// Boost the local source row or the immediate child instance that owns
    /// each selected producer. Deeper ports without a root candidate are ignored.
    pub(super) fn prefer_producers(
        &self,
        forward: &NativeForwardProducers,
        graph: &mut NativeMatchingGraph,
    ) {
        let root = &self.contexts[0].topology;
        let hints = forward.producer_rows().filter_map(|(name, offset)| {
            let row = self.rows.get(offset)?;
            let source = match self.contexts[row.context].path.first() {
                Some(child) => PreferredSource::Child(root.child_instance_id(child)?),
                None => PreferredSource::Local(row.source_id),
            };
            Some((root.attribute_id(name)?, source))
        });
        graph.prefer_sources(hints, |preferred, (candidate, child_output)| {
            let Some((name, source)) = root.named_source(candidate) else {
                return false;
            };
            match (preferred, child_output) {
                (PreferredSource::Child(child), Some(_)) => {
                    root.child_instance_id(name) == Some(*child)
                }
                (PreferredSource::Local(row), None) => *row == source,
                _ => false,
            }
        });
    }

    pub(super) fn has_root(&self, topology: &Arc<Incidence>) -> bool {
        Arc::ptr_eq(&self.contexts[0].topology, topology)
    }

    fn producer(&self, forward: &NativeForwardProducers, port: &str) -> Option<&ExpandedRow> {
        self.rows.get(forward.producer_row(port)?)
    }

    fn project_boundary(
        &self,
        forward: &NativeForwardProducers,
        output: &str,
        child: &str,
    ) -> Option<Vec<String>> {
        let root = &self.contexts[0].topology;
        let mut pending: Vec<_> = self
            .producer(forward, output)?
            .dependencies(output)
            .collect();
        let mut visited = HashSet::new();
        let mut boundary = BTreeSet::new();
        while let Some(port) = pending.pop() {
            if port == output {
                return None;
            }
            if !visited.insert(port) {
                continue;
            }
            if root.is_child_port(child, port) {
                boundary.insert(port);
                continue;
            }
            let dependency = self.producer(forward, port)?;
            if self.contexts[dependency.context]
                .path
                .first()
                .map(String::as_str)
                != Some(child)
            {
                return None;
            }
            pending.extend(dependency.dependencies(port));
        }
        Some(boundary.into_iter().map(str::to_owned).collect())
    }

    fn indexed_rows(&self) -> PyResult<(Vec<String>, Vec<ExpandedIncidenceRow>)> {
        let attributes: Vec<_> = self
            .attributes
            .iter()
            .filter(|name| !self.available.contains(*name))
            .cloned()
            .collect();
        let ids: HashMap<_, _> = attributes
            .iter()
            .enumerate()
            .map(|(id, name)| (name.as_str(), id))
            .collect();
        let mut rows = Vec::with_capacity(self.rows.len());
        for row in &self.rows {
            let mut attributes = Vec::with_capacity(row.attributes.len());
            for name in &row.attributes {
                if !self.available.contains(name) {
                    attributes.push(
                        *ids.get(name.as_str())
                            .ok_or_else(|| PyKeyError::new_err(name.clone()))?,
                    );
                }
            }
            let direction = match &row.output {
                None => RowDirection::Equation,
                Some(output) => RowDirection::Transform {
                    output: ids.get(output.as_str()).copied(),
                    reads_output: row.reads_output,
                },
            };
            rows.push(ExpandedIncidenceRow {
                attributes,
                direction,
            });
        }
        Ok((attributes, rows))
    }

    fn snapshot_row(&self, row: &ExpandedRow) -> SnapshotRow {
        (
            self.contexts[row.context].path.clone(),
            row.source_id,
            row.attributes.iter().cloned().collect(),
        )
    }

    fn next_query(&mut self) -> Option<(usize, Vec<usize>)> {
        let context = self.pending.last()?.0;
        let mut targets = Vec::new();
        self.pending.retain(|&(namespace, attribute)| {
            if namespace == context {
                targets.push(attribute);
                false
            } else {
                true
            }
        });
        Some((context, targets))
    }

    fn merge_indexed_scope(&mut self, context: usize, local: &NativeLocalScope) {
        let (incidence, nodes, (rows, boundaries, attributes)) = local
            .named_parts()
            .expect("session contexts require named topology");
        let path = self.contexts[context].path.clone();
        let namespace = self.contexts[context].prefix.clone();
        let qualify = |id: usize| format!("{namespace}{}", nodes[id].0);
        self.add_attributes(attributes.iter().copied().map(qualify));

        for &node in rows {
            let source_id = nodes[node].1;
            if !self.seen_rows.insert((context, source_id)) {
                continue;
            }
            let row = incidence.row(node);
            self.rows.push(ExpandedRow {
                context,
                source_id,
                attributes: row.attributes.iter().copied().map(qualify).collect(),
                output: row.transform_output().map(qualify),
                reads_output: row.reads_output,
            });
        }

        for (node, available, required) in boundaries {
            let (name, source_id) = &nodes[*node];
            let local_port = |id: &usize| {
                nodes[*id]
                    .0
                    .strip_prefix(name)
                    .and_then(|suffix| suffix.strip_prefix('.'))
                    .expect("child ports are validated when indexing the model")
                    .to_owned()
            };
            self.merge_boundary(
                &path,
                name,
                *source_id,
                available.iter().map(local_port),
                required.iter().map(local_port),
            );
        }
        self.query_count += 1;
    }

    fn merge_boundary(
        &mut self,
        path: &[String],
        child_name: &str,
        source_id: usize,
        available: impl IntoIterator<Item = String>,
        required: impl IntoIterator<Item = String>,
    ) {
        let mut child_path = path.to_vec();
        child_path.push(child_name.to_owned());
        if self.context_indices.contains_key(&child_path) {
            return;
        }
        match self.boundaries.entry(child_path) {
            std::collections::btree_map::Entry::Occupied(mut entry) => {
                entry.get_mut().required.extend(required);
            }
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(Boundary {
                    source_id,
                    available: available.into_iter().collect(),
                    required: required.into_iter().collect(),
                });
            }
        }
    }

    fn validate_expand(
        &self,
        path: &[String],
        implementation_id: usize,
    ) -> Result<(), ExpandError> {
        if self.context_indices.contains_key(path) {
            return Ok(());
        }
        if !self.boundaries.contains_key(path) || path.is_empty() {
            return Err(ExpandError::UnknownPath(path.to_vec()));
        }
        let parent = &path[..path.len() - 1];
        let parent_id = self
            .context_indices
            .get(parent)
            .ok_or_else(|| ExpandError::UnknownPath(path.to_vec()))?;
        if self.contexts[*parent_id]
            .ancestors
            .contains(&implementation_id)
        {
            return Err(ExpandError::Recursive(path.to_vec()));
        }
        Ok(())
    }
    fn add_attributes(&mut self, attributes: impl IntoIterator<Item = String>) {
        for attribute in attributes {
            if self.attributes.insert(attribute.clone()) {
                for namespace in 0..self.contexts.len() {
                    self.schedule(namespace, &attribute);
                }
            }
        }
    }

    fn schedule(&mut self, namespace: usize, attribute: &str) {
        if self.available.contains(attribute) {
            return;
        }
        let context = &self.contexts[namespace];
        let Some(local) = attribute.strip_prefix(&context.prefix) else {
            return;
        };
        let Some(id) = context.topology.attribute_id(local) else {
            return;
        };
        let job = (namespace, id);
        if self.scheduled.insert(job) {
            self.pending.push(job);
        }
    }
}

fn prefix(path: &[String]) -> String {
    if path.is_empty() {
        String::new()
    } else {
        format!("{}.", path.join("."))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type NamedRow<'a> = (&'a str, &'a [usize], Option<usize>);

    fn model(attributes: &[&str], rows: &[NamedRow<'_>]) -> NativeIncidence {
        let first_row = attributes.len();
        let nodes = attributes
            .iter()
            .copied()
            .chain(rows.iter().map(|(name, _, _)| *name))
            .enumerate()
            .map(|(id, name)| (name.to_owned(), id))
            .collect();
        let specs = rows
            .iter()
            .enumerate()
            .map(|(id, &(name, ports, output))| {
                (first_row + id, ports.to_vec(), output, !name.is_empty())
            })
            .collect();
        NativeIncidence::new(
            first_row + rows.len(),
            (0..first_row).collect(),
            specs,
            Some(nodes),
            vec![],
        )
        .unwrap()
    }

    #[test]
    fn incomplete_expansion_has_no_forward_producers() {
        let root = model(&["child.a", "child.b"], &[("child", &[0, 1], None)]);
        let mut expansion =
            NativeStructuralExpansion::new(&root, vec!["child.a".into()], "child.b".into())
                .unwrap();
        assert!(expansion.advance(None).is_some());
        assert!(expansion.forward_producers().unwrap().is_none());
    }

    #[test]
    fn producer_weights_follow_canonical_source_identity_without_removing_edges() {
        let root = NativeIncidence::new(
            5,
            vec![0, 1],
            vec![
                (2, vec![0, 1], None, false),
                (3, vec![0, 1], None, false),
                (4, vec![0, 1], None, false),
            ],
            Some(vec![
                ("a".into(), 0),
                ("b".into(), 1),
                ("".into(), 2),
                ("".into(), 2),
                ("".into(), 4),
            ]),
            vec![],
        )
        .unwrap();
        let mut expansion =
            NativeStructuralExpansion::new(&root, vec!["a".into()], "b".into()).unwrap();
        assert_eq!(expansion.advance(None), None);
        let mut forward = expansion.forward_producers().unwrap().unwrap();
        forward.propagate();
        let mut graph = root.matching_graph(vec![0], vec![]).unwrap();
        expansion.prefer_producers(&forward, &mut graph);
        assert_eq!(
            graph.weighted_edges(),
            vec![(2, 1, 2), (3, 1, 2), (4, 1, 1)]
        );
    }

    #[test]
    fn advance_batches_new_targets_and_visits_each_attribute_once() {
        let root = model(&["a", "b", "c"], &[("", &[0, 1, 2], None)]);
        let mut expansion = NativeStructuralExpansion::new(&root, vec![], "c".into()).unwrap();
        assert_eq!(expansion.advance(None), None);
        let (attributes, _, rows, _, _, queries) = expansion.snapshot();
        assert_eq!(attributes, ["a", "b", "c"]);
        assert_eq!(rows, [(vec![], 3, attributes)]);
        assert_eq!(queries, 2); // c, then a and b together
        assert_eq!(expansion.scheduled, HashSet::from([(0, 0), (0, 1), (0, 2)]));
        assert_eq!(expansion.advance(None), None);
        assert_eq!(expansion.query_count, queries);
    }

    #[test]
    fn opening_a_grandchild_revisits_only_contexts_with_the_new_port() {
        let root = model(&["outer.a", "outer.b"], &[("outer", &[0, 1], None)]);
        let outer = model(
            &["a", "b", "inner.a", "inner.b"],
            &[
                ("inner", &[2, 3], None),
                ("", &[1, 3], None),
                ("", &[0, 2], None),
            ],
        );
        let inner = model(&["a", "b"], &[("", &[0, 1], None)]);
        let mut expansion =
            NativeStructuralExpansion::new(&root, vec!["outer.a".into()], "outer.b".into())
                .unwrap();
        let outer_path = vec!["outer".to_owned()];
        let inner_path = vec!["outer".to_owned(), "inner".to_owned()];
        assert_eq!(expansion.advance(None), Some((outer_path.clone(), 2)));
        assert_eq!(
            expansion.snapshot().3,
            [(outer_path.clone(), 2, vec!["a".into()], vec!["b".into()])]
        );
        assert_eq!(
            expansion
                .open_context(outer_path.clone(), 42, &outer, None)
                .unwrap(),
            Some((inner_path.clone(), 4))
        );
        assert_eq!(expansion.snapshot().2.len(), 1);
        assert!(matches!(
            expansion.validate_expand(&inner_path, 42),
            Err(ExpandError::Recursive(_))
        ));
        assert_eq!(
            expansion
                .open_context(inner_path.clone(), 43, &inner, None)
                .unwrap(),
            None
        );
        let (_, _, rows, boundaries, paths, queries) = expansion.snapshot();
        assert_eq!(
            rows,
            [
                (
                    outer_path.clone(),
                    5,
                    vec!["outer.b".into(), "outer.inner.b".into()]
                ),
                (
                    inner_path.clone(),
                    2,
                    vec!["outer.inner.a".into(), "outer.inner.b".into()]
                ),
                (
                    outer_path.clone(),
                    6,
                    vec!["outer.a".into(), "outer.inner.a".into()]
                ),
            ]
        );
        assert!(boundaries.is_empty());
        assert_eq!(paths, [outer_path, inner_path]);
        assert_eq!(queries, 6);
        assert_eq!(
            expansion.scheduled,
            HashSet::from([(0, 1), (1, 1), (1, 2), (1, 3), (2, 0), (2, 1)])
        );
    }

    #[test]
    fn sibling_contexts_share_cached_evidence_and_keep_distinct_rows() {
        let root = model(
            &["answer", "left.a", "left.b", "right.a", "right.b"],
            &[
                ("left", &[1, 2], None),
                ("right", &[3, 4], None),
                ("", &[0, 2, 4], None),
            ],
        );
        let child = model(&["a", "b"], &[("", &[0, 1], None)]);
        let cache = NativeScopeCache::new();
        let mut expansion = NativeStructuralExpansion::new(
            &root,
            vec!["left.a".into(), "right.a".into()],
            "answer".into(),
        )
        .unwrap();
        let (left, left_source) = expansion.advance(Some(&cache)).unwrap();
        assert_eq!(left, ["left"]);
        assert_eq!(left_source, 5);
        let root_queries = cache.entry_count();
        let (right, right_source) = expansion
            .open_context(left.clone(), 9, &child, Some(&cache))
            .unwrap()
            .unwrap();
        assert_eq!(right, ["right"]);
        assert_eq!(right_source, 6);
        assert_eq!(cache.entry_count(), root_queries + 1);
        assert_eq!(
            expansion
                .open_context(right.clone(), 9, &child, Some(&cache))
                .unwrap(),
            None
        );
        assert_eq!(cache.entry_count(), root_queries + 1);
        assert_eq!(
            expansion.snapshot().2[1..],
            [
                (left, 2, vec!["left.a".into(), "left.b".into()]),
                (right, 2, vec!["right.a".into(), "right.b".into()]),
            ]
        );
    }

    #[test]
    fn sibling_contexts_can_open_in_reverse_order() {
        let root = model(
            &["answer", "left.a", "left.b", "right.a", "right.b"],
            &[
                ("left", &[1, 2], None),
                ("right", &[3, 4], None),
                ("", &[0, 2, 4], None),
            ],
        );
        let child = model(&["a", "b"], &[("", &[0, 1], None)]);
        let mut expansion = NativeStructuralExpansion::new(
            &root,
            vec!["left.a".into(), "right.a".into()],
            "answer".into(),
        )
        .unwrap();
        let left = vec!["left".to_owned()];
        let right = vec!["right".to_owned()];
        assert_eq!(expansion.advance(None), Some((left.clone(), 5)));
        assert_eq!(
            expansion.open_context(right, 9, &child, None).unwrap(),
            Some((left.clone(), 5))
        );
        assert_eq!(expansion.open_context(left, 9, &child, None).unwrap(), None);
        let incidence = expansion.incidence().unwrap();
        assert_eq!(incidence.well_determined().0.len(), 3);
        assert_eq!(incidence.well_determined().1.len(), 3);
    }

    #[test]
    fn merges_required_ports_for_the_same_unopened_child() {
        let root = model(
            &["child.a", "child.b", "child.c"],
            &[("child", &[0, 1, 2], None)],
        );
        let mut expansion =
            NativeStructuralExpansion::new(&root, vec!["child.c".into()], "child.a".into())
                .unwrap();
        assert_eq!(expansion.advance(None), Some((vec!["child".into()], 3)));
        expansion.add_attributes(["child.b".into()]);
        assert_eq!(expansion.advance(None), Some((vec!["child".into()], 3)));
        assert_eq!(
            expansion.snapshot().3,
            [(
                vec!["child".into()],
                3,
                vec!["c".into()],
                vec!["a".into(), "b".into()]
            )]
        );
    }

    #[test]
    fn supplied_and_unknown_targets_do_not_enqueue_work() {
        let root = model(&["child.a"], &[("child", &[0], None)]);
        for output in ["child.a", "child.missing", "missing"] {
            let mut expansion =
                NativeStructuralExpansion::new(&root, vec!["child.a".into()], output.into())
                    .unwrap();
            assert_eq!(expansion.advance(None), None);
            assert_eq!(expansion.snapshot().0, [output]);
            assert_eq!(expansion.query_count, 0);
        }
    }

    #[test]
    fn projects_supplied_ports_and_rejects_cycles_or_internal_inputs() {
        let root = model(
            &["answer", "child.input", "child.output"],
            &[("child", &[1, 2], None), ("", &[0, 2], None)],
        );
        for internal_input in [false, true] {
            let mut ports = vec![0, 1];
            if internal_input {
                ports.push(3);
            }
            let child = model(
                &["input", "middle", "output", "secret"],
                &[("", &ports, None), ("", &[1, 2], None), ("", &[1, 2], None)],
            );
            let mut expansion = NativeStructuralExpansion::new(
                &root,
                vec!["child.input".into(), "child.secret".into()],
                "answer".into(),
            )
            .unwrap();
            let (path, _) = expansion.advance(None).unwrap();
            assert_eq!(
                expansion.open_context(path, 42, &child, None).unwrap(),
                None
            );
            let mut forward = expansion.forward_producers().unwrap().unwrap();
            forward.propagate();
            let boundaries = expansion.preferred_child_boundaries(&forward, "answer");
            if internal_input {
                assert!(boundaries.is_empty());
                continue;
            }
            assert_eq!(
                boundaries,
                [("child.output".into(), vec!["child.input".into()])]
            );
            let cycle_row = expansion
                .rows
                .iter()
                .position(|row| row.context == 1 && row.source_id == 6)
                .unwrap();
            forward
                .accept(vec![("child.middle".into(), cycle_row)])
                .unwrap();
            assert!(expansion
                .preferred_child_boundaries(&forward, "answer")
                .is_empty());
        }
    }

    #[test]
    fn expanded_incidence_preserves_transform_direction() {
        let root = model(&["child.input", "child.x"], &[("child", &[0, 1], None)]);
        let child = model(
            &["input", "x", "z"],
            &[("", &[1], None), ("", &[0, 1, 2], Some(1))],
        );
        let mut expansion =
            NativeStructuralExpansion::new(&root, vec!["child.input".into()], "child.x".into())
                .unwrap();
        let (path, _) = expansion.advance(None).unwrap();
        assert_eq!(expansion.open_context(path, 9, &child, None).unwrap(), None);
        let incidence = expansion.incidence().unwrap();
        assert_eq!(incidence.well_determined().0, &[0, 1]);
        assert_eq!(incidence.attributes.as_ref(), ["child.x", "child.z"]);
        let graph = incidence.indexed_matching_graph().unwrap();
        assert_eq!(graph.weighted_edges(), [(2, 0, 1), (3, 0, 1)]);
    }
}
