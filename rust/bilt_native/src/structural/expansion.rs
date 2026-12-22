//! Request-local qualified structural expansion state.
//! Python supplies cached model scopes and retains source objects; this state
//! owns the qualified frontier, deduplication, and unresolved boundaries.

use super::expanded_incidence::{ExpandedIncidenceRow, NativeExpandedIncidence, RowDirection};
use super::NativeLocalScope;
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

type Path = Vec<String>;
type Query = (Path, Vec<String>, Vec<String>);
#[cfg(test)]
type ScopeRow = (usize, Vec<String>, Option<String>);
#[cfg(test)]
type ScopeBoundary = (usize, String, Vec<String>, Vec<String>);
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
    attribute_names: HashSet<String>,
    ancestors: Vec<usize>,
}

struct ExpandedRow {
    context: usize,
    source_id: usize,
    attributes: BTreeSet<String>,
    output: Option<String>,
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
    row_indices: HashMap<(usize, usize), usize>,
    boundaries: BTreeMap<Path, Boundary>,
    pending: Vec<(usize, String)>,
    scheduled: HashSet<(usize, String)>,
    query_count: usize,
}

#[pymethods]
impl NativeStructuralExpansion {
    #[new]
    fn new(root_attributes: Vec<String>, available: Vec<String>, output: String) -> Self {
        let root = Context {
            path: Vec::new(),
            attribute_names: root_attributes.into_iter().collect(),
            ancestors: Vec::new(),
        };
        let mut expansion = Self {
            available: available.into_iter().collect(),
            attributes: BTreeSet::new(),
            contexts: vec![root],
            context_indices: HashMap::from([(Vec::new(), 0)]),
            rows: Vec::new(),
            row_indices: HashMap::new(),
            boundaries: BTreeMap::new(),
            pending: Vec::new(),
            scheduled: HashSet::new(),
            query_count: 0,
        };
        expansion.add_attributes([output]);
        expansion
    }

    /// Return the next batched local query as (path, supplied, required).
    fn next_query(&mut self) -> Option<Query> {
        let namespace = self.pending.last()?.0;
        let mut required = BTreeSet::new();
        let mut remaining = Vec::new();
        for job in std::mem::take(&mut self.pending) {
            if job.0 == namespace {
                required.insert(job.1);
            } else {
                remaining.push(job);
            }
        }
        self.pending = remaining;

        let context = &self.contexts[namespace];
        let prefix = prefix(&context.path);
        let supplied = self
            .available
            .iter()
            .filter_map(|name| name.strip_prefix(&prefix).map(str::to_owned))
            .collect::<BTreeSet<_>>();
        Some((
            context.path.clone(),
            supplied.into_iter().collect(),
            required.into_iter().collect(),
        ))
    }

    /// Merge cached local incidence directly and schedule newly exposed names.
    fn merge_indexed_scope(&mut self, path: Vec<String>, local: &NativeLocalScope) -> PyResult<()> {
        let context = *self
            .context_indices
            .get(&path)
            .ok_or_else(|| PyKeyError::new_err(path.join(".")))?;
        let (incidence, nodes, (rows, boundaries, attributes)) = local
            .named_parts()
            .ok_or_else(|| PyValueError::new_err("Local structural scope lacks model names."))?;
        let namespace = prefix(&path);
        let qualify = |id: usize| format!("{namespace}{}", nodes[id].0);
        self.add_attributes(attributes.iter().copied().map(qualify));

        for &node in rows {
            let source_id = nodes[node].1;
            if self.row_indices.contains_key(&(context, source_id)) {
                continue;
            }
            let row = incidence.row(node);
            self.row_indices
                .insert((context, source_id), self.rows.len());
            self.rows.push(ExpandedRow {
                context,
                source_id,
                attributes: row.attributes.iter().copied().map(qualify).collect(),
                output: row.transform_output().map(qualify),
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
        Ok(())
    }

    fn boundary_source_id(&self, path: Vec<String>) -> PyResult<usize> {
        self.boundaries
            .get(&path)
            .map(|boundary| boundary.source_id)
            .ok_or_else(|| PyKeyError::new_err(path.join(".")))
    }

    fn is_expanded(&self, path: Vec<String>) -> bool {
        self.context_indices.contains_key(&path)
    }

    /// Validate a requested child against the active ancestor chain.
    fn check_expand(&self, path: Vec<String>, implementation_id: usize) -> PyResult<()> {
        self.validate_expand(&path, implementation_id)
            .map_err(ExpandError::into_pyerr)
    }

    /// Register a child context after Python has obtained its cached analysis.
    fn open_context(
        &mut self,
        path: Vec<String>,
        implementation_id: usize,
        attribute_names: Vec<String>,
    ) -> PyResult<()> {
        if self.context_indices.contains_key(&path) {
            return Ok(());
        }
        self.validate_expand(&path, implementation_id)
            .map_err(ExpandError::into_pyerr)?;
        let parent = &path[..path.len() - 1];
        let parent_id = self.context_indices[parent];
        let mut ancestors = self.contexts[parent_id].ancestors.clone();
        ancestors.push(implementation_id);
        let context_id = self.contexts.len();
        self.contexts.push(Context {
            path: path.clone(),
            attribute_names: attribute_names.into_iter().collect(),
            ancestors,
        });
        self.context_indices.insert(path.clone(), context_id);
        self.boundaries.remove(&path);

        let attributes = self.attributes.iter().cloned().collect::<Vec<_>>();
        for attribute in attributes {
            self.schedule(context_id, &attribute);
        }
        Ok(())
    }

    fn boundary_paths(&self) -> Vec<Path> {
        self.boundaries.keys().cloned().collect()
    }

    fn incidence(&self) -> PyResult<NativeExpandedIncidence> {
        if !self.boundaries.is_empty() || !self.pending.is_empty() {
            return Err(PyValueError::new_err(
                "Cannot build definitive structural incidence with unresolved subsystem boundaries or queries.",
            ));
        }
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
                Some(output) => RowDirection::Transform(ids.get(output.as_str()).copied()),
            };
            rows.push(ExpandedIncidenceRow {
                attributes,
                direction,
            });
        }
        Ok(NativeExpandedIncidence::new(attributes, rows))
    }

    fn snapshot(&self) -> Snapshot {
        (
            self.attributes.iter().cloned().collect(),
            self.available.iter().cloned().collect(),
            self.rows
                .iter()
                .map(|row| {
                    (
                        self.contexts[row.context].path.clone(),
                        row.source_id,
                        row.attributes.iter().cloned().collect(),
                    )
                })
                .collect(),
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

    #[cfg(test)]
    fn merge_scope(
        &mut self,
        path: Vec<String>,
        rows: Vec<ScopeRow>,
        boundaries: Vec<ScopeBoundary>,
        attributes: Vec<String>,
    ) -> PyResult<()> {
        let context = *self
            .context_indices
            .get(&path)
            .ok_or_else(|| PyKeyError::new_err(path.join(".")))?;
        let namespace = prefix(&path);
        let qualified_attributes = attributes
            .into_iter()
            .map(|attribute| format!("{namespace}{attribute}"))
            .collect::<Vec<_>>();
        self.add_attributes(qualified_attributes);

        for (source_id, attributes, output) in rows {
            let key = (context, source_id);
            let qualified = attributes
                .into_iter()
                .map(|attribute| format!("{namespace}{attribute}"))
                .collect::<BTreeSet<_>>();
            if let Some(&index) = self.row_indices.get(&key) {
                self.rows[index].attributes.extend(qualified);
            } else {
                self.row_indices.insert(key, self.rows.len());
                self.rows.push(ExpandedRow {
                    context,
                    source_id,
                    attributes: qualified,
                    output: output.map(|output| format!("{namespace}{output}")),
                });
            }
        }

        for (source_id, child_name, available, required) in boundaries {
            self.merge_boundary(&path, &child_name, source_id, available, required);
        }
        self.query_count += 1;
        Ok(())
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
        let prefix = prefix(&context.path);
        let Some(local) = attribute.strip_prefix(&prefix) else {
            return;
        };
        if !context.attribute_names.contains(local) {
            return;
        }
        let job = (namespace, local.to_owned());
        if self.scheduled.insert(job.clone()) {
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

    #[test]
    fn batches_pending_attributes_for_one_context() {
        let mut expansion = NativeStructuralExpansion::new(
            vec!["a".into(), "b".into(), "c".into()],
            vec![],
            "c".into(),
        );
        assert_eq!(
            expansion.next_query(),
            Some((vec![], vec![], vec!["c".into()]))
        );
        expansion
            .merge_scope(
                vec![],
                vec![(7, vec!["a".into(), "b".into(), "c".into()], None)],
                vec![],
                vec!["a".into(), "b".into(), "c".into()],
            )
            .unwrap();
        assert_eq!(
            expansion.next_query(),
            Some((vec![], vec![], vec!["a".into(), "b".into()]))
        );
    }

    #[test]
    fn opens_child_context_and_keeps_its_boundary_qualified() {
        let mut expansion = NativeStructuralExpansion::new(
            vec!["child.a".into(), "child.b".into()],
            vec!["child.a".into()],
            "child.b".into(),
        );
        let query = expansion.next_query().unwrap();
        assert_eq!(
            query,
            (vec![], vec!["child.a".into()], vec!["child.b".into()])
        );
        expansion
            .merge_scope(
                vec![],
                vec![],
                vec![(11, "child".into(), vec!["a".into()], vec!["b".into()])],
                vec!["child.b".into()],
            )
            .unwrap();
        assert_eq!(
            expansion.boundary_source_id(vec!["child".into()]).unwrap(),
            11
        );
        expansion.check_expand(vec!["child".into()], 42).unwrap();
        expansion
            .open_context(vec!["child".into()], 42, vec!["a".into(), "b".into()])
            .unwrap();
        assert_eq!(
            expansion.next_query(),
            Some((vec!["child".into()], vec!["a".into()], vec!["b".into()]))
        );
        expansion
            .merge_scope(
                vec!["child".into()],
                vec![(12, vec!["a".into(), "b".into()], None)],
                vec![],
                vec!["a".into(), "b".into()],
            )
            .unwrap();
        let (attributes, available, rows, boundaries, paths, queries) = expansion.snapshot();
        assert_eq!(attributes, vec!["child.a", "child.b"]);
        assert_eq!(available, vec!["child.a"]);
        assert_eq!(
            rows,
            vec![(
                vec!["child".into()],
                12,
                vec!["child.a".into(), "child.b".into()]
            )]
        );
        assert!(boundaries.is_empty());
        assert_eq!(paths, vec![vec![String::from("child")]]);
        assert_eq!(queries, 2);
    }

    #[test]
    fn reuses_qualified_incidence_for_validation_and_directed_candidates() {
        let mut expansion = NativeStructuralExpansion::new(
            vec!["child.x".into()],
            vec!["child.input".into()],
            "child.x".into(),
        );
        expansion.next_query();
        expansion
            .merge_scope(
                vec![],
                vec![],
                vec![(1, "child".into(), vec!["input".into()], vec!["x".into()])],
                vec!["child.x".into()],
            )
            .unwrap();
        expansion
            .open_context(
                vec!["child".into()],
                9,
                vec!["input".into(), "x".into(), "y".into(), "z".into()],
            )
            .unwrap();
        expansion.next_query();
        expansion
            .merge_scope(
                vec!["child".into()],
                vec![
                    (2, vec!["x".into()], None),
                    (
                        3,
                        vec!["input".into(), "x".into(), "z".into()],
                        Some("x".into()),
                    ),
                ],
                vec![],
                vec!["input".into(), "x".into(), "y".into(), "z".into()],
            )
            .unwrap();
        while expansion.next_query().is_some() {}
        let incidence = expansion.incidence().unwrap();
        let (graph, attributes) = incidence.matching_graph().unwrap();
        // The isolated y is underdetermined. Validation needs the incidence
        // from the transform to z, but execution may only assign it to x.
        assert_eq!(attributes, ["child.x", "child.z"]);
        assert_eq!(graph.weighted_edges(), [(2, 0, 1), (3, 0, 1)]);
    }

    #[test]
    fn child_discovery_revisits_open_parent_contexts() {
        let mut expansion = NativeStructuralExpansion::new(
            vec!["child.a".into(), "child.b".into(), "source".into()],
            vec!["source".into()],
            "child.b".into(),
        );
        assert_eq!(
            expansion.next_query(),
            Some((vec![], vec!["source".into()], vec!["child.b".into()]))
        );
        expansion
            .merge_scope(
                vec![],
                vec![],
                vec![(11, "child".into(), vec![], vec!["b".into()])],
                vec!["child.b".into()],
            )
            .unwrap();
        expansion
            .open_context(vec!["child".into()], 42, vec!["a".into(), "b".into()])
            .unwrap();
        assert_eq!(
            expansion.next_query(),
            Some((vec!["child".into()], vec![], vec!["b".into()]))
        );
        expansion
            .merge_scope(
                vec!["child".into()],
                vec![(12, vec!["a".into(), "b".into()], None)],
                vec![],
                vec!["a".into(), "b".into()],
            )
            .unwrap();
        assert_eq!(
            expansion.next_query(),
            Some((vec!["child".into()], vec![], vec!["a".into()]))
        );
        expansion
            .merge_scope(
                vec!["child".into()],
                vec![(12, vec!["a".into(), "b".into()], None)],
                vec![],
                vec!["a".into(), "b".into()],
            )
            .unwrap();
        assert_eq!(
            expansion.next_query(),
            Some((vec![], vec!["source".into()], vec!["child.a".into()]))
        );
    }

    #[test]
    fn repeated_scopes_merge_rows_and_boundary_ports_by_identity() {
        let mut expansion = NativeStructuralExpansion::new(
            vec!["child.a".into(), "child.b".into()],
            vec![],
            "child.a".into(),
        );
        expansion.next_query();
        expansion
            .merge_scope(
                vec![],
                vec![(7, vec!["child.a".into()], None)],
                vec![(11, "child".into(), vec![], vec!["a".into()])],
                vec!["child.a".into()],
            )
            .unwrap();
        expansion
            .merge_scope(
                vec![],
                vec![(7, vec!["child.b".into()], None)],
                vec![(11, "child".into(), vec!["a".into()], vec!["b".into()])],
                vec!["child.b".into()],
            )
            .unwrap();
        let (attributes, available, rows, boundaries, _, _) = expansion.snapshot();
        assert_eq!(attributes, vec!["child.a", "child.b"]);
        assert!(available.is_empty());
        assert_eq!(
            rows,
            vec![(vec![], 7, vec!["child.a".into(), "child.b".into()])]
        );
        assert_eq!(
            boundaries,
            vec![(
                vec!["child".into()],
                11,
                vec![],
                vec!["a".into(), "b".into()]
            )]
        );
    }

    #[test]
    fn detects_recursive_containment_and_unknown_boundaries() {
        let mut expansion =
            NativeStructuralExpansion::new(vec!["child.a".into()], vec![], "child.a".into());
        expansion.next_query();
        expansion
            .merge_scope(
                vec![],
                vec![],
                vec![(1, "child".into(), vec![], vec!["a".into()])],
                vec!["child.a".into()],
            )
            .unwrap();
        expansion
            .open_context(vec!["child".into()], 9, vec!["inner.a".into()])
            .unwrap();
        expansion
            .merge_scope(
                vec!["child".into()],
                vec![],
                vec![(2, "inner".into(), vec![], vec!["a".into()])],
                vec!["inner.a".into()],
            )
            .unwrap();
        assert!(matches!(
            expansion.validate_expand(&["child".into(), "inner".into()], 9),
            Err(ExpandError::Recursive(_))
        ));
        assert!(matches!(
            expansion.validate_expand(&["unknown".into()], 1),
            Err(ExpandError::UnknownPath(_))
        ));
    }
}
