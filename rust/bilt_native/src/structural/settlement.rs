//! Request-local producer dependency settlement.

use super::dependency_plan;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::{HashMap, HashSet};

pub(super) type Row = (usize, Vec<usize>, Vec<usize>, bool);
pub(super) type RouteRequest = (String, usize, Vec<usize>, String);
type SettledStep = (usize, usize, Vec<usize>, Option<Vec<usize>>);
pub(super) type PlannedBlock = (Vec<(usize, usize, Option<Vec<usize>>)>, bool);

#[derive(Clone)]
enum ChildPhase {
    PreferredDependencies {
        boundary: Vec<usize>,
        index: usize,
    },
    ParentInputs {
        ports: Vec<usize>,
        index: usize,
        waiting: bool,
    },
    ChildInputs {
        ports: Vec<usize>,
        index: usize,
        before: Option<usize>,
    },
    ChildInputRoute {
        ports: Vec<usize>,
        index: usize,
    },
    SpeculativeRoute,
}

#[derive(Clone)]
enum Phase {
    Start,
    Dependencies { inputs: Vec<usize>, index: usize },
    Child(ChildPhase),
}

struct Frame {
    output: usize,
    phase: Phase,
    revision: usize,
    cycle_visits: usize,
}

pub(crate) struct NativeTargetSettlement {
    rows: Vec<Option<Row>>,
    available: HashSet<usize>,
    candidates: HashSet<usize>,
    preferred: HashMap<usize, Vec<usize>>,
    targets: Vec<usize>,
    target_index: usize,
    pass_before: Option<usize>,
    defer_child_boundary: bool,
    resolution_budget: Option<usize>,
    established: HashSet<usize>,
    #[cfg(test)]
    requested: HashSet<usize>,
    active: HashSet<usize>,
    stalled_at: HashMap<usize, usize>,
    steps: HashMap<usize, SettledStep>,
    cycle_visits: usize,
    stack: Vec<Frame>,
    pending_route: Option<usize>,
    resolution_entries: usize,
}

impl NativeTargetSettlement {
    pub(super) fn new(
        rows: Vec<Option<Row>>,
        available: Vec<usize>,
        targets: Vec<usize>,
        preferred: Vec<(usize, Vec<usize>)>,
        defer_child_boundary: bool,
        resolution_budget: Option<usize>,
    ) -> PyResult<Self> {
        if available
            .iter()
            .chain(&targets)
            .chain(
                rows.iter()
                    .flatten()
                    .flat_map(|(_, deps, ports, _)| deps.iter().chain(ports)),
            )
            .chain(
                preferred
                    .iter()
                    .flat_map(|(output, boundary)| std::iter::once(output).chain(boundary)),
            )
            .any(|&id| id >= rows.len())
        {
            return Err(PyValueError::new_err(
                "Settlement references an unknown attribute ID.",
            ));
        }
        let available: HashSet<_> = available.into_iter().collect();
        let mut candidates = available.clone();
        candidates.extend(
            rows.iter()
                .enumerate()
                .filter_map(|(id, row)| row.as_ref().map(|_| id)),
        );
        let mut preferred_map = HashMap::new();
        for (output, mut boundary) in preferred {
            boundary.sort_unstable();
            boundary.dedup();
            preferred_map.insert(output, boundary);
        }
        Ok(Self {
            rows,
            available: available.clone(),
            candidates,
            preferred: preferred_map,
            targets,
            target_index: 0,
            pass_before: None,
            defer_child_boundary,
            resolution_budget,
            established: available,
            #[cfg(test)]
            requested: HashSet::new(),
            active: HashSet::new(),
            stalled_at: HashMap::new(),
            steps: HashMap::new(),
            cycle_visits: 0,
            stack: Vec::new(),
            pending_route: None,
            resolution_entries: 0,
        })
    }

    /// Advance until Python must answer one child-route query or settlement ends.
    pub(super) fn next_action(&mut self) -> PyResult<Option<RouteRequest>> {
        if self.pending_route.is_some() {
            return Err(PyValueError::new_err(
                "A child-route query must be resumed before requesting another action.",
            ));
        }
        loop {
            if self.stack.is_empty() {
                if self.target_index >= self.targets.len() {
                    return Ok(None);
                }
                let target = self.targets[self.target_index];
                if self.established.contains(&target) {
                    self.target_index += 1;
                    self.pass_before = None;
                    continue;
                }
                match self.pass_before {
                    Some(before) if before == self.established.len() => {
                        self.target_index += 1;
                        self.pass_before = None;
                        continue;
                    }
                    _ => {
                        self.pass_before = Some(self.established.len());
                        if !self.push_frame(target) {
                            return Ok(Some(self.budget_action(target)));
                        }
                    }
                }
            }

            let index = self.stack.len() - 1;
            let output = self.stack[index].output;
            match self.stack[index].phase.clone() {
                Phase::Start => {
                    if self.active.contains(&output) {
                        self.cycle_visits += 1;
                        self.stack.pop();
                        continue;
                    }
                    if self.established.contains(&output)
                        || self.stalled_at.get(&output) == Some(&self.established.len())
                    {
                        self.stack.pop();
                        continue;
                    }
                    #[cfg(test)]
                    self.requested.insert(output);
                    let Some((operation, dependencies, ports, is_child)) =
                        self.rows[output].as_ref().cloned()
                    else {
                        self.stack.pop();
                        continue;
                    };
                    self.active.insert(output);
                    if is_child {
                        self.steps.remove(&output);
                        let mut ports: Vec<_> = ports
                            .into_iter()
                            .filter(|&port| port != output && self.candidates.contains(&port))
                            .collect();
                        ports.sort_unstable();
                        ports.dedup();
                        let preferred = self.preferred.get(&output).filter(|boundary| {
                            boundary.iter().all(|id| self.candidates.contains(id))
                        });
                        let phase = if let Some(boundary) = preferred {
                            ChildPhase::PreferredDependencies {
                                boundary: boundary.clone(),
                                index: 0,
                            }
                        } else {
                            ChildPhase::ParentInputs {
                                ports: ports.clone(),
                                index: 0,
                                waiting: false,
                            }
                        };
                        self.stack[index].phase = Phase::Child(phase);
                    } else {
                        self.steps
                            .insert(output, (output, operation, dependencies.clone(), None));
                        self.stack[index].phase = Phase::Dependencies {
                            inputs: dependencies,
                            index: 0,
                        };
                    }
                }
                Phase::Dependencies {
                    inputs,
                    index: next,
                } => {
                    if next < inputs.len() {
                        self.stack[index].phase = Phase::Dependencies {
                            inputs: inputs.clone(),
                            index: next + 1,
                        };
                        if !self.push_frame(inputs[next]) {
                            return Ok(Some(self.budget_action(inputs[next])));
                        }
                    } else {
                        if inputs.iter().all(|input| self.established.contains(input)) {
                            self.established.insert(output);
                        }
                        self.finish_frame();
                    }
                }
                Phase::Child(child_phase) => match child_phase {
                    ChildPhase::PreferredDependencies {
                        boundary,
                        index: next,
                    } => {
                        if next < boundary.len() {
                            self.stack[index].phase =
                                Phase::Child(ChildPhase::PreferredDependencies {
                                    boundary: boundary.clone(),
                                    index: next + 1,
                                });
                            if !self.push_frame(boundary[next]) {
                                return Ok(Some(self.budget_action(boundary[next])));
                            }
                        } else {
                            let mut offered = boundary.clone();
                            offered.extend(self.available.iter().copied());
                            offered.sort_unstable();
                            offered.dedup();
                            self.stack[index].phase = Phase::Child(ChildPhase::ParentInputs {
                                ports: self.child_ports(output),
                                index: 0,
                                waiting: false,
                            });
                            return Ok(Some(self.request_route(output, offered, "preferred")));
                        }
                    }
                    ChildPhase::ParentInputs {
                        ports,
                        index: next,
                        waiting,
                    } => {
                        if waiting {
                            if self.defer_child_boundary {
                                let port = ports[next - 1];
                                if !self.established.contains(&port) {
                                    return Ok(Some(self.defer_action(output)));
                                }
                            }
                            self.stack[index].phase = Phase::Child(ChildPhase::ParentInputs {
                                ports,
                                index: next,
                                waiting: false,
                            });
                        } else if next < ports.len() {
                            let port = ports[next];
                            if self.rows[port]
                                .as_ref()
                                .is_some_and(|(_, _, _, child)| !child)
                            {
                                self.stack[index].phase = Phase::Child(ChildPhase::ParentInputs {
                                    ports,
                                    index: next + 1,
                                    waiting: true,
                                });
                                if !self.push_frame(port) {
                                    return Ok(Some(self.budget_action(port)));
                                }
                            } else {
                                self.stack[index].phase = Phase::Child(ChildPhase::ParentInputs {
                                    ports,
                                    index: next + 1,
                                    waiting: false,
                                });
                            }
                        } else {
                            let boundary = self.established_ids();
                            self.stack[index].phase = Phase::Child(ChildPhase::ChildInputs {
                                ports: ports.clone(),
                                index: 0,
                                before: None,
                            });
                            return Ok(Some(self.request_route(output, boundary, "established")));
                        }
                    }
                    ChildPhase::ChildInputs {
                        ports,
                        index: next,
                        before,
                    } => {
                        if let Some(before) = before {
                            if self.established.len() != before {
                                self.stack[index].phase =
                                    Phase::Child(ChildPhase::ChildInputRoute {
                                        ports,
                                        index: next,
                                    });
                                let boundary = self.established_ids();
                                return Ok(Some(self.request_route(
                                    output,
                                    boundary,
                                    "incremental",
                                )));
                            }
                            self.stack[index].phase = Phase::Child(ChildPhase::ChildInputs {
                                ports,
                                index: next + 1,
                                before: None,
                            });
                        } else if next < ports.len() {
                            let port = ports[next];
                            if self.rows[port]
                                .as_ref()
                                .is_some_and(|(_, _, _, child)| *child)
                            {
                                self.stack[index].phase = Phase::Child(ChildPhase::ChildInputs {
                                    ports,
                                    index: next,
                                    before: Some(self.established.len()),
                                });
                                if !self.push_frame(port) {
                                    return Ok(Some(self.budget_action(port)));
                                }
                            } else {
                                self.stack[index].phase = Phase::Child(ChildPhase::ChildInputs {
                                    ports,
                                    index: next + 1,
                                    before: None,
                                });
                            }
                        } else if self.defer_child_boundary
                            && !ports.iter().all(|port| self.established.contains(port))
                        {
                            return Ok(Some(self.defer_action(output)));
                        } else {
                            self.stack[index].phase = Phase::Child(ChildPhase::SpeculativeRoute);
                            return Ok(Some(self.request_route(
                                output,
                                self.candidates_ids(),
                                "speculative",
                            )));
                        }
                    }
                    ChildPhase::ChildInputRoute { ports, index: next } => {
                        self.stack[index].phase = Phase::Child(ChildPhase::ChildInputs {
                            ports,
                            index: next + 1,
                            before: None,
                        });
                    }
                    ChildPhase::SpeculativeRoute => {
                        self.finish_frame();
                    }
                },
            }
        }
    }

    /// Resume the most recent route request with consumed parent attribute IDs.
    pub(super) fn resume_child_route(&mut self, inputs: Option<Vec<usize>>) -> PyResult<()> {
        let Some(output) = self.pending_route.take() else {
            return Err(PyValueError::new_err(
                "No child-route query is awaiting a response.",
            ));
        };
        let Some(inputs) = inputs else {
            return Ok(());
        };
        let Some((_, _, child_ports, true)) = self.rows[output].as_ref() else {
            return Err(PyValueError::new_err(
                "Child-route response does not match a child producer.",
            ));
        };
        if inputs
            .iter()
            .any(|&id| id >= self.rows.len() || id == output || !child_ports.contains(&id))
        {
            return Err(PyValueError::new_err(
                "Child route references an invalid child input ID.",
            ));
        }
        let (operation, _, _, _) = self.rows[output]
            .as_ref()
            .expect("validated child producer");
        let mut inputs = inputs;
        inputs.sort_unstable();
        inputs.dedup();
        self.steps.insert(
            output,
            (output, *operation, inputs.clone(), Some(inputs.clone())),
        );
        let frame = self
            .stack
            .last_mut()
            .expect("child route frame remains on the stack");
        frame.phase = Phase::Dependencies { inputs, index: 0 };
        Ok(())
    }

    #[cfg(test)]
    fn results(&self) -> (Vec<SettledStep>, Vec<usize>) {
        let mut steps: Vec<_> = self.steps.values().cloned().collect();
        steps.sort_unstable_by_key(|step| step.0);
        let mut rejected: Vec<_> = self
            .requested
            .iter()
            .copied()
            .filter(|&id| self.rows[id].is_some() && !self.steps.contains_key(&id))
            .collect();
        rejected.sort_unstable();
        (steps, rejected)
    }

    /// For route queries, export only the supplied inputs reached by this plan
    /// and the cyclic blocks that still need mathematical classification.
    pub(super) fn ordered_blocks(
        &self,
        inputs_only: bool,
    ) -> (Vec<PlannedBlock>, Option<usize>, Vec<usize>) {
        let mut dependencies = vec![None; self.rows.len()];
        for (&output, (_, _, consumed, _)) in &self.steps {
            dependencies[output] = Some(consumed.clone());
        }
        let supplied: Vec<_> = self.available.iter().copied().collect();
        let (blocks, missing) = dependency_plan(&dependencies, &supplied, &self.targets);
        let mut required = Vec::new();
        if inputs_only {
            // Settlement may have explored producers outside the chosen child route.
            // A successful closure terminates only at supplied attributes.
            for (members, _) in &blocks {
                for &output in members {
                    required.extend(
                        dependencies[output]
                            .as_deref()
                            .expect("selected outputs have a producer")
                            .iter()
                            .copied()
                            .filter(|id| self.available.contains(id)),
                    );
                }
            }
            required.sort_unstable();
            required.dedup();
        }
        let blocks = blocks
            .into_iter()
            .filter(|(_, cyclic)| !inputs_only || *cyclic)
            .map(|(members, cyclic)| {
                let steps = members
                    .into_iter()
                    .map(|output| {
                        let (_, operation, _, child_inputs) = &self.steps[&output];
                        (output, *operation, child_inputs.clone())
                    })
                    .collect();
                (steps, cyclic)
            })
            .collect();
        (blocks, missing, required)
    }

    pub(super) fn resolution_entries(&self) -> usize {
        self.resolution_entries
    }
}

impl NativeTargetSettlement {
    fn push_frame(&mut self, output: usize) -> bool {
        if self
            .resolution_budget
            .is_some_and(|budget| self.resolution_entries >= budget)
        {
            return false;
        }
        self.resolution_entries += 1;
        let frame = self.frame(output);
        self.stack.push(frame);
        true
    }

    fn frame(&self, output: usize) -> Frame {
        Frame {
            output,
            phase: Phase::Start,
            revision: self.established.len(),
            cycle_visits: self.cycle_visits,
        }
    }

    fn finish_frame(&mut self) {
        let frame = self.stack.pop().expect("settlement frame exists");
        self.active.remove(&frame.output);
        if frame.revision == self.established.len() && frame.cycle_visits == self.cycle_visits {
            self.stalled_at.insert(frame.output, frame.revision);
        }
    }

    fn request_route(&mut self, output: usize, boundary: Vec<usize>, policy: &str) -> RouteRequest {
        self.pending_route = Some(output);
        (
            "child_route".to_owned(),
            output,
            boundary,
            policy.to_owned(),
        )
    }

    fn defer_action(&mut self, output: usize) -> RouteRequest {
        self.pending_route = Some(output);
        ("deferred".to_owned(), output, Vec::new(), String::new())
    }

    fn budget_action(&self, output: usize) -> RouteRequest {
        (
            "budget_exceeded".to_owned(),
            output,
            Vec::new(),
            String::new(),
        )
    }

    fn child_ports(&self, output: usize) -> Vec<usize> {
        let mut ports = self.rows[output]
            .as_ref()
            .map(|(_, _, ports, _)| ports.clone())
            .unwrap_or_default()
            .into_iter()
            .filter(|&port| port != output && self.candidates.contains(&port))
            .collect::<Vec<_>>();
        ports.sort_unstable();
        ports.dedup();
        ports
    }

    fn established_ids(&self) -> Vec<usize> {
        let mut ids: Vec<_> = self.established.iter().copied().collect();
        ids.sort_unstable();
        ids
    }

    fn candidates_ids(&self) -> Vec<usize> {
        let mut ids: Vec<_> = self.candidates.iter().copied().collect();
        ids.sort_unstable();
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(inputs: Vec<usize>) -> Option<Row> {
        Some((0, inputs, vec![], false))
    }

    #[test]
    fn settles_chains_and_reports_unresolved_inputs() {
        let mut state = NativeTargetSettlement::new(
            vec![row(vec![0]), row(vec![1]), row(vec![2]), None],
            vec![0],
            vec![3],
            vec![],
            false,
            None,
        )
        .unwrap();
        assert_eq!(state.next_action().unwrap(), None);
        let (steps, rejected) = state.results();
        assert!(steps.is_empty());
        assert_eq!(rejected, Vec::<usize>::new());
        assert_eq!(state.ordered_blocks(true), (vec![], Some(3), vec![]));

        let mut state = NativeTargetSettlement::new(
            vec![row(vec![]), row(vec![0]), row(vec![1])],
            vec![],
            vec![2],
            vec![],
            false,
            None,
        )
        .unwrap();
        assert_eq!(state.next_action().unwrap(), None);
        assert_eq!(state.results().0.len(), 3);
        assert_eq!(state.ordered_blocks(true), (vec![], None, vec![]));
    }

    #[test]
    fn input_query_retains_only_reachable_supplies_and_coupled_blocks() {
        let mut state = NativeTargetSettlement::new(
            vec![
                None,
                None,
                None,
                row(vec![0, 4]),
                row(vec![3, 1]),
                row(vec![0, 3]),
            ],
            vec![0, 1, 2],
            vec![5],
            vec![],
            false,
            None,
        )
        .unwrap();
        assert_eq!(state.next_action().unwrap(), None);
        let (blocks, missing, required) = state.ordered_blocks(true);
        assert_eq!(missing, None);
        assert_eq!(required, [0, 1]);
        let (full, _, _) = state.ordered_blocks(false);
        assert_eq!(full.len(), 2);
        assert!(full[0].1);
        assert_eq!(blocks, full[..1]);
    }

    #[test]
    fn child_query_ignores_an_explored_but_unused_parent_producer() {
        let mut state = NativeTargetSettlement::new(
            vec![
                None,
                None,
                row(vec![1]),
                Some((7, vec![], vec![0, 2, 3], true)),
            ],
            vec![0, 1],
            vec![3],
            vec![],
            false,
            None,
        )
        .unwrap();
        let request = state.next_action().unwrap().unwrap();
        assert!(request.2.contains(&2));
        state.resume_child_route(Some(vec![0])).unwrap();
        assert_eq!(state.next_action().unwrap(), None);
        assert!(state.steps.contains_key(&2));
        assert_eq!(state.ordered_blocks(true), (vec![], None, vec![0]));
    }

    #[test]
    fn multi_target_settlement_reuses_established_values() {
        let mut state = NativeTargetSettlement::new(
            vec![row(vec![1]), row(vec![])],
            vec![],
            vec![0, 1],
            vec![],
            false,
            None,
        )
        .unwrap();
        assert_eq!(state.next_action().unwrap(), None);
        assert_eq!(state.results().0.len(), 2);
        assert!(state.established.contains(&0));
        assert!(state.established.contains(&1));
    }

    #[test]
    fn resolution_budget_stops_before_creating_an_over_budget_frame() {
        let mut state = NativeTargetSettlement::new(
            vec![row(vec![]), row(vec![0])],
            vec![],
            vec![1],
            vec![],
            false,
            Some(1),
        )
        .unwrap();
        let action = state.next_action().unwrap().unwrap();
        assert_eq!(action.0, "budget_exceeded");
        assert_eq!(state.resolution_entries(), 1);
    }

    #[test]
    fn rejects_invalid_attribute_ids_and_child_route_responses() {
        assert!(
            NativeTargetSettlement::new(vec![None], vec![1], vec![], vec![], false, None).is_err()
        );
        let mut state = NativeTargetSettlement::new(
            vec![Some((0, vec![], vec![1], true)), None],
            vec![],
            vec![0],
            vec![],
            false,
            None,
        )
        .unwrap();
        state.next_action().unwrap();
        assert!(state.resume_child_route(Some(vec![0])).is_err());
    }

    #[test]
    fn unavailable_child_routes_are_reported_as_rejected_outputs() {
        let mut state = NativeTargetSettlement::new(
            vec![row(vec![2]), Some((1, vec![], vec![0], true)), None],
            vec![],
            vec![1],
            vec![],
            false,
            None,
        )
        .unwrap();
        let established = state.next_action().unwrap().unwrap();
        assert_eq!(established.3, "established");
        state.resume_child_route(None).unwrap();
        let speculative = state.next_action().unwrap().unwrap();
        assert_eq!(speculative.3, "speculative");
        state.resume_child_route(None).unwrap();
        assert_eq!(state.next_action().unwrap(), None);
        assert_eq!(state.results().1, vec![1]);
        assert_eq!(state.results().0.len(), 1);
    }

    #[test]
    fn child_routes_are_resumable_and_established_before_speculation() {
        let mut state = NativeTargetSettlement::new(
            vec![
                row(vec![]),
                Some((1, vec![], vec![0], true)),
                Some((2, vec![], vec![0, 1], true)),
            ],
            vec![0],
            vec![2],
            vec![],
            false,
            None,
        )
        .unwrap();
        let request = state.next_action().unwrap().unwrap();
        assert_eq!(request.0, "child_route");
        assert_eq!(request.1, 2);
        assert_eq!(request.3, "established");
        state.resume_child_route(Some(vec![0])).unwrap();
        assert_eq!(state.next_action().unwrap(), None);
        assert_eq!(state.results().0.len(), 1);
    }

    #[test]
    fn preferred_routes_precede_established_routes_and_can_be_rejected() {
        let mut state = NativeTargetSettlement::new(
            vec![
                row(vec![]),
                Some((1, vec![], vec![0], true)),
                Some((2, vec![], vec![0, 1], true)),
            ],
            vec![0],
            vec![2],
            vec![(2, vec![0])],
            false,
            None,
        )
        .unwrap();
        let preferred = state.next_action().unwrap().unwrap();
        assert_eq!(preferred.3, "preferred");
        state.resume_child_route(None).unwrap();
        let established = state.next_action().unwrap().unwrap();
        assert_eq!(established.3, "established");
        state.resume_child_route(Some(vec![0])).unwrap();
        assert_eq!(state.next_action().unwrap(), None);
        assert_eq!(state.results().0.len(), 1);
    }

    #[test]
    fn probe_defers_until_unestablished_candidate_child_ports_are_settled() {
        let mut state = NativeTargetSettlement::new(
            vec![
                row(vec![2]),
                None,
                Some((2, vec![], vec![0, 1], true)),
                None,
            ],
            vec![],
            vec![2],
            vec![],
            true,
            None,
        )
        .unwrap();
        let action = state.next_action().unwrap().unwrap();
        assert_eq!(action.0, "deferred");
        assert_eq!(action.1, 2);
    }

    #[test]
    fn deep_chains_are_processed_without_recursion() {
        let size = 20_000;
        let mut rows: Vec<_> = (0..size)
            .map(|id: usize| row(vec![id.saturating_sub(1)]))
            .collect();
        rows[0] = row(vec![]);
        let mut state =
            NativeTargetSettlement::new(rows, vec![], vec![size - 1], vec![], false, None).unwrap();
        assert_eq!(state.next_action().unwrap(), None);
        assert_eq!(state.results().0.len(), size);
    }

    #[test]
    fn stalled_diamonds_keep_unresolved_nodes_without_reexpanding_paths() {
        let depth = 12;
        let mut rows = vec![None];
        let mut previous = 0;
        for _ in 0..depth {
            let left = rows.len();
            let right = left + 1;
            let merge = right + 1;
            rows.extend([
                row(vec![previous]),
                row(vec![previous]),
                row(vec![left, right]),
            ]);
            previous = merge;
        }
        let mut state =
            NativeTargetSettlement::new(rows, vec![], vec![previous], vec![], false, None).unwrap();
        assert_eq!(state.next_action().unwrap(), None);
        assert_eq!(state.results().0.len(), depth * 3);
    }

    #[test]
    fn detects_cycles_and_revisits_stalled_dependencies_after_progress() {
        let mut state = NativeTargetSettlement::new(
            vec![row(vec![1]), row(vec![0]), row(vec![])],
            vec![],
            vec![0, 2],
            vec![],
            false,
            None,
        )
        .unwrap();
        assert_eq!(state.next_action().unwrap(), None);
        assert_eq!(state.results().0.len(), 3);
    }
}
