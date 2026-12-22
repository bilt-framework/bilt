//! Structural coupling proof for a closed square primitive region. Reuse
//! structural matching and dependency scheduling without importing Python objects.

use super::{dependency_plan, matching::perfect_square_matching};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Row = (Vec<usize>, Option<usize>);
pub(super) type Component = Vec<(usize, usize)>;

/// Rows list all unknown dependencies and optionally a forced transform
/// output. Return only multi-variable coupled ancestors of the target,
/// with each member mapped to its original source row. No perfect matching
/// means no proof; symbolic support is checked by the caller.
#[pyfunction]
pub(crate) fn coupled_components(rows: Vec<Row>, target: usize) -> PyResult<Vec<Component>> {
    validate_region(&rows, target).map_err(PyValueError::new_err)?;
    Ok(coupling(&rows, target))
}

/// Keep input validation independent of the Python interpreter, including
/// when testing malformed regions.
fn validate_region(rows: &[Row], target: usize) -> Result<(), &'static str> {
    let size = rows.len();
    if size > usize::MAX / 2
        || target >= size
        || rows.iter().any(|(dependencies, direction)| {
            dependencies.iter().chain(direction).any(|&id| id >= size)
        })
    {
        return Err("Invalid square coupling region ID.");
    }
    Ok(())
}

pub(super) fn coupling(
    rows: &[(impl AsRef<[usize]>, Option<usize>)],
    target: usize,
) -> Vec<Component> {
    let candidates: Vec<&[usize]> = rows
        .iter()
        .map(|(dependencies, direction)| {
            direction
                .as_ref()
                .map_or(dependencies.as_ref(), std::slice::from_ref)
        })
        .collect();
    let Some(assigned) = perfect_square_matching(&candidates) else {
        return Vec::new();
    };
    let dependencies: Vec<_> = assigned
        .iter()
        .enumerate()
        .map(|(attribute, &row)| {
            Some(
                rows[row]
                    .0
                    .as_ref()
                    .iter()
                    .copied()
                    .filter(|&consumed| consumed != attribute)
                    .collect(),
            )
        })
        .collect();

    let (blocks, missing) = dependency_plan(&dependencies, &[], &[target]);
    debug_assert!(missing.is_none(), "perfect assignment has every producer");
    blocks
        .into_iter()
        .filter(|(members, _)| members.len() > 1)
        .map(|(members, _)| {
            members
                .into_iter()
                .map(|attribute| (attribute, assigned[attribute]))
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forced_outputs_preserve_dependencies_but_do_not_allow_reverse_transforms() {
        let rows = vec![(vec![0, 1], Some(0)), (vec![0, 1], Some(1))];
        assert_eq!(coupling(&rows, 0), vec![vec![(0, 0), (1, 1)]]);
        let rows = vec![(vec![0, 1], Some(0)), (vec![0, 1], Some(0))];
        assert!(coupling(&rows, 0).is_empty());
    }

    #[test]
    fn excludes_downstream_and_unrelated_cycles() {
        let rows = vec![
            (vec![0], Some(0)),
            (vec![0, 1, 2], Some(1)),
            (vec![1, 2], Some(2)),
            (vec![1, 3], Some(3)),
        ];
        assert!(coupling(&rows, 0).is_empty());
        assert_eq!(coupling(&rows, 3), vec![vec![(1, 1), (2, 2)]]);
    }

    #[test]
    fn invalid_ids_are_rejected() {
        assert!(validate_region(&[(vec![1], None)], 0).is_err());
        assert!(validate_region(&[(vec![0], Some(1))], 0).is_err());
        assert!(validate_region(&[], 0).is_err());
        assert!(validate_region(&[(vec![0], Some(0))], 0).is_ok());
    }

    #[test]
    fn all_small_equation_graphs_agree_with_every_perfect_assignment() {
        let permutations = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        for mask in 0..512 {
            let rows: Vec<Row> = (0..3)
                .map(|row| {
                    (
                        (0..3)
                            .filter(|&id| mask & (1 << (3 * row + id)) != 0)
                            .collect(),
                        None,
                    )
                })
                .collect();
            for target in 0..3 {
                let mut expected = None;
                for assignment in permutations {
                    if assignment
                        .iter()
                        .enumerate()
                        .any(|(row, id)| !rows[row].0.contains(id))
                    {
                        continue;
                    }
                    // Independent reachability oracle: mutual reachability
                    // identifies cycles, and reachability to target selects ancestors.
                    let mut reaches = [[false; 3]; 3];
                    for (row, &output) in assignment.iter().enumerate() {
                        for &input in &rows[row].0 {
                            reaches[input][output] = true;
                        }
                    }
                    for k in 0..3 {
                        for i in 0..3 {
                            for j in 0..3 {
                                reaches[i][j] |= reaches[i][k] && reaches[k][j];
                            }
                        }
                    }
                    let mut coupled = Vec::new();
                    for (first, reachable) in reaches.iter().enumerate() {
                        if !reachable[target] {
                            continue;
                        }
                        let members: Vec<_> = (0..3)
                            .filter(|&id| reaches[first][id] && reaches[id][first])
                            .collect();
                        if members.len() > 1 && members[0] == first {
                            let sources: Vec<_> = (0..3)
                                .filter(|&row| members.contains(&assignment[row]))
                                .collect();
                            coupled.push((members, sources));
                        }
                    }
                    if let Some(previous) = &expected {
                        assert_eq!(&coupled, previous);
                    }
                    expected = Some(coupled);
                }
                let actual = coupling(&rows, target);
                for component in &actual {
                    for &(attribute, row) in component {
                        assert!(rows[row].0.contains(&attribute));
                    }
                }
                let mut actual: Vec<_> = actual
                    .into_iter()
                    .map(|component| {
                        let (mut members, mut sources): (Vec<_>, Vec<_>) =
                            component.into_iter().unzip();
                        members.sort_unstable();
                        sources.sort_unstable();
                        (members, sources)
                    })
                    .collect();
                actual.sort_unstable();
                assert_eq!(
                    actual,
                    expected.unwrap_or_default(),
                    "mask {mask}, target {target}"
                );
            }
        }
    }
}
