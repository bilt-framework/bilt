//! Drive ordered plan realization while the backend compiles opaque operations.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

type Output<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>);

/// Compile each block against the domains available after its predecessors.
/// A successful callback returns its callables and an ordered mapping of
/// output ports to domains. Joint solves put their private solve callable
/// before the public projections. A rejection is returned unchanged.
#[pyfunction]
pub(crate) fn realize_ordered<'py>(
    py: Python<'py>,
    block_count: usize,
    input_domains: &Bound<'py, PyDict>,
    compile_block: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let domains = input_domains.copy()?;
    let mut callables = Vec::with_capacity(block_count);
    let mut outputs: Vec<Output<'_>> = Vec::with_capacity(block_count);
    for index in 0..block_count {
        let result = compile_block.call1((index, &domains))?;
        let Ok(stage) = result.cast::<PyTuple>() else {
            return Ok(result);
        };
        let (compiled, resolved): (Bound<'_, PyTuple>, Bound<'_, PyDict>) = stage.extract()?;
        let projection_start = compiled.len().checked_sub(resolved.len()).ok_or_else(|| {
            PyValueError::new_err("Realization returned more output domains than callables.")
        })?;
        domains.update(resolved.as_mapping())?;
        outputs.extend(
            resolved
                .iter()
                .zip(compiled.iter().skip(projection_start))
                .map(|((port, domain), callable)| (port, callable, domain)),
        );
        callables.extend(compiled.iter());
    }
    Ok((callables, outputs).into_pyobject(py)?.into_any())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advances_with_resolved_domains_and_exposes_only_projections() {
        Python::initialize();
        Python::attach(|py| {
            let backend = PyModule::from_code(
                py,
                c"
def compile(index, domains):
    if index == 0:
        assert domains == {'input': domain}
        return ('solve', 'left projection', 'right projection'), {'left': domain, 'right': domain}
    assert domains == {'input': domain, 'left': domain, 'right': domain}
    return ('consumer',), {'answer': domain}
domain = object()
",
                c"realization_test.py",
                c"realization_test",
            )
            .unwrap();
            let domain = backend.getattr("domain").unwrap();
            let input_domains = PyDict::new(py);
            input_domains.set_item("input", &domain).unwrap();
            let result =
                realize_ordered(py, 2, &input_domains, &backend.getattr("compile").unwrap())
                    .unwrap();
            type TestOutput<'py> = (String, String, Bound<'py, PyAny>);
            let (callables, outputs): (Vec<String>, Vec<TestOutput<'_>>) =
                result.extract().unwrap();
            assert_eq!(
                callables,
                ["solve", "left projection", "right projection", "consumer"]
            );
            assert_eq!(
                outputs
                    .iter()
                    .map(|(port, callable, actual)| {
                        assert!(actual.is(&domain));
                        (port.as_str(), callable.as_str())
                    })
                    .collect::<Vec<_>>(),
                [
                    ("left", "left projection"),
                    ("right", "right projection"),
                    ("answer", "consumer"),
                ]
            );
            assert_eq!(input_domains.len(), 1);
        });
    }

    #[test]
    fn stops_at_the_failed_block_and_preserves_its_rejection() {
        Python::initialize();
        Python::attach(|py| {
            let backend = PyModule::from_code(
                py,
                c"
def compile(index, domains):
    assert index < 2
    if index == 0:
        return ('first',), {'ready': 1}
    assert domains == {'ready': 1}
    return failure
failure = object()
",
                c"realization_test.py",
                c"realization_test",
            )
            .unwrap();
            let inputs = PyDict::new(py);
            let compile = backend.getattr("compile").unwrap();
            let result = realize_ordered(py, 3, &inputs, &compile).unwrap();
            assert!(result.is(&backend.getattr("failure").unwrap()));
            assert!(inputs.is_empty());

            let empty = realize_ordered(py, 0, &inputs, &compile).unwrap();
            let (callables, outputs): (Vec<String>, Vec<Bound<'_, PyAny>>) =
                empty.extract().unwrap();
            assert!(callables.is_empty());
            assert!(outputs.is_empty());
        });
    }
}
