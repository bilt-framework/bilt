mod realization;
mod structural;
mod symbolic;

use pyo3::prelude::*;

#[pyfunction]
fn hello_from_rust() -> &'static str {
    "hello from Rust"
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(hello_from_rust, m)?)?;
    m.add_function(wrap_pyfunction!(realization::realize_ordered, m)?)?;
    m.add_class::<symbolic::NativeDag>()?;
    m.add_class::<structural::NativeIncidence>()?;
    m.add_class::<structural::NativeLocalScope>()?;
    m.add_class::<structural::NativeScopeCache>()?;
    m.add_class::<structural::NativeMatchingGraph>()?;
    m.add_class::<structural::NativePlanningSession>()?;
    m.add_class::<structural::NativeLocalMatching>()?;
    m.add_class::<structural::NativeStructuralExpansion>()?;
    m.add_class::<structural::NativeExpandedIncidence>()?;
    m.add_class::<structural::NativeProducerHints>()?;
    m.add_class::<structural::NativeForwardProducers>()?;
    m.add_function(wrap_pyfunction!(structural::plan_dependencies, m)?)?;
    m.add_function(wrap_pyfunction!(structural::coordinate_blocks, m)?)?;
    m.add_function(wrap_pyfunction!(structural::decompose_incidence, m)?)?;
    m.add_function(wrap_pyfunction!(structural::coupled_components, m)?)?;
    Ok(())
}
