"""Scalar projection of the RWGS outlet balances with an equivalent flat control."""

# ruff: noqa: D101, D103, INP001 - standalone benchmark equations

from bilt import Implementation, Interface, equation, field, system


@system
class Network(metaclass=Interface):
    coefficient: float = field()
    extent: float = field()
    changes: float = field()
    inlet: float = field()
    outlet: float = field()


@system
class Process(metaclass=Interface):
    coefficient: float = field()
    fresh_carbon: float = field()
    conversion: float = field()
    carbon_fraction: float = field()
    hydrogen_fraction: float = field()
    selectivity: float = field()
    ratio: float = field()
    carbon: float = field()
    carbon_recycle: float = field()
    residual_carbon: float = field()
    extent: float = field()
    residual_hydrogen: float = field()
    target: float = field()
    inlet: float = field()
    changes: float = field()
    outlet: float = field()


@equation
def reaction(coefficient: float, extent: float, changes: float) -> bool:
    return changes == coefficient * extent


@equation
def balance(inlet: float, changes: float, outlet: float) -> bool:
    return outlet == inlet + changes


@equation
def carbon_feed(fresh_carbon: float, carbon_recycle: float, carbon: float) -> bool:
    return carbon == fresh_carbon + carbon_recycle


@equation
def carbon_remaining(carbon: float, conversion: float, residual_carbon: float) -> bool:
    return residual_carbon == carbon * (1.0 - conversion)


@equation
def carbon_return(residual_carbon: float, carbon_recycle: float, carbon_fraction: float) -> bool:
    return carbon_recycle == residual_carbon * carbon_fraction


@equation
def hydrogen_eliminated(target: float, residual_hydrogen: float, hydrogen_fraction: float) -> bool:
    return target == residual_hydrogen * (1.0 - hydrogen_fraction)


@equation
def coefficient_link(coefficient: float, network: Network) -> bool:
    return coefficient == network.coefficient


@equation
def outlet_link(outlet: float, network: Network) -> bool:
    return outlet == network.outlet


@equation
def child_hydrogen_balance(residual_hydrogen: float, network: Network) -> bool:
    return residual_hydrogen == network.inlet + network.changes


@equation
def child_carbon_extent(carbon: float, conversion: float, network: Network) -> bool:
    return network.extent == carbon * conversion


@equation
def child_target_ratio(target: float, selectivity: float, ratio: float, network: Network) -> bool:
    return target == network.extent * selectivity * ratio


@equation
def hydrogen_balance(residual_hydrogen: float, inlet: float, changes: float) -> bool:
    return residual_hydrogen == inlet + changes


@equation
def carbon_extent(carbon: float, conversion: float, extent: float) -> bool:
    return extent == carbon * conversion


@equation
def target_ratio(target: float, selectivity: float, ratio: float, extent: float) -> bool:
    return target == extent * selectivity * ratio


RAW_INPUTS = {
    "coefficient": -1.6,
    "fresh_carbon": 20.0,
    "conversion": 0.5,
    "carbon_fraction": 0.5,
    "hydrogen_fraction": 0.5,
    "selectivity": 0.8,
    "ratio": 2.0,
}
# Carbon after recycle is 20 / (1 - 0.5 * (1 - 0.5)) = 80 / 3.
# Half reacts and the hydrogen target is (40 / 3) * 0.8 * 2 = 64 / 3.
# The child outlet is the hydrogen residual, so it is (64 / 3) / (1 - 0.5).
EXPECTED_OUTLET = 128 / 3


def build_subsystem_boundary_model(*, nested: bool) -> Implementation:
    """Build equivalent scalar balances with or without a child boundary."""
    common = [carbon_feed, carbon_remaining, carbon_return, hydrogen_eliminated]
    if nested:
        return Implementation(
            Process,
            [*common, coefficient_link, outlet_link, child_hydrogen_balance, child_carbon_extent, child_target_ratio],
            internal_implementations={"network": Implementation(Network, [reaction, balance])},
        )
    return Implementation(Process, [*common, hydrogen_balance, carbon_extent, target_ratio, reaction, balance])
