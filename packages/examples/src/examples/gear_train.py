"""Ideal lossless two-stage external gear train (rad/s, N m, W)."""

import typing

from bilt import Implementation, Interface, Tensor, axis, domain, equation, field, system, tensor

SHAFT = axis("shaft")
MESH = axis("gear_mesh")
ShaftValues = typing.Annotated[Tensor, domain(SHAFT)]
MeshValues = typing.Annotated[Tensor, domain(MESH)]

DRIVER = tensor({"first_mesh": "input", "second_mesh": "intermediate"}, over=MESH)
DRIVEN = tensor({"first_mesh": "intermediate", "second_mesh": "output"}, over=MESH)


@system
class GearTrain(metaclass=Interface):
    """A serial train with an input speed and a prescribed output load."""

    speed: Tensor = field()
    transmitted_speed: Tensor = field()
    torque: Tensor = field()
    transmitted_torque: Tensor = field()
    ratio: Tensor = field()
    drive_boundary: Tensor = field()
    load_boundary: Tensor = field()
    power: Tensor = field()


@equation
def speed_transfer(transmitted_speed: ShaftValues, speed: ShaftValues, ratio: MeshValues) -> bool:
    """Apply signed speed ratios and accumulate onto driven shafts."""
    return transmitted_speed == (ratio * speed.sel(SHAFT, DRIVER)).sum(MESH, group_by=DRIVEN, into=SHAFT)


@equation
def drive_speed(speed: ShaftValues, transmitted_speed: ShaftValues, drive_boundary: ShaftValues) -> bool:
    """Prescribe input speed and propagate driven speeds."""
    return speed == transmitted_speed + drive_boundary


@equation
def torque_transfer(transmitted_torque: ShaftValues, torque: ShaftValues, ratio: MeshValues) -> bool:
    """Reflect load torque upstream using lossless power balance."""
    return transmitted_torque == (ratio * torque.sel(SHAFT, DRIVEN)).sum(MESH, group_by=DRIVER, into=SHAFT)


@equation
def shaft_torque(torque: ShaftValues, transmitted_torque: ShaftValues, load_boundary: ShaftValues) -> bool:
    """Prescribe output torque and propagate required driving torque."""
    return torque == transmitted_torque + load_boundary


@equation
def shaft_power(power: Tensor, torque: Tensor, speed: Tensor) -> bool:
    """Calculate signed torque times signed angular speed."""
    return power == torque * speed


gear_train_implementation = Implementation(GearTrain, [speed_transfer, drive_speed, torque_transfer, shaft_torque, shaft_power])
