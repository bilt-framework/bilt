"""Review diagnostics are advisory and do not invent scalar semantics."""

import pytest

from bilt._tooling.migrate.review import review_quantity_shapes
from bilt._tooling.migrate.rules import migrate_source


def test_quantity_runtime_checks_alone_do_not_require_review() -> None:
    source = (
        "from bilt import Quantity, QuantityTensor\n"
        "def extract(value):\n"
        "    assert isinstance(value, Quantity)\n"
        "    if not isinstance(value, QuantityTensor):\n"
        "        return value.value\n"
        "    return value.values\n"
    )
    result = migrate_source(source)
    assert result.source == source
    assert not result.notes
    assert migrate_source(result.source) == result


def test_known_scalar_magnitudes_do_not_require_review() -> None:
    source = (
        "from bilt.units import second, year\n"
        "seconds = (1.0 * year).convert_to(second).value\n"
        "integer_seconds = (1 * year).convert_to(second).value\n"
        "explicit = float((1.0 * year).convert_to(second).value)\n"
        "def extract() -> float:\n"
        "    return (1.0 * year).convert_to(second).value\n"
    )
    result = migrate_source(source)
    assert result.source == source
    assert not result.notes
    assert migrate_source(result.source) == result


def test_unrelated_and_shadowed_checks_are_not_reported() -> None:
    source = (
        "from other import Quantity\n"
        "from bilt import Quantity as Q\n"
        "assert isinstance(value, Quantity)\n"
        "def shadow(Q):\n"
        "    return isinstance(value, Q)\n"
    )
    assert not migrate_source(source).notes


def test_retained_import_report_does_not_prevent_rewrite() -> None:
    source = (
        "from bilt import Quantity, QuantityTensor\nMass = Quantity | QuantityTensor\nvalue = getattr(model, name)\n"
    )
    result = migrate_source(source)
    assert result.source == source.replace("Mass = Quantity | QuantityTensor", "Mass = Quantity")
    assert result.notes == ("1: review retained import bilt.QuantityTensor; cleanup could not safely remove it",)
    assert migrate_source(result.source) == result


def test_scalar_return_after_quantity_check_is_extracted() -> None:
    source = (
        "from bilt import Quantity\n"
        "def extract(value) -> float:\n"
        "    assert isinstance(value, Quantity)\n"
        "    return value.convert_to(percent).value\n"
    )
    result = migrate_source(source)
    assert result.source == source.replace(
        "return value.convert_to(percent).value", "return float(value.convert_to(percent).value)"
    )
    assert not result.notes
    assert migrate_source(result.source) == result
    corrected = source.replace(
        "    return value.convert_to(percent).value",
        "    magnitude = value.convert_to(percent).value\n    assert isinstance(magnitude, float)\n    return magnitude",
    )
    assert not migrate_source(corrected).notes


def test_numpy_boundary_after_negative_tensor_check() -> None:
    source = (
        "import numpy as np\n"
        "from bilt import QuantityTensor\n"
        "def extract(converted):\n"
        "    if not isinstance(converted, QuantityTensor):\n"
        "        return np.broadcast_to(converted.value, shape)\n"
        "    return converted.values\n"
    )
    result = migrate_source(source)
    assert result.source == source
    assert result.notes == (
        "5: review magnitude at scalar or NumPy boundary; explicitly narrow or extract the intended shape",
    )
    corrected = source.replace(
        "        return np.broadcast_to(converted.value, shape)",
        "        magnitude = converted.value\n"
        "        assert isinstance(magnitude, float)\n"
        "        return np.broadcast_to(magnitude, shape)",
    )
    assert not migrate_source(corrected).notes


def test_numpy_boundary_after_quantity_assertion() -> None:
    source = (
        "import numpy as np\n"
        "from bilt import Quantity\n"
        "def check(efficiency):\n"
        "    assert isinstance(efficiency, Quantity)\n"
        "    np.testing.assert_allclose(efficiency.convert_to(percent).value, 2.0)\n"
    )
    assert migrate_source(source).notes == (
        "5: review magnitude at scalar or NumPy boundary; explicitly narrow or extract the intended shape",
    )


def test_no_review_for_unrelated_magnitude_or_shape_independent_use() -> None:
    source = (
        "import numpy as np\n"
        "from bilt import Quantity\n"
        "def unrelated(value) -> float:\n"
        "    return value.value\n"
        "def check(value):\n"
        "    assert isinstance(value, Quantity)\n"
        "    assert value.convert_to(percent).value == expected\n"
        "    return value.value\n"
        "def explicit(value: Quantity) -> float:\n"
        "    return float(value.value)\n"
        "def unrelated_numpy(value):\n"
        "    return np.broadcast_to(value.value, shape)\n"
    )
    assert not migrate_source(source).notes


def test_read_only_review_matches_migration_notes() -> None:
    source = "from bilt import Quantity\ndef extract(value: Quantity) -> float:\n    return value.value\n"
    assert review_quantity_shapes(source) == (
        "3: review magnitude at scalar or NumPy boundary; explicitly narrow or extract the intended shape",
    )
    result = migrate_source(source)
    assert result.source == source.replace("return value.value", "return float(value.value)")
    assert not result.notes
    assert migrate_source(result.source) == result


def test_known_quantity_broadcast_in_scalar_branch() -> None:
    source = (
        "import numpy as np\n"
        "from bilt import Quantity, QuantityTensor\n"
        "def align(value: Quantity, unit):\n"
        "    converted = value.convert_to(unit)\n"
        "    if not isinstance(converted, QuantityTensor):\n"
        "        return np.broadcast_to(converted.value, shape)\n"
        "    return converted.values\n"
    )
    expected = source.replace("broadcast_to(converted.value,", "broadcast_to(float(converted.value),")
    result = migrate_source(source)
    assert result.source == expected
    assert not result.notes
    assert migrate_source(result.source) == result


def test_scalar_extraction_does_not_reuse_stale_assertion() -> None:
    source = (
        "from bilt import Quantity\n"
        "def extract(value) -> float:\n"
        "    assert isinstance(value, Quantity)\n"
        "    value = other\n"
        "    return value.value\n"
    )
    assert migrate_source(source).source == source


def test_scalar_extraction_respects_shadowed_float() -> None:
    source = "from bilt import Quantity\ndef extract(value: Quantity, float) -> float:\n    return value.value\n"
    assert migrate_source(source).source == source


def test_known_quantity_broadcast_without_scalar_guard_is_not_extracted() -> None:
    source = (
        "import numpy as np\n"
        "from bilt import Quantity\n"
        "def align(value: Quantity):\n"
        "    return np.broadcast_to(value.value, shape)\n"
    )
    result = migrate_source(source)
    assert result.source == source
    assert result.notes


def test_quantity_scalar_conversion_runtime_contract() -> None:
    from bilt import axis, tensor  # noqa: PLC0415
    from bilt.units import meter  # noqa: PLC0415

    expected = 2.0
    assert float((expected * meter).value) == expected
    assert float(tensor(expected, unit=meter).value) == expected
    with pytest.raises(TypeError):
        float(tensor([2.0, 3.0], over=axis("sample"), unit=meter).value)
