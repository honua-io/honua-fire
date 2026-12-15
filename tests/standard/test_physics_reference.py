"""Standard test, owned by the outside checker. Commit unchanged.

Rule R10: every formula of src/honua_fire/physics gives the published or derived reference value,
refuses what lies outside its stated range instead of limiting it, and holds each coefficient once.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import math
import tomllib
from pathlib import Path
from typing import Any

import physics_reference as ref
import pytest

REPO = Path(__file__).resolve().parents[2]
SCOPE = tomllib.loads((Path(__file__).parent / "scope.toml").read_text(encoding="utf-8"))
ROOT = REPO / SCOPE["package_root"]
MODULES = ("humidity", "moisture", "fwi")
HALF_UNIT = {1: 0.05, 2: 0.005}
SLACK = 1e-6
RELATIVE = 1e-9


def _module(name: str) -> Any:
    return importlib.import_module(f"honua_fire.physics.{name}")


def _functions() -> list[tuple[str, str, Any]]:
    found = []
    for name in MODULES:
        module = _module(name)
        found.extend(
            (name, fn, getattr(module, fn))
            for fn in module.__all__
            if callable(getattr(module, fn))
        )
    return found


def _range(module: str, function: str, argument: str) -> tuple[float, float]:
    return ref.RANGE_EXCEPTIONS.get((module, function, argument), ref.RANGES[module][argument])


def _valid(module: str, function: str, names: list[str]) -> dict[str, Any]:
    """A call every function accepts: mid-range values, July, a dewpoint below the air."""
    args: dict[str, Any] = {}
    for name in names:
        if name == "month":
            args[name] = 7
        else:
            low, high = _range(module, function, name)
            args[name] = low + (high - low) / 2
    if "dewpoint_c" in args:
        args["dewpoint_c"] = args["temp_c"] - 5.0
    return args


def test_the_published_sample_comes_out_again() -> None:
    fwi = _module("fwi")
    ffmc, dmc, dc = ref.START["ffmc"], ref.START["dmc"], ref.START["dc"]
    wrong = []
    for month, day, temp, rh, wind, rain, *printed in ref.SAMPLE:
        ffmc = fwi.fine_fuel_moisture_code(ffmc, temp, rh, wind, rain)
        dmc = fwi.duff_moisture_code(dmc, temp, rh, rain, month)
        dc = fwi.drought_code(dc, temp, rain, month)
        isi = fwi.initial_spread_index(ffmc, wind)
        bui = fwi.buildup_index(dmc, dc)
        index = fwi.fire_weather_index(isi, bui)
        got = (ffmc, dmc, dc, isi, bui, index, fwi.daily_severity_rating(index))
        for name, value, want, places in zip(
            ("FFMC", "DMC", "DC", "ISI", "BUI", "FWI", "DSR"),
            got,
            printed,
            (1,) * 6 + (2,),
            strict=True,
        ):
            if abs(value - want) > HALF_UNIT[places] + SLACK:
                wrong.append(f"{month}/{day} {name}: {value!r}, printed {want}")
    assert not wrong, "\n".join(wrong)


def test_the_derived_points_come_out_again() -> None:
    wrong = []
    for module, function, args, want in ref.POINTS:
        got = getattr(_module(module), function)(*args)
        if not math.isclose(got, want, rel_tol=RELATIVE, abs_tol=RELATIVE):
            wrong.append(f"{module}.{function}{args}: {got!r}, reference {want!r}")
    assert not wrong, "\n".join(wrong)


def test_the_tables_of_day_length_are_those_of_the_report() -> None:
    fwi = _module("fwi")
    assert tuple(fwi.DMC_DAY_LENGTH) == (
        6.5,
        7.5,
        9.0,
        12.8,
        13.9,
        13.9,
        12.4,
        10.9,
        9.4,
        8.0,
        7.0,
        6.0,
    )
    assert tuple(fwi.DC_DAY_LENGTH_FACTOR) == (
        -1.6,
        -1.6,
        -1.6,
        0.9,
        3.8,
        5.8,
        6.4,
        5.0,
        2.4,
        0.4,
        -1.6,
        -1.6,
    )


def test_every_argument_has_a_stated_range() -> None:
    missing = [
        f"{module}.{function}({name})"
        for module, function, call in _functions()
        for name in inspect.signature(call).parameters
        if name != "month" and name not in ref.RANGES[module]
    ]
    assert not missing, f"arguments with no range in physics_reference.RANGES: {missing}"


def test_both_ends_of_every_range_are_accepted_and_a_step_outside_is_refused() -> None:
    problems = []
    for module, function, call in _functions():
        names = list(inspect.signature(call).parameters)
        for name in names:
            if name == "month":
                continue
            low, high = _range(module, function, name)
            open_low = (module, function, name) in ref.OPEN_LOW
            for value, accepted in (
                (low, not open_low),
                (high, True),
                (math.nextafter(low, -math.inf), False),
                (math.nextafter(high, math.inf), False),
            ):
                args = _valid(module, function, names)
                args[name] = value
                if name == "temp_c" and "dewpoint_c" in args:
                    args["dewpoint_c"] = min(
                        args["dewpoint_c"], max(value, ref.RANGES[module]["dewpoint_c"][0])
                    )
                if name == "dewpoint_c" and value > args["temp_c"]:
                    args["temp_c"] = min(value, ref.RANGES[module]["temp_c"][1])
                try:
                    call(**args)
                    refused = False
                except ValueError:
                    refused = True
                if refused == accepted:
                    problems.append(
                        f"{module}.{function}: {name}={value!r} was "
                        f"{'refused' if refused else 'accepted'}"
                    )
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, True, "20", None, [20.0]])
def test_a_value_that_is_no_finite_number_is_refused(bad: object) -> None:
    accepted = []
    for module, function, call in _functions():
        names = list(inspect.signature(call).parameters)
        for name in names:
            args = _valid(module, function, names)
            args[name] = bad
            try:
                call(**args)
            except ValueError:
                continue
            accepted.append(f"{module}.{function}({name}={bad!r})")
    assert not accepted, f"accepted: {accepted}"


@pytest.mark.parametrize("bad", [0, 13, 7.0, -1])
def test_a_month_outside_one_to_twelve_or_not_whole_is_refused(bad: object) -> None:
    fwi = _module("fwi")
    with pytest.raises(ValueError):
        fwi.duff_moisture_code(20.0, 15.0, 50.0, 0.0, bad)
    with pytest.raises(ValueError):
        fwi.drought_code(100.0, 15.0, 0.0, bad)


def test_a_dewpoint_above_the_air_temperature_is_refused() -> None:
    with pytest.raises(ValueError):
        _module("humidity").relative_humidity_pct(10.0, 10.5)


def test_results_are_plain_floats() -> None:
    wrong = [
        f"{module}.{function}"
        for module, function, args, _ in ref.POINTS
        if type(getattr(_module(module), function)(*args)) is not float
    ]
    assert not wrong, f"not a float: {sorted(set(wrong))}"


def _numbers_in(path: Path) -> list[float]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        float(n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float)
    ]


def test_each_coefficient_is_written_once_in_the_package() -> None:
    counts: dict[float, list[str]] = {value: [] for value in ref.ONCE}
    for path in sorted(ROOT.rglob("*.py")):
        for number in _numbers_in(path):
            if number in counts:
                counts[number].append(path.relative_to(ROOT).as_posix())
    wrong = {value: places for value, places in counts.items() if len(places) != 1}
    assert not wrong, f"coefficients not written exactly once: {wrong}"
    outside = {
        value: places for value, places in counts.items() if not places[0].startswith("physics/")
    }
    assert not outside, f"coefficients outside physics/: {outside}"
