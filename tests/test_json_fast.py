# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 PersonifAI LLC

"""What `trellion.json_fast` writes and reads, as exact text.

Its output goes to Postgres jsonb, files and the host-services codec, so each
test pins the characters and not only a round trip.
"""

from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from enum import Enum, IntEnum
from pathlib import Path
from typing import NamedTuple
from uuid import UUID

import pytest

from trellion import json_fast

ROOT = Path(__file__).resolve().parents[1]
UID = UUID("12345678-1234-5678-1234-567812345678")
NAN, INF = float("nan"), float("inf")


class Color(Enum):
    RED = "red"


class Text(str, Enum):
    A = "a"


class Level(IntEnum):
    HIGH = 3


@dataclass
class Point:
    x: int
    when: date
    _hidden: str = "no"


@dataclass(slots=True)
class Slotted:
    score: float


@dataclass
class Outer:
    inner: Slotted
    more: list


class Bounds(Enum):
    OPEN = (0.5, INF)


class Pair(NamedTuple):
    a: int
    b: str


class Ratio(float):
    pass


# ── dumps: text form ────────────────────────────────────────────────────────


def test_output_is_compact_str() -> None:
    out = json_fast.dumps({"a": [1, 2.5, True, None], "b": {}, "c": (1, 2)})
    assert type(out) is str
    assert out == '{"a":[1,2.5,true,null],"b":{},"c":[1,2]}'


def test_non_ascii_is_written_as_is() -> None:
    assert json_fast.dumps({"é": "日本 🎉"}) == '{"é":"日本 🎉"}'


def test_control_characters_and_quotes_are_escaped() -> None:
    assert json_fast.dumps('"\\\n\t\x01') == '"\\"\\\\\\n\\t\\u0001"'


def test_ensure_ascii_and_separators_have_no_effect() -> None:
    out = json_fast.dumps({"k": ["é", 1]}, ensure_ascii=True, separators=(" , ", " : "))
    assert out == '{"k":["é",1]}'


@pytest.mark.parametrize("indent", [2, 4, True])
def test_any_truthy_indent_is_two_spaces(indent: object) -> None:
    out = json_fast.dumps({"a": [1, "é"], "b": [], "c": {}}, indent=indent)
    assert out == '{\n  "a": [\n    1,\n    "é"\n  ],\n  "b": [],\n  "c": {}\n}'


def test_zero_indent_is_compact() -> None:
    assert json_fast.dumps({"a": [1]}, indent=0) == '{"a":[1]}'


def test_sort_keys_orders_every_level_by_key_text() -> None:
    assert json_fast.dumps({"b": 1, "a": {"d": 1, "c": 2}}, sort_keys=True) == '{"a":{"c":2,"d":1},"b":1}'
    assert json_fast.dumps({2: 0, 10: 0, "1": 0}, sort_keys=True) == '{"1":0,"10":0,"2":0}'


def test_big_integers_are_written_and_read_exactly() -> None:
    assert json_fast.dumps(2**70) == "1180591620717411303424"
    assert json_fast.loads("1180591620717411303424") == 2**70


# ── dumps: types with a form of their own ───────────────────────────────────


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (datetime(2026, 1, 2, 3, 4, 5), '"2026-01-02T03:04:05"'),
        (datetime(2026, 1, 2, 3, 4, 5, 60), '"2026-01-02T03:04:05.000060"'),
        (datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc), '"2026-01-02T03:04:05+00:00"'),
        (
            datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone(timedelta(hours=-3, minutes=-30))),
            '"2026-01-02T03:04:05-03:30"',
        ),
        (date(2026, 1, 2), '"2026-01-02"'),
        (time(3, 4, 5), '"03:04:05"'),
        (time(3, 4, 5, 60), '"03:04:05.000060"'),
        (UID, '"12345678-1234-5678-1234-567812345678"'),
        (Color.RED, '"red"'),
        (Text.A, '"a"'),
        (Level.HIGH, "3"),
        (Point(1, date(2026, 1, 2)), '{"x":1,"when":"2026-01-02"}'),
    ],
)
def test_native_types_need_no_default_and_do_not_reach_it(value: object, text: str) -> None:
    assert json_fast.dumps(value) == text
    assert json_fast.dumps({"v": [value]}, default=lambda _: "hook") == f'{{"v":[{text}]}}'


def test_default_is_called_for_other_types_and_its_result_is_serialized() -> None:
    seen = []

    def hook(value: object) -> object:
        seen.append(value)
        return {"at": date(2026, 1, 2)}

    path = Path("/x")
    assert json_fast.dumps([path], default=hook) == '[{"at":"2026-01-02"}]'
    assert seen == [path]
    assert json_fast.dumps({"p": path}, default=str) == '{"p":"/x"}'


def test_a_namedtuple_is_an_array_and_a_float_subclass_a_number() -> None:
    value = {"p": Pair(1, "b"), "r": Ratio(0.5)}
    assert json_fast.dumps(value, default=lambda _: "hook") == '{"p":[1,"b"],"r":0.5}'
    # The copying pass writes them the same way.
    assert json_fast.dumps({**value, UID: 0}, default=lambda _: "hook") == f'{{"p":[1,"b"],"r":0.5,"{UID}":0}}'


def test_float_exponents_as_text() -> None:
    assert json_fast.dumps([1e-07, 1e16]) == "[1e-07,1e+16]"


# ids: a 5001-digit integer has no text to make an id from.
@pytest.mark.parametrize(
    "value",
    [object(), {1, 2}, b"x", Point, time(1, tzinfo=timezone.utc), 10**5000, {10**5000: 1}],
    ids=["object", "set", "bytes", "class", "aware-time", "huge-int", "huge-int-key"],
)
def test_an_unsupported_value_raises_type_error(value: object) -> None:
    with pytest.raises(TypeError):
        json_fast.dumps(value)
    with pytest.raises(TypeError):
        json_fast.dumps({"v": value})


def test_nesting_beyond_the_recursion_limit_raises_type_error() -> None:
    deep: list = []
    for _ in range(200_000):
        deep = [deep]
    with pytest.raises(TypeError):
        json_fast.dumps(deep)


def test_a_circular_reference_raises_type_error() -> None:
    loop: list = []
    loop.append(loop)
    with pytest.raises(TypeError):
        json_fast.dumps(loop)


@pytest.mark.parametrize("value", [{"v": "\ud800"}, {"\ud800": 1}], ids=["value", "key"])
def test_a_lone_surrogate_raises_type_error(value: object) -> None:
    with pytest.raises(TypeError):
        json_fast.dumps(value)


# ── dumps: NaN and the infinities ───────────────────────────────────────────


@pytest.mark.parametrize("value", [NAN, INF, -INF])
def test_non_finite_floats_are_null(value: float) -> None:
    assert json_fast.dumps(value) == "null"
    assert json_fast.dumps({"a": [1.5, (value,)], "b": {"c": value}}) == '{"a":[1.5,[null]],"b":{"c":null}}'


def test_a_non_finite_float_leaves_the_rest_of_the_payload_unchanged() -> None:
    payload = {"n": NAN, 7: UID, "p": Path("/x"), "e": Color.RED, "é": True}
    assert json_fast.dumps(payload, default=str) == f'{{"n":null,"7":"{UID}","p":"/x","e":"red","é":true}}'


def test_a_non_finite_float_from_default_is_null() -> None:
    assert json_fast.dumps([Path("/x")], default=lambda _: NAN) == "[null]"


def test_a_non_finite_float_inside_a_native_type_is_null() -> None:
    assert json_fast.dumps(Outer(Slotted(NAN), [INF])) == '{"inner":{"score":null},"more":[null]}'
    assert json_fast.dumps({"e": Bounds.OPEN}) == '{"e":[0.5,null]}'


def test_sort_keys_with_nan_and_mixed_key_types() -> None:
    payload = {"b": NAN, 2: 0, None: 0, True: 0, date(2026, 1, 2): 0, 10: 0}
    out = json_fast.dumps(payload, sort_keys=True)
    assert out == '{"10":0,"2":0,"2026-01-02":0,"b":null,"null":0,"true":0}'


# ── dumps: keys ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("key", "text"),
    [
        ("k", "k"),
        (1, "1"),
        (1.5, "1.5"),
        (NAN, "null"),
        (True, "true"),
        (False, "false"),
        (None, "null"),
        (datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc), "2026-01-02T03:04:05+00:00"),
        (date(2026, 1, 2), "2026-01-02"),
        (time(3, 4, 5), "03:04:05"),
        (UID, str(UID)),
        (Color.RED, "red"),
        (Text.A, "a"),
        (Level.HIGH, "3"),
    ],
)
def test_supported_keys(key: object, text: str) -> None:
    assert json_fast.dumps({key: 1}) == f'{{"{text}":1}}'
    # Beside a key only the copying pass takes, the text is the same.
    assert json_fast.dumps({key: 1, date(1999, 1, 1): 2}) == f'{{"{text}":1,"1999-01-01":2}}'


@pytest.mark.parametrize("key", [(1, 2), b"k", frozenset()])
def test_an_unsupported_key_raises_type_error(key: object) -> None:
    with pytest.raises(TypeError):
        json_fast.dumps({key: 1}, default=str)


# ── loads ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("wrap", [bytes, bytearray, memoryview, lambda raw: raw.decode()])
def test_loads_takes_str_and_bytes(wrap) -> None:
    assert json_fast.loads(wrap('{"é":[1,2.5,null]}'.encode())) == {"é": [1, 2.5, None]}


@pytest.mark.parametrize(
    "data",
    [
        "NaN",
        '{"a":[Infinity]}',
        "-Infinity",
        "",
        "{",
        "[1,]",
        "{} x",
        b'"\xff"',
        b'\xef\xbb\xbf{}',
        '"\\ud800"',
        '"\\uDC00"',
        '"\ud800"',
        '{"\\ud800":1}',
        '"a\nb"',
        '"\x01"',
        "9" * 5000,
        "[" * 200_000,
        None,
        {"a": 1},
    ],
    ids=lambda data: repr(data)[:20],
)
def test_loads_raises_json_decode_error(data: object) -> None:
    with pytest.raises(json_fast.JSONDecodeError):
        json_fast.loads(data)  # type: ignore[arg-type]


def test_an_escaped_surrogate_pair_is_one_character() -> None:
    assert json_fast.loads('"\\ud83c\\udf89"') == "🎉"
    assert json_fast.loads('"\\\\ud800"') == "\\ud800"


def test_a_number_too_large_for_a_float_reads_as_infinity() -> None:
    assert json_fast.loads("[1e999,-1e999]") == [INF, -INF]


def test_the_error_type_is_the_standard_one() -> None:
    assert json_fast.JSONDecodeError is json.JSONDecodeError


# ── round trip and files ────────────────────────────────────────────────────


@pytest.mark.parametrize("indent", [None, 2])
def test_round_trip(indent: object) -> None:
    value = {"s": "é\n\"", "n": [0, -1, 1e-7, 1e300], "b": [True, False, None], "o": {"x": {}}}
    assert json_fast.loads(json_fast.dumps(value, indent=indent)) == value


def test_dump_and_load_use_text_files() -> None:
    fp = io.StringIO()
    json_fast.dump({"a": Path("/é")}, fp, indent=2, default=str)
    assert fp.getvalue() == '{\n  "a": "/é"\n}'
    fp.seek(0)
    assert json_fast.load(fp) == {"a": "/é"}


# ── trellion has no orjson dependency ───────────────────────────────────────


def test_trellion_neither_imports_nor_requires_orjson() -> None:
    sources = list((ROOT / "src").rglob("*.py"))
    assert len(sources) > 50, f"found only {len(sources)} files under src/"
    statement = re.compile(r"^\s*(import|from)\s+orjson\b", re.M)
    importers = [str(p.relative_to(ROOT)) for p in sources if statement.search(p.read_text(encoding="utf-8"))]
    assert importers == []
    assert "orjson" not in (ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
