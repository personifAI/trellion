# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 PersonifAI LLC

"""Strict, compact JSON on the standard library, used like ``json``.

Usage::

    from trellion import json_fast as json   # relative: from . import json_fast as json

``dumps`` returns ``str`` and guarantees:

- compact UTF-8 text; ``indent`` (any truthy value) means two spaces.
  ``ensure_ascii`` and ``separators`` are accepted and have no effect.
- ``datetime``, ``date``, ``time`` (without tzinfo), ``UUID``, ``Enum`` and
  dataclass instances are written without a ``default`` hook: ISO 8601 text,
  the UUID text, the enum's value, an object of the fields whose name has no
  leading underscore. ``default`` is called for every other type.
- NaN and the infinities are written as ``null``.
- keys may be ``str``, ``int``, ``float``, ``bool``, ``None``, ``datetime``,
  ``date``, ``time``, ``UUID`` or ``Enum``; ``sort_keys`` orders their text.
- what cannot be written raises ``TypeError``: an unsupported type or key, a
  circular reference, nesting beyond the interpreter's recursion limit, an
  integer beyond the limit below, a string holding a lone surrogate.

``loads`` takes ``str``, ``bytes``, ``bytearray`` or ``memoryview`` and raises
``JSONDecodeError`` for anything that is not valid JSON in valid UTF-8,
``NaN``, ``Infinity`` and lone surrogates included.

Integers beyond 64 bits are written and read exactly, up to Python's
4300-digit limit on integer text. A number too large for a float reads as
infinity.
"""

from __future__ import annotations

import json as _json
import math
from collections.abc import Callable
from dataclasses import fields, is_dataclass
from datetime import date, datetime, time
from enum import Enum
from json import JSONDecodeError
from typing import IO, Any
from uuid import UUID


def _native(obj: Any) -> Any:
    """What *obj* is written as, or NotImplemented if its type has no form here.

    Dates and UUIDs match by exact type: a subclass goes to ``default``.
    """
    kind = type(obj)
    if kind is datetime or kind is date or (kind is time and obj.tzinfo is None):
        return obj.isoformat()
    if kind is UUID:
        return str(obj)
    if isinstance(obj, Enum):
        return obj.value
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: getattr(obj, f.name) for f in fields(obj) if not f.name.startswith("_")}
    return NotImplemented


def _key(key: Any) -> str:
    """The text of a dict key."""
    if isinstance(key, str):
        return key
    if key is None:
        return "null"
    if isinstance(key, bool):
        return "true" if key else "false"
    if isinstance(key, int):
        return int.__repr__(key)
    if isinstance(key, float):
        return float.__repr__(key) if math.isfinite(key) else "null"
    if isinstance(key, Enum):
        return _key(key.value)
    text = _native(key)
    if isinstance(text, str):
        return text
    raise TypeError(f"Dict key type is not JSON serializable: {type(key).__name__}")


def _plain(obj: Any, convert: Callable[[Any], Any]) -> Any:
    """Copy *obj* into str-keyed dicts, lists and finite scalars."""
    if obj is None or isinstance(obj, (str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {_key(k): _plain(v, convert) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v, convert) for v in obj]
    return _plain(convert(obj), convert)


def dumps(
    obj: Any,
    *,
    default: Callable[[Any], Any] | None = None,
    indent: Any = None,
    sort_keys: bool = False,
    ensure_ascii: bool = True,
    separators: tuple[str, str] | None = None,
) -> str:
    """Serialize *obj* to a JSON string."""

    def convert(value: Any) -> Any:
        plain = _native(value)
        if plain is not NotImplemented:
            return plain
        if default is not None:
            return default(value)
        raise TypeError(f"Type is not JSON serializable: {type(value).__name__}")

    def encode(value: Any) -> str:
        return _json.dumps(
            value,
            default=convert,
            ensure_ascii=False,
            allow_nan=False,
            indent=2 if indent else None,
            separators=(",", ": ") if indent else (",", ":"),
            sort_keys=sort_keys,
        )

    try:
        # The encoder takes most payloads as they are. It refuses NaN and the
        # wider key types, and sorts keys before they are text: only those
        # payloads pay for a copy.
        if sort_keys:
            text = encode(_plain(obj, convert))
        else:
            try:
                text = encode(obj)
            except (TypeError, ValueError):
                text = encode(_plain(obj, convert))
    except RecursionError as exc:
        raise TypeError("Circular reference or nesting too deep for JSON") from exc
    except ValueError as exc:
        raise TypeError(str(exc)) from exc
    if not text.isascii():
        try:
            text.encode()
        except UnicodeEncodeError as exc:
            raise TypeError("str is not valid UTF-8: surrogates not allowed") from exc
    return text


def _refuse_constant(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")


_DECODER = _json.JSONDecoder(parse_constant=_refuse_constant)


def loads(data: str | bytes | bytearray | memoryview) -> Any:
    """Deserialize a JSON string or UTF-8 bytes."""
    if isinstance(data, str):
        text = data
    elif isinstance(data, (bytes, bytearray, memoryview)):
        try:
            text = str(data, "utf-8")
        except UnicodeDecodeError as exc:
            raise JSONDecodeError(f"Input is not valid UTF-8 ({exc.reason})", "", 0) from exc
    else:
        raise JSONDecodeError(f"Input must be str or bytes, not {type(data).__name__}", "", 0)
    try:
        if not text.isascii():
            text.encode()  # refuses a surrogate in the text itself
        value = _DECODER.decode(text)
        if "\\ud" in text or "\\uD" in text:
            # An escaped surrogate must be half of a pair; the decoder joins
            # pairs, so one that is left over does not encode.
            _json.dumps(value, ensure_ascii=False).encode()
        return value
    except JSONDecodeError:
        raise
    except (ValueError, RecursionError) as exc:
        raise JSONDecodeError(str(exc), text, 0) from exc


# ---------------------------------------------------------------------------
# File I/O helpers (thin wrappers so callers can use json.dump / json.load)
# ---------------------------------------------------------------------------

def dump(obj: Any, fp: IO[str], **kw: Any) -> None:
    """Serialize *obj* as JSON and write to *fp* (text-mode file)."""
    fp.write(dumps(obj, **kw))


def load(fp: IO[str], **kw: Any) -> Any:
    """Deserialize JSON from *fp* (text-mode file)."""
    return loads(fp.read())
