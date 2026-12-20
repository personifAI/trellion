# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 PersonifAI LLC

"""Asks a decision endpoint (SystemOne wire format) the spec's questions about a page.

Configuration is by environment variable; with ``TRELLION_DECISION_URL`` unset
the feature is inert (:meth:`DecisionClient.from_env` returns None).

=================================  =========================================
``TRELLION_DECISION_URL``          The endpoint. A bare host URL gets
                                   ``/v1/systemone`` appended.
``TRELLION_DECISION_MODEL``        Model name sent in the request (omitted
                                   when unset).
``TRELLION_DECISION_API_KEY``      Optional bearer token. Never logged.
``TRELLION_DECISION_API_KEY_FILE`` A file holding the bearer token (it wins
                                   over ``TRELLION_DECISION_API_KEY``). An
                                   unreadable or empty file leaves the feature
                                   off, with a warning.
``TRELLION_DECISION_TIMEOUT_S``    Per-request timeout, 1-120 (default 20).
``TRELLION_DECISION_MAX_CHARS``    Page text sent, truncated to this many
                                   characters, 200-50000 (default 4000).
``TRELLION_DECISION_ENDPOINT_LOCAL``  The operator's statement that the endpoint
                                   runs on their own hardware and makes no
                                   outside calls (``true``/``1``/``yes``/``on``;
                                   default false). Only then are documents with
                                   a restricted audience sent too.
=================================  =========================================

The page's title, source name, headers and text are sent to the configured
endpoint, so it must be a service you run yourself.
A request is tried twice at most (one retry, on a timeout, a connection
error, a 429 or a 5xx). A 429 or 503 that carries ``Retry-After`` (in seconds)
is the endpoint asking to wait, for example while it loads its model or while
another tenant holds its GPU: it is not retried at once, and
:class:`DecisionUnavailable` carries the wait and the endpoint's short reason
word. The URL's query string, the key and the page text are never written to
the log.
"""

from __future__ import annotations

import ipaddress
import os
import re
from typing import Any, Mapping, Optional
from urllib.parse import urlsplit

import httpx
import structlog

from trellion.live import systemone
from trellion.live.knowledge_spec import KnowledgeSpec

log = structlog.get_logger(__name__)

URL_ENV = "TRELLION_DECISION_URL"
MODEL_ENV = "TRELLION_DECISION_MODEL"
KEY_ENV = "TRELLION_DECISION_API_KEY"
KEY_FILE_ENV = "TRELLION_DECISION_API_KEY_FILE"
TIMEOUT_ENV = "TRELLION_DECISION_TIMEOUT_S"
MAX_CHARS_ENV = "TRELLION_DECISION_MAX_CHARS"
LOCAL_ENV = "TRELLION_DECISION_ENDPOINT_LOCAL"

DEFAULT_PATH = "/v1/systemone"
DEFAULT_TIMEOUT_S = 20.0
DEFAULT_MAX_CHARS = 4000
_RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
#: Statuses whose ``Retry-After`` is honoured as "ask again later".
_WAIT_STATUS = frozenset({429, 503})
#: Bounds on an honoured ``Retry-After``, in seconds.
WAIT_MIN_S = 1.0
WAIT_MAX_S = 3600.0
#: A reason word from the endpoint's body is kept only in this shape (it is
#: the endpoint's own status word, such as ``loading`` or ``held``, never text).
_REASON_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")


class DecisionError(RuntimeError):
    """The endpoint could not give an answer. The message carries no secret."""


class DecisionUnavailable(DecisionError):
    """The endpoint asked to be asked again later (``Retry-After``).

    ``retry_after_s`` is bounded to 1 to 3600 seconds; ``reason`` is the
    endpoint's own short status word, or ``""``.
    """

    def __init__(self, message: str, retry_after_s: float, reason: str = "") -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s
        self.reason = reason


def retry_after_seconds(raw: Optional[str]) -> Optional[float]:
    """A ``Retry-After`` value in whole seconds, bounded, or None.

    Only the delta-seconds form is read; an HTTP date, a negative or a
    non-numeric value is None (the response is then an ordinary error).
    """
    value = (raw or "").strip()
    if not re.fullmatch(r"[0-9]{1,9}", value):
        return None
    return min(max(float(int(value)), WAIT_MIN_S), WAIT_MAX_S)


def _reason_word(resp: httpx.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        return ""
    word = body.get("error") if isinstance(body, dict) else None
    return word if isinstance(word, str) and _REASON_RE.match(word) else ""


def _env_number(name: str, default: float, lo: float, hi: float) -> float:
    raw = os.environ.get(name)
    try:
        value = float(raw) if raw not in (None, "") else default
    except ValueError:
        value = default
    return min(max(value, lo), hi)


def endpoint_url(raw: str) -> str:
    """``raw`` with ``/v1/systemone`` appended when it names only a host."""
    parts = urlsplit(raw.strip())
    if parts.path in ("", "/"):
        return raw.strip().rstrip("/") + DEFAULT_PATH
    return raw.strip()


def non_private_host(url: str) -> Optional[str]:
    """The host name of ``url`` when it is neither loopback nor a private-range
    address (a name that is not an IP literal cannot be judged, so it counts),
    else None. Host only: never the path, query, credentials or port."""
    host = urlsplit(url).hostname or ""
    if not host or host == "localhost":
        return None
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return host
    return None if (ip.is_loopback or ip.is_private or ip.is_link_local) else host


def _truthy(raw: Optional[str]) -> bool:
    return (raw or "").strip().lower() in ("1", "true", "yes", "on")


def endpoint_local(url: str, declared: bool) -> tuple[bool, str]:
    """Whether the endpoint may receive documents of every audience, and why.

    Conservative: there is no guessing from the URL. The operator must declare
    the endpoint local (``TRELLION_DECISION_ENDPOINT_LOCAL``); a declaration is
    still refused when the URL is an IP literal that is neither loopback, a
    private range, link-local nor a tailnet (CGNAT) address, because that
    contradicts it. A host name cannot be judged, so for a name (a service name
    on a private mesh) the declaration stands. The reason carries no host.
    """
    if not declared:
        return False, "not declared local"
    host = urlsplit(url).hostname or ""
    if not host:
        return False, "declared local but the URL has no host"
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return True, "declared local (host name)"
    if ip.is_loopback or ip.is_private or ip.is_link_local or _is_tailnet(ip):
        return True, "declared local (private address)"
    return False, "declared local but the address is public"


def _is_tailnet(ip: "ipaddress.IPv4Address | ipaddress.IPv6Address") -> bool:
    """The carrier-grade-NAT range tailnets use (first ten bits 0b0110010001)."""
    return ip.version == 4 and (int(ip) >> 22) == 0x191


def _kind(source_uri: Optional[str]) -> str:
    """A short kind for a source: its file extension, else its URI scheme."""
    if not source_uri:
        return "unknown"
    tail = source_uri.rsplit("/", 1)[-1]
    if "." in tail:
        ext = tail.rsplit(".", 1)[-1].lower()
        if 0 < len(ext) <= 8 and ext.isalnum():
            return ext
    scheme = urlsplit(source_uri).scheme
    return scheme.lower() if scheme else "unknown"


def build_state(page: Mapping[str, Any], max_chars: int) -> dict[str, Any]:
    """The ``state`` sent for a page: metadata plus truncated text."""
    meta = page.get("meta") or {}
    if not isinstance(meta, Mapping):
        meta = {}
    text = page.get("text") or ""
    headers = meta.get("headers")
    return {
        "title": page.get("title") or "",
        "source": page.get("source_uri") or "",
        "kind": _kind(page.get("source_uri")),
        "headers": [str(h) for h in headers][:20] if isinstance(headers, list) else [],
        "char_count": meta.get("char_count") if isinstance(meta.get("char_count"), int) else len(text),
        "has_table": bool(meta.get("has_table")),
        "has_figure": bool(meta.get("has_figure")),
        "text": text[:max_chars],
        "text_truncated": len(text) > max_chars,
    }


class DecisionClient:
    def __init__(
        self,
        url: str,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_chars: int = DEFAULT_MAX_CHARS,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        declared_local: bool = False,
    ) -> None:
        self.url = endpoint_url(url)
        #: True only when the operator declared the endpoint local and the URL
        #: does not contradict it. Decides whether restricted-audience
        #: documents are sent. ``local_reason`` says why, without a host.
        self.local, self.local_reason = endpoint_local(self.url, declared_local)
        self.model = model or None
        self._api_key = api_key or None
        self.timeout_s = timeout_s
        self.max_chars = max_chars
        self._transport = transport
        self._http: Optional[httpx.AsyncClient] = None

    @classmethod
    def from_env(cls) -> Optional["DecisionClient"]:
        """A client from the environment, or None when no endpoint is configured."""
        url = (os.environ.get(URL_ENV) or "").strip()
        if not url:
            return None
        api_key = (os.environ.get(KEY_ENV) or "").strip() or None
        key_file = (os.environ.get(KEY_FILE_ENV) or "").strip()
        if key_file:
            try:
                with open(key_file, encoding="utf-8") as fh:
                    api_key = fh.read().strip() or None
            except (OSError, UnicodeDecodeError) as exc:
                api_key = None
                problem = type(exc).__name__
            else:
                problem = "" if api_key else "empty"
            if problem:
                # Off rather than unauthenticated: a request without the key
                # would only be refused. The file's contents are never logged.
                log.warning("decision_client.key_file_unusable", env=KEY_FILE_ENV, problem=problem)
                return None
        return cls(
            url,
            model=(os.environ.get(MODEL_ENV) or "").strip() or None,
            api_key=api_key,
            timeout_s=_env_number(TIMEOUT_ENV, DEFAULT_TIMEOUT_S, 1.0, 120.0),
            max_chars=int(_env_number(MAX_CHARS_ENV, DEFAULT_MAX_CHARS, 200, 50000)),
            declared_local=_truthy(os.environ.get(LOCAL_ENV)),
        )

    def build_request(self, spec: KnowledgeSpec, page: Mapping[str, Any]) -> dict[str, Any]:
        return systemone.build_request(
            self.model, build_state(page, self.max_chars), spec.wire_questions()
        )

    def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            headers = {"Content-Type": "application/json"}
            if self._api_key:
                # The decision endpoint's own key, set by the operator for that
                # service: not a gateway credential, so not the gateway door's.
                headers["Authorization"] = "Bearer " + self._api_key
            self._http = httpx.AsyncClient(
                timeout=self.timeout_s, headers=headers, transport=self._transport
            )
        return self._http

    async def aclose(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    async def ask(self, spec: KnowledgeSpec, page: Mapping[str, Any]) -> dict[str, Any]:
        """The ``answers`` object for ``page``. Raises :class:`DecisionError`."""
        body = self.build_request(spec, page)
        host = urlsplit(self.url).netloc.rsplit("@", 1)[-1]
        last = "no attempt"
        for attempt in (1, 2):
            try:
                resp = await self._client().post(self.url, json=body)
            except httpx.TimeoutException:
                last = "timeout"
            except httpx.HTTPError as exc:
                last = f"transport error ({type(exc).__name__})"
            else:
                if resp.status_code == 200:
                    try:
                        parsed = systemone.parse_response(resp.json())
                    except ValueError:
                        parsed = None
                    if parsed is None:
                        raise DecisionError("endpoint returned a response with no answers object")
                    return parsed
                last = f"HTTP {resp.status_code}"
                wait = (
                    retry_after_seconds(resp.headers.get("Retry-After"))
                    if resp.status_code in _WAIT_STATUS else None
                )
                if wait is not None:
                    # The endpoint said when to come back: asking again now
                    # would only be refused again.
                    reason = _reason_word(resp)
                    log.debug("decision_client.asked_to_wait", host=host, status=resp.status_code,
                              retry_after_s=wait, reason=reason)
                    raise DecisionUnavailable(f"decision endpoint asked to wait: {last}", wait, reason)
                if resp.status_code not in _RETRY_STATUS:
                    break
            log.debug("decision_client.attempt_failed", host=host, attempt=attempt, reason=last)
        raise DecisionError(f"decision request failed: {last}")
