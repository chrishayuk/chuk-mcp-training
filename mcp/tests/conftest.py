"""A loopback control plane, so the MCP tools are tested against a real socket.

Same convention as the Rust side's `fakehttp.rs`: the tools run through the real
`httpx` client, over real HTTP, so what the tests assert is the request we
actually put on the wire (verb, path, query, JSON body, Authorization header)
rather than a mocked-out client call.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest

from chuk_train_mcp.client import ControlPlaneClient
from chuk_train_mcp.constants import ENV_API_TOKEN, ENV_CP_URL
from chuk_train_mcp.server import build_server

API_TOKEN = "ck_test-token"


@dataclass
class Received:
    """One request as the fake control plane saw it."""

    method: str
    path: str
    query: dict[str, list[str]]
    body: Any
    headers: dict[str, str]

    def param(self, name: str) -> str | None:
        """First value of a query parameter, or None."""
        values = self.query.get(name)
        return values[0] if values else None


@dataclass
class Reply:
    status: int = 200
    payload: Any = field(default_factory=dict)


class FakeControlPlane:
    """Scripted replies keyed by (method, path), plus a log of every request."""

    def __init__(self) -> None:
        self.replies: dict[tuple[str, str], Reply] = {}
        self.sequences: dict[tuple[str, str], list[Reply]] = {}
        self.requests: list[Received] = []
        self._server: ThreadingHTTPServer | None = None

    def _next_reply(self, key: tuple[str, str]) -> Reply:
        scripted = self.sequences.get(key)
        if scripted:
            # The final entry repeats once the sequence is exhausted.
            return scripted.pop(0) if len(scripted) > 1 else scripted[0]
        return self.replies.get(
            key, Reply(status=404, payload={"error": f"no route {key[0]} {key[1]}"})
        )

    # -- scripting ------------------------------------------------------

    def on(self, method: str, path: str, payload: Any, status: int = 200) -> None:
        self.replies[(method.upper(), path)] = Reply(status=status, payload=payload)

    def fail(self, method: str, path: str, status: int, detail: str = "nope") -> None:
        self.on(method, path, {"error": detail}, status=status)

    def sequence(self, method: str, path: str, replies: list[Reply]) -> None:
        """Script consecutive replies for one route — the last one repeats, so a
        `[503, 503, 200]` sequence models a machine that comes back."""
        self.sequences[(method.upper(), path)] = list(replies)

    # -- the log --------------------------------------------------------

    @property
    def last(self) -> Received:
        assert self.requests, "the tool made no request"
        return self.requests[-1]

    # -- lifecycle ------------------------------------------------------

    def start(self) -> str:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _handle(self) -> None:
                parsed = urlparse(self.path)
                length = int(self.headers.get("content-length") or 0)
                raw = self.rfile.read(length) if length else b""
                fake.requests.append(
                    Received(
                        method=self.command,
                        path=parsed.path,
                        query=parse_qs(parsed.query),
                        body=json.loads(raw) if raw else None,
                        headers={k.lower(): v for k, v in self.headers.items()},
                    )
                )
                reply = fake._next_reply((self.command, parsed.path))
                body = json.dumps(reply.payload).encode()
                self.send_response(reply.status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST = do_DELETE = do_PUT = _handle

            def log_message(self, *args: Any) -> None:  # keep pytest output clean
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()


@pytest.fixture(autouse=True)
def hermetic_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test may inherit the developer's real credentials.

    `client.py` calls `load_dotenv(find_dotenv(usecwd=True))` at import, which
    walks up from the working directory and finds this repo's own `.env` — so
    without this fixture a test that doesn't pass an explicit base_url would
    aim at the **production** control plane, with a real token attached.
    Clearing both vars for every test makes that impossible; the tests that
    care about env resolution set them back explicitly.
    """
    monkeypatch.delenv(ENV_CP_URL, raising=False)
    monkeypatch.delenv(ENV_API_TOKEN, raising=False)


@pytest.fixture
def cp() -> Any:
    """A running fake control plane, torn down with the test."""
    fake = FakeControlPlane()
    fake.url = fake.start()  # type: ignore[attr-defined]
    yield fake
    fake.stop()


@pytest.fixture
def client(cp: Any) -> ControlPlaneClient:
    return ControlPlaneClient(base_url=cp.url, api_token=API_TOKEN)


@pytest.fixture
def tools(client: ControlPlaneClient) -> dict[str, Any]:
    """Every registered MCP tool by name, as its raw async handler."""
    return {tool.name: tool.handler for tool in build_server(client).get_tools()}
