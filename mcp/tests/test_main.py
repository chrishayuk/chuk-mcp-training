"""`chuk-train-mcp`'s two transports (spec §6): stdio by default, `--http` for
the hosted zero-credential proxy. The handoff into chuk_mcp_server's own event
loops is stubbed — what is pinned here is which transport the arguments select
and what it binds to."""

from __future__ import annotations

from typing import Any

import pytest

from chuk_train_mcp import server as server_module
from chuk_train_mcp.constants import DEFAULT_HTTP_HOST, DEFAULT_HTTP_PORT


class FakeServer:
    def __init__(self) -> None:
        self.stdio_calls = 0
        self.http_calls: list[dict[str, Any]] = []

    def run_stdio(self) -> None:
        self.stdio_calls += 1

    def run(self, host: str, port: int) -> None:
        self.http_calls.append({"host": host, "port": port})


@pytest.fixture
def fake_server(monkeypatch) -> FakeServer:
    fake = FakeServer()
    monkeypatch.setattr(server_module, "build_server", lambda: fake)
    return fake


def run_main(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr("sys.argv", ["chuk-train-mcp", *argv])
    server_module.main()


def test_no_arguments_serves_stdio(monkeypatch, fake_server) -> None:
    run_main(monkeypatch)
    assert fake_server.stdio_calls == 1
    assert fake_server.http_calls == [], "stdio must not open a port"


def test_http_binds_the_documented_defaults(monkeypatch, fake_server) -> None:
    run_main(monkeypatch, "--http")
    assert fake_server.http_calls == [{"host": DEFAULT_HTTP_HOST, "port": DEFAULT_HTTP_PORT}]
    assert fake_server.stdio_calls == 0


def test_host_and_port_are_overridable(monkeypatch, fake_server) -> None:
    run_main(monkeypatch, "--http", "--host", "127.0.0.1", "--port", "9999")
    assert fake_server.http_calls == [{"host": "127.0.0.1", "port": 9999}]


def test_a_non_numeric_port_is_rejected_by_the_parser(monkeypatch, fake_server) -> None:
    with pytest.raises(SystemExit):
        run_main(monkeypatch, "--http", "--port", "not-a-port")


def test_build_server_registers_the_tools_without_a_client_argument() -> None:
    # The production path: no injected client, so it builds its own from the
    # environment (blanked by the hermetic-env fixture).
    assert len(server_module.build_server().get_tools()) == 34
