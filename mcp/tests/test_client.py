"""The HTTP client: retries, auth-header resolution, and the request helpers.

The retry policy is the load-bearing part — the shared Fly machine errors
briefly under checkpoint ingest, and a tool that gave up on the first 503 would
make the whole surface look flaky.
"""

from __future__ import annotations

import httpx
import pytest
from conftest import Reply
from pydantic import BaseModel

from chuk_train_mcp import auth
from chuk_train_mcp.client import ControlPlaneClient, ControlPlaneError
from chuk_train_mcp.constants import DEFAULT_CP_URL, ENV_API_TOKEN, ENV_CP_URL

# Nothing listens here, so a connection fails immediately and deterministically.
REFUSED_URL = "http://127.0.0.1:1"


class Model(BaseModel):
    value: int


# -- construction ----------------------------------------------------------


def test_explicit_arguments_win_over_the_environment(monkeypatch) -> None:
    monkeypatch.setenv(ENV_CP_URL, "http://from-env:9")
    monkeypatch.setenv(ENV_API_TOKEN, "env-token")
    client = ControlPlaneClient(base_url="http://explicit:8", api_token="explicit-token")
    assert client._base_url == "http://explicit:8"
    assert client._api_token == "explicit-token"


def test_the_environment_is_the_fallback_and_the_default_url_the_last_resort(monkeypatch) -> None:
    monkeypatch.setenv(ENV_CP_URL, "http://from-env:9/")
    monkeypatch.setenv(ENV_API_TOKEN, "env-token")
    from_env = ControlPlaneClient()
    assert from_env._base_url == "http://from-env:9", "a trailing slash is trimmed"
    assert from_env._api_token == "env-token"

    monkeypatch.delenv(ENV_CP_URL)
    monkeypatch.delenv(ENV_API_TOKEN)
    bare = ControlPlaneClient()
    assert bare._base_url == DEFAULT_CP_URL
    assert bare._api_token == ""


def test_the_http_client_is_created_once_and_reused() -> None:
    client = ControlPlaneClient(base_url="http://unused:9", api_token="t")
    assert client._http() is client._http()


# -- auth headers ----------------------------------------------------------


async def test_stdio_calls_present_the_processs_own_token(cp, client) -> None:
    cp.on("GET", "/api/fleet", [])
    await client.get_raw("/api/fleet")
    assert cp.last.headers["authorization"] == "Bearer ck_test-token"


async def test_a_tokenless_client_sends_no_authorization_header(cp) -> None:
    # It must reach the control plane anonymously and be 401'd there, rather
    # than silently borrowing a credential.
    cp.on("GET", "/api/fleet", [])
    await ControlPlaneClient(base_url=cp.url, api_token="").get_raw("/api/fleet")
    assert "authorization" not in cp.last.headers


async def test_over_http_the_callers_own_bearer_is_forwarded(cp, client, monkeypatch) -> None:
    # The zero-credential proxy contract: served over HTTP, the ambient
    # request's token is used and the process's own token is ignored.
    monkeypatch.setattr(auth, "_ambient_scope", lambda: {"headers": [(b"authorization", b"Bearer caller-key")]})
    cp.on("GET", "/api/fleet", [])
    await client.get_raw("/api/fleet")
    assert cp.last.headers["authorization"] == "Bearer caller-key"


async def test_an_anonymous_http_caller_is_not_given_our_token(cp, client, monkeypatch) -> None:
    monkeypatch.setattr(auth, "_ambient_scope", lambda: {"headers": []})
    cp.on("GET", "/api/fleet", [])
    await client.get_raw("/api/fleet")
    assert "authorization" not in cp.last.headers, "a tokenless call must 401 at the CP"


# -- retries ---------------------------------------------------------------


async def test_a_transient_5xx_is_retried_until_it_succeeds(cp, client, monkeypatch) -> None:
    # The shared Fly machine 5xxs briefly under checkpoint ingest; a tool that
    # surfaced the first 503 would make the whole surface look flaky.
    monkeypatch.setattr("chuk_train_mcp.client._RETRY_BACKOFF_S", 0.0)
    cp.sequence(
        "GET",
        "/api/fleet",
        [Reply(503, {"error": "unavailable"}), Reply(502, {"error": "bad gateway"}), Reply(200, [{"ok": True}])],
    )
    assert await client.get_raw("/api/fleet") == [{"ok": True}]
    assert len(cp.requests) == 3, "two failures, then the success"


async def test_a_4xx_is_not_retried(cp, client, monkeypatch) -> None:
    monkeypatch.setattr("chuk_train_mcp.client._RETRY_BACKOFF_S", 0.0)
    cp.fail("GET", "/api/runs", 404, "no such run")

    with pytest.raises(ControlPlaneError) as caught:
        await client.get_raw("/api/runs")
    assert caught.value.code == "http_404"
    assert "no such run" in caught.value.detail
    assert len(cp.requests) == 1, "retrying a client error cannot help"


async def test_a_persistent_5xx_gives_up_after_the_retry_budget(cp, client, monkeypatch) -> None:
    monkeypatch.setattr("chuk_train_mcp.client._RETRY_BACKOFF_S", 0.0)
    cp.fail("GET", "/api/fleet", 503, "unavailable")

    with pytest.raises(ControlPlaneError) as caught:
        await client.get_raw("/api/fleet")
    assert caught.value.code == "http_503"
    assert len(cp.requests) == 4, "the full attempt budget"


async def test_a_5xx_on_a_POST_is_NOT_retried(cp, client, monkeypatch) -> None:
    """A 5xx on a non-idempotent write means the outcome is UNKNOWN, not that
    nothing happened -- the control plane may have committed and then failed.

    Regression for 2026-07-25: one submit_run returned http_500 to the caller and
    created FOUR runs. Every retry re-POSTed, the CP created a run each time, and
    three of them were picked up by a worker and executed. The retry budget is 4,
    which is exactly how many appeared.
    """
    monkeypatch.setattr("chuk_train_mcp.client._RETRY_BACKOFF_S", 0.0)
    cp.fail("POST", "/api/runs", 500, "internal error")

    with pytest.raises(ControlPlaneError) as caught:
        await client.post_raw("/api/runs", Model(value=1))
    assert caught.value.code == "http_500"
    assert len(cp.requests) == 1, "a write must never be repeated on an unknown outcome"


async def test_a_5xx_on_a_DELETE_is_still_retried(cp, client, monkeypatch) -> None:
    # DELETE is idempotent in this API -- cancelling a cancelled run is a no-op --
    # so transient 5xxs there are still worth riding out.
    monkeypatch.setattr("chuk_train_mcp.client._RETRY_BACKOFF_S", 0.0)
    cp.sequence("DELETE", "/api/runs/r1", [Reply(503, {"e": 1}), Reply(200, {"ok": True})])
    assert await client._request("DELETE", "/api/runs/r1") == {"ok": True}
    assert len(cp.requests) == 2


async def test_a_transport_failure_is_retried_then_surfaced(monkeypatch) -> None:
    monkeypatch.setattr("chuk_train_mcp.client._RETRY_BACKOFF_S", 0.0)
    client = ControlPlaneClient(base_url=REFUSED_URL, api_token="t")

    with pytest.raises(ControlPlaneError) as caught:
        await client.get_raw("/api/fleet")
    assert caught.value.code == "request_failed"


def test_the_error_message_carries_both_code_and_detail() -> None:
    error = ControlPlaneError("http_500", "boom")
    assert str(error) == "http_500: boom"


# -- the request helpers ---------------------------------------------------


async def test_each_helper_uses_its_own_verb_and_shape(cp, client) -> None:
    cp.on("GET", "/api/model", {"value": 1})
    cp.on("GET", "/api/list", [{"value": 1}, {"value": 2}])
    cp.on("POST", "/api/post", {"value": 3})
    cp.on("POST", "/api/action", {"done": True})
    cp.on("DELETE", "/api/thing", {"deleted": True})

    assert (await client.get_model("/api/model", Model)).value == 1
    assert [m.value for m in await client.get_list("/api/list", Model)] == [1, 2]

    posted = await client.post_model("/api/post", Model(value=3), Model)
    assert posted.value == 3
    assert cp.last.body == {"value": 3}

    assert await client.post_raw("/api/post", Model(value=3)) == {"value": 3}
    assert await client.post_params("/api/action", {"force": True}) == {"done": True}
    assert cp.last.param("force") == "true"
    assert await client.delete_params("/api/thing", {"scope": "global"}) == {"deleted": True}
    assert cp.last.param("scope") == "global"


async def test_the_configured_timeout_is_applied(client) -> None:
    from chuk_train_mcp.constants import HTTP_TIMEOUT_S

    assert client._http().timeout == httpx.Timeout(HTTP_TIMEOUT_S)
