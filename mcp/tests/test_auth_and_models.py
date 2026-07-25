"""Caller identity over HTTP, and the envelope every tool returns.

`auth` is the zero-credential proxy's whole security surface: it decides which
bearer a tool call travels with. `Envelope` is the contract the agent reads.
"""

from __future__ import annotations

import pytest

from chuk_train_mcp import auth
from chuk_train_mcp.models import Envelope, GateAction, RunState


def scope(*headers: tuple[bytes, bytes]) -> dict:
    return {"headers": list(headers)}


# -- auth ------------------------------------------------------------------


def test_no_ambient_request_means_stdio(monkeypatch) -> None:
    monkeypatch.setattr(auth, "_ambient_scope", lambda: None)
    assert auth.http_request_active() is False
    assert auth.bearer_from_mcp_context() is None


def test_an_ambient_request_means_http(monkeypatch) -> None:
    monkeypatch.setattr(auth, "_ambient_scope", lambda: scope())
    assert auth.http_request_active() is True


def test_the_bearer_prefix_is_stripped(monkeypatch) -> None:
    monkeypatch.setattr(auth, "_ambient_scope", lambda: scope((b"authorization", b"Bearer ck_abc")))
    assert auth.bearer_from_mcp_context() == "ck_abc"


def test_a_raw_token_without_the_prefix_is_accepted(monkeypatch) -> None:
    monkeypatch.setattr(auth, "_ambient_scope", lambda: scope((b"authorization", b"ck_abc")))
    assert auth.bearer_from_mcp_context() == "ck_abc"


def test_the_header_name_is_matched_case_insensitively(monkeypatch) -> None:
    monkeypatch.setattr(auth, "_ambient_scope", lambda: scope((b"Authorization", b"Bearer ck_abc")))
    assert auth.bearer_from_mcp_context() == "ck_abc"


def test_other_headers_are_ignored(monkeypatch) -> None:
    monkeypatch.setattr(
        auth,
        "_ambient_scope",
        lambda: scope((b"user-agent", b"curl"), (b"x-api-key", b"nope")),
    )
    assert auth.bearer_from_mcp_context() is None


@pytest.mark.parametrize("value", [b"", b"Bearer ", b"   "])
def test_an_empty_credential_is_none_not_an_empty_string(monkeypatch, value) -> None:
    # `""` would be sent as `Authorization: Bearer `, which reads as a present
    # but malformed credential; None means "anonymous", which is the truth.
    monkeypatch.setattr(auth, "_ambient_scope", lambda: scope((b"authorization", value)))
    assert auth.bearer_from_mcp_context() is None


def test_the_ambient_scope_comes_from_chuk_mcp_servers_context() -> None:
    # Outside a request there is none — this also pins that the import path
    # chuk_mcp_server exposes hasn't moved under us.
    assert auth._ambient_scope() is None


# -- the envelope ----------------------------------------------------------


def test_success_omits_the_fields_it_has_nothing_to_say_about() -> None:
    assert Envelope.success({"id": 1}) == {"ok": True, "data": {"id": 1}}


def test_a_list_result_carries_a_count_and_an_empty_one_a_reason() -> None:
    assert Envelope.success([], count=0, message="nothing here yet") == {
        "ok": True,
        "data": [],
        "count": 0,
        "message": "nothing here yet",
    }
    assert Envelope.success([1], count=1) == {"ok": True, "data": [1], "count": 1}


def test_failure_carries_the_code_and_detail_and_never_data() -> None:
    envelope = Envelope.failure("http_404", "no such run")
    assert envelope == {"ok": False, "error": "http_404", "detail": "no such run"}
    assert "data" not in envelope


def test_a_failure_without_detail_is_still_well_formed() -> None:
    assert Envelope.failure("unexpected_error") == {"ok": False, "error": "unexpected_error"}


# -- the mirrored vocabularies --------------------------------------------


def test_the_enums_mirror_the_control_planes_wire_values() -> None:
    # These are serialized straight onto the wire, so the *values* are the
    # contract with chuk-train-proto, not the Python member names.
    assert RunState.RUNNING == "running"
    assert GateAction.STOP_RUN == "stop_run"
    assert {a.value for a in GateAction} == {"record", "stop_run"}
