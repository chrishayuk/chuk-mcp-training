"""Every registered MCP tool, driven end to end against the fake control plane.

Two things are asserted throughout: the **request** the tool puts on the wire
(verb, path, query, JSON body) — that is the contract with the Rust control
plane, and the only place it is checked outside the CP's own tests — and the
**envelope** it hands back to the agent (`ok`, `data`, `count`, `message`).
"""

from __future__ import annotations

from typing import Any

import fixtures as f
import pytest

from chuk_train_mcp.constants import (
    API_ARCHIVE,
    API_ARTIFACT_URL,
    API_BUDGETS,
    API_CODE_UNITS,
    API_COLAB_CELL,
    API_FLEET,
    API_ME,
    API_PROVIDER_OFFERS,
    API_PROVISION,
    API_RUNS,
    API_RUNS_SHELL,
    API_SPEND,
    API_SWEEPS,
)

RUN_PATH = f"{API_RUNS}/{f.RUN_ID}"
WORKER_PATH = f"/api/workers/{f.WORKER_ID}"


def data(envelope: dict[str, Any]) -> Any:
    assert envelope["ok"] is True, f"tool failed: {envelope}"
    return envelope["data"]


# -- the full registration ------------------------------------------------


def test_every_documented_tool_is_registered(tools: dict[str, Any]) -> None:
    # The README/spec advertise 34 tools; a rename or a dropped registration
    # should fail here rather than at an agent's call site.
    assert len(tools) == 34
    assert "submit_run" in tools and "whoami" in tools


def test_every_tool_is_documented(tools: dict[str, Any]) -> None:
    # The docstring *is* the agent-facing description in the MCP schema.
    undocumented = [name for name, fn in tools.items() if not (fn.__doc__ or "").strip()]
    assert not undocumented


# -- identity + fleet ------------------------------------------------------


async def test_whoami_returns_the_callers_resolved_identity(cp, tools) -> None:
    cp.on("GET", API_ME, f.WHOAMI)
    assert data(await tools["whoami"]())["role"] == "write"
    assert cp.last.headers["authorization"] == "Bearer ck_test-token"


async def test_fleet_lists_workers_with_a_count(cp, tools) -> None:
    cp.on("GET", API_FLEET, [f.WORKER])
    envelope = await tools["fleet"]()
    assert envelope["count"] == 1
    assert data(envelope)[0]["id"] == f.WORKER_ID
    assert "message" not in envelope, "a non-empty list needs no hint"


async def test_fleet_surfaces_a_worker_that_is_not_starting_its_assignments(cp, tools) -> None:
    # A dead executor still heartbeats and still reports no current run, so an
    # agent reading `fleet` sees an idle worker unless this count comes through.
    cp.on("GET", API_FLEET, [{**f.WORKER, "assign_failures": 3}])
    assert data(await tools["fleet"]())[0]["assign_failures"] == 3
    # And a control plane that predates the field still parses (it defaults).
    cp.on("GET", API_FLEET, [f.WORKER])
    assert data(await tools["fleet"]())[0]["assign_failures"] == 0


async def test_an_empty_fleet_says_what_to_do_about_it(cp, tools) -> None:
    cp.on("GET", API_FLEET, [])
    envelope = await tools["fleet"]()
    assert envelope["count"] == 0
    assert "provision" in envelope["message"]


async def test_worker_telemetry_reads_the_latest_sample(cp, tools) -> None:
    cp.on("GET", f"{WORKER_PATH}/telemetry", f.WORKER_TELEMETRY)
    assert data(await tools["worker_telemetry"](worker_id=f.WORKER_ID))["worker_id"] == f.WORKER_ID


# -- runs ------------------------------------------------------------------


async def test_submit_shell_posts_the_command_and_timeout(cp, tools) -> None:
    cp.on("POST", API_RUNS_SHELL, f.SUBMIT_RUN_RESPONSE)
    assert data(await tools["submit_shell"](name="probe", command="nvidia-smi"))["run_id"] == f.RUN_ID
    assert cp.last.body == {"name": "probe", "command": "nvidia-smi", "timeout_s": 600}


async def test_list_runs_pages_by_default(cp, tools) -> None:
    cp.on("GET", API_RUNS, [f.RUN_SUMMARY])
    envelope = await tools["list_runs"]()
    assert envelope["count"] == 1
    assert cp.last.param("limit") == "50"
    assert cp.last.param("offset") == "0"
    assert cp.last.param("state") is None, "no filter unless asked for"


async def test_list_runs_forwards_every_filter(cp, tools) -> None:
    cp.on("GET", API_RUNS, [f.RUN_SUMMARY])
    await tools["list_runs"](
        limit=10, offset=20, state="running", experiment_ref=f.EXT_RUN_ID, sweep_id=f.SWEEP_ID
    )
    assert cp.last.param("state") == "running"
    assert cp.last.param("experiment_ref") == f.EXT_RUN_ID
    assert cp.last.param("sweep_id") == f.SWEEP_ID
    assert cp.last.param("offset") == "20"


async def test_an_empty_filtered_page_hints_at_the_filter_not_at_submitting(cp, tools) -> None:
    # "nothing exists" and "your filter matched nothing" are different problems
    # and the agent has to be able to tell them apart.
    cp.on("GET", API_RUNS, [])
    filtered = await tools["list_runs"](state="running")
    assert "filter" in filtered["message"]

    unfiltered = await tools["list_runs"]()
    assert "submit_shell" in unfiltered["message"]


async def test_run_status_reads_one_record(cp, tools) -> None:
    cp.on("GET", RUN_PATH, f.RUN_RECORD)
    assert data(await tools["run_status"](run_id=f.RUN_ID))["id"] == f.RUN_ID


async def test_stop_and_resume_post_to_their_own_endpoints(cp, tools) -> None:
    cp.on("POST", f"{RUN_PATH}/stop", f.RUN_RECORD)
    cp.on("POST", f"{RUN_PATH}/resume", f.RUN_RECORD)

    await tools["stop_run"](run_id=f.RUN_ID)
    assert (cp.last.method, cp.last.path) == ("POST", f"{RUN_PATH}/stop")
    await tools["resume_run"](run_id=f.RUN_ID)
    assert (cp.last.method, cp.last.path) == ("POST", f"{RUN_PATH}/resume")


async def test_tail_logs_asks_for_a_bounded_number_of_lines(cp, tools) -> None:
    cp.on("GET", f"{RUN_PATH}/logs", f.LOGS)
    assert data(await tools["tail_logs"](run_id=f.RUN_ID))["lines"] == ["step 1", "step 2"]
    assert cp.last.param("lines") == "100"
    await tools["tail_logs"](run_id=f.RUN_ID, lines=5)
    assert cp.last.param("lines") == "5"


async def test_run_events_lists_the_provenance_record(cp, tools) -> None:
    cp.on("GET", f"{RUN_PATH}/events", [f.RUN_EVENT])
    assert data(await tools["run_events"](run_id=f.RUN_ID))[0]["event"] == "running"

    cp.on("GET", f"{RUN_PATH}/events", [])
    assert "run_id" in (await tools["run_events"](run_id=f.RUN_ID))["message"]


# -- code units, train runs, sweeps ---------------------------------------


async def test_build_code_unit_forwards_repo_commit_name_and_subdirectory(cp, tools) -> None:
    cp.on("POST", API_CODE_UNITS, f.CODE_UNIT)
    await tools["build_code_unit"](
        repo="https://github.com/org/monorepo", commit="d045561", name="unit", path="examples/x"
    )
    assert cp.last.body == {
        "repo": "https://github.com/org/monorepo",
        "commit": "d045561",
        "name": "unit",
        "path": "examples/x",
    }


async def test_submit_run_assembles_the_train_spec_from_flat_arguments(cp, tools) -> None:
    cp.on("POST", API_RUNS, f.SUBMIT_RUN_RESPONSE)
    await tools["submit_run"](
        name="e1",
        code_name="stub-trainer",
        code_sha="abc123",
        config="configs/stub.json",
        overrides={"lr": 0.001},
        seed=81,
        arch="gpt-nano",
        experiment_ref=f.EXT_RUN_ID,
    )
    body = cp.last.body
    assert body["name"] == "e1"
    assert body["experiment_ref"] == f.EXT_RUN_ID
    assert body["confirm_cost"] is False, "cost confirmation is never implicit"
    spec = body["spec"]
    assert spec["code"] == {"name": "stub-trainer", "sha": "abc123"}
    assert spec["entrypoint"] == "train"
    assert spec["config"] == "configs/stub.json"
    assert spec["overrides"] == {"lr": 0.001}
    assert spec["seed"] == 81
    assert spec["timeout_s"] == 12 * 3600


async def test_submit_run_defaults_overrides_to_an_object_not_null(cp, tools) -> None:
    cp.on("POST", API_RUNS, f.SUBMIT_RUN_RESPONSE)
    await tools["submit_run"](name="e1", code_name="stub-trainer", code_sha="abc123")
    assert cp.last.body["spec"]["overrides"] == {}


async def test_a_cost_refusal_comes_back_as_a_failure_envelope_not_an_exception(cp, tools) -> None:
    # The pre-flight refusal carries the estimate the agent must read before
    # deciding to resubmit — it has to survive into the envelope.
    cp.fail("POST", API_RUNS, 400, "refused: estimated $12.50 exceeds threshold")
    envelope = await tools["submit_run"](name="e1", code_name="c", code_sha="s")
    assert envelope["ok"] is False
    assert envelope["error"] == "http_400"
    assert "12.50" in envelope["detail"]


async def test_submit_sweep_wraps_the_template_and_axes(cp, tools) -> None:
    cp.on("POST", API_SWEEPS, f.SUBMIT_SWEEP_RESPONSE)
    await tools["submit_sweep"](
        name="seeds", code_name="c", code_sha="s", axes={"seed": [80, 81, 82]}, concurrency=2
    )
    body = cp.last.body
    assert body["spec"]["axes"] == {"seed": [80, 81, 82]}
    assert body["spec"]["concurrency"] == 2
    assert body["spec"]["template"]["code"] == {"name": "c", "sha": "s"}


async def test_sweep_status_defaults_to_the_loss_key(cp, tools) -> None:
    cp.on("GET", f"{API_SWEEPS}/{f.SWEEP_ID}", f.SWEEP_STATUS)
    assert data(await tools["sweep_status"](sweep_id=f.SWEEP_ID))["sweep_id"] == f.SWEEP_ID
    assert cp.last.param("key") == "loss"
    await tools["sweep_status"](sweep_id=f.SWEEP_ID, key="grad_norm")
    assert cp.last.param("key") == "grad_norm"


async def test_submit_run_from_experiment_posts_with_an_optional_name(cp, tools) -> None:
    path = f"{API_RUNS}/from-experiment/{f.EXT_RUN_ID}"
    cp.on("POST", path, f.SUBMIT_RUN_RESPONSE)

    await tools["submit_run_from_experiment"](run_id=f.EXT_RUN_ID)
    assert cp.last.path == path
    assert cp.last.query == {}, "no name, no params"

    await tools["submit_run_from_experiment"](run_id=f.EXT_RUN_ID, name="local-name")
    assert cp.last.param("name") == "local-name"


# -- metrics, checkpoints, gates, artifacts -------------------------------


async def test_run_metrics_joins_requested_keys_with_commas(cp, tools) -> None:
    cp.on("GET", f"{RUN_PATH}/metrics", f.METRIC_SERIES)
    await tools["run_metrics"](run_id=f.RUN_ID, keys=["loss", "grad_norm"], since_step=10)
    assert cp.last.param("keys") == "loss,grad_norm"
    assert cp.last.param("since_step") == "10"
    assert cp.last.param("downsample") == "500"

    await tools["run_metrics"](run_id=f.RUN_ID)
    assert cp.last.param("keys") is None, "no key filter means every series"


async def test_list_checkpoints_explains_an_empty_result(cp, tools) -> None:
    cp.on("GET", f"{RUN_PATH}/checkpoints", [f.CHECKPOINT])
    assert data(await tools["list_checkpoints"](run_id=f.RUN_ID))[0]["step"] == 500

    cp.on("GET", f"{RUN_PATH}/checkpoints", [])
    assert "shell runs never checkpoint" in (await tools["list_checkpoints"](run_id=f.RUN_ID))["message"]


async def test_pin_checkpoint_posts_step_and_name(cp, tools) -> None:
    cp.on("POST", f"{RUN_PATH}/checkpoints/pin", {"pinned": True})
    await tools["pin_checkpoint"](run_id=f.RUN_ID, step=500, name="v11-base")
    assert cp.last.body == {"step": 500, "name": "v11-base"}


async def test_register_gate_sends_the_expression_and_action(cp, tools) -> None:
    cp.on("POST", f"{RUN_PATH}/gates", [f.GATE])
    await tools["register_gate"](
        run_id=f.RUN_ID, name="nan-loss", expr="isnan(last(loss))", action="stop_run"
    )
    assert cp.last.body == {"name": "nan-loss", "expr": "isnan(last(loss))", "action": "stop_run"}


async def test_register_gate_rejects_an_action_outside_the_vocabulary(cp, tools) -> None:
    # A typo must come back as an envelope naming the valid actions -- tools
    # never raise, and a bare enum error would not tell the agent what to fix.
    envelope = await tools["register_gate"](run_id=f.RUN_ID, name="g", expr="x", action="explode")
    assert envelope["ok"] is False
    assert envelope["error"] == "bad_action"
    assert "stop_run" in envelope["detail"] and "explode" in envelope["detail"]
    assert not cp.requests, "nothing was sent to the control plane"


async def test_check_gates_lists_verdicts_and_hints_when_none_are_set(cp, tools) -> None:
    cp.on("GET", f"{RUN_PATH}/gates", [f.GATE])
    assert data(await tools["check_gates"](run_id=f.RUN_ID))[0]["name"] == "nan-loss"

    cp.on("GET", f"{RUN_PATH}/gates", [])
    assert "register_gate" in (await tools["check_gates"](run_id=f.RUN_ID))["message"]


async def test_artifact_url_signs_a_key_for_a_bounded_ttl(cp, tools) -> None:
    cp.on("GET", API_ARTIFACT_URL, f.SIGNED_URL)
    await tools["artifact_url"](key="ckpt-hot/EXEC-1/step_500/model.bin", ttl_s=60)
    assert cp.last.param("key") == "ckpt-hot/EXEC-1/step_500/model.bin"
    assert cp.last.param("ttl_s") == "60"


# -- archive ---------------------------------------------------------------


async def test_archive_run_passes_the_force_flag(cp, tools) -> None:
    cp.on("POST", f"{RUN_PATH}/archive", {"archived": True})
    await tools["archive_run"](run_id=f.RUN_ID)
    assert cp.last.param("force") == "false"
    await tools["archive_run"](run_id=f.RUN_ID, force=True)
    assert cp.last.param("force") == "true"


async def test_archive_runs_and_status_share_the_archive_endpoint(cp, tools) -> None:
    cp.on("POST", API_ARCHIVE, {"archived": 3})
    cp.on("GET", API_ARCHIVE, {"runs": []})
    assert data(await tools["archive_runs"]())["archived"] == 3
    assert cp.last.method == "POST"
    assert data(await tools["archive_status"]()) == {"runs": []}
    assert cp.last.method == "GET"


# -- leases, provisioning, cost -------------------------------------------


async def test_provider_offers_filters_only_when_asked(cp, tools) -> None:
    cp.on("GET", API_PROVIDER_OFFERS, [f.OFFER])
    await tools["provider_offers"](provider="mock")
    assert cp.last.param("provider") == "mock"
    assert cp.last.param("gpu") is None and cp.last.param("max_price_hr") is None

    await tools["provider_offers"](provider="mock", gpu="t4", max_price_hr=0.5)
    assert cp.last.param("gpu") == "t4"
    assert cp.last.param("max_price_hr") == "0.5"

    cp.on("GET", API_PROVIDER_OFFERS, [])
    assert "relax" in (await tools["provider_offers"](provider="mock"))["message"]


async def test_provision_sends_the_lease_request(cp, tools) -> None:
    cp.on("POST", API_PROVISION, f.PROVISION_RESULT)
    result = data(await tools["provision"](provider="mock", lease_min=15, gpu="mock-t4"))
    assert result["worker_id"] == f.WORKER_ID
    assert cp.last.body["provider"] == "mock"
    assert cp.last.body["lease_min"] == 15
    assert cp.last.body["gpu"] == "mock-t4"


async def test_lease_status_extend_and_teardown_address_the_worker(cp, tools) -> None:
    cp.on("GET", f"{WORKER_PATH}/lease", f.LEASE)
    cp.on("POST", f"{WORKER_PATH}/extend", f.LEASE)
    cp.on("POST", f"{WORKER_PATH}/teardown", f.TEARDOWN_RESULT)

    assert data(await tools["lease_status"](worker_id=f.WORKER_ID))["state"] == "active"

    await tools["extend_lease"](worker_id=f.WORKER_ID, minutes=10, reason="needs one more epoch")
    assert cp.last.body == {"minutes": 10, "reason": "needs one more epoch"}

    result = data(await tools["teardown"](worker_id=f.WORKER_ID, force=True))
    assert result["destroyed"] is True
    assert cp.last.body == {"force": True}


async def test_spend_status_defaults_to_the_calendar_month(cp, tools) -> None:
    cp.on("GET", API_SPEND, f.SPEND_REPORT)
    assert data(await tools["spend_status"]())["total_spent"] == 0.25
    assert cp.last.param("period") == "month"
    await tools["spend_status"](period="all")
    assert cp.last.param("period") == "all"


async def test_budget_crud_round_trips(cp, tools) -> None:
    cp.on("POST", API_BUDGETS, f.BUDGET)
    cp.on("GET", API_BUDGETS, [f.BUDGET])
    cp.on("DELETE", API_BUDGETS, {"deleted": True})

    await tools["set_budget"](scope="provider:vast", cap=50.0)
    assert cp.last.body == {"scope": "provider:vast", "cap": 50.0, "period": "month"}

    assert data(await tools["list_budgets"]())[0]["scope"] == "global"

    await tools["delete_budget"](scope="provider:vast")
    assert cp.last.method == "DELETE"
    assert cp.last.param("scope") == "provider:vast"


async def test_uncapped_spending_is_called_out_explicitly(cp, tools) -> None:
    cp.on("GET", API_BUDGETS, [])
    assert "uncapped" in (await tools["list_budgets"]())["message"]


async def test_colab_cell_includes_the_lease_only_when_given(cp, tools) -> None:
    cp.on("GET", API_COLAB_CELL, f.COLAB_CELL)
    await tools["colab_cell"]()
    assert cp.last.param("labels") == "colab,t4"
    assert cp.last.param("lease_min") is None

    await tools["colab_cell"](lease_min=30, labels="colab,a100")
    assert cp.last.param("lease_min") == "30"
    assert cp.last.param("labels") == "colab,a100"


# -- failure handling across the surface ----------------------------------


@pytest.mark.parametrize(
    ("tool", "kwargs"),
    [
        ("whoami", {}),
        ("fleet", {}),
        ("run_status", {"run_id": f.RUN_ID}),
        ("lease_status", {"worker_id": f.WORKER_ID}),
    ],
)
async def test_a_control_plane_error_never_raises_out_of_a_tool(cp, tools, tool, kwargs) -> None:
    # Nothing is registered on the fake, so every call 404s.
    envelope = await tools[tool](**kwargs)
    assert envelope["ok"] is False
    assert envelope["error"] == "http_404"
    assert "data" not in envelope


async def test_a_response_that_does_not_match_the_mirror_is_reported_not_raised(cp, tools) -> None:
    # These models mirror chuk-train-proto by hand, so drift is the realistic
    # failure: the control plane adds a required field, or changes a type, and
    # this client is a version behind. That must reach the agent as a failure
    # envelope naming the mismatch -- never as an exception out of the tool.
    cp.on("GET", API_ME, {"role": 7})
    envelope = await tools["whoami"]()
    assert envelope["ok"] is False
    assert envelope["error"] == "unexpected_error"
    assert "role" in envelope["detail"]


async def test_a_control_plane_that_answers_with_nonsense_is_survivable(cp, tools) -> None:
    cp.on("GET", API_FLEET, {"not": "a list"})
    envelope = await tools["fleet"]()
    assert envelope["ok"] is False
    assert envelope["error"] == "unexpected_error"
