"""Minimal valid control-plane payloads, matching `models.py`'s required fields.

Deliberately the *narrow* shape — only what each model requires — so a required
field added on the Rust side without a matching mirror here fails a test rather
than passing silently.
"""

from __future__ import annotations

from typing import Any

RUN_ID = "EXEC-20260725-120000-00042"
SWEEP_ID = "SWEEP-20260725-120000-00007"
WORKER_ID = "mock-abc123"
EXT_RUN_ID = "RUN-20260725-0001"
NOW = 1_785_000_000.0

HARDWARE: dict[str, Any] = {"host": "colab-t4", "os": "linux", "gpu": "Tesla T4"}

WORKER: dict[str, Any] = {
    "id": WORKER_ID,
    "labels": ["colab", "gpu"],
    "hardware": HARDWARE,
    "state": "connected",
    "joined_at": NOW,
    "last_seen": NOW,
    "heartbeat_age_s": 1.0,
}

WORKER_TELEMETRY: dict[str, Any] = {
    "worker_id": WORKER_ID,
    "sampled_at": NOW,
    "latest": {"sys/gpu/util": 91.0},
    "series": {"sys/gpu/util": [{"ts": NOW, "value": 91.0}]},
}

CODE_REF: dict[str, Any] = {"name": "stub-trainer", "sha": "abc123"}

TRAIN_SPEC: dict[str, Any] = {"code": CODE_REF, "entrypoint": "train"}

RUN_SUMMARY: dict[str, Any] = {
    "id": RUN_ID,
    "name": "e1",
    "kind": "train",
    "state": "running",
    "created_at": NOW,
    "updated_at": NOW,
}

RUN_RECORD: dict[str, Any] = {**RUN_SUMMARY, "spec": {"kind": "train", **TRAIN_SPEC}}

SUBMIT_RUN_RESPONSE: dict[str, Any] = {"run_id": RUN_ID}

LOGS: dict[str, Any] = {"run_id": RUN_ID, "lines": ["step 1", "step 2"]}

# `event` is an EventKind: the spec's §5.3 vocabulary is wider than what the
# implementation actually emits, so this uses a value both sides really have.
RUN_EVENT: dict[str, Any] = {"ts": NOW, "event": "running"}

METRIC_SERIES: dict[str, Any] = {
    "run_id": RUN_ID,
    "series": {"loss": [{"step": 1, "value": 2.5}]},
}

CHECKPOINT: dict[str, Any] = {
    "run_id": RUN_ID,
    "step": 500,
    "uri": "s3://chuk-train/ckpt-hot/EXEC-1/step_500/model.bin",
    "model_hash": "deadbeef",
    "pinned": False,
    "meta": {},
    "created_at": NOW,
}

CODE_UNIT: dict[str, Any] = {
    "code": CODE_REF,
    "manifest": {"name": "stub-trainer"},
    "uri": "s3://chuk-train/code/stub-trainer/abc123.tar.zst",
    "created_at": NOW,
}

GATE: dict[str, Any] = {
    "scope": "run",
    "scope_id": RUN_ID,
    "name": "nan-loss",
    "expr": "isnan(last(loss))",
    "action": "stop_run",
    "created_at": NOW,
}

SIGNED_URL: dict[str, Any] = {"url": "https://r2.example.com/signed", "expires_at": NOW + 3600}

OFFER: dict[str, Any] = {"id": "mock:t4", "provider": "mock", "gpu": "mock-t4", "price_hr": 0.1}

LEASE: dict[str, Any] = {
    "worker_id": WORKER_ID,
    "provider": "mock",
    "instance_id": "i-1",
    "price_hr": 0.1,
    "granted_min": 15.0,
    "drain_window_min": 5.0,
    "started_at": NOW,
    "state": "active",
}

PROVISION_RESULT: dict[str, Any] = {"worker_id": WORKER_ID, "lease": LEASE}

TEARDOWN_RESULT: dict[str, Any] = {
    "worker_id": WORKER_ID,
    "destroyed": True,
    "status": "gone",
}

SPEND_REPORT: dict[str, Any] = {
    "total_committed": 1.5,
    "total_spent": 0.25,
    "lines": [{"provider": "mock", "committed": 1.5, "spent": 0.25}],
}

BUDGET: dict[str, Any] = {
    "scope": "global",
    "cap": 50.0,
    "period": "month",
    "updated_at": NOW,
}

SWEEP_STATUS: dict[str, Any] = {
    "sweep_id": SWEEP_ID,
    "name": "seed-sweep",
    "concurrency": 2,
    "key": "loss",
    "children": [{"run_id": RUN_ID, "state": "completed"}],
}

SUBMIT_SWEEP_RESPONSE: dict[str, Any] = {"sweep_id": SWEEP_ID, "run_ids": [RUN_ID]}

COLAB_CELL: dict[str, Any] = {"cell": "!curl -s https://cp/install.sh | sh"}

WHOAMI: dict[str, Any] = {"role": "write", "team_id": "default", "experiments_key_set": False}
