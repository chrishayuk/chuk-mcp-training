"""Model-shape discovery and the crash-isolation guarantees.

`test_pulse.py` proves the pulse tier against a toy `nn.Sequential`. Real
trainers do not look like that: a transformer exposes its blocks at
`model.layers` / `transformer.h`, its head at `lm_head`, and its blocks return
**tuples**, not bare tensors. Those are the paths a live run actually takes, so
they are pinned here — along with the "capture never breaks training" promise,
which is only worth anything if the failure paths are exercised.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import nn

from chuk_introspect import Introspector
from chuk_introspect import constants as c
from chuk_introspect.pulse import (
    PulseState,
    PulseStep,
    _first_tensor,
    _resolve_path,
    discover_head_module,
    discover_layer_modules,
)

from test_pulse import make_plan, read_records, run_steps  # shared fixtures/helpers


class Block(nn.Module):
    """A transformer-ish block: returns a tuple, like every HF block does."""

    def __init__(self, width: int = 8) -> None:
        super().__init__()
        self.proj = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return self.proj(x).relu(), None


class Transformerish(nn.Module):
    """`model.layers` + `lm_head`: the shape discovery is written for."""

    def __init__(self, n_layers: int = 2, width: int = 8) -> None:
        super().__init__()
        self.layers = nn.ModuleList(Block(width) for _ in range(n_layers))
        self.lm_head = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.layers:
            x = block(x)[0]
        return self.lm_head(x)


# -- discovery -------------------------------------------------------------


def test_layers_are_found_through_a_dotted_container_path() -> None:
    model = Transformerish(n_layers=3)
    assert len(discover_layer_modules(model)) == 3


def test_a_model_with_no_recognisable_container_yields_no_layers() -> None:
    # Inert rather than wrong: capture simply has nothing to attach to.
    assert discover_layer_modules(nn.Linear(4, 4)) == []


def test_the_head_is_found_by_name_before_falling_back_to_the_last_child() -> None:
    model = Transformerish()
    assert discover_head_module(model) is model.lm_head

    # No named head: the trailing Linear is the fallback.
    sequential = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 4))
    assert discover_head_module(sequential) is sequential[-1]

    # Nothing linear at the end and no named head: no entropy to capture.
    assert discover_head_module(nn.Sequential(nn.Linear(4, 4), nn.ReLU())) is None


def test_resolving_a_path_that_does_not_exist_is_none_not_an_error() -> None:
    model = Transformerish()
    assert _resolve_path(model, "layers") is model.layers
    assert _resolve_path(model, "model.decoder.layers") is None


@pytest.mark.parametrize(
    ("output", "expected_shape"),
    [
        (torch.zeros(2, 3), (2, 3)),
        ((torch.zeros(2, 3), None), (2, 3)),  # HF block convention
        ([torch.zeros(2, 3)], (2, 3)),
    ],
)
def test_the_first_tensor_is_taken_out_of_whatever_a_block_returns(output, expected_shape) -> None:
    found = _first_tensor(output)
    assert found is not None and tuple(found.shape) == expected_shape


@pytest.mark.parametrize("output", [None, (), (None,), "not a tensor", {"logits": 1}])
def test_an_output_carrying_no_tensor_is_skipped(output) -> None:
    assert _first_tensor(output) is None


# -- capture against a realistic model ------------------------------------


def test_a_transformer_shaped_model_emits_per_layer_and_head_metrics(tmp_path, monkeypatch) -> None:
    metrics = tmp_path / "metrics.jsonl"
    monkeypatch.setenv(c.ENV_PROBE_PLAN, str(make_plan(tmp_path)))
    monkeypatch.setenv(c.ENV_METRICS, str(metrics))
    intr = Introspector.from_env()
    assert intr.enabled

    model = Transformerish(n_layers=2)
    run_steps(intr, model, metrics, n_steps=2)

    record = read_records(metrics)[0]
    for i in range(2):
        # Tuple-returning blocks still yield activation + dead-fraction stats.
        assert c.layer_key(c.FAMILY_ACT_NORM, i) in record
        assert c.layer_key(c.FAMILY_DEAD_FRAC, i) in record
        assert c.layer_key(c.FAMILY_GRAD_NORM, i) in record
    assert c.global_key(c.FAMILY_LOGIT_ENTROPY) in record


def test_capture_is_skipped_for_a_step_with_no_gradients(tmp_path, monkeypatch) -> None:
    # An eval-only step: hooks fire on forward, but nothing has `.grad`, and
    # the grad-norm family must simply be absent rather than emit zeros.
    metrics = tmp_path / "metrics.jsonl"
    monkeypatch.setenv(c.ENV_PROBE_PLAN, str(make_plan(tmp_path)))
    monkeypatch.setenv(c.ENV_METRICS, str(metrics))
    intr = Introspector.from_env()
    model = Transformerish(n_layers=1)

    with intr.pulse(model, 1):
        with torch.no_grad():
            model(torch.randn(4, 8))

    record = read_records(metrics)[0]
    assert c.layer_key(c.FAMILY_ACT_NORM, 0) in record
    assert c.layer_key(c.FAMILY_GRAD_NORM, 0) not in record


# -- crash isolation -------------------------------------------------------


def test_a_capture_that_raises_disables_itself_without_touching_the_step() -> None:
    state = PulseState.__new__(PulseState)  # no plan needed: _safe is standalone
    step = PulseStep.__new__(PulseStep)
    step._state = state
    step._failed = False
    step._self_seconds = 0.0

    def boom() -> None:
        raise RuntimeError("capture exploded")

    step._safe(boom)
    assert step._failed is True, "the first failure latches capture off"

    calls = []
    step._safe(calls.append, "second")
    assert calls == [], "and nothing is attempted afterwards"


def test_a_broken_emitter_never_reaches_the_trainer(tmp_path, monkeypatch) -> None:
    # The whole promise of the pulse tier: introspection can fail, the run
    # cannot. An emitter that raises on write must be swallowed at __exit__.
    monkeypatch.setenv(c.ENV_PROBE_PLAN, str(make_plan(tmp_path)))
    monkeypatch.setenv(c.ENV_METRICS, str(tmp_path / "metrics.jsonl"))
    intr = Introspector.from_env()

    def explode(step: int, values: dict) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(intr._state.emitter, "emit", explode)

    model = Transformerish(n_layers=1)
    run_steps(intr, model, None, n_steps=1)  # must not raise


def test_a_handle_that_will_not_detach_is_ignored() -> None:
    step = PulseStep.__new__(PulseStep)

    class StubbornHandle:
        def remove(self) -> None:
            raise RuntimeError("already gone")

    step._handles = [StubbornHandle()]
    step._remove_handles()
    assert step._handles == []


def test_the_trainers_own_exception_is_never_swallowed(tmp_path, monkeypatch) -> None:
    metrics = tmp_path / "metrics.jsonl"
    monkeypatch.setenv(c.ENV_PROBE_PLAN, str(make_plan(tmp_path)))
    monkeypatch.setenv(c.ENV_METRICS, str(metrics))
    intr = Introspector.from_env()
    model = Transformerish(n_layers=1)

    with pytest.raises(ValueError, match="trainer blew up"):
        with intr.pulse(model, 1):
            raise ValueError("trainer blew up")

    # And the failed step emits nothing — a half-captured step is not a data point.
    assert read_records(metrics) == []


def test_a_model_that_cannot_be_bound_leaves_the_step_running_uninstrumented(
    tmp_path, monkeypatch
) -> None:
    # Binding inspects an arbitrary user model; if that throws, the training
    # step still has to run — just without capture.
    metrics = tmp_path / "metrics.jsonl"
    monkeypatch.setenv(c.ENV_PROBE_PLAN, str(make_plan(tmp_path)))
    monkeypatch.setenv(c.ENV_METRICS, str(metrics))
    intr = Introspector.from_env()

    def refuse(*args: object, **kwargs: object) -> None:
        raise RuntimeError("this model cannot be inspected")

    monkeypatch.setattr(PulseState, "bind", refuse)

    model = Transformerish(n_layers=1)
    stepped = False
    with intr.pulse(model, 1):
        model(torch.randn(4, 8))
        stepped = True

    assert stepped, "the trainer's step must run regardless"
    assert read_records(metrics) == [], "and nothing is captured"
