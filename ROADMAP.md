# Roadmap

Status of `chuk-mcp-training` against the spec (`docs/specs/chuk-mcp-training-spec.md`),
plus the cross-cutting work that isn't a single milestone. Milestones are gated by the
proving experiments E0–E5 (spec §15): a milestone isn't done until its E is green.

## Worker hardening is the critical path (2026-07-27)

**Status: open — four of the five below. Three cost GPU time, and the control plane
detected none of them.**

Everything the control plane knows about a worker arrives as a claim the worker makes
about itself, and in five days every one of those claims has been observed **true in
form and false in substance**:

| observed | the claim | what was actually true | |
|---|---|---|---|
| 07-25 | `stop_run` returned `cancelled`, exit −15 | the child still held 12.88 GB of a 14.56 GB card | open |
| 07-25 | ten `running` events for one run | a crash loop that two `stop_run` calls could not reach | open |
| 07-25 | `collected` on every checkpoint | nothing had been ingested; every checkpoint was lost | ✅ fixed |
| 07-26 | heartbeat every 2.9 s, `connected` | the runner was dead; 70 assignment cycles in 103 min | open |
| 07-26 | cell minted with `lease_min=240` | no lease exists control-plane side; the worker ran 4.9 h | open |

The shared shape is not "the worker is buggy". It is that **the worker reports the
intent of a subsystem rather than the state of it**, and the control plane has no
second source for any of it. A cancel reports that a signal was sent, not that a
process died. A heartbeat reports that a thread is scheduled, not that work can be
claimed. `collected` reported that an upload was attempted, not that bytes landed. In
every case the honest signal was available on the worker and nobody asked for it.

Row 3 is the one already closed, and it is the template: the fix was not more retries
but **hashing the bytes in the hand that held them** and reporting that instead of
inferring success from the absence of an error.

Rows 1–2 are written up in full below. Rows 4–5 were observed by the
tinystories-train-video programme (its roadmap, §0a/§0b) and are new here.

### Runner death is invisible: a healthy heartbeat over a dead executor

Two seconds after one run completed, the next was assigned to the same worker and
never started. The control plane cycled it `assigned` → `assignment_timed_out` →
`queued` → `assigned` — **seventy times over 103 minutes** on a strict ~90-second
period — while the worker heartbeated every 2.9 seconds throughout. Telemetry from the
middle of it:

```
gpu_util 0 · gpu_mem_used_bytes 0 · gpu_power_w 11.7 · gpu_temp_c 42 · cpu_util 0.02
```

The run has **no log lines at all**, so the job never reached the executor. Nothing was
lost — this is wasted lease, not wasted work — but it took reading 141 lifecycle events
to see it, because `list_runs` showed `queued`/`assigned`, which reads as *waiting its
turn*.

The heartbeat is emitted by the session loop; the thing that claims and runs jobs is
not the thing being pinged. Those are separable and they separated.

### A join-anywhere worker has a deadline nothing enforces

`colab_cell(lease_min=240)` puts `--lease-min 240 --drain-window-min N` on the worker's
command line and **creates no lease record**, because leases are minted by `provision`
against a provider and a Colab worker joins instead. So `lease_status` truthfully
returns `no lease`: the control plane's Drain-at-T-drain and destroy-at-T-0 — the
"authoritative braces" the worker's own comment defers to — do not exist for this
worker. Only the worker-side belt does, and in the observed case the belt did not hold
either: the worker ran 4.9 hours against a stated 4-hour wall.

That is two gaps wearing one symptom. The enforcement gap is a bug. The visibility gap
is a design hole: a class of worker the fleet now depends on carries a deadline that no
control-plane-side object represents, so nothing can plan around it, warn about it, or
avoid scheduling a six-hour run onto forty minutes of remaining Colab.

### The fix, as one workstream

Ordered by cost, and deliberately not one-per-incident — the same three moves close
most of the table:

1. **Heartbeat the runner, not the process.** The liveness signal must originate in the
   component that claims and executes jobs, so its death presents as a disconnect
   rather than as unexplained idleness.
2. **Prove every transition, don't assume it.** SIGTERM → grace → SIGKILL with
   *confirmed* process exit and reaping before reporting a kill. `collected` means
   uploaded (done). An assignment is not accepted until the executor says it started.
3. ~~**Second-source from telemetry already collected.**~~ ✅ **done (2026-07-27).** The
   scheduler refuses a worker whose card is more than half occupied while it claims to
   be idle, reading the `sys/gpu_mem_util` the sampler already emits. Absent GPU
   telemetry never gates — a worker that has not reported is not a busy one. Still open
   here: `gpu_util 0` while *holding* an assignment as its own warning.
4. ~~**Circuit breakers, because a retry policy without a bound is a loop.**~~
   🟡 **half done (2026-07-27).** Consecutive `assignment_timed_out` expiries are now
   counted against the worker, and at 3 the scheduler stops assigning to it; only a
   confirmed `JobStarted` (or a fresh join) clears the count, because a heartbeat is
   precisely the signal that was lying. Still open: the **restart budget** for
   crash-looping runs, cancellation checked *before* respawn, and a worker that cannot
   clear its card draining itself.
5. ~~**Make it visible.**~~ ✅ **done (2026-07-27).** The count is on `WorkerInfo`, so it
   rides the fleet API and the MCP `fleet` tool; the dashboard's fleet row reads
   *"not starting jobs · N"* where it used to say `idle`; and the requeue event carries
   `worker_assign_failures`. Still open: the same distinction on `list_runs`, which
   still shows a cycling run as plain `queued`.
6. **Give join-anywhere workers a lease object.** A self-declared wall the control plane
   can see, expire, and schedule against, even with no provider behind it.

**What the shipped part does and does not do.** It is a *gate*, not a cure: the cancel
still does not reap, the heartbeat still does not come from the runner, and rows 1, 2
and 4 remain open faults. What changed is that none of them can quietly consume the
fleet any more — a worker exhibiting them drops out of rotation within ~3 minutes and
says so. Items 1 and 2 are still the real fixes.

Sequencing: this belongs as a **worker-hardening milestone in chuk-compute, taken before
M5 service jobs** (§11 below). M5 multiplies the number of long-lived things one worker
supervises; adding that on top of a supervisor whose liveness signal is already
untrustworthy makes every one of these failures harder to see, not easier.

Interim, operationally: after cancelling a training run on Colab, restart the runtime
rather than the worker cell. If a queue stops advancing, read `run_events` rather than
`list_runs`, and restart the worker — queued runs re-assign to a fresh one with no loss.

## Determinism: content-addressed inputs are not bit-reproducible outputs (2026-07-25)

**Status: open by design, but undocumented, which is the actual risk.**

Every *input* a run consumes is now pinned and verified, and each check fails closed:
tokenizer by sha, base checkpoint by sha, corpus by catalog identity re-proved before
any GPU time, code by unit sha. Two machines independently built the same maths corpus
and agreed on 96,894 rows, a 710-row validation split, and a pre-midtrain val NLL of
**1.5893 to four decimals** across MPS and CUDA.

It is very easy to read that and conclude the pipeline is reproducible. It is not, and
the distinction needs writing down before someone reports a seed delta that is really a
kernel delta.

**Re-running the same seed, on the same card, with the same corpus and the same code
unit does not give bit-identical weights.** `torch.manual_seed` fixes the RNG stream and
nothing else. It does not fix:

- **cuDNN/cuBLAS algorithm selection**, which is heuristic and can vary by free VRAM and
  by what else is resident;
- **TF32**, on by default for matmul/conv on Ampere and later;
- **Atomics in backward reductions.** This model ties `lm_head.weight` to
  `embed.weight`, so every step hits an `index_add`-shaped scatter — the textbook
  nondeterministic reduction, because float addition is not associative and the atomic
  order is not fixed.

So the property the harness actually provides is a **deterministic identity pipeline,
not a deterministic computation pipeline**: any two numbers it produces are provably
about the same tokenizer, base, corpus and code. That is the property a replicate set
needs — seed variance is only measurable if everything else is held — and it is worth
strictly more here than bit-reproducibility would be.

Note also that 1.5893 is a **forward pass**. It shows the two devices agree on
evaluation given identical inputs. It says nothing about training transferring across
devices, so the "keep a replicate set on one device" rule below still stands, for the
reason it always did.

### What would change this, if it ever matters

Bit-reproducibility is purchasable and it is not free: `torch.use_deterministic_algorithms(True)`,
`CUBLAS_WORKSPACE_CONFIG=:4096:8`, TF32 off, and a deterministic scatter for the tied
embedding gradient. Expect a material throughput cost and expect some kernels to have no
deterministic implementation at all. **Do not buy it speculatively.** The case for it is
a specific claim that needs it — "this exact checkpoint is reconstructible from source"
— and no result here has made that claim yet.

### What the harness should do meanwhile

- **Record the determinism-relevant environment per run**, alongside `device`: torch and
  cuDNN version, driver, GPU model, TF32 state. Today a run's record cannot distinguish
  "same seed, different kernels" from "different seed", and those have opposite meanings.
- **Say so in the docs**, next to the content-addressing story, which currently reads as
  a stronger guarantee than it is.

## A cancelled run keeps its GPU memory, and the next run pays for it (2026-07-25)

**Status: open. Cost a run within minutes of being observed.** Row 1 of the worker
hardening table above.

`stop_run` on `EXEC-…-00027` returned cleanly: the control plane recorded `cancelled`,
exit code −15, and the worker reported the kill. The next run assigned to that worker
died at its first forward pass:

```
CUDA out of memory. Tried to allocate 280.00 MiB.
GPU 0 has a total capacity of 14.56 GiB of which 85.81 MiB is free.
Process 36278 has 12.88 GiB memory in use.
Including non-PyTorch memory, this process has 1.59 GiB memory in use.
```

The new run wanted 280MB and was using 1.59GB. **12.88GB was still held by the
cancelled run's process**, which had outlived the cancel that reported success.

This is worse than a leak, because the control plane's record says the card is free. A
scheduler that trusts `cancelled` will keep assigning work to a worker that cannot run
it, and every one of those runs fails for a reason that has nothing to do with the run.

### Fix

- **Verify the child is gone, don't assume it.** SIGTERM → grace → SIGKILL is the
  contract; the worker should confirm process exit (and reap it) before reporting the
  kill, and escalate if it does not.
- **Report free VRAM in the heartbeat**, and refuse assignment to a worker whose card is
  substantially occupied while it claims to be idle. The telemetry already samples
  `sys/*`; this is a scheduling gate on data that mostly exists.
- **A worker that cannot clear its card should drain itself** rather than accept work it
  will fail.

Interim, operationally: after cancelling a training run on Colab, restart the runtime
rather than the worker cell. Re-running the cell rejoins the fleet but does not reclaim
VRAM held by an orphaned process.

## Silent checkpoint loss — a failed upload is never retried and never reported (2026-07-25)

**Status: FIXED and verified in production 2026-07-25 (`64f23ab`, `b28b6bb`, deploy v66).**
`list_checkpoints` returned `step_0` with complete lineage on `EXEC-…-00035`, the first
run after the deploy. The diagnosis below was **wrong about where the fault was** — kept
because the correction is the useful part.

**It was never the worker.** The uploads were succeeding, which is exactly why nothing
appeared in the logs: only failures log. `ingest_checkpoint` read each checkpoint back
out of R2 to sha256 it, and `model.safetensors` is 606,621,456 bytes against a
shared-cpu-1x with **256 MB**. Not slow, not flaky — impossible, every time, for every
checkpoint. It also explains the repeated `running` events seen on those runs: those
were workers reconnecting after the control plane died.

The worker now hashes each file as it uploads it — the bytes are already in hand, and
the wire has carried unused `sha256`/`bytes` fields on `Artifact` since M1 — and the
control plane uses that instead of fetching. The download survives as a warned fallback.

The `collected`-means-*attempted* bug below was real and is also fixed, but it was not
what was happening.

**And the archiver had to be fixed in the same breath**, or the fix would have moved the
crash rather than removed it: the sweep runs on a timer over every completed run with a
checkpoint and reached Drive the same way, so checkpoints would finally have landed and
the control plane would have started crash-looping on the first sweep. Hot→final needs
no bytes (server-side CopyObject) and is now unconditional; only the Drive leg is gated,
refusing above 64MiB rather than attempting it.

**Still open:** Drive cannot accept a checkpoint at all until `upload_to_path` streams,
so checkpoints reach `ckpt-final` and stop — they live on R2's lifecycle rules rather
than in the canonical copy. And 256MB permanently disables both the ingest fallback and
the Drive leg; the machine is worth revisiting on cost grounds alone.

### The original write-up, preserved

**Status: root cause identified in code, end-to-end reproduction queued.**

A run wrote `step_1500/{model.safetensors,meta.json,.ready}` into `CHUK_CKPT_DIR`,
logged it, and `list_checkpoints` stayed empty. No error, no `artifact` event, no log
line. The checkpoint existed only on the worker and would have died with the Colab
runtime.

`outputs.rs`, `OutputCollector::collect`:

```rust
// Mark collected regardless: a match that fails to upload should not
// be retried every tick forever.
self.collected.insert(name.clone());
if uploaded { /* ...send Artifact... */ }
```

The intent is right — don't retry forever — but the consequence is **permanent,
silent data loss**. A single failed PUT retires the match, and because the
`Artifact` message is gated on success, nothing downstream ever learns the
checkpoint is missing. A run can train for hours and land nothing, reporting
healthy the whole way.

### Fix

- **Bounded retries** with backoff, not one attempt: `collected` should mean
  *uploaded*, not *attempted*.
- **Surface the failure.** A checkpoint that exhausts its retries must emit an
  event the run can be judged on. Silence must not be indistinguishable from
  success.
- **Consider failing the run.** A train run whose checkpoints are not landing is
  usually not worth continuing; at minimum the gate machinery should be able to see
  it.

### Related: prove the write path before producing bytes for it

The general lesson is that pre-flight should include the *output* path, not just
inputs. A `step_0` probe checkpoint written immediately — tiny, seconds in — turns
this from "discovered at step 1500, forty minutes in" into "discovered before any
real work". Cheap, and it belongs in the trainer contract rather than in each
trainer. *Update 2026-07-27: the programme has since implemented it per-trainer, which
is the outcome this predicted. Folded into* Standardized training rigs *above.*

## Crash-looping runs are uncancellable and hold their worker (2026-07-25)

**Status: open. Observed live.** Row 2 of the worker hardening table above.

A run that dies during startup is restarted by its worker indefinitely. Observed:
**ten `running` events** for one run over ~30 minutes, and **two `stop_run` calls
ignored** — the CP recorded the cancel, the worker never acted on it, because it
re-launched the job faster than the cancellation was delivered.

Consequences, both live today:

- **No restart budget.** Nothing counts "this has died 10 times in 30 minutes".
  With `timeout_s: 21600` the loop would have run for six hours.
- **Fleet starvation.** On a single-worker fleet this is a denial of service: three
  queued runs sat behind one broken job and only progressed because a second Colab
  runtime was started by hand.

### Fix

- **Restart budget**: N failures within a window ⇒ `failed`, not `assigned` again.
- **Cancel must beat restart**: check cancellation *before* respawning, not only
  between heartbeats. A `cancelled` run must never be relaunched.

## Cross-worker comparability — metrics are not portable between devices (2026-07-25)

**Status: open, needs isolating before any sweep or replicate spans device types.**

Dispatching the same code unit to an M3/MPS worker and a Colab T4 produced a
pre-midtrain validation NLL of **1.6079** and **1.4904** — same base checkpoint
(sha-verified identical), same code unit, same corpus generator and seed. ~7%
apart, which is larger than the effect the runs were measuring.

That number has **at least two** contributing causes and they have not been
separated:

1. **The corpus was not the same corpus.** The generator's drill half is
   deterministic (pure-python RNG; 1,859,026 tokens bit-identical on both hosts),
   but its replay half streams HuggingFace with
   `shuffle(seed=…, buffer_size=10000)`, whose order depends on shard arrival.
   Rebuilds differ (1,521,190 vs 1,521,059 replay tokens; 96,889 vs 96,890 rows),
   and because that trainer slices validation as "the last 10% of replay rows",
   the two runs **validated on different data** — 663 rows against 710. Most of
   the gap is probably this.
2. **Device arithmetic.** fp32 accumulation order, kernel selection and reduction
   strategies genuinely differ between MPS and CUDA. Unknown magnitude here,
   because (1) was not controlled.

### Why this matters to the harness specifically

The control plane assigns runs to whichever worker is idle. A sweep, a seed
replicate, or a before/after comparison can therefore straddle device types
**silently**, and nothing in the run record says the two numbers are not
commensurable. Today the fleet is homogeneous enough that this has not bitten;
it will the moment a rented CUDA box and a local MPS worker are both live.

### (1) is not something to investigate — it is something to stop doing

The catalog is exact by construction: identity is `sha256(JCS(manifest_core))`
over per-file shas, sizes and offsets. A corpus fetched by `content_sha` is
byte-identical or it fails. **The divergence exists only because nothing fetches
it** — `run_mathonly_unit.sh` rebuilds on each worker, so "deterministic given the
seed" was doing work the seed cannot do.

The gap in the way of that: registration today uploads a **manifest, not bytes**.
`tiny-model/mathonly-midtrain` (`5a2d98b92889652a…`) has `"locations": []`, so it
is a verification anchor and not yet a distribution mechanism. Closing it needs a
location for the content — an R2 upload alongside registration, the way
`tiny-model/tinystories-raw` already has a public `r2.dev` URL — and then the
entrypoint fetches and verifies instead of rebuilding, exactly as it already does
for the base checkpoint.

Until then the honest statement is that the corpus is reproducible **per build**,
not per seed, and any two runs must share a build to be compared.

### Investigate

- **Isolate (1) from (2)** once fetching lands: dispatch the same `content_sha` to
  an MPS and a CUDA worker and re-measure. Any residual gap is device.
- **Quantify (2) at all** if it survives: a fixed-input forward pass on a pinned
  checkpoint, same tokens, both devices — a one-number reproducibility probe the
  harness could ship and record per worker.
- **Decide what the CP should do about it.** Options, roughly in order of cost:
  record `device`/`arch` on every metric series so cross-device comparisons are
  at least *visible*; let a run spec pin a device class the way it already pins
  `min_vram_gb`; or refuse to schedule a sweep's children across heterogeneous
  workers unless explicitly allowed.

### Immediate rule of thumb, until this is settled

**Keep a replicate set on one device.** Seed variance and device variance are not
separable after the fact, and a replicate exists precisely to measure the former.

## Standardized training rigs — the contract is re-implemented per programme, and re-implemented wrong (2026-07-27)

**Status: open. The evidence is the first real programme to run on this harness.**

What the harness offers a programme today is an environment-variable contract —
`$CHUK_CONFIG`, `$CHUK_METRICS`, `$CHUK_CKPT_DIR`, exit 0, "~5 lines to adopt" (spec
§5.1) — plus two reference units in `examples/`. What tinystories-train-video actually
built on top of that is three trainers and three shell entrypoints — 1,169 lines of
Python and 240 of shell — and the parts of it that are *ours* are the parts that went
wrong.

**The programme discovered the pull toward a rig by itself, and it had nowhere to put
it.** `train_cells.py` and `train_phase3.py` import `write_harness_ckpt`, `sample`,
`report_samples`, `val_batches` and `VAL_POSITION_BUDGET` from `train_mathonly` — on
purpose, with the reasoning stated in the docstring:

> Two arms whose shared machinery has drifted are not comparable, and a copy drifts the
> moment either is touched.

That instinct is exactly right and it is our gap that it resolved this way: the shared
rig for a cells arm and a phase-3 arm is a module named after the maths arm.

**Shell has no import, so the entrypoints are literal copy-paste.** All three
`run_*_unit.sh` set the same `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`,
pip-install the same set, export the same `BASE_REPO`/`EXPECT_SHA`, and run the same
~15-line heredoc that downloads the base checkpoint from the Hub, sha256s it, refuses on
mismatch, and converts safetensors → a torch `.pt`.

**That heredoc is hand-rolling a field we declare and don't ship.** `artifacts_in` is in
`domain.rs`, in the MCP model, and accepted at `submit_run` — and it is never staged:
`train_inputs` (`jobspec.rs`) emits the code unit, the resume checkpoint and dataset
shards, and nothing else. The worker has hash-verified `InputArtifact` fetching, with a
content-addressed cache, since the chuk-datasets work. Three shell scripts re-implement
fetch-and-verify because the field that means precisely that is inert.

### The cost is not tidiness

**None of the three trainers can resume, and a run died at 96% because of it** — cells
seed 80 reached step 12,000 of ~12,530, Colab dropped the worker, the control plane
requeued, and the entrypoint started from zero. An hour thrown away, three minutes from
the end.

`examples/v11-pretrain/train.py` **does** resume from `$CHUK_RESUME_CKPT`. The
capability is in this repo, it is demonstrated, and it did not transfer — because
transferring it means reading an example and re-typing it correctly, per programme,
per trainer, with no failure mode until the day the worker drops.

### And the reference itself is weaker than the milestone table reads

`CHECKPOINT_OPTIM_FILE = "optim.pt"` is declared in `chuk-train-proto`, is reasoned
about by the archiver ("resume-only + large"), and **is written by nothing**.
`v11-pretrain` opts out explicitly: *"the harness resume path reloads weights (fresh
optimizer), so we skip optim.pt"*.

So E1's resume test proved **slice continuity** — the run finishes — and not **state
continuity**. On resume the reference restarts AdamW from zero moments and re-enters the
data stream at `seed + step`, which is a *different* stream rather than a continuation
of the old one. It gets away with it because `v11-pretrain` runs a constant LR and has
no schedule to lose; a real midtrain anneals, and every trainer in the programme does.

A resumed run is therefore not the run it would have been, and nothing in the record
says so, while `submit_run`'s docstring tells the caller a run "resumes from its last
checkpoint if the worker is lost mid-run". Either make that true or say what it means.

This is the same failure class as everything in the worker-hardening section above: a
mechanism reports success for the part it implements, and the caller reads it as success
for the property they wanted.

### What to build: a normative contract, and an optional rig

Two things, deliberately separate — a programme must be able to bring its own rig.

**1. The contract becomes normative and complete** (this part everyone pays). Today it
specifies env vars and a directory layout. It should also specify:

- **Checkpoint completeness** — `optim.pt` and scheduler/RNG state as part of what a
  *resumable* checkpoint is, not an optional extra. Note this collides with the 256 MB
  control plane: optimizer state is ~2× the model, which is another reason that machine
  is on the list.
- **Resume semantics, including the negative space** — what is restored, what is not,
  and a run record that distinguishes "resumed with full state" from "resumed weights
  only" so a curve is never silently spliced from two different optimizers.
- **The lineage a checkpoint must carry to be publishable** — `tokenizer_hash`, base
  repo + verified sha, corpus identity, seed, run id. The programme learned this the
  expensive way: seed 80's 15 rescued checkpoints are scientifically fine and
  *unpublishable*, because the trainer wrote five meta fields and none of them was a
  join. The pattern is already proven on our side — `complete_meta` stamps
  `dataset_sha`/`plan_sha` from the *resolved* identity rather than a trainer-supplied
  guess. Extend that: identity the control plane resolved should be stamped by the
  control plane, not asked of the trainer.
- **The `step_0` preflight probe** — already argued for under *silent checkpoint loss*
  below, and the programme has since implemented it per-trainer. It belongs here.
- **The determinism-relevant environment** — torch/cuDNN version, driver, GPU model,
  TF32 state, per the determinism section above. Nothing about that is programme-specific.

**2. `chuk-train-rig`: a reference implementation of the contract**, vendored into code
units at build time exactly as `chuk_introspect` already is — that mechanism exists and
is proven (I0/EI0). Roughly: `Rig.resume() -> State`, `Rig.checkpoint(model, opt, sched,
step, tokens, extra)`, `Rig.metric(k, v, step)`, `Rig.preflight()`, with lineage stamped
from the environment the control plane already sets. Import it and resume is free;
decline it and you still owe the contract.

**The entrypoint preamble is the other half**, and it is mostly a matter of finishing
`artifacts_in`: staging the base checkpoint as a hash-verified input deletes the heredoc
from every unit that has one, and moves the sha check from a shell string comparison
into the same verified-fetch path datasets already use.

### What the rig must not own

The boundary is sharp and worth writing down before anyone crosses it: **the rig owns
durability, identity and reporting; the programme owns anything that changes gradients.**
Batch composition, the model, the schedule, the corpus. `train_mathonly.py` caps
*validation* batches by position budget and leaves the training batcher deliberately
untouched, with the reason in a comment — batch composition affects gradients, which
changes the experiment. A rig that helpfully standardized batching would silently change
results across every programme that adopted it, which is a worse outcome than the
duplication it removed.

### Why now

The second programme already exists in miniature — three arms in one repo, sharing
machinery through a module named after one of them — and the drift that arrangement was
written to prevent has already been paid for once. Doing this after two more programmes
have each grown their own `write_harness_ckpt` means migrating three incompatible
checkpoint layouts instead of writing one.

## Milestones

| # | Scope | Code | Proven | Gate |
|---|-------|------|--------|------|
| **M0** | join loop, fleet, shell runs, log streaming | ✅ | ✅ **real Colab T4** (E0) | E0 |
| **M1** | train: code units, metrics, lineage checkpoints, resume | ✅ | ✅ **real Colab T4** (E1) — trains, R2 checkpoints, resume passed † | E1 |
| **M2** | leases, drain, provider-verified destroy, reconcile/orphan-kill, ledger | ✅ | 🟡 **mock provider locally** — live Vast pending | E2 |
| **M3** | packing scheduler (job classes, learned estimates, `submit_batch`, utilization) | ⬜ | — | E3 |
| **M4** | budget caps, watchdog gates, one-page dashboard | ✅ **code done (2026-07-20)** — caps enforced on provision/extend, watchdog gates checkpoint-then-stop | dashboard live; E4 run pending | E4 |
| **M5** | sweeps, panel gates, lazarus `load_checkpoint`, dynamics curve, Lambda driver | 🟡 **sweeps done (2026-07-20)**; rest pending | — | E5 |

† **M1's resume is weights-only.** E1 proved *slice continuity* — a bounced run picks up
and finishes. Optimizer moments, LR-schedule position and data order all restart:
`optim.pt` is declared in the proto and written by nothing. See *Standardized training
rigs* above.

## What's built beyond the milestone list

- **Rust control plane + agent**, Python MCP tool surface (thin REST client).
- **Neon (serverless Postgres) store** — the control plane is stateless on Fly; the
  `Store` seam still ships SQLite for local dev + tests. Store URL selects the backend.
- **R2 artifact store** with presigned direct upload/download (spec §11.5/§12) — live;
  checkpoints live under `ckpt-hot/<id>/` (agent uploads) and `ckpt-final/<id>/`
  (promoted on completion), so R2 lifecycle can target them.
- **Full operator dashboard** (spec §9) — served by the CP, Google-authed. A clean
  per-run view (live loss + metric toggles, streamed logs, checkpoints with metadata +
  download, events, config, out-links) and an overview with fleet/runs filters +
  pagination. Sortable `EXEC-YYYYMMDD-HHMMSS-NNNNN` ids (store-backed 5-digit
  sequence — deliberately distinct from chuk-experiments-server's own `RUN-…`
  shape; see *Integration depth* below).
- **Drive cold-archive tier** (complete) — completed runs auto-tier their final
  checkpoint + logs + metrics to Google Drive (canonical), the final is promoted to
  `ckpt-final` on R2, and R2 lifecycle expires the hot copies. Stable per-checkpoint URLs
  resolve R2 or Drive; `archive_run`/`archive_runs`/`archive_status` MCP tools; idempotent
  backstop sweep. **Proven on a real completed Colab run** (final streamed back from Drive).
- **RBAC / auth** — users + roles (sysadmin › admin › write › read) in a default team
  (multi-team scaffolded), **self-service scoped API keys** (hashed at rest, shown once):
  any signed-in user mints/lists/revokes their **own** keys ≤ their role from the
  dashboard **Access** screen, admins manage the whole team; per-endpoint role
  enforcement. `read`/`write`/`admin` mirror chuk-experiments-server; `sysadmin` is the
  extra platform tier the legacy master token resolves to.
- **chuk-experiments-server reporting mirror** (§11.6) — **live in prod since 2026-07-22**
  (dedicated `harness-mirror` write key via Fly secrets; proven on a real Colab T4:
  registry run → `submit_run_from_experiment` → trained with introspection → final
  metrics incl. `introspect/*` as results + checkpoints as artifacts, into the registry
  run). Optional + gated (off unless `CHUK_EXPERIMENTS_URL` + a WRITE key are set): the CP creates the run there (our id as
  `slug`/`harness_session_id`), PATCHes lifecycle, registers checkpoints as artifacts, and
  submits final metrics as results — every event persists to a durable outbox before the
  first delivery attempt and retries with capped backoff on failure, never silently dropped
  (see *Integration depth* below). Unset ⇒ no-op; the harness always runs standalone.
  Verified end-to-end.
- **`submit_run_from_experiment`** (2026-07-20, closes the push half of the "pull/queue
  executor mode" item below) — `POST /runs/from-experiment/{run_id}` / the matching MCP
  tool takes an existing chuk-experiments-server `RUN-…` id, fetches that run's own
  `config`/`workspec` (`Experiments::fetch_run` + `train_spec_from_experiments_run`,
  `experiments.rs`), builds the `TrainSpec` from it, and submits attached
  (`experiment_ref` already set) — so "create an experiment, get it running here" is one
  call instead of re-specifying the same training job by hand at `submit_run` time. Guards
  against resubmitting an already-attached or non-`queued` run. The **pull** direction
  (this harness polling `/v1/queue` and self-selecting work, rather than being told which
  run to run) is still open — see below.
- **Dogfooding demo** — `scripts/demo.sh` spins up a local CP + mock workers running the
  (enriched) stub-trainer, so the dashboard fills with live data; isolated from prod.
- **Fly deploy via CI/CD**: `chuk-mcp-training.fly.dev`. A push to `main` runs clippy + tests
  (incl. the Postgres adapter against a throwaway `postgres:16` CI service) and the worker
  target-matrix, then **auto-deploys to Fly on green** — no hand deploys. The CP serves the agent
  binary and generates the Colab bootstrap cell (`colab_cell`, now `install.sh`-based).
- **Real-time host telemetry** (chuk-compute M4): connected workers stream `sys/*` (GPU/CPU/memory)
  every few seconds; the dashboard shows live gauges + per-metric graphs (see the tabbed run view).
- **Modular internals**: the operator dashboard is now three inlined assets (`dash/{index.html,
  dash.css,app.js}`) behind a thin Rust handler, and the store's monolithic adapters are split into
  10 per-domain sub-traits (`WorkerStore`/`RunStore`/… → `store/{sqlite,postgres}/*.rs`); every
  store file is ≥90% line-covered (sqlite in-process, postgres via the CI Postgres service).
- **Per-file ≥90% coverage, no allowlist** (2026-07-25) — the gate
  (`scripts/check_coverage.py`, CI) now holds for **every** file; the bootstrap allowlist it
  shipped with is deleted. The last six (`auth`, `drive`, `experiments`, `lease`, `ws`,
  `artifacts/s3` — 9–78% before) were paid down by testing them where they actually are:
  a shared loopback HTTP server (`fakehttp.rs`) so Drive, the experiments mirror, S3/R2
  (a real `aws-sdk-s3` client against a fake bucket) and Google sign-in sign and send real
  requests; the worker websocket driven end-to-end against a real axum server; and the
  lease state machine (clock → drain → T-0 → reconcile → idle reaper, plus destroy failures
  and orphans) against a scriptable `Provider`. Small production seams made that possible
  rather than mocks — endpoint URLs as values (`Google::live`, `DriveClient::at`,
  `Experiments::at`), an injected destroy-verification `VerifyPolicy` so the 2-minute spec
  constant isn't slept out, and `Providers::of` for a test-only driver. `#[ignore]`d live
  checks moved to `tests.rs` siblings (excluded from the report) so code CI can never run
  stops counting against a module. Found + fixed a real flake on the way: two tests raced
  over `CHUK_EXPERIMENTS_*`, now serialized by a shared env lock.
- **Hosted HTTP MCP endpoint** (2026-07-21) — `chuk-train-mcp --http` serves the same tool
  registration over HTTP; deployed as its own Fly app (`chuk-train-mcp.fly.dev/mcp`,
  `deploy/mcp/`, auto-deployed by CI after the CP). It is a **zero-credential proxy**
  (chuk-experiments-server's pattern): each caller's own bearer is forwarded per request
  via the ambient ASGI scope, the CP enforces RBAC per caller, and a tokenless call gets
  the CP's 401 in the tool envelope — the proxy never substitutes its own key (it has
  none). stdio mode keeps the env-token fallback for local use.
- **chuk-introspect I0 + live EI0** (2026-07-22, spec `docs/specs/chuk-introspect-spec.md`) —
  the introspection foundation: the normative `introspect/*` key grammar in
  `chuk-train-proto`, the `chuk_introspect` Python pulse-capture library (`introspect/`,
  vendored into code units at build time), stub-trainer probe wiring, gates accepting
  introspect keys unchanged, and a dashboard **Introspection** tab. **EI0 proven on a real
  Colab T4**: 10 pulse keys streamed at ~3% steady-state overhead and mirrored into the
  registry as results.
- **Dashboard Join screen** (2026-07-22) — `#/join` mints a paste-ready Colab cell in the
  browser (single-use `cj_` token bound to a fresh worker id, lease/labels inputs, copy
  button) and watches the fleet until that id dials home. Proven same-day: a real T4
  joined from a screen-minted cell.
- **chuk-datasets integration** (2026-07-24, spec `chuk-datasets-spec.md`
  §6/§7.3/§8.4, cross-repo with the sibling `chuk-datasets-server`) —
  `TrainSpec.data: Option<DataRef>` (`chuk-train-proto/src/domain.rs`);
  `assemble_train_job` resolves it dispatch-time via a new `Datasets` client
  (`chuk-train-controlplane/src/datasets.rs`), gated on
  `CHUK_DATASETS_URL`/`CHUK_DATASETS_API_KEY` — unlike the best-effort
  chuk-experiments-server mirror, a run declaring `data:` with no configured
  client **fails to dispatch** rather than degrading, since the data is
  required to run at all. Each manifest shard stages as a
  `wire::InputArtifact` (hash-verified on fetch, the same contract code
  units already use); `CHUK_DATASET`/`CHUK_PLAN` join the script-env
  contract. `CheckpointMeta.dataset_sha`/`plan_sha` are new, and
  `complete_meta` populates them plus the long-dormant `datasets` field
  from the *resolved* identity, not a trainer-supplied
  guess — proven by a hub-level test that round-trips a real HTTP resolve
  call through to checkpoint meta. The worker links `chuk-datasets-client`
  directly (`chuk-compute-worker/src/inputs.rs`): any input carrying a
  sha256 (dataset shards) checks the hash-keyed local cache before any
  network fetch and populates it after a verified one — `CHUK_TRAIN_CACHE`
  (a long-reserved, previously-unused constant) is now live. Fully backward
  compatible: `data` is optional and additive. **Cross-repo build fix same
  day**: `chuk-datasets-client`'s relative path dependency into the sibling
  repo only resolves when both repos sit as local siblings, which broke CI
  (clippy/test + the worker build matrix) and
  would have broken the Fly deploy the same way — fixed by cloning the
  sibling repo into every CI job that touches the Rust workspace and
  widening the Fly deploy's Docker build context to the parent directory;
  verified against the real x86_64 CI runner and Fly's remote builder.
  **chuk-datasets's Gate G1** (one run end-to-end with `data:` resolution +
  meta stamped) is code-complete and unit/integration-tested against a mock
  resolve server, plus the CI/deploy path is proven. **Live local proof,
  2026-07-24**: a real `chuk-datasets-controlplane` + this repo's
  `chuk-train-controlplane` + a real `chuk-compute-worker`, three separate
  processes on real HTTP/WS, zero mocks — `assemble_train_job` resolved a
  registered dataset via a genuine `/v1/resolve` call, the worker made a
  real HTTP fetch of the shard (confirmed in the byte server's access log),
  and every checkpoint of the run came back with `dataset_sha`/`datasets`
  stamped from the resolved identity. Caught two real `.env`-auto-load leaks
  along the way (the Drive archive tier picking up a real refresh token, and
  `CHUK_TRAIN_PUBLIC_URL` sending the worker to fetch a code unit from
  *production* — 401'd harmlessly, nothing written) — fixed by running from
  a directory outside the repo so dotenvy can't find `.env`. Not yet run
  against the actual deployed chuk-datasets.fly.dev +
  chuk-mcp-training.fly.dev.
- **Agent-first MCP surface** (2026-07-20, patterns borrowed from chuk-experiments-server's
  tool design) — `whoami` (role/team/experiments-key-linked, so an agent can predict 403s
  instead of debugging them) and `worker_telemetry` (live `sys/*` sample per worker) expose
  the two CP routes agents previously couldn't reach; every list tool now returns
  `count` + a self-describing `message` on empty results (distinguishes "nothing exists"
  from "wrong query" from "tool failure"). Credential management (users/keys/worker tokens)
  stays deliberately dashboard-only, mirroring the experiments-server's precedent; `whoami`
  surfaces `experiments_key_set` so agents can *detect* a missing link and point the user at
  the dashboard rather than pass key material through model context.

## Immediate next steps

**Ahead of everything still numbered below, as of 2026-07-27:**

- **A. Worker hardening**, as the single workstream described at the top of this file —
  runner-sourced liveness, proved transitions, telemetry as a second source, circuit
  breakers, and a lease object for join-anywhere workers. Four observed failures, three
  of which burned GPU time, and the rig's own reporting is what failed each time.
  **The assignment gate landed 2026-07-27** (items 3 and 5, half of 4): a worker that
  takes assignments without starting them, or that holds a card while claiming idle, is
  now refused work and visibly labelled. Next in this workstream is runner-sourced
  liveness — the gate contains the symptom, it does not fix the cause.
- **B. The training-rig contract** — finish `artifacts_in`, make `optim.pt` and resume
  semantics normative, then ship `chuk-train-rig` as the optional reference
  implementation. Item 9 and the E-gates all sit downstream of trainers that can survive
  a dropped worker.

The numbering below is preserved as history; items 9–11 remain the open ones.

1. ~~**Run stop/cancel + resume**~~ ✅ **done (2026-07-19).** `stop_run` signals the run's worker
   (`Cancel` → `JobKilled{Cancel}` → `Cancelled`; a queued or link-gone run finalises directly),
   `resume_run` re-queues a terminal run (train resumes from its latest checkpoint). REST
   `/runs/{id}/stop`+`/resume`, MCP tools, and dashboard buttons.
2. ~~**Heartbeat-timeout requeue**~~ ✅ **done (2026-07-19).** `last_seen` is now swept: an
   always-on reaper loop preempts + re-queues a resumable run on a worker silent past 10 min
   (spec §7, reusing the `detach` requeue; persistent workers keep their run per M3.2), and the
   scheduler no longer assigns new work to a worker unreachable past 90s. Both thresholds are
   pure decisions (`eligible_for_assignment`/`should_reap`) off the fleet's `heartbeat_age_s`.
3. ~~**M4 budgets + watchdogs**~~ ✅ **done (2026-07-20).** Budget caps (`global` /
   `provider:<name>`, per `month`/`all` period) enforced on provision (pre-flight +
   exact-price check that destroys a refused instance) and extend; watchdog gates with a
   closed expr grammar (`isnan(last(k))`, `no_improve(k, Nmin)`, `last(k) <op> v`)
   evaluated on metric ingest + `check_gates` reads, `stop_run` action reuses the stop
   path (SIGTERM grace = the trainer's checkpoint window). MCP: `set_budget` /
   `list_budgets` / `delete_budget` / `spend_status(period)` / `register_gate` /
   `check_gates`. Label-scope budgets remain unimplemented (leases don't carry labels).
   Found along the way: a NaN metric broke ingest outright on SQLite — non-finite values
   now round-trip so `isnan` gates actually see them. Gate E4 still to run.
4. ~~**Cost pre-flight (`confirm_cost`)**~~ ✅ **done (2026-07-20).** Submissions whose
   worst-case estimate (timeout × dearest live lease) exceeds
   `CHUK_TRAIN_CONFIRM_COST_THRESHOLD` (default $5) are refused with the estimate unless
   `confirm_cost=true`; sweeps refuse with the **multiplied** total.
5. ~~**`list_runs` filtering + paging**~~ ✅ **done (2026-07-20).** `state` /
   `experiment_ref` / `sweep_id` filters + `offset` paging (stable id-tiebroken order)
   through store → REST → MCP.
6. ~~**M5 sweeps (first slice)**~~ ✅ **done (2026-07-20).** `submit_sweep` fans a
   template out over `seed`/`overrides.<key>` axes (≤256 children, `SWEEP-…` ids, children
   are `EXEC-…` runs with `sweep_id`); the scheduler holds children to the sweep's
   concurrency; `sweep_status` reports per-child axis assignments + cross-child
   mean/std/range at matched steps. Sweep-scope gates + `submit_batch` stay open (the
   latter gated on M3 packing).
7. **Artifact tools: delegate, don't duplicate** ✅ *(spec amended 2026-07-20)* — spec §6's
   `register_artifact` / `list_artifacts` / `artifact_lineage` are owned by
   chuk-experiments-server (its artifact/pin/lineage system is the system of record); the
   harness keeps only `artifact_url` + checkpoint tools and reports artifacts through the
   mirror.
8. ~~**Single-use, per-provision join tokens**~~ ✅ **done (2026-07-21).** `provision` and
   `colab_cell` now mint a `cj_` token (hashed at rest) bound to the freshly-chosen worker
   id — never the shared config token. First use must land inside a 30-min boot window and
   atomically consumes the token; after that it only ever *readmits its own bound id* on
   reconnect — it can never enrol a second worker or claim a different identity (the old
   hole: the static token honoured any `resume` claim, forever). The Colab cell now pins
   `--worker-id` so reconnects resume the bound identity. The legacy static token remains
   accepted for local-dev/manual joins only; production paths no longer hand it out.
   Verified live over the real websocket: enrol / reuse-refused / impersonation-refused /
   reconnect-readmitted / legacy-dev-join all behave as designed.
9. **Outbox idempotency** (promoted from hardening, 2026-07-22 — now evidence-backed:
   the first live mirrored run landed duplicate result rows + a duplicate checkpoint
   artifact in the registry). Stable per-event ids carried in the outbox + dedup/upsert
   on the experiments-server side, and a fetch-existing-on-conflict path for `create`.
10. **Live Vast E2** — rent 15 min, hang the agent, prove provider-verified destroy.
11. **M3 packing** when there's rented-GPU pressure.
12. ~~**R2 lifecycle permission**~~ ✅ **done (2026-07-21).** The two expiry rules are live
    on the `chuk-train` bucket (set via wrangler's OAuth session — `ckpt-hot/` 1 day,
    `ckpt-final/` 30 days — verified on the bucket alongside R2's default
    multipart-abort rule). The CP's boot-time `apply_lifecycle` now **merges** with the
    bucket's existing rules instead of replacing the whole config, so when the S3 token
    is eventually upgraded it converges on the same rules without clobbering foreign
    ones. The token itself still lacks lifecycle permission (boot logs a warning,
    harmless); upgrading it stays on the hardening list.

*(E0 and E1 are done — both proven on a real Colab T4, including E1's resume test.)*

## Then, by milestone

- **M3 · packing** — atomic vs resumable job classes, learned p90 estimates per
  (entrypoint, config, gpu-class), the `est × safety_factor` fit rule, resumable slices
  as filler, `submit_batch` packing preview, utilization metric. Gate E3: ≥85% util.
- ~~**M4 · budgets + watchdogs**~~ ✅ **code done (2026-07-20)** — caps enforced on
  provision/extend (abort-and-destroy on post-price breach), the watchdog trio
  checkpoint-then-stops via the cancel path, `confirm_cost` pre-flight; dashboard cards
  done 2026-07-22 (Money/Budgets on the overview, Gates on the run view, a sweep view
  with the cross-child band chart). Remaining: the **E4 proving run** on real hardware,
  label-scope caps.
- **M5 · science** — ~~sweeps~~ ✅ done 2026-07-20 (`submit_sweep` fan-out + concurrency +
  cross-seed aggregation). Remaining: panel gates evaluated from streamed metrics (needs
  the `eval` job kind), lazarus `load_checkpoint` + tokenizer-hash verification (the
  archive tier's stable checkpoint URLs are the handle it consumes), the first
  training-dynamics curve, Lambda driver. Gate E5.

## Feature candidates (functionality review, 2026-07-19)

A gap analysis of the built system, ranked within each group by value-to-effort. The
highest-value quick wins are already promoted into *Immediate next steps* above.

**chuk-compute: worker & wire substrate (direction, 2026-07-19) — see
`docs/specs/chuk-compute-spec.md`**

The join-anywhere worker + per-run telemetry directions are folded into a larger reframe: the
rig is a **compute fabric**, not a training system. Two new crates form a permanently
compute-generic substrate under the training-first control plane — `chuk-compute-wire`
(serde-only protocol) + `chuk-compute-worker` (join-anywhere daemon). Naming discipline: the
daemon is a **worker**, never an "agent" (reserved for LLM/agentic workloads that run *on* the
fabric); the word "train" must never appear in the wire or worker crate (a lexical CI grep can
enforce it). The workload model is batch-vs-service — one `service: Option<ServiceSpec>` +
`needs`/campaigns admits evals, benches, cells, agents, and RL loops with **zero new wire
messages**; training stays the product, every other workload earns its place by serving the
training loop. §12 fixes the experiment-vs-service rule and the CP-fork tripwires so the
agent/MCP-deployment platform never colonizes the rig. Sequencing (spec §11):

- **M1 — extract the substrate** ✅ **done** — `chuk-compute-wire` (serde-only generic protocol,
  lexical guard, ~99% cov) + `chuk-compute-worker` (domain-free executor, depends only on the wire
  crate). CP translates `RunSpec`→`Job` and interprets `Artifact` events back into checkpoints
  (lineage merge moved CP-side). **Parity proven** on the local demo — a train run completes with
  lineage-complete checkpoints, and the E1 resume path yields slices `[[0,10],[10,40]]`. CI runs the
  guards. Single-target build retained (M2 changes that).
- **M2 — target matrix + bootstrap** ✅ **done** — the CP serves `/agent/{triple}` + `.sha256`
  + `/agent/version` + `/install.sh` (allowlisted targets; retired the hardcoded
  `/agent/linux-x86_64`). One rustup-style `install.sh` (uname → triple → download + verify +
  exec) is the single bootstrap the Colab cell + Vast onstart wrap. CI matrix cross-builds all
  three targets (zigbuild + macOS). **Proven: the Mac joins via `curl <CP>/install.sh | sh`.**
  Follow-up: bake the aarch64-musl + darwin CI artifacts into the deployed image (serves x86_64
  today; the Mac builds locally / from CI).
- **M3 — persistent worker class** ✅ **done.** M3.1: long-lived revocable worker tokens
  (`cw_`, hashed at rest) bound to a stable id; a persistent token → `Persistent` class + that id
  in HelloAck, so a Mac keeps one identity across reconnects/restarts; no lease ⇒ never torn down.
  M3.2 **survive-disconnect**: the worker's job supervisor + replay outbox outlive a session, so a
  persistent worker keeps its job running across a dropped socket (or the CP restarting) and
  replays buffered events on reconnect, trimmed by a `HelloAck` high-water the CP dedups by; the CP
  doesn't requeue a persistent worker's live job. M3.3 **self-update**: a version-mismatched
  persistent worker downloads → verifies → atomically replaces itself → re-execs (leased workers
  just exit). **All three proven** (bounce-the-CP survive-disconnect; forced-version self-update).
  `WorkerClass` is an enum so destroying a persistent worker is unrepresentable.
- **M4 — `sys/*` telemetry sampler** ✅ **done (2026-07-20).** One sampler task streams `sys/*`
  over the existing Metric channel (out-of-band: no `job_id`, not outboxed) — GPU via `nvidia-smi`
  (the distributed worker is static musl and can't `dlopen` NVML, so a subprocess is the portable
  choice; degrades to absent GPU metrics, not zeros) + CPU/memory via `sysinfo`; macmon MPS once the
  Mac is on. The CP ingests host samples into a pruned `worker_samples` window (latest-per-worker on
  the fleet, per-key series for sparklines); the dashboard's **System** tab renders a graph per
  metric. macmon (Apple-Silicon GPU) + the OOM/thermal gates + packing-util/MFU are the follow-ups.
- **M4.5 — worker hardening** ⛔ **new, and it precedes M5 (2026-07-27).** Runner-sourced
  liveness, confirmed process reaping on cancel, free-VRAM in the heartbeat as an
  assignment gate, restart/assignment-timeout circuit breakers, self-drain for a worker
  that cannot clear its card, and a lease object for join-anywhere workers. Written up in
  full at the top of this file. Taken **before** M5 deliberately: service jobs multiply
  the number of long-lived things one worker supervises, and every failure in that table
  gets harder to see once a worker holds more than one.
- **M5 — service jobs** — `ServiceSpec` + registry + `needs` wiring + `Secret` env refs;
  LARQL-on-Mac as the first service, cell-runtime second.
- **M6 — campaigns + budgets** — `submit_campaign(template, matrix)` fan-out with CP-side spend
  budgets enforced at submit; the bench template's pinning gate (digest/seed in-spec).
- **M7 — first RL composition** — controller job + rollout campaign + cell-signed scoring
  against an existing train template. No new wire; RL is a composition.

Local enforcement stays worker-side (setsid process groups, SIGTERM→grace→SIGKILL, `kill_on_drop`,
wall enforced even with the control link down). Each milestone independently shippable, each proven
by a real workload (v11-scale run, tokenizer_bench campaign, broker eval). This **supersedes** the
individual "portable agent / telemetry" bullets; the related quick-win *Single-use join tokens* and
candidate *Requirements-aware assignment* / *generalized bootstrap* items feed into M2/M3.

**Spec gaps beyond the milestone headers**
- **`artifacts_in` is declared and never staged** (S, 2026-07-27) — the field is in
  `domain.rs`, in the MCP model, and accepted at `submit_run`, but `train_inputs`
  (`jobspec.rs`) only ever emits the code unit, the resume checkpoint and dataset shards.
  Staging it as a hash-verified `wire::InputArtifact` — the path datasets already take,
  cache and all — is a small change that deletes a copy-pasted base-fetch heredoc from
  every code unit that has one. See *Standardized training rigs*.
- **Requirements-aware assignment** (S–M) — `pump()` assigns the oldest queued run to any
  idle worker with no fit check; add `requirements {min_vram_gb, labels}` + priority so a
  16 GB job never lands on a T4. A de-risking down-payment on M3 packing.
- **`eval` job kind + `deck` artifact** (M) — only `Shell`/`Train` exist; panel gates and
  E3's eval decks are unbuildable without it. Prereq for the M5 science story.
- **Learned `est_minutes`** (M) — store p90 of prior wall-times per `(entrypoint,
  config_hash)` so packing's fit rule is real (§16 open question; skip gpu-class first).

**Operational hardening**
- **Outbox delivery is at-least-once, not idempotent** (S–M, 2026-07-19 review finding;
  **observed live 2026-07-22**: the first mirrored Colab run landed duplicate
  `introspect/act_norm/L0` result rows and a duplicate step-10 checkpoint artifact in the
  registry) — the durable outbox retries a failed attempt, but if the experiments-server
  actually committed the write and only the HTTP response was lost, the retry can
  duplicate a result row, or (for `create`) hit a slug conflict that `try_create`
  currently treats as just another failure rather than looking up the existing run and
  completing the attachment. Needs a stable per-event id carried in the outbox row and either a
  fetch-existing-on-conflict path for `create`, or an idempotency key the
  experiments-server dedups results/checkpoints against.
- **Multi-machine story** (L) — live agent sockets, the grant table, and idle timers are all
  in-process; >1 Fly machine needs sticky agent routing or Redis pubsub fan-out (the store
  module already flags this).
- **`/metrics` endpoint + structured request logging** (S) — only `/healthz` is exposed; the
  CP already holds queue depth, live leases, spend rate, orphan counts for a Prometheus surface.
- **Stream large objects** (M) — uploads buffer the whole body and the Drive proxy read pulls
  ~440 MB into RAM; the fs fallback + Drive proxy path should stream.
- **Provider timeouts/backoff + parallel teardown** (M) — the Vast client has no timeout/retry
  and the lease clock destroys+verifies serially inline, so one slow `destroy` stalls T-0 for
  every other expiring lease.
- **Agent durable buffering + seq/ack replay** (M–L) — logs/metrics are dropped while the CP is
  dark; a disk-backed outbound buffer + monotonic seq/ack makes "tolerate a dark CP" real.

**Product / UX**
- **Overview → drill-in screen hierarchy + a real-time telemetry tab** ✅ **done (2026-07-20).**
  The per-run view is now tabbed *progressive disclosure*: a light **Overview** (status strip +
  compact system gauges + last few events + recent-log tail, each drilling into its screen) plus
  dedicated **Training** (metrics chart + checkpoints), full **Logs**, full **Events**, and a
  **System** tab with a time-series graph per `sys/*` metric (GPU util / VRAM / temp / power / CPU /
  memory) over the retained window. The fleet table also shows live GPU-util per worker. Still open
  here: log search/filter/follow and a metrics explorer (pick/compare) — and **live push (SSE)**
  below so the detailed screens stream rather than 2s-poll.
- **Notifications** (S–M) — run complete/fail, gate trip, orphan kill, budget breach to a
  webhook/Slack/email sink; turns the rig from pull to push. Orphan kills only warn to the log today.
- **Live dashboard push (SSE)** (S–M) — the per-run view polls five endpoints every 2s; relay
  the already-streamed logs/metrics/`sys/*` over one SSE stream. Add a full historical-log view.
- **Submit-run / provision from the dashboard** (M) — it's read-only except teardown + access;
  an offers browser + submit form makes it usable without an MCP client.
- **Artifact & lineage browsing** (M–L) — `list_artifacts`/`artifact_lineage`/`register_artifact`
  ("what did this corpus contaminate"); the edges are latent in checkpoint `meta.json` but unindexed.
- **Multi-team scoping** (M) — `team_id` rides on users/keys but fleet/runs/spend ignore it; make
  runs/leases carry + filter by team to turn the scaffolding into real tenancy.
- **Cost preflight + `confirm_cost` on submit; Colab unit accounting** (S–M) — the spec's cost
  guardrails (§8): a shown estimate gate on submit, and Colab compute-units as their own currency.

**Integration depth**

*chuk-experiments-server pairing (from a 2026-07-19 architecture review). The framing: the
experiments-server owns the **research record** (what/why/concluded/evidence), the harness owns
**execution** (what ran, where, did it survive, checkpoints/cost). Keep the boundary
unmistakable — the harness reports **observations, never conclusions**.*
- **Distinct logical-run vs execution IDs** ✅ *done (2026-07-19) — supersedes ID #44.* The
  harness now mints `EXEC-YYYYMMDD-HHMMSS-NNNNN` execution ids (same store-backed 5-digit
  sequence, deliberately **not** the experiments-server's `RUN-…` shape), and a run carries an
  optional `experiment_ref` — the external parent reference to the logical `RUN-…` it realises.
  The reporting mirror uses it: with a ref it reports *into* that run (one-to-many intent→attempts)
  instead of minting a second run. `submit_run` (REST + MCP) takes `experiment_ref`; a shell probe
  is always unattached. *Still open (rec #3):* making the reference **required** on formal training
  jobs (vs the current opt-in), with an explicit scratch-run mode.
- **Durable reporting outbox** ✅ *done (2026-07-19).* Every mirror event (create/state/checkpoint/
  final-metric) is now persisted to a new `experiments_outbox` table (both SQLite and Postgres)
  before the first delivery attempt, instead of the old `tokio::spawn`-and-forget-on-failure shape.
  A failed attempt is recorded (`attempts`, `last_error`) and rescheduled with capped exponential
  backoff (30s → 1h ceiling, no give-up cutoff); `run_outbox_loop` sweeps due events every 30s.
  Real correctness fix along the way: a `state`/`checkpoint`/`result` event for a run whose `created`
  event hadn't landed yet used to silently no-op (`Ok(())`) — now it's a retryable failure, so it
  waits for `created` to land instead of being marked delivered without ever being sent. Verified
  live against a real local chuk-experiments-server (`experiments::live::
  outbox_recovers_after_experiments_server_was_unreachable`, `--ignored`): points a client at an
  unreachable address, confirms the event lands in the outbox instead of being lost, then replays it
  against a client pointed at the real server and confirms it's genuinely delivered.
- **Per-run attribution + per-user chuk-experiments-server key** ✅ *done (2026-07-19).* Both
  systems already have their own team/user model and self-service API-key issuance, so instead of
  one shared instance-wide `CHUK_EXPERIMENTS_API_KEY` mirroring every run under the same identity,
  each harness user can now link *their own* chuk-experiments-server key and have their mirrored
  runs attributed to it. `AuthContext` gained `owner_email` — always a real email (or the
  master-token sentinel) regardless of auth method, resolved from the already-fetched
  `ApiKeyInfo.created_by` for API-key calls rather than the bare key prefix `subject` carries.
  `runs.created_by` records who submitted each run; `users.experiments_api_key_encrypted` (new
  AES-256-GCM `crypto.rs` module, key from `CHUK_EXPERIMENTS_KEY_ENCRYPTION_KEY`) stores each user's
  linked key. `Experiments::bearer_for(run_id)` resolves the run's submitter's own key at mirror
  time, falling back to the shared default when any link in that chain is missing — the mirror
  never blocks or fails a run over this. New self-service `PUT`/`DELETE /api/me/experiments-key` +
  a dashboard card mirror the existing API-keys card's shape. Verified live
  (`experiments::live::bearer_for_prefers_the_submitting_users_own_linked_key`, `--ignored`) that
  resolution genuinely prefers the personal key over a working shared default. A real bug turned up
  in manual REST smoke-testing: `set_user_experiments_key` was `UPDATE`-only, so it silently no-oped
  (while still reporting success) for any caller with no pre-existing `users` row — true of the
  master-token sentinel, and of any first-time session sign-in before an admin grants them a role.
  Fixed as an upsert (defaulting a new row to `Role::Read`/the default team, never clobbering an
  existing role), and the master-token sentinel is now explicitly rejected by the link/unlink routes
  rather than silently accepted.
- **Required experiment reference on formal jobs** (S) — a `submit_run` for a formal experiment
  must carry an experiments-server experiment/run reference; keep an explicit *unattached scratch
  run* mode for quick probes.
- **One authoritative scheduler** (principle) — the **harness owns the real GPU execution queue**
  (it knows fit, resumability, lease headroom, budget); the experiments-server holds *intent*
  (planned → approved → dispatched → running → reported) and does not independently lease/schedule
  the same GPU work. Its generic `/v1/queue` stays available for simpler external harnesses (the
  opt-in pull mode below), but the direct pairing has one scheduler.
- **Native W&B logging** (M) — W&B is only a forwarded out-link today; the CP already ingests
  every metric batch, so creating a W&B run + streaming metrics is a natural add.
- **experiments-server pull mode** (M, narrowed 2026-07-20 — push is done, see
  `submit_run_from_experiment` above) — the harness itself polling `/v1/queue` and
  self-selecting eligible work, rather than being explicitly told (via
  `submit_run_from_experiment`) which experiments-server run to execute. An add-on that
  never replaces our own queue.
- **lazarus `load_checkpoint` + tokenizer-hash verify** (M, mostly lazarus-side) — the harness
  side is ready (stable resolver URLs + `tokenizer_hash` in meta); produces E5's first dynamics curve.
- **Lambda driver + generalized bootstrap** (M) — the `Provider` trait is clean; a Lambda driver
  plus a shared onstart/bootstrap generator makes adding providers uniform.

## Hardening backlog

Things we've hit or know are soft, roughly by priority:

- **Worker liveness and cancellation** — top of the list, and pulled out into its own
  section at the top of this file rather than left as bullets here, because the four
  failures share one cause and want one fix.
- ~~**R2 lifecycle rules**~~ ✅ set on the bucket (2026-07-21, via wrangler): `ckpt-hot/`
  expires 1 day, `ckpt-final/` 30 days — hot copies now genuinely auto-expire. Remaining
  nit: the CP's own S3 token still lacks bucket-lifecycle permission, so the boot-time
  apply warns AccessDenied (harmless — the rules are already live, and the apply now
  merges rather than replaces). Recreate the token with **Admin Read & Write** whenever
  convenient to let the CP self-manage them.
- **Code-unit build workflow** — `build_code_unit(local path)` only works against a local
  control plane (the deployed one can't see local files and has no git). Today's Colab
  path builds against a local CP pointed at the same R2 + Neon, then submits the sha. Add
  git-in-image + build-from-git-URL, or a signed tarball-upload endpoint.
- **Large-object robustness** — the `file:` backend and the CP's own `/api/blob` still
  buffer whole objects in memory; fine now that R2 is the default (presigned, bytes bypass
  the CP), but the fs fallback, code-unit puts, and Drive proxy reads should stream.
- **Live provider validation** — run the real Vast E2 (rent 15 min, hang the agent, prove
  destroy) and confirm the Vast driver against the live API.
- **Auth hardening** — RBAC (users/roles/teams + self-service scoped API keys) done;
  single-use provision join tokens done (2026-07-21). Remaining: periodic API-token
  rotation; retire the legacy static join token once dev flows use minted tokens;
  optional Cloudflare Access as an outer layer; scope upload grants tighter.
- ~~**Local debug worker rustls panic**~~ ✅ **fixed (2026-07-21).** Workspace feature
  unification left rustls 0.23 with both providers compiled in (aws-sdk-s3 wants
  aws-lc-rs, reqwest wants ring), so any workspace-built binary panicked at its first
  TLS handshake ("could not determine the process-level CryptoProvider"). Both binaries
  now pin ring explicitly at startup (`install_default`, before any TLS); single-package
  CI builds are unaffected either way. Proven: the full local mock loop runs again —
  provision → worker boots → joins with its bound `cj_` token → fleet connected.
- **Observability** — structured request logging, a `/metrics` endpoint, orphan/gate
  alerting beyond log lines.
- **Tests** — the ≥90% per-file line gate now holds across the **whole tree**, Rust and
  Python, with no allowlist (2026-07-25). Rust: the agent↔CP handshake + message loop
  driven over a real websocket against a real axum server, the lease state machine
  (clock, drain, T-0, reconcile, idle reaper) against a scriptable provider, and Drive /
  the experiments mirror / S3-R2 / Google sign-in against loopback fakes. Python (same
  day): `mcp/` went from **no tests at all** to 77 covering all 34 tools at 100% per
  file, driven against a loopback fake control plane so the assertions are on the REST
  calls really made; `introspect/` went from 17 tests **never run by CI** to 36 in a
  gated job, with `pulse.py` 89.5% → 96.3% (the untested paths were the ones a real
  trainer takes: `model.layers`/`lm_head` discovery and tuple-returning blocks, plus
  the crash-isolation promises). `scripts/check_coverage_py.py` is the Python gate;
  the `python` CI job runs both suites and `deploy` now needs it, since that deploy
  ships the hosted MCP app. Still outstanding:
  - A multi-worker scheduling integration test (packing/assignment under contention).
  - The live round-trip tests (Drive, R2 lifecycle, experiments-server) stay
    `#[ignore]`d in `tests.rs` siblings — CI can't hold their credentials, so they
    remain a manual step and are excluded from the coverage report rather than
    counted as gaps. (Postgres is the exception: `pg_live` is `#[ignore]`d but CI
    runs it against a throwaway `postgres:16` service, so the adapter is genuinely
    covered.)
  - Two real defects the Python gating surfaced, both now fixed: `register_gate` with
    an out-of-vocabulary action **raised straight out of the tool**, breaking the
    envelope pattern's "tools never raise" promise (it now returns a `bad_action`
    envelope naming the valid actions); and the MCP test suite inherited the repo's
    own `.env` through `client.py`'s import-time `load_dotenv()`, so an under-specified
    test would have pointed at the **production** control plane with a live token — an
    autouse fixture blanks both vars now. Same `.env`-autoload class of bug as the two
    caught during the chuk-datasets live proof.
