//! Protocol constants. Everything a message shape depends on numerically lives
//! here, named — no magic numbers scattered across the type definitions.

/// Wire protocol version exchanged in the handshake. Bumped **only** for
/// breaking changes; additive changes rely on serde defaults instead (see the
/// crate docs). The handshake rejects a worker whose version is below the
/// control plane's minimum.
pub const PROTOCOL_VERSION: u32 = 1;

/// Prefix for the bearer-authenticated REST API.
pub const API_PREFIX: &str = "/api";

/// Default seconds between SIGTERM and SIGKILL when a job is stopped — the
/// window a workload has to flush state before it is force-killed. Overridable
/// per job ([`crate::Job::term_grace_secs`]).
pub const DEFAULT_TERM_GRACE_SECS: u64 = 30;

/// Default seconds between system-telemetry samples. Overridable by the control
/// plane per worker ([`crate::TelemetryConfig::interval_secs`]).
pub const DEFAULT_TELEMETRY_INTERVAL_SECS: u64 = 5;

/// Namespace prefix for worker-sampled system metrics (GPU/CPU/memory/…), so
/// they never collide with a workload's own metric keys and the control plane
/// can group them. E.g. `sys/gpu_util`, `sys/ram_bytes`.
pub const SYS_METRIC_PREFIX: &str = "sys/";

// The `sys/*` keys themselves. These live in the wire crate rather than in the
// sampler because they are a two-sided vocabulary: the worker writes them and
// the control plane reads them (the assignment gate keys off
// [`SYS_GPU_MEM_UTIL`]). A key defined only on the producing side is a magic
// string on the consuming one.
//
// Utilisations are fractions in `[0, 1]`; byte counts are raw bytes;
// temperature is Celsius; power is watts.

/// Host CPU utilisation.
pub const SYS_CPU_UTIL: &str = "sys/cpu_util";
/// Host memory in use.
pub const SYS_MEM_USED_BYTES: &str = "sys/mem_used_bytes";
/// Host memory installed.
pub const SYS_MEM_TOTAL_BYTES: &str = "sys/mem_total_bytes";
/// Host memory in use as a fraction of installed.
pub const SYS_MEM_UTIL: &str = "sys/mem_util";
/// GPU compute utilisation.
pub const SYS_GPU_UTIL: &str = "sys/gpu_util";
/// VRAM in use, across all processes on the card — not just this worker's.
pub const SYS_GPU_MEM_USED_BYTES: &str = "sys/gpu_mem_used_bytes";
/// VRAM installed.
pub const SYS_GPU_MEM_TOTAL_BYTES: &str = "sys/gpu_mem_total_bytes";
/// VRAM in use as a fraction of installed. The control plane's occupied-card
/// check reads this one, because it needs no division and is absent (rather
/// than misleading) when the card reports no total.
pub const SYS_GPU_MEM_UTIL: &str = "sys/gpu_mem_util";
/// GPU temperature.
pub const SYS_GPU_TEMP_C: &str = "sys/gpu_temp_c";
/// GPU power draw.
pub const SYS_GPU_POWER_W: &str = "sys/gpu_power_w";

/// Placeholder the worker substitutes with a job's sandbox root wherever it
/// appears — in env values, command arguments, input destinations, output
/// globs, and the metrics file. It lets the control plane express
/// sandbox-relative paths without knowing the worker's filesystem, so a job
/// spec is portable across every worker that runs it.
pub const SANDBOX_PLACEHOLDER: &str = "${SANDBOX}";
