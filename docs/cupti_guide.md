# CUPTI Injection Collectors Guide

The Intra-Kernel Profiler CUPTI suite provides four **injection libraries** (`.so`) that collect
per-PC profiling data from any CUDA application — no source changes required.
They are loaded via `CUDA_INJECTION64_PATH` and write structured JSON output.

---

## Overview

```
Your CUDA App                Injection Library (.so)              Output
┌──────────────────┐        ┌──────────────────────────┐        ┌──────────────────────────┐
│                  │        │ CUDA_INJECTION64_PATH    │        │                          │
│  kernel<<<...>>> │───────▶│ hooks driver/runtime API │───────▶│  *_raw.json              │
│                  │        │ collects per-PC data     │        │  (structured JSON)       │
│                  │        │ writes JSON on exit      │        │                          │
└──────────────────┘        └──────────────────────────┘        └──────────────────────────┘
```

| Collector | `.so` | What it collects | Output |
|-----------|-------|-----------------|--------|
| **PC Sampling** | `ikp_cupti_pcsamp.so` | Per-PC sample counts + stall reasons | `pcsampling_raw.json` |
| **SASS Metrics** | `ikp_cupti_sassmetrics.so` | Per-PC hardware counters (instruction exec, threads, etc.) | `sassmetrics_raw.json` |
| **InstructionExecution** | `ikp_cupti_instrexec.so` | Per-PC thread counts + predication | `instrexec_raw.json` |
| **PM Sampling** | `ikp_cupti_pmsamp.so` | Device-wide counter time series per kernel (CUDA 12.6+) | `pmsamp_raw.<pid>.json` |

**Key advantage over `ncu`**: these collectors run as *injection libraries* — no replay,
no serialization, no `ncu` CLI overhead. Your application runs at (near) native speed.

---

## Prerequisites

- CUDA Toolkit with CUPTI (usually at `$CUDA_HOME/extras/CUPTI`)
- Some collectors require **admin/unrestricted profiling** privileges
  - On shared HPC clusters, PC sampling and InstructionExecution may return empty results with `CUPTI_ERROR_INSUFFICIENT_PRIVILEGES`
  - SASS metrics typically works even on restricted nodes
- Build the collectors: `make -C tools/cupti_region_profiler -j`

---

## Step 1: Build the Collectors

```bash
make -C tools/cupti_region_profiler -j
```

This produces four shared libraries:

```
tools/cupti_region_profiler/
├── ikp_cupti_pcsamp.so
├── ikp_cupti_sassmetrics.so
├── ikp_cupti_instrexec.so
└── ikp_cupti_pmsamp.so
```

## Step 2: Build a Target Kernel

Use any CUDA binary. A minimal example is provided:

```bash
cd examples/cupti
nvcc -O3 -std=c++17 -arch=sm_90a \
  minimal_cupti_target.cu -o minimal_cupti_target
```

The `cupti_target_kernel` performs FP32 multiply-add iterations — simple enough to profile,
complex enough to produce interesting stall distributions.

---

## Collector 1: PC Sampling (`ikp_cupti_pcsamp.so`)

PC sampling uses hardware counters to periodically snapshot which PC each warp is
executing and **why it stalled**. This is the single most useful profiling signal
for identifying bottlenecks.

### Run

```bash
CUDA_INJECTION64_PATH=../../tools/cupti_region_profiler/ikp_cupti_pcsamp.so \
IKP_CUPTI_PCSAMP_OUT=./pcsampling_raw.json \
IKP_CUPTI_PCSAMP_COLLECTION_MODE=serialized \
IKP_CUPTI_PCSAMP_KERNEL_REGEX=cupti_target_kernel \
IKP_CUPTI_PCSAMP_PERIOD=5 \
IKP_CUPTI_PCSAMP_MAX_PCS=10000 \
IKP_CUPTI_PCSAMP_MAX_RECORDS=0 \
IKP_CUPTI_PCSAMP_VERBOSE=1 \
./minimal_cupti_target --iters=20 --inner=4096
```

### Output Format (`pcsampling_raw.json`)

```json
{
  "tool": "ikp_cupti_pcsamp",
  "version": 1,
  "pid": 214283,
  "timestamp_ns": 1770842784959692972,
  "collection_mode": "serialized",
  "sampling_period": 5,
  "kernel_regex": "cupti_target_kernel",

  "stall_reason_table": [
    { "index": 0, "name": "smsp__pcsamp_sample_count" },
    { "index": 2, "name": "smsp__pcsamp_warps_issue_stalled_barrier" },
    { "index": 14, "name": "smsp__pcsamp_warps_issue_stalled_long_scoreboard" },
    ...
  ],

  "invocations": [
    {
      "invocation_uid": "ctx1-seq0",
      "context_uid": 1,
      "correlation_id": 131,
      "kernel_name": "cupti_target_kernel",
      "stream": 0,
      "grid": [4096, 1, 1],
      "block": [256, 1, 1],
      "selected": true
    }
  ],

  "ranges": [
    {
      "context_uid": 1,
      "range_id": 0,
      "total_samples": 52480,
      "dropped_samples": 0,
      "hardware_buffer_full": 0
    }
  ],

  "pc_records": [
    {
      "cubinCrc": 12345678,
      "pcOffset": 256,
      "functionIndex": 0,
      "functionName": "cupti_target_kernel",
      "correlationId": 131,
      "selected": true,
      "stall": [
        { "reasonIndex": 0, "samples": 1024 },
        { "reasonIndex": 14, "samples": 890 },
        { "reasonIndex": 16, "samples": 134 }
      ]
    }
  ],

  "warnings": []
}
```

### Key Fields

| Field | Description |
|-------|-------------|
| `stall_reason_table` | Maps `reasonIndex` → human-readable stall reason name |
| `pc_records[].pcOffset` | PC offset within the CUBIN — the join key with NVBit `pc2region` |
| `pc_records[].stall` | Per-stall-reason sample counts for this PC |
| `ranges[].total_samples` | Total samples collected in this range |
| `ranges[].dropped_samples` | Samples lost (hardware buffer overflow) |
| `invocations[].selected` | Whether this kernel matched the regex filter |

### Stall Reason Reference

The stall reason names follow NVIDIA's CUPTI naming convention. Here are the most
important ones for performance analysis:

| Stall Reason | What It Means | Optimization Hint |
|-------------|---------------|-------------------|
| `barrier` | Waiting at `__syncthreads()` or `bar.sync` | Reduce sync frequency; overlap work |
| `long_scoreboard` | Waiting for global/local memory load | Increase occupancy; prefetch; improve locality |
| `short_scoreboard` | Waiting for shared memory or L1 | Check bank conflicts; reduce smem pressure |
| `math_pipe_throttle` | Math pipe is full (good!) | This means compute-bound — the GPU is working |
| `lg_throttle` | Load/store unit is full | Memory-bound; reduce memory pressure |
| `mio_throttle` | Memory I/O pipe throttle | Memory subsystem saturated |
| `tex_throttle` | Texture/surface unit throttle | Texture cache pressure |
| `wait` | Waiting on `nanosleep` / warp-group arrive | Expected for warp-specialized kernels |
| `warpgroup_arrive` | Waiting for warp-group synchronization | Normal for WGMMA/TMA pipelines |
| `not_selected` | Eligible but not chosen by scheduler | Too many eligible warps; consider reducing occupancy |
| `no_instructions` | No valid instructions to issue | Usually after branch; may indicate I-cache miss |
| `sleeping` | Warp is explicitly sleeping | Expected for producer/consumer patterns |
| `drain` | Warp is being retired | Normal at kernel end |
| `imc_miss` | Instruction cache miss | Kernel code too large; reduce code footprint |
| `membar` | Waiting on memory barrier (`membar.gl`) | Reduce fence frequency |
| `branch_resolving` | Branch target being resolved | Reduce divergent branches |

**Tip**: `*_not_issued` variants mean the warp was stalled AND not even considered for
scheduling (vs. stalled but still in the eligible pool).

### Collection Modes

| Mode | Behavior | Use When |
|------|----------|----------|
| `serialized` | Samples collected per-kernel, barriers inserted | You want per-kernel isolation |
| `continuous` | Background sampling across kernel boundaries | Low overhead; long-running apps |

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `IKP_CUPTI_PCSAMP_ENABLE` | `1` | Enable/disable |
| `IKP_CUPTI_PCSAMP_OUT` | `pcsampling_raw.{pid}.json` | Output path |
| `IKP_CUPTI_PCSAMP_COLLECTION_MODE` | `serialized` | `serialized` or `continuous` |
| `IKP_CUPTI_PCSAMP_PERIOD` | `0` | Sampling period (GPU cycles between samples) |
| `IKP_CUPTI_PCSAMP_MAX_PCS` | `5000` | Max PC entries per collection |
| `IKP_CUPTI_PCSAMP_MAX_RECORDS` | `0` | Max total records (0 = unlimited) |
| `IKP_CUPTI_PCSAMP_KERNEL_REGEX` | all | Regex to filter kernel names |
| `IKP_CUPTI_PCSAMP_VERBOSE` | `0` | Verbosity (0–3) |
| `IKP_CUPTI_PCSAMP_SCRATCH_BUF_BYTES` | `0` | Scratch buffer size |
| `IKP_CUPTI_PCSAMP_HW_BUF_BYTES` | `0` | Hardware buffer size |
| `IKP_CUPTI_PCSAMP_DRAIN_EVERY_N` | `0` | Drain every N launches (continuous mode) |
| `IKP_CUPTI_PCSAMP_DRAIN_INTERVAL_MS` | `50` | Time-based drain interval |
| `IKP_CUPTI_PCSAMP_USE_START_STOP` | `0` | Per-kernel start/stop control |
| `IKP_CUPTI_PCSAMP_ACTIVITY_BUFFER_BYTES` | `1048576` | Activity buffer size |
| `IKP_CUPTI_PCSAMP_WORKER_SLEEP_MS` | `0` | Worker thread sleep interval (ms; 0 = busy poll) |
| `IKP_CUPTI_PCSAMP_DRAIN_RETRY_MS` | `0` | Retry interval for final drain (ms) |
| `IKP_CUPTI_PCSAMP_DRAIN_RETRY_ITERS` | `0` | Max retries for final drain |
| `IKP_CUPTI_PCSAMP_ENABLE_KERNEL_ACTIVITY` | 0 | Track kernel activity records (helps graph launches, but its instrumentation perturbs the samples) |

---

## Collector 2: SASS Metrics (`ikp_cupti_sassmetrics.so`)

SASS metrics provides **per-PC hardware counter values** — instruction execution counts,
thread-level execution, predication. Unlike PC sampling (statistical), SASS metrics
are **exact counts** via code patching.

### Run

```bash
CUDA_INJECTION64_PATH=../../tools/cupti_region_profiler/ikp_cupti_sassmetrics.so \
IKP_CUPTI_SASS_OUT=./sassmetrics_raw.json \
IKP_CUPTI_SASS_PROFILE=core \
IKP_CUPTI_SASS_LAZY_PATCHING=1 \
IKP_CUPTI_SASS_ENABLE_SOURCE=0 \
./minimal_cupti_target --iters=20 --inner=4096
```

### Metric Profiles

Metrics are defined in `tools/cupti_region_profiler/config/metrics_profiles.json`:

```json
{
  "profiles": {
    "core": ["smsp__sass_inst_executed"],
    "divergence": [
      "smsp__sass_inst_executed",
      "smsp__sass_thread_inst_executed",
      "smsp__sass_thread_inst_executed_pred_on"
    ],
    "memory": [
      "smsp__sass_inst_executed",
      "smsp__sass_inst_executed_op_global_ld",
      "smsp__sass_inst_executed_op_global_st",
      "smsp__sass_inst_executed_op_shared_ld",
      "smsp__sass_inst_executed_op_shared_st",
      "smsp__sass_sectors_mem_global",
      "smsp__sass_sectors_mem_global_ideal"
    ],
    "instruction_mix": [
      "smsp__sass_inst_executed",
      "smsp__sass_inst_executed_op_branch",
      "smsp__sass_inst_executed_op_global",
      "smsp__sass_inst_executed_op_shared",
      "smsp__sass_inst_executed_op_tma",
      "smsp__sass_inst_executed_op_shared_gmma",
      "smsp__sass_thread_inst_executed"
    ],
    "branch": [
      "smsp__sass_inst_executed_op_branch",
      "smsp__sass_thread_inst_executed_op_branch",
      "smsp__sass_branch_targets_threads_divergent",
      "smsp__sass_branch_targets_threads_uniform"
    ]
  }
}
```

| Profile | Metrics | Use Case |
|---------|---------|----------|
| `core` | Instruction execution count | Basic hotspot analysis |
| `divergence` | Inst executed + thread counts + pred-on | Divergence/predication analysis |
| `memory` | Global/shared loads/stores + sector counts | Memory efficiency, coalescing |
| `instruction_mix` | Branch, global, shared, TMA, WGMMA counts | Instruction class breakdown |
| `branch` | Branch targets: divergent vs uniform | Branch divergence analysis |

To discover all available metrics on your GPU:

```bash
IKP_CUPTI_SASS_LIST=1 \
CUDA_INJECTION64_PATH=../../tools/cupti_region_profiler/ikp_cupti_sassmetrics.so \
./minimal_cupti_target
```

On GH200 (sm_90), this lists 60 metrics including TMA and WGMMA-specific counters.

### Output Format (`sassmetrics_raw.json`)

Real output from `cupti_target_kernel` (1M threads, 4096 inner iterations, `core` profile):

```json
{
  "tool": "ikp_cupti_sassmetrics",
  "version": 1,
  "pid": 1575772,
  "timestamp_ns": 1774293411079535150,
  "metrics_profile": "core",
  "metrics_json": ".../tools/cupti_region_profiler/config/metrics_profiles.json",
  "lazy_patching": true,
  "per_launch": false,
  "enable_source": false,

  "invocations": [
    {
      "invocation_uid": "ctx1-seq0",
      "context_uid": 1,
      "correlation_id": 1,
      "kernel_name": "cupti_target_kernel",
      "stream": 0,
      "grid": [4096, 1, 1],
      "block": [256, 1, 1],
      "shared_mem_bytes": 0,
      "selected": true
    }
  ],

  "records": [
    {
      "cubinCrc": 602204138,
      "functionIndex": 0,
      "functionName": "cupti_target_kernel",
      "pcOffset": 0,
      "correlationId": 0,
      "metrics": { "smsp__sass_inst_executed": 32768 }
    },
    {
      "cubinCrc": 602204138,
      "functionIndex": 0,
      "functionName": "cupti_target_kernel",
      "pcOffset": 288,
      "correlationId": 0,
      "metrics": { "smsp__sass_inst_executed": 134217728 }
    }
  ],

  "warnings": []
}
```

**Note:** Each metric is collected in a separate instrumentation pass. When using
multi-metric profiles (like `divergence`), records appear N times per PC (once per
metric). Merge records by `pcOffset` to get the full picture for each instruction.

### Key Fields

| Field | Description |
|-------|-------------|
| `records[].pcOffset` | PC offset — join key with NVBit `pc2region` |
| `records[].metrics` | Map of metric name → exact counter value |
| `records[].source` | Optional source file/line (requires `ENABLE_SOURCE=1`) |
| `metrics_profile` | Which profile from `metrics_profiles.json` was used |

### Interpreting Results

Real analysis of `cupti_target_kernel` with `divergence` profile (24 unique PCs, 72 raw records):

```
=== Merged by pcOffset (24 unique PCs) ===
  PC=0x0000  warp_inst=     32,768  thread_inst=   1,048,576  pred_on=   1,048,576  active=1.0000  pred_on=1.0000
  PC=0x0070  warp_inst=     32,768  thread_inst=   1,048,576  pred_on=           0  active=1.0000  pred_on=0.0000  ← predicated branch
  PC=0x0120  warp_inst=134,217,728  thread_inst=4,294,967,296  pred_on=4,294,967,296  active=1.0000  pred_on=1.0000  ← hot loop body
  PC=0x0150  warp_inst=134,217,728  thread_inst=4,294,967,296  pred_on=4,293,918,720  active=1.0000  pred_on=0.9998  ← conditional store

=== Aggregate (all 20 iters × 1M threads) ===
  Total warp instructions:          537,526,272
  Total thread instructions:     17,200,840,704
  Thread instructions (pred on): 17,197,694,976
  Overall active ratio:          1.0000 (fully converged)
  Overall pred-on ratio:         0.9998 (negligible predication)
```

Insights:
- 4 PCs dominate (the inner FP32 loop body), each executing 134M warp instructions
- `active_ratio=1.0` everywhere — no branch divergence (uniform kernel)
- PC 0x0150 has `pred_on=0.9998` — the `if (idx < n)` guard for the final store

### Available Metrics (sm_90 / GH200)

| Metric | Description |
|--------|-------------|
| `smsp__sass_inst_executed` | Total warp-level instruction executions |
| `smsp__sass_thread_inst_executed` | Total thread-level instruction executions |
| `smsp__sass_thread_inst_executed_pred_on` | Thread executions where predicate was ON |
| `smsp__sass_inst_executed_op_global_ld/st` | Global load/store instruction count |
| `smsp__sass_inst_executed_op_shared_ld/st` | Shared memory load/store count |
| `smsp__sass_inst_executed_op_tma_ld/st` | TMA load/store instruction count |
| `smsp__sass_inst_executed_op_shared_gmma` | WGMMA (Tensor Core) instruction count |
| `smsp__sass_inst_executed_op_branch` | Branch instruction count |
| `smsp__sass_sectors_mem_global` | Actual global memory sectors transferred |
| `smsp__sass_sectors_mem_global_ideal` | Ideal sectors (perfectly coalesced) |
| `smsp__sass_branch_targets_threads_divergent` | Branch targets with divergent threads |
| `smsp__sass_branch_targets_threads_uniform` | Branch targets with uniform threads |

**Memory coalescing ratio** per PC:

```
coalescing = sectors_mem_global_ideal / sectors_mem_global
```

A ratio of 1.0 means perfectly coalesced; less than 1.0 indicates wasted memory transactions.

**Divergence ratio** per PC (merge records by pcOffset first):

```
divergence = 1.0 - (thread_inst_executed_pred_on / (inst_executed × 32))
```

A ratio of 0 means fully converged (all 32 threads active); close to 1 means
maximally diverged.

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `IKP_CUPTI_SASS_ENABLE` | `1` | Enable/disable |
| `IKP_CUPTI_SASS_OUT` | `sassmetrics_raw.{pid}.json` | Output path |
| `IKP_CUPTI_SASS_PROFILE` | `core` | Profile name from `metrics_profiles.json` |
| `IKP_CUPTI_SASS_METRICS_JSON` | auto (next to `.so`) | Path to metrics profile JSON |
| `IKP_CUPTI_SASS_LAZY_PATCHING` | `1` | Inject instrumentation on-demand |
| `IKP_CUPTI_SASS_PER_LAUNCH` | `0` | Isolate metrics per kernel launch |
| `IKP_CUPTI_SASS_PER_LAUNCH_SYNC` | `0` | Use `cuCtxSynchronize` boundaries (high overhead) |
| `IKP_CUPTI_SASS_ENABLE_SOURCE` | `0` | Include source file/line info |
| `IKP_CUPTI_SASS_MAX_RECORDS` | `0` | Max records (0 = unlimited) |
| `IKP_CUPTI_SASS_MAX_CUBIN_BYTES` | `536870912` | CUBIN cache cap (512 MB) |
| `IKP_CUPTI_SASS_KERNEL_REGEX` | all | Regex filter (requires `PER_LAUNCH=1`) |
| `IKP_CUPTI_SASS_LIST` | `0` | List available metrics and exit |
| `IKP_CUPTI_SASS_LIST_OUT` | stdout | Where to write metric list |
| `IKP_CUPTI_SASS_METRICS` | (none) | Comma-separated metric names to override profile selection |
| `IKP_CUPTI_SASS_ACTIVITY_BUFFER_BYTES` | `1048576` | CUPTI activity buffer size (bytes; min 4096) |

### Walkthrough: All Profiles on `cupti_target_kernel`

Real results from profiling `cupti_target_kernel` (1M threads, 4096 inner iterations of `x = x * 1.00001f + 0.00001f`):

**Memory profile** — coalescing analysis:

```
smsp__sass_inst_executed:         537,526,272
smsp__sass_inst_executed_op_global_st:  32,768     (1M threads × 1 store each ÷ 32 = 32K warps)
smsp__sass_sectors_mem_global:        131,072     (32K warps × 4 sectors per warp)
smsp__sass_sectors_mem_global_ideal:  131,072     ← matches actual → perfectly coalesced
coalescing_ratio: 1.0000
```

**Branch profile** — zero divergence:

```
smsp__sass_inst_executed_op_branch:           134,250,496
smsp__sass_branch_targets_threads_uniform:    134,250,496  ← all branches are uniform
smsp__sass_branch_targets_threads_divergent:            0  ← no divergence
```

**Instruction mix profile** — 25% branches, 75% ALU:

```
smsp__sass_inst_executed:            537,526,272  (total)
smsp__sass_inst_executed_op_branch:  134,250,496  (25.0% — loop back-edge)
smsp__sass_inst_executed_op_global:       32,768  ( 0.0% — single store per thread)
smsp__sass_thread_inst_executed:  17,200,840,704  (32× warp count = all threads active)
```

---

## Collector 3: InstructionExecution (`ikp_cupti_instrexec.so`)

InstructionExecution provides **exact execution counts and thread participation**
for every dynamic instruction. This is the most direct way to measure branch
divergence and predication effects.

### Run

```bash
CUDA_INJECTION64_PATH=../../tools/cupti_region_profiler/ikp_cupti_instrexec.so \
IKP_CUPTI_INSTREXEC_OUT=./instrexec_raw.json \
IKP_CUPTI_INSTREXEC_KERNEL_REGEX=cupti_target_kernel \
IKP_CUPTI_INSTREXEC_MAX_RECORDS=0 \
./minimal_cupti_target --iters=20 --inner=4096
```

### Output Format (`instrexec_raw.json`)

```json
{
  "tool": "ikp_cupti_instrexec",
  "version": 1,
  "pid": 214283,
  "timestamp_ns": 1770842784959692972,

  "invocations": [
    {
      "invocation_uid": "ctx1-seq0",
      "kernel_name": "cupti_target_kernel",
      "grid": [4096, 1, 1],
      "block": [256, 1, 1],
      "selected": true
    }
  ],

  "records": [
    {
      "cubinCrc": 12345678,
      "functionId": 0,
      "functionIndex": 0,
      "functionName": "cupti_target_kernel",
      "pcOffset": 256,
      "correlationId": 131,
      "threadsExecuted": 33554432,
      "notPredOffThreadsExecuted": 33554432,
      "executed": 1048576,
      "source": {
        "file": "minimal_cupti_target.cu",
        "line": 15
      }
    }
  ],

  "warnings": []
}
```

### Key Fields

| Field | Description |
|-------|-------------|
| `executed` | Warp-level execution count for this PC |
| `threadsExecuted` | Total threads that reached this PC |
| `notPredOffThreadsExecuted` | Threads where the predicate was ON (actually executed) |
| `source` | Source file/line mapping |

### Divergence Analysis

For each instruction:

```
active_thread_ratio = threadsExecuted / (executed × 32)
predication_ratio   = notPredOffThreadsExecuted / threadsExecuted
effective_ratio     = notPredOffThreadsExecuted / (executed × 32)
```

| Ratio | Value | Meaning |
|-------|-------|---------|
| `active_thread_ratio` | 1.0 | All 32 threads reach this instruction |
| `active_thread_ratio` | 0.5 | Only 16/32 threads active (branch divergence) |
| `predication_ratio` | 1.0 | No predicated-off threads |
| `predication_ratio` | 0.5 | Half the threads are predicated off |

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `IKP_CUPTI_INSTREXEC_ENABLE` | `1` | Enable/disable |
| `IKP_CUPTI_INSTREXEC_OUT` | `instrexec_raw.{pid}.json` | Output path |
| `IKP_CUPTI_INSTREXEC_BUFFER_BYTES` | `1048576` | Activity buffer size |
| `IKP_CUPTI_INSTREXEC_MAX_RECORDS` | `0` | Max records (0 = unlimited) |
| `IKP_CUPTI_INSTREXEC_KERNEL_REGEX` | all | Regex to filter kernels |
| `IKP_CUPTI_INSTREXEC_ALLOW_CORRID0` | `0` | Include records with unknown correlationId |

---

## Collector 4: PM Sampling (`ikp_cupti_pmsamp.so`)

PM sampling periodically snapshots **device-wide performance-monitor counters** (SM activity,
IPC, tensor/FMA pipe utilization, DRAM and L2 throughput, ...) into a hardware buffer. Each
sample covers an interval `[start_ns, end_ns]` and holds one value per metric for that interval,
so the result is a **time series of the whole GPU while your kernel runs**: you can see phases
(memory-bound prologue, compute-bound main loop, tail), not only kernel averages. It is not per
PC and not per SM; use SASS metrics / PC sampling for that, and the IKP trace macros for
per-warp region timing (the summarizer can overlay both, see below).

Requirements: CUPTI with `cupti_pmsampling.h` / `cupti_profiler_host.h` (CUDA 12.6+; tested with
CUDA 13.2, CUPTI API 130201), a Turing or newer GPU (the `gpu_time` trigger needs GA10x or newer,
not GA100), and permission to use profiling counters (`CUPTI_ERROR_INSUFFICIENT_PRIVILEGES`
otherwise; the collector then writes an empty result with a warning and the app keeps running).

### Windowing modes

| Mode | `IKP_CUPTI_PMSAMP_MODE` | How it works | Use it for |
|------|-------------------------|--------------|------------|
| **kernel** (default) | `kernel` | For each selected launch: `cuCtxSynchronize`, start sampling, launch, `cuCtxSynchronize`, stop, decode. A capture's samples belong to exactly one launch (or one `cuGraphLaunch`). | Clean per-kernel time series, short kernels, small intervals |
| **process** | `process` | Start sampling at the first launch, keep it running until exit; a decode thread drains the hardware buffer every `IKP_CUPTI_PMSAMP_DECODE_MS`. Afterwards each selected kernel activity record becomes a capture with the samples overlapping `[start - margin, end + margin]`. | Whole-application timelines, many kernels, no serialization |

Kernel mode serializes the captured launches (and blocks other threads' launches while a window
is open), so kernel *durations* are unaffected but the application runs slower: every captured
launch pays the host-side decode (see Limits). Use `IKP_CUPTI_PMSAMP_SKIP` /
`IKP_CUPTI_PMSAMP_MAX_CAPTURES` to capture only a few warmed-up launches. Process mode adds no
synchronization, but its sustainable sample rate is bounded by the host decode speed.

Kernel start/end times come from CUPTI kernel activity records (`CONCURRENT_KERNEL`), joined to
captures by correlation id. Grid/block/shared memory come from the launch callback.

### Run

```bash
# One kernel, default metrics, 1 us interval, skip 3 warm-up launches, capture 2
CUDA_INJECTION64_PATH=tools/cupti_region_profiler/ikp_cupti_pmsamp.so \
IKP_CUPTI_PMSAMP_OUT=./pmsamp.json \
IKP_CUPTI_PMSAMP_KERNEL_REGEX=my_kernel IKP_CUPTI_PMSAMP_SKIP=3 IKP_CUPTI_PMSAMP_MAX_CAPTURES=2 \
./your_app
python3 scripts/ikp_pmsamp_summarize.py pmsamp.json --buckets 20

# Short kernel: few metrics allow a 100 ns interval
IKP_CUPTI_PMSAMP_METRICS=dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__cycles_active.avg.pct_of_peak_sustained_elapsed \
IKP_CUPTI_PMSAMP_INTERVAL=100 ...

# Whole process timeline (100 us default interval)
IKP_CUPTI_PMSAMP_MODE=process IKP_CUPTI_PMSAMP_DUMP_ALL=1 ...

# What can be sampled on this GPU (also checks the requested set fits one pass)
CUDA_INJECTION64_PATH=.../ikp_cupti_pmsamp.so IKP_CUPTI_PMSAMP_LIST=1 IKP_CUPTI_PMSAMP_OUT=list.json ./your_app
```

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `IKP_CUPTI_PMSAMP_OUT` | `pmsamp_raw.<pid>.json` | Output path |
| `IKP_CUPTI_PMSAMP_MODE` | `kernel` | `kernel` (per-launch windows) or `process` (continuous) |
| `IKP_CUPTI_PMSAMP_METRICS` | 12 Hopper metrics (below) | Comma list of metric names with rollups (e.g. `dram__throughput.avg.pct_of_peak_sustained_elapsed`). Metrics that are unknown or would need a second pass are dropped (listed in `dropped_metrics` and `warnings`). |
| `IKP_CUPTI_PMSAMP_LIST` | `0` | `1`: print/write the base metrics available for PM sampling, the chip's single-pass sets (`TriageCompute` on GH100) and which requested metrics fit one pass; no collection |
| `IKP_CUPTI_PMSAMP_TRIGGER` | `time` | `time` (interval in ns of GPU time) or `sysclk` (interval in sys-clock cycles) |
| `IKP_CUPTI_PMSAMP_INTERVAL` | `1000` (kernel) / `100000` (process) | Sampling interval (ns or cycles); sysclk defaults are 2x |
| `IKP_CUPTI_PMSAMP_KERNEL_REGEX` | all | `std::regex` search on the kernel name (mangled in kernel mode, as in the launch callback) |
| `IKP_CUPTI_PMSAMP_SKIP` | `0` | Skip the first N selected launches (kernel mode) / kernel records (process mode) |
| `IKP_CUPTI_PMSAMP_MAX_CAPTURES` | `64` | Stop capturing after N captures |
| `IKP_CUPTI_PMSAMP_GRAPHS` | `1` without regex, `0` with regex | Kernel mode: window each `cuGraphLaunch` (all kernels of the graph form one capture) |
| `IKP_CUPTI_PMSAMP_SYNC` | `1` | Kernel mode: synchronize the context before starting a window (no foreign work in the window) |
| `IKP_CUPTI_PMSAMP_HW_BUFFER_BYTES` | `536870912` | Hardware (device-side) buffer size |
| `IKP_CUPTI_PMSAMP_COUNTER_DATA_MB` | `512` | Host memory budget for the decode image; samples per decode pass = budget / bytes-per-sample (kernel mode: the max samples per window) |
| `IKP_CUPTI_PMSAMP_COUNTER_DATA_SAMPLES` | derived | Explicit samples per decode pass (overrides the budget) |
| `IKP_CUPTI_PMSAMP_MAX_SAMPLES` | `2000000` | Cap on samples kept in memory/output (later samples dropped with a warning) |
| `IKP_CUPTI_PMSAMP_DECODE_MS` | `5` | Process mode: decode-thread period |
| `IKP_CUPTI_PMSAMP_DECODE_DURING_KERNEL` | `0` | Kernel mode: also decode while a window is open (only useful for long kernels with cheap metric sets) |
| `IKP_CUPTI_PMSAMP_APPEND` | `oldest` | Hardware buffer when full: `oldest` (keep the beginning; CUPTI reports an error, the window loses its samples, the sampler is recreated) or `latest` (overwrite; keeps the end) |
| `IKP_CUPTI_PMSAMP_MARGIN_NS` | `2 x interval` | Process mode: samples within this margin around a kernel are attached to it |
| `IKP_CUPTI_PMSAMP_DUMP_ALL` | `0` | Also write every sample (`timeline`) and every kernel record (`all_kernels`) |
| `IKP_CUPTI_PMSAMP_CLOCK_CALIB` | `1` | Launch a 1-thread probe kernel to calibrate `%globaltimer` against CUPTI time (see Clocks) |
| `IKP_CUPTI_PMSAMP_EXIT_TIMEOUT_MS` | `10000` | Deadline for stopping/draining the sampler at exit; on timeout the output is written with the samples decoded so far |
| `IKP_CUPTI_PMSAMP_DISABLE_AT_EXIT` | `0` | Call `cuptiPmSamplingDisable` at exit (off: it hung in PyTorch processes and corrupted the heap with Triton on CUDA 13.2) |
| `IKP_CUPTI_PMSAMP_VERBOSE` | `0` | Log setup and finalize steps to stderr |
| `IKP_CUPTI_PMSAMP_ENABLE` | `1` | `0` disables the collector |

### Default Metrics (GH100 / H100 / H200)

All twelve fit one PM-sampling pass on GH100 (verified with config creation; `IKP_CUPTI_PMSAMP_LIST=1`):

| Metric | Summarizer label | Meaning |
|--------|------------------|---------|
| `sm__cycles_active.avg.pct_of_peak_sustained_elapsed` | `sm_act%` | SMs busy (any resident warp) |
| `sm__inst_executed_realtime.avg.per_cycle_active` | `ipc` | Warp instructions per active cycle per SM (max 4) |
| `sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed` | `tensor%` | Tensor pipe (HMMA/GMMA) utilization |
| `dram__throughput.avg.pct_of_peak_sustained_elapsed` | `dram%` | DRAM bandwidth utilization |
| `dram__read_throughput.avg.pct_of_peak_sustained_elapsed` | `dram_rd%` | DRAM read |
| `dram__write_throughput.avg.pct_of_peak_sustained_elapsed` | `dram_wr%` | DRAM write |
| `lts__throughput_realtime.avg.pct_of_peak_sustained_elapsed` | `l2%` | L2 throughput |
| `lts__t_sector_throughput_realtime.avg.pct_of_peak_sustained_elapsed` | `l2_sect%` | L2 sector throughput |
| `lts__average_t_sector_hit_rate_realtime.pct` | `l2_hit%` | L2 hit rate (coarse: 0/50/100 per slice at short intervals) |
| `sm__warps_active_realtime.avg.pct_of_peak_sustained_active` | `warps%` | Achieved occupancy |
| `sm__inst_executed_pipe_fmaheavy_realtime.avg.pct_of_peak_sustained_active` | `fmaH%` | FMA (heavy) pipe utilization |
| `sm__inst_executed_pipe_alu_realtime.avg.pct_of_peak_sustained_active` | `alu%` | ALU pipe utilization |

Not usable for PM sampling on GH100 (rejected by config creation): `sm__throughput` (19 passes),
`lts__throughput` (4 passes; use `lts__throughput_realtime`), `smsp__inst_executed_realtime.*`,
`sm__pipe_tensor_op_gmma_cycles_active_realtime.*`. Prefer `*_realtime` counters; the
`TriageCompute` single-pass set from `IKP_CUPTI_PMSAMP_LIST=1` lists what Nsight samples together.
`sm__pipe_shared_cycles_active_realtime` duplicates `tensor%` on Hopper (shared FP16/tensor pipe).

### Output Format (`pmsamp_raw.json`)

```json
{
  "tool": "ikp_cupti_pmsamp", "version": 1, "pid": 868611, "timestamp_ns": 1796411843645318263,
  "chip": "GH100", "devices": [0], "mode": "kernel",
  "trigger": "gpu_time", "interval": 1000, "interval_unit": "ns", "append_mode": "keep_oldest",
  "hw_buffer_bytes": 536870912, "counter_data_samples": 10028,
  "kernel_regex": "fma", "sync_before": true, "margin_ns": 2000,
  "metrics": ["sm__cycles_active.avg.pct_of_peak_sustained_elapsed", "..."],
  "dropped_metrics": [],
  "kernel_timestamps": "cupti_activity",
  "clock": {
    "pm_samples_and_kernels": "cupti_time",
    "calibrations": [{"cupti_start_ns": 1796410100613848862, "cupti_end_ns": 1796410100613849630,
                      "globaltimer_first": 1796410087775122880, "globaltimer_last": 1796410087775122880,
                      "offset_lo_ns": 12838725982, "offset_hi_ns": 12838726750}],
    "globaltimer_to_cupti_offset_ns": 12838726366, "offset_uncertainty_ns": 384, "offset_spread_ns": 1304
  },
  "stats": {"samples_total": 22002, "samples_dropped": 0, "hw_overflow_events": 0, "decode_passes": 3,
            "decode_errors": 0, "sampler_resets": 0, "decode_host_ms": 851.5, "eval_host_ms": 773.8,
            "counter_data_bytes_per_sample": 53532, "counter_data_full_passes": 0,
            "anomalous_samples_dropped": 3, "kernel_activity_records": 9, "captures": 3, "...": 0},
  "captures": [{
    "capture_id": 1, "kernel": "_Z10fma_kernelPffiP6Stamps", "api": "cuLaunchKernel", "is_graph": false,
    "correlation_id": 7, "device": 0,
    "launch": {"grid": [528,1,1], "block": [256,1,1], "shared_mem_bytes": 0, "stream": 0},
    "window_start_ns": 1796410101236551000, "window_end_ns": 1796410101901667000,
    "kernel_start_ns": 1796410101302812000, "kernel_end_ns": 1796410101309898000,
    "globaltimer_to_cupti_offset_ns": 12838726102,
    "hw_overflow": 0, "counter_data_full": false, "start_call_ns": 480000, "stop_call_ns": 529300000,
    "kernels": [{"name": "...", "correlation_id": 7, "start_ns": 0, "end_ns": 0, "grid": [528,1,1], "block": [256,1,1],
                 "static_smem": 0, "dynamic_smem": 0, "registers": 32, "device_id": 0, "stream_id": 7}],
    "samples": [{"start_ns": 1796410101302811232, "end_ns": 1796410101302812224,
                 "values": {"sm__cycles_active.avg.pct_of_peak_sustained_elapsed": 99.98, "...": 0}}]
  }],
  "warnings": []
}
```

- `kernel_start_ns`/`kernel_end_ns`: min/max over `kernels[]` (CUPTI activity); a graph capture
  lists every kernel of the graph launch (`graph_id`, `graph_node_id`).
- `samples` (kernel mode): every sample of the window, including idle time before/after the
  kernel; filter by the kernel window (the summarizer does). Samples are non-overlapping and
  contiguous.
- `window_*` are host-side CUPTI timestamps around start/stop; `start_call_ns`/`stop_call_ns` are
  the host time spent starting and stopping+decoding.
- `hw_overflow` > 0: the hardware buffer overflowed in this window (samples lost);
  `counter_data_full`: the window had more samples than the decode image holds.

### Clocks: PM samples, CUPTI kernel records and `%globaltimer`

Measured on H200 (driver 615.71, CUDA 13.2) with a kernel that stores `%globaltimer` at its
start/phase switch/end:

- **PM sample timestamps and CUPTI kernel activity timestamps are on the same clock** ("CUPTI
  time": GPU timestamps converted by CUPTI to its CPU-normalized base). The SM-active edge of the
  samples matches the activity start/end to within one sample (< 1 us at a 1 us interval).
- **CUPTI time is not raw `%globaltimer`**: `cupti = globaltimer + X`, with X between 4.07 s and
  12.8 s in different runs (per process), so IKP traces cannot be compared with PM samples
  directly.
- The collector therefore launches a 1-thread probe kernel (from PTX) that reads `%globaltimer`
  at its first and last instruction; its activity record bounds X to
  `[start - gt_first, end - gt_last]`, a ~0.7 us wide interval (reported as
  `offset_uncertainty_ns` ~ 340 ns). X drifts by about 1 us per second of run time, so the
  collector probes at setup, after every kernel-mode window (first 256) and at exit, and writes a
  time-interpolated `globaltimer_to_cupti_offset_ns` per capture.
- `%globaltimer` resolution on H200 is 32 ns (same with and without the collector); PM sample
  timestamps are quantized to 32 ns as well.
- `HostSession::write_trace` now records `otherData.ikp_base_globaltimer`, so
  `ikp_pmsamp_summarize.py --ikp-trace` can convert trace times to CUPTI time:
  `cupti = base + ts/scale + X`.

### Summarizer: `scripts/ikp_pmsamp_summarize.py`

```bash
python3 scripts/ikp_pmsamp_summarize.py pmsamp.json [--capture N] [--kernel REGEX] [--buckets 16] \
    [--series-metrics dram%,tensor%] [--ikp-trace trace.json] [--align auto|clock|kernel-start|none] [--json out.json]
```

Per capture: kernel duration, number of samples overlapping / fully inside the kernel, per-metric
mean / max / time-weighted average over the kernel window (weights = overlap with the kernel),
and a bucketed time series. With `--ikp-trace` it places the IKP trace on the CUPTI clock (probe
calibration; `--align kernel-start` aligns the first trace event to the kernel start when no
calibration exists) and prints, per IKP region, the metrics weighted by how much warp time that
region spends in each sample, plus a per-sample view with the dominant region.

### Per-region attribution: `scripts/ikp_pmsamp_regions.py`

The summarizer's overlay weights each sample by the warp time of a region. That mixes the regions that run at
the same time, and it trusts the probe calibration (+-0.4 us) for the clock. `ikp_pmsamp_regions.py` attributes
the samples of one launch to the regions of an IKP trace of the same launch, with a model and an uncertainty:

```bash
python3 scripts/ikp_pmsamp_regions.py pmsamp.json trace.json --json regions.json [--trace-out pm_trace.json]
```

- **Activity.** Every warp is in its innermost open region at any time, or in `<unmarked>` while its CTA runs,
  so the regions partition the warp time. Per sample window, `warps[r]` is the average number of warps in
  region r (exact integrals of the trace, not a per-sample guess).
- **Model.** For a counter that adds up over concurrent work (`.sum` counters such as `dram__bytes_read.sum`,
  `*.pct_of_peak_sustained_elapsed`, `*.per_cycle_elapsed`, `*.per_second`):
  `counter(t) = sum_r rate_r * warps_r(t)`, `rate_r >= 0`, fitted to all samples by non-negative least squares
  (samples weighted by length). Each sample is then split by `rate_r * warps_r(t)`, so the attributed values
  add up exactly to what PM sampling measured. Per region and metric: `value` (the metric while the region runs,
  scaled to the kernel's average warps: what the GPU would show if only this region ran), `total` (counters,
  e.g. bytes) or `share`, `stderr` (standard error of `value` from the fit), `overlap` (the summarizer's
  warp-time-weighted mean, for comparison), and per metric the fit's `r2`. Ratios (hit rates,
  `per_cycle_active`, `pct_of_peak_sustained_active`) do not add up; they get the warp-time-weighted mean only.
- **Clock.** `--align regions` (default when `sm__cycles_active.avg...` was sampled) first shifts the samples
  around the probe calibration so that the sampled SM activity at the end of the kernel matches the one that
  the CTA lifetimes predict (`otherData.cta_spans` `[[block, sm, start, end]]`, else first to last event of
  each block; also reports `sm_count_estimate`, which must be the number of SMs). Only the end: a CTA counts as
  active some 500 ns before its first instruction, so the start edge gave shifts 450-550 ns later on GH200.
  Then it refines the shift, and fits a lag per metric (`lag_ns` in `fit`: tensor counters lag the warps by
  about 250 ns, DRAM reads lead the end of a load region), so that the regions explain the counters best. Both
  searches climb from their start to the nearest maximum within less than half a median region: alternating
  regions also fit a shift by one region's length, with their labels swapped. `--align sm`, `clock`
  (calibration only) and `kernel-start` do less.
- **Views.** `bubbles`: the samples in which `--bubble-metric` (default the tensor pipe) is below
  `--bubble-fraction` (0.5) of its p90, and which regions every warp role (`--warps-per-role` warps, default
  4: a warp group) is in then and otherwise. `ctas`: lifetimes, start spread, tail (end of the last CTA after
  90% have ended), the `--stragglers` CTAs that end last, how busy the SMs are. `phases`: the region mix and the
  metrics of `--phases` slices of the kernel. `--trace-out` writes the trace with the samples and their
  attribution as counter tracks (Perfetto).

| Option | Default | Meaning |
|---|---|---|
| `--capture`, `--kernel` | the capture that overlaps the trace most | which launch |
| `--metrics` | all | comma list of metric substrings |
| `--method` | `nnls` | `nnls` or `overlap`: what `value`, `total` and the counter tracks use |
| `--align` | `auto` | `regions`, `sm`, `clock`, `kernel-start` |
| `--align-metric` | `sm__cycles_active.avg` | the SM-activity metric |
| `--align-search-ns`, `--align-step-ns` | 2000, 8 | search of `--align sm` around the calibration |
| `--align-edge` | `end` | `end`, `start` or `both`: which SM-activity edge `--align sm` matches |
| `--refine-search-ns`, `--refine-step-ns` | 2000, 16 | search of `--align regions` around `--align sm` (at most 0.45 x the median region) |
| `--lag-ns` | 0 | all counters lag the warps by this much |
| `--metric-lag-ns` | 1000 | fit one lag per metric within +- this (same limit; 0: off) |
| `--zero` | none | regex of regions whose rate is 0 for every additive counter (e.g. a sleep that only waits) |
| `--rates-from` | none | the `--json` report of another run of the kernel: its per-warp rates (`fit.<metric>.rates`) split this run's counters |
| `--warps-per-role` | 4 | warps of one role in `bubbles` |
| `--bubble-metric`, `--bubble-fraction` | `pipe_tensor`, 0.5 | what a bubble is |
| `--phases`, `--stragglers` | 8, 5 | sizes of the views |
| `--per-sample` | off | also the activity and attribution of every sample in the JSON |
| `--trace-out`, `--json` | none | outputs |

Validation with `examples/pmsamp/phases.cu` (GH200, one CTA of 8 warps per SM, 1.1 GB read once in "stream",
dependent FMAs without memory in "fma"; default 12 metrics plus `sm__cycles_elapsed.avg`):

| Case | "stream" / "fma" event | interval | DRAM read: PM total vs truth | DRAM read in "stream" (nnls / overlap) | FMA pipe "stream" / "fma" (nnls), R2 |
|---|---|---|---|---|---|
| 16 rounds | 29.7 / 9.7 us | 500 ns | +0.06% | 99.2% / 88.9% | 1.2% / 30.4%, 0.97 |
| same, CTAs skewed (`--skew=20000`) | 28.6 / 9.6 us | 500 ns | +0.04% | 97.8% / 68.1% | 1.1% / 25.6%, 0.99 |
| short phases (`--load_iters=1 --fma_iters=512 --rounds=128`) | 3.7 / 1.3 us | 200 / 500 / 1000 ns | +0.01% | 91.7 / 90.2 / 93.0% (overlap at 500 ns: 73.9%) | 0.4 / 0.3 / 0.0% vs 18.9-20.4% |
| very short (same, `--fma_iters=128`) | 3.8 / 0.42 us | 500 ns | +0.01% | 87.7% / 88.9% | 1.3% / 17.4% |

The total that PM sampling measures is exact; the split is exact to about 1% when the phases are long
compared to the interval, and nnls beats the overlap weighting most when the CTAs are out of phase (97.7% vs
68.1%). With phases of a few us, 7-12% of the DRAM bytes go to the region that follows (DRAM R2 0.55-0.73):
the model assumes a rate per warp, but a saturated DRAM gives the remaining streaming warps more bandwidth
when others leave, and a load region reads DRAM early and waits for the data late. The fitted clock was
140-510 ns from the probe calibration (its +-0.35 us); the SM activity matched the CTA lifetimes with
R2 = 0.99 and `sm_count_estimate` 132.0 in every run.

Notes:

- Counters are device-wide: anything else on the GPU lands in the regions. A bandwidth- or pipe-saturated
  resource breaks the linear model near region boundaries (above); `stderr` and `r2` show it.
- Regions must be able to vary independently: two regions that always run in the same proportion cannot be
  separated (large `stderr`). `regions.<r>.vif` (variance inflation factor of its warp count: 1 / (1 - R2) of it
  regressed on the others) measures this; above ~10 the region's split is not identifiable. Warp-specialized roles
  that are resident in every CTA for the whole kernel are the typical case, and splitting a role into states does
  not help by itself: each role's states add up to its warps, so with two resident roles
  `sum(states of role 1) = sum(states of role 2)` and one state per role needs a known rate. A role that waits in
  a sleep (a region whose rate is 0, `--zero`) and roles made to vary independently (e.g. each role sleeping in its
  own square wave of `%globaltimer`, the same phase on every SM) make the rates identifiable; `--rates-from` then
  applies them to an unperturbed run. On an H100 the split of DRAM reads between two such roles (truth by
  construction) was 1.046 / 0.861 of the truth with this, against an unidentifiable fit (vif ~500) without: the
  rest is the roles' interference (a role alone ran 20% faster), which no linear split can remove.
- The clock calibration of a capture is rejected (`alignment.calibration_rejected`, kernel-start is used instead)
  when it puts the first CTA outside the CUPTI kernel: on H100 the offset of one process jumped by 1.7 s.
- A region ends where its record executes, not where its memory traffic ends: make the end record depend on
  the loaded data (`asm volatile("" :: "f"(acc))` in the example) if the boundary must be exact.

### Limits Measured on H200 (GH100, 132 SMs)

| Item | Result |
|------|--------|
| Accepted interval (`gpu_time`) | 1 ns rejected (`cuptiPmSamplingSetConfig`: `CUPTI_ERROR_UNKNOWN`); 10 ns accepted and honored (110k samples in a 1.08 ms kernel, 1 metric); timestamps are 32 ns-quantized, so <= 32 ns intervals are not resolvable. Default 12 metrics at 100 ns: 9.2k samples in a 1.08 ms kernel |
| Decode image per sample (host) | 4.7 KB (1 DRAM metric), 16.3 KB (3 metrics), 53.5 KB (default 12) |
| Host decode + evaluate cost | ~70 us/sample (12 metrics), ~7 us/sample (1 metric). Kernel mode: a 1 ms kernel at 1 us costs ~0.23 s of host time per captured launch |
| Hardware buffer (512 MB) | holds >= 7.4k samples with 12 metrics and >= 56.7k with 1 metric (no overflow); a 3.5 s kernel at 1 us (3.5M samples) or 1 metric at 10 us (353k samples) overflows |
| Overflow behaviour | `oldest`: `cuptiPmSamplingDecodeData` returns `CUPTI_ERROR_OUT_OF_MEMORY`, the window keeps no samples, a warning is written and the sampler is recreated (next windows work). `latest`: no error, the last image-full of samples is kept |
| Sustainable process-mode rate | ~1 / host cost per sample: default 12 metrics at 100 us works; 10 us lags (image full warnings), 1 us overflows |
| Kernel-duration overhead | none measurable (in-kernel `%globaltimer` duration: copy 1.0837 -> 1.0838 ms, fma 7.078 -> 7.082 ms, phase 2.500 -> 2.491 ms in kernel mode; process mode at 100 us / 10 us: unchanged). Wall time per captured launch is dominated by decode (above) |
| Very short kernels | A memory-bound decode kernel (6.5-6.9 us), default 12 metrics: 59-62 samples fully inside at 100 ns, 31-33 at 200 ns, 11-13 at 500 ns, 5-6 at 1 us. At 100-200 ns a 4-bucket series shows the read -> compute -> write progression; usable for coarse phase shape, values per sample are noisy |

### Caveats

- PM counters are device-wide: anything else running on the GPU (other processes, other
  streams) is included. Kernel mode synchronizes the context before each window to exclude your
  own earlier work; it cannot exclude other processes.
- Values at very short intervals are noisy and can exceed 100% (e.g. `dram%` up to ~113% at
  100 ns) because counters are sampled per unit with small denominators. `l2_hit%` is coarse.
- The first sample after each start spans the whole idle time since the previous stop and is
  dropped (`anomalous_samples_dropped`).
- CUDA graphs: kernel mode windows `cuGraphLaunch` (one capture with all graph kernels). Launches
  into a capturing stream are skipped (they only record graph nodes). Synchronization during
  *global*-mode capture on another stream would invalidate that capture: capture graphs before
  profiling or use process mode.
- Process mode starts the sampler on the device of the first launch only.
- Process mode + CUDA graphs: `cuptiPmSamplingStop` at exit hung reproducibly on CUDA 13.2
  (kernel mode with graphs is fine). The collector gives up after
  `IKP_CUPTI_PMSAMP_EXIT_TIMEOUT_MS` and writes what the decode thread already decoded (the last
  <= `IKP_CUPTI_PMSAMP_DECODE_MS` of samples are lost).
- `IKP_CUPTI_PMSAMP_KERNEL_REGEX` matches mangled names in kernel mode and the activity names
  (also mangled) in process mode.
- Do not combine with another CUPTI profiler in the same process (Nsight, CUPTI-based timers, the
  other IKP collectors): PM sampling and the activity callbacks are process-wide.

---

## Run All Collectors at Once

The demo script runs all collectors end-to-end:

```bash
bash scripts/run_all_examples.sh --out=_demo_out
```

Or manually, against the same target:

```bash
cd examples/cupti
nvcc -O3 -std=c++17 -arch=sm_90a minimal_cupti_target.cu -o minimal_cupti_target

# 1) PC sampling
CUDA_INJECTION64_PATH=../../tools/cupti_region_profiler/ikp_cupti_pcsamp.so \
IKP_CUPTI_PCSAMP_OUT=./pcsampling_raw.json \
IKP_CUPTI_PCSAMP_COLLECTION_MODE=serialized \
IKP_CUPTI_PCSAMP_KERNEL_REGEX=cupti_target_kernel \
IKP_CUPTI_PCSAMP_PERIOD=5 \
IKP_CUPTI_PCSAMP_MAX_PCS=10000 \
./minimal_cupti_target --iters=20 --inner=4096

# 2) SASS metrics
CUDA_INJECTION64_PATH=../../tools/cupti_region_profiler/ikp_cupti_sassmetrics.so \
IKP_CUPTI_SASS_OUT=./sassmetrics_raw.json \
IKP_CUPTI_SASS_PROFILE=divergence \
IKP_CUPTI_SASS_LAZY_PATCHING=1 \
./minimal_cupti_target --iters=20 --inner=4096

# 3) Instruction execution
CUDA_INJECTION64_PATH=../../tools/cupti_region_profiler/ikp_cupti_instrexec.so \
IKP_CUPTI_INSTREXEC_OUT=./instrexec_raw.json \
IKP_CUPTI_INSTREXEC_KERNEL_REGEX=cupti_target_kernel \
./minimal_cupti_target --iters=20 --inner=4096

# 4) PM sampling (CUDA 12.6+ only)
CUDA_INJECTION64_PATH=../../tools/cupti_region_profiler/ikp_cupti_pmsamp.so \
IKP_CUPTI_PMSAMP_OUT=./pmsamp_raw.json \
IKP_CUPTI_PMSAMP_KERNEL_REGEX=cupti_target_kernel IKP_CUPTI_PMSAMP_MAX_CAPTURES=4 \
./minimal_cupti_target --iters=20 --inner=4096
python3 ../../scripts/ikp_pmsamp_summarize.py pmsamp_raw.json
```

---

## Joining NVBit Regions with CUPTI Data

The most powerful workflow combines **NVBit pc2region mapping** with **CUPTI per-PC
metrics** to produce region-level hardware statistics.

### Step 1: Collect NVBit pc2region

Build the target with NVBit markers (see [`nvbit_guide.md`](nvbit_guide.md)):

```bash
cd examples/region_demo
nvcc -O3 -std=c++17 -arch=sm_90a -rdc=true -lineinfo \
  -DIKP_ENABLE_NVBIT_MARKERS \
  -I ../../include \
  minimal_region_target.cu ../../src/nvbit_marker_device.cu \
  -o minimal_region_target
```

Run with NVBit injection:

```bash
IKP_NVBIT_ENABLE=1 \
IKP_NVBIT_KERNEL_REGEX=region_demo_kernel \
IKP_NVBIT_MODE=pcmap \
IKP_NVBIT_TRACE_PATH=./nvbit_out \
LD_PRELOAD=../../tools/nvbit_region_profiler/region_profiler.so \
./minimal_region_target --iters=20 --inner=4096
```

This produces `nvbit_out/pc2region_*.json`:

```json
{
  "kernel": "region_demo_kernel",
  "pc2region": [
    { "pc_offset": 256, "dominant_region": 1, "executed_count": 1048576 },
    { "pc_offset": 512, "dominant_region": 2, "executed_count": 32768 }
  ]
}
```

### Step 2: Collect CUPTI SASS metrics

Run the **same binary** (without NVBit, without `-DIKP_ENABLE_NVBIT_MARKERS` rebuild
needed — the binary is unchanged) with CUPTI:

```bash
CUDA_INJECTION64_PATH=../../tools/cupti_region_profiler/ikp_cupti_sassmetrics.so \
IKP_CUPTI_SASS_OUT=./cupti_out/sassmetrics_raw.json \
IKP_CUPTI_SASS_PROFILE=divergence \
IKP_CUPTI_SASS_LAZY_PATCHING=1 \
./minimal_region_target --iters=20 --inner=4096
```

### Step 3: Join on pcOffset

Both files share the `pcOffset` key. Use the provided analysis script:

```bash
python3 scripts/analyze_cupti_join.py \
  --nvbit-dir ./nvbit_out \
  --cupti-dir ./cupti_out \
  --labels "0:outside_markers,1:compute_loop,2:store"
```

Or do a manual Python join:

```python
import json, glob

# Load NVBit pc2region
pc2region = {}
for f in glob.glob("nvbit_out/pc2region_*.json"):
    with open(f) as fh:
        data = json.load(fh)
    for entry in data["pc2region"]:
        pc2region[entry["pc_offset"]] = entry["dominant_region"]

# Load CUPTI SASS metrics and merge records by pcOffset
with open("cupti_out/sassmetrics_raw.json") as f:
    sass = json.load(f)

merged = {}  # pcOffset -> {metric -> value}
for rec in sass["records"]:
    pc = rec["pcOffset"]
    if pc not in merged:
        merged[pc] = {}
    for metric, value in rec["metrics"].items():
        if value > 0:
            merged[pc][metric] = value

# Join: aggregate by region
region_metrics = {}
for pc, metrics in merged.items():
    region = pc2region.get(pc, -1)
    if region == -1:
        continue  # PC from marker overhead, skip
    if region not in region_metrics:
        region_metrics[region] = {}
    for m, v in metrics.items():
        region_metrics[region][m] = region_metrics[region].get(m, 0) + v

for region, metrics in sorted(region_metrics.items()):
    print(f"Region {region}: {metrics}")
```

Real result from `region_demo_kernel` (divergence profile):

```
=== NVBit + CUPTI Join: Divergence by Region ===

  Region 0 (outside_markers):
    smsp__sass_inst_executed:            819,200
    smsp__sass_thread_inst_executed:  22,151,168
    smsp__sass_thread_inst_executed_pred_on:  21,069,824
    active_thread_ratio:  0.8450
    pred_on_ratio:        0.9512

  Region 1 (compute_loop):
    smsp__sass_inst_executed:      537,133,056
    smsp__sass_thread_inst_executed:  17,187,209,216
    smsp__sass_thread_inst_executed_pred_on:  17,185,112,064
    active_thread_ratio:  0.9999
    pred_on_ratio:        0.9999
```

Cross-validation with NVBit `instmix`:

```
NVBit Region 0: inst_total=  1,212,416  (alu_fp32=65K, alu_int=229K, branch=65K)
NVBit Region 1: inst_total=537,395,200  (alu_fp32=134M, alu_int=268M, branch=134M)
NVBit Region 2: inst_total=    491,520  (st_global=32K, gmem_bytes=4MB)
```

The CUPTI SASS metrics (537M warp inst in Region 1) closely match NVBit counts (537M).
Region 0 has `active_ratio=0.845` due to marker setup/teardown overhead; Region 1
(the compute loop) is at `0.9999` — fully converged as expected.

---

## Choosing the Right Collector

| Question | Best Collector |
|----------|---------------|
| "Where is my kernel spending time?" | **PC Sampling** (sm_70–sm_89) or `ncu --set full` (sm_90+) |
| "Which instructions execute most?" | **SASS Metrics** (`core` profile) — all architectures |
| "Is my kernel divergent?" | **SASS Metrics** (`divergence` profile) or **InstructionExecution** |
| "How many threads are predicated off?" | **InstructionExecution** — exact pred-on/off counts |
| "What's the instruction mix per region?" | **NVBit** `instmix` mode (see [`nvbit_guide.md`](nvbit_guide.md)) |
| "End-to-end region analysis?" | **NVBit pcmap** + **SASS Metrics** join |
| "How do DRAM / tensor / SM utilization change over the kernel's lifetime?" | **PM Sampling** (+ `--ikp-trace` overlay for per-region attribution) |

---

## Troubleshooting

### `CUPTI_ERROR_INSUFFICIENT_PRIVILEGES`

PC sampling and InstructionExecution require elevated profiling permissions. On shared
HPC clusters, you may see:

```
[ikp_cupti_pcsamp] WARN: ... INSUFFICIENT_PRIVILEGES ... disabling.
```

**Workaround**: Run on a node where you have exclusive access, or ask your admin to
enable unrestricted profiling (`/proc/driver/nvidia/params` or
`nvidia-modprobe -u -c 0`).

SASS metrics typically works even on restricted nodes.

### Empty `pc_records` or `records` arrays

If the output JSON has `"pc_records": []`, check:

1. **GPU architecture**: PC sampling is **not supported on sm_90a (Hopper / GH200)**.
   The CUPTI PC sampling API configures without errors and retrieves the stall reason
   table, but the hardware never produces PC-level sample records. This is confirmed by
   `ncu --query-metrics | grep pcsamp` returning zero results on sm_90a.
   For stall-reason analysis on Hopper, use `ncu --set full`. (PM sampling gives device-wide
   counter time series, not per-PC stall reasons.)
2. **Privileges**: See above
3. **Kernel regex**: Verify your regex matches the (mangled) kernel name. Set
   `IKP_CUPTI_PCSAMP_VERBOSE=3` to see which kernels were detected.
4. **Short kernels**: Very fast kernels may finish before a sample is taken. Increase
   `--iters` or `--inner` to make kernels run longer.

### PC Sampling Architecture Support

| Architecture | Compute Capability | PC Sampling | Notes |
|-------------|-------------------|-------------|-------|
| Volta | sm_70 | Supported | Full per-PC stall reason breakdown |
| Turing | sm_75 | Supported | Full per-PC stall reason breakdown |
| Ampere | sm_80, sm_86 | Supported | Full per-PC stall reason breakdown |
| Ada Lovelace | sm_89 | Supported | Full per-PC stall reason breakdown |
| Hopper | sm_90, sm_90a | **Not supported** | Use `ncu --set full`; PM sampling for counter time series |

On Hopper (GH200, H100), the stall reason table is retrievable but sample data
collection yields zero PC records regardless of buffer sizes or collection mode.
The `invocations` array will still correctly track kernel launches.
SASS metrics (`ikp_cupti_sassmetrics.so`) works correctly on all architectures.

### `metrics_profiles.json` not found

SASS metrics auto-locates `metrics_profiles.json` relative to the `.so` file,
checking both `<dir>/metrics_profiles.json` and `<dir>/config/metrics_profiles.json`.
If you move the `.so`, also copy the config, or set:

```bash
IKP_CUPTI_SASS_METRICS_JSON=/absolute/path/to/metrics_profiles.json
```

### Activity callback ownership conflict

Only one injection library can own CUPTI activity callbacks. If you load two collectors
simultaneously, one will print:

```
WARN: activity callbacks already owned by ...
```

**Solution**: Run collectors separately (one `CUDA_INJECTION64_PATH` per invocation).

---

## Comparison with Nsight Compute (`ncu`)

| Feature | Intra-Kernel Profiler CUPTI | Nsight Compute |
|---------|---------------|----------------|
| **Mechanism** | Injection (single pass) | Replay-based (multi-pass) |
| **Overhead** | Low (no kernel replay) | High (multiple replays per kernel) |
| **Metrics** | Per-PC via SASS patching | Full metric catalog |
| **Stall reasons** | Per-PC via PC sampling | Per-kernel aggregate |
| **Region attribution** | Via NVBit join | Manual source mapping |
| **Ease of use** | `CUDA_INJECTION64_PATH=...` | `ncu --set full ./app` |
| **Restricted clusters** | Some features limited | Some features limited |
| **JSON output** | Native | Requires `--csv` / `ncu-rep` |

Intra-Kernel Profiler CUPTI collectors are best for:
- **Production workloads** where replay overhead is unacceptable
- **Per-PC analysis** with region attribution via NVBit join
- **CI/CD integration** (JSON output, no GUI needed)
- **Warp-specialized kernels** where instruction-level stall analysis matters

---

## Custom Metric Override (`IKP_CUPTI_SASS_METRICS`)

Instead of using a predefined profile from `metrics_profiles.json`, you can specify
exact metric names via the `IKP_CUPTI_SASS_METRICS` environment variable:

```bash
CUDA_INJECTION64_PATH=../../tools/cupti_region_profiler/ikp_cupti_sassmetrics.so \
IKP_CUPTI_SASS_OUT=./custom_metrics.json \
IKP_CUPTI_SASS_METRICS="smsp__sass_inst_executed,smsp__sass_inst_executed_op_global_ld,smsp__sass_inst_executed_op_tma_ld" \
./my_cuda_app
```

This bypasses profile selection entirely. Each metric is collected in a separate
instrumentation pass (N metrics → N passes), so the output will contain N×PCs records.
Merge by `pcOffset` to reconstruct per-PC metrics.

This is useful when:
- You need a specific combination not in any predefined profile
- You want to test a single metric in isolation
- You're exploring which metrics are available on your architecture

---

## Analysis Scripts

Post-processing scripts for merging, validating, and visualizing CUPTI outputs are
in the top-level `scripts/` directory.

### `ikp_pmsamp_regions.py` — PM Samples per Trace Region

Attributes the PM samples of one launch to the regions of an IKP trace (non-negative least squares on the warp
time per region, clock aligned on the SM activity); see Collector 4.

### `ikp_cupti_sassmetrics_merge.py` — Region-Level SASS Metrics

Joins CUPTI SASS metrics with NVBit `pc2region` to produce per-region aggregated
hardware counter values.

```bash
python3 scripts/ikp_cupti_sassmetrics_merge.py \
  --sass sassmetrics_raw.json \
  --pc2region nvbit_out/pc2region_*.json \
  --out merged_sassmetrics.json
```

### `ikp_cupti_divergence_merge.py` — Divergence Analysis

Computes per-region active thread ratio, predication ratio, and lane efficiency from
the `divergence` SASS metrics profile.

```bash
python3 scripts/ikp_cupti_divergence_merge.py \
  --sass sassmetrics_raw.json \
  --pc2region nvbit_out/pc2region_*.json \
  --out divergence_report.json
```

### `ikp_cupti_pcsamp_merge.py` — PC Sampling Stall Aggregation

Aggregates PC sampling stall reasons by NVBit region.

```bash
python3 scripts/ikp_cupti_pcsamp_merge.py \
  --pcsamp pcsampling_raw.json \
  --pc2region nvbit_out/pc2region_*.json \
  --out stall_by_region.json
```

### `analyze_cupti_join.py` — Lightweight Join Script

A simpler join script (in `intra_kernel_profiler/scripts/`) that matches NVBit and CUPTI
data by pcOffset directly:

```bash
python3 scripts/analyze_cupti_join.py \
  --nvbit-dir nvbit_out/ \
  --cupti-dir cupti_out/ \
  --labels "0:outside,1:compute,2:store"
```

### `validate_json.py` — JSON Validator

```bash
python3 scripts/validate_json.py \
  sassmetrics_raw.json pcsampling_raw.json instrexec_raw.json \
  --require-nonempty
```

### `plot_trace_summary.py` — Trace Distribution Visualization

Plots per-region duration histograms from trace summary JSON files:

```bash
python3 scripts/plot_trace_summary.py \
  --summary trace_summary.json \
  --out_dir plots/
```

Produces individual per-region PNGs plus an overlay plot comparing all regions.
