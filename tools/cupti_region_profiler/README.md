## CUPTI Region Profiler (injection collectors, standalone)

This directory contains **CUDA injection libraries** (loaded via `CUDA_INJECTION64_PATH`) to collect per-PC / per-SASS profiling data.

[`tutorial.md`](../../docs/tutorial.md) provides a complete “run everything” walkthrough for this standalone repo.

### Build

```bash
make -j
# CUPTI outside the toolkit (e.g. the nvidia-cuda-cupti wheel); the .so files get an rpath to it:
make -j CUDA_HOME=/usr/local/cuda-13.2 NVCC=/usr/local/cuda-13.2/bin/nvcc \
     CUPTI_HOME=<venv>/lib/python3.12/site-packages/nvidia/cu13
# CMake (as part of the top-level build with -DIKP_BUILD_TOOLS=ON): -DCUPTI_HOME=<dir>
```

`ikp_cupti_pmsamp.so` needs no extra link libraries: the PM sampling and profiler-host APIs are
in libcupti, which loads `libnvperf_host.so` / `libnvperf_target.so` from its own directory.

Artifacts (`.so`):

- `ikp_cupti_pcsamp.so`: PC sampling (PC + stall reasons)
- `ikp_cupti_sassmetrics.so`: SASS metrics (per-PC metrics, optional source mapping)
- `ikp_cupti_instrexec.so`: InstructionExecution (divergence/predication)
- `ikp_cupti_pmsamp.so`: PM sampling (device-wide counter time series per kernel launch; CUDA 12.6+ CUPTI)

### Standalone conventions

- `metrics_profiles.json` lives in `config/`. `ikp_cupti_sassmetrics.so` uses `dladdr()` to locate it, checking both `<dir>/metrics_profiles.json` and `<dir>/config/metrics_profiles.json`.
- Override with `IKP_CUPTI_SASS_METRICS_JSON=/path/to/metrics_profiles.json` if needed.
- For comprehensive documentation, see [`docs/cupti_guide.md`](../../docs/cupti_guide.md).

### Run example (PC sampling)

```bash
export CUDA_INJECTION64_PATH=/path/to/ikp_cupti_pcsamp.so
export IKP_CUPTI_PCSAMP_OUT=./pcsampling_raw.json
export IKP_CUPTI_PCSAMP_COLLECTION_MODE=serialized
export IKP_CUPTI_PCSAMP_KERNEL_REGEX=myKernelNameRegex
export IKP_CUPTI_PCSAMP_PERIOD=5
export IKP_CUPTI_PCSAMP_MAX_PCS=10000
export IKP_CUPTI_PCSAMP_MAX_RECORDS=0
export IKP_CUPTI_PCSAMP_VERBOSE=3

./your_cuda_app
```

### Run example (SASS metrics)

```bash
export CUDA_INJECTION64_PATH=/path/to/ikp_cupti_sassmetrics.so
export IKP_CUPTI_SASS_OUT=./sassmetrics_raw.json
export IKP_CUPTI_SASS_PROFILE=core
export IKP_CUPTI_SASS_LAZY_PATCHING=1
export IKP_CUPTI_SASS_ENABLE_SOURCE=1

./your_cuda_app
```

### Run example (PM sampling)

```bash
export CUDA_INJECTION64_PATH=/path/to/ikp_cupti_pmsamp.so
export IKP_CUPTI_PMSAMP_OUT=./pmsamp_raw.json
export IKP_CUPTI_PMSAMP_KERNEL_REGEX=myKernelNameRegex   # kernel mode: one window per launch
export IKP_CUPTI_PMSAMP_SKIP=3 IKP_CUPTI_PMSAMP_MAX_CAPTURES=2
export IKP_CUPTI_PMSAMP_INTERVAL=1000                    # ns (gpu_time trigger)
# export IKP_CUPTI_PMSAMP_METRICS=dram__throughput.avg.pct_of_peak_sustained_elapsed,...
# export IKP_CUPTI_PMSAMP_MODE=process                   # continuous, whole process
# export IKP_CUPTI_PMSAMP_LIST=1                         # list sampleable metrics instead

./your_cuda_app
python3 ../../scripts/ikp_pmsamp_summarize.py pmsamp_raw.json [--ikp-trace trace.json]
```

All knobs, the output format, the clock-alignment notes and limits measured on H200 are in
[`docs/cupti_guide.md`](../../docs/cupti_guide.md#collector-4-pm-sampling-ikp_cupti_pmsampso).

> Note: clusters may enable restricted profiling, which can lead to `CUPTI_ERROR_INSUFFICIENT_PRIVILEGES`. In that case, collectors try to degrade gracefully (avoid killing the process) and report the reason in `warnings[]` in the output JSON.

