// ikp_cupti_pmsamp: CUPTI PM sampling collector (CUDA_INJECTION64_PATH).
//
// PM sampling periodically snapshots device-wide performance-monitor counters (SM activity,
// pipe utilization, DRAM/L2 throughput, ...) into a hardware buffer. Each sample covers a time
// interval [start, end] and holds the selected metric values for that interval. Unlike PC
// sampling or SASS metrics, the data is a time series for the whole GPU, not per PC.
//
// Two windowing modes:
//   kernel  (default): for each selected launch, synchronize the context, start sampling, launch,
//                      synchronize, stop and decode. A capture's samples belong to exactly one
//                      launch (or one CUDA graph launch).
//   process          : sample continuously from the first kernel launch until process exit; a
//                      decode thread drains the hardware buffer. Samples are attributed to the
//                      selected kernels afterwards by time overlap with their activity records.
//
// See docs/cupti_guide.md ("Collector 4: PM Sampling") for the environment knobs and the output.

#include "ikp_cupti_common.h"

#include <cupti.h>
#include <cupti_activity.h>
#include <cupti_callbacks.h>
#include <cupti_pmsampling.h>
#include <cupti_profiler_host.h>
#include <cupti_profiler_target.h>
#include <cupti_target.h>
#include <cuda.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <unistd.h>

namespace {

constexpr const char* kToolName = "ikp_cupti_pmsamp";
constexpr int kToolVersion = 1;

// Default metric set (chosen for Hopper / GH100). A metric that is unknown on the chip, or that
// would push the configuration past one pass, is dropped with a warning (see build_config()).
const char* const kDefaultMetrics[] = {
    "sm__cycles_active.avg.pct_of_peak_sustained_elapsed",
    "sm__inst_executed_realtime.avg.per_cycle_active",
    "sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__read_throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__write_throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__throughput_realtime.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sector_throughput_realtime.avg.pct_of_peak_sustained_elapsed",
    "lts__average_t_sector_hit_rate_realtime.pct",
    "sm__warps_active_realtime.avg.pct_of_peak_sustained_active",
    "sm__inst_executed_pipe_fmaheavy_realtime.avg.pct_of_peak_sustained_active",
    "sm__inst_executed_pipe_alu_realtime.avg.pct_of_peak_sustained_active",
};

enum class Mode { kKernel, kProcess };

struct Sample {
  uint64_t start = 0;
  uint64_t end = 0;
  uint32_t window = 0;  // capture id (kernel mode) or 0 (process mode)
  std::vector<double> values;
};

struct KernelActivity {
  uint32_t correlation_id = 0;
  uint32_t device_id = 0;
  uint32_t stream_id = 0;
  uint32_t graph_id = 0;
  uint64_t graph_node_id = 0;
  uint64_t start = 0;
  uint64_t end = 0;
  int32_t grid[3] = {0, 0, 0};
  int32_t block[3] = {0, 0, 0};
  int32_t static_smem = 0;
  int32_t dynamic_smem = 0;
  uint16_t registers = 0;
  std::string name;
};

struct Capture {
  uint32_t id = 0;
  uint32_t correlation_id = 0;
  uint32_t device_index = 0;
  bool is_graph = false;
  uint64_t stream = 0;
  uint32_t grid[3] = {0, 0, 0};
  uint32_t block[3] = {0, 0, 0};
  uint32_t shared_mem_bytes = 0;
  std::string api;               // driver API used for the launch
  std::string kernel_name;       // symbol name from the launch callback (empty for graphs)
  uint64_t window_start_ns = 0;  // kernel mode: cuptiGetTimestamp() right before cuptiPmSamplingStart
  uint64_t window_end_ns = 0;    // kernel mode: cuptiGetTimestamp() right after cuptiPmSamplingStop
  uint64_t hw_overflow = 0;
  bool counter_data_full = false;
  uint64_t start_call_ns = 0;  // host time spent in cuptiPmSamplingStart (kernel mode)
  uint64_t stop_call_ns = 0;   // host time spent in final decode + cuptiPmSamplingStop (kernel mode)
  std::vector<KernelActivity> kernels;  // filled at output time
};

struct DeviceState {
  bool tried = false;
  bool ready = false;
  bool used = false;
  int device_index = 0;
  std::string chip_name;
  std::vector<uint8_t> availability;
  std::vector<uint8_t> config;
  std::vector<uint8_t> counter_data;
  CUpti_Profiler_Host_Object* host = nullptr;
  CUpti_PmSampling_Object* sampler = nullptr;
  bool started = false;
  uint64_t capacity = 0;  // samples per counter data image (decode pass)
};

// ---------------------------------------------------------------------------------------------
// Configuration

Mode g_mode = Mode::kKernel;
std::string g_output_path;
std::vector<std::string> g_metric_request;   // requested by env (or defaults)
std::vector<std::string> g_metrics;          // accepted (single pass) metrics
std::vector<const char*> g_metric_ptrs;      // c_str() of g_metrics
std::vector<std::string> g_dropped_metrics;  // requested but not usable
CUpti_PmSampling_TriggerMode g_trigger = CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL;
uint64_t g_interval = 0;
uint64_t g_hw_buffer_bytes = 512ull << 20;
uint64_t g_counter_data_samples = 0;     // samples per decode pass; 0 = derive from g_counter_data_mb
uint64_t g_counter_data_mb = 512;        // host memory budget for the counter data image
uint64_t g_max_samples = 2000000;         // cap on stored samples (all windows together)
uint64_t g_max_captures = 64;
uint64_t g_skip = 0;
uint64_t g_decode_ms = 5;
uint64_t g_margin_ns = 0;  // process-mode attribution margin
bool g_capture_graphs = true;
bool g_sync_before = true;
bool g_list_only = false;
bool g_dump_all = false;
bool g_keep_latest = false;
bool g_kernel_decode_thread = false;  // kernel mode: also decode while a window is sampling
uint64_t g_exit_timeout_ms = 10000;   // deadline for stopping the sampler at exit
bool g_verbose = false;
ikp_cupti::RegexFilter g_filter;

// ---------------------------------------------------------------------------------------------
// State

std::atomic<bool> g_initialized{false};
std::atomic<bool> g_enabled{true};
std::atomic<bool> g_finalized{false};

std::mutex g_mutex;  // warnings, captures, samples, activity records, counters
std::vector<std::string> g_warnings;
std::vector<Capture> g_captures;
std::vector<Sample> g_samples;
std::unordered_map<uint32_t, std::vector<KernelActivity>> g_kernels_by_corr;
std::vector<uint32_t> g_kernel_corr_order;
uint64_t g_samples_dropped = 0;
uint64_t g_hw_overflow_events = 0;
uint64_t g_decode_passes = 0;
uint64_t g_eval_failures = 0;
uint64_t g_selected_launches_seen = 0;
uint64_t g_kernel_activity_records = 0;
uint64_t g_decode_errors = 0;
uint64_t g_counter_data_bytes_per_sample = 0;
uint64_t g_counter_data_full = 0;
uint64_t g_anomalous_samples = 0;  // dropped: longer than g_max_sample_ns (first sample after start)
uint64_t g_max_sample_ns = 0;
uint64_t g_sampler_resets = 0;
uint64_t g_decode_ns = 0;  // host time in cuptiPmSamplingDecodeData
uint64_t g_eval_ns = 0;    // host time in sample-info + metric evaluation

std::mutex g_samp_mu;  // serializes all PM sampling calls (setup/start/stop/decode/disable)
std::map<int, std::unique_ptr<DeviceState>> g_devices;
uint32_t g_active_window = 0;  // capture id currently being sampled (kernel mode)
int g_active_device = -1;

// Kernel-mode window serialization: held from launch ENTER to launch EXIT of a captured launch.
std::mutex g_window_mu;
thread_local bool tls_in_window = false;
thread_local uint32_t tls_window_id = 0;
thread_local CUcontext tls_window_ctx = nullptr;
thread_local int tls_window_dev = -1;

std::thread g_decode_thread;
std::mutex g_decode_cv_mu;
std::condition_variable g_decode_cv;
std::atomic<bool> g_decode_stop{false};
std::atomic<bool> g_decode_thread_started{false};

bool g_activity_enabled = false;
size_t g_activity_buffer_size = 4 << 20;
std::once_flag g_profiler_init_once;
bool g_profiler_initialized = false;

// ---------------------------------------------------------------------------------------------
// Helpers

void warn(const std::string& msg) {
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_warnings.size() < 1000) g_warnings.push_back(msg);
  if (g_verbose) std::fprintf(stderr, "[%s] %s\n", kToolName, msg.c_str());
}

std::string result_string(CUptiResult r) {
  const char* s = nullptr;
  (void)cuptiGetResultString(r, &s);
  return s ? s : std::to_string((int)r);
}

bool cupti_ok(CUptiResult res, const char* call) {
  if (res == CUPTI_SUCCESS) return true;
  warn(std::string("CUPTI ") + call + " failed: " + result_string(res) + " (" + std::to_string((int)res) + ")");
  if (res == CUPTI_ERROR_INSUFFICIENT_PRIVILEGES) {
    warn("DISABLED: profiling counters not permitted on this node");
    g_enabled.store(false);
  }
  return false;
}

#define CUPTI_TRY(call) cupti_ok((call), #call)

uint64_t wall_now() {
  return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

uint64_t cupti_now() {
  uint64_t ts = 0;
  if (cuptiGetTimestamp(&ts) != CUPTI_SUCCESS) ts = wall_now();
  return ts;
}

std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> out;
  std::string cur;
  std::stringstream ss(s);
  while (std::getline(ss, cur, ',')) {
    size_t a = cur.find_first_not_of(" \t\n");
    size_t b = cur.find_last_not_of(" \t\n");
    if (a == std::string::npos) continue;
    out.push_back(cur.substr(a, b - a + 1));
  }
  return out;
}

void json_double(std::ostream& out, double v) {
  if (!std::isfinite(v)) {
    out << "null";
    return;
  }
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.9g", v);
  out << buf;
}

void json_str_array(std::ostream& out, const std::vector<std::string>& v) {
  out << "[";
  for (size_t i = 0; i < v.size(); ++i) out << (i ? "," : "") << "\"" << ikp_cupti::json_escape(v[i]) << "\"";
  out << "]";
}

void ensure_profiler_initialized() {
  std::call_once(g_profiler_init_once, []() {
    CUpti_Profiler_Initialize_Params p{CUpti_Profiler_Initialize_Params_STRUCT_SIZE};
    g_profiler_initialized = CUPTI_TRY(cuptiProfilerInitialize(&p));
  });
}

int device_of_context(CUcontext ctx) {
  CUdevice dev = 0;
  CUcontext popped = nullptr;
  if (ctx && cuCtxPushCurrent(ctx) == CUDA_SUCCESS) {
    if (cuCtxGetDevice(&dev) != CUDA_SUCCESS) dev = 0;
    (void)cuCtxPopCurrent(&popped);
  } else if (cuCtxGetDevice(&dev) != CUDA_SUCCESS) {
    dev = 0;
  }
  return (int)dev;
}

void sync_context(CUcontext ctx) {
  CUcontext popped = nullptr;
  if (ctx && cuCtxPushCurrent(ctx) == CUDA_SUCCESS) {
    (void)cuCtxSynchronize();
    (void)cuCtxPopCurrent(&popped);
  } else {
    (void)cuCtxSynchronize();
  }
}

// ---------------------------------------------------------------------------------------------
// Host-side metric configuration

struct HostObject {
  CUpti_Profiler_Host_Object* obj = nullptr;
  ~HostObject() { reset(); }
  void reset() {
    if (!obj) return;
    CUpti_Profiler_Host_Deinitialize_Params p{CUpti_Profiler_Host_Deinitialize_Params_STRUCT_SIZE};
    p.pHostObject = obj;
    (void)cuptiProfilerHostDeinitialize(&p);
    obj = nullptr;
  }
  CUptiResult init(const std::string& chip, std::vector<uint8_t>& avail) {
    reset();
    CUpti_Profiler_Host_Initialize_Params p{CUpti_Profiler_Host_Initialize_Params_STRUCT_SIZE};
    p.profilerType = CUPTI_PROFILER_TYPE_PM_SAMPLING;
    p.pChipName = chip.c_str();
    p.pCounterAvailabilityImage = avail.empty() ? nullptr : avail.data();
    CUptiResult r = cuptiProfilerHostInitialize(&p);
    if (r == CUPTI_SUCCESS) obj = p.pHostObject;
    return r;
  }
  CUpti_Profiler_Host_Object* release() {
    auto* o = obj;
    obj = nullptr;
    return o;
  }
};

// Adds `metrics` to a fresh host object; returns the config image and the number of passes.
CUptiResult try_config(const std::string& chip, std::vector<uint8_t>& avail, const std::vector<std::string>& metrics,
                       std::vector<uint8_t>& config, size_t& passes, HostObject& host) {
  CUptiResult r = host.init(chip, avail);
  if (r != CUPTI_SUCCESS) return r;
  std::vector<const char*> ptrs;
  for (const auto& m : metrics) ptrs.push_back(m.c_str());
  CUpti_Profiler_Host_ConfigAddMetrics_Params add{CUpti_Profiler_Host_ConfigAddMetrics_Params_STRUCT_SIZE};
  add.pHostObject = host.obj;
  add.ppMetricNames = ptrs.data();
  add.numMetrics = ptrs.size();
  r = cuptiProfilerHostConfigAddMetrics(&add);
  if (r != CUPTI_SUCCESS) return r;
  CUpti_Profiler_Host_GetConfigImageSize_Params sz{CUpti_Profiler_Host_GetConfigImageSize_Params_STRUCT_SIZE};
  sz.pHostObject = host.obj;
  r = cuptiProfilerHostGetConfigImageSize(&sz);
  if (r != CUPTI_SUCCESS) return r;
  config.assign(sz.configImageSize, 0);
  CUpti_Profiler_Host_GetConfigImage_Params img{CUpti_Profiler_Host_GetConfigImage_Params_STRUCT_SIZE};
  img.pHostObject = host.obj;
  img.pConfigImage = config.data();
  img.configImageSize = config.size();
  r = cuptiProfilerHostGetConfigImage(&img);
  if (r != CUPTI_SUCCESS) return r;
  CUpti_Profiler_Host_GetNumOfPasses_Params np{CUpti_Profiler_Host_GetNumOfPasses_Params_STRUCT_SIZE};
  np.pConfigImage = config.data();
  np.configImageSize = config.size();
  r = cuptiProfilerHostGetNumOfPasses(&np);
  if (r != CUPTI_SUCCESS) return r;
  passes = np.numOfPasses;
  return CUPTI_SUCCESS;
}

// Single-pass selection: take the whole request if it fits in one pass; otherwise add the
// requested metrics greedily, in order, keeping each one only while the config stays 1 pass.
bool build_config(DeviceState& d) {
  std::vector<std::string> kept;
  std::vector<uint8_t> config;
  size_t passes = 0;
  {
    HostObject host;
    CUptiResult r = try_config(d.chip_name, d.availability, g_metric_request, config, passes, host);
    if (r == CUPTI_SUCCESS && passes == 1) kept = g_metric_request;
  }
  if (kept.empty()) {
    for (const auto& m : g_metric_request) {
      std::vector<std::string> trial = kept;
      trial.push_back(m);
      HostObject host;
      CUptiResult r = try_config(d.chip_name, d.availability, trial, config, passes, host);
      if (r != CUPTI_SUCCESS) {
        g_dropped_metrics.push_back(m);
        warn("metric dropped (not usable for PM sampling on " + d.chip_name + "): " + m + " [" + result_string(r) +
             "]");
      } else if (passes != 1) {
        g_dropped_metrics.push_back(m);
        warn("metric dropped (config would need " + std::to_string(passes) +
             " passes; PM sampling is single-pass): " + m);
      } else {
        kept = trial;
      }
    }
  }
  if (kept.empty()) {
    warn("DISABLED: no usable PM sampling metric");
    return false;
  }
  HostObject host;
  CUptiResult r = try_config(d.chip_name, d.availability, kept, config, passes, host);
  if (r != CUPTI_SUCCESS || passes != 1) {
    warn("DISABLED: final PM sampling config failed: " + result_string(r));
    return false;
  }
  g_metrics = kept;
  g_metric_ptrs.clear();
  for (const auto& m : g_metrics) g_metric_ptrs.push_back(m.c_str());
  d.config = std::move(config);
  d.host = host.release();
  return true;
}

bool get_chip_and_availability(int device_index, std::string& chip, std::vector<uint8_t>& avail) {
  CUpti_Device_GetChipName_Params cp{CUpti_Device_GetChipName_Params_STRUCT_SIZE};
  cp.deviceIndex = device_index;
  if (!CUPTI_TRY(cuptiDeviceGetChipName(&cp))) return false;
  chip = cp.pChipName ? cp.pChipName : "";
  CUpti_PmSampling_GetCounterAvailability_Params ap{CUpti_PmSampling_GetCounterAvailability_Params_STRUCT_SIZE};
  ap.deviceIndex = device_index;
  if (!CUPTI_TRY(cuptiPmSamplingGetCounterAvailability(&ap))) return false;
  avail.assign(ap.counterAvailabilityImageSize, 0);
  ap.pCounterAvailabilityImage = avail.data();
  if (!CUPTI_TRY(cuptiPmSamplingGetCounterAvailability(&ap))) return false;
  return true;
}

bool init_counter_data(DeviceState& d) {
  CUpti_PmSampling_CounterDataImage_Initialize_Params ip{
      CUpti_PmSampling_CounterDataImage_Initialize_Params_STRUCT_SIZE};
  ip.pPmSamplingObject = d.sampler;
  ip.counterDataSize = d.counter_data.size();
  ip.pCounterData = d.counter_data.data();
  return CUPTI_TRY(cuptiPmSamplingCounterDataImageInitialize(&ip));
}

// Sizes the counter data image (host memory). One decode pass must fit in it (see drain_locked),
// so by default it is sized from a byte budget: IKP_CUPTI_PMSAMP_COUNTER_DATA_MB / bytes per
// sample, which depends strongly on the metric set (GH100: ~4.7 KB for one DRAM metric, ~54 KB for
// the default 12 metrics). IKP_CUPTI_PMSAMP_COUNTER_DATA_SAMPLES overrides the sample count.
// Kernel mode decodes once per window, so the image bounds the samples per window.
bool allocate_counter_data(DeviceState& d) {
  auto size_for = [&](uint64_t n, size_t& bytes) {
    CUpti_PmSampling_GetCounterDataSize_Params sp{CUpti_PmSampling_GetCounterDataSize_Params_STRUCT_SIZE};
    sp.pPmSamplingObject = d.sampler;
    sp.pMetricNames = g_metric_ptrs.data();
    sp.numMetrics = g_metric_ptrs.size();
    sp.maxSamples = (uint32_t)n;
    if (!CUPTI_TRY(cuptiPmSamplingGetCounterDataSize(&sp))) return false;
    bytes = sp.counterDataSize;
    return true;
  };
  uint64_t n = g_counter_data_samples;
  size_t bytes = 0;
  if (!size_for(1000, bytes)) return false;
  g_counter_data_bytes_per_sample = std::max<uint64_t>(1, bytes / 1000);
  if (n == 0) {
    n = std::min<uint64_t>(4000000, std::max<uint64_t>(1000, (g_counter_data_mb << 20) / g_counter_data_bytes_per_sample));
    // Re-initializing the image after each pass costs ~0.2 ms/MB, so in process mode size it for
    // one decode period (with 4x headroom) instead of the whole budget.
    if (g_mode == Mode::kProcess) n = std::min<uint64_t>(n, std::max<uint64_t>(1000, 4 * g_decode_ms * 1000000 / g_interval));
  }
  if (!size_for(n, bytes)) return false;
  try {
    d.counter_data.assign(bytes, 0);
  } catch (const std::bad_alloc&) {
    warn("cannot allocate the counter data image (" + std::to_string(bytes) + " bytes)");
    return false;
  }
  d.capacity = n;
  return init_counter_data(d);
}

// Creates the device sampler object and applies the configuration. Called with g_samp_mu held.
bool enable_sampler(DeviceState& d) {
  CUpti_PmSampling_Enable_Params ep{CUpti_PmSampling_Enable_Params_STRUCT_SIZE};
  ep.deviceIndex = d.device_index;
  if (!CUPTI_TRY(cuptiPmSamplingEnable(&ep))) return false;
  d.sampler = ep.pPmSamplingObject;

  CUpti_PmSampling_SetConfig_Params cp{CUpti_PmSampling_SetConfig_Params_STRUCT_SIZE};
  cp.pPmSamplingObject = d.sampler;
  cp.configSize = d.config.size();
  cp.pConfig = d.config.data();
  cp.hardwareBufferSize = g_hw_buffer_bytes;
  cp.samplingInterval = g_interval;
  cp.triggerMode = g_trigger;
  cp.hwBufferAppendMode = g_keep_latest ? CUPTI_PM_SAMPLING_HARDWARE_BUFFER_APPEND_MODE_KEEP_LATEST
                                        : CUPTI_PM_SAMPLING_HARDWARE_BUFFER_APPEND_MODE_KEEP_OLDEST;
  if (!CUPTI_TRY(cuptiPmSamplingSetConfig(&cp))) {
    CUpti_PmSampling_Disable_Params dp{CUpti_PmSampling_Disable_Params_STRUCT_SIZE};
    dp.pPmSamplingObject = d.sampler;
    (void)cuptiPmSamplingDisable(&dp);
    d.sampler = nullptr;
    return false;
  }
  return true;
}

// Lazily enables PM sampling on a device. Called with g_samp_mu held.
bool setup_device(int device_index) {
  auto& slot = g_devices[device_index];
  if (!slot) slot = std::make_unique<DeviceState>();
  DeviceState& d = *slot;
  if (d.tried) return d.ready;
  d.tried = true;
  d.device_index = device_index;

  ensure_profiler_initialized();
  if (!g_profiler_initialized) return false;

  CUdevice dev = 0;
  if (cuDeviceGet(&dev, device_index) == CUDA_SUCCESS) {
    CUpti_Profiler_DeviceSupported_Params sp{CUpti_Profiler_DeviceSupported_Params_STRUCT_SIZE};
    sp.cuDevice = dev;
    sp.api = CUPTI_PROFILER_PM_SAMPLING;
    if (cuptiProfilerDeviceSupported(&sp) == CUPTI_SUCCESS && sp.isSupported != CUPTI_PROFILER_CONFIGURATION_SUPPORTED) {
      warn("DISABLED: PM sampling not supported on device " + std::to_string(device_index) +
           " (architecture/vGPU/confidential-compute/MIG/WSL configuration)");
      g_enabled.store(false);
      return false;
    }
  }

  if (!get_chip_and_availability(device_index, d.chip_name, d.availability)) return false;
  if (g_metrics.empty()) {
    if (!build_config(d)) {
      g_enabled.store(false);
      return false;
    }
  } else {
    HostObject host;
    size_t passes = 0;
    CUptiResult r = try_config(d.chip_name, d.availability, g_metrics, d.config, passes, host);
    if (r != CUPTI_SUCCESS || passes != 1) {
      warn("PM sampling config failed on device " + std::to_string(device_index) + ": " + result_string(r));
      return false;
    }
    d.host = host.release();
  }

  if (!enable_sampler(d)) return false;

  if (!allocate_counter_data(d)) return false;

  d.ready = true;
  d.used = true;
  if (g_verbose) {
    std::fprintf(stderr, "[%s] device %d (%s): %zu metrics, interval=%llu %s, hw_buffer=%llu B, counter_data=%zu B\n",
                 kToolName, device_index, d.chip_name.c_str(), g_metrics.size(), (unsigned long long)g_interval,
                 g_trigger == CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL ? "ns" : "sysclk",
                 (unsigned long long)g_hw_buffer_bytes, d.counter_data.size());
  }
  return true;
}

// ---------------------------------------------------------------------------------------------
// Decode

// Destroys and recreates the sampler after an unrecoverable decode error. g_samp_mu held.
void reset_sampler_locked(DeviceState& d) {
  const bool was_started = d.started;
  if (d.sampler) {
    if (d.started) {
      CUpti_PmSampling_Stop_Params sp{CUpti_PmSampling_Stop_Params_STRUCT_SIZE};
      sp.pPmSamplingObject = d.sampler;
      (void)cuptiPmSamplingStop(&sp);
    }
    CUpti_PmSampling_Disable_Params dp{CUpti_PmSampling_Disable_Params_STRUCT_SIZE};
    dp.pPmSamplingObject = d.sampler;
    (void)cuptiPmSamplingDisable(&dp);
    d.sampler = nullptr;
  }
  d.started = false;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_sampler_resets++;
  }
  bool ok = enable_sampler(d);
  if (ok) ok = allocate_counter_data(d);
  if (!ok) {
    d.ready = false;
    warn("DISABLED: could not recreate the PM sampler after a decode error");
    g_enabled.store(false);
    return;
  }
  if (was_started) {
    CUpti_PmSampling_Start_Params st{CUpti_PmSampling_Start_Params_STRUCT_SIZE};
    st.pPmSamplingObject = d.sampler;
    if (CUPTI_TRY(cuptiPmSamplingStart(&st))) d.started = true;
  }
}

// Decodes everything currently in the hardware buffer into g_samples. g_samp_mu must be held.
void drain_locked(DeviceState& d, uint32_t window) {
  if (!d.ready || !d.sampler) return;
  std::vector<double> vals(g_metric_ptrs.size());
  for (int iter = 0; iter < 1000000; ++iter) {
    CUpti_PmSampling_DecodeData_Params dp{CUpti_PmSampling_DecodeData_Params_STRUCT_SIZE};
    dp.pPmSamplingObject = d.sampler;
    dp.pCounterDataImage = d.counter_data.data();
    dp.counterDataImageSize = d.counter_data.size();
    const auto t_dec0 = std::chrono::steady_clock::now();
    CUptiResult r = cuptiPmSamplingDecodeData(&dp);
    const auto t_dec1 = std::chrono::steady_clock::now();
    if (r != CUPTI_SUCCESS) {
      // With KEEP_OLDEST, a full hardware buffer is reported as an error here (observed:
      // CUPTI_ERROR_OUT_OF_MEMORY on GH100) and the sampler stays unusable; recreate it.
      bool first = false;
      {
        std::lock_guard<std::mutex> lock(g_mutex);
        first = (g_decode_errors++ == 0);
        if (window && window <= g_captures.size()) g_captures[window - 1].hw_overflow++;
      }
      if (first)
        warn("cuptiPmSamplingDecodeData failed: " + result_string(r) +
             " - the hardware buffer overflowed (sample data rate exceeds decode rate or buffer size); samples "
             "were lost. Use fewer metrics, a longer IKP_CUPTI_PMSAMP_INTERVAL, or a larger "
             "IKP_CUPTI_PMSAMP_HW_BUFFER_BYTES. Recreating the sampler.");
      reset_sampler_locked(d);
      return;
    }
    {
      std::lock_guard<std::mutex> lock(g_mutex);
      g_decode_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t_dec1 - t_dec0).count();
    }
    if (dp.overflow) {
      bool first = false;
      {
        std::lock_guard<std::mutex> lock(g_mutex);
        first = (g_hw_overflow_events++ == 0);
        if (window && window <= g_captures.size()) g_captures[window - 1].hw_overflow++;
      }
      if (first)
        warn("hardware buffer overflow: samples were lost (raise IKP_CUPTI_PMSAMP_HW_BUFFER_BYTES or "
             "IKP_CUPTI_PMSAMP_INTERVAL, or lower IKP_CUPTI_PMSAMP_DECODE_MS)");
    }
    CUpti_PmSampling_GetCounterDataInfo_Params ip{CUpti_PmSampling_GetCounterDataInfo_Params_STRUCT_SIZE};
    ip.pCounterDataImage = d.counter_data.data();
    ip.counterDataImageSize = d.counter_data.size();
    if (!CUPTI_TRY(cuptiPmSamplingGetCounterDataInfo(&ip))) return;

    const auto t_ev0 = std::chrono::steady_clock::now();
    std::vector<Sample> batch;
    batch.reserve(ip.numCompletedSamples);
    uint64_t fails = 0, anomalous = 0;
    for (size_t i = 0; i < ip.numCompletedSamples; ++i) {
      CUpti_PmSampling_CounterData_GetSampleInfo_Params si{
          CUpti_PmSampling_CounterData_GetSampleInfo_Params_STRUCT_SIZE};
      si.pPmSamplingObject = d.sampler;
      si.pCounterDataImage = d.counter_data.data();
      si.counterDataImageSize = d.counter_data.size();
      si.sampleIndex = i;
      if (cuptiPmSamplingCounterDataGetSampleInfo(&si) != CUPTI_SUCCESS) {
        fails++;
        continue;
      }
      // The first sample after cuptiPmSamplingStart spans the whole idle time since the previous
      // stop (observed: hundreds of ms) and its values are not meaningful; drop such samples.
      if (si.endTimestamp <= si.startTimestamp || si.endTimestamp - si.startTimestamp > g_max_sample_ns) {
        anomalous++;
        continue;
      }
      CUpti_Profiler_Host_EvaluateToGpuValues_Params ev{CUpti_Profiler_Host_EvaluateToGpuValues_Params_STRUCT_SIZE};
      ev.pHostObject = d.host;
      ev.pCounterDataImage = d.counter_data.data();
      ev.counterDataImageSize = d.counter_data.size();
      ev.ppMetricNames = g_metric_ptrs.data();
      ev.numMetrics = g_metric_ptrs.size();
      ev.rangeIndex = i;
      ev.pMetricValues = vals.data();
      if (cuptiProfilerHostEvaluateToGpuValues(&ev) != CUPTI_SUCCESS) {
        fails++;
        continue;
      }
      Sample s;
      s.start = si.startTimestamp;
      s.end = si.endTimestamp;
      s.window = window;
      s.values = vals;
      batch.push_back(std::move(s));
    }
    {
      std::lock_guard<std::mutex> lock(g_mutex);
      g_eval_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
                                                                                  t_ev0).count();
      g_decode_passes++;
      g_eval_failures += fails;
      g_anomalous_samples += anomalous;
      for (auto& s : batch) {
        if (g_samples.size() >= g_max_samples) {
          if (g_samples_dropped++ == 0)
            g_warnings.push_back("IKP_CUPTI_PMSAMP_MAX_SAMPLES reached; later samples are dropped");
          continue;
        }
        g_samples.push_back(std::move(s));
      }
    }
    if (!init_counter_data(d)) return;
    // A pass that did not fill the image consumed everything available. On GH100 a full image
    // means the decoder skipped the remaining records of that pass (they are not returned by a
    // second DecodeData call), so the image must hold all samples of one pass.
    if (ip.numCompletedSamples < d.capacity) break;
    {
      std::lock_guard<std::mutex> lock(g_mutex);
      g_counter_data_full++;
      if (window && window <= g_captures.size()) g_captures[window - 1].counter_data_full = true;
    }
    if (g_counter_data_full == 1)
      warn("counter data image full (" + std::to_string(d.capacity) +
           " samples per decode pass): later samples of that pass were dropped. Raise "
           "IKP_CUPTI_PMSAMP_COUNTER_DATA_MB, use fewer metrics or a longer interval");
    if (iter >= 64) break;
  }
}

void decode_thread_main() {
  while (!g_decode_stop.load()) {
    {
      std::unique_lock<std::mutex> lk(g_decode_cv_mu);
      g_decode_cv.wait_for(lk, std::chrono::milliseconds(g_decode_ms), [] { return g_decode_stop.load(); });
    }
    if (g_decode_stop.load()) break;
    if (g_mode == Mode::kKernel && !g_kernel_decode_thread) continue;
    std::lock_guard<std::mutex> lock(g_samp_mu);
    if (g_active_device < 0) continue;
    auto it = g_devices.find(g_active_device);
    if (it == g_devices.end() || !it->second || !it->second->started) continue;
    drain_locked(*it->second, g_active_window);
  }
}

void ensure_decode_thread() {
  bool expected = false;
  if (!g_decode_thread_started.compare_exchange_strong(expected, true)) return;
  g_decode_thread = std::thread(decode_thread_main);
}

// g_samp_mu must be held.
bool start_locked(DeviceState& d, uint32_t window) {
  if (d.started) return true;
  // The counter data image is re-initialized after every decode pass, so it is clean here.
  CUpti_PmSampling_Start_Params p{CUpti_PmSampling_Start_Params_STRUCT_SIZE};
  p.pPmSamplingObject = d.sampler;
  if (!CUPTI_TRY(cuptiPmSamplingStart(&p))) return false;
  d.started = true;
  g_active_window = window;
  g_active_device = d.device_index;
  return true;
}

// g_samp_mu must be held.
void stop_locked(DeviceState& d) {
  if (!d.started) return;
  // Stop first, then decode: decoding is slow on the host (tens of us per sample), and a
  // sampler left running during the decode keeps filling (and overflowing) the hardware buffer.
  CUpti_PmSampling_Stop_Params p{CUpti_PmSampling_Stop_Params_STRUCT_SIZE};
  p.pPmSamplingObject = d.sampler;
  (void)CUPTI_TRY(cuptiPmSamplingStop(&p));
  d.started = false;
  drain_locked(d, g_active_window);
  g_active_device = -1;
}

// ---------------------------------------------------------------------------------------------
// Activity (kernel start/end timestamps)

void CUPTIAPI activity_buffer_requested(uint8_t** buffer, size_t* size, size_t* max_records) {
  *max_records = 0;
  void* ptr = nullptr;
  if (posix_memalign(&ptr, 8, g_activity_buffer_size) != 0) ptr = nullptr;
  *buffer = (uint8_t*)ptr;
  *size = ptr ? g_activity_buffer_size : 0;
}

void CUPTIAPI activity_buffer_completed(CUcontext ctx, uint32_t stream_id, uint8_t* buffer, size_t, size_t valid) {
  CUpti_Activity* rec = nullptr;
  std::vector<KernelActivity> batch;
  while (buffer && cuptiActivityGetNextRecord(buffer, valid, &rec) == CUPTI_SUCCESS) {
    if (rec->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL && rec->kind != CUPTI_ACTIVITY_KIND_KERNEL) continue;
    const auto* k = reinterpret_cast<const CUpti_ActivityKernel11*>(rec);
    KernelActivity a;
    a.correlation_id = k->correlationId;
    a.device_id = k->deviceId;
    a.stream_id = k->streamId;
    a.graph_id = k->graphId;
    a.graph_node_id = k->graphNodeId;
    a.start = k->start;
    a.end = k->end;
    a.grid[0] = k->gridX;
    a.grid[1] = k->gridY;
    a.grid[2] = k->gridZ;
    a.block[0] = k->blockX;
    a.block[1] = k->blockY;
    a.block[2] = k->blockZ;
    a.static_smem = k->staticSharedMemory;
    a.dynamic_smem = k->dynamicSharedMemory;
    a.registers = k->registersPerThread;
    a.name = k->name ? k->name : "";
    batch.push_back(std::move(a));
  }
  size_t dropped = 0;
  if (buffer) (void)cuptiActivityGetNumDroppedRecords(ctx, stream_id, &dropped);
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    for (auto& a : batch) {
      g_kernel_activity_records++;
      auto& v = g_kernels_by_corr[a.correlation_id];
      if (v.empty()) g_kernel_corr_order.push_back(a.correlation_id);
      if (v.size() < 100000) v.push_back(std::move(a));
    }
    if (dropped) g_warnings.push_back("kernel activity records dropped: " + std::to_string(dropped));
  }
  free(buffer);
}

bool try_claim_activity_callbacks_owner() {
  static constexpr const char* kOwnerEnv = "IKP_CUPTI_ACTIVITY_CALLBACKS_OWNER";
  const char* cur = std::getenv(kOwnerEnv);
  if (!cur || !*cur) {
    std::string val = std::string("pmsamp:") + std::to_string((uint64_t)getpid());
    (void)setenv(kOwnerEnv, val.c_str(), 0);
    return true;
  }
  return std::string(cur).rfind("pmsamp:", 0) == 0;
}

void enable_activity() {
  if (!try_claim_activity_callbacks_owner()) {
    warn("CUPTI activity callbacks owned by another tool; kernel start/end timestamps unavailable");
    return;
  }
  if (!CUPTI_TRY(cuptiActivityRegisterCallbacks(activity_buffer_requested, activity_buffer_completed))) return;
  if (cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) != CUPTI_SUCCESS) {
    if (!CUPTI_TRY(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_KERNEL))) return;
  }
  g_activity_enabled = true;
}

// ---------------------------------------------------------------------------------------------
// Metric listing (IKP_CUPTI_PMSAMP_LIST=1)

void list_metrics(int device_index) {
  ensure_profiler_initialized();
  std::string chip;
  std::vector<uint8_t> avail;
  if (!get_chip_and_availability(device_index, chip, avail)) return;
  HostObject host;
  if (!CUPTI_TRY(host.init(chip, avail))) return;

  struct Entry {
    std::string name;
    const char* type;
    std::string desc;
    std::string unit;
  };
  std::vector<Entry> entries;
  const char* type_names[] = {"counter", "ratio", "throughput"};
  for (int t = 0; t < (int)CUPTI_METRIC_TYPE__COUNT; ++t) {
    CUpti_Profiler_Host_GetBaseMetrics_Params bp{CUpti_Profiler_Host_GetBaseMetrics_Params_STRUCT_SIZE};
    bp.pHostObject = host.obj;
    bp.metricType = (CUpti_MetricType)t;
    if (!CUPTI_TRY(cuptiProfilerHostGetBaseMetrics(&bp))) continue;
    for (size_t i = 0; i < bp.numMetrics; ++i) {
      Entry e;
      e.name = bp.ppMetricNames[i];
      e.type = type_names[t];
      CUpti_Profiler_Host_GetMetricProperties_Params pp{CUpti_Profiler_Host_GetMetricProperties_Params_STRUCT_SIZE};
      pp.pHostObject = host.obj;
      pp.pMetricName = bp.ppMetricNames[i];
      if (cuptiProfilerHostGetMetricProperties(&pp) == CUPTI_SUCCESS) {
        e.desc = pp.pDescription ? pp.pDescription : "";
        e.unit = pp.pHwUnit ? pp.pHwUnit : "";
        if (pp.pDimUnit && *pp.pDimUnit) e.unit += std::string(e.unit.empty() ? "" : " / ") + pp.pDimUnit;
      }
      entries.push_back(std::move(e));
    }
  }
  std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) { return a.name < b.name; });

  // Named single-pass metric sets for this chip (what Nsight tools sample together).
  std::vector<std::pair<std::string, std::vector<std::string>>> sets;
  {
    CUpti_Profiler_Host_GetSinglePassSets_Params sp{CUpti_Profiler_Host_GetSinglePassSets_Params_STRUCT_SIZE};
    sp.pChipName = chip.c_str();
    if (cuptiProfilerHostGetSinglePassSets(&sp) == CUPTI_SUCCESS && sp.numOfSinglePassSets) {
      std::vector<const char*> names(sp.numOfSinglePassSets);
      sp.ppSinglePassSets = names.data();
      if (cuptiProfilerHostGetSinglePassSets(&sp) == CUPTI_SUCCESS) {
        for (const char* set_name : names) {
          if (!set_name) continue;
          CUpti_Profiler_Host_GetMetricsInSinglePassSet_Params mp{
              CUpti_Profiler_Host_GetMetricsInSinglePassSet_Params_STRUCT_SIZE};
          mp.pChipName = chip.c_str();
          mp.pSinglePassSetName = set_name;
          std::vector<std::string> mlist;
          if (cuptiProfilerHostGetMetricsInSinglePassSet(&mp) == CUPTI_SUCCESS) {
            std::vector<uint8_t> buf(mp.metricsBufferSize);
            std::vector<size_t> idx(mp.numOfMetricsInSinglePassSet);
            mp.pMetricsBuffer = buf.data();
            mp.pMetricsIndicesBuffer = idx.data();
            if (cuptiProfilerHostGetMetricsInSinglePassSet(&mp) == CUPTI_SUCCESS)
              for (size_t i : idx)
                if (i < buf.size()) mlist.emplace_back((const char*)&buf[i]);
          }
          sets.emplace_back(set_name, std::move(mlist));
        }
      }
    }
  }

  // Check the requested (or default) set on this device.
  DeviceState probe;
  probe.chip_name = chip;
  probe.availability = avail;
  const bool config_ok = build_config(probe);
  if (probe.host) {
    CUpti_Profiler_Host_Deinitialize_Params dp{CUpti_Profiler_Host_Deinitialize_Params_STRUCT_SIZE};
    dp.pHostObject = probe.host;
    (void)cuptiProfilerHostDeinitialize(&dp);
  }

  std::printf("%s: chip=%s device=%d: %zu base metrics available for PM sampling\n", kToolName, chip.c_str(),
              device_index, entries.size());
  for (const auto& e : entries) std::printf("PMSAMP_METRIC: %-64s %-10s %s\n", e.name.c_str(), e.type, e.desc.c_str());
  std::printf("%s: requested set (%zu metrics) -> %zu accepted in one pass%s\n", kToolName, g_metric_request.size(),
              g_metrics.size(), config_ok ? "" : " (config FAILED)");
  for (const auto& st : sets) {
    std::printf("PMSAMP_SET: %s (%zu metrics)\n", st.first.c_str(), st.second.size());
    for (const auto& m : st.second) std::printf("PMSAMP_SET_METRIC: %s %s\n", st.first.c_str(), m.c_str());
  }
  for (const auto& m : g_metrics) std::printf("PMSAMP_ACCEPTED: %s\n", m.c_str());
  for (const auto& m : g_dropped_metrics) std::printf("PMSAMP_DROPPED: %s\n", m.c_str());
  std::fflush(stdout);

  const std::string tmp = g_output_path + ".tmp." + std::to_string((uint64_t)getpid());
  std::ofstream out(tmp);
  if (!out.is_open()) return;
  out << "{\"tool\":\"" << kToolName << "\",\"version\":" << kToolVersion << ",\"pid\":" << (uint64_t)getpid();
  out << ",\"list\":true,\"chip\":\"" << ikp_cupti::json_escape(chip) << "\",\"device\":" << device_index;
  out << ",\"supported_metrics\":[";
  for (size_t i = 0; i < entries.size(); ++i) {
    if (i) out << ",\n";
    out << "{\"name\":\"" << ikp_cupti::json_escape(entries[i].name) << "\",\"type\":\"" << entries[i].type
        << "\",\"unit\":\"" << ikp_cupti::json_escape(entries[i].unit) << "\",\"description\":\""
        << ikp_cupti::json_escape(entries[i].desc) << "\"}";
  }
  out << "],\"single_pass_sets\":{";
  for (size_t i = 0; i < sets.size(); ++i) {
    out << (i ? "," : "") << "\"" << ikp_cupti::json_escape(sets[i].first) << "\":";
    json_str_array(out, sets[i].second);
  }
  out << "},\"requested_metrics\":";
  json_str_array(out, g_metric_request);
  out << ",\"accepted_metrics\":";
  json_str_array(out, g_metrics);
  out << ",\"dropped_metrics\":";
  json_str_array(out, g_dropped_metrics);
  out << ",\"config_ok\":" << (config_ok ? "true" : "false");
  std::vector<std::string> warnings;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    warnings = g_warnings;
  }
  out << ",\"warnings\":";
  json_str_array(out, warnings);
  out << "}\n";
  out.close();
  std::rename(tmp.c_str(), g_output_path.c_str());
}

// ---------------------------------------------------------------------------------------------
// Clock calibration: %globaltimer (IKP trace macros) vs CUPTI timestamps (activity + PM samples)
//
// CUPTI converts GPU timestamps to its own (CPU-normalized) time base, so CUPTI kernel and PM
// sample timestamps are NOT raw %globaltimer values. A one-thread probe kernel stores
// %globaltimer at its first and last instruction; its CUPTI activity record gives start/end in
// CUPTI time. The offset X (cupti = globaltimer + X) satisfies
//   act.start - gt_first <= X <= act.end - gt_last.

const char* kClockProbePtx = R"PTX(
.version 7.0
.target sm_70
.address_size 64
.visible .entry ikp_pmsamp_clock_probe(.param .u64 out)
{
  .reg .b64 %rd<5>;
  ld.param.u64 %rd1, [out];
  cvta.to.global.u64 %rd2, %rd1;
  mov.u64 %rd3, %globaltimer;
  mov.u64 %rd4, %globaltimer;
  st.global.u64 [%rd2], %rd3;
  st.global.u64 [%rd2+8], %rd4;
  ret;
}
)PTX";
constexpr const char* kClockProbeName = "ikp_pmsamp_clock_probe";

struct Calibration {
  uint64_t host_launch_ns = 0;  // cuptiGetTimestamp() right before the probe launch
  uint32_t correlation_id = 0;
  uint64_t gt_first = 0;
  uint64_t gt_last = 0;
};

struct ProbeModule {
  CUmodule module = nullptr;
  CUfunction fn = nullptr;
  CUdeviceptr buf = 0;
  bool failed = false;
};

std::mutex g_calib_mu;
std::vector<Calibration> g_calibrations;
std::unordered_map<CUcontext, ProbeModule> g_probe_modules;
std::atomic<CUcontext> g_last_ctx{nullptr};
bool g_calibrate = true;
uint64_t g_calib_windows = 256;  // kernel mode: calibrate after the first N windows
thread_local bool tls_calibrating = false;
thread_local uint32_t tls_calib_corr = 0;

// Launches the probe kernel `n` times on `ctx` (synchronizes the context). Must not be called
// while a capture window is sampling.
void calibrate_clock(CUcontext ctx, int n) {
  if (!g_calibrate || !g_activity_enabled || !ctx) return;
  std::lock_guard<std::mutex> lock(g_calib_mu);
  if (cuCtxPushCurrent(ctx) != CUDA_SUCCESS) return;
  ProbeModule& pm = g_probe_modules[ctx];
  if (!pm.module && !pm.failed) {
    if (cuModuleLoadData(&pm.module, kClockProbePtx) != CUDA_SUCCESS ||
        cuModuleGetFunction(&pm.fn, pm.module, kClockProbeName) != CUDA_SUCCESS || cuMemAlloc(&pm.buf, 16) != CUDA_SUCCESS) {
      pm.failed = true;
      warn("clock probe kernel unavailable; globaltimer offset not calibrated");
    }
  }
  if (!pm.failed) {
    (void)cuCtxSynchronize();
    for (int i = 0; i < n; ++i) {
      void* args[] = {&pm.buf};
      tls_calibrating = true;
      tls_calib_corr = 0;
      const uint64_t host_ns = cupti_now();
      CUresult r = cuLaunchKernel(pm.fn, 1, 1, 1, 1, 1, 1, 0, nullptr, args, nullptr);
      tls_calibrating = false;
      uint64_t h[2] = {0, 0};
      if (r != CUDA_SUCCESS || cuCtxSynchronize() != CUDA_SUCCESS || cuMemcpyDtoH(h, pm.buf, 16) != CUDA_SUCCESS) break;
      if (h[0]) g_calibrations.push_back({host_ns, tls_calib_corr, h[0], h[1]});
    }
  }
  CUcontext popped = nullptr;
  (void)cuCtxPopCurrent(&popped);
}

// ---------------------------------------------------------------------------------------------
// Output

void write_sample(std::ostream& out, const Sample& s) {
  out << "{\"start_ns\":" << s.start << ",\"end_ns\":" << s.end << ",\"values\":{";
  for (size_t m = 0; m < g_metrics.size() && m < s.values.size(); ++m) {
    if (m) out << ",";
    out << "\"" << ikp_cupti::json_escape(g_metrics[m]) << "\":";
    json_double(out, s.values[m]);
  }
  out << "}}";
}

void write_kernel(std::ostream& out, const KernelActivity& k) {
  out << "{\"name\":\"" << ikp_cupti::json_escape(k.name) << "\",\"correlation_id\":" << k.correlation_id
      << ",\"device_id\":" << k.device_id << ",\"stream_id\":" << k.stream_id << ",\"start_ns\":" << k.start
      << ",\"end_ns\":" << k.end << ",\"grid\":[" << k.grid[0] << "," << k.grid[1] << "," << k.grid[2]
      << "],\"block\":[" << k.block[0] << "," << k.block[1] << "," << k.block[2]
      << "],\"static_smem\":" << k.static_smem << ",\"dynamic_smem\":" << k.dynamic_smem
      << ",\"registers\":" << k.registers;
  if (k.graph_id) out << ",\"graph_id\":" << k.graph_id << ",\"graph_node_id\":" << k.graph_node_id;
  out << "}";
}

void write_json() {
  std::vector<Capture> captures;
  std::vector<Sample> samples;
  std::unordered_map<uint32_t, std::vector<KernelActivity>> kernels;
  std::vector<uint32_t> corr_order;
  std::vector<std::string> warnings;
  uint64_t dropped, overflow, passes, eval_fail, selected_seen, act_records;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    captures = g_captures;
    samples.swap(g_samples);
    kernels.swap(g_kernels_by_corr);
    corr_order = g_kernel_corr_order;
    warnings = g_warnings;
    dropped = g_samples_dropped;
    overflow = g_hw_overflow_events;
    passes = g_decode_passes;
    eval_fail = g_eval_failures;
    selected_seen = g_selected_launches_seen;
    act_records = g_kernel_activity_records;
  }
  std::stable_sort(samples.begin(), samples.end(), [](const Sample& a, const Sample& b) {
    return a.window != b.window ? a.window < b.window : a.start < b.start;
  });

  std::string chip;
  std::vector<int> devices;
  for (auto& kv : g_devices) {
    if (!kv.second || !kv.second->used) continue;
    devices.push_back(kv.first);
    chip = kv.second->chip_name;
  }

  if (g_mode == Mode::kKernel) {
    for (auto& c : captures) {
      auto it = kernels.find(c.correlation_id);
      if (it != kernels.end())
        for (const auto& k : it->second)
          if (k.name != kClockProbeName) c.kernels.push_back(k);
    }
  } else {
    // Process mode: captures are the kernel activity records of the selected kernels.
    uint64_t seen = 0;
    for (uint32_t corr : corr_order) {
      auto it = kernels.find(corr);
      if (it == kernels.end()) continue;
      for (const auto& k : it->second) {
        if (k.name == kClockProbeName || !g_filter.match(k.name.c_str())) continue;
        if (seen++ < g_skip) continue;
        if (captures.size() >= g_max_captures) break;
        Capture c;
        c.id = (uint32_t)captures.size() + 1;
        c.correlation_id = corr;
        c.kernel_name = k.name;
        c.api = "activity";
        c.is_graph = k.graph_id != 0;
        c.device_index = k.device_id;
        for (int i = 0; i < 3; ++i) {
          c.grid[i] = (uint32_t)k.grid[i];
          c.block[i] = (uint32_t)k.block[i];
        }
        c.shared_mem_bytes = (uint32_t)(k.static_smem + k.dynamic_smem);
        c.stream = k.stream_id;
        c.window_start_ns = k.start > g_margin_ns ? k.start - g_margin_ns : 0;
        c.window_end_ns = k.end + g_margin_ns;
        c.kernels.push_back(k);
        captures.push_back(std::move(c));
      }
    }
  }

  const std::string tmp_path = g_output_path + ".tmp." + std::to_string((uint64_t)getpid());
  std::ofstream out(tmp_path);
  if (!out.is_open()) {
    std::fprintf(stderr, "%s: cannot open %s\n", kToolName, tmp_path.c_str());
    return;
  }
  const bool time_trigger = g_trigger == CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL;
  out << "{\"tool\":\"" << kToolName << "\",\"version\":" << kToolVersion;
  out << ",\"pid\":" << (uint64_t)getpid() << ",\"timestamp_ns\":" << wall_now();
  out << ",\"chip\":\"" << ikp_cupti::json_escape(chip) << "\",\"devices\":[";
  for (size_t i = 0; i < devices.size(); ++i) out << (i ? "," : "") << devices[i];
  out << "]";
  out << ",\"mode\":\"" << (g_mode == Mode::kKernel ? "kernel" : "process") << "\"";
  out << ",\"trigger\":\"" << (time_trigger ? "gpu_time" : "sysclk") << "\"";
  out << ",\"interval\":" << g_interval << ",\"interval_unit\":\"" << (time_trigger ? "ns" : "sysclk_cycles") << "\"";
  out << ",\"append_mode\":\"" << (g_keep_latest ? "keep_latest" : "keep_oldest") << "\"";
  uint64_t capacity = 0;
  for (auto& kv : g_devices)
    if (kv.second) capacity = std::max(capacity, kv.second->capacity);
  out << ",\"hw_buffer_bytes\":" << g_hw_buffer_bytes << ",\"counter_data_samples\":" << capacity;
  out << ",\"kernel_regex\":\"" << ikp_cupti::json_escape(g_filter.pattern) << "\"";
  out << ",\"sync_before\":" << (g_sync_before ? "true" : "false");
  out << ",\"margin_ns\":" << g_margin_ns;
  out << ",\"metrics\":";
  json_str_array(out, g_metrics);
  out << ",\"dropped_metrics\":";
  json_str_array(out, g_dropped_metrics);
  out << ",\"kernel_timestamps\":\"" << (g_activity_enabled ? "cupti_activity" : "unavailable") << "\"";
  std::vector<std::pair<uint64_t, double>> cal_points;  // (cupti time, offset midpoint)
  {
    // cupti_time = globaltimer + offset; offset in [lo, hi] per probe launch.
    std::vector<Calibration> cal;
    {
      std::lock_guard<std::mutex> lock(g_calib_mu);
      cal = g_calibrations;
    }
    // Probe launches made from inside a launch callback share the outer launch's correlation id,
    // so match each probe launch to the first probe activity record that starts after the host
    // timestamp taken right before the launch (launches are fully serialized).
    std::vector<const KernelActivity*> probes;
    for (const auto& kv : kernels)
      for (const auto& k : kv.second)
        if (k.name == kClockProbeName) probes.push_back(&k);
    std::sort(probes.begin(), probes.end(), [](const KernelActivity* a, const KernelActivity* b) { return a->start < b->start; });
    std::sort(cal.begin(), cal.end(), [](const Calibration& a, const Calibration& b) { return a.host_launch_ns < b.host_launch_ns; });
    std::vector<std::pair<Calibration, const KernelActivity*>> matched;
    size_t pi = 0;
    for (size_t ci = 0; ci < cal.size(); ++ci) {
      while (pi < probes.size() && probes[pi]->start < cal[ci].host_launch_ns) ++pi;
      if (pi >= probes.size()) break;
      const uint64_t next_host = ci + 1 < cal.size() ? cal[ci + 1].host_launch_ns : UINT64_MAX;
      if (probes[pi]->start < next_host) matched.push_back({cal[ci], probes[pi++]});
    }
    std::vector<double> mids, halfs;
    out << ",\"clock\":{\"pm_samples_and_kernels\":\"cupti_time\",\"calibrations\":[";
    bool first = true;
    for (const auto& mk : matched) {
      const Calibration& cb = mk.first;
      const KernelActivity& k = *mk.second;
      const int64_t lo = (int64_t)k.start - (int64_t)cb.gt_first;
      const int64_t hi = (int64_t)k.end - (int64_t)cb.gt_last;
      out << (first ? "" : ",") << "{\"cupti_start_ns\":" << k.start << ",\"cupti_end_ns\":" << k.end
          << ",\"globaltimer_first\":" << cb.gt_first << ",\"globaltimer_last\":" << cb.gt_last
          << ",\"offset_lo_ns\":" << lo << ",\"offset_hi_ns\":" << hi << "}";
      first = false;
      mids.push_back(0.5 * ((double)lo + (double)hi));
      halfs.push_back(0.5 * std::fabs((double)hi - (double)lo));
      cal_points.emplace_back(k.start, mids.back());
    }
    out << "]";
    if (!mids.empty()) {
      std::vector<double> m = mids, h = halfs;
      std::sort(m.begin(), m.end());
      std::sort(h.begin(), h.end());
      char buf[64];
      std::snprintf(buf, sizeof(buf), "%.0f", m[m.size() / 2]);
      out << ",\"globaltimer_to_cupti_offset_ns\":" << buf;
      std::snprintf(buf, sizeof(buf), "%.0f", h[h.size() / 2]);
      out << ",\"offset_uncertainty_ns\":" << buf;
      std::snprintf(buf, sizeof(buf), "%.0f", m.back() - m.front());
      out << ",\"offset_spread_ns\":" << buf;
    }
    out << "}";
  }
  out << ",\"stats\":{\"samples_total\":" << samples.size() << ",\"samples_dropped\":" << dropped
      << ",\"hw_overflow_events\":" << overflow << ",\"decode_passes\":" << passes
      << ",\"eval_failures\":" << eval_fail << ",\"selected_launches_seen\":" << selected_seen
      << ",\"kernel_activity_records\":" << act_records << ",\"captures\":" << captures.size()
      << ",\"decode_errors\":" << g_decode_errors << ",\"sampler_resets\":" << g_sampler_resets
      << ",\"decode_host_ms\":" << g_decode_ns / 1e6 << ",\"eval_host_ms\":" << g_eval_ns / 1e6
      << ",\"counter_data_bytes_per_sample\":" << g_counter_data_bytes_per_sample
      << ",\"counter_data_full_passes\":" << g_counter_data_full
      << ",\"anomalous_samples_dropped\":" << g_anomalous_samples << "}";

  std::sort(cal_points.begin(), cal_points.end());
  // Offset at time t: linear interpolation between the nearest calibrations around t.
  auto offset_at = [&](uint64_t t, double& off) {
    if (cal_points.empty()) return false;
    auto it = std::lower_bound(cal_points.begin(), cal_points.end(), std::make_pair(t, -1e300));
    if (it == cal_points.begin()) {
      off = it->second;
    } else if (it == cal_points.end()) {
      off = cal_points.back().second;
    } else {
      const auto& a = *(it - 1);
      const auto& b = *it;
      const double f = b.first > a.first ? (double)(t - a.first) / (double)(b.first - a.first) : 0.0;
      off = a.second + f * (b.second - a.second);
    }
    return true;
  };
  out << ",\"captures\":[";
  for (size_t ci = 0; ci < captures.size(); ++ci) {
    const Capture& c = captures[ci];
    if (ci) out << ",\n";
    uint64_t kstart = 0, kend = 0;
    for (const auto& k : c.kernels) {
      if (!kstart || k.start < kstart) kstart = k.start;
      if (k.end > kend) kend = k.end;
    }
    std::string name = c.kernel_name;
    if (name.empty() && !c.kernels.empty())
      name = c.kernels.size() == 1 ? c.kernels[0].name : ("graph(" + std::to_string(c.kernels.size()) + " kernels)");
    out << "{\"capture_id\":" << c.id << ",\"kernel\":\"" << ikp_cupti::json_escape(name) << "\"";
    out << ",\"api\":\"" << ikp_cupti::json_escape(c.api) << "\",\"is_graph\":" << (c.is_graph ? "true" : "false");
    out << ",\"correlation_id\":" << c.correlation_id << ",\"device\":" << c.device_index;
    out << ",\"launch\":{\"grid\":[" << c.grid[0] << "," << c.grid[1] << "," << c.grid[2] << "],\"block\":["
        << c.block[0] << "," << c.block[1] << "," << c.block[2] << "],\"shared_mem_bytes\":" << c.shared_mem_bytes
        << ",\"stream\":" << c.stream << "}";
    out << ",\"window_start_ns\":" << c.window_start_ns << ",\"window_end_ns\":" << c.window_end_ns;
    out << ",\"kernel_start_ns\":" << kstart << ",\"kernel_end_ns\":" << kend;
    {
      double off = 0;
      if (offset_at(kstart ? kstart : c.window_start_ns, off)) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.0f", off);
        out << ",\"globaltimer_to_cupti_offset_ns\":" << buf;
      }
    }
    out << ",\"hw_overflow\":" << c.hw_overflow << ",\"counter_data_full\":" << (c.counter_data_full ? "true" : "false");
    if (g_mode == Mode::kKernel)
      out << ",\"start_call_ns\":" << c.start_call_ns << ",\"stop_call_ns\":" << c.stop_call_ns;
    out << ",\"kernels\":[";
    for (size_t k = 0; k < c.kernels.size() && k < 4096; ++k) {
      if (k) out << ",";
      write_kernel(out, c.kernels[k]);
    }
    out << "],\"samples\":[";
    bool first = true;
    auto emit = [&](const Sample& s) {
      out << (first ? "\n" : ",\n");
      first = false;
      write_sample(out, s);
    };
    if (g_mode == Mode::kKernel) {
      auto lo = std::lower_bound(samples.begin(), samples.end(), c.id,
                                 [](const Sample& s, uint32_t w) { return s.window < w; });
      for (auto s = lo; s != samples.end() && s->window == c.id; ++s) emit(*s);
    } else {
      // Samples are sorted by start and do not overlap; take those overlapping the window.
      auto lo = std::lower_bound(samples.begin(), samples.end(), c.window_start_ns,
                                 [](const Sample& s, uint64_t t) { return s.end < t; });
      for (auto s = lo; s != samples.end() && s->start <= c.window_end_ns; ++s)
        if (s->end >= c.window_start_ns) emit(*s);
    }
    out << "]}";
  }
  out << "]";

  if (g_dump_all) {
    out << ",\"timeline\":[";
    for (size_t i = 0; i < samples.size(); ++i) {
      out << (i ? ",\n" : "\n");
      write_sample(out, samples[i]);
    }
    out << "],\"all_kernels\":[";
    bool first = true;
    for (uint32_t corr : corr_order) {
      auto it = kernels.find(corr);
      if (it == kernels.end()) continue;
      for (const auto& k : it->second) {
        out << (first ? "\n" : ",\n");
        first = false;
        write_kernel(out, k);
      }
    }
    out << "]";
  }

  out << ",\"warnings\":";
  json_str_array(out, warnings);
  out << "}\n";
  out.close();
  if (std::rename(tmp_path.c_str(), g_output_path.c_str()) != 0) {
    std::fprintf(stderr, "%s: rename failed: %s -> %s\n", kToolName, tmp_path.c_str(), g_output_path.c_str());
  } else if (g_verbose) {
    std::fprintf(stderr, "[%s] wrote %zu captures, %zu samples -> %s\n", kToolName, captures.size(), samples.size(),
                 g_output_path.c_str());
  }
}

// ---------------------------------------------------------------------------------------------
// Windowing

void stop_all_and_drain() {
  std::lock_guard<std::mutex> lock(g_samp_mu);
  for (auto& kv : g_devices)
    if (kv.second && kv.second->started) stop_locked(*kv.second);
}

void dbg(const char* what) {
  if (g_verbose) std::fprintf(stderr, "[%s] %s\n", kToolName, what);
}

// Runs from atexit. Data is written before the samplers are disabled so that a problem during
// teardown cannot lose the output.
void finalize() {
  bool expected = false;
  if (!g_finalized.compare_exchange_strong(expected, true)) return;
  if (g_list_only || !g_initialized.load()) return;
  dbg("finalize: begin");
  // Stop/drain on a helper thread with a deadline: cuptiPmSamplingStop at exit was observed to
  // hang once (process mode + CUDA graphs). On timeout the output is written with the samples
  // decoded so far and the stuck threads are abandoned to process exit.
  auto done = std::make_shared<std::atomic<bool>>(false);
  std::thread stopper([done]() {
    CUcontext ctx = g_last_ctx.load();
    const bool pushed = ctx && cuCtxPushCurrent(ctx) == CUDA_SUCCESS;
    if (g_mode == Mode::kProcess && pushed) (void)cuCtxSynchronize();
    stop_all_and_drain();
    dbg("finalize: sampling stopped and drained");
    if (!g_devices.empty()) calibrate_clock(ctx, 3);
    CUcontext popped = nullptr;
    if (pushed) (void)cuCtxPopCurrent(&popped);
    done->store(true);
  });
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(g_exit_timeout_ms);
  while (!done->load() && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  g_decode_stop.store(true);
  g_decode_cv.notify_all();
  if (done->load()) {
    stopper.join();
    if (g_decode_thread.joinable()) g_decode_thread.join();
  } else {
    warn("finalize: stopping the PM sampler did not finish within IKP_CUPTI_PMSAMP_EXIT_TIMEOUT_MS=" +
         std::to_string(g_exit_timeout_ms) + "; writing the samples decoded so far");
    stopper.detach();
    if (g_decode_thread.joinable()) g_decode_thread.detach();
  }
  if (g_activity_enabled) (void)cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
  dbg("finalize: activity flushed");
  write_json();
  // cuptiPmSamplingDisable at process exit was observed to hang (PyTorch) or corrupt the heap
  // (Triton) on CUDA 13.2, and the driver releases the sampler with the process anyway, so the
  // samplers are only disabled when explicitly requested.
  if (ikp_cupti::parse_bool_env("IKP_CUPTI_PMSAMP_DISABLE_AT_EXIT", false)) {
    std::lock_guard<std::mutex> lock(g_samp_mu);
    for (auto& kv : g_devices) {
      DeviceState& d = *kv.second;
      if (!d.sampler) continue;
      CUpti_PmSampling_Disable_Params dp{CUpti_PmSampling_Disable_Params_STRUCT_SIZE};
      dp.pPmSamplingObject = d.sampler;
      (void)cuptiPmSamplingDisable(&dp);
      d.sampler = nullptr;
      d.ready = false;
    }
  }
  dbg("finalize: done");
}

// atexit handlers run in reverse registration order. Registering again at the first kernel
// launch (after the CUDA runtime registered its own handlers) makes finalize() run while the
// runtime and the context are still alive; the call in initialize() is only a fallback.
void register_late_atexit() {
  static std::atomic<bool> done{false};
  bool expected = false;
  if (done.compare_exchange_strong(expected, true)) std::atexit(finalize);
}

bool is_kernel_launch(CUpti_CallbackId cbid) {
  return cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel || cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz ||
         cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx || cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz ||
         cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel ||
         cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz;
}

bool is_graph_launch(CUpti_CallbackId cbid) {
  return cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch || cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz;
}

void fill_launch_info(Capture& c, const CUpti_CallbackData* info, CUpti_CallbackId cbid) {
  auto set = [&](uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz, uint32_t sm,
                 CUstream st) {
    c.grid[0] = gx;
    c.grid[1] = gy;
    c.grid[2] = gz;
    c.block[0] = bx;
    c.block[1] = by;
    c.block[2] = bz;
    c.shared_mem_bytes = sm;
    c.stream = (uint64_t)st;
  };
  if (cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel || cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz) {
    const auto* p = (const cuLaunchKernel_params*)info->functionParams;
    set(p->gridDimX, p->gridDimY, p->gridDimZ, p->blockDimX, p->blockDimY, p->blockDimZ, p->sharedMemBytes, p->hStream);
  } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx || cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz) {
    const auto* cfg = ((const cuLaunchKernelEx_params*)info->functionParams)->config;
    if (cfg)
      set(cfg->gridDimX, cfg->gridDimY, cfg->gridDimZ, cfg->blockDimX, cfg->blockDimY, cfg->blockDimZ,
          cfg->sharedMemBytes, cfg->hStream);
  } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel ||
             cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz) {
    const auto* p = (const cuLaunchCooperativeKernel_params*)info->functionParams;
    set(p->gridDimX, p->gridDimY, p->gridDimZ, p->blockDimX, p->blockDimY, p->blockDimZ, p->sharedMemBytes, p->hStream);
  } else if (is_graph_launch(cbid)) {
    const auto* p = (const cuGraphLaunch_params*)info->functionParams;
    c.stream = (uint64_t)p->hStream;
  }
}

// Launches into a capturing stream only record graph nodes; synchronizing the context there
// would invalidate the capture, so such launches are never windowed.
bool launch_stream_capturing(const CUpti_CallbackData* info, CUpti_CallbackId cbid) {
  Capture tmp;
  fill_launch_info(tmp, info, cbid);
  CUstreamCaptureStatus st = CU_STREAM_CAPTURE_STATUS_NONE;
  if (cuStreamIsCapturing((CUstream)tmp.stream, &st) != CUDA_SUCCESS) return false;
  return st != CU_STREAM_CAPTURE_STATUS_NONE;
}

void on_launch_enter_kernel_mode(const CUpti_CallbackData* info, CUpti_CallbackId cbid) {
  if (tls_in_window) return;
  if (launch_stream_capturing(info, cbid)) return;
  const bool graph = is_graph_launch(cbid);
  bool selected = graph ? g_capture_graphs : g_filter.match(info->symbolName);
  if (selected) {
    std::lock_guard<std::mutex> lock(g_mutex);
    const uint64_t n = g_selected_launches_seen++;
    if (n < g_skip || g_captures.size() >= g_max_captures) selected = false;
  }
  if (!selected) {
    // Do not start new work while another thread's capture window is open.
    g_window_mu.lock();
    g_window_mu.unlock();
    return;
  }

  g_window_mu.lock();
  const int dev = device_of_context(info->context);
  {
    std::lock_guard<std::mutex> lock(g_samp_mu);
    if (!setup_device(dev)) {
      g_window_mu.unlock();
      return;
    }
  }
  ensure_decode_thread();
  {
    static std::atomic<bool> calibrated{false};
    if (!calibrated.exchange(true)) calibrate_clock(info->context, 3);
  }
  if (g_sync_before) sync_context(info->context);

  Capture c;
  c.correlation_id = info->correlationId;
  c.device_index = (uint32_t)dev;
  c.is_graph = graph;
  c.api = info->functionName ? info->functionName : "";
  c.kernel_name = (!graph && info->symbolName) ? info->symbolName : "";
  fill_launch_info(c, info, cbid);
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    c.id = (uint32_t)g_captures.size() + 1;
    c.window_start_ns = cupti_now();
    g_captures.push_back(c);
  }
  bool ok;
  const auto h0 = std::chrono::steady_clock::now();
  {
    std::lock_guard<std::mutex> lock(g_samp_mu);
    ok = start_locked(*g_devices[dev], c.id);
  }
  const uint64_t start_call =
      (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - h0).count();
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_captures[c.id - 1].start_call_ns = start_call;
  }
  if (!ok) {
    g_window_mu.unlock();
    return;
  }
  tls_in_window = true;
  tls_window_id = c.id;
  tls_window_ctx = info->context;
  tls_window_dev = dev;
}

void on_launch_exit_kernel_mode(const CUpti_CallbackData* info) {
  if (!tls_in_window) return;
  tls_in_window = false;
  sync_context(tls_window_ctx);
  const auto h0 = std::chrono::steady_clock::now();
  {
    std::lock_guard<std::mutex> lock(g_samp_mu);
    auto it = g_devices.find(tls_window_dev);
    if (it != g_devices.end() && it->second) stop_locked(*it->second);
  }
  const uint64_t stop_call =
      (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - h0).count();
  const uint64_t t1 = cupti_now();
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    Capture& c = g_captures[tls_window_id - 1];
    c.window_end_ns = t1;
    c.stop_call_ns = stop_call;
    if (c.correlation_id == 0) c.correlation_id = info->correlationId;
  }
  // Re-calibrate next to every window (the CUPTI/globaltimer offset drifts by ~1 us/s).
  if (tls_window_id <= g_calib_windows) calibrate_clock(tls_window_ctx, 2);
  g_window_mu.unlock();
}

void on_launch_enter_process_mode(const CUpti_CallbackData* info, CUpti_CallbackId cbid) {
  static std::atomic<bool> started{false};
  if (started.load(std::memory_order_relaxed)) return;
  if (launch_stream_capturing(info, cbid)) return;
  std::lock_guard<std::mutex> lock(g_samp_mu);
  if (started.load()) return;
  started.store(true);
  const int dev = device_of_context(info->context);
  if (!setup_device(dev)) return;
  calibrate_clock(info->context, 3);
  if (start_locked(*g_devices[dev], 0)) ensure_decode_thread();
}

void CUPTIAPI callback_handler(void*, CUpti_CallbackDomain domain, CUpti_CallbackId cbid, void* cbdata) {
  if (domain == CUPTI_CB_DOMAIN_RESOURCE) {
    if (g_list_only && cbid == CUPTI_CBID_RESOURCE_CONTEXT_CREATED) {
      static std::atomic<bool> listed{false};
      if (!listed.exchange(true)) list_metrics(device_of_context(((const CUpti_ResourceData*)cbdata)->context));
      return;
    }
    // The device sampler outlives contexts, but data in flight must be decoded before teardown.
    if (cbid == CUPTI_CBID_RESOURCE_CONTEXT_DESTROY_STARTING) {
      stop_all_and_drain();
      const CUcontext ctx = ((const CUpti_ResourceData*)cbdata)->context;
      CUcontext expect = ctx;
      g_last_ctx.compare_exchange_strong(expect, nullptr);
      std::lock_guard<std::mutex> lock(g_calib_mu);
      auto it = g_probe_modules.find(ctx);
      if (it != g_probe_modules.end()) {
        if (it->second.buf) (void)cuMemFree(it->second.buf);
        if (it->second.module) (void)cuModuleUnload(it->second.module);
        g_probe_modules.erase(it);
      }
    }
    return;
  }
  if (!g_enabled.load(std::memory_order_relaxed) || g_finalized.load(std::memory_order_relaxed)) return;
  if (domain != CUPTI_CB_DOMAIN_DRIVER_API) return;
  const bool graph = is_graph_launch(cbid);
  if (!graph && !is_kernel_launch(cbid)) return;
  const auto* info = (const CUpti_CallbackData*)cbdata;
  if (tls_calibrating) {
    if (info->callbackSite == CUPTI_API_ENTER) tls_calib_corr = info->correlationId;
    return;
  }
  if (info->callbackSite == CUPTI_API_EXIT) {
    register_late_atexit();
    g_last_ctx.store(info->context);
  }
  if (g_mode == Mode::kProcess) {
    if (info->callbackSite == CUPTI_API_ENTER) on_launch_enter_process_mode(info, cbid);
    return;
  }
  if (info->callbackSite == CUPTI_API_ENTER) {
    on_launch_enter_kernel_mode(info, cbid);
  } else {
    on_launch_exit_kernel_mode(info);
  }
}

// ---------------------------------------------------------------------------------------------
// Init

void read_u64(const char* name, uint64_t& dst, uint64_t minv, uint64_t maxv) {
  uint64_t v = 0;
  auto st = ikp_cupti::parse_uint64_env_strict(name, v, minv, maxv);
  if (st == ikp_cupti::EnvParseStatus::kOk) {
    dst = v;
  } else if (st == ikp_cupti::EnvParseStatus::kInvalid) {
    warn(std::string("invalid ") + name + " (range " + std::to_string(minv) + ".." + std::to_string(maxv) +
         "); using default " + std::to_string(dst));
  }
}

void init_config() {
  g_enabled.store(ikp_cupti::parse_bool_env("IKP_CUPTI_PMSAMP_ENABLE", true));
  g_verbose = ikp_cupti::parse_bool_env("IKP_CUPTI_PMSAMP_VERBOSE", false);
  const char* out = std::getenv("IKP_CUPTI_PMSAMP_OUT");
  g_output_path = (out && *out) ? std::string(out) : "pmsamp_raw." + std::to_string((uint64_t)getpid()) + ".json";

  if (const char* m = std::getenv("IKP_CUPTI_PMSAMP_MODE")) {
    std::string s = m;
    if (s == "process" || s == "continuous") {
      g_mode = Mode::kProcess;
    } else if (!s.empty() && s != "kernel") {
      warn("unknown IKP_CUPTI_PMSAMP_MODE=" + s + "; using kernel");
    }
  }
  if (const char* t = std::getenv("IKP_CUPTI_PMSAMP_TRIGGER")) {
    std::string s = t;
    if (s == "sysclk" || s == "cycles") {
      g_trigger = CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_SYSCLK_INTERVAL;
    } else if (!s.empty() && s != "time" && s != "gpu_time") {
      warn("unknown IKP_CUPTI_PMSAMP_TRIGGER=" + s + "; using time");
    }
  }
  const bool time_trigger = g_trigger == CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL;
  g_interval = time_trigger ? (g_mode == Mode::kKernel ? 1000 : 100000) : (g_mode == Mode::kKernel ? 2000 : 200000);
  read_u64("IKP_CUPTI_PMSAMP_INTERVAL", g_interval, 1, 1ull << 40);
  // sysclk intervals are in cycles (~1-2 GHz), so interval*20 as ns is a loose bound either way.
  g_max_sample_ns = std::max<uint64_t>(20 * g_interval, 20000);
  read_u64("IKP_CUPTI_PMSAMP_HW_BUFFER_BYTES", g_hw_buffer_bytes, 1ull << 20, 1ull << 34);
  read_u64("IKP_CUPTI_PMSAMP_COUNTER_DATA_SAMPLES", g_counter_data_samples, 1, 4000000);
  read_u64("IKP_CUPTI_PMSAMP_COUNTER_DATA_MB", g_counter_data_mb, 16, 1ull << 20);
  read_u64("IKP_CUPTI_PMSAMP_MAX_SAMPLES", g_max_samples, 1, 1ull << 32);
  read_u64("IKP_CUPTI_PMSAMP_MAX_CAPTURES", g_max_captures, 0, 1ull << 32);
  read_u64("IKP_CUPTI_PMSAMP_SKIP", g_skip, 0, 1ull << 40);
  read_u64("IKP_CUPTI_PMSAMP_DECODE_MS", g_decode_ms, 1, 60000);
  read_u64("IKP_CUPTI_PMSAMP_EXIT_TIMEOUT_MS", g_exit_timeout_ms, 100, 3600000);
  g_margin_ns = time_trigger ? 2 * g_interval : 2 * g_interval;  // sysclk ~1 GHz-ish; refine via env
  read_u64("IKP_CUPTI_PMSAMP_MARGIN_NS", g_margin_ns, 0, 1ull << 40);
  g_capture_graphs = ikp_cupti::parse_bool_env("IKP_CUPTI_PMSAMP_GRAPHS", true);
  g_sync_before = ikp_cupti::parse_bool_env("IKP_CUPTI_PMSAMP_SYNC", true);
  g_list_only = ikp_cupti::parse_bool_env("IKP_CUPTI_PMSAMP_LIST", false);
  g_dump_all = ikp_cupti::parse_bool_env("IKP_CUPTI_PMSAMP_DUMP_ALL", false);
  g_calibrate = ikp_cupti::parse_bool_env("IKP_CUPTI_PMSAMP_CLOCK_CALIB", true);
  g_kernel_decode_thread = ikp_cupti::parse_bool_env("IKP_CUPTI_PMSAMP_DECODE_DURING_KERNEL", false);
  if (const char* a = std::getenv("IKP_CUPTI_PMSAMP_APPEND")) {
    std::string v = a;
    if (v == "latest") {
      g_keep_latest = true;
    } else if (!v.empty() && v != "oldest") {
      warn("unknown IKP_CUPTI_PMSAMP_APPEND=" + v + "; using oldest");
    }
  }

  const char* metrics = std::getenv("IKP_CUPTI_PMSAMP_METRICS");
  if (metrics && *metrics) {
    g_metric_request = split_csv(metrics);
  } else {
    for (const char* m : kDefaultMetrics) g_metric_request.push_back(m);
  }

  g_filter.set_from_env("IKP_CUPTI_PMSAMP_KERNEL_REGEX");
  if (g_filter.invalid) warn("invalid IKP_CUPTI_PMSAMP_KERNEL_REGEX (" + g_filter.error + "); capturing all kernels");
  if (g_filter.enabled && !std::getenv("IKP_CUPTI_PMSAMP_GRAPHS")) {
    // Kernel names inside a graph are unknown at cuGraphLaunch time, so with a regex graph
    // launches are captured only when IKP_CUPTI_PMSAMP_GRAPHS=1 is set explicitly.
    g_capture_graphs = false;
  }
}

void initialize() {
  bool expected = false;
  if (!g_initialized.compare_exchange_strong(expected, true)) return;
  init_config();
  if (!g_enabled.load()) return;

  if (g_list_only) {
    // cuInit is still running here, so list from the first context-creation callback instead.
    CUpti_SubscriberHandle subscriber;
    if (!CUPTI_TRY(cuptiSubscribe(&subscriber, (CUpti_CallbackFunc)callback_handler, nullptr))) return;
    (void)CUPTI_TRY(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_CONTEXT_CREATED));
    return;
  }

  enable_activity();

  CUpti_SubscriberHandle subscriber;
  if (!CUPTI_TRY(cuptiSubscribe(&subscriber, (CUpti_CallbackFunc)callback_handler, nullptr))) return;
  (void)CUPTI_TRY(
      cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_CONTEXT_DESTROY_STARTING));
  const CUpti_CallbackId cbids[] = {
      CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel,
      CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
      CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx,
      CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
      CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel,
      CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz,
      CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch,
      CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz,
  };
  for (CUpti_CallbackId id : cbids) (void)CUPTI_TRY(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, id));
  std::atexit(finalize);
}

}  // namespace

extern "C" int InitializeInjection(void) {
  initialize();
  return 1;
}
