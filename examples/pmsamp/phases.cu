// A kernel whose phases are known by construction, to check what scripts/ikp_pmsamp_regions.py attributes to
// trace regions. One CTA per SM runs `rounds` rounds of two regions: "stream" reads its slice of the input from
// DRAM, every byte once (the input is larger than L2), and "fma" runs dependent FMAs in registers, with no memory
// traffic. --skew=N delays CTA b by (b % 8) * N FMAs first (region "skew"), so that the phases of the CTAs no
// longer line up in time.
//
//   ./ikp_pmsamp_phases [--rounds=16] [--load_iters=8] [--fma_iters=4096] [--skew=0] [--out=phases_trace.json]
//
// Prints the bytes that "stream" reads (the truth for dram__bytes_read.sum of that region).
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include <intra_kernel_profiler/intra_kernel_profiler.hpp>

constexpr int kThreads = 256;
constexpr uint32_t kWarps = kThreads / 32;
constexpr uint32_t kCap = 4096;
constexpr int kChunk = 4096;  // float4 per CTA and load iteration (64 KB)

__global__ void phases(const float4* in, float* out, int rounds, int load_iters, int fma_iters, int skew,
                       intra_kernel_profiler::trace::GlobalBuffer prof) {
  IKP_TRACE_CTX_TYPE(kCap, kWarps) ctx;
  IKP_TRACE_CTX_INIT(ctx);
  float acc = 0.f, a = threadIdx.x;
  IKP_TRACE_REC_B(ctx, prof, 2);
  for (int i = 0; i < int(blockIdx.x % 8) * skew; ++i) a = a * 1.0001f + 0.5f;
  IKP_TRACE_REC_E(ctx, prof, 2);
  const float4* base = in + size_t(blockIdx.x) * rounds * load_iters * kChunk;
  for (int r = 0; r < rounds; ++r) {
    IKP_TRACE_REC_B(ctx, prof, 0);
    for (int i = 0; i < load_iters; ++i) {
      const float4* p = base + (size_t(r) * load_iters + i) * kChunk;
#pragma unroll 4
      for (int j = threadIdx.x; j < kChunk; j += kThreads) {
        float4 v = __ldcg(p + j);
        acc += v.x + v.y + v.z + v.w;
      }
    }
    asm volatile("" ::"f"(acc));  // the region ends when its loads have returned
    IKP_TRACE_REC_E(ctx, prof, 0);
    IKP_TRACE_REC_B(ctx, prof, 1);
    for (int i = 0; i < fma_iters; ++i) a = a * 1.0001f + 0.5f;
    IKP_TRACE_REC_E(ctx, prof, 1);
  }
  out[blockIdx.x * kThreads + threadIdx.x] = acc + a;
  IKP_TRACE_CTX_FLUSH(ctx, prof);
}

int main(int argc, char** argv) {
  int rounds = 16, load_iters = 8, fma_iters = 4096, skew = 0;
  std::string out_path = "phases_trace.json";
  for (int i = 1; i < argc; ++i) {
    if (!std::strncmp(argv[i], "--rounds=", 9)) rounds = std::atoi(argv[i] + 9);
    else if (!std::strncmp(argv[i], "--load_iters=", 13)) load_iters = std::atoi(argv[i] + 13);
    else if (!std::strncmp(argv[i], "--fma_iters=", 12)) fma_iters = std::atoi(argv[i] + 12);
    else if (!std::strncmp(argv[i], "--skew=", 7)) skew = std::atoi(argv[i] + 7);
    else if (!std::strncmp(argv[i], "--out=", 6)) out_path = argv[i] + 6;
  }
  int sms = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  const size_t bytes = size_t(sms) * rounds * load_iters * kChunk * sizeof(float4);
  float4* in;
  float* out;
  char* flush;
  cudaMalloc(&in, bytes);
  cudaMalloc(&out, sms * kThreads * sizeof(float));
  cudaMalloc(&flush, 256 << 20);
  cudaMemset(in, 0, bytes);
  cudaMemset(flush, 0, 256 << 20);  // evict the input from L2

  intra_kernel_profiler::trace::HostSession sess;
  sess.set_region_names({"stream", "fma", "skew"});
  sess.init(kCap, uint32_t(sms), uint32_t(kThreads));
  sess.reset();
  phases<<<sms, kThreads>>>(in, out, rounds, load_iters, fma_iters, skew, sess.global_buffer());
  if (cudaDeviceSynchronize() != cudaSuccess) return 1;
  sess.write_trace(out_path);
  std::printf("stream reads %zu bytes\n", bytes);
  return 0;
}
