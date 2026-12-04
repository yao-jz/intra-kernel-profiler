#!/usr/bin/env python3
"""Summarize ikp_cupti_pmsamp.so output (CUPTI PM sampling).

For every capture (one kernel launch, one CUDA graph launch, or one kernel activity record in
process mode) this prints:
  - the kernel window (from CUPTI kernel activity) and how many PM samples fall inside it,
  - per metric: mean and max over samples that overlap the kernel, and the time-weighted
    average over the kernel window (each sample weighted by its overlap with the kernel),
  - a compact time series: the kernel window split into N buckets, time-weighted per bucket.

With --ikp-trace, samples are also mapped onto the regions of an IKP trace (Chrome trace written
by intra_kernel_profiler::trace::HostSession). The trace stores times relative to the raw
%globaltimer value `otherData.ikp_base_globaltimer`. PM sample and kernel timestamps are in CUPTI
time, which is NOT raw %globaltimer (on H200 they differ by seconds), so the overlay converts with
the collector's probe-kernel calibration `clock.globaltimer_to_cupti_offset_ns` (accuracy about
+-0.5 us). Without a calibration it falls back to aligning the trace's first event with the
capture's kernel start (--align kernel-start).

Stdlib only.

Examples:
  python3 scripts/ikp_pmsamp_summarize.py pmsamp.json
  python3 scripts/ikp_pmsamp_summarize.py pmsamp.json --capture 2 --buckets 30
  python3 scripts/ikp_pmsamp_summarize.py pmsamp.json --ikp-trace trace.json --kernel phase
"""

import argparse
import bisect
import json
import math
import re
import sys

# Short column labels for well-known metrics; others get a generated label.
KNOWN_ALIASES = {
    "sm__cycles_active.avg.pct_of_peak_sustained_elapsed": "sm_act%",
    "sm__inst_executed_realtime.avg.per_cycle_active": "ipc",
    "sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed": "tensor%",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": "dram%",
    "dram__read_throughput.avg.pct_of_peak_sustained_elapsed": "dram_rd%",
    "dram__write_throughput.avg.pct_of_peak_sustained_elapsed": "dram_wr%",
    "lts__throughput_realtime.avg.pct_of_peak_sustained_elapsed": "l2%",
    "lts__t_sector_throughput_realtime.avg.pct_of_peak_sustained_elapsed": "l2_sect%",
    "lts__average_t_sector_hit_rate_realtime.pct": "l2_hit%",
    "sm__warps_active_realtime.avg.pct_of_peak_sustained_active": "warps%",
    "sm__inst_executed_pipe_fmaheavy_realtime.avg.pct_of_peak_sustained_active": "fmaH%",
    "sm__inst_executed_pipe_alu_realtime.avg.pct_of_peak_sustained_active": "alu%",
    "sm__pipe_shared_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed": "shpipe%",
    "pcie__throughput.avg.pct_of_peak_sustained_elapsed": "pcie%",
    "gpu__time_duration.sum": "gpu_dur",
}


def alias_for(metric, used):
    a = KNOWN_ALIASES.get(metric)
    if a is None:
        base = metric.split(".")[0]
        parts = [p for p in re.split(r"__|_", base) if p]
        a = "_".join(parts[:1] + parts[-2:])[:12]
        if "pct" in metric:
            a += "%"
    b, i = a, 2
    while b in used:
        b = f"{a}{i}"
        i += 1
    used.add(b)
    return b


def overlap(a0, a1, b0, b1):
    return max(0, min(a1, b1) - max(a0, b0))


def fmt(v, width=9):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-".rjust(width)
    av = abs(v)
    if av >= 1e6 or (av < 1e-2 and av != 0):
        s = f"{v:.2e}"
    elif av >= 100:
        s = f"{v:.1f}"
    else:
        s = f"{v:.2f}"
    return s.rjust(width)


def valid_samples(samples, offset):
    out = []
    for s in samples:
        a, b = s.get("start_ns", 0), s.get("end_ns", 0)
        if not a or not b or b <= a or a >= (1 << 63):
            continue
        out.append((a + offset, b + offset, s.get("values", {})))
    out.sort(key=lambda t: t[0])
    return out


def weighted(samples, metric, t0, t1):
    num = den = 0.0
    for a, b, vals in samples:
        w = overlap(a, b, t0, t1)
        v = vals.get(metric)
        if w <= 0 or v is None:
            continue
        num += w * v
        den += w
    return (num / den) if den > 0 else None


def summarize_capture(cap, metrics, aliases, args, out):
    samples = valid_samples(cap.get("samples", []), args.sample_offset_ns)
    k0, k1 = cap.get("kernel_start_ns", 0), cap.get("kernel_end_ns", 0)
    have_kernel = k0 > 0 and k1 > k0
    if not have_kernel and samples:
        # No activity timestamps: fall back to the sampled window.
        k0, k1 = samples[0][0], samples[-1][1]
    dur = max(0, k1 - k0)
    launch = cap.get("launch", {})
    nk = len(cap.get("kernels", []))
    out.append(f"\n=== capture {cap.get('capture_id')}: {cap.get('kernel', '')[:110]}")
    out.append(f"    api={cap.get('api', '')} grid={launch.get('grid')} block={launch.get('block')} "
               f"kernels_in_capture={nk}" + (" (graph)" if cap.get("is_graph") else ""))
    win = cap.get("window_end_ns", 0) - cap.get("window_start_ns", 0)
    inside = [s for s in samples if overlap(s[0], s[1], k0, k1) > 0]
    fully = [s for s in samples if s[0] >= k0 and s[1] <= k1]
    sdur = sorted(s[1] - s[0] for s in samples)
    med_sdur = sdur[len(sdur) // 2] if sdur else 0
    out.append(f"    kernel_dur={dur / 1e3:.2f} us{'' if have_kernel else ' (no activity; using sample span)'}"
               f"  capture_window={win / 1e3:.1f} us  samples: total={len(samples)} overlapping_kernel={len(inside)}"
               f" fully_inside={len(fully)} median_sample_dur={med_sdur} ns"
               + (f"  HW_OVERFLOW={cap.get('hw_overflow')}" if cap.get("hw_overflow") else ""))
    if have_kernel and samples:
        before = sum(1 for s in samples if s[1] <= k0)
        after = sum(1 for s in samples if s[0] >= k1)
        out.append(f"    samples before kernel={before} after kernel={after}; "
                   f"first sample start - kernel start = {(samples[0][0] - k0) / 1e3:+.2f} us")
    res = {"capture_id": cap.get("capture_id"), "kernel": cap.get("kernel"), "kernel_dur_ns": dur,
           "samples_total": len(samples), "samples_overlapping": len(inside), "samples_inside": len(fully),
           "metrics": {}}
    if not inside:
        out.append("    (no samples overlap the kernel window)")
        return res
    out.append(f"    {'metric':<66} {'mean':>9} {'max':>9} {'tw_avg':>9}  label")
    for m in metrics:
        vals = [s[2].get(m) for s in inside if s[2].get(m) is not None]
        if not vals:
            continue
        mean = sum(vals) / len(vals)
        mx = max(vals)
        tw = weighted(inside, m, k0, k1)
        res["metrics"][m] = {"mean": mean, "max": mx, "tw_avg": tw}
        out.append(f"    {m[:66]:<66} {fmt(mean)} {fmt(mx)} {fmt(tw)}  {aliases[m]}")
    nb = max(1, args.buckets)
    if nb > 1 and dur > 0:
        cols = [m for m in metrics if m in res["metrics"]]
        if args.series_metrics:
            pats = args.series_metrics.split(",")
            cols = [m for m in cols if any(p in m or p == aliases[m] for p in pats)]
        out.append(f"    time series ({nb} buckets of {dur / nb / 1e3:.2f} us, time-weighted):")
        out.append("    " + f"{'t_us':>8} {'n':>3} " + " ".join(f"{aliases[m]:>9}" for m in cols))
        for i in range(nb):
            b0 = k0 + dur * i // nb
            b1 = k0 + dur * (i + 1) // nb
            n = sum(1 for s in inside if overlap(s[0], s[1], b0, b1) > 0)
            row = [weighted(inside, m, b0, b1) for m in cols]
            out.append("    " + f"{(b0 - k0) / 1e3:8.2f} {n:3d} " + " ".join(fmt(v) for v in row))
    return res


# ---------------------------------------------------------------------------------------------
# IKP trace overlay


def load_ikp_trace(path):
    with open(path) as f:
        tr = json.load(f)
    other = tr.get("otherData", {}) if isinstance(tr, dict) else {}
    base = other.get("ikp_base_globaltimer")
    scale = other.get("ikp_scale", 1.0) or 1.0
    events = tr.get("traceEvents", []) if isinstance(tr, dict) else tr
    regions = []  # (name, abs_start, abs_end, warp_key)
    for e in events:
        if e.get("ph") != "X":
            continue
        ts = float(e.get("ts", 0)) / scale
        du = float(e.get("dur", 0)) / scale
        regions.append((e.get("name", "?"), ts, ts + du, (e.get("pid"), e.get("tid"))))
    return base, regions


def _active_warp_integral(intervals):
    """Returns F(x) = integral over (-inf, x] of the number of active intervals (warp-ns)."""
    ev = sorted([(a, 1) for a, _ in intervals] + [(b, -1) for _, b in intervals])
    ts, cum, cnt = [], [], []
    total = 0.0
    count = 0
    last = None
    for t, dlt in ev:
        if last is not None:
            total += count * (t - last)
        count += dlt
        last = t
        if ts and ts[-1] == t:
            cum[-1], cnt[-1] = total, count
        else:
            ts.append(t)
            cum.append(total)
            cnt.append(count)

    def F(x):
        i = bisect.bisect_right(ts, x) - 1
        if i < 0:
            return 0.0
        return cum[i] + cnt[i] * (x - ts[i])

    return F


def trace_shift(data, cap, base, regions, args):
    """Returns (shift, how): cupti_time = trace_relative_ns + shift."""
    clock = data.get("clock", {}) or {}
    # Prefer the capture's own (time-interpolated) offset; fall back to the run-wide median.
    off = (cap or {}).get("globaltimer_to_cupti_offset_ns", clock.get("globaltimer_to_cupti_offset_ns"))
    mode = args.align
    if mode == "auto":
        mode = "clock" if off is not None else "kernel-start"
    if mode == "clock" and off is not None:
        return base + int(off), (f"clock calibration: cupti = globaltimer + {int(off)} ns "
                                 f"(+-{clock.get('offset_uncertainty_ns')} ns)")
    if mode == "kernel-start" and cap is not None and cap.get("kernel_start_ns"):
        t0 = min(r[1] for r in regions) if regions else 0
        return cap["kernel_start_ns"] - int(t0), "aligned trace start to kernel start (no calibration; ~1 us)"
    return base, "none (trace globaltimer used as CUPTI time; only valid if the clocks match)"


def overlay(data, cap, metrics, aliases, trace_path, args, out):
    base, regions = load_ikp_trace(trace_path)
    out.append(f"\n=== IKP overlay: {trace_path} on capture {cap.get('capture_id')}")
    if base is None:
        out.append("    trace has no otherData.ikp_base_globaltimer (written by an older IKP);"
                   " cannot place it on the GPU clock. Re-run with the current host_session.hpp.")
        return
    if not regions:
        out.append("    trace has no complete (ph=X) events")
        return
    # Work in ns relative to the trace base (exact integer shift; avoids float rounding at ~1e18).
    shift, how = trace_shift(data, cap, base, regions, args)
    out.append(f"    alignment: {how}")
    samples = [(a - shift, b - shift, v) for (a, b, v) in valid_samples(cap.get("samples", []), args.sample_offset_ns)]
    t0 = min(r[1] for r in regions)
    t1 = max(r[2] for r in regions)
    k0, k1 = cap.get("kernel_start_ns", 0), cap.get("kernel_end_ns", 0)
    k0, k1 = (k0 - shift, k1 - shift) if k0 else (0, 0)
    warps = {r[3] for r in regions}
    out.append(f"    trace span: {(t1 - t0) / 1e3:.2f} us over {len(warps)} warps; "
               f"trace start - kernel start = {(t0 - k0) / 1e3:+.2f} us, "
               f"kernel end - trace end = {(k1 - t1) / 1e3:+.2f} us")
    if k1 > k0 and (t0 < k0 - 5000 or t1 > k1 + 5000):
        out.append("    WARNING: trace lies outside the kernel window by >5 us; clocks may not align "
                   "(or the trace is from a different launch).")
    names = sorted({r[0] for r in regions})
    in_trace = [s for s in samples if overlap(s[0], s[1], t0, t1) > 0]
    if not in_trace:
        out.append("    no PM samples overlap the trace span")
        return
    # Per sample: occupancy[region] = (sum of warp time in region inside the sample) / (sample dur * warps)
    nw = float(len(warps))
    integ = {n: _active_warp_integral([(ra, rb) for (rn, ra, rb, _) in regions if rn == n]) for n in names}
    occ = []
    for a, b, vals in in_trace:
        d = float(b - a) * nw
        o = {}
        for n, F in integ.items():
            w = F(b) - F(a)
            if w > 0:
                o[n] = w / d
        occ.append(o)
    cols = [m for m in metrics if m in KNOWN_ALIASES or not args.series_metrics]
    if args.series_metrics:
        pats = args.series_metrics.split(",")
        cols = [m for m in metrics if any(p in m or p == aliases[m] for p in pats)]
    out.append("    per-region metric average, weighted by warp occupancy of the region in each sample:")
    out.append("    " + f"{'region':<20} {'occ_us':>9} " + " ".join(f"{aliases[m]:>9}" for m in cols))
    for n in names:
        wsum = 0.0
        row = []
        for m in cols:
            num = den = 0.0
            for (a, b, vals), o in zip(in_trace, occ):
                w = o.get(n, 0.0) * (b - a)
                v = vals.get(m)
                if w > 0 and v is not None:
                    num += w * v
                    den += w
            row.append(num / den if den > 0 else None)
        wsum = sum(o.get(n, 0.0) * (s[1] - s[0]) for s, o in zip(in_trace, occ))
        out.append("    " + f"{n[:20]:<20} {wsum / 1e3:9.2f} " + " ".join(fmt(v) for v in row))
    out.append("    per-sample view (dominant region = most warp time):")
    out.append("    " + f"{'t_us':>8} {'dominant':<16} {'occ':>5} " + " ".join(f"{aliases[m]:>9}" for m in cols))
    step = max(1, len(in_trace) // max(1, args.max_rows))
    for i in range(0, len(in_trace), step):
        (a, b, vals), o = in_trace[i], occ[i]
        dom = max(o.items(), key=lambda kv: kv[1]) if o else ("-", 0.0)
        out.append("    " + f"{(a - t0) / 1e3:8.2f} {dom[0][:16]:<16} {dom[1]:5.2f} "
                   + " ".join(fmt(vals.get(m)) for m in cols))


def pick_capture_for_trace(data, caps, trace_path, args):
    """The capture whose kernel window overlaps the trace span most (first capture if none)."""
    if len(caps) == 1:
        return caps[0]
    base, regions = load_ikp_trace(trace_path)
    if base is None or not regions:
        return caps[0]
    shift, _ = trace_shift(data, None, base, regions, args)
    t0 = shift + int(min(r[1] for r in regions))
    t1 = shift + int(max(r[2] for r in regions))
    best = max(caps, key=lambda c: overlap(c.get("kernel_start_ns", 0), c.get("kernel_end_ns", 0), t0, t1))
    if overlap(best.get("kernel_start_ns", 0), best.get("kernel_end_ns", 0), t0, t1) == 0:
        return caps[0]
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pmsamp_json")
    ap.add_argument("--capture", default="all", help="capture id, or 'all' (default)")
    ap.add_argument("--kernel", default=None, help="only captures whose kernel name matches this regex")
    ap.add_argument("--buckets", type=int, default=16, help="time-series buckets per capture (1 = off)")
    ap.add_argument("--series-metrics", default=None,
                    help="comma list of metric substrings/labels shown in the time series")
    ap.add_argument("--max-captures", type=int, default=20)
    ap.add_argument("--max-rows", type=int, default=40, help="max rows in the per-sample overlay view")
    ap.add_argument("--sample-offset-ns", type=int, default=0,
                    help="added to PM sample timestamps before alignment (default 0)")
    ap.add_argument("--ikp-trace", default=None, help="IKP Chrome trace JSON to overlay")
    ap.add_argument("--align", choices=["auto", "clock", "kernel-start", "none"], default="auto",
                    help="how to put the IKP trace on the CUPTI clock (default: clock calibration if present)")
    ap.add_argument("--json", default=None, help="write the per-capture statistics to this file")
    args = ap.parse_args()

    with open(args.pmsamp_json) as f:
        data = json.load(f)
    metrics = data.get("metrics", [])
    used = set()
    aliases = {m: alias_for(m, used) for m in metrics}
    out = []
    out.append(f"{data.get('tool')} v{data.get('version')} pid={data.get('pid')} chip={data.get('chip')} "
               f"mode={data.get('mode')} trigger={data.get('trigger')} interval={data.get('interval')} "
               f"{data.get('interval_unit')}")
    st = data.get("stats", {})
    out.append(f"captures={len(data.get('captures', []))} samples_total={st.get('samples_total')} "
               f"dropped={st.get('samples_dropped')} hw_overflow_events={st.get('hw_overflow_events')}")
    clk = data.get("clock", {}) or {}
    if clk.get("globaltimer_to_cupti_offset_ns") is not None:
        out.append(f"clock: cupti_time = globaltimer + {clk['globaltimer_to_cupti_offset_ns']} ns "
                   f"(+-{clk.get('offset_uncertainty_ns')} ns, spread {clk.get('offset_spread_ns')} ns over "
                   f"{len(clk.get('calibrations', []))} probes)")
    if data.get("dropped_metrics"):
        out.append(f"dropped metrics: {data['dropped_metrics']}")
    for w in data.get("warnings", [])[:20]:
        out.append(f"warning: {w}")

    caps = data.get("captures", [])
    if args.capture != "all":
        caps = [c for c in caps if str(c.get("capture_id")) == args.capture]
    if args.kernel:
        rx = re.compile(args.kernel)
        caps = [c for c in caps if rx.search(c.get("kernel", "") or "")]
    results = []
    for c in caps[: args.max_captures]:
        results.append(summarize_capture(c, metrics, aliases, args, out))
    if len(caps) > args.max_captures:
        out.append(f"\n... {len(caps) - args.max_captures} more captures (use --capture / --max-captures)")
    if args.ikp_trace:
        if not caps:
            out.append("no capture selected for the IKP overlay")
        else:
            cap = pick_capture_for_trace(data, caps, args.ikp_trace, args)
            overlay(data, cap, metrics, aliases, args.ikp_trace, args, out)
    print("\n".join(out))
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"source": args.pmsamp_json, "captures": results}, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
