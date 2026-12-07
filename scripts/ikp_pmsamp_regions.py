#!/usr/bin/env python3
"""Attribute PM samples (ikp_cupti_pmsamp.so) to the regions of an IKP trace.

PM sampling counts the whole GPU over time; the trace says which region every warp is in at any time. Both go
on one clock, and every sample window is split among the regions by the warp time they spend in it:

  overlap  a sample's value goes to the regions in proportion to their warp time in the window;
  nnls     a non-negative rate per warp of every region is fitted to all samples,
           counter(t) ~ sum_r rate_r * warps_r(t), and each sample is split by rate_r * warps_r(t).

nnls separates regions that run at the same time (e.g. a load warp and an MMA warp) as long as their mix varies
from sample to sample; its standard error says how well. A warp is in its innermost open region, or in
"<unmarked>" while its CTA runs; so the columns add up to all warp time.

Clock. The trace holds ns since `otherData.ikp_base_globaltimer` (raw %globaltimer); PM samples are in CUPTI time.
--align clock uses the collector's probe calibration (cupti = globaltimer + offset, about +-0.4 us). sm shifts the
samples from there so that the sampled SM activity best matches the one that the CTA lifetimes of the trace predict
(`otherData.cta_spans` [[block, sm, start, end]], else first to last event of each block). regions (the default
when the SM-activity metric was sampled) then shifts them so that the regions explain the additive counters best.
kernel-start puts the first CTA start on the CUPTI kernel start.

Report (--json): alignment, per region and metric the value while the region runs (`value`: nnls, `overlap`), its
standard error, totals of counters (`.sum` metrics, e.g. dram__bytes_read.sum), the fit quality, the regions every
warp role is in when a pipe runs low (bubbles), CTA lifetimes and stragglers, and the region mix of each phase.

Example:
  python3 scripts/ikp_pmsamp_regions.py pmsamp.json trace.json --json regions.json
"""

import argparse
import json
import re
import sys

import numpy as np

UNMARKED = "<unmarked>"
# Metrics that add up over the regions that run at the same time; the others (hit rates, per active cycle) are
# ratios, of which a region gets the mean over its warp time only.
ADDITIVE = re.compile(r"\.sum$|pct_of_peak_sustained_elapsed|per_second|per_cycle_elapsed")


def load_trace(path):
    """(trace, events [(name, start, end, block, warp)] in ns, CTA spans {block: (sm, start, end)})."""
    with open(path) as f:
        data = json.load(f)
    other = data.get("otherData", {})
    scale = other.get("ikp_scale", 1.0) or 1.0
    events, spans = [], {}
    for e in data.get("traceEvents", []):
        if e.get("ph") != "X":
            continue
        args = e.get("args", {})
        block, warp = args.get("block", e.get("pid")), args.get("warp", e.get("tid"))
        start = float(e["ts"]) / scale
        end = start + float(e.get("dur", 0)) / scale
        events.append((e["name"], start, end, block, warp))
        sm, s0, s1 = spans.get(block, (args.get("sm", -1), start, end))
        spans[block] = (sm, min(s0, start), max(s1, end))
    for block, sm, start, end in other.get("cta_spans", ()):
        spans[block] = (sm, start, end)
    return data, events, spans


def exclusive_segments(events, spans, warps_per_role):
    """{(region, role): (starts, ends)}: the time every warp spends in its innermost open region."""
    by_warp = {}
    for name, start, end, block, warp in events:
        by_warp.setdefault((block, warp), []).append((name, start, end))
    segments = {}

    def emit(t0, t1, name, role):
        if t1 > t0:
            starts, ends = segments.setdefault((name, role), ([], []))
            starts.append(t0)
            ends.append(t1)

    for (block, warp), evs in by_warp.items():
        role = int(warp) // warps_per_role if str(warp).isdigit() else warp
        lo, hi = spans[block][1], spans[block][2]
        points = sorted([(s, 0, i) for i, (_, s, _) in enumerate(evs)] + [(e, 1, i) for i, (_, _, e) in enumerate(evs)])
        stack, t = [], lo
        for when, is_end, i in points:  # the last region that started and has not ended; starts first at a tie
            when = min(max(when, lo), hi)
            emit(t, when, evs[stack[-1]][0] if stack else UNMARKED, role)
            t = max(t, when)
            if is_end:
                stack.remove(i)
            else:
                stack.append(i)
        emit(t, hi, UNMARKED, role)
    return {key: (np.array(s), np.array(e)) for key, (s, e) in segments.items()}


def integral(starts, ends):
    """F(t) = sum over the segments of their length before t (vectorized over t)."""
    s, e = np.sort(starts), np.sort(ends)
    cs, ce = np.concatenate([[0.0], np.cumsum(s)]), np.concatenate([[0.0], np.cumsum(e)])

    def f(t):
        i, j = np.searchsorted(s, t), np.searchsorted(e, t)
        return i * t - cs[i] - (j * t - ce[j])

    return f


def union(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def nnls(a, b):
    """Lawson-Hanson: argmin |a x - b| with x >= 0."""
    n = a.shape[1]
    x, free = np.zeros(n), np.zeros(n, bool)
    tol = 1e-10 * max(1.0, np.abs(a.T @ b).max(initial=0))
    for _ in range(3 * n):
        w = a.T @ (b - a @ x)
        if free.all() or np.where(free, -np.inf, w).max() <= tol:
            break
        free[np.argmax(np.where(free, -np.inf, w))] = True
        for _ in range(3 * n):
            z = np.zeros(n)
            z[free] = np.linalg.lstsq(a[:, free], b, rcond=None)[0]
            if (z[free] > 0).all():
                x = z
                break
            neg = free & (z <= 0)
            x = x + np.min(x[neg] / np.maximum(x[neg] - z[neg], 1e-300)) * (z - x)
            free &= x > 0
            x[~free] = 0
    return x


def rate_of(metric, samples):
    """(the samples that have `metric`, its value: per ns for a counter (.sum), else the value)."""
    keep = np.array([metric in s["values"] for s in samples])
    y = np.array([s["values"].get(metric, 0.0) for s in samples])
    return keep, y / np.array([s["end_ns"] - s["start_ns"] for s in samples], float) if metric.endswith(".sum") else y


def fit(x, rate, dt):
    """rate ~ x @ beta, beta >= 0, samples weighted by their length: beta, its standard errors, R2, residuals."""
    sw = np.sqrt(dt)
    xw = x * sw[:, None]
    beta = nnls(xw, rate * sw)
    resid = (rate - x @ beta) * sw
    dof = max(1, len(rate) - int((beta > 0).sum()))
    stderr = np.sqrt(np.clip(np.diag((resid @ resid / dof) * np.linalg.pinv(xw.T @ xw)), 0, None))
    tss = ((rate - np.average(rate, weights=dt)) ** 2 * dt).sum()
    return beta, stderr, (1 - resid @ resid / tss) if tss > 0 else None, resid


def vif(x, dt):
    """Variance inflation factor of every column of x (samples weighted by length): 1 / (1 - R2) of the column
    regressed on the others (uncentered). Large: the column is nearly a combination of the others, so its rate (and
    the split of a counter between it and them) is not identifiable from these samples."""
    xw = x * np.sqrt(dt)[:, None]
    out = []
    for i in range(x.shape[1]):
        y, rest = xw[:, i], np.delete(xw, i, axis=1)
        if y @ y <= 0:
            out.append(None)
            continue
        resid = y - rest @ np.linalg.lstsq(rest, y, rcond=None)[0] if rest.shape[1] else y
        out.append(float(min(y @ y / max(resid @ resid, 1e-300), 1e12)))
    return out


def nearest_max(scores):
    """Index of the maximum of `scores` that a climb from the middle reaches, or the middle if the climb ends at the
    edge: periodic phases also fit a shift by a region's length (with the regions swapped)."""
    i = len(scores) // 2
    while True:
        j = max((k for k in (i - 1, i + 1) if 0 <= k < len(scores)), key=lambda k: scores[k])
        if scores[j] <= scores[i]:
            return i if 0 < i < len(scores) - 1 else len(scores) // 2
        i = j


def vertex(values, i, step):
    """Offset from index i of the extremum of the parabola through values[i-1:i+2] (0 at an edge or if flat)."""
    if not 0 < i < len(values) - 1 or (values[i] - values[i - 1]) * (values[i] - values[i + 1]) <= 0:
        return 0.0  # not a strict local extremum
    return step * 0.5 * (values[i - 1] - values[i + 1]) / (values[i - 1] + values[i + 1] - 2 * values[i])


def calibration(cap, data):
    """globaltimer -> CUPTI offset of a capture (the collector's probe), or None."""
    return cap.get("globaltimer_to_cupti_offset_ns", data.get("clock", {}).get("globaltimer_to_cupti_offset_ns"))


def pick_capture(data, trace_span, base, args):
    caps = data.get("captures", [])
    if args.capture is not None:
        caps = [c for c in caps if str(c.get("capture_id")) == str(args.capture)]
    if args.kernel:
        caps = [c for c in caps if re.search(args.kernel, c.get("kernel", ""))]
    if not caps:
        sys.exit("no capture selected")
    offset = lambda c: calibration(c, data) or 0
    t0, t1 = trace_span
    return max(caps, key=lambda c: min(c["kernel_end_ns"] - base - offset(c), t1) - max(c["kernel_start_ns"] - base - offset(c), t0))


def align(cap, data, base, spans, metrics, args):
    """Shift (cupti time - shift = trace time) and how it was found."""
    clock = data.get("clock", {})
    offset = calibration(cap, data)
    first = min(s for _, s, _ in spans.values())
    info = {"calibration_ns": offset, "offset_uncertainty_ns": clock.get("offset_uncertainty_ns")}
    shift = base + int(offset) if offset is not None else None
    mode = args.align
    sm_metric = next((m for m in metrics if args.align_metric in m), None)
    if mode == "auto":
        mode = "regions" if sm_metric else "clock" if shift is not None else "kernel-start"
    if mode in ("sm", "regions") and not sm_metric:
        sys.exit(f"--align {mode} needs a sampled metric that contains {args.align_metric!r}")
    if shift is not None and not cap["kernel_start_ns"] - 10_000 <= first + shift <= cap["kernel_end_ns"]:
        info["calibration_rejected"] = "puts the first CTA outside the CUPTI kernel (offset jumped between probes?)"
        shift = None  # seen on H100: the calibrations of one process differed by 1.7 s
    if mode == "kernel-start" or shift is None:  # also the start of a fit without calibration
        shift, mode = cap["kernel_start_ns"] - int(first), mode if mode in ("sm", "regions") else "kernel-start"
    info["method"] = mode
    if mode not in ("sm", "regions"):
        return shift, info
    # Predicted SM activity: the number of SMs with a resident CTA, from the CTA lifetimes.
    busy = []
    for sm in {sm for sm, _, _ in spans.values()}:
        busy += union([(s, e) for b, (m, s, e) in spans.items() if m == sm])
    g = integral(np.array([s for s, _ in busy]), np.array([e for _, e in busy]))
    reach = args.align_search_ns
    last = max(e for _, _, e in spans.values())
    # Which edges of the SM activity to match. A CTA is active a few hundred ns before its first instruction (on
    # GH200 the start edge alone gave a 450-550 ns later shift than the end edge), so the end is the default.
    lo, hi = {"start": (first, (first + last) / 2), "end": ((first + last) / 2, last), "both": (first, last)}[args.align_edge]
    samples = [s for s in cap["samples"] if sm_metric in s["values"] and s["end_ns"] > s["start_ns"] and
               s["end_ns"] - shift > lo - 2 * reach and s["start_ns"] - shift < hi + 2 * reach]
    a = np.array([s["start_ns"] - shift for s in samples], float)
    b = np.array([s["end_ns"] - shift for s in samples], float)
    y = np.array([s["values"][sm_metric] for s in samples])
    deltas = np.arange(-reach, reach + args.align_step_ns, args.align_step_ns)
    sse = []
    for d in deltas:
        pred = (g(b + d) - g(a + d)) / (b - a)
        scale = pred @ y / max(pred @ pred, 1e-30)
        sse.append(((y - scale * pred) ** 2).sum())
    i = int(np.argmin(sse))
    d = float(deltas[i]) + vertex(sse, i, args.align_step_ns)
    pred = (g(b + d) - g(a + d)) / (b - a)
    scale = pred @ y / max(pred @ pred, 1e-30)
    tss = ((y - y.mean()) ** 2).sum()
    info.update({"metric": sm_metric, "sm_shift_ns": round(d, 1), "samples": len(y),
                 "r2": round(1 - ((y - scale * pred) ** 2).sum() / tss, 4) if tss > 0 else None,  # None: flat, no edge
                 "sm_count_estimate": round(100 / scale, 1) if scale > 0 and "pct" in sm_metric else None})
    if abs(d) >= reach - args.align_step_ns:
        info["warning"] = f"the best shift is at the edge of the search (+-{reach} ns): raise --align-search-ns"
    return shift - round(d), info  # integer ns: a float has 128 ns steps at 1e18


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pmsamp_json")
    ap.add_argument("trace_json", help="IKP Chrome trace on the global timer (otherData.ikp_base_globaltimer)")
    ap.add_argument("--capture", default=None, help="capture id (default: the one that overlaps the trace most)")
    ap.add_argument("--kernel", default=None, help="only captures whose kernel matches this regex")
    ap.add_argument("--metrics", default=None, help="comma list of metric substrings to attribute (default: all)")
    ap.add_argument("--method", choices=["nnls", "overlap"], default="nnls", help="what `value` and the totals use")
    ap.add_argument("--align", choices=["auto", "regions", "sm", "clock", "kernel-start"], default="auto",
                    help="auto: regions if the SM-activity metric was sampled, else clock")
    ap.add_argument("--align-metric", default="sm__cycles_active.avg", help="SM-activity metric that --align sm matches")
    ap.add_argument("--align-search-ns", type=int, default=2000, help="--align sm searches +- this around the clock")
    ap.add_argument("--align-step-ns", type=int, default=8)
    ap.add_argument("--align-edge", choices=["end", "start", "both"], default="end",
                    help="the edge of the kernel whose SM activity --align sm matches")
    ap.add_argument("--refine-search-ns", type=int, default=2000, help="--align regions searches +- this around --align sm")
    ap.add_argument("--refine-step-ns", type=int, default=16)
    ap.add_argument("--lag-ns", type=float, default=0, help="all counters lag the warps by this much")
    ap.add_argument("--metric-lag-ns", type=int, default=1000, help="fit a lag per metric within +- this (0: off)")
    ap.add_argument("--rates-from", default=None,
                    help="report (--json) of another run of the kernel whose per-warp rates (fit.<metric>.rates) split "
                         "this run's counters instead of a fit, e.g. a run whose roles were made to vary (gated)")
    ap.add_argument("--zero", default=None,
                    help="regex of regions whose rate is 0 for every additive counter (e.g. a sleep that only waits): "
                         "roles resident all the time have states that add up to their warps, so one known state "
                         "per role makes the others identifiable")
    ap.add_argument("--warps-per-role", type=int, default=4, help="warps of one role (4: a warp group)")
    ap.add_argument("--bubble-metric", default="pipe_tensor", help="metric substring whose low samples are bubbles")
    ap.add_argument("--bubble-fraction", type=float, default=0.5, help="bubble: below this fraction of its p90")
    ap.add_argument("--phases", type=int, default=8, help="slices of the kernel for the phase view")
    ap.add_argument("--stragglers", type=int, default=5, help="CTAs that end last, listed")
    ap.add_argument("--per-sample", action="store_true", help="also write the attribution of every sample")
    ap.add_argument("--trace-out", default=None, help="write the trace with the samples and their attribution as counters")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    with open(args.pmsamp_json) as f:
        data = json.load(f)
    trace, events, spans = load_trace(args.trace_json)
    base, scale = trace.get("otherData", {}).get("ikp_base_globaltimer"), trace.get("otherData", {}).get("ikp_scale", 1.0) or 1.0
    if base is None or not events:
        sys.exit("the trace has no otherData.ikp_base_globaltimer or no complete events")
    t_first, t_last = min(s for _, s, _ in spans.values()), max(e for _, _, e in spans.values())
    cap = pick_capture(data, (t_first, t_last), base, args)
    metrics = [m for m in data["metrics"] if not args.metrics or any(p in m for p in args.metrics.split(","))]
    shift, alignment = align(cap, data, base, spans, data["metrics"], args)
    shift += round(args.lag_ns)

    segments = exclusive_segments(events, spans, args.warps_per_role)
    regions = sorted({r for r, _ in segments})
    roles = sorted({role for _, role in segments}, key=str)
    funcs = {key: integral(*seg) for key, seg in segments.items()}

    def activity(shift):
        """Sample windows on the trace clock and warps[k, r, role], the average number of warps of `role` in
        region r during sample k."""
        a = np.array([s["start_ns"] - shift for s in samples], float)
        b = np.array([s["end_ns"] - shift for s in samples], float)
        warps = np.zeros((len(samples), len(regions), len(roles)))
        for (r, role), f in funcs.items():
            warps[:, regions.index(r), roles.index(role)] = (f(b) - f(a)) / (b - a)
        return a, b, warps

    # A shift by most of a region's length can swap alternating regions: search less than half of a median one.
    half_region = 0.45 * np.median([e - s for _, s, e, _, _ in events])

    def limit(reach):
        return max(args.refine_step_ns, min(reach, half_region)) // args.refine_step_ns * args.refine_step_ns

    samples = [s for s in cap["samples"] if s["end_ns"] - shift > t_first and s["start_ns"] - shift < t_last and s["end_ns"] > s["start_ns"]]
    if not samples:
        sys.exit(f"no PM sample of capture {cap.get('capture_id')} overlaps the trace (shift {shift} ns)")
    rates = {m: rate_of(m, samples) for m in metrics}
    r2_of = lambda result: -1.0 if result[2] is None else result[2]
    additive = {m: kr for m, kr in rates.items() if ADDITIVE.search(m) and kr[0].any()}
    if alignment["method"] == "regions" and additive:  # refine: the shift under which the regions explain the counters best
        deltas = np.arange(-limit(args.refine_search_ns), limit(args.refine_search_ns) + 1, args.refine_step_ns)
        scores = []
        for d in deltas:
            a, b, warps = activity(shift - int(d))
            scores.append(np.mean([r2_of(fit(warps.sum(axis=2)[keep], rate[keep], (b - a)[keep])) for keep, rate in additive.values()]))
        i = nearest_max(scores)
        d = float(deltas[i]) + vertex(scores, i, args.refine_step_ns)
        shift -= round(d)
        alignment.update({"refine_shift_ns": round(d, 1), "mean_r2": round(float(scores[i]), 4)})
    fitted = np.array([not (args.zero and re.search(args.zero, r)) for r in regions], float)  # 0: rate fixed at 0
    a, b, warps = activity(shift)
    dt = b - a
    x = warps.sum(axis=2)
    warp_ns = (x * dt[:, None]).sum(axis=0)
    mean_warps = warp_ns.sum() / dt.sum()
    report = {
        "capture": cap.get("capture_id"), "kernel": cap.get("kernel"), "interval_ns": data.get("interval"),
        "samples": len(samples), "duration_ns": round(t_last - t_first, 1),
        "cupti_kernel_ns": cap["kernel_end_ns"] - cap["kernel_start_ns"], "alignment": alignment,
        "regions": {r: {"warp_time_share": round(warp_ns[i] / warp_ns.sum(), 4), "metrics": {}} for i, r in enumerate(regions)},
        "fit": {},
    }
    for r, v, f in zip(regions, vif(x * fitted, dt), fitted):
        report["regions"][r]["vif"] = None if v is None or not f else round(v, 2)
    source = None
    if args.rates_from:
        with open(args.rates_from) as f:
            source = json.load(f)["fit"]
    for r in regions:
        durations = [e - s for n, s, e, _, _ in events if n == r]
        if durations:
            report["regions"][r].update({"events": len(durations), "event_ns_median": round(float(np.median(durations)), 1)})

    per_sample = {"t0": a.round(1).tolist(), "t1": b.round(1).tolist(), "warps": {r: x[:, i].round(3).tolist() for i, r in enumerate(regions)}, "attributed": {}}
    for m in metrics:
        keep, rate = rates[m]
        if not keep.any():
            continue
        xs, rs, ws = x[keep], rate[keep], dt[keep]
        amount = rs * ws
        overlap = (amount[:, None] * xs).sum(axis=0) / np.maximum((ws[:, None] * xs).sum(axis=0), 1e-30)  # mean while r runs
        report["fit"][m] = {"samples": int(keep.sum()), "additive": bool(ADDITIVE.search(m))}
        if not ADDITIVE.search(m):
            for i, r in enumerate(regions):
                report["regions"][r]["metrics"][m] = {"value": round(float(overlap[i]), 4)}
            continue
        if args.metric_lag_ns:  # units lag the warps by different times (e.g. DRAM vs SM): the best lag per metric
            lags = np.arange(-limit(args.metric_lag_ns), limit(args.metric_lag_ns) + 1, args.refine_step_ns)
            lag = int(lags[nearest_max([r2_of(fit(activity(shift + int(l))[2].sum(axis=2)[keep] * fitted, rs, ws)) for l in lags])])
            xs = activity(shift + lag)[2].sum(axis=2)[keep]
            overlap = (amount[:, None] * xs).sum(axis=0) / np.maximum((ws[:, None] * xs).sum(axis=0), 1e-30)
            report["fit"][m]["lag_ns"] = lag
        beta, stderr, r2, resid = fit(xs * fitted, rs, ws)
        if source is not None:  # another run's rates (regions it does not have: 0); its fit quality here
            beta = np.array([source.get(m, {}).get("rates", {}).get(r, 0.0) for r in regions])
            resid = (rs - xs @ beta) * np.sqrt(ws)
            tss = ((rs - np.average(rs, weights=ws)) ** 2 * ws).sum()
            r2, stderr = (1 - resid @ resid / tss) if tss > 0 else None, np.full(len(regions), np.nan)
            report["fit"][m]["rates_from"] = args.rates_from
        report["fit"][m].update({"r2": round(r2, 4) if r2 is not None else None, "residual_rms": float(np.sqrt(resid @ resid / ws.sum())),
                                 "rates": {r: float(beta[i]) for i, r in enumerate(regions)}})
        model = xs * beta if args.method == "nnls" else xs
        model = np.where(model.sum(axis=1, keepdims=True) > 0, model, xs)
        share = model / np.maximum(model.sum(axis=1, keepdims=True), 1e-30)
        if m.endswith(".sum"):
            report["fit"][m]["total"] = float(amount.sum())
        for i, r in enumerate(regions):
            attributed = float((amount * share[:, i]).sum())
            row = {"value": attributed * mean_warps / warp_ns[i] if warp_ns[i] > 0 else None,  # while r runs on the whole GPU
                   "nnls": float(beta[i] * mean_warps), "overlap": float(overlap[i]), "stderr": float(stderr[i] * mean_warps),
                   "total" if m.endswith(".sum") else "share": attributed if m.endswith(".sum") else attributed / max(amount.sum(), 1e-30)}
            report["regions"][r]["metrics"][m] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
        if args.per_sample or args.trace_out:
            att = np.zeros((len(samples), len(regions)))
            att[keep] = rs[:, None] * share
            per_sample["attributed"][m] = {r: att[:, i].round(4).tolist() for i, r in enumerate(regions)}

    # Bubbles: the samples in which the pipe runs below a fraction of its p90; where every role is then.
    bm = next((m for m in metrics if args.bubble_metric and args.bubble_metric in m), None)
    if bm:
        y = np.array([s["values"].get(bm, np.nan) for s in samples])
        threshold = args.bubble_fraction * np.nanpercentile(y, 90)
        low = y < threshold
        roles_view = {}
        for j, role in enumerate(roles):
            view = {}
            for name, mask in (("bubble", low), ("busy", ~low)):
                w = (warps[mask][:, :, j] * dt[mask][:, None]).sum(axis=0)
                view[name] = {r: round(w[i] / w.sum(), 3) for i, r in enumerate(regions) if w.sum() > 0 and w[i] / w.sum() >= 0.005}
            roles_view[str(role) if args.warps_per_role != 4 else f"warpgroup{role}"] = view
        report["bubbles"] = {"metric": bm, "threshold": round(float(threshold), 3), "samples": int(low.sum()),
                             "time_ns": round(float(dt[low].sum()), 1), "roles": roles_view}

    # CTAs: lifetimes, stragglers, and how busy each SM was.
    life = np.array([e - s for _, s, e in spans.values()])
    ends = np.array([e for _, _, e in spans.values()])
    busy = {}
    for block, (sm, s, e) in spans.items():
        busy.setdefault(sm, []).append((s, e))
    sm_busy = np.array([sum(e - s for s, e in union(iv)) / (t_last - t_first) for iv in busy.values()])
    report["ctas"] = {
        "count": len(spans), "sms": len(busy),
        "duration_ns": {f"p{p}": round(float(np.percentile(life, p)), 1) for p in (0, 50, 90, 100)},
        "start_spread_ns": round(float(np.ptp([s for _, s, _ in spans.values()])), 1),
        "tail_ns": round(float(t_last - np.percentile(ends, 90)), 1),
        "sm_busy": {f"p{p}": round(float(np.percentile(sm_busy, p)), 3) for p in (0, 50, 100)},
        "stragglers": [{"block": b, "sm": sm, "start_ns": round(s - t_first, 1), "end_ns": round(e - t_first, 1)}
                       for b, (sm, s, e) in sorted(spans.items(), key=lambda kv: -kv[1][2])[:args.stragglers]],
    }
    # Phases: the region mix and the metrics of every slice of the kernel.
    edges = np.linspace(t_first, t_last, args.phases + 1)
    report["phases"] = []
    for p0, p1 in zip(edges, edges[1:]):
        w = {r: sum(funcs[(r, role)](p1) - funcs[(r, role)](p0) for role in roles if (r, role) in funcs) for r in regions}
        total = sum(w.values()) or 1.0
        over = np.clip(np.minimum(b, p1) - np.maximum(a, p0), 0, None)
        report["phases"].append({
            "start_ns": round(p0 - t_first, 1), "end_ns": round(p1 - t_first, 1),
            "regions": {r: round(v / total, 3) for r, v in sorted(w.items(), key=lambda kv: -kv[1]) if v / total >= 0.01},
            "metrics": {m: round(float(np.average(rate[keep], weights=over[keep])), 4)
                        for m, (keep, rate) in rates.items() if over[keep].sum() > 0},
        })
    if args.per_sample:
        report["per_sample"] = per_sample
    if args.trace_out:  # counter tracks on the clock of the trace
        for k, s in enumerate(samples):
            ts = a[k] * scale
            for m in metrics:
                if m in s["values"]:
                    trace["traceEvents"].append({"ph": "C", "pid": "PM sampling", "name": m, "ts": ts, "args": {"value": s["values"][m]}})
                if m in per_sample["attributed"]:
                    trace["traceEvents"].append({"ph": "C", "pid": f"PM by region ({args.method})", "name": m, "ts": ts,
                                                 "args": {r: v[k] for r, v in per_sample["attributed"][m].items()}})
        with open(args.trace_out, "w") as f:
            json.dump(trace, f)

    lines = [f"capture {report['capture']} {str(report['kernel'])[:80]}: {len(samples)} samples, "
             f"{report['duration_ns'] / 1e3:.2f} us, {len(spans)} CTAs, alignment {alignment}"]
    for r, info in report["regions"].items():
        values = ", ".join(f"{m.split('.')[0]} {v['value']:.4g}" for m, v in info["metrics"].items() if v["value"] is not None)
        lines.append(f"  {r[:28]:<28} warp time {info['warp_time_share']:6.1%}  {values}")
    print("\n".join(lines))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
