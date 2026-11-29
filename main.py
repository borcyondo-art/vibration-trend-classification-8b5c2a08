# SPDX-License-Identifier: MIT
"""Vibration trend classification and onset estimation.

Reads one JSON line per .in file ({timestamps, values}) from
MAKEFUN_INPUT_DIR and writes one JSON line per matching .out file
({label, onset_time}) to MAKEFUN_OUTPUT_DIR. Standard library only.
"""
import glob
import json
import math
import os
from bisect import bisect_right


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def _floor_mask(times, logs):
    """Mark low inactive (floor) readings via the largest log-value gap.

    Floor readings sit far below the active level with a clear gap in the
    sorted log values. A split is rejected when the low cluster is really
    an earlier regime: entirely before/after the upper cluster, spanning
    at least 10 days with at least 6 readings, and not extremely low.
    """
    n = len(logs)
    order = sorted(range(n), key=lambda i: logs[i])
    svals = [logs[i] for i in order]
    best = None
    for i in range(n - 1):
        lo_n = i + 1
        hi_n = n - lo_n
        if lo_n < 2 or hi_n < 8:
            continue
        gap = svals[i + 1] - svals[i]
        if gap < 0.40:
            continue
        lo_med = _median(svals[:lo_n])
        hi_med = _median(svals[lo_n:])
        if hi_med - lo_med < 0.9:
            continue
        if best is None or gap > best[0]:
            best = (gap, i, lo_med, hi_med)
    if best is None:
        return [False] * n
    _, i, lo_med, hi_med = best
    thr = 0.5 * (svals[i] + svals[i + 1])
    mask = [v <= thr for v in logs]
    lo_idx = [k for k in range(n) if mask[k]]
    hi_idx = [k for k in range(n) if not mask[k]]
    lo_span = times[lo_idx[-1]] - times[lo_idx[0]]
    ratio = math.exp(lo_med - hi_med)
    all_before = times[lo_idx[-1]] < times[hi_idx[0]]
    all_after = times[lo_idx[0]] > times[hi_idx[-1]]
    if (all_before or all_after) and ratio >= 0.15 and lo_span >= 10.0 and len(lo_idx) >= 6:
        return [False] * n
    return mask


def _deglitch(logs):
    """Replace isolated single-reading spikes/dips (estimation only)."""
    out = list(logs)
    n = len(logs)
    for i in range(1, n - 1):
        a, b = logs[i - 1], logs[i + 1]
        if abs(a - b) < 0.6 and abs(logs[i] - 0.5 * (a + b)) > 1.0:
            out[i] = 0.5 * (a + b)
    return out


def _seg_stats(prefix, prefix2, a, b):
    cnt = b - a
    if cnt <= 0:
        return 0.0, 0.0
    total = prefix[b] - prefix[a]
    total2 = prefix2[b] - prefix2[a]
    mean = total / cnt
    var = max(0.0, total2 / cnt - mean * mean)
    return mean, var


def _best_segments(vals, times):
    """Coarse + refined 3-segment split minimising within-segment SSE."""
    n = len(vals)
    prefix = [0.0] * (n + 1)
    prefix2 = [0.0] * (n + 1)
    for i, v in enumerate(vals):
        prefix[i + 1] = prefix[i] + v
        prefix2[i + 1] = prefix2[i] + v * v

    def sse(a, b):
        if b - a <= 0:
            return 0.0
        mean, var = _seg_stats(prefix, prefix2, a, b)
        return var * (b - a)

    def total(i, j):
        return sse(0, i) + sse(i, j) + sse(j, n)

    step = max(1, n // 120)
    cand = set(range(0, n + 1, step))
    cand.add(n)
    for i in range(1, n):
        if times[i] - times[i - 1] > 3.0:
            cand.add(i)
    cand = sorted(cand)
    if len(cand) > 300:
        # Cap the coarse grid so many >3-day gaps cannot blow up the
        # pair search on very long series (time cap is 1.2 s).
        keep = [cand[int(round(k * (len(cand) - 1) / 299.0))] for k in range(300)]
        cand = sorted(set(keep))
    best = None
    best_ij = (0, n)
    for ii, i in enumerate(cand):
        for j in cand[ii + 1:]:
            if i > 0 and i < 3:
                continue
            if j < n and n - j < 3:
                continue
            if 0 < j - i < 3:
                continue
            val = total(i, j)
            if best is None or val < best:
                best = val
                best_ij = (i, j)
    i, j = best_ij
    cur = step
    while cur >= 1:
        improved = True
        while improved:
            improved = False
            for di, dj in ((-cur, 0), (cur, 0), (0, -cur), (0, cur),
                           (-cur, -cur), (cur, cur), (-cur, cur), (cur, -cur)):
                ni, nj = i + di, j + dj
                if not (0 <= ni < nj <= n):
                    continue
                if ni > 0 and ni < 3:
                    continue
                if nj < n and n - nj < 3:
                    continue
                if 0 < nj - ni < 3:
                    continue
                val = total(ni, nj)
                if val < best - 1e-12:
                    best, i, j = val, ni, nj
                    improved = True
        cur //= 2
    return i, j, best


def _rule_c(times, vals):
    """Tail-only upward departure with too little tail: insufficient data.

    Returns True when the last 2-5 readings are clearly elevated over the
    earlier series (glitch-free values) and no earlier sustained window
    already sat at that tail level (a return to an earlier high regime).
    """
    n = len(vals)
    if n < 12:
        return False
    for k in (5, 4, 3, 2):
        if n - k < 10:
            continue
        tail = vals[n - k:]
        base = _median(vals[:n - k])
        if _median(tail) - base < 0.22:
            continue
        if sum(1 for v in tail if v > base + 0.15) < k - 1:
            continue
        tail_med = _median(tail)
        # Return to an earlier high regime: some earlier run of >=7
        # readings already lived at the tail level.
        for a in range(0, n - k - 6):
            if abs(_median(vals[a:a + 7]) - tail_med) <= 0.15:
                return False
        mid = 0.5 * (times[n - k - 1] + times[n - k])
        if times[-1] - mid < 7.0:
            return True
        # 2-5 elevated tail readings that never earn confirmation.
        return True
    return False


def classify(times_in, values_in):
    pairs = sorted(zip(times_in, values_in))
    times = [float(p[0]) for p in pairs]
    raw = [float(p[1]) for p in pairs]
    n = len(times)
    if n < 4:
        return "insufficient_data", None
    logs = [math.log(v) if v > 0 else math.log(1e-12) for v in raw]
    mask = _floor_mask(times, logs)
    act_t = [t for t, m in zip(times, mask) if not m]
    act_y = [y for y, m in zip(logs, mask) if not m]
    na = len(act_t)
    if na < 15 or act_t[-1] - act_t[0] < 14.0:
        return "insufficient_data", None
    vals = _deglitch(act_y)
    i, j, sse = _best_segments(vals, act_t)
    bounds = [b for b in (0, i, j, na) if 0 <= b <= na]
    bounds = sorted(set(bounds))
    segs = []
    for a, b in zip(bounds, bounds[1:]):
        if b > a:
            segs.append((a, b, _median(vals[a:b])))
    if len(segs) < 2:
        return ("insufficient_data", None) if _rule_c(act_t, vals) else ("no_change", None)
    base_med = segs[0][2]
    # Pooled within-segment spread for a significance gate.
    dof = max(1, na - len(segs))
    pooled = math.sqrt(max(sse, 0.0) / dof) if sse > 0 else 0.0
    seg_onset = None
    shift = 0.0
    for (a, b, med) in segs[1:]:
        # Baseline is every reading before this segment: an early
        # restart transient must not inflate it (it would hide a step).
        base = _median(vals[:a])
        d = med - base
        if d >= 0.20 and d > shift:
            se = pooled * math.sqrt(1.0 / max(1, a) + 1.0 / max(1, b - a)) if pooled > 0 else 0.0
            if pooled <= 0 or d >= 3.0 * se:
                seg_onset, shift, base_med = a, d, base
                break
    if seg_onset is None:
        return ("insufficient_data", None) if _rule_c(act_t, vals) else ("no_change", None)
    # Refine onset: walk back from the segment start through the
    # contiguous elevated run, so a gradual rise is dated at its first
    # departure from baseline, not at the segment split.
    smooth = []
    for k in range(na):
        lo = max(0, k - 1)
        hi = min(na, k + 2)
        smooth.append(_median(vals[lo:hi]))
    onset = seg_onset
    while onset > 0:
        if smooth[onset - 1] > base_med + 0.08 and _median(vals[onset - 1:onset + 5]) > base_med + 0.15:
            onset -= 1
        else:
            break
    pre_med = _median(vals[:onset])
    pre_n = onset
    post_n = na - onset
    pre_span = act_t[onset - 1] - act_t[0] if onset > 0 else 0.0
    post_span = act_t[-1] - act_t[onset] if onset < na else 0.0
    if onset == 0:
        thirds = [vals[k * na // 3:(k + 1) * na // 3] for k in range(3)]
        meds = [_median(t) for t in thirds if t]
        if len(meds) >= 2 and max(meds) - min(meds) <= 0.18:
            return "no_change", None
        return "insufficient_data", None
    if pre_n < 6 or pre_span < 10.0 or post_n < 7 or post_span < 14.0:
        # A short tail that merely returns to an earlier sustained high
        # regime is a temporary effect, not an unconfirmed change.
        post_med = _median(vals[onset:])
        for a in range(0, max(0, onset - 6)):
            if abs(_median(vals[a:a + 7]) - post_med) <= 0.15:
                return "no_change", None
        return "insufficient_data", None
    # Shape of the post-onset series.
    post = vals[onset:]
    post_t = act_t[onset:]
    m = len(post)
    thirds = [post[k * m // 3:(k + 1) * m // 3] for k in range(3)]
    tmed = [_median(t) for t in thirds if t]
    while len(tmed) < 3:
        tmed.append(tmed[-1])
    peak = max(smooth[onset:])
    elev_peak = peak - pre_med
    elev_late = tmed[2] - pre_med
    # Sustained multi-reading, multi-day elevation for a spike.
    elev_idx = [k for k in range(onset, na) if smooth[k] > pre_med + 0.5 * elev_peak]
    elev_span = (act_t[elev_idx[-1]] - act_t[elev_idx[0]]) if len(elev_idx) >= 2 else 0.0
    is_spike = (
        elev_peak >= 0.30
        and elev_late <= 0.45 * elev_peak
        and elev_late <= 0.35
        and len(elev_idx) >= 3
        and elev_span >= 2.0
        and act_t[elev_idx[0]] <= post_t[0] + 0.75 * (post_t[-1] - post_t[0])
    )
    if is_spike:
        label = "spike_recovery"
    else:
        mid_t = 0.5 * (post_t[0] + post_t[-1])
        first_half = [v for v, t in zip(post, post_t) if t < mid_t]
        second_half = [v for v, t in zip(post, post_t) if t >= mid_t]
        rise = False
        if first_half and second_half:
            rise = (_median(second_half) - _median(first_half) >= 0.15
                    and tmed[2] >= tmed[1] - 0.08
                    and _median(second_half) - pre_med >= 0.25)
        label = "sustained_rise" if rise else "step_stable"
    onset_time = 0.5 * (act_t[onset - 1] + act_t[onset])
    if label == "sustained_rise":
        # A slow rise departs gradually, so the walk-back dates it late.
        # Extrapolate the early post-onset trend (raw values) back to the
        # baseline level and date the crossing instead. Two windows are
        # fitted and the latest credible crossing is used: a long window
        # steadies a slow rise, a short window avoids overshooting when
        # the rise proceeds in stages.
        pre_raw = _median([math.exp(v) for v in vals[:onset]])
        crosses = []
        for frac in (0.5, 0.25):
            end = post_t[0] + frac * (post_t[-1] - post_t[0])
            xs = [t for t in post_t if t <= end]
            ys = [math.exp(v) for v, t in zip(post, post_t) if t <= end]
            if len(xs) < 4:
                continue
            mx = sum(xs) / len(xs)
            my = sum(ys) / len(ys)
            sxx = sum((x - mx) ** 2 for x in xs)
            sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            if sxx > 0 and sxy > 0:
                cross = mx + (pre_raw - my) / (sxy / sxx)
                if act_t[0] <= cross <= act_t[onset] and act_t[onset] - cross <= 15.0:
                    crosses.append(cross)
        if crosses:
            cross = max(crosses)
            idx = bisect_right(act_t, cross)
            if 0 < idx < na:
                onset_time = 0.5 * (act_t[idx - 1] + act_t[idx])
    return label, onset_time


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(in_dir, "*.in"))):
        stem = os.path.basename(path)[:-3]
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.loads(fh.read().strip().splitlines()[0])
            label, onset = classify(data["timestamps"], data["values"])
        except Exception:
            label, onset = "insufficient_data", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
