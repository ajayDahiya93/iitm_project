"""
defences.py - Traffic-shaping defences operating on metadata only.

Every defence takes a session (t, l, d, f, k) and returns the *observable*
shaped trace (t', l', d') together with the cost accounting:
    overhead  = extra bytes / original bytes
    delay     = per-real-packet added delay array (s)
"""
import numpy as np
from xrsim import MTU, HDR


def _pack(t, l, d):
    t = np.asarray(t, float); l = np.asarray(l, float); d = np.asarray(d, np.int8)
    o = np.argsort(t, kind="stable")
    return t[o], l[o], d[o]


def no_defence(s):
    return s["t"], s["l"], s["d"], 0.0, np.zeros(len(s["t"]))


def random_padding(s, max_pad=600, rng=None):
    """Pad every packet by U(0, max_pad) bytes, capped at MTU. No delay."""
    rng = rng or np.random.default_rng(0)
    l = np.minimum(s["l"] + rng.uniform(0, max_pad, len(s["l"])), MTU)
    return s["t"], l, s["d"], (l.sum() - s["l"].sum()) / s["l"].sum(), np.zeros(len(l))


def constant_rate(s, dl_mbps=40.0, ul_hz=500, ul_len=260):
    """Constant-rate shaping: DL as MTU packets at a fixed rate, UL as fixed-size
    packets at a fixed rate; real bytes queue (FIFO); empty slots carry dummies."""
    t, l, d = s["t"], s["l"], s["d"]
    dur = s["duration"]
    out_t, out_l, out_d, delays = [], [], [], np.zeros(len(t))
    for direction, period, size in ((1, MTU * 8 / (dl_mbps * 1e6), MTU), (-1, 1.0 / ul_hz, ul_len)):
        m = np.where(d == direction)[0]
        slots = np.arange(0, dur, period)
        cap = size - HDR
        arr_t = t[m]; arr_b = np.maximum(l[m] - HDR, 1)
        cum_arr = np.cumsum(arr_b)
        arrived_by = np.searchsorted(arr_t, slots, side="right")
        A = np.where(arrived_by > 0, cum_arr[np.maximum(arrived_by - 1, 0)], 0.0)
        j = np.arange(len(slots))
        cum_served = np.minimum((j + 1) * cap, j * cap + np.minimum.accumulate(A - j * cap))
        jdx = np.searchsorted(cum_served, cum_arr - 1e-6)
        dep = np.where(jdx < len(slots), slots[np.minimum(jdx, len(slots) - 1)] + period, dur + 1.0)
        delays[m] = np.maximum(dep - arr_t, 0)
        out_t.append(slots); out_l.append(np.full(len(slots), size)); out_d.append(np.full(len(slots), direction))
    tt, ll, dd = _pack(np.concatenate(out_t), np.concatenate(out_l), np.concatenate(out_d))
    return tt, ll, dd, (ll.sum() - l.sum()) / l.sum(), delays


UL_LEN = 260
DL_RESP = 420
MIN_BIN = 2 * MTU

ACTION_GROUPS = {
    "A1_ul_size":    ["Size", "Direction"],
    "A2_ul_events":  ["Direction", "Size"],
    "A3_ul_cadence": ["Timing", "Burst"],
    "A4_dl_binning": ["Size", "Burst"],
    "A5_dl_cover":   ["Burst", "Timing"],
    "A6_dl_floor":   ["Volume"],
}


def _ladder(size, rho):
    size = np.maximum(size, MIN_BIN)
    return MIN_BIN * rho ** np.ceil(np.log(size / MIN_BIN) / np.log(rho) - 1e-9)


def budget_aware(s, beta=0.30, priority=None, rng=None, ev_target=24.0, tau=0.004,
                 ul_slot_hz=(500, 333, 250), cover_hz=120):
    """Budget-aware shaper (BAS-G): greedy allocation in priority order; each
    action is applied fully, degraded, or skipped so overhead never exceeds beta."""
    rng = rng or np.random.default_rng(0)
    priority = priority or list(ACTION_GROUPS)
    t, l, d, fid, kind = s["t"], s["l"], s["d"], s["f"], s["k"]
    dur, phy = s["duration"], s["phy"] * 1e6
    orig = l.sum(); remain = beta * orig
    delays = np.zeros(len(t)); log = {}
    new_l = l.copy()
    ul_slotted = False; binned_sizes = None
    extra_t, extra_l, extra_d = [], [], []
    cur = [None]

    def spend(c):
        nonlocal remain
        remain -= c
        log[cur[0] + "_cost"] = c / orig

    for a in priority:
        cur[0] = a
        if a == "A1_ul_size":
            ul = (d == -1) & (new_l > 0)
            c = np.sum(np.maximum(UL_LEN - new_l[ul], 0))
            if c <= remain:
                new_l[ul] = np.maximum(new_l[ul], UL_LEN); spend(c); log[a] = 1.0
            else:
                log[a] = 0.0; spend(0.0)
        elif a == "A2_ul_events":
            dlr = np.where((d == 1) & (kind == 2))[0]
            c_pad = np.sum(np.maximum(DL_RESP - new_l[dlr], 0))
            cnt = np.bincount(t[dlr].astype(int).clip(0, int(dur) - 1), minlength=int(dur))
            need = np.maximum(ev_target - cnt, 0).astype(int)
            c = c_pad + need.sum() * DL_RESP
            if not ul_slotted:
                ev = np.where((d == -1) & (kind >= 2))[0]
                cnt_u = np.bincount(t[ev].astype(int).clip(0, int(dur) - 1), minlength=int(dur))
                need_u = np.maximum(ev_target - cnt_u, 0).astype(int); c += need_u.sum() * UL_LEN
            frac = 1.0 if c <= remain else max(remain, 0) / max(c, 1)
            if frac >= 1.0:
                new_l[dlr] = np.maximum(new_l[dlr], DL_RESP)
            for sec, n in enumerate(need):
                n = int(round(n * frac))
                if n:
                    extra_t.append(sec + rng.uniform(0, 1, n)); extra_l.append(np.full(n, DL_RESP, float)); extra_d.append(np.full(n, 1))
            if not ul_slotted:
                for sec, n in enumerate(need_u):
                    n = int(round(n * frac))
                    if n:
                        extra_t.append(sec + rng.uniform(0, 1, n)); extra_l.append(np.full(n, UL_LEN, float)); extra_d.append(np.full(n, -1))
            spend(c * frac); log[a] = frac
        elif a == "A3_ul_cadence":
            ul = np.where(d == -1)[0]
            done = False
            for hz in ul_slot_hz:
                if 1.0 / hz > tau + 1e-12:
                    continue
                period = 1.0 / hz
                slots = np.arange(rng.uniform(0, period), dur, period)
                c = len(slots) * UL_LEN - new_l[ul].sum()
                if c <= remain:
                    first = np.searchsorted(slots, t[ul])
                    asg = np.empty(len(ul), int); last = -1
                    for i_, ns in enumerate(first):
                        ns = max(ns, last + 1); asg[i_] = ns; last = ns
                    ok = asg < len(slots)
                    dly = slots[np.minimum(asg, len(slots) - 1)] - t[ul]
                    if np.percentile(dly[ok], 99) > tau:
                        continue
                    delays[ul[ok]] = dly[ok]
                    new_l[ul] = -1.0
                    extra_t.append(slots); extra_l.append(np.full(len(slots), UL_LEN, float)); extra_d.append(np.full(len(slots), -1))
                    spend(c); log[a] = hz; ul_slotted = True; done = True
                    break
            if not done:
                pose_t = t[(d == -1) & (kind == 1)]
                grid = np.arange(rng.uniform(0, 1 / 180), dur, 1 / 180)
                p = np.searchsorted(pose_t, grid).clip(1, len(pose_t) - 1)
                gap = np.minimum(np.abs(pose_t[p] - grid), np.abs(pose_t[p - 1] - grid))
                cov = grid[gap > 0.5 / 180]
                c = len(cov) * UL_LEN
                frac = 1.0 if c <= remain else max(remain, 0) / max(c, 1)
                nk = int(min(len(cov), max(remain, 0) // UL_LEN))
                cov = np.sort(rng.choice(cov, nk, replace=False)) if nk else cov[:0]
                extra_t.append(cov); extra_l.append(np.full(len(cov), UL_LEN, float)); extra_d.append(np.full(len(cov), -1))
                spend(len(cov) * UL_LEN); log[a] = -frac
        elif a == "A4_dl_binning":
            dlv = np.where((d == 1) & (kind == 0))[0]
            ids, inv = np.unique(fid[dlv], return_inverse=True)
            fsize = np.bincount(inv, weights=new_l[dlv])
            chosen = None
            for rho in (2.0, 1.75, 1.5, 1.35, 1.25, 1.15, 1.08):
                c = np.sum(_ladder(fsize, rho) - fsize)
                if c <= remain:
                    chosen = rho; break
            if chosen is None:
                log[a] = 0.0; spend(0.0); continue
            target = _ladder(fsize, chosen)
            first = np.r_[0, np.where(np.diff(inv) != 0)[0] + 1]; lastp = np.r_[first[1:] - 1, len(dlv) - 1]
            for j in range(len(ids)):
                pad = target[j] - fsize[j]
                li = dlv[lastp[j]]
                top = min(MTU - new_l[li], pad); new_l[li] += top; pad -= top
                n = int(np.ceil(pad / MTU))
                if n:
                    gap = 8 * MTU / phy + 2e-5
                    sz = np.full(n, MTU, float); sz[-1] = max(pad - (n - 1) * MTU, HDR)
                    extra_t.append(t[li] + gap * (1 + np.arange(n))); extra_l.append(sz); extra_d.append(np.full(n, 1))
                delays[li] = (target[j] - fsize[j]) * 8 / phy
            binned_sizes = target
            spend(np.sum(target - fsize)); log[a] = chosen
        elif a == "A5_dl_cover":
            vm = (d == 1) & (kind == 0)
            vt, vf = t[vm], fid[vm]
            fs = vt[np.r_[True, np.diff(vf) != 0]]
            _, inv = np.unique(vf, return_inverse=True)
            fsz = np.bincount(inv, weights=np.maximum(new_l[vm], 0))
            if binned_sizes is not None:
                fsz = binned_sizes
            grid = np.arange(rng.uniform(0, 1 / cover_hz), dur, 1 / cover_hz)
            p = np.searchsorted(fs, grid).clip(1, len(fs) - 1)
            gap = np.minimum(np.abs(fs[p] - grid), np.abs(fs[p - 1] - grid))
            cov = grid[gap > 0.25 / cover_hz]
            sizes = rng.choice(fsz, len(cov))
            c = sizes.sum()
            frac = 1.0 if c <= remain else max(remain, 0) / max(c, 1)
            order = rng.permutation(len(cov)); keep = np.zeros(len(cov), bool)
            keep[order[np.cumsum(sizes[order]) <= max(remain, 0)]] = True
            for g_, sz in zip(cov[keep], sizes[keep]):
                n = int(np.ceil(sz / MTU)); arr_ = np.full(n, MTU, float); arr_[-1] = max(sz - (n - 1) * MTU, HDR)
                extra_t.append(g_ + (8 * MTU / phy + 2e-5) * np.arange(n)); extra_l.append(arr_); extra_d.append(np.full(n, 1))
            spend(sizes[keep].sum()); log[a] = frac
        elif a == "A6_dl_floor":
            step = 0.1; nb = int(dur / step)
            m = (d == 1) & (new_l > 0)
            et = np.concatenate([np.asarray(x, float) for x in extra_t]) if extra_t else np.zeros(0)
            el = np.concatenate([np.asarray(x, float) for x in extra_l]) if extra_l else np.zeros(0)
            ed = np.concatenate([np.asarray(x, float) for x in extra_d]) if extra_d else np.zeros(0)
            tt = np.r_[t[m], et[ed == 1]]; ll = np.r_[new_l[m], el[ed == 1]]
            per = np.bincount((tt / step).astype(int).clip(0, nb - 1), weights=ll, minlength=nb)
            lo, hi = 0.0, per.max() * 2 + 1
            for _ in range(40):
                mid = (lo + hi) / 2
                if np.sum(np.floor(np.maximum(mid - per, 0) / MTU) * MTU) > max(remain, 0): hi = mid
                else: lo = mid
            fill = np.floor(np.maximum(lo - per, 0) / MTU).astype(int)
            for j, n in enumerate(fill):
                if n:
                    extra_t.append(j * step + rng.uniform(0, step, n)); extra_l.append(np.full(n, MTU, float)); extra_d.append(np.full(n, 1))
            spend(fill.sum() * MTU); log[a] = lo * 8 / step / 1e6
    et = np.concatenate([np.asarray(x, float) for x in extra_t]) if extra_t else np.zeros(0)
    el = np.concatenate([np.asarray(x, float) for x in extra_l]) if extra_l else np.zeros(0)
    ed = np.concatenate([np.asarray(x, float) for x in extra_d]) if extra_d else np.zeros(0)
    live = new_l > 0
    tt, ll, dd = _pack(np.r_[t[live], et], np.r_[new_l[live], el], np.r_[d[live], ed])
    keep = tt < dur
    overhead = (ll[keep].sum() - orig) / orig
    return tt[keep], ll[keep], dd[keep], overhead, delays, log


def shape_fixed(s, cfg, rng=None, tau=0.004):
    """Apply a FIXED (class-independent) shaping configuration, identical for every session."""
    rng = rng or np.random.default_rng(0)
    t, l, d, fid, kind = s["t"], s["l"], s["d"], s["f"], s["k"]
    dur, phy = s["duration"], s["phy"] * 1e6
    orig = l.sum(); new_l = l.copy(); delays = np.zeros(len(t))
    ex_t, ex_l, ex_d = [], [], []

    def add(tt, ll, dd):
        ex_t.append(np.asarray(tt, float)); ex_l.append(np.asarray(ll, float)); ex_d.append(np.full(len(tt), dd))

    slotted = False
    if cfg.get("a3_hz", 0):
        ul = np.where(d == -1)[0]; period = 1.0 / cfg["a3_hz"]
        slots = np.arange(rng.uniform(0, period), dur, period)
        first = np.searchsorted(slots, t[ul]); asg = np.empty(len(ul), int); last = -1
        for i_, ns in enumerate(first):
            ns = max(ns, last + 1); asg[i_] = ns; last = ns
        ok = asg < len(slots)
        delays[ul[ok]] = slots[asg[ok]] - t[ul[ok]]
        new_l[ul] = -1.0; add(slots, np.full(len(slots), UL_LEN), -1); slotted = True
    if cfg.get("a1") and not slotted:
        ul = (d == -1); new_l[ul] = np.maximum(new_l[ul], UL_LEN)
    if cfg.get("a2", 0) > 0:
        dlr = np.where((d == 1) & (kind == 2))[0]
        new_l[dlr] = np.maximum(new_l[dlr], DL_RESP)
        cnt = np.bincount(t[dlr].astype(int).clip(0, int(dur) - 1), minlength=int(dur))
        for sec, n in enumerate(np.maximum(24 - cnt, 0)):
            n = int(round(n * cfg["a2"]))
            if n: add(sec + rng.uniform(0, 1, n), np.full(n, DL_RESP), 1)
        if not slotted:
            ev = np.where((d == -1) & (kind >= 2))[0]
            cu = np.bincount(t[ev].astype(int).clip(0, int(dur) - 1), minlength=int(dur))
            for sec, n in enumerate(np.maximum(24 - cu, 0)):
                n = int(round(n * cfg["a2"]))
                if n: add(sec + rng.uniform(0, 1, n), np.full(n, UL_LEN), -1)
    vm = np.where((d == 1) & (kind == 0))[0]
    ids, inv = np.unique(fid[vm], return_inverse=True)
    fsize = np.bincount(inv, weights=new_l[vm])
    first_i = np.r_[0, np.where(np.diff(inv) != 0)[0] + 1]; last_i = np.r_[first_i[1:] - 1, len(vm) - 1]
    sizes_obs = fsize
    if cfg.get("rho", 0):
        target = _ladder(fsize, cfg["rho"]); sizes_obs = target
        for j in range(len(ids)):
            pad = target[j] - fsize[j]; li = vm[last_i[j]]
            top = min(MTU - new_l[li], pad); new_l[li] += top; pad -= top
            n = int(np.ceil(pad / MTU))
            if n:
                sz = np.full(n, MTU, float); sz[-1] = max(pad - (n - 1) * MTU, HDR)
                add(t[li] + (8 * MTU / phy + 2e-5) * (1 + np.arange(n)), sz, 1)
            delays[li] = (target[j] - fsize[j]) * 8 / phy
    if cfg.get("a5", 0) > 0:
        fs = t[vm][first_i]
        grid = np.arange(rng.uniform(0, 1 / 120), dur, 1 / 120)
        p = np.searchsorted(fs, grid).clip(1, len(fs) - 1)
        gap = np.minimum(np.abs(fs[p] - grid), np.abs(fs[p - 1] - grid))
        cov = grid[(gap > 0.25 / 120) & (rng.random(len(grid)) < cfg["a5"])]
        for g_, sz in zip(cov, rng.choice(sizes_obs, len(cov))):
            n = int(np.ceil(sz / MTU)); arr_ = np.full(n, MTU, float); arr_[-1] = max(sz - (n - 1) * MTU, HDR)
            add(g_ + (8 * MTU / phy + 2e-5) * np.arange(n), arr_, 1)
    if cfg.get("floor_mbps", 0) > 0:
        step = 0.1; nb = int(dur / step)
        m = (d == 1) & (new_l > 0)
        et = np.concatenate(ex_t) if ex_t else np.zeros(0); el = np.concatenate(ex_l) if ex_l else np.zeros(0)
        ed = np.concatenate(ex_d) if ex_d else np.zeros(0)
        tt = np.r_[t[m], et[ed == 1]]; ll = np.r_[new_l[m], el[ed == 1]]
        per = np.bincount((tt / step).astype(int).clip(0, nb - 1), weights=ll, minlength=nb)
        F = cfg["floor_mbps"] * 1e6 / 8 * step
        for j, n in enumerate(np.floor(np.maximum(F - per, 0) / MTU).astype(int)):
            if n: add(j * step + rng.uniform(0, step, n), np.full(n, MTU), 1)
    live = new_l > 0
    et = np.concatenate(ex_t) if ex_t else np.zeros(0); el = np.concatenate(ex_l) if ex_l else np.zeros(0)
    ed = np.concatenate(ex_d) if ex_d else np.zeros(0)
    tt, ll, dd = _pack(np.r_[t[live], et], np.r_[new_l[live], el], np.r_[d[live], ed])
    keep = tt < dur
    return tt[keep], ll[keep], dd[keep], (ll[keep].sum() - orig) / orig, delays


def calibrate(calib, beta, priority):
    """Choose ONE configuration for budget beta on a calibration set so that the
    MEAN overhead is <= beta (explored in Phase II; not used for reported results)."""
    cfg = dict(a1=False, a2=0.0, a3_hz=0, rho=0, a5=0.0, floor_mbps=0.0)
    mo = lambda c: float(np.mean([shape_fixed(s, c)[3] for s in calib]))
    full = {"A1_ul_size": ("a1", [True]), "A2_ul_events": ("a2", [1.0, 0.5, 0.25]),
            "A3_ul_cadence": ("a3_hz", [500]), "A4_dl_binning": ("rho", [2.0, 1.75, 1.5, 1.35, 1.25, 1.15, 1.08]),
            "A5_dl_cover": ("a5", [1.0, 0.75, 0.5, 0.35, 0.25, 0.15, 0.1, 0.05]),
            "A6_dl_floor": ("floor_mbps", [40, 30, 25, 20, 16, 12, 10, 8, 6, 4, 2])}
    for a in priority:
        k, opts = full[a]; took = False
        for v in opts:
            c = dict(cfg); c[k] = v
            if mo(c) <= beta:
                cfg = c; took = True; break
        if not took:
            break
    return cfg, mo(cfg)
