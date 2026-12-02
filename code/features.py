"""
features.py - Window construction and metadata feature extraction.
Only (timestamp, length, direction) are used. Features are organised into
five interpretable groups so that leakage can be attributed per group.
"""
import numpy as np

WIN = 2.0
BURST_GAP = 1.0e-3
SEQ_BIN = 0.005
LEN_EDGES = np.array([0, 150, 300, 600, 900, 1200, 1450, 1501])


def _q(x, qs):
    return np.quantile(x, qs) if len(x) else np.zeros(len(qs))


def _dir_feats(t, l, prefix, win):
    f = {}
    n = len(t)
    f[f"vol_{prefix}_pkts"] = n / win
    f[f"vol_{prefix}_bytes"] = l.sum() / win
    if n:
        f[f"size_{prefix}_mean"] = l.mean(); f[f"size_{prefix}_std"] = l.std()
        for q, v in zip((10, 50, 90), _q(l, [.1, .5, .9])):
            f[f"size_{prefix}_q{q}"] = v
        f[f"size_{prefix}_fracmtu"] = np.mean(l >= 1450)
        h, _ = np.histogram(l, LEN_EDGES)
        for i, v in enumerate(h / max(n, 1)):
            f[f"size_{prefix}_h{i}"] = v
    else:
        for k in ["mean", "std", "q10", "q50", "q90", "fracmtu"] + [f"h{i}" for i in range(len(LEN_EDGES) - 1)]:
            f[f"size_{prefix}_{k}"] = 0.0
    iat = np.diff(t) if n > 1 else np.zeros(1)
    f[f"time_{prefix}_iat_mean"] = iat.mean(); f[f"time_{prefix}_iat_std"] = iat.std()
    f[f"time_{prefix}_iat_cv"] = iat.std() / (iat.mean() + 1e-9)
    for q, v in zip((50, 90, 99), _q(iat, [.5, .9, .99])):
        f[f"time_{prefix}_iat_q{q}"] = v
    if n > 1:
        cut = np.where(iat > BURST_GAP)[0]
        starts = np.r_[0, cut + 1]; ends = np.r_[cut, n - 1]
        bbytes = np.add.reduceat(l, starts)
        bdur = t[ends] - t[starts]
        bstart_t = t[starts]
        f[f"burst_{prefix}_rate"] = len(starts) / win
        f[f"burst_{prefix}_bytes_mean"] = bbytes.mean(); f[f"burst_{prefix}_bytes_std"] = bbytes.std()
        f[f"burst_{prefix}_bytes_max"] = bbytes.max()
        f[f"burst_{prefix}_dur_mean"] = bdur.mean()
        bi = np.diff(bstart_t) if len(bstart_t) > 1 else np.zeros(1)
        f[f"burst_{prefix}_ibi_med"] = np.median(bi); f[f"burst_{prefix}_ibi_cv"] = bi.std() / (bi.mean() + 1e-9)
        nb = int(win / 0.001)
        ser = np.bincount(((t - t.min()) / 0.001).astype(int).clip(0, nb - 1), weights=l, minlength=nb)
        ser = ser - ser.mean()
        ac = np.fft.irfft(np.abs(np.fft.rfft(ser, 2 * nb)) ** 2)[:60]
        lag = np.argmax(ac[4:60]) + 4
        f[f"time_{prefix}_period_ms"] = lag
        f[f"time_{prefix}_period_strength"] = ac[lag] / (ac[0] + 1e-9)
    else:
        for k in ["rate", "bytes_mean", "bytes_std", "bytes_max", "dur_mean", "ibi_med", "ibi_cv"]:
            f[f"burst_{prefix}_{k}"] = 0.0
        f[f"time_{prefix}_period_ms"] = 0.0; f[f"time_{prefix}_period_strength"] = 0.0
    return f


def window_features(t, l, d, win=WIN):
    dl = d == 1; ul = ~dl
    f = {}
    f.update(_dir_feats(t[dl], l[dl], "dl", win))
    f.update(_dir_feats(t[ul], l[ul], "ul", win))
    f["dir_ul_dl_pkts"] = ul.sum() / (dl.sum() + 1)
    f["dir_ul_dl_bytes"] = l[ul].sum() / (l[dl].sum() + 1)
    f["dir_change_rate"] = np.sum(np.diff(d) != 0) / win
    ul_idx = np.where(ul & (l > 140))[0]
    dl_t = t[dl]
    if len(ul_idx) and len(dl_t):
        pos = np.searchsorted(dl_t, t[ul_idx]).clip(0, len(dl_t) - 1)
        lag = dl_t[pos] - t[ul_idx]
        f["dir_req_resp_lag"] = np.median(lag[lag >= 0]) if np.any(lag >= 0) else 0.0
    else:
        f["dir_req_resp_lag"] = 0.0
    f["dir_ul_large_rate"] = len(ul_idx) / win
    return f


def window_sequence(t, l, d, t0, win=WIN, binw=SEQ_BIN):
    nb = int(round(win / binw))
    idx = ((t - t0) / binw).astype(int).clip(0, nb - 1)
    dl = d == 1
    s_dl = np.bincount(idx[dl], weights=l[dl], minlength=nb)
    s_ul = np.bincount(idx[~dl], weights=l[~dl], minlength=nb)
    return np.log1p(np.r_[s_dl, s_ul])


def session_windows(sess, t, l, d, win=WIN):
    dur = sess["duration"]
    out = []
    for w0 in np.arange(0, dur - win + 1e-9, win):
        m = (t >= w0) & (t < w0 + win)
        if m.sum() < 10:
            continue
        out.append((window_features(t[m], l[m], d[m], win), window_sequence(t[m], l[m], d[m], w0, win)))
    return out


GROUPS = {"Volume": "vol_", "Size": "size_", "Timing": "time_", "Burst": "burst_", "Direction": "dir_"}
