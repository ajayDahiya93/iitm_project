"""
xrsim.py - Synthetic XR split-rendering Wi-Fi traffic generator (metadata only).
Each session produces a time-ordered list of observable encrypted 802.11 data
frames with (timestamp [s], length [bytes], direction {+1 = DL, -1 = UL}).
No payload is modelled; only what a passive monitor-mode observer sees.
"""
import numpy as np

MTU = 1500          # max observable MPDU payload size (bytes)
HDR = 60            # MAC + CCMP + LLC/IP/UDP overhead added to every packet

PROFILES = {
    "Home/Menu":        dict(fps=72,  kb=9,  cv=0.10, gop=72,  imul=3.0, scene=0.05, pose=72,  inp=0.5, burst=2, audio=False),
    "360-Video":        dict(fps=72,  kb=22, cv=0.25, gop=36,  imul=2.2, scene=0.30, pose=72,  inp=0.1, burst=1, audio=False),
    "Action-Game":      dict(fps=90,  kb=26, cv=0.40, gop=90,  imul=1.8, scene=1.50, pose=180, inp=4.0, burst=3, audio=False),
    "Social-Avatar":    dict(fps=72,  kb=16, cv=0.30, gop=72,  imul=2.0, scene=0.60, pose=72,  inp=0.8, burst=2, audio=True),
    "Virtual-Keyboard": dict(fps=72,  kb=11, cv=0.15, gop=72,  imul=2.5, scene=0.10, pose=72,  inp=6.0, burst=1, audio=False),
    "Productivity":     dict(fps=90,  kb=14, cv=0.20, gop=90,  imul=2.4, scene=0.20, pose=90,  inp=1.5, burst=4, audio=False),
}
CLASSES = list(PROFILES.keys())


def _fragment(nbytes):
    n_full, rem = divmod(int(nbytes), MTU - HDR)
    sizes = [MTU] * n_full
    if rem > 0:
        sizes.append(rem + HDR)
    return sizes


def gen_session(cls, duration=20.0, rng=None):
    rng = rng or np.random.default_rng()
    p = PROFILES[cls]
    scale = rng.uniform(0.75, 1.30)
    phy_mbps = rng.uniform(200, 600)
    jit_ms = rng.uniform(0.1, 0.6)
    fps = p["fps"]
    t_list, l_list, d_list, f_list, k_list = [], [], [], [], []
    n_frames = int(duration * fps)
    frame_t = np.arange(n_frames) / fps + rng.uniform(0, 1 / fps)
    scene_level = 1.0
    phase = rng.integers(0, p["gop"])
    for k in range(n_frames):
        if rng.random() < p["scene"] / fps:
            scene_level = rng.lognormal(0, 0.35)
        base = p["kb"] * 1024 * scale * scene_level
        size = base * max(0.2, rng.normal(1.0, p["cv"]))
        if (k + phase) % p["gop"] == 0:
            size *= p["imul"]
        t = frame_t[k] + abs(rng.normal(0, jit_ms / 1e3))
        for s in _fragment(size):
            t_list.append(t); l_list.append(s); d_list.append(1); f_list.append(k); k_list.append(0)
            t += s * 8 / (phy_mbps * 1e6) + 2e-5
    n_pose = int(duration * p["pose"])
    pose_t = np.arange(n_pose) / p["pose"] + rng.uniform(0, 1 / p["pose"])
    pose_t += np.abs(rng.normal(0, jit_ms / 1e3, n_pose))
    t_list += list(pose_t); l_list += list(rng.integers(118, 134, n_pose)); d_list += [-1] * n_pose; f_list += [-1] * n_pose; k_list += [1] * n_pose
    n_ev = rng.poisson(p["inp"] * duration)
    for et in rng.uniform(0, duration, n_ev):
        for b in range(p["burst"]):
            t_list.append(et + b * 0.004); l_list.append(int(rng.integers(150, 260))); d_list.append(-1); f_list.append(-1); k_list.append(2)
            t_list.append(et + b * 0.004 + 0.003); l_list.append(int(rng.integers(200, 420))); d_list.append(1); f_list.append(-1); k_list.append(2)
    if p["audio"]:
        talk = rng.random(int(duration / 0.02)) < 0.45
        for i, on in enumerate(talk):
            if on:
                t_list.append(i * 0.02 + abs(rng.normal(0, jit_ms / 1e3)))
                l_list.append(int(rng.integers(180, 230))); d_list.append(-1); f_list.append(-1); k_list.append(3)
    t = np.asarray(t_list); l = np.asarray(l_list, dtype=float); d = np.asarray(d_list, dtype=np.int8)
    f = np.asarray(f_list, dtype=np.int32); kd = np.asarray(k_list, dtype=np.int8)
    o = np.argsort(t, kind="stable")
    t, l, d, f, kd = t[o], l[o], d[o], f[o], kd[o]
    keep = (t >= 0) & (t < duration)
    return t[keep], l[keep], d[keep], f[keep], kd[keep], phy_mbps


def gen_dataset(n_sessions=30, duration=20.0, seed=7):
    rng = np.random.default_rng(seed)
    data = []
    for ci, c in enumerate(CLASSES):
        for s in range(n_sessions):
            t, l, d, f, kd, phy = gen_session(c, duration, rng)
            data.append(dict(cls=ci, sid=f"{ci}_{s}", t=t, l=l, d=d, f=f, k=kd, phy=phy, duration=duration))
    return data
