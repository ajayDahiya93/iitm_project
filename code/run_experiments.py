"""
run_experiments.py - Phase 1-2 experiments E1-E5 (see report Chapter 6).
cv_eval stores the per-fold accuracy ("acc_folds") of every model so that the
report tables can show mean +/- std over the 5 session-grouped folds.
"""
import json, os, sys, time
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, average_precision_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xrsim, features, defences

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"); os.makedirs(OUT, exist_ok=True)
SEED = 2026
N_SESS, DUR = 40, 30.0
K = len(xrsim.CLASSES)


def build(data, shaper=None, win=features.WIN):
    rows, seqs, y, g, ov, dl_delay, ul_delay = [], [], [], [], [], [], []
    for s in data:
        if shaper is None:
            t, l, d = s["t"], s["l"], s["d"]; o = 0.0; dly = np.zeros(len(t))
        else:
            r = shaper(s); t, l, d, o, dly = r[:5]
        ov.append(o); dl_delay.append(dly[s["d"] == 1]); ul_delay.append(dly[s["d"] == -1])
        for fd, sq in features.session_windows(s, t, l, d, win):
            rows.append(fd); seqs.append(sq); y.append(s["cls"]); g.append(s["sid"])
    X = pd.DataFrame(rows).fillna(0.0)
    return dict(X=X, S=np.asarray(seqs, np.float32), y=np.asarray(y), g=np.asarray(g),
                overhead=float(np.mean(ov)),
                dl_p50=float(np.percentile(np.concatenate(dl_delay), 50) * 1e3),
                dl_p99=float(np.percentile(np.concatenate(dl_delay), 99) * 1e3),
                ul_p99=float(np.percentile(np.concatenate(ul_delay), 99) * 1e3))


def models():
    return {
        "RF": lambda: RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED, class_weight="balanced"),
        "HGB": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=SEED),
        "SeqMLP": lambda: make_pipeline(StandardScaler(), MLPClassifier((256, 64), alpha=1e-3, max_iter=300,
                                                                         early_stopping=True, random_state=SEED)),
    }


def cv_eval(D, which=("RF", "HGB", "SeqMLP"), folds=5, return_pred=False, group_perm=False):
    res = {}
    gkf = GroupKFold(n_splits=folds)
    for name in which:
        mk = models()[name]
        Xall = D["S"] if name == "SeqMLP" else D["X"].values
        yp = np.zeros_like(D["y"]); proba = np.zeros((len(D["y"]), K))
        imp = {gname: [] for gname in features.GROUPS}
        fold_acc = []
        for tr, te in gkf.split(Xall, D["y"], D["g"]):
            m = mk(); m.fit(Xall[tr], D["y"][tr])
            yp[te] = m.predict(Xall[te]); proba[te] = m.predict_proba(Xall[te])
            fold_acc.append(float(accuracy_score(D["y"][te], yp[te])))
            if group_perm and name == "RF":
                base = accuracy_score(D["y"][te], yp[te])
                rng = np.random.default_rng(SEED)
                cols = D["X"].columns
                for gname, pre in features.GROUPS.items():
                    idx = [i for i, c in enumerate(cols) if c.startswith(pre)]
                    drops = []
                    for _ in range(5):
                        Xp = Xall[te].copy()
                        Xp[:, idx] = Xp[rng.permutation(len(te))][:, idx]
                        drops.append(base - accuracy_score(D["y"][te], m.predict(Xp)))
                    imp[gname].append(np.mean(drops))
        yb = label_binarize(D["y"], classes=range(K))
        r = dict(acc=accuracy_score(D["y"], yp), f1=f1_score(D["y"], yp, average="macro"),
                 prauc=average_precision_score(yb, proba, average="macro"),
                 f1_per_class=f1_score(D["y"], yp, average=None).tolist(), acc_folds=fold_acc)
        if return_pred:
            r["cm"] = confusion_matrix(D["y"], yp).tolist()
        if group_perm and name == "RF":
            r["group_importance"] = {k: float(np.mean(v)) for k, v in imp.items()}
        res[name] = r
    return res


CK = os.path.join(OUT, "checkpoint.json")
def ck_load():
    return json.load(open(CK)) if os.path.exists(CK) else {}
def ck_save(c):
    json.dump(c, open(CK, "w"), indent=1)


def main():
    t0 = time.time(); ck = ck_load()
    data = xrsim.gen_dataset(N_SESS, DUR, seed=SEED)
    D0 = build(data)
    ck["n_windows"] = int(len(D0["y"])); ck["n_features"] = int(D0["X"].shape[1])
    ck["n_packets"] = int(sum(len(s["t"]) for s in data))
    ck["mean_rate_mbps"] = {c: float(np.mean([s["l"].sum() * 8 / DUR / 1e6 for s in data if s["cls"] == i]))
                            for i, c in enumerate(xrsim.CLASSES)}
    if "e1" not in ck:
        ck["e1"] = cv_eval(D0, return_pred=True, group_perm=True); ck_save(ck)
    e3 = ck.setdefault("e3", {})
    for w in (0.5, 1.0, 2.0, 4.0):
        if str(w) in e3: continue
        e3[str(w)] = cv_eval(build(data, win=w), which=("RF",))["RF"]["acc"]; ck_save(ck)
    gi = ck["e1"]["RF"]["group_importance"]
    probe = [defences.budget_aware(s, beta=10.0)[5] for s in data[::4]]
    cost = {a: float(np.mean([p[a + "_cost"] for p in probe])) for a in defences.ACTION_GROUPS}
    score = {a: sum(max(gi[g], 0) for g in gs) / (cost[a] + 1e-3) for a, gs in defences.ACTION_GROUPS.items()}
    ck["priority"] = sorted(score, key=score.get, reverse=True); ck["cost"] = cost; ck_save(ck)
    PR = ck["priority"]
    cfgs = {"None": None, "RandPad-600": lambda s: defences.random_padding(s, 600),
            "ConstRate-40": lambda s: defences.constant_rate(s, 40.0), "ConstRate-25": lambda s: defences.constant_rate(s, 25.0)}
    for b in (0.05, 0.10, 0.20, 0.30):
        cfgs[f"BAS-{b:.2f}"] = (lambda bb: (lambda s: defences.budget_aware(s, bb, PR)))(b)
    e4 = ck.setdefault("e4", {})
    for name, fn in cfgs.items():
        if name in e4: continue
        D = D0 if fn is None else build(data, fn)
        r = ck["e1"] if fn is None else cv_eval(D)
        e4[name] = dict(overhead=D["overhead"], dl_p50=D["dl_p50"], dl_p99=D["dl_p99"], ul_p99=D["ul_p99"],
                        **{m: dict(acc=v["acc"], f1=v["f1"], prauc=v["prauc"], acc_folds=v["acc_folds"]) for m, v in r.items()},
                        best_acc=max(v["acc"] for v in r.values()),
                        f1_per_class_best=max(r.values(), key=lambda v: v["acc"])["f1_per_class"])
        ck_save(ck); print("E4", name, round(e4[name]["best_acc"], 4), flush=True)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
