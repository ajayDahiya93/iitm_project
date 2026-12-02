"""run_final.py - E4b (class-independent action ladder), E5 (adaptive vs non-adaptive
attacker) and budget-guard verification. Resumable via results/checkpoint.json."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xrsim, defences
from run_experiments import build, cv_eval, models, OUT, SEED, N_SESS, DUR
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score

LADDER = {
    "C0 UL slotting only":            dict(a3_hz=500),
    "C1 UL size + event cover":       dict(a1=True, a2=1.0),
    "C2 UL slotting + event cover":   dict(a1=True, a2=1.0, a3_hz=500),
    "C3 C2 + DL binning (rho=1.35)":  dict(a1=True, a2=1.0, a3_hz=500, rho=1.35),
    "C4 C2 + DL binning (rho=2) + cadence cover 50%": dict(a1=True, a2=1.0, a3_hz=500, rho=2.0, a5=0.5),
    "C5 C2 + DL rate floor 20 Mb/s":  dict(a1=True, a2=1.0, a3_hz=500, floor_mbps=20),
    "C6 all actions at maximum":      dict(a1=True, a2=1.0, a3_hz=500, rho=2.0, a5=1.0, floor_mbps=30),
}


def main():
    CK = os.path.join(OUT, "checkpoint.json")
    ck = json.load(open(CK))
    save = lambda: json.dump(ck, open(CK, "w"), indent=1)
    data = xrsim.gen_dataset(N_SESS, DUR, seed=SEED)
    PR = ck["priority"]
    e4b = ck.setdefault("e4b", {})
    for name, cfg in LADDER.items():
        if name in e4b: continue
        D = build(data, lambda s, c=cfg: defences.shape_fixed(s, c))
        ovs = [defences.shape_fixed(s, cfg)[3] for s in data[::6]]
        r = cv_eval(D, which=("RF", "HGB"))
        e4b[name] = dict(cfg=cfg, overhead=D["overhead"], ov_min=float(min(ovs)), ov_max=float(max(ovs)),
                         dl_p99=D["dl_p99"], ul_p99=D["ul_p99"],
                         **{m: dict(acc=v["acc"], f1=v["f1"], prauc=v["prauc"], f1pc=v["f1_per_class"],
                                    acc_folds=v["acc_folds"]) for m, v in r.items()},
                         best_acc=max(v["acc"] for v in r.values()))
        save(); print("E4b", name, round(e4b[name]["best_acc"], 4), flush=True)
    e5 = ck.setdefault("e5", {})
    D0 = build(data)
    cases = {"C2 UL slotting + event cover": lambda s: defences.shape_fixed(s, LADDER["C2 UL slotting + event cover"]),
             "BAS-G 0.30": lambda s: defences.budget_aware(s, 0.30, PR)}
    for name, fn in cases.items():
        if name in e5: continue
        D = build(data, fn); accs = []
        for tr, te in GroupKFold(5).split(D0["X"], D0["y"], D0["g"]):
            m = models()["RF"](); m.fit(D0["X"].values[tr], D0["y"][tr])
            Xd = D["X"].reindex(columns=D0["X"].columns, fill_value=0).values
            accs.append(accuracy_score(D["y"][te], m.predict(Xd[te])))
        e5[name] = dict(non_adaptive=float(np.mean(accs)), adaptive=cv_eval(D, which=("RF",))["RF"]["acc"]); save()
    if "guard" not in ck:
        g = {}
        for b in (0.05, 0.10, 0.20, 0.30):
            ov, ul = [], []
            for s in data:
                r = defences.budget_aware(s, b, PR); ov.append(r[3]); ul.append(r[4][s["d"] == -1])
            g[str(b)] = dict(max_excess=float(max(o - b for o in ov)), mean_ov=float(np.mean(ov)),
                             ul_p99=float(np.percentile(np.concatenate(ul), 99) * 1e3), ul_max=float(np.concatenate(ul).max() * 1e3))
        ck["guard"] = g; save()
    print("FINAL DONE", flush=True)


if __name__ == "__main__":
    main()
