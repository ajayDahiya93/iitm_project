r"""Generate result figures, LaTeX tables and number macros from results/checkpoint.json.
Tables show mean +/- std over the 5 CV folds ("acc_folds"); signed values never
print as -0.0; Fig 6.4 uses a true log x-axis."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xrsim, defences
HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "..", "results", "checkpoint.json")))
REP = os.path.join(HERE, "..", "report") + "/"; FIG = REP + "figs/"
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 10})
C = xrsim.CLASSES; K = len(C)
N_SESS, DUR = 40, 30.0
e1, e4, e4b, e5, G = R["e1"], R["e4"], R["e4b"], R["e5"], R["guard"]
gi = e1["RF"]["group_importance"]

def w(name, s): open(REP + name + ".tex", "w").write(s)
def pc(x): return f"{x*100:.1f}"
def nz(x, fmt):
    s = format(x, fmt)
    return s.replace("-", "") if float(s) == 0 else s
def acc_cell(v, bold=False, sd=True):
    m = f"{v['acc']*100:.1f}"
    if bold: m = f"\\textbf{{{m}}}"
    if sd and "acc_folds" in v:
        m += f"\\,{{\\scriptsize$\\pm${np.std(v['acc_folds'])*100:.1f}}}"
    return m
def best(v, models=("RF", "HGB", "SeqMLP")):
    return max((v[m] for m in models if m in v), key=lambda r: r["acc"])

rows = []
for c in C:
    p = xrsim.PROFILES[c]
    rows.append(f"{c} & {p['fps']} & {p['kb']} & {p['cv']:.2f} & {p['imul']:.1f} & {p['scene']:.2f} & {p['pose']} & {p['inp']:.1f} & {'yes' if p['audio'] else 'no'} & {R['mean_rate_mbps'][c]:.1f}\\\\")
w("tab_profiles", "\\begin{tabular}{@{}lrrrrrrrcr@{}}\n\\toprule\n"
  "Workload & fps & KB/frm & CoV & Key$\\times$ & Scene/s & Pose Hz & Input/s & Voice & Mbit/s\\\\ \\midrule\n"
  + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
  "\\\\[2pt]\\footnotesize KB/frm: mean DL frame size before scaling; CoV: frame-size coefficient of variation; Key$\\times$: key-frame multiplier; Scene/s: scene-change rate; Mbit/s: measured mean offered load.")
w("dataset_summary", f"The resulting dataset has {N_SESS} sessions per workload "
  f"({N_SESS*K} sessions, {N_SESS*K*DUR/60:.0f} minutes of traffic, "
  f"{R['n_packets']/1e6:.1f} million observable frames), giving {R['n_windows']} windows of 2\\,s "
  f"with {R['n_features']} features each.")
w("tab_e1", "\\begin{tabular}{@{}lccc@{}}\n\\toprule\nAttacker & Accuracy (\\%) & Macro-F1 & Macro PR-AUC\\\\ \\midrule\n"
  + "\n".join(f"{m.replace('SeqMLP','Sequence MLP')} & {acc_cell(e1[m])} & {e1[m]['f1']:.3f} & {e1[m]['prauc']:.3f}\\\\" for m in ("RF", "HGB", "SeqMLP"))
  + f"\nChance level & {100/K:.1f} & -- & --\\\\\n\\bottomrule\n\\end{{tabular}}"
  + ("\\\\[2pt]\\footnotesize $\\pm$: standard deviation over the 5 session-grouped folds." if "acc_folds" in e1["RF"] else ""))
w("tab_perclass", "\\begin{tabular}{@{}lccc@{}}\n\\toprule\nWorkload & RF & HGB & Seq.\\ MLP\\\\ \\midrule\n"
  + "\n".join(f"{c} & {e1['RF']['f1_per_class'][i]:.3f} & {e1['HGB']['f1_per_class'][i]:.3f} & {e1['SeqMLP']['f1_per_class'][i]:.3f}\\\\" for i, c in enumerate(C))
  + "\n\\bottomrule\n\\end{tabular}")

def lab(n):
    return (n.replace("BAS-", "\\BAS-G $\\beta$=").replace("RandPad-600", "Random padding")
             .replace("ConstRate-", "Constant rate ").replace("None", "No defence"))
SHOW_E4 = ["None", "RandPad-600", "ConstRate-40", "ConstRate-25", "BAS-0.05", "BAS-0.10", "BAS-0.20", "BAS-0.30"]
lines = []
for n in [x for x in SHOW_E4 if x in e4]:
    v = e4[n]
    extra = " Mb/s" if n.startswith("ConstRate") else ""
    dl = f"{v['dl_p99']:.0f}" if v['dl_p99'] >= 10 else nz(v['dl_p99'], ".2f")
    ul = nz(v['ul_p99'], ".2f")
    if v['ul_p99'] > 4.0: ul += "$^{\\dagger}$"
    b = best(v)
    lines.append(f"{lab(n)}{extra} & {v['overhead']*100:.0f}\\% & {dl} & {ul} & {acc_cell(v['RF'], sd=False)} & {acc_cell(v['HGB'], sd=False)} & {acc_cell(v['SeqMLP'], sd=False)} & {acc_cell(b, True)}\\\\")
w("tab_e4", "\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\n"
  "& & \\multicolumn{2}{c}{Added P99 (ms)} & \\multicolumn{4}{c}{Attacker accuracy (\\%)}\\\\\n"
  "Defence & Ovh. & DL & UL & RF & HGB & Seq & Best\\\\ \\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}"
  "\\\\[2pt]\\footnotesize $^{\\dagger}$Exceeds the $\\tau=4$\\,ms latency budget. Best: mean $\\pm$ standard deviation over the 5 folds.")
lines = []
for n, v in e4b.items():
    code, desc = n.split(" ", 1)
    b = best(v, ("RF", "HGB"))
    lines.append(f"{code} & {desc.replace('rho', '$\\rho$').replace('%', '\\%')} & {v['overhead']*100:.0f}\\% ({v['ov_min']*100:.0f}--{v['ov_max']*100:.0f}) & {nz(v['ul_p99'],'.2f')} & {nz(v['dl_p99'],'.2f')} & {acc_cell(v['RF'], sd=False)} & {acc_cell(v['HGB'], sd=False)} & {acc_cell(b, True)}\\\\")
w("tab_e4b", "\\begin{tabularx}{\\textwidth}{@{}lXrrrrrr@{}}\n\\toprule\n"
  "& Configuration & Overhead (range) & UL P99 & DL P99 & RF & HGB & Best\\\\ \\midrule\n"
  + f"-- & No defence & 0\\% & 0 & 0 & {acc_cell(e4['None']['RF'], sd=False)} & {acc_cell(e4['None']['HGB'], sd=False)} & {acc_cell(best(e4['None'], ('RF','HGB')), True)}\\\\\n"
  + "\n".join(lines) + "\n\\bottomrule\n\\end{tabularx}\\\\[2pt]\\footnotesize Overhead: mean over sessions (min--max over a 1-in-6 session sample). Added P99 delays in ms. Accuracies in \\%; Best: mean $\\pm$ standard deviation over the 5 folds.")
w("tab_e5", "\\begin{tabular}{@{}lcc@{}}\n\\toprule\nDefence & Non-adaptive RF (\\%) & Adaptive RF (\\%)\\\\ \\midrule\n"
  + "\n".join(f"{n.replace('BAS-G ', '\\BAS-G $\\beta$=').replace('C2 UL slotting + event cover', 'C2: UL slotting + event cover')} & {v['non_adaptive']*100:.1f} & {v['adaptive']*100:.1f}\\\\" for n, v in e5.items())
  + "\n\\bottomrule\n\\end{tabular}")
w("tab_guard", "\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\n$\\beta$ & Mean overhead & Worst-session excess & UL P99 (ms) & UL max (ms)\\\\ \\midrule\n"
  + "\n".join(f"{float(b):.2f} & {g['mean_ov']*100:.1f}\\% & "
              + ("0.00" if round(g['max_excess']*100, 2) <= 0 else f"+{g['max_excess']*100:.2f}") + " pp & "
              + f"{g['ul_p99']:.2f} & {g['ul_max']:.2f}\\\\" for b, g in G.items())
  + "\n\\bottomrule\n\\end{tabular}\\\\[2pt]\\footnotesize Worst-session excess: largest overshoot of a single session above $\\beta$; 0.00 means no session exceeded its budget.")
names = {"A1_ul_size": "A1 UL size", "A2_ul_events": "A2 Event cover", "A3_ul_cadence": "A3 UL slotting",
         "A4_dl_binning": "A4 DL binning", "A5_dl_cover": "A5 DL cadence cover", "A6_dl_floor": "A6 DL floor"}
score = {a: sum(max(gi[g], 0) for g in defences.ACTION_GROUPS[a]) / (R["cost"].get(a, 0) + 1e-3) for a in R["priority"] if a != "A6_dl_floor"}
w("tab_priority", "\\begin{tabular}{@{}clccc@{}}\n\\toprule\nRank & Action & Target groups & Full cost $c(a)$ & Score $s(a)$\\\\ \\midrule\n"
  + "\n".join(f"{i+1} & {names[a]} & {', '.join(defences.ACTION_GROUPS[a])} & "
              + ("remainder" if a == "A6_dl_floor" else f"{R['cost'][a]*100:.1f}\\%") + " & "
              + ("--" if a == "A6_dl_floor" else f"{score[a]:.2f}") + "\\\\" for i, a in enumerate(R["priority"]))
  + "\n\\bottomrule\n\\end{tabular}")

cm = np.array(e1["HGB"]["cm"], float); cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(5.8, 4.8))
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(K)); ax.set_xticklabels(C, rotation=35, ha="right"); ax.set_yticks(range(K)); ax.set_yticklabels(C)
for i in range(K):
    for j in range(K):
        ax.text(j, i, nz(cmn[i, j], ".2f"), ha="center", va="center", fontsize=9.5,
                color="white" if cmn[i, j] > 0.5 else "#16243A", weight="bold" if i == j else "normal")
ax.set_xlabel("Predicted"); ax.set_ylabel("True"); fig.colorbar(im, fraction=0.046)
plt.tight_layout(); plt.savefig(FIG + "cm_undefended.pdf"); plt.close()

fig, ax = plt.subplots(figsize=(5.4, 2.8))
g = list(gi); v = [gi[k] * 100 for k in g]; o = np.argsort(v)[::-1]
ax.bar([g[i] for i in o], [v[i] for i in o], color="#2B58E8")
ax.axhline(0, color="#16243A", lw=0.8)
ax.set_ylabel("Accuracy drop (pp)"); ax.set_title("Grouped permutation importance (RF, undefended)", fontsize=10)
for i, k in enumerate(o): ax.text(i, max(v[k], 0) + 0.3, nz(v[k], ".1f"), ha="center", fontsize=8)
plt.tight_layout(); plt.savefig(FIG + "group_importance.pdf"); plt.close()

fig, ax = plt.subplots(figsize=(4.8, 2.8))
ws = sorted(R["e3"], key=float); ax.plot([float(x) for x in ws], [R["e3"][x] * 100 for x in ws], "o-", color="#16243A")
ax.set_xscale("log", base=2); ax.set_xticks([0.5, 1, 2, 4]); ax.set_xticklabels(["0.5", "1", "2", "4"])
ax.set_xlabel("Window length W (s)"); ax.set_ylabel("RF accuracy (%)"); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(FIG + "window_sweep.pdf"); plt.close()

X0 = 0.5
xo = lambda ov: max(ov * 100, X0)
fig, ax = plt.subplots(figsize=(6.8, 4.2))
bas = [n for n in SHOW_E4 if n.startswith("BAS") and n in e4]
ax.plot([xo(e4[n]["overhead"]) for n in bas], [e4[n]["best_acc"] * 100 for n in bas], "o--", color="#7A5B00",
        label="BAS-G (per-session greedy), $\\beta$ sweep")
for n in bas:
    ax.annotate(f"$\\beta$={n.split('-')[1]}", (xo(e4[n]["overhead"]), e4[n]["best_acc"] * 100),
                textcoords="offset points", xytext=(-14, 7) if n == "BAS-0.30" else (5, -11), fontsize=7, color="#7A5B00")
OFF = {"C0": (-16, 6), "C1": (5, 4), "C2": (5, -11), "C3": (5, 4), "C4": (5, 6), "C5": (5, -12), "C6": (5, 4)}
for n, v in e4b.items():
    code = n.split(" ")[0]
    ax.scatter([xo(v["overhead"])], [v["best_acc"] * 100], c="#23B26D", marker="o", s=36, zorder=3)
    ax.annotate(code, (xo(v["overhead"]), v["best_acc"] * 100), textcoords="offset points",
                xytext=OFF.get(code, (5, 4)), fontsize=8, color="#1a7f4d", weight="bold")
ax.scatter([], [], c="#23B26D", marker="o", label="BAS-C (fixed, class-independent) C0–C6")
ax.scatter([X0], [e4["None"]["best_acc"] * 100], c="k", marker="s", label="No defence (0 %, plotted at 0.5 %)", zorder=3)
ax.scatter([xo(e4["RandPad-600"]["overhead"])], [e4["RandPad-600"]["best_acc"] * 100], c="#F4B740", marker="^", s=60, label="Random padding", zorder=3)
for n, mk in (("ConstRate-25", "D"), ("ConstRate-40", "v")):
    ax.scatter([xo(e4[n]["overhead"])], [e4[n]["best_acc"] * 100], c="#D94452", marker=mk, s=50, zorder=3,
               label=f"Constant rate {n.split('-')[1]} Mb/s (DL P99 +{e4[n]['dl_p99']:.0f} ms)")
ax.axhline(100 / K, ls="--", c="grey", lw=1); ax.text(40, 100 / K + 1.5, "chance", color="grey", fontsize=8)
ax.set_xscale("log"); ax.set_xlim(0.4, 500)
ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50, 100, 200, 400]); ax.set_xticklabels(["0", "1", "2", "5", "10", "20", "50", "100", "200", "400"])
ax.set_xlabel("Mean byte overhead (%, log scale)"); ax.set_ylabel("Best attacker accuracy (%)")
ax.set_ylim(0, 105); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=7, loc="lower left")
plt.tight_layout(); plt.savefig(FIG + "tradeoff.pdf"); plt.close()

def best_f1(v):
    return v["RF"]["f1pc"] if v["RF"]["acc"] >= v["HGB"]["acc"] else v["HGB"]["f1pc"]
c2 = [k for k in e4b if k.startswith("C2")][0]; c6 = [k for k in e4b if k.startswith("C6")][0]
fig, ax = plt.subplots(figsize=(6.4, 3.3)); x = np.arange(K); wd = 0.26
ax.bar(x - wd, e4["None"]["f1_per_class_best"], wd, label="No defence", color="#16243A")
ax.bar(x, best_f1(e4b[c2]), wd, label="C2 (UL slotting + event cover)", color="#23B26D")
ax.bar(x + wd, best_f1(e4b[c6]), wd, label="C6 (all actions, max)", color="#F4B740")
ax.set_xticks(x); ax.set_xticklabels(C, rotation=20, ha="right", fontsize=8); ax.set_ylabel("F1 (best attacker)"); ax.set_ylim(0, 1.05)
ax.legend(fontsize=7.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False); ax.grid(axis="y", alpha=.3)
plt.tight_layout(); plt.savefig(FIG + "perclass_defence.pdf"); plt.close()

M = {}
M["accRF"] = pc(e1["RF"]["acc"]); M["accHGB"] = pc(e1["HGB"]["acc"]); M["accSeq"] = pc(e1["SeqMLP"]["acc"])
M["fOneHGB"] = f"{e1['HGB']['f1']:.3f}"; M["prHGB"] = f"{e1['HGB']['prauc']:.3f}"; M["chance"] = f"{100/K:.1f}"
for k, v in R["e3"].items(): M["winAcc" + {"0.5": "Half", "1.0": "One", "2.0": "Two", "4.0": "Four"}[k]] = pc(v)
gs = sorted(gi.items(), key=lambda kv: -kv[1])
for i, (k, v) in enumerate(gs): M[f"giName{'ABCDE'[i]}"] = k; M[f"giVal{'ABCDE'[i]}"] = nz(v * 100, ".1f")
tr = str.maketrans("0123456789", "ZOTHFVSEGN")
for n, v in e4.items():
    k = n.replace("-", "").replace(".", "").translate(tr)
    M["acc" + k] = pc(v["best_acc"]); M["ov" + k] = f"{v['overhead']*100:.0f}"
    M["dlP" + k] = f"{v['dl_p99']:.0f}" if v["dl_p99"] >= 10 else nz(v['dl_p99'], ".2f"); M["ulP" + k] = nz(v['ul_p99'], ".2f")
for n, v in e4b.items():
    k = n.split(" ")[0].translate(tr)
    M["acc" + k] = pc(v["best_acc"]); M["ov" + k] = f"{v['overhead']*100:.0f}"; M["ulP" + k] = nz(v['ul_p99'], ".2f")
    M["dlP" + k] = nz(v['dl_p99'], ".2f"); M["ovMin" + k] = f"{v['ov_min']*100:.0f}"; M["ovMax" + k] = f"{v['ov_max']*100:.0f}"
for n, v in e5.items():
    k = "Ctwo" if n.startswith("C2") else "Greedy"
    M["nad" + k] = pc(v["non_adaptive"]); M["ad" + k] = pc(v["adaptive"])
M["maxExcess"] = f"{max(max(g['max_excess'], 0) for g in G.values())*100:.2f}"
M["guardULmax"] = f"{max(g['ul_p99'] for g in G.values()):.2f}"
M["ulPConstRate"] = f"{max(e4[n]['ul_p99'] for n in ('ConstRate-40', 'ConstRate-25')):.2f}"
M["nFeat"] = str(R["n_features"])
w("macros", "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()))
print("assets ok", len(M))
