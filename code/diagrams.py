"""diagrams.py - schematic figures for the report (no experiment data needed)."""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
OUT = os.environ.get("FIG_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "report", "figs")) + "/"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 10, "mathtext.fontset": "cm"})
NAVY="#16243A"; BLUE="#2B58E8"; GREEN="#23B26D"; RED="#D94452"; AMBER="#F4B740"; GREY="#5C6B82"
def box(ax,x,y,w,h,txt,fc="#FFFFFF",ec=NAVY,fs=9,bold=False,tc=NAVY):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.08",fc=fc,ec=ec,lw=1.3))
    ax.text(x+w/2,y+h/2,txt,ha="center",va="center",fontsize=fs,color=tc,weight="bold" if bold else "normal")
def arr(ax,x1,y1,x2,y2,c=NAVY,ls="-",lw=1.4):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=12,color=c,lw=lw,linestyle=ls))
def seg(ax,xs,ys,c,ls="--",lw=1.2):
    ax.plot(xs,ys,color=c,ls=ls,lw=lw,solid_capstyle="butt")

fig,ax=plt.subplots(figsize=(8,3.2)); ax.set_xlim(0,10); ax.set_ylim(0,4); ax.axis("off")
box(ax,0.2,1.6,2.2,1.2,"Companion phone / puck\n(renders XR frames)",fc="#EAF0FD")
box(ax,7.6,1.6,2.2,1.2,"XR smart glasses\n(display, pose, input)",fc="#EAF0FD")
arr(ax,2.45,2.45,7.55,2.45,BLUE,lw=2); ax.text(5,2.6,"DL: encoded video frames (60–120 fps)",ha="center",color=BLUE,fontsize=8.5)
arr(ax,7.55,1.95,2.45,1.95,GREEN,lw=2); ax.text(5,1.68,"UL: pose, controller / keystroke, voice",ha="center",color=GREEN,fontsize=8.5)
ax.text(5,3.3,"WPA3-protected 802.11 link: payload confidential",ha="center",fontsize=9,weight="bold",color=NAVY)
box(ax,3.6,0.1,2.8,1.0,"Passive monitor-mode observer\nsees only: time, length, direction",fc="#FDECEE",ec=RED,tc=RED)
arr(ax,5,1.15,5,1.6,RED,ls="--")
ax.text(8.7,0.55,"Infers: app, activity,\ninteraction (privacy leak)",ha="center",fontsize=8.5,color=RED)
arr(ax,6.45,0.6,7.6,0.6,RED)
plt.tight_layout(); plt.savefig(OUT+"threat_model.pdf"); plt.close()

fig,ax=plt.subplots(figsize=(9,4.6)); ax.set_xlim(0,12); ax.set_ylim(0,6.6); ax.axis("off")
ax.add_patch(FancyBboxPatch((0.1,3.9),11.8,2.5,boxstyle="round,pad=0.02",fc="#F3F6FC",ec=BLUE,lw=1,ls="--"))
ax.text(0.3,6.12,"Phase A — Attack: quantify leakage",color=BLUE,weight="bold")
xs=[0.4,3.2,6.0,8.8]
A=["Trace source\nsynthetic / public /\nself-capture","Windowing and\nfeature extraction\n(5 groups, 65 feats)",
   "Attacker models\nRF / HGB / Seq-MLP\n(LSTM, Transformer: Ph. III)","Leakage report\nacc, macro-F1, PR-AUC\n+ group attribution"]
for x,t in zip(xs,A): box(ax,x,4.2,2.4,1.6,t,fs=8.5)
for i in range(3): arr(ax,xs[i]+2.45,5.0,xs[i+1]-0.05,5.0)
ax.add_patch(FancyBboxPatch((0.1,0.2),11.8,2.7,boxstyle="round,pad=0.02",fc="#F1FBF5",ec=GREEN,lw=1,ls="--"))
ax.text(0.3,2.62,"Phase B — Defence: budget-aware shaping",color=GREEN,weight="bold")
box(ax,0.4,0.5,2.4,1.6,"Leakage-per-cost\naction ranking\n$s(a)$",fs=8.5)
box(ax,3.2,0.5,2.4,1.6,"Greedy allocator\nA1–A6 actions\n(full / degraded / skip)",fs=8.5,fc="#E7F7EE",ec=GREEN)
box(ax,6.0,0.5,2.4,1.6,"Budget guard\noverhead $\\leq \\beta$\nadded P99 $\\leq \\tau$",fs=8.5,fc="#FFF6E0",ec=AMBER)
box(ax,8.8,0.5,2.4,1.6,"Re-train attacker on\nshaped traces\n(adaptive evaluation)",fs=8.5)
for i in range(3): arr(ax,xs[i]+2.45,1.3,xs[i+1]-0.05,1.3)
yg=3.4
seg(ax,[9.6,9.6],[4.15,yg],GREY); seg(ax,[9.6,1.6],[yg,yg],GREY); arr(ax,1.6,yg,1.6,2.15,GREY,ls="--")
ax.text(5.6,yg+0.1,"group importance drives action priority",fontsize=8.5,color=GREY,ha="center",va="bottom",style="italic")
arr(ax,10.9,2.15,10.9,4.15,RED,ls="--")
ax.text(11.0,3.15,"shaped\ntraces",fontsize=8,color=RED,ha="left",va="center",style="italic")
plt.tight_layout(); plt.savefig(OUT+"architecture.pdf"); plt.close()

fig,ax=plt.subplots(figsize=(6.8,7.6)); ax.set_xlim(0,9.4); ax.set_ylim(0,12); ax.axis("off")
steps=["Data acquisition: synthetic XR generator\n(+ public VR traces, optional self-capture)",
       "Windowing (W = 2 s) and metadata\nfeature extraction — no payload",
       "Train attackers (session-grouped 5-fold CV)\nRF → HGB → Seq-MLP",
       "Evaluate leakage: accuracy, macro-F1,\nPR-AUC, per-class F1, group importance"]
ys=[10.6,8.9,7.2,5.5]
for y,s in zip(ys,steps): box(ax,0.8,y,6,1.2,s,fs=10)
for i in range(3): arr(ax,3.8,ys[i]-0.02,3.8,ys[i+1]+1.22)
ax.add_patch(plt.Polygon([[3.8,4.9],[5.4,4.25],[3.8,3.6],[2.2,4.25]],fc="#FFF6E0",ec=AMBER,lw=1.3))
ax.text(3.8,4.25,"Leakage\nsignificant?",ha="center",va="center",fontsize=9.5)
arr(ax,3.8,5.48,3.8,4.92)
box(ax,0.8,1.9,6,1.2,"Budget-aware shaping ($\\beta$, $\\tau$) +\nre-train attacker on shaped traffic",fs=10,fc="#E7F7EE",ec=GREEN)
arr(ax,3.8,3.58,3.8,3.12); ax.text(3.95,3.3,"yes",fontsize=9.5)
box(ax,0.8,0.2,6,1.2,"Privacy vs. overhead / latency trade-off,\nablations, Phase III planning",fs=10)
arr(ax,3.8,1.88,3.8,1.42)
seg(ax,[5.42,8.0],[4.25,4.25],GREY); seg(ax,[8.0,8.0],[4.25,7.8],GREY); arr(ax,8.0,7.8,6.85,7.8,GREY,ls="--")
ax.text(8.1,6.0,"no: refine\nfeatures /\nattack",fontsize=9.5,color=GREY,va="center")
plt.tight_layout(); plt.savefig(OUT+"methodology.pdf"); plt.close()

fig,ax=plt.subplots(figsize=(9,2.8)); ax.set_xlim(0,12); ax.set_ylim(0,3); ax.axis("off")
st=[("Observe\nmetadata window",NAVY,"#FFFFFF"),("Rank actions\nleak / cost",BLUE,"#EAF0FD"),("Estimate cost\nof next action",NAVY,"#FFFFFF"),
    ("Guard: fits\n$\\beta$ and $\\tau$?",AMBER,"#FFF6E0"),("Apply full /\ndegraded / skip",GREEN,"#E7F7EE"),("Account cost,\nnext action",NAVY,"#FFFFFF")]
for i,(t,ec,fc) in enumerate(st):
    box(ax,0.15+i*1.98,1.2,1.75,1.2,t,fs=8.5,ec=ec,fc=fc)
    if i<5: arr(ax,0.15+i*1.98+1.78,1.8,0.15+(i+1)*1.98-0.03,1.8)
xa=0.15+5*1.98+0.87; xb=0.15+2*1.98+0.87
seg(ax,[xa,xa],[1.18,0.6],GREY); seg(ax,[xa,xb],[0.6,0.6],GREY); arr(ax,xb,0.6,xb,1.18,GREY,ls="--")
ax.text((xa+xb)/2,0.38,"loop over actions in priority order until the budget is spent",fontsize=8,color=GREY,ha="center",style="italic")
plt.tight_layout(); plt.savefig(OUT+"decision_loop.pdf"); plt.close()
print("ok")
