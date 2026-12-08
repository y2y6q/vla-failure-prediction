"""Figures for the final report. Reads only committed result files under outputs/."""
import csv, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "report", "figures")
BLUE, ORANGE, AQUA, VIOLET, GRAY, INK = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#8a8a8a", "#222222"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})
p = lambda *a: os.path.join(ROOT, "outputs", *a)


def fig_auroc():
    """Stored AUROC values (metrics_by_run.csv, all 200 episodes). Not recomputed from step_scores.csv.gz: its
    four-decimal rounding ties saturated Transformer scores and shifts that AUROC by about 0.01."""
    steps = [20, 40, 60, 80, 100, 120, 150]
    val = {}
    for d in ("exp1_predictors_v2_tf", "exp1_evta0"):
        for r in csv.DictReader(open(p(d, "metrics_by_run.csv"), encoding="utf8")):
            if r.get("threshold", "CV") == "CV" and r["run"].startswith("all"):
                val.setdefault(r["method"], [float(r[f"auroc@{t}"]) for t in steps])
    fig, ax = plt.subplots(figsize=(3.35, 2.25))
    ax.axvspan(20, 80, color="#efefef", lw=0)
    ax.text(50, 0.985, "early window", ha="center", va="top", fontsize=7.5, color="#555555")
    for m, lab, col, ls, mk in [("time", "Elapsed time", GRAY, "--", "s"), ("evtarm", "eVTA0-4B", VIOLET, "-.", "v"), ("mlp", "CNN+MLP", BLUE, "-", "o"),
                                ("gru", "CNN+GRU", ORANGE, "-", "D"), ("tf", "CNN+Transformer", AQUA, "-", "^")]:
        ax.plot(steps, val[m], ls, marker=mk, ms=3.5, color=col, lw=1.4, label=lab)
        print(f"{m:6s}", val[m], "early mean %.3f" % np.mean(val[m][:4]))
    ax.set(xlabel="Execution step $t$", ylabel="AUROC (running max. risk)", xlim=(15, 155), ylim=(0.42, 1.0))
    ax.grid(axis="y", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(-0.01, 0.95), handlelength=2.4, labelspacing=0.15)
    fig.tight_layout(pad=0.3); fig.savefig(os.path.join(OUT, "auroc.pdf")); plt.close(fig)


def fig_closed_loop():
    # group: successes /150, 95% Wilson, calls all / success / failure (outputs/exp2_multiseed/report.md)
    G = {"Default": (44.7, 36.9, 52.7, 4.33, 2.25, 6.00), "A": (76.7, 69.3, 82.7, 28.29, 19.86, 56.00), "B": (77.3, 70.0, 83.3, 14.11, 10.04, 28.00),
         "C": (74.0, 66.4, 80.4, 7.55, 5.28, 14.00), "D": (74.0, 66.4, 80.4, 17.02, 8.20, 42.13)}
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 1.8), gridspec_kw={"width_ratios": [1.05, 1.1, 1.1]})
    for k, (s, lo, hi, c, _, _) in G.items():
        col = VIOLET if k == "D" else BLUE
        ax[0].errorbar(c, s, yerr=[[s - lo], [hi - s]], fmt="D" if k == "D" else "o", color=col, ms=5, lw=1, capsize=2)
        ax[0].annotate({"D": "D (risk)"}.get(k, k), (c, s), xytext={"B": (-9, 4), "D": (5, -10)}.get(k, (5, 4)), textcoords="offset points", fontsize=7.5, color=INK)
    ax[0].set(xlabel="VLA calls per episode", ylabel="Success rate (%)", xlim=(0, 33), ylim=(30, 92), title="(a) Success vs. compute")
    x = np.arange(5)
    ax[1].bar(x - 0.2, [G[k][4] for k in G], 0.37, color=BLUE, label="successful episodes")
    ax[1].bar(x + 0.2, [G[k][5] for k in G], 0.37, color=ORANGE, label="failed episodes")
    ax[1].set_xticks(x); ax[1].set_xticklabels(list(G)); ax[1].set(ylabel="VLA calls per episode", ylim=(0, 78), title="(b) Where the calls go")
    for i, k in enumerate(G):
        ax[1].text(i - 0.2, G[k][4] + 1, f"{G[k][4]:.0f}", ha="center", fontsize=6.5); ax[1].text(i + 0.2, G[k][5] + 1, f"{G[k][5]:.0f}", ha="center", fontsize=6.5)
    ax[1].legend(frameon=False, fontsize=7, loc="upper left", labelspacing=0.2, bbox_to_anchor=(0, 1.03))
    tot = defaultdict(int)
    for r in csv.DictReader(open(p("exp2_multiseed", "scenes.csv"), encoding="utf8")):
        tot[int(r["scene"])] = int(r["total"])
    v = sorted(tot.values()); assert len(v) == 50 and sum(v) == 67 + 115 + 116 + 111 + 111, (len(v), sum(v))
    print("scenes 0/15:", v.count(0), " 15/15:", v.count(15))
    ax[2].bar(range(50), v, 0.75, color=BLUE)
    ax[2].set(xlabel="Initial scene (sorted)", ylabel="Successes out of 15", ylim=(0, 15.5), yticks=[0, 5, 10, 15], title="(c) Difficulty by scene")
    for a in ax:
        a.grid(axis="y", color="#e5e5e5", lw=0.6); a.set_axisbelow(True); a.title.set_fontsize(8.5)
    fig.tight_layout(pad=0.3, w_pad=1.0); fig.savefig(os.path.join(OUT, "closed_loop.pdf")); plt.close(fig)


def fig_failures():
    """Front-camera row of two recorded failures (default setting, seed 1000), cut from the 07b failure sheets."""
    for ep in (4, 21):
        im = Image.open(p("smolvla_batch_20261126_034050", "failures", f"episode_{ep:03d}.jpg"))
        im.crop((0, 30, 1200, 230)).save(os.path.join(OUT, f"failure_ep{ep:03d}.png"))


def fig_earliness():
    """How early and how fast (post-hoc, outputs/exp1_earliness from scripts/26_earliness.py; CNN+MLP, 5 seeds)."""
    import json
    E = json.load(open(p("exp1_earliness", "earliness.json"), encoding="utf8"))
    C = {k: [] for k in next(csv.reader(open(p("exp1_earliness", "curves.csv"), encoding="utf8")))}
    for r in csv.DictReader(open(p("exp1_earliness", "curves.csv"), encoding="utf8")):
        for k, v in r.items():
            C[k].append(float(v))
    fig, ax = plt.subplots(1, 3, figsize=(6.75, 1.85), gridspec_kw={"width_ratios": [1.0, 1.12, 0.95]})
    # (a) AUROC of the running-max risk against all successes, by failure type
    A = E["auroc_by_step"]["mlp"]
    ts = sorted(int(t) for t in A["all failures"])
    for name, lab, col, mk in [("Missed Grasp", "missed grasp", BLUE, "o"), ("all failures", "all failures", INK, "s"),
                               ("Wrong Placement", "wrong placement", ORANGE, "D")]:
        v = [A[name][str(t)] for t in ts]
        ax[0].fill_between(ts, [x["lo"] for x in v], [x["hi"] for x in v], color=col, alpha=0.13, lw=0)
        ax[0].plot(ts, [x["auroc"] for x in v], "-", marker=mk, ms=3, color=col, lw=1.4, label=lab)
    ax[0].axhline(0.5, color=GRAY, lw=0.8, ls="--")
    mg = E["t_fail_median"]["Missed Grasp"]
    ax[0].axvline(mg, color=BLUE, lw=0.8, ls=":")
    ax[0].text(mg - 1.5, 0.215, "median empty\nclosing", ha="right", va="bottom", fontsize=6.5, color=BLUE, linespacing=0.95)
    ax[0].set(xlabel="Execution step $t$", ylabel="AUROC vs. successes", xlim=(0, 82), ylim=(0.2, 1.01),
              title="(a) When is a failure separable?")
    wb = dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.6)
    ax[0].text(47, 0.865, "missed grasp", fontsize=6.8, color=BLUE, ha="center", va="center", bbox=wb)
    ax[0].text(47, 0.785, "all failures", fontsize=6.8, color=INK, ha="center", va="center", bbox=wb)
    ax[0].text(27, 0.385, "wrong placement", fontsize=6.8, color=ORANGE, ha="center", va="center", bbox=wb)
    # (b) share warned by step t next to the share whose failure moment has passed
    s = C["step"]
    for name, col in [("Missed Grasp", BLUE), ("Wrong Placement", ORANGE)]:
        ax[1].plot(s, C[f"warned_by|mlp|{name}"], "-", color=col, lw=1.5)
        ax[1].plot(s, C[f"failed_by|{name}"], "--", color=col, lw=1.1)
    ax[1].plot(s, C["warned_by|mlp|successes"], "-", color=GRAY, lw=1.2)
    ax[1].text(27, 0.93, "missed\ngrasp", fontsize=6.8, color=BLUE, ha="center", va="center", linespacing=0.95)
    ax[1].text(146, 0.66, "wrong\nplacement", fontsize=6.8, color=ORANGE, ha="center", va="center", linespacing=0.95)
    ax[1].text(200, 0.065, "false alarms (successes)", fontsize=6.8, color="#666666", ha="center", va="center")
    from matplotlib.lines import Line2D
    ax[1].legend([Line2D([], [], color=INK, lw=1.5), Line2D([], [], color=INK, lw=1.1, ls="--")],
                 ["warned by $t$", "failed by $t$"], frameon=False, fontsize=6.8, loc="lower right",
                 bbox_to_anchor=(1.03, 0.17), labelspacing=0.15, handlelength=1.8)
    ax[1].set(xlabel="Execution step $t$", ylabel="Share of episodes", xlim=(0, 280), ylim=(0, 1.02),
              title="(b) When does the warning come?")
    # (c) compute per evaluation against the control period (measured values, see the text for the GPUs)
    T = E["timing"]
    bars = [("CNN+\nMLP", T["mlp_total_ms"], BLUE), ("eVTA0-\n4B", 215.0, VIOLET), ("Internal\nfeatures", 437.0, AQUA),
            ("Action\nspread", 1200.0, ORANGE)]
    ax[2].bar(range(4), [b[1] for b in bars], 0.56, color=[b[2] for b in bars])
    ax[2].bar([3], [2100.0 - 1200.0], 0.56, bottom=[1200.0], color=ORANGE, alpha=0.45)
    ax[2].set_yscale("log"); ax[2].set_ylim(1, 6000)
    ax[2].axhline(1000 / E["sim_hz"], color=INK, lw=0.9, ls="--")
    ax[2].text(-0.46, 1000 / E["sim_hz"] * 0.80, "control\nperiod\n(50 ms)", ha="left", va="top", fontsize=6.3, color=INK, linespacing=0.95)
    for i, lab in enumerate(["2.9", "215", "437", "1200–2100"]):
        ax[2].text(i, (bars[i][1] if i < 3 else 2100.0) * 1.18, lab, ha="center", va="bottom", fontsize=6.5)
    ax[2].set_xticks(range(4)); ax[2].set_xticklabels([b[0] for b in bars], fontsize=6.5)
    ax[2].set(ylabel="Extra compute (ms)", title="(c) How fast?")
    for a in ax:
        a.grid(axis="y", color="#e5e5e5", lw=0.6); a.set_axisbelow(True); a.title.set_fontsize(8.5)
    fig.tight_layout(pad=0.3, w_pad=0.9); fig.savefig(os.path.join(OUT, "earliness.pdf")); plt.close(fig)
    m = [r for r in E["by_category"] if r["method"] == "mlp"]
    for r in m:
        print(r["protocol"], "FA %.2f" % r["fa"], {k: {q: round(v, 2) for q, v in r[k].items()} for k in ("Missed Grasp", "Wrong Placement")})


if __name__ == "__main__":
    fig_auroc(); fig_failures(); fig_closed_loop(); fig_earliness()
