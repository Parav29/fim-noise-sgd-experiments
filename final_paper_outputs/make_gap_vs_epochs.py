"""Suboptimality gap L - L* (log y) vs epochs (linear x): CIFAR-10 (Exp. 1) and the toy model (Exp. 2, PL and KL rows).
Writes fig_gap_vs_epochs.png here.   Run: python3 make_gap_vs_epochs.py
  CIFAR-10: L* = 0 (true L* unknown, so this over-states the gap); 1 epoch = 19,500 / 50 = 390 iterations.
  Toy: L* = 0 exactly; the update uses the exact expected gradient (every sample has the same loss), so 1 iteration
  = 1 full pass over the 4,096 inputs = 1 epoch. Start at the saddle, as in Fig. 2.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# style copied from make_paper_figures.py (importing it would rebuild fig1-3)
HERE = os.path.dirname(os.path.abspath(__file__))
E1 = os.path.join(HERE, "..", "final_experiment_1_saddle_escape", "raw")
E2 = os.path.join(HERE, "..", "final_experiment_2_handover_convergence", "raw")
C = dict(sgd="#2a78d6", fim="#eb6834", off="#6250d6", ink="#222222")
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.2, "grid.linewidth": 0.5, "legend.frameon": False, "lines.linewidth": 1.5,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03})

fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))

# CIFAR-10: mean over seeds 0-2, band = min-max
runs = [json.load(open(os.path.join(E1, f"E1_smallinit_seed{s}.json"))) for s in (0, 1, 2)]
ipe = runs[0]["sgd"]["eval_iters"][-1] / runs[0]["args"]["epochs"]  # iterations per epoch (390)
ep = np.array(runs[0]["sgd"]["eval_iters"]) / ipe
ax = axs[0]
for key, c, lab in (("sgd", C["sgd"], "SGD"), ("fim_noise", C["fim"], "Eq. (1)")):
    L = np.array([r[key]["eval_loss"] for r in runs])
    ax.fill_between(ep, L.min(0), L.max(0), color=c, alpha=0.25, lw=0)
    ax.plot(ep, L.mean(0), color=c, label=lab)
ax.axvline(1500 / ipe, color="0.4", ls=":", lw=0.8)
ax.text(1500 / ipe + 1, 2.6, "escape", fontsize=7.5, color="0.3")
ax.set(yscale="log", xlim=(0, ep[-1]), ylim=(0.7, 3), xlabel="epoch", ylabel=r"$L(\theta)-L^*$")
ax.set_title(r"CIFAR-10 ($L^*=0$)", pad=4)
ax.legend(loc="center right")

# Toy: median over 200 trajectories, band = interquartile range
for ax, q, title in ((axs[1], 2, "toy, PL ($q=2$)"), (axs[2], 4, r"toy, KL ($q=4$, $\kappa=3/4$)")):
    for tag, c, lab in (("sgd_const", C["sgd"], "SGD"), ("fim_const", C["fim"], "Eq. (1), constant step"),
                        ("fim_rm", C["off"], "Eq. (1), Robbins–Monro step")):
        d = np.load(os.path.join(E2, f"q{q}_saddle_{tag}.npz"))
        st = d["stat_loss"]
        ax.fill_between(d["grid"], st[:, 1], st[:, 3], color=c, alpha=0.18, lw=0)
        ax.plot(d["grid"], st[:, 2], color=c, label=lab)
    ax.set(yscale="log", xlim=(0, d["grid"][-1]), ylim=(1e-3, 0.2), xlabel="epoch (= iteration)")
    ax.set_title(title + r", $L^*=0$", pad=4)
axs[1].text(800, 0.13, r"escape at epoch $\approx 20$", fontsize=7, color="0.3")
axs[2].legend(loc="lower left", fontsize=7)
for a_, s in zip(axs, "abc"):
    a_.text(-0.18, 1.04, f"({s})", transform=a_.transAxes, fontsize=10, fontweight="bold", va="bottom")
fig.subplots_adjust(wspace=0.35)
fig.savefig(os.path.join(HERE, "fig_gap_vs_epochs.png"), dpi=300)
