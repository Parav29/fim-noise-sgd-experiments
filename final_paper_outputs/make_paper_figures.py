"""The three paper figures. Writes fig1..fig3 (.pdf vector + .png 300 dpi) into this folder.   Run: python3 make_paper_figures.py
  Fig. 1  Exp. 1, CIFAR-10 escape     ../final_experiment_1_saddle_escape/raw/ (a, c, d) and raw_pl/ (b)
  Fig. 2  Exp. 2, escape -> PL/KL region -> convergence     ../final_experiment_2_handover_convergence/{summary.json, raw/}
  Fig. 3  Exp. 1, PL-convergence check (noise-free GD)      ../final_experiment_1_saddle_escape/pl_convergence/gd_seed0_eta0.01.json
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
E1 = os.path.join(HERE, "..", "final_experiment_1_saddle_escape", "raw")
E2 = os.path.join(HERE, "..", "final_experiment_2_handover_convergence")
C = dict(sgd="#2a78d6", fim="#eb6834", iso="#1baf7a", off="#6250d6", region="#e34948", ink="#222222")
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.2, "grid.linewidth": 0.5, "legend.frameon": False, "lines.linewidth": 1.5,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=300)
    plt.close(fig)


def save_panel(fig, folder, name, tight=True):
    """One standalone PNG per panel: figure1/fig1a.png ... figure2/fig2f.png. tight=False for 3D (tight crop clips labels)."""
    os.makedirs(os.path.join(HERE, folder), exist_ok=True)
    fig.savefig(os.path.join(HERE, folder, f"{name}.png"), dpi=300, bbox_inches="tight" if tight else None)
    plt.close(fig)


def letter(ax, s, x=-0.14, y=1.04):
    ax.text(x, y, f"({s})", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def loss2(q, a, b):
    return 0.1 * ((a ** 4 - 1) ** q + b ** 2)


def iqr(ax, x, st, c, label, ls="-", lw=1.5, alpha=0.18):
    """Median line with interquartile band (st columns: 5,25,50,75,95 percentiles, mean)."""
    m = np.isfinite(st[:, 2])
    ax.fill_between(x[m], st[m, 1], st[m, 3], color=c, alpha=alpha, lw=0)
    ax.plot(x[m], st[m, 2], color=c, ls=ls, lw=lw, label=label)


# =============================================================================== Figure 1: CIFAR-10 escape
runs = [json.load(open(os.path.join(E1, f"E1_smallinit_seed{s}.json"))) for s in range(5)]
# (b) uses the gradient-logged rerun (raw_pl/, run_exp1_pl.sh): R_PL = |grad L|^2 / 2(L - L*), L* = 0 (a lower bound
# on the true L*, so R_PL here is a lower bound on the true ratio)
pl = [json.load(open(os.path.join(E1, "..", "raw_pl", f"E1_smallinit_seed{s}.json"))) for s in range(5)]
it = np.array(runs[0]["sgd"]["eval_iters"]) / 1000
XL1 = r"iteration $n$ ($\times 10^3$)"
CURVES1 = {}
for key in ("sgd", "fim_noise"):
    CURVES1[key] = (np.array([r[key]["eval_loss"] for r in runs]),
                    np.array([np.array(r[key]["eval_grad_sq"]) / (2 * np.array(r[key]["eval_loss"])) for r in pl]))
MU1 = CURVES1["fim_noise"][1][:, it >= 3].min()  # smallest measured ratio over all seeds from n = 3,000 on


def fig1_curves(ax, panel):
    for key, c, lab in (("sgd", C["sgd"], "SGD"), ("fim_noise", C["fim"], "Eq. (1)")):
        Y = CURVES1[key][0 if panel == "a" else 1]
        ax.fill_between(it, Y.min(0), Y.max(0), color=c, alpha=0.25, lw=0)
        ax.plot(it, Y.mean(0), color=c, label=lab)
    ax.axvline(1.5, color="0.4", ls=":", lw=0.8)
    if panel == "a":
        ax.set(xlabel=XL1, ylabel=r"full training loss $L(\theta_n)$ (cross-entropy)", ylim=(0.85, 2.42))
        ax.annotate(r"$\ln 10$ (uniform prediction)", xy=(12, np.log(10)), xytext=(9.5, 2.0), fontsize=8, color="0.3",
                    arrowprops=dict(arrowstyle="-", color="0.5", lw=0.6))
        ax.text(1.75, 1.0, "escape\n$n=1{,}500$\n(all seeds)", fontsize=7.5, color="0.3")
        ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.62), fontsize=7.5, title="mean of 5 seeds, band = min–max", title_fontsize=7)
    else:
        ax.set(xlabel=XL1, ylabel=r"PL ratio $R_{PL}=\|\nabla L(\theta_n)\|^2/2(L(\theta_n)-L^*)$", yscale="log")
        ax.hlines(MU1, 3, it[-1], color=C["fim"], ls="--", lw=0.8)
        ax.text(it[-1], MU1 * 0.8, rf"$\min_{{n\geq 3000}} R_{{PL}}={MU1:.2f}$", ha="right", va="top", fontsize=7.5, color="0.3")
        ax.text(1.75, 3e-6, "escape", fontsize=7.5, color="0.3")
        ax.text(it[-1] * 0.5, 2e-7, r"SGD: $R_{PL}\sim 10^{-7}$ (flat region)", ha="center", va="bottom", fontsize=7.5, color="0.3")


axis = np.array(runs[0]["axis"])
AG, BG = np.meshgrid(axis, axis)
cc = len(axis) // 2
CLIP = 10.0


def fig1_landscape(ax, k, standalone=False):
    key, title = (("sgd", "around final SGD weights"), ("fim_noise", "around final Eq. (1) weights"))[k]
    Z = np.minimum(np.nan_to_num(np.array(runs[0][key]["landscape"], float), nan=CLIP, posinf=CLIP), CLIP)
    ax.plot_surface(AG, BG, Z, cmap="viridis", vmin=0, vmax=CLIP, lw=0, antialiased=True, rstride=1, cstride=1, alpha=0.95)
    ax.scatter([0], [0], [Z[cc, cc]], color=C["region"], s=14, depthshade=False)
    ax.set_zlim(0, CLIP)
    ax.set_xlabel(r"step $\alpha$ along direction $d_1$", labelpad=-4, fontsize=7.5)
    ax.set_ylabel(r"step $\beta$ along direction $d_2$", labelpad=-4, fontsize=7.5)
    ax.set_zlabel(r"loss $L(\theta^*+\alpha d_1+\beta d_2)$" if not standalone else "loss", labelpad=-6, fontsize=7.5)
    ax.set_box_aspect((1, 1, 0.75), zoom=0.85)
    ax.tick_params(pad=-3, labelsize=7)
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1]); ax.set_zticks([0, 5, 10])
    ax.view_init(28, -55)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_alpha(0.0)
    if not standalone:
        ax.text2D(0.0, 1.0, f"({'cd'[k]})", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    ax.text2D(0.0 if standalone else 0.12, 1.0, f"{title},  " + rf"$L(\theta^*)={Z[cc, cc]:.3f}$" +
              ("\nloss $L(\\theta^*+\\alpha d_1+\\beta d_2)$; red dot = $\\theta^*$ (seed 0)" if standalone else ""),
              transform=ax.transAxes, fontsize=8.5, va="bottom")


fig = plt.figure(figsize=(7.0, 6.6))
ax1, ax2 = fig.add_subplot(2, 2, 1), fig.add_subplot(2, 2, 2)
fig1_curves(ax1, "a"); fig1_curves(ax2, "b")
letter(ax1, "a"); letter(ax2, "b")
for k in range(2):
    fig1_landscape(fig.add_subplot(2, 2, 3 + k, projection="3d"), k)
fig.subplots_adjust(hspace=0.38, wspace=0.32)
save(fig, "fig1_exp1_cifar_escape_and_PL")
for p in "ab":
    f, a = plt.subplots(figsize=(3.6, 3.0))
    fig1_curves(a, p)
    if p == "b":
        a.legend(loc="center right", fontsize=7, title="mean of 5 seeds, band = min–max", title_fontsize=6.5)
    save_panel(f, "figure1", f"fig1{p}")
for k in range(2):
    f = plt.figure(figsize=(4.2, 3.8))
    fig1_landscape(f.add_axes((0.0, 0.04, 0.8, 0.8), projection="3d"), k, standalone=True)
    save_panel(f, "figure1", f"fig1{'cd'[k]}", tight=False)

# =============================================================================== Experiment 2 data
S = json.load(open(os.path.join(E2, "summary.json")))
ld = lambda n: np.load(os.path.join(E2, "raw", n + ".npz"))
TAG = {2: "PL ($q=2$)", 4: r"KL ($q=4$, $\kappa=3/4$)"}
RATIO_LABEL = {2: r"certified PL bound $\psi(\theta_n)\leq\|\nabla L\|^2/2(L-L^*)$",
               4: r"certified KL bound $\psi(\theta_n)\leq\|\nabla L\|/(L-L^*)^{3/4}$"}
XL2 = r"iteration $n+1$"


def pick(d):
    """One trajectory that stays in its first basin and one that slides back (from the 20 stored)."""
    switched = d["basin_switches"][:20] > 0
    stay = int(np.flatnonzero(~switched)[0])
    other = switched & (np.sign(d["keep_a"][-1].astype(float)) != d["sign_at_handover"][:20])
    sw = np.flatnonzero(other) if other.any() else np.flatnonzero(switched)  # prefer one that ends in the other basin
    return stay, (int(sw[0]) if len(sw) else None)


def exp2(q):
    T = S[f"q{q}"]["theory"]
    fc, fr, sc = (ld(f"q{q}_saddle_{x}") for x in ("fim_const", "fim_rm", "sgd_const"))
    return T, fc, fr, sc, np.median(fc["t_handover"]), np.median(fc["t_esc"])


def fig2_geometry(ax, q, legend=False):
    """Contour of L, certified region D, one Eq. (1) trajectory from the saddle to its handover and a bit after."""
    T, fc, _, _, med_h, _ = exp2(q)
    G = fc["grid"]
    aa, bb = np.meshgrid(np.linspace(-1.3, 1.3, 300), np.linspace(-1.0, 1.0, 200))
    ax.contourf(aa, bb, np.log10(loss2(q, aa, bb) + 1e-5), levels=14, cmap="Greys_r", alpha=0.35)
    for s_ in (-1, 1):
        ax.axvspan(s_ * T["a_crit"], s_ * 1.3, color=C["region"], alpha=0.08, lw=0)
        ax.axvline(s_ * T["a_crit"], color=C["region"], lw=0.9, label=("boundary of certified region $D$" if s_ == 1 else None))
        ax.text(s_ * 0.5 * (T["a_crit"] + 1.3), -0.9, "$D$", ha="center", va="bottom", fontsize=9, color=C["region"])
    j = pick(fc)[0]
    m = G <= med_h + 400  # escape, handover and the first few hundred iterations in D (later: b-noise fills the plot)
    KA, KB = fc["keep_a"].astype(float)[m, j], fc["keep_b"].astype(float)[m, j]
    ax.plot(KA, KB, color=C["fim"], lw=0.6, alpha=0.9, label="one Eq. (1) trajectory")
    ih = np.searchsorted(G, fc["t_handover"][j])
    ax.scatter(KA[ih], KB[ih], s=24, facecolor="white", edgecolor=C["region"], lw=1.1, zorder=5, label="handover point")
    ax.scatter([0], [0], color=C["sgd"], s=20, zorder=6, label="saddle $(0,0)$ = start")
    ax.scatter([-1, 1], [0, 0], color=C["ink"], marker="*", s=40, zorder=6, label="minima $(\\pm1,0)$")
    ax.set(xlim=(-1.3, 1.3), ylim=(-1.0, 1.0), xlabel=r"parameter $a$ (tied 4-layer weight)", ylabel=r"parameter $b$")
    if legend:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.5)


def fig2_loss(ax, q, legend=False):
    T, fc, fr, sc, med_h, med_e = exp2(q)
    G, x = fc["grid"], fc["grid"] + 1.0
    iqr(ax, x, sc["stat_loss"], C["sgd"], "SGD")
    iqr(ax, x, fc["stat_loss"], C["fim"], "Eq. (1), constant step")
    iqr(ax, x, fr["stat_loss"], C["off"], "Eq. (1), Robbins–Monro step")
    # semi-log: straight line = linear convergence in log-gap. L* = 0 exactly (minima (+-1, 0)), so no gap is 0.
    # One least-squares line on log(median R-M gap) over the whole post-escape run, n >= median tau_esc to the end.
    w = G >= med_e
    fit = np.polyfit(x[w], np.log(fr["stat_loss"][w, 2]), 1)
    r2 = 1 - np.var(np.log(fr["stat_loss"][w, 2]) - np.polyval(fit, x[w])) / np.var(np.log(fr["stat_loss"][w, 2]))
    ax.plot(x[w], np.exp(np.polyval(fit, x[w])), color=C["ink"], ls="-.", lw=0.9, label="log-linear fit to R–M median")
    ax.text(0.97, 0.78, rf"R–M fit, $n\geq\tau_{{esc}}$: slope ${fit[0]:.2e}$, $R^2={r2:.2f}$",
            transform=ax.transAxes, ha="right", va="center", fontsize=6.5)
    if not legend:
        print(f"Fig 2 q={q}: R-M semi-log fit n in [{med_e:.0f}, {G[-1]}]: slope {fit[0]:.4e}, intercept {fit[1]:.4f}, R2 {r2:.4f}")
    ax.set(yscale="log", ylim=(1e-3, 0.2), xlim=(0, x[-1]), xlabel=XL2, ylabel=r"loss gap $L(\theta_n)-L^*$  ($L^*=0$)")
    if legend:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.5,
                  title="median of 200 trajectories, band = interquartile range", title_fontsize=6.5)


def fig2_ratio(ax, q, legend=False):
    T, fc, _, _, med_h, med_e = exp2(q)
    x = fc["grid"] + 1.0
    iqr(ax, x, fc["stat_ratio_lb"], C["fim"], r"Eq. (1), constant step: certified bound $\psi(\theta_n)$")
    ax.axhline(T["mu"], color=C["ink"], lw=0.9, ls=":", label=r"destination constant $\mu$")
    ax.text(4e4, T["mu"] * 0.55, rf"$\mu={T['mu']:.3g}$", fontsize=8, ha="right", va="top")
    ax.axvline(med_e + 1, color=C["ink"], ls="--", lw=0.8, label=r"median escape time $\tau_{esc}$")
    ax.axvline(med_h + 1, color=C["region"], lw=0.8, label=r"median handover time $\tau_h$")
    ax.set(xscale="log", yscale="log", ylim=(1e-5, 10), xlabel=XL2 + " (log scale)")
    ax.set_ylabel(RATIO_LABEL[q] if legend else r"certified bound $\psi(\theta_n)$ on " + ("PL" if q == 2 else "KL") + " ratio", fontsize=7.5)
    if legend:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=6.5)


# =============================================================================== Figure 2: Exp. 2 escape, handover, convergence
# rows PL / KL; columns: geometry (escape -> D -> minimum), loss (escape + convergence), certified ratio (entering D).
# No legend in the combined figure: the caption explains lines and markers; the standalone panels (figure2/) have legends.
DRAW2 = (fig2_geometry, fig2_loss, fig2_ratio)
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.9), gridspec_kw=dict(width_ratios=[1, 1.1, 1.1]))
for row, q in enumerate((2, 4)):
    for col, draw in enumerate(DRAW2):
        draw(axs[row, col], q)
    axs[row, 0].annotate(TAG[q], xy=(-0.5, 0.5), xycoords="axes fraction", rotation=90, ha="center", va="center", fontsize=10)
for a_, s in zip(axs.flat, "abcdef"):
    letter(a_, s, x=-0.2)
axs[0, 0].set_title("escape into region $D$", pad=4)
axs[0, 1].set_title("loss gap $L(\\theta_n)-L^*$", pad=4)
axs[0, 2].set_title("PL / KL ratio vs. $\\mu$", pad=4)
fig.subplots_adjust(hspace=0.5, wspace=0.55)
save(fig, "fig2_exp2_escape_handover_convergence")
for k, (q, draw) in enumerate([(q, d) for q in (2, 4) for d in DRAW2]):
    f, a = plt.subplots(figsize=(3.6, 3.6))
    draw(a, q, legend=True)
    a.set_title(f"{TAG[q]}: " + ("escape into region $D$", "loss gap", "PL / KL ratio vs. $\\mu$")[k % 3], fontsize=9)
    save_panel(f, "figure2", f"fig2{'abcdef'[k]}")

# =============================================================================== Figure 3: Exp. 1 PL-convergence check
# noise-free full-batch GD from the Eq. (1) iterate n = 3,000 (seed 0); PL bound uses mu = smallest R_PL in the stable phase
d = json.load(open(os.path.join(E1, "..", "pl_convergence", "gd_seed0_eta0.01.json")))
eta, start = d["args"]["eta"], d["args"]["start"]
L, g2 = np.array(d["loss"]), np.array(d["grad_sq"])
k = np.arange(len(L))
R = g2 / (2 * L)
up = np.flatnonzero(np.diff(L) > 0)
ke = int(up[0]) + 1 if len(up) else len(L)  # stable phase = before the first loss increase (edge of stability after it)
mu = R[:ke].min()
bound = L[0] * (1 - 2 * eta * mu) ** k[:ke]
ref = json.load(open(os.path.join(E1, "..", "raw_pl", "E1_smallinit_seed0.json")))["fim_noise"]
it_n = np.array(ref["eval_iters"])
R_noisy = np.array(ref["eval_grad_sq"]) / (2 * np.array(ref["eval_loss"]))
sel = (it_n >= start) & (it_n <= start + k[-1])

fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.8))
a1.plot(k, L, color="#eb6834", lw=1.6, label="noise-free GD from Eq. (1) iterate")
a1.plot(k[:ke], bound, color="#222222", ls=":", lw=1.2, label=rf"PL bound $L_0(1-2\eta\mu)^k$, $\mu={mu:.4f}$")
for ax in (a1, a2):
    if ke < len(L):
        ax.axvspan(ke, k[-1], color="0.5", alpha=0.12, lw=0)
a1.text(ke + 20, L.max(), "unstable\n(edge of stability)", fontsize=7, va="top", color="0.35")
a1.set(xlabel="GD step $k$", ylabel=r"$L(\theta_k)$  ($L^*=0$)")
a1.legend(loc="lower left", fontsize=7.5)
a2.plot(k, R, color="#eb6834", lw=1.4, label="along noise-free GD path")
a2.scatter(it_n[sel] - start, R_noisy[sel], s=10, color="0.5", label="at noisy Eq. (1) iterates")
a2.axhline(mu, color="#222222", ls=":", lw=1.0)
a2.set(yscale="log", xlabel=f"step $k$ after iteration $n={start:,}$", ylabel=r"$R_{PL}=\|\nabla L\|^2/2(L-L^*)$")
a2.legend(loc="center", bbox_to_anchor=(0.4, 0.4), fontsize=7.5)
letter(a1, "a"); letter(a2, "b")
fig.subplots_adjust(wspace=0.35)
save(fig, "fig3_exp1_pl_convergence_check")
