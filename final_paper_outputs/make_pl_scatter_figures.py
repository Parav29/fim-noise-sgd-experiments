"""PL check as a scatter: |grad L|^2 against L - L*, log-log. PL with constant mu <=> points lie above the line 2*mu*(L-L*).
Slope 1 on log-log = |grad L|^2 grows linearly with the gap (PL, linear convergence); slope > 1 = the gradient dies faster
than the gap near the minimum (PL fails, only KL holds, convergence is sublinear).   Run: python3 make_pl_scatter_figures.py
  fig4  Exp. 1 (CIFAR-10)      ../final_experiment_1_saddle_escape/{raw_pl, pl_convergence}
  fig5  Exp. 2 (synthetic)     ../final_experiment_2_handover_convergence/{summary.json, raw/}
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# style copied from make_paper_figures.py (importing it would rebuild fig1-3)
HERE = os.path.dirname(os.path.abspath(__file__))
E1 = os.path.join(HERE, "..", "final_experiment_1_saddle_escape", "raw")
E2 = os.path.join(HERE, "..", "final_experiment_2_handover_convergence")
C = dict(sgd="#2a78d6", fim="#eb6834", ink="#222222")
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


def letter(ax, s, x=-0.14, y=1.04):
    ax.text(x, y, f"({s})", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def loss2(q, a, b):
    return 0.1 * ((a ** 4 - 1) ** q + b ** 2)


def fit(x, y):
    """Power-law fit y = c x^p on log-log, returns p, c."""
    p, lc = np.polyfit(np.log(x), np.log(y), 1)
    return p, np.exp(lc)


def grad2(q, a, b):
    ga, gb = 0.1 * q * (a ** 4 - 1) ** (q - 1) * 4 * a ** 3, 0.2 * b  # same as run_experiment2.grad
    return ga ** 2 + gb ** 2


# =============================================================================== Figure 4: Exp. 1
# linear axes: the loss only spans ~0.95-2.3, too little for a log-log slope. If PL held with an unknown L*, the points
# would lie on a straight line |g|^2 = 2 mu (L - L*); the fitted (mu, L*) moving with the fit window means they do not.
pl = [json.load(open(os.path.join(E1, "..", "raw_pl", f"E1_smallinit_seed{s}.json"))) for s in range(5)]
gd = json.load(open(os.path.join(E1, "..", "pl_convergence", "gd_seed0_eta0.01.json")))
L, g2 = np.array(gd["loss"]), np.array(gd["grad_sq"])
up = np.flatnonzero(np.diff(L) > 0)
ke = int(up[0]) + 1 if len(up) else len(L)  # stable phase, as in Fig. 3
mu_gd = (g2[:ke] / (2 * L[:ke])).min()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.9))
for key, c, lab in (("sgd", C["sgd"], "SGD (all $n$)"), ("fim_noise", C["fim"], r"Eq. (1), $n\geq 3000$")):
    for r in pl:
        n = np.array(r[key]["eval_iters"])
        m = n >= (0 if key == "sgd" else 3000)
        a1.scatter(np.array(r[key]["eval_loss"])[m], np.array(r[key]["eval_grad_sq"])[m], s=7, color=c, alpha=0.6, lw=0,
                   label=lab if r is pl[0] else None)
xs = np.linspace(0.9, 2.4, 50)
for ax in (a1, a2):
    ax.plot(xs, 2 * mu_gd * xs, color=C["ink"], ls=":", lw=1.0, label=rf"$2\mu L$, $\mu={mu_gd:.4f}$ ($L^*=0$, Fig. 3)")
a2.plot(L[1:ke], g2[1:ke], color=C["fim"], lw=1.4, label="noise-free GD from $n=3000$, stable phase")
a2.plot(L[ke:], g2[ke:], color="0.6", lw=0.8, label="after first loss increase (edge of stability)")
fits = []
for lo, ls in ((1, "--"), (200, "-.")):
    k_, i_ = np.polyfit(L[lo:ke], g2[lo:ke], 1)
    fits.append((lo, k_ / 2, -i_ / k_))
    xx = np.array([L[ke - 1], L[lo]])
    a2.plot(xx, k_ * xx + i_, color=C["ink"], ls=ls, lw=1.0, label=rf"line fit $k\geq{lo}$: $\mu={k_ / 2:.3f}$, $L^*={-i_ / k_:.2f}$")
a1.set(xlabel=r"$L(\theta_n)$", ylabel=r"$\|\nabla L(\theta_n)\|^2$", yscale="log", xlim=(0.9, 2.4))
a1.set_title("stochastic iterates", pad=4)
a1.legend(loc="lower left", fontsize=6.5, markerscale=2)
a2.set(xlabel=r"$L(\theta_k)$", ylabel=r"$\|\nabla L(\theta_k)\|^2$", yscale="log", xlim=(1.4, 1.8))
a2.set_title("noise-free GD path (Fig. 3)", pad=4)
a2.legend(loc="center right", fontsize=6.3)
letter(a1, "a"); letter(a2, "b")
fig.subplots_adjust(wspace=0.35)
save(fig, "fig4_exp1_grad_vs_gap")
print(f"Exp1: mu(L*=0) {mu_gd:.4f}; line fits (start k, mu, L*): " + ", ".join(f"({a}, {b:.4f}, {c:.3f})" for a, b, c in fits))

# =============================================================================== Figure 5: Exp. 2, L* = 0 at (+-1, 0)
# grey = Eq. (1) with noise throughout (iterates jitter); colour = same runs with noise switched off after handover, which
# shows the asymptotic law. Slope fitted on the noise-off points in D with gap < 1e-3 (float32 storage floors gap ~1e-12).
S = json.load(open(os.path.join(E2, "summary.json")))
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9))
for ax, q in zip(axs, (2, 4)):
    T = S[f"q{q}"]["theory"]
    pts = {}
    for tag in ("fim_const", "fim_const_noiseoff"):
        d = np.load(os.path.join(E2, "raw", f"q{q}_saddle_{tag}.npz"))
        A, B = d["keep_a"].astype(float).ravel(), d["keep_b"].astype(float).ravel()
        x, y = loss2(q, A, B), grad2(q, A, B)
        m = (x > 1e-12) & (np.abs(A) >= T["a_crit"])
        pts[tag] = x[m], y[m]
    ax.scatter(*pts["fim_const"], s=2, color="0.75", alpha=0.25, lw=0, label="Eq. (1) iterates in $D$ (noisy)")
    x, y = pts["fim_const_noiseoff"]
    ax.scatter(x, y, s=3, color=C["fim"], alpha=0.5, lw=0, label="noise off after handover, in $D$")
    t = x < 1e-3
    p, c = fit(x[t], y[t])
    xs = np.logspace(-12, -1, 50)
    # certified condition from the paper: PL |g|^2 >= 2 mu gap (q=2), KL |g| >= mu gap^(3/4) (q=4)
    ref = 2 * T["mu"] * xs if q == 2 else T["mu"] ** 2 * xs ** 1.5
    ax.plot(xs, ref, color=C["ink"], ls=":", lw=1.1,
            label=rf"$2\mu(L-L^*)$, $\mu={T['mu']:.4f}$" if q == 2 else rf"$\mu^2(L-L^*)^{{3/2}}$, $\mu={T['mu']:.3f}$")
    xf = np.logspace(-12, -3, 20)
    ax.plot(xf, c * xf ** p, color=C["ink"], ls="--", lw=1.0, label=f"fit (gap $<10^{{-3}}$): slope {p:.2f}")
    ax.set(xscale="log", yscale="log", xlabel=r"$L(\theta_n)-L^*$  ($L^*=0$)", ylabel=r"$\|\nabla L(\theta_n)\|^2$")
    ax.set_title({2: "PL ($q=2$)", 4: r"KL ($q=4$, $\kappa=3/4$)"}[q], pad=4)
    ax.legend(loc="lower right", fontsize=6.3, markerscale=3)
    xa = np.concatenate([pts["fim_const"][0], x]); ya = np.concatenate([pts["fim_const"][1], y])
    print(f"Exp2 q={q}: slope {p:.3f}, min |g|^2/2gap in D {(ya / (2 * xa)).min():.4g}, certified mu {T['mu']:.4g}, "
          f"noise-off final gap median {np.median(x[-20:]):.3g}")
letter(axs[0], "a"); letter(axs[1], "b")
fig.subplots_adjust(wspace=0.35)
save(fig, "fig5_exp2_grad_vs_gap")
