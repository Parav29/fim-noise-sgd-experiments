# Final paper outputs

The three figures for the paper's Experiments section. Each comes as `.pdf` (vector, for LaTeX) and `.png` (300 dpi). All three are made by `make_paper_figures.py` in this folder (about 20 s): `python3 make_paper_figures.py`.

## Figure 1: `fig1_exp1_cifar_escape_and_PL`
Noise-assisted escape on CIFAR-10 (66,570-parameter GeLU CNN with average pooling, cross-entropy). θ₀ = 0.1 × default initialisation, η = 0.01, ρ₁ = 10⁻⁷, ρ₂ = 10⁻⁶, batch 128, 50 epochs; mean of 3 seeds, band = min–max.
- (a) Full training loss. SGD remains at ln 10 = 2.3026 for all 19,500 iterations. Eq. (1) leaves the plateau at iteration 1,500 on every seed and reaches 0.951.
- (b) PL ratio R_PL = ‖∇L(θ_n)‖² / 2(L(θ_n) − L*), with L* = 0. Since L* ≥ 0, this is a lower bound on the true ratio. On SGD's plateau, R_PL ≈ 10⁻⁷. After Eq. (1) escapes, R_PL rises, and from n = 3,000 on it stays ≥ 0.14 on every seed (median ≈ 0.8). The iterates move from a flat region (gradient ≈ 0) to one where the gradient is bounded below relative to the loss, i.e. the PL inequality holds along the trajectory. The value 0.14 is the smallest ratio observed at the noisy iterates, not the region's PL constant: noise inflates the gradient at those points, and along a noise-free path through the same region the ratio is about 0.005–0.008 (Fig. 3).
- (c, d) Loss on 5,000 training images along two filter-normalised random directions around the final SGD / Eq. (1) weights (seed 0). These are illustrations, not a comparison.

## Figure 2: `fig2_exp2_escape_handover_convergence`
Escape, handover into the PL / KL region, and convergence in the tied four-layer linear network with L_q = 0.1[(a⁴ − 1)^q + b²]. Top row: PL (q = 2). Bottom row: KL (q = 4, κ = 3/4). 200 trajectories per curve, all started at the fourth-order degenerate saddle (0, 0); median with interquartile band.
- (a, d) One Eq. (1) trajectory, from the saddle (blue) to its handover into the certified region D (shaded, |a| ≥ a_c; open circle), and a few hundred iterations after.
- (b, e) Loss gap L − L* (L* = 0). SGD never leaves the saddle value 0.1. Eq. (1) escapes on 100% of trajectories (median τ_esc = 24 / 21; handover τ_h = 19 / 17), then the loss decreases. With a constant step it levels off at a noise floor of about 0.028. With the Robbins–Monro step it keeps decreasing (2.9·10⁻³ / 2.6·10⁻³ at n = 50,000).
- (c, f) Certified lower bound ψ(θ_n) on the PL / KL ratio. It crosses μ (dotted: 0.0087 for PL, 0.24 for KL) at handover and stays above it, so the iterates have entered the PL / KL region.

## Figure 3: `fig3_exp1_pl_convergence_check`
Does PL convergence happen after the CIFAR-10 escape? Starting from the Eq. (1) iterate at n = 3,000 (seed 0, inside the region of Fig. 1b), all noise is switched off and full-batch gradient descent is run with η = 0.01 for 2,000 steps. L* = 0 is used, so all ratios are lower bounds. Run: `../final_experiment_1_saddle_escape/pl_convergence/run_gd_from_escape.py`.
- (a) Loss. For the first 1,172 steps (the stable phase), the loss decreases on every step from 1.741 to 1.501 and stays below the PL bound L₀(1 − 2ημ)^k with μ = 0.0047, the smallest ratio in that phase. That is PL (linear-rate) convergence, with a small constant. After step ~1,172, GD becomes unstable (consistent with the edge-of-stability effect, where the sharpness grows until η = 0.01 is too large; sharpness was not measured): the loss jumps once, then keeps decreasing (1.419 at k = 2,000) while oscillating. That phase is not a PL test (shaded).
- (b) R_PL along the noise-free path (orange) and at the noisy Eq. (1) iterates over the same iterations (grey). Along the noise-free path the ratio is 0.008 → 0.005, bounded away from zero. At the noisy iterates it is 0.17–1.4, inflated by the noise. In the unstable phase, GD's own oscillation inflates it in the same way.
- Limits: one seed; 2,000 steps (about 95 min on an Apple M4); L* unknown; the PL constant drifts slowly downward, so this shows local PL behaviour over this horizon, not a global constant.
