# Paper updates from the Dec 2026 experiment rerun

This file answers the three tasks (plus the figure changes, Q4), one question each. Under each question it gives the results, then the exact sentences in the paper (Dec 12, 2026 draft) that need changing: what the text says now → what it should say. The full tables are in `results.md`.

---

## Q1. Do the Experiment 1 (CIFAR-10) results hold with 5 seeds instead of 3?

**Answer: yes.** Seeds 3 and 4 behave like seeds 0–2. SGD stays at ln 10, and Eq. (1) escapes at iteration 1,500 on every seed. Only one number changes: the smallest P–L ratio after n = 3,000 falls from 0.14 to 0.105. This is caused by seed 3; the other four seeds are all ≥ 0.14.

### Results (5 seeds)
| Seed | SGD final loss | Eq. (1) escape iteration | Eq. (1) final loss | min R_PL, n ≥ 3,000 | median R_PL, n ≥ 3,000 |
|---|---|---|---|---|---|
| 0 | 2.30258 | 1,500 | 0.9586 | 0.170 | 0.83 |
| 1 | 2.30258 | 1,500 | 0.9508 | 0.143 | 0.85 |
| 2 | 2.30258 | 1,500 | 0.9444 | 0.159 | 0.85 |
| 3 (new) | 2.30259 | 1,500 | 0.9224 | **0.105** | 0.78 |
| 4 (new) | 2.30258 | 1,500 | 0.9673 | 0.145 | 0.92 |
| **All 5** | **2.30258** | **1,500** | **0.949** (0.922–0.967) | **0.105** | **0.85** |

SGD's R_PL stays at about 10⁻⁷ on all 5 seeds. Fig. 1 has been remade from 5 seeds: `final_paper_outputs/fig1_exp1_cifar_escape_and_PL.pdf` (and `figure1/fig1a.png` … `fig1d.png`). Fig. 3 is a seed-0 experiment and does not change.

### Paper text to change
| Where | Current text | New text |
|---|---|---|
| §6.1, Experiment 1 | "…using identical constant step sizes and mini-batch sequences across three random seeds." | "…across five random seeds." |
| §6.2, Experiment 1, 2nd paragraph | "…R_PL increases by roughly seven orders of magnitude and remains at least 0.14 for all n ≥ 3,000…" | "…and remains at least 0.1 for all n ≥ 3,000…" |
| Fig. 1 caption | "Experiment 1, CIFAR-10 (mean over 3 seeds, band = min–max)." | "(mean over 5 seeds, band = min–max)." |
| Fig. 1 caption, (b) | "at least 0.14 along eq. (1) from n = 3,000." | "at least 0.1 along eq. (1) from n = 3,000." |
| Table 2, "Seeds" row | "s ∈ {0, 1, 2}" | "s ∈ {0, 1, 2, 3, 4}" |

Optional, if the paper quotes a final loss anywhere: 0.951 → 0.949.

---

## Q2. After the formula corrections in the paper, are the experiment's constants and radius still valid?

**Answer: yes.** The experiment code now uses the corrected formulas. All trajectories, Table 1 and Fig. 2 are unchanged: everything was rerun and the results are identical.
- **Theorem 4 / Corollary 1:** the code used the old condition with (ΔL + b). It now uses ΔL alone (eqs. 36, 43, 45).
- **K_{p+1}:** the code value is now 0.060 / 0.160. The paper's Table 3 already had these values; the old code had them wrong.
- **New check:** the strict-loss-decrease condition of Theorem 4 is now checked in code: |µ_deg|/p! − K_{p+1}r = 0.175 > 0 (q = 2) and 0.346 > 0 (q = 4).

The corrections do change two derived numbers: the handoff radius and the noise threshold.

### Results
| Quantity | q = 2 (PL) | q = 4 (KL) |
|---|---|---|
| Escape radius r (eq. 21; unchanged) | 0.420 | 0.337 |
| Largest µ allowed at r (eq. 36 / Cor. 1) | 0.00994 | 0.258 |
| µ used (unchanged) | 0.00871 | 0.240 |
| **Minimum handoff radius at µ used** (eq. 43 / eq. 45) | **0.411** | **0.329** |
| Certified region boundary (unchanged) | \|a\| ≥ 0.374 | \|a\| ≥ 0.317 |
| Noise used η(ρ₁/(ρ₂+ρ₃))² (unchanged) | 0.150 | 0.124 |
| **Noise threshold at µ used** (eq. 37 / eq. 46) | **0.137** | **0.112** |

Order along the escape direction: region boundary (0.374 / 0.317) < handoff radius (0.411 / 0.329) < escape radius (0.420 / 0.337). So every exit iterate is inside D, as before. Under the old formulas, the noise sat exactly at the threshold. Now it is 9–10% above it.

### Paper text to change
| Where | Current text | New text |
|---|---|---|
| §6.1, Experiment 2 | "All constants (r, ρ₁, ρ₂, µ) are computed a priori, with the noise set at the handoff thresholds of eq. (37) and eq. (46)." | "All constants (r, ρ₁, ρ₂, µ) are computed a priori; the noise is set by eq. (21) at the escape radius r and exceeds the handoff thresholds of eq. (37) and eq. (46) (0.150 ≥ 0.137 for P–L, 0.124 ≥ 0.112 for K–L)." |
| §6.2, Experiment 2, 2nd paragraph | "The escape radii prescribed by Theorem 4 and Corollary 1 lie strictly beyond the boundaries of the certified regions…" | "The handoff radii prescribed by Theorem 4 and Corollary 1 (0.411 for P–L, 0.329 for K–L) lie strictly beyond the boundaries of the certified regions (0.374, 0.317) and within the escape radius (0.420, 0.337)…" |
| §6.2, same paragraph | "…and requires less noise to enter (0.124 versus 0.150)…" | Keep as is (these are the noise levels used). Or, to compare the theoretical requirements: "…requires less noise to enter (threshold 0.112 versus 0.137)…" |
| Table 3: add two rows | — | "Handoff radius (eq. (43) / (45)): 0.411 \| 0.329" and "Noise threshold (eq. (37) / (46)): 0.137 \| 0.112" |
| §8.1.2, "Constants" | "We use µ = 0.00871 (q = 2) and µ = 0.240 (q = 4). These lie below the largest values permitted by Theorem 4 and Corollary 1 at radius r, which are 0.00994 and 0.258." | Correct as written. Optionally append: "At these values of µ the handoff radius is 0.411 / 0.329 < r." |

No change is needed to Table 1, Fig. 2, Table 3's existing rows, or Theorems 3–4.

---

## Q3. Does the Theorem 3 escape-time bound also hold for the isotropic-noise control, and are the escape times similar?

**Answer: yes on both counts.**
- **Similar times:** isotropic noise (σ = ρ₁/ρ₂) escapes as fast as Eq. (1), with mean τ = 26–39 vs 25–36.
- **Bound holds:** every trajectory of both noises escapes well within the Theorem 3 bound (331 for q = 2, 269 for q = 4). The bound applies to the isotropic control because its variance (ρ₁/ρ₂)² is above the bound's noise floor (ρ₁/(ρ₂+ρ₃))².

The bound is about 10× the measured time because it uses the worst-case noise variance. Evaluated with the variance both noises actually have near the saddle, the bound becomes 83 / 67. The measured mean is then 38–47% of that bound for both noises.
- **Caveat:** Gaussian noise is unbounded, so a single isotropic step can overshoot further than the constant K allows (largest Z_τ² − r² = 0.30 vs K = 0.072). On average it stays below K (mean 0.026–0.048). So for isotropic noise the bound holds in the expected sense the proof uses, not step by step. Eq. (1)'s noise is bounded: its overshoot never exceeds K (max 0.035).

### Results (200 trajectories each, constant step)
| Destination | Start | Noise | E[τ] | median τ | max τ | Bound (Thm 3) | E[τ] / bound | Trajectories with τ > bound |
|---|---|---|---|---|---|---|---|---|
| LPLR (q = 2) | saddle | Eq. (1) | 35.9 | 24 | 151 | 331 | 0.108 | 0% |
| LPLR (q = 2) | saddle | isotropic | 36.0 | 27 | 265 | 331 | 0.109 | 0% |
| LPLR (q = 2) | near | Eq. (1) | 35.0 | 26 | 174 | 331 | 0.105 | 0% |
| LPLR (q = 2) | near | isotropic | 38.7 | 30.5 | 222 | 331 | 0.117 | 0% |
| LKLR (q = 4) | saddle | Eq. (1) | 27.5 | 21 | 161 | 269 | 0.102 | 0% |
| LKLR (q = 4) | saddle | isotropic | 25.8 | 18 | 128 | 269 | 0.096 | 0% |
| LKLR (q = 4) | near | Eq. (1) | 25.3 | 19.5 | 133 | 269 | 0.094 | 0% |
| LKLR (q = 4) | near | isotropic | 27.3 | 20.5 | 115 | 269 | 0.102 | 0% |

Median handover time τ_h for isotropic noise: 22 / 24 (q = 2, saddle / near) and 16 / 19 (q = 4). For Eq. (1) it is 19 / 22 and 17 / 17.5.

### Paper text to change
| Where | Current text | New text |
|---|---|---|
| Table 1 caption | "Escape and handover in Experiment 2 (200 trajectories per row; eq. (1) with constant step). SGD escapes in 0% of trajectories in every configuration." | "Escape and handover in Experiment 2 (200 trajectories per row; constant step; eq. (1) and the isotropic control). SGD escapes in 0% of trajectories in every configuration." |
| Table 1: add four rows | — | Isotropic rows, columns as in Table 1 (Destination, Start, Escaped, E[τ], Bound, median τ_h, median τ, θ_τ ∈ D):<br>LPLR, saddle, 100%, 36.0, 331, 22, 27, 100%<br>LPLR, near, 100%, 38.7, 331, 24, 30.5, 100%<br>LKLR, saddle, 100%, 25.8, 269, 16, 18, 100%<br>LKLR, near, 100%, 27.3, 269, 19, 20.5, 100% |
| §6.2, Experiment 2, 1st paragraph | "…noise-modulated SGD (eq. (1)) escapes in every trajectory, doing so roughly an order of magnitude faster than the upper bound predicted by Theorem 3 (Table 1)." | "…escapes in every trajectory, roughly an order of magnitude faster than the upper bound of Theorem 3; the isotropic control escapes equally fast and also within the bound (Table 1). Evaluated with the noise variance at the saddle, (ρ₁/ρ₂)², the same bound gives 83 / 67 iterations, of which the measured mean is 38–47% for both noises, so the bound is of the right order." |
| §6.2, isotropic paragraph | "Although isotropic noise escapes equally fast, it fails to settle…" | "Although isotropic noise escapes equally fast (mean τ = 26–39 vs 25–36 iterations, Table 1), it fails to settle…" |

### Why the measured times are ~10× below the bound (331 / 269)
The measured times are nowhere near the bound, and that is expected: Theorem 3 is a worst-case upper bound. Three worst-case choices in it account for the whole gap.

| Step (q = 2 / q = 4) | Bound |
|---|---|
| Theorem 3 as in the paper | **331 / 269** |
| ① Noise variance at the saddle, (ρ₁/ρ₂)², instead of the worst case (ρ₁/(ρ₂+ρ₃))² (with ρ₂ = ρ₃ this is ×4) | 83 / 67 |
| ② c = 1 instead of c = 1/(1−c′) = 2 (the gradient pushes *outward* along u, so the reserved half of the drift is not needed) | 41 / 34 |
| ③ Measured mean overshoot instead of the worst-case K: E[τ] = (r² + E[Z_τ² − r²]) / (η²σ²) | **32–38 / 25–29** |
| **Measured E[τ]** (Eq. (1) and isotropic, both starts) | **35–39 / 25–28** |

With the three worst-case terms replaced by measured values, the proof's own identity predicts 36.6 for isotropic noise from the saddle (q = 2), and 36.0 was measured. All 8 rows agree to within ~15%. So the escape mechanism in the proof is correct, and the bound is loose only because of the worst-case constants. Do not present the bound as a prediction of the escape time.

Suggested sentence (§6.2, after "faster than the upper bound predicted by Theorem 3"): "The gap is due to the worst-case constants in the bound: replacing the noise floor (ρ₁/(ρ₂+ρ₃))² by the variance at the saddle (ρ₁/ρ₂)², setting c = 1, and using the measured overshoot, the same identity predicts the measured escape times to within 15% for both noises."

**Optional remark** (after Theorem 3 or in §8.1.2): "Theorem 3 requires only a lower bound on the noise variance along u, so it also covers isotropic noise with σ ≥ ρ₁/(ρ₂+ρ₃). For unbounded (Gaussian) noise, K bounds the expected overshoot rather than the one-step overshoot."

---

## Q4. Figures: what is on each axis, and the new Fig. 2 caption

The professor asked for clearly labelled axes. Every panel of Figs. 1 and 2 now names its x and y axes, and the combined Fig. 2 no longer has a legend: the caption (below) says what each line and marker means. Separate PNGs of every panel are in `final_paper_outputs/figure1/` (fig1a–d, 4 files) and `final_paper_outputs/figure2/` (fig2a–f, 6 files). Each standalone panel has its own title, axes and legend.

### Axes
| Panel | x-axis | y-axis |
|---|---|---|
| 1(a) | iteration n (×10³) | full training loss L(θ_n) (cross-entropy, 50,000 images) |
| 1(b) | iteration n (×10³) | PL ratio R_PL = ‖∇L(θ_n)‖² / 2(L(θ_n) − L*), log scale |
| 1(c), 1(d) | step α along random direction d₁; step β along random direction d₂ | loss L(θ* + αd₁ + βd₂) |
| 2(a), 2(d) | parameter a (tied 4-layer weight) | parameter b |
| 2(b), 2(e) | iteration n + 1 | loss gap L(θ_n) − L* (L* = 0), log scale |
| 2(c), 2(f) | iteration n + 1, log scale | certified bound ψ(θ_n) on the PL ratio (c) / KL ratio (f), log scale |

### Fig. 1 caption (replace)
"Figure 1: Experiment 1, CIFAR-10 (mean over 5 seeds, band = min–max). (a) Full training loss vs. iteration: SGD (blue) stays at ln 10; eq. (1) (orange) escapes at n = 1,500 (dotted line) on every seed. (b) P–L ratio R_PL (eq. (50)) vs. iteration, log scale: ≈ 10⁻⁷ along SGD; at least 0.1 along eq. (1) from n = 3,000 (dashed line). (c, d) Loss L(θ* + αd₁ + βd₂) around the final weights θ* (red dot) along two random filter-normalised directions d₁, d₂ (seed 0): flat for SGD, a curved basin for eq. (1)."

### Fig. 2 caption (replace; the figure itself has no legend)
"Figure 2: Experiment 2, fourth-order degenerate saddle; top row LPLR (q = 2), bottom row LKLR (q = 4, κ = 3/4). Curves are medians over 200 trajectories started at the saddle; bands are interquartile ranges. (a, d) Parameter plane (a, b) over the loss contours: the blue dot is the saddle (0, 0), where every run starts; the black stars are the minima (±1, 0); the red vertical lines bound the certified region D (shaded red); the orange path is one trajectory of eq. (1) and the open red circle marks its handover into D. (b, e) Loss gap L(θ_n) − L* vs. iteration: SGD (blue) stays at the saddle value 0.1; eq. (1) with a constant step (orange) escapes and levels off at a noise floor; eq. (1) with the Robbins–Monro step (purple) keeps decreasing; the dash-dotted line is a log-linear fit to the Robbins–Monro median. (c, f) Certified lower bound ψ(θ_n) on the P–L / K–L ratio for eq. (1) with a constant step, vs. iteration (log scale): it crosses µ (dotted horizontal line) at the median handover time τ_h (solid red vertical line), just before the median escape time τ_esc (dashed vertical line), and stays above µ."

---

## Files behind these numbers
- Exp 1: `final_experiment_1_saddle_escape/raw{,_pl}/E1_smallinit_seed{3,4}.json` (new), figures in `final_paper_outputs/` (combined) and `final_paper_outputs/figure1/`, `figure2/` (one PNG per panel).
- Exp 2: `final_experiment_2_handover_convergence/run_experiment2.py` (corrected formulas), `summary.json` (all constants and per-run numbers).
- Full detail: `results.md`.
