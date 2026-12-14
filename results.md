# Results update (Dec 2026 draft of the paper)

Three items: (1) the experiment code updated to the corrected formulas of the Dec 2026 draft, and the handoff radius recomputed; (2) Experiment 1 rerun with 5 seeds; (3) the Theorem 3 escape-time bound checked against the escape times of Eq. (1) and of isotropic noise.

## 1. Corrected formulas and the handoff radius (Experiment 2)

`final_experiment_2_handover_convergence/run_experiment2.py` now follows the draft's Theorem 4 and Corollary 1. Two things changed in the code:

- **µ condition.** The code used r^{2(p−1)} a ≥ 2µ(ΔL + b), with an extra term b = r^p(|µ_deg|/p! + K_{p+1}). The draft uses ΔL alone: r^{2(p−1)} a ≥ 2µΔL (eq. 43) and r^{p−1}√a ≥ µΔL^κ (eq. 45). The draft's second positivity condition of Theorem 4 (|µ_deg|/p! − K_{p+1} r₀ > 0, strict loss decrease) is now asserted.
- **K_{p+1}** was computed wrongly (remainder divided by |a|⁴ instead of |a|⁵, with float cancellation): 0.252 / 0.400. Correct values: **0.060 / 0.160**, as in the draft's Table 3.

The noise (ρ₁, ρ₂, ρ₃) and the escape radius r come from eq. (21), which did not change. µ is kept at the values that were run, which the draft states lie below the new maximum. So every trajectory and every number in Table 1 and Figs. 2 and 5 is unchanged (rerun checked: all 28 configurations give identical summaries).

| Quantity | q = 2 (PL) | q = 4 (KL, κ = 3/4) |
|---|---|---|
| Escape radius r = r_lin/2 (eq. 21 with equality) | 0.420 | 0.337 |
| K′_p; K_p; K_{p+1} | 0.476; 1.200; **0.060** | 1.187; 2.400; **0.160** |
| a (Thm 4) | 0.360 | 1.440 |
| Loss-decrease positivity \|µ_deg\|/p! − K_{p+1} r | 0.175 > 0 | 0.346 > 0 |
| Largest µ allowed at r (eq. 36 / Cor. 1) | **0.00994** (old formula: 0.00871) | **0.258** (old: 0.240) |
| µ used | 0.00871 | 0.240 |
| **Handoff radius lower bound at the µ used** (eq. 43 / eq. 45) | **0.411** | **0.329** |
| Certified region boundary a_c (ψ = µ) | 0.374 | 0.317 |
| η(ρ₁/(ρ₂+ρ₃))² (noise used) | 0.150 | 0.124 |
| Noise threshold at the µ used (eq. 37 / eq. 46) | 0.137 | 0.112 |

Ordering along the escape direction: a_c (0.374 / 0.317) < handoff radius (0.411 / 0.329) < r (0.420 / 0.337). The radius is admissible, and the noise used is 9–10% above the threshold. Previously µ was set at the old maximum, so the handoff radius equalled r and the noise sat exactly at the threshold. Under the corrected formulas, there is margin on both.

Text in the draft that should change: Section 6.1 says the noise is "set at the handoff thresholds of eq. (37) and eq. (46)". Under the corrected formulas it is set by eq. (21) at r and lies 9–10% above those thresholds (0.150 vs 0.137, 0.124 vs 0.112).

## 2. Theorem 3 escape-time bound vs measured escape times (Eq. (1) and isotropic noise)

200 trajectories per row, constant step η = 0.01, escape τ = first n with |a_n| ≥ r. Bound (Thm 3, N = 0, c = 2): 331 (q = 2), 269 (q = 4). The isotropic control uses ξ ~ N(0, σ²I) with σ = ρ₁/ρ₂.

| Destination | Start | Noise | E[τ] | median τ | 95th pct | max τ | E[τ] / bound | Trajectories with τ > bound |
|---|---|---|---|---|---|---|---|---|
| PL (q = 2) | saddle | Eq. (1) | 35.9 | 24 | 99 | 151 | 0.108 | 0 % |
| PL (q = 2) | saddle | isotropic | 36.0 | 27 | 86 | 265 | 0.109 | 0 % |
| PL (q = 2) | near | Eq. (1) | 35.0 | 26 | 89 | 174 | 0.105 | 0 % |
| PL (q = 2) | near | isotropic | 38.7 | 30.5 | 90 | 222 | 0.117 | 0 % |
| KL (q = 4) | saddle | Eq. (1) | 27.5 | 21 | 71 | 161 | 0.102 | 0 % |
| KL (q = 4) | saddle | isotropic | 25.8 | 18 | 80 | 128 | 0.096 | 0 % |
| KL (q = 4) | near | Eq. (1) | 25.3 | 19.5 | 59 | 133 | 0.094 | 0 % |
| KL (q = 4) | near | isotropic | 27.3 | 20.5 | 66 | 115 | 0.102 | 0 % |

Robbins–Monro step (not covered by Thm 3, which is for a constant step): E[τ] = 38.0 / 38.6 (PL, Eq. (1) / iso) and 29.4 / 26.8 (KL), so the same within noise.

**Is the bound real (not vacuous)?** The bound is 9–10× the measured mean because it uses the worst-case noise variance (ρ₁/(ρ₂+ρ₃))², reached where g² = ρ₃ at the edge of the r-slab. Near the saddle, where trajectories spend most of their time, both noises have variance (ρ₁/ρ₂)², 4× larger. With that variance in the same formula (same c, r, K), the bound is **83 (q = 2) / 67 (q = 4)**. The measured E[τ] is **38–47 %** of it for every row of the table (both noises, both starts). So the bound has the right order of magnitude, and it also orders the two cases correctly: it is 19% lower for q = 4, and the measured escape is 25–30% shorter. As an expectation bound, it is still exceeded by single trajectories: 3.5–9.5% of them have τ above 83 / 67.

**Overshoot K.** The bound uses K = (r + η(√ρ₃ + ρ₁/ρ₂))² − r², the largest one-step overshoot of Z² past r² (0.0717 / 0.0529). Measured, Z_τ² − r²:
- Eq. (1): mean 0.012–0.015, max 0.025–0.035. That is always below K, as it must be, because Υ_n is bounded.
- Isotropic: mean 0.026–0.048 (below K), max 0.12–0.30 (**above** K). Gaussian noise is unbounded, so K is not an almost-sure overshoot bound for it. Only the mean overshoot (what the Doob argument actually uses) stays below K. Thm 3 applies to the isotropic control only in this expected-overshoot sense.

**Summary.** Both noises escape in the time Thm 3 predicts, and equally fast. The difference between them is not the escape time but what happens after handover: isotropic noise keeps leaving D and its loss floor is 6–8× higher (Exp 2 README, outcome table).

## 3. Experiment 1 with 5 seeds

Seeds 3 and 4 added (same flags, `SEEDS="3 4" ./final_experiment_1_saddle_escape/run_exp1_pl.sh`; seeds 0–2 are the original runs, untouched). Figs. 1, 4 and the gap-vs-epochs plot are remade from all 5 seeds (mean, band = min–max). Seeds 3–4 have no loss landscape (only seed 0 has one, as before).

| Seed | SGD final loss | SGD largest \|L − ln 10\| | SGD median R_PL | Eq. (1) escape iteration | Eq. (1) final loss | Eq. (1) min R_PL, n ≥ 3,000 | Eq. (1) median R_PL, n ≥ 3,000 |
|---|---|---|---|---|---|---|---|
| 0 | 2.30258 | 5.4·10⁻⁶ | 8.2·10⁻⁸ | 1,500 | 0.9586 | 0.170 | 0.83 |
| 1 | 2.30258 | 7.6·10⁻⁶ | 7.9·10⁻⁸ | 1,500 | 0.9508 | 0.143 | 0.85 |
| 2 | 2.30258 | 7.4·10⁻⁶ | 8.6·10⁻⁸ | 1,500 | 0.9444 | 0.159 | 0.85 |
| 3 (new) | 2.30259 | 6.3·10⁻⁶ | 8.2·10⁻⁸ | 1,500 | 0.9224 | **0.105** | 0.78 |
| 4 (new) | 2.30258 | 8.1·10⁻⁶ | 7.2·10⁻⁸ | 1,500 | 0.9673 | 0.145 | 0.92 |
| **5 seeds** | **2.30258** | ≤ 8.1·10⁻⁶ | ~10⁻⁷ | **1,500 (all)** | **0.9487** (0.922–0.967) | **0.105** | **0.85** |

Old (3 seeds) → new (5 seeds): escape iteration 1,500 → 1,500; final loss 0.951 → 0.949; min R_PL from n = 3,000: 0.14 → **0.105**; median ≈ 0.8 → 0.85.

**Text in the paper that changes:** "mean over 3 seeds" → 5 seeds (Fig. 1 caption, Section 6.1 "across three random seeds", Table 2 "Seeds s ∈ {0, 1, 2}" → {0, …, 4}); "remains at least 0.14 for all n ≥ 3,000" → "at least 0.1" (Section 6.2 and Fig. 1 caption). The conclusion is unchanged: R_PL rises by about seven orders of magnitude over SGD's ~10⁻⁷ and stays bounded away from zero on every seed. Fig. 3 (noise-free GD check) is a seed-0 experiment and does not change.
