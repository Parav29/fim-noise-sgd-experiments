#!/bin/bash
# Re-runs Final Experiment 1 with the full-batch gradient norm logged (for the PL-ratio panel). Same flags as run_exp1.sh,
# but no landscape (grid_n 1; the landscape panels use raw/). Writes raw_pl/, never over raw/.
set -e
cd "$(dirname "$0")/.."
OUT=final_experiment_1_saddle_escape/raw_pl
mkdir -p "$OUT"
for s in ${SEEDS:-0 1 2 3 4}; do
  python3 fim_noise_sgd.py --pool avg --init_scale 0.1 --lr 0.01 --rho1 1e-7 --rho2 1e-6 --batch_size 128 \
    --epochs 50 --seed $s --grid_n 1 --out "$OUT/E1_smallinit_seed$s.json" > "$OUT/E1_smallinit_seed$s.log" 2>&1
done
