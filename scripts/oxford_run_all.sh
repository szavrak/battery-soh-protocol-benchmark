#!/bin/bash
# Full Oxford / Kadem & Kadem reproduction queue. Sequential: FLAML's 900 s budget is only
# meaningful without CPU contention.
set -e
cd "$(dirname "$0")/.."
D=~/battery-data/oxford/derived
O=outputs/oxford
mkdir -p "$O"
export PYTHONWARNINGS=ignore

python3 scripts/oxford_build_features.py --sg-window 11 --sg-poly 3 -o "$D/oxford_features_sg11p3.csv"

# 1-2: sklearn baselines, 5 seeds, both target definitions (SG 11/3 = pre-declared default)
python3 scripts/oxford_run_loco.py --features "$D/oxford_features_sg11p3.csv" \
    --target soh_pct --seeds 5 -o "$O/loco_c1dc_sg11.csv"
python3 scripts/oxford_run_loco.py --features "$D/oxford_features_sg11p3.csv" \
    --target soh_pct_ocvch --seeds 5 -o "$O/loco_ocvch_sg11.csv"

# 3-4: early-life variant, N in {8,16,23}
python3 scripts/oxford_early_life.py --features "$D/oxford_features_sg11p3.csv" \
    --target soh_pct --seeds 5 --models RandomForest ExtraTrees HistGradientBoosting \
    -o "$O/early_c1dc"
python3 scripts/oxford_early_life.py --features "$D/oxford_features_sg11p3.csv" \
    --target soh_pct_ocvch --seeds 5 --models RandomForest ExtraTrees HistGradientBoosting \
    -o "$O/early_ocvch"

# 5-6: FLAML at the paper's 900 s budget, 1 seed (8 x 900 s per target)
python3 scripts/oxford_run_loco.py --features "$D/oxford_features_sg11p3.csv" \
    --target soh_pct --seeds 1 --flaml-budget 900 --models FLAML_ONLY \
    -o "$O/flaml_c1dc_sg11.csv"
python3 scripts/oxford_run_loco.py --features "$D/oxford_features_sg11p3.csv" \
    --target soh_pct_ocvch --seeds 1 --flaml-budget 900 --models FLAML_ONLY \
    -o "$O/flaml_ocvch_sg11.csv"
echo "ALL DONE"
