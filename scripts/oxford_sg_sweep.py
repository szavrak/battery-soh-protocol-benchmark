"""Sensitivity of the LOCO reproduction to the undocumented Savitzky-Golay choice.

The paper states an SG filter is applied to voltage before differentiation but gives no
half-width or polynomial order. Sweep both, with a fixed cheap model set, 1 seed.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from oxford_build_features import build, clean  # noqa: E402
from oxford_run_loco import run  # noqa: E402

DERIVED = Path.home() / "battery-data/oxford/derived"
MODELS = ["RandomForest", "ExtraTrees", "HistGradientBoosting"]

rows = []
for w, p in [(5, 2), (5, 3), (9, 2), (9, 3), (11, 3), (15, 3), (21, 3), (31, 3), (51, 3)]:
    df = clean(build(w, p))
    df.to_csv(DERIVED / f"oxford_features_sg{w}p{p}.csv", index=False)
    for target, efc in [("soh_pct", "efc"), ("soh_pct_ocvch", "efc"), ("soh_pct", "efc_drive")]:
        r = run(df, target, [0], 0, efc, MODELS)
        agg = r.groupby("model")[["mae", "rmse"]].mean()
        for m, v in agg.iterrows():
            rows.append(dict(sg_window=w, sg_poly=p, target=target, efc=efc, model=m,
                             mae=v.mae, rmse=v.rmse,
                             best_cell_mae=r[r.model == m].mae.min(),
                             worst_cell_mae=r[r.model == m].mae.max()))
    print(f"sg({w},{p}) done", flush=True)

out = pd.DataFrame(rows)
out.to_csv(DERIVED / "sg_sweep.csv", index=False)
print(out.pivot_table(index=["sg_window", "sg_poly"], columns=["target", "efc", "model"],
                      values="mae").round(3).to_string())
