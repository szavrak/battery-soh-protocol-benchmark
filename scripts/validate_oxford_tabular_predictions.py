"""Reconstruct Oxford tabular predictions and add a grouped-inner sensitivity run.

Keeps original summaries, features and neural prediction parts read-only. The replay
uses published saved fold configurations; the sensitivity run uses the original grids
with the same two-cell validation rotation as the stored neural runs.
"""
import ast
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from oxford_run_loco import add_boosters, grids, metrics

FEATURES = ["efc", "ic_peak", "t_mean"]
MODELS = {"RandomForest", "ExtraTrees", "HistGradientBoosting", "XGBoost", "LightGBM"}
OUT = ROOT / "outputs/validation"


def pipeline(estimator, params):
    estimator = clone(estimator)
    if "n_jobs" in estimator.get_params():
        estimator.set_params(n_jobs=1)
    return Pipeline([("s", StandardScaler()), ("m", estimator)]).set_params(**params)


def main():
    source = Path.home() / "battery-data/oxford/derived/oxford_features_sg11p3.csv"
    original = ROOT / "outputs/oxford/loco_c1dc_sg11.csv"
    df = pd.read_csv(source).sort_values(["cell", "cycle"]).reset_index(drop=True)
    saved = pd.read_csv(original)
    assert len(df) == 518 and df.cell.nunique() == 8
    saved = saved[saved.model.isin(MODELS)]
    assert len(saved) == 200 and saved.seed.nunique() == 5
    OUT.mkdir(exist_ok=True)
    cells = sorted(df.cell.unique())
    rows = []
    checks = []
    configurations = []
    for seed in range(5):
        available = {name: (estimator, grid) for name, estimator, grid in add_boosters(grids(seed), seed)}
        for name in sorted(MODELS):
            estimator, grid = available[name]
            for held in cells:
                tr = df[df.cell != held]
                te = df[df.cell == held]
                tr_cells = [c for c in cells if c != held]
                v0 = (2 * seed) % 7
                val_cells = [tr_cells[v0], tr_cells[(v0 + 1) % 7]]
                fit = tr[~tr.cell.isin(val_cells)]
                val = tr[tr.cell.isin(val_cells)]
                record = saved[(saved.seed == seed) & (saved.model == name) & (saved.test_cell == held)]
                assert len(record) == 1
                record = record.iloc[0]
                replay_params = ast.literal_eval(record.params)
                replay = pipeline(estimator, replay_params).fit(tr[FEATURES].to_numpy(), tr.soh_pct)
                prediction = replay.predict(te[FEATURES].to_numpy())
                replay_metrics = metrics(te.soh_pct.to_numpy(), prediction)
                for metric, value in replay_metrics.items():
                    error = abs(value - record[metric])
                    checks.append(dict(model=name, seed=seed, cell=held, metric=metric,
                                       stored=record[metric], replay=value, absolute_difference=error))
                    assert error < 1e-6, (name, seed, held, metric, error)
                for arm, pred in [("saved_config_replay", prediction)]:
                    rows.append(pd.DataFrame(dict(arm=arm, model=name, k=1, seed=seed,
                                                  cell=held, point_idx=np.arange(len(te)),
                                                  y=te.soh_pct.to_numpy(), pred=pred)))
                best = None
                for candidate in ParameterGrid(grid):
                    model = pipeline(estimator, candidate).fit(fit[FEATURES].to_numpy(), fit.soh_pct)
                    pred = model.predict(val[FEATURES].to_numpy())
                    loss = float(np.mean(np.abs(pred - val.soh_pct)))
                    if best is None or loss < best[0]:
                        best = (loss, candidate)
                model = pipeline(estimator, best[1]).fit(tr[FEATURES].to_numpy(), tr.soh_pct)
                pred = model.predict(te[FEATURES].to_numpy())
                rows.append(pd.DataFrame(dict(arm="grouped_inner", model=name, k=1, seed=seed,
                                              cell=held, point_idx=np.arange(len(te)),
                                              y=te.soh_pct.to_numpy(), pred=pred)))
                configurations.append(dict(model=name, seed=seed, cell=held,
                                           validation_cells="|".join(val_cells),
                                           validation_mae_pp=best[0], n_candidates=len(ParameterGrid(grid)),
                                           params=json.dumps(best[1], sort_keys=True)))
            print(f"Oxford replay + grouped sensitivity: seed {seed}, {name}", flush=True)
    predictions = pd.concat(rows, ignore_index=True)
    predictions.to_csv(OUT / "oxford_tabular_predictions.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "oxford_replay_checks.csv", index=False)
    pd.DataFrame(configurations).to_csv(OUT / "oxford_grouped_configurations.csv", index=False)
    provenance = dict(
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_files=[dict(path=str(p).replace(str(ROOT) + '/', '').replace(str(Path.home()) + '/', '~/'), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                     for p in [source, original, ROOT / "scripts/oxford_run_loco.py"]],
        arm_definitions={
            "saved_config_replay": "refit all 7 training cells at original saved settings; no new selection",
            "grouped_inner": "original grids; two validation cells rotated as neural runs; refit all 7"},
        no_held_out_cell_in_selection=True, n_jobs=1)
    (OUT / "oxford_tabular_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print("Replay fidelity: all 800 saved fold/metric values reproduced within 1e-6.")


if __name__ == "__main__":
    main()
