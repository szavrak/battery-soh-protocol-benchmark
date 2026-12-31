"""Nested LOCO CV on the Oxford 3-D feature table (Kadem & Kadem 2026 reproduction).

Outer: leave-one-cell-out, 8 folds. Inner: 10-fold CV on the training cells for
hyperparameter selection. Scaler fit on training cells only. Metrics in % SOH.

Usage:
    python oxford_run_loco.py --features <csv> --seeds 5 -o outputs/oxford_loco.csv
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["efc", "ic_peak", "t_mean"]


def grids(seed):
    """(name, estimator, param grid) — inner 10-fold CV selects within each grid."""
    return [
        ("HistGradientBoosting", HistGradientBoostingRegressor(random_state=seed),
         {"m__max_iter": [200, 500], "m__learning_rate": [0.05, 0.1], "m__max_leaf_nodes": [15, 31]}),
        ("RandomForest", RandomForestRegressor(random_state=seed, n_jobs=-1),
         {"m__n_estimators": [300], "m__max_depth": [None, 8], "m__min_samples_leaf": [1, 3]}),
        ("ExtraTrees", ExtraTreesRegressor(random_state=seed, n_jobs=-1),
         {"m__n_estimators": [300], "m__max_depth": [None, 8], "m__min_samples_leaf": [1, 3]}),
        ("KernelRidge", KernelRidge(kernel="rbf"),
         {"m__alpha": [1e-3, 1e-2, 1e-1, 1.0], "m__gamma": [0.05, 0.2, 0.5, 1.0, 2.0]}),
        ("GaussianProcess",
         GaussianProcessRegressor(
             kernel=ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(1e-2),
             normalize_y=True, random_state=seed),
         {}),
    ]


def add_boosters(items, seed):
    try:
        from lightgbm import LGBMRegressor
        items.append(("LightGBM", LGBMRegressor(random_state=seed, verbose=-1, n_jobs=-1),
                      {"m__n_estimators": [200, 500], "m__learning_rate": [0.05, 0.1],
                       "m__num_leaves": [15, 31]}))
    except ImportError:
        pass
    try:
        from xgboost import XGBRegressor
        items.append(("XGBoost", XGBRegressor(random_state=seed, n_jobs=-1, verbosity=0),
                      {"m__n_estimators": [200, 500], "m__learning_rate": [0.05, 0.1],
                       "m__max_depth": [3, 6]}))
    except ImportError:
        pass
    return items


def metrics(y, p):
    return dict(
        mae=mean_absolute_error(y, p),
        rmse=float(np.sqrt(mean_squared_error(y, p))),
        r2=r2_score(y, p),
        mape=float(np.mean(np.abs((y - p) / y)) * 100.0),
    )


def run(df, target, seeds, flaml_budget, efc_col, only=None):
    feats = [efc_col if f == "efc" else f for f in FEATURES]
    cells = sorted(df.cell.unique())
    rows = []
    for seed in seeds:
        models = add_boosters(grids(seed), seed)
        if only:
            models = [m for m in models if m[0] in only]
        for cell in cells:
            tr, te = df[df.cell != cell], df[df.cell == cell]
            Xtr, ytr = tr[feats].values, tr[target].values
            Xte, yte = te[feats].values, te[target].values
            inner = KFold(n_splits=10, shuffle=True, random_state=seed)

            for name, est, grid in models:
                pipe = Pipeline([("s", StandardScaler()), ("m", est)])
                t0 = time.perf_counter()
                if grid:
                    gs = GridSearchCV(pipe, grid, cv=inner,
                                      scoring="neg_mean_absolute_error", n_jobs=-1)
                    gs.fit(Xtr, ytr)
                    best, params = gs.best_estimator_, gs.best_params_
                else:
                    best, params = pipe.fit(Xtr, ytr), {}
                fit_s = time.perf_counter() - t0
                t0 = time.perf_counter()
                pred = best.predict(Xte)
                pred_s = time.perf_counter() - t0
                rows.append(dict(seed=seed, model=name, test_cell=cell, n_test=len(te),
                                 fit_s=fit_s, pred_ms_per_sample=1000 * pred_s / len(te),
                                 params=str(params), **metrics(yte, pred)))

            if flaml_budget:
                from flaml import AutoML
                sc = StandardScaler().fit(Xtr)
                am = AutoML()
                t0 = time.perf_counter()
                am.fit(sc.transform(Xtr), ytr, task="regression", metric="mae",
                       time_budget=flaml_budget, eval_method="cv", n_splits=10,
                       split_type="uniform", seed=seed, verbose=0, n_jobs=-1)
                fit_s = time.perf_counter() - t0
                t0 = time.perf_counter()
                pred = am.predict(sc.transform(Xte))
                pred_s = time.perf_counter() - t0
                rows.append(dict(seed=seed, model="FLAML", test_cell=cell, n_test=len(te),
                                 fit_s=fit_s, pred_ms_per_sample=1000 * pred_s / len(te),
                                 params=str(am.best_estimator), **metrics(yte, pred)))
            print(f"  seed {seed} fold {cell} done", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--target", default="soh_pct")
    p.add_argument("--efc-col", default="efc")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--flaml-budget", type=int, default=0, help="seconds per LOCO fold; 0 = skip")
    p.add_argument("--models", nargs="*", default=None)
    p.add_argument("-o", "--out", required=True)
    a = p.parse_args()

    df = pd.read_csv(a.features)
    res = run(df, a.target, list(range(a.seeds)), a.flaml_budget, a.efc_col, a.models)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out, index=False)

    per_seed = res.groupby(["model", "seed"])[["mae", "rmse", "r2", "mape"]].mean()
    summary = per_seed.groupby("model").agg(["mean", "std"]).round(4)
    print(summary.to_string())
    print(f"\n-> {a.out}")
