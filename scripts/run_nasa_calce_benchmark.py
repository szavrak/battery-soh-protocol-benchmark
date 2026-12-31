"""Nested-LOCO SOH benchmark on NASA PCoE and CALCE CS2.

Tests whether per-cell variance exceeds between-method variance, as on Oxford. Outer loop is leave-one-cell-out; the inner loop is a
CELL-GROUPED split over the training cells only. Metrics are in SOH percentage
units. 5 seeds.

The sequence-model machinery is imported from `run_dl_sweep.py` (the Oxford
sweep) so the two datasets are scored by literally the same training code; only
the fold bookkeeping is re-derived, because that script hard-codes Oxford's 8
cells.

Stages
    sgsweep  Savitzky-Golay window / IC-variant sensitivity, trees, 1 seed
    tab      RandomForest / ExtraTrees / HistGB / LightGBM / XGBoost / Ridge
    dl       MLP + GRU / LSTM / TCN / Transformer at k = 5
    collect  merge parts into the reported tables

Usage
    python scripts/run_nasa_calce_benchmark.py --dataset nasa4 --stage tab
    python scripts/run_nasa_calce_benchmark.py --dataset nasa4 --stage dl --model GRU --limit 0
    python scripts/run_nasa_calce_benchmark.py --dataset nasa4 --stage collect
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "src"))
sys.path.insert(0, str(HERE))
import run_dl_sweep as dls  # noqa: E402  (fit / predict / scale / cell_seqs / metrics)

DERIVED = {"nasa": Path.home() / "battery-data/nasa/derived",
           "calce": Path.home() / "battery-data/calce/derived"}

# Pre-declared row validity rule, applied identically to both datasets:
# a usable row has a finite IC peak and an SOH inside a physical band. Values
# below 30 % are the "unexplained very low capacity" runs the NASA READMEs warn
# about; values above 110 % of rated are measurement artefacts.
SOH_LO, SOH_HI = 30.0, 110.0
MIN_ROWS_PER_CELL = 25

NASA4 = ["B0005", "B0006", "B0007", "B0018"]
# room-temperature (24 C) NASA cells; the 4/43/44 C groups are a different
# operating point and are kept out of the homogeneous populations.
NASA_RT = NASA4 + ["B0025", "B0026", "B0027", "B0028", "B0033", "B0034", "B0036"]

TAB_NAMES = {"RandomForest", "ExtraTrees", "HistGradientBoosting", "LightGBM",
             "XGBoost", "Ridge", "RF-default"}


# ---------------------------------------------------------------- data

def load(dataset, ic_col=None, efc_col="efc"):
    """(dataframe, feature list). `ic_peak` is renamed from the chosen variant."""
    if dataset.startswith("nasa"):
        df = pd.read_csv(DERIVED["nasa"] / "nasa_features.csv")
        df = df[df.cell.isin(NASA4 if dataset == "nasa4" else NASA_RT)]
        feats = ["efc", "ic_peak", "t_mean"]
        ic = ic_col or "ic_v_w21"
    else:
        df = pd.read_csv(DERIVED["calce"] / "calce_features.csv")
        feats = ["efc", "ic_peak"]          # no temperature channel in the CS2 export
        ic = ic_col or "ic_v_w21"
    df = df.rename(columns={ic: "ic_peak"})
    if efc_col != "efc":
        df = df.drop(columns=["efc"]).rename(columns={efc_col: "efc"})
    df = df[df.soh_pct.between(SOH_LO, SOH_HI)].dropna(subset=feats)
    keep = df.groupby("cell").size()
    df = df[df.cell.isin(keep[keep >= MIN_ROWS_PER_CELL].index)]
    return df.sort_values(["cell", "cycle"]).reset_index(drop=True), feats


def inner_split(tr_cells, seed):
    """Cell-grouped inner validation: ~25 % of the training cells, rotated by seed."""
    n = len(tr_cells)
    nv = max(1, round(0.25 * n))
    start = (nv * seed) % n
    val = [tr_cells[(start + j) % n] for j in range(nv)]
    return [c for c in tr_cells if c not in val], val


# ---------------------------------------------------------------- tabular

def tab_models(seed):
    m = [
        ("RandomForest", RandomForestRegressor(random_state=seed, n_jobs=1),
         {"m__n_estimators": [300], "m__max_depth": [None, 8], "m__min_samples_leaf": [1, 3]}),
        ("ExtraTrees", ExtraTreesRegressor(random_state=seed, n_jobs=1),
         {"m__n_estimators": [300], "m__max_depth": [None, 8], "m__min_samples_leaf": [1, 3]}),
        ("HistGradientBoosting", HistGradientBoostingRegressor(random_state=seed),
         {"m__max_iter": [200, 500], "m__learning_rate": [0.05, 0.1],
          "m__max_leaf_nodes": [15, 31]}),
        ("Ridge", Ridge(), {"m__alpha": [1e-3, 1e-2, 1e-1, 1.0, 10.0]}),
    ]
    try:
        from lightgbm import LGBMRegressor
        m.append(("LightGBM", LGBMRegressor(random_state=seed, verbose=-1, n_jobs=1),
                  {"m__n_estimators": [200, 500], "m__learning_rate": [0.05, 0.1],
                   "m__num_leaves": [15, 31]}))
    except ImportError:
        pass
    try:
        from xgboost import XGBRegressor
        m.append(("XGBoost", XGBRegressor(random_state=seed, n_jobs=1, verbosity=0),
                  {"m__n_estimators": [200, 500], "m__learning_rate": [0.05, 0.1],
                   "m__max_depth": [3, 6]}))
    except ImportError:
        pass
    # untuned control: sklearn defaults, no inner search at all
    m.append(("RF-default", RandomForestRegressor(random_state=seed, n_jobs=1), {}))
    return m


def run_tabular(df, feats, seeds, inner="group", only=None, train_limit=None):
    cells = sorted(df.cell.unique())
    per_cell = {c: g.sort_values("cycle").reset_index(drop=True) for c, g in df.groupby("cell")}
    rows = []
    for seed in seeds:
        models = tab_models(seed)
        if only:
            models = [m for m in models if m[0] in only]
        for cell in cells:
            tr_cells = [c for c in cells if c != cell]
            tr = pd.concat([per_cell[c].iloc[:train_limit] if train_limit else per_cell[c]
                            for c in tr_cells])
            te = per_cell[cell]
            Xtr, ytr, gtr = tr[feats].values, tr.soh_pct.values, tr.cell.values
            Xte, yte = te[feats].values, te.soh_pct.values
            cv = (GroupKFold(n_splits=min(5, len(tr_cells))) if inner == "group"
                  else KFold(n_splits=10, shuffle=True, random_state=seed))
            for name, est, grid in models:
                pipe = Pipeline([("s", StandardScaler()), ("m", est)])
                t0 = time.perf_counter()
                if grid:
                    gs = GridSearchCV(pipe, grid, cv=cv,
                                      scoring="neg_mean_absolute_error", n_jobs=1)
                    gs.fit(Xtr, ytr, groups=gtr if inner == "group" else None)
                    best, params = gs.best_estimator_, gs.best_params_
                else:
                    best, params = pipe.fit(Xtr, ytr), {}
                pred = best.predict(Xte)
                rows.append(dict(model=name, k=1, seed=seed, cell=cell, n_test=len(te),
                                 fit_s=time.perf_counter() - t0, params=str(params),
                                 **dls.metrics(yte, pred)))
            print(f"  seed {seed} fold {cell} done", flush=True)
    return pd.DataFrame(rows)


def run_tabular_preds(df, feats, seeds, only, train_limit=None):
    """Same protocol but returns per-point predictions, for the shared collector."""
    cells = sorted(df.cell.unique())
    per_cell = {c: g.sort_values("cycle").reset_index(drop=True) for c, g in df.groupby("cell")}
    out = []
    for seed in seeds:
        models = [m for m in tab_models(seed) if m[0] in only]
        for cell in cells:
            tr_cells = [c for c in cells if c != cell]
            tr = pd.concat([per_cell[c].iloc[:train_limit] if train_limit else per_cell[c]
                            for c in tr_cells])
            te = per_cell[cell]
            Xtr, ytr, gtr = tr[feats].values, tr.soh_pct.values, tr.cell.values
            cv = GroupKFold(n_splits=min(5, len(tr_cells)))
            for name, est, grid in models:
                pipe = Pipeline([("s", StandardScaler()), ("m", est)])
                t0 = time.perf_counter()
                if grid:
                    gs = GridSearchCV(pipe, grid, cv=cv, scoring="neg_mean_absolute_error",
                                      n_jobs=1).fit(Xtr, ytr, groups=gtr)
                    best = gs.best_estimator_
                else:
                    best = pipe.fit(Xtr, ytr)
                pred = best.predict(te[feats].values)
                out.append(pd.DataFrame(dict(
                    model=name, k=1, seed=seed, cell=cell,
                    point_idx=np.arange(len(te)), y=te.soh_pct.values, pred=pred,
                    params=0, hidden=0, lr=0.0, epochs=0,
                    train_s=time.perf_counter() - t0)))
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- sequence models

def run_seq(name, k, df, seeds, train_limit=None):
    """LOCO x seeds for one (model, k), reusing run_dl_sweep's fit/predict/scale."""
    cells = sorted(df.cell.unique())
    per_cell = {c: g.sort_values("cycle").reset_index(drop=True) for c, g in df.groupby("cell")}
    full = {c: dls.cell_seqs(r, k) for c, r in per_cell.items()}
    short = ({c: dls.cell_seqs(r.iloc[:train_limit], k) for c, r in per_cell.items()}
             if train_limit else full)

    rows = []
    for seed in seeds:
        for test_cell in cells:
            tr_cells = [c for c in cells if c != test_cell]
            inner, val_cells = inner_split(tr_cells, seed)
            if min(len(short[c][1]) for c in inner + val_cells) == 0:
                continue                       # no windows survive this k / truncation
            Xi, yi = dls.stack(short, inner)
            Xv, yv = dls.stack(short, val_cells)
            (si, sv), (ym, ys) = dls.scale(Xi, yi, (Xv, yv))

            best = None
            for lr, hidden in dls.CONFIGS:
                _, ep, vmae, _ = dls.fit(name, si[0], si[1], sv[0], sv[1], ym, ys,
                                         lr, hidden, seed)
                if best is None or vmae < best[0]:
                    best = (vmae, lr, hidden, ep)
            _, lr, hidden, ep = best

            Xt, yt = dls.stack(short, tr_cells)
            Xe, ye, pidx = full[test_cell]
            (st, se), (ym, ys) = dls.scale(Xt, yt, (Xe, ye))
            model, _, _, secs = dls.fit(name, st[0], st[1], None, None, ym, ys, lr, hidden,
                                        seed, fixed_epochs=max(ep, 5))
            pred = dls.predict(model, se[0], ym, ys)
            rows.append(pd.DataFrame(dict(
                model=name, k=k, seed=seed, cell=test_cell, point_idx=pidx,
                y=ye, pred=pred, params=dls.n_params(model), hidden=hidden, lr=lr,
                epochs=max(ep, 5), train_s=secs)))
            print(f"  {name} k={k} N={train_limit or 0} seed {seed} fold {test_cell}",
                  flush=True)
    return pd.concat(rows, ignore_index=True) if rows else None


# ---------------------------------------------------------------- SG sweep

def sg_sweep(dataset, seeds):
    raw_cols = [c for c in pd.read_csv(
        DERIVED["nasa" if dataset.startswith("nasa") else "calce"] /
        ("nasa_features.csv" if dataset.startswith("nasa") else "calce_features.csv"),
        nrows=1).columns if c.startswith("ic_")]
    rows = []
    for col in raw_cols:
        df, feats = load(dataset, ic_col=col)
        r = run_tabular(df, feats, seeds, only=["RandomForest", "ExtraTrees",
                                                "HistGradientBoosting"])
        avg = r.groupby(["model", "seed"])[["mae"]].mean().groupby("model").mean()
        rows.append(dict(ic_col=col, n_rows=len(df), n_cells=df.cell.nunique(),
                         **{m: float(avg.loc[m, "mae"]) for m in avg.index},
                         best=float(avg.mae.min())))
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["nasa4", "nasart", "calce"])
    ap.add_argument("--stage", required=True,
                    choices=["sgsweep", "tab", "dl", "collect"])
    ap.add_argument("--model")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--inner", default="group", choices=["group", "kfold"])
    ap.add_argument("--ic-col")
    ap.add_argument("--efc-col", default="efc")
    ap.add_argument("--out-dir", default="outputs")
    a = ap.parse_args()

    seeds = list(range(a.seeds))
    out = Path(a.out_dir)
    out.mkdir(exist_ok=True)
    parts = DERIVED["nasa" if a.dataset.startswith("nasa") else "calce"] / f"parts_{a.dataset}"
    parts.mkdir(parents=True, exist_ok=True)

    if a.stage == "sgsweep":
        sg_sweep(a.dataset, [0]).to_csv(out / f"{a.dataset}_sg_sweep.csv", index=False)
        return

    df, feats = load(a.dataset, a.ic_col, a.efc_col)
    dls.FEATURES = feats
    print(f"{a.dataset}: {len(df)} rows, {df.cell.nunique()} cells, features {feats}")

    if a.stage == "tab":
        r = run_tabular(df, feats, seeds, inner=a.inner)
        tag = "" if a.inner == "group" else f"_{a.inner}"
        if a.efc_col != "efc":
            tag += f"_{a.efc_col}"
        if a.ic_col:
            tag += f"_{a.ic_col}"
        r.to_csv(out / f"{a.dataset}_tabular{tag}.csv", index=False)
        s = (r.groupby(["model", "seed"])[["mae", "rmse", "r2", "mape"]].mean()
             .groupby("model").agg(["mean", "std"]).round(4))
        print(s.to_string())
        return

    if a.stage == "dl":
        suffix = "" if a.efc_col == "efc" else f"_{a.efc_col}"
        f = parts / f"{a.model}_k{a.k}_N{a.limit}{suffix}.csv"
        if f.exists():
            print(f"skip {f.name}")
            return
        t0 = time.perf_counter()
        if a.model in TAB_NAMES:
            p = run_tabular_preds(df, feats, seeds, [a.model], a.limit or None)
        elif a.model == "MLP":
            p = run_seq("MLP", 1, df, seeds, a.limit or None)
        else:
            p = run_seq(a.model, a.k, df, seeds, a.limit or None)
        if p is None:
            print(f"{f.name}: NO SEQUENCES AVAILABLE")
            return
        p.to_csv(f, index=False)
        print(f"{f.name}: {time.perf_counter() - t0:.1f}s")
        return

    # collect
    def load_parts(N):
        fs = sorted(parts.glob(f"*_N{N}.csv"))   # suffixed sensitivity parts excluded
        if not fs:
            return None, []
        return pd.concat([pd.read_csv(x) for x in fs], ignore_index=True), fs

    preds, fs = load_parts(0)
    agg, cellm = dls.summarise(preds, tag="native")
    agg.to_csv(out / f"{a.dataset}_loco_full.csv", index=False)
    cellm.to_csv(out / f"{a.dataset}_loco_percell.csv", index=False)
    print(f"full: {len(fs)} parts")
    print(agg.sort_values("mae_mean").to_string(index=False))

    early = []
    for N in EARLY_N[a.dataset]:
        p, fs = load_parts(N)
        if p is None:
            continue
        s, _ = dls.summarise(p, tag="native")
        s.insert(0, "N", N)
        early.append(s)
        print(f"--- N={N} ({len(fs)} parts)")
        print(s.sort_values("mae_mean").to_string(index=False))
    if early:
        pd.concat(early, ignore_index=True).to_csv(out / f"{a.dataset}_earlylife.csv",
                                                   index=False)


# ~10 / 20 / 30 % of the typical cell length in each population
EARLY_N = {"nasa4": [16, 33, 50], "nasart": [16, 33, 50], "calce": [90, 180, 270]}

if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
