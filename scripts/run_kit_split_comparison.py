"""Sibling-leakage demonstration on KIT: leave-one-cell-out vs leave-one-protocol-out.

DELIBERATELY LEAKY CONTROL. The leave-one-cell-out (LOCO) split keeps the two siblings of the
held-out cell in training; it exists only to measure how much that changes the error. It is never a
benchmark result.

For each held-out protocol, configuration selection is identical for both splits and never sees the
held-out protocol (the inner rotation of run_kit_benchmark.py). Then:
  LOPO: one fit on the 75 other protocols, scored on all three replicates (reproduces the benchmark);
  LOCO: three fits, each on the 75 other protocols plus two siblings, scored on the third replicate.
Feature set A, tabular learners, MAE in SOH percentage points, protocol-balanced.

Usage:
    python run_kit_split_comparison.py --model XGBoost --seed 0
    python run_kit_split_comparison.py --collect
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_kit_benchmark import DER, OUT, TAB_CONFIGS, inner_split, load, make_tab  # noqa: E402

PARTS = DER / "split_comparison"


def run(name, seed):
    tab, feats = load("A")
    X = tab[feats].to_numpy(np.float64)
    y = tab.soh.to_numpy(np.float64)
    pid, cell = tab.parameter_id.to_numpy(), tab.cell.to_numpy()
    prot = sorted(tab.parameter_id.unique())
    rows = []
    for held in prot:
        tr = [p for p in prot if p != held]
        inner, val = inner_split(tr, seed)
        mi, mv = np.isin(pid, inner), np.isin(pid, val)
        scores = [np.mean(np.abs(make_tab(name, cfg, seed).fit(X[mi], y[mi]).predict(X[mv]) - y[mv]))
                  for cfg in TAB_CONFIGS[name]]
        cfg = TAB_CONFIGS[name][int(np.argmin(scores))]
        mt, me = np.isin(pid, tr), pid == held
        pred = make_tab(name, cfg, seed).fit(X[mt], y[mt]).predict(X[me])
        rows.append(pd.DataFrame(dict(split="LOPO", cell=cell[me], y=y[me], pred=pred)))
        for c in np.unique(cell[me]):
            mt_c, me_c = mt | (me & (cell != c)), cell == c
            pred = make_tab(name, cfg, seed).fit(X[mt_c], y[mt_c]).predict(X[me_c])
            rows.append(pd.DataFrame(dict(split="LOCO", cell=c, y=y[me_c], pred=pred)))
        print(f"{name} seed {seed} protocol {held} done", flush=True)
    out = pd.concat(rows, ignore_index=True).assign(model=name, seed=seed)
    out["parameter_id"] = out.cell.map(dict(zip(cell, pid)))
    PARTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(PARTS / f"{name}_s{seed}.csv", index=False)


def collect():
    d = pd.concat([pd.read_csv(f) for f in sorted(PARTS.glob("*_s*.csv"))], ignore_index=True)
    d["ae"] = (d.pred - d.y).abs() * 100
    # protocol MAE over its rows, then mean over protocols, per seed (as in run_kit_benchmark.py)
    per_prot = d.groupby(["model", "split", "seed", "parameter_id"]).ae.mean()
    per_seed = per_prot.groupby(["model", "split", "seed"]).mean().unstack("split")
    per_seed["ratio"] = per_seed.LOPO / per_seed.LOCO
    summary = per_seed.groupby("model").agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    wide = per_prot.groupby(["model", "split", "parameter_id"]).mean().unstack("split")
    summary["protocols_loco_lower"] = (wide.LOCO < wide.LOPO).groupby("model").sum()
    summary["n_seeds"] = per_seed.groupby("model").size()
    summary.to_csv(OUT / "kit_split_comparison.csv")
    wide.to_csv(OUT / "kit_split_comparison_per_protocol.csv")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["XGBoost", "HistGradientBoosting"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--collect", action="store_true")
    a = ap.parse_args()
    collect() if a.collect else run(a.model, a.seed)
