"""Train-mean (dummy) LOCO baselines for Oxford / NASA-4 / NASA-RT / CALCE, plus a
dispersion table extracted from the already-stored per-cell/per-seed benchmark artefacts.

Gives NASA-4, NASA-RT and CALCE the same trivial baseline that Oxford has.

Nothing is retrained. The only thing fitted here is the dummy predictor
(the mean of the training folds' SOH targets), under the identical LOCO protocol the
learned models were scored with: same folds, same row set, same metric code
(`run_dl_sweep.metrics`), same fold-average-then-seed-aggregate order.

Oxford is recomputed as a fidelity control: `outputs/dl_loco_full.csv` already has a
`Mean` row (5.560972053591813). If this script reproduces it, the method is validated for
the three datasets that lack one.

Usage
    OMP_NUM_THREADS=1 python3 scripts/compute_dummy_baselines.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import run_dl_sweep as dls                     # noqa: E402  (metrics)
import run_nasa_calce_benchmark as ncb         # noqa: E402  (identical row-validity rule + loaders)

OUT = ROOT / "outputs"
OXFORD_FEATURES = Path.home() / "battery-data/oxford/derived/oxford_features_sg11p3.csv"
OXFORD_SHIPPED_MEAN_MAE = 5.560972053591813    # dl_loco_full.csv, subset=native, model=Mean
SEEDS = [0, 1, 2, 3, 4]
TARGET = "soh_pct"

# Values from an earlier result table, recomputed here as a check.
EARLIER_TABLE = {"nasa4": 8.597, "nasart": 9.601, "calce": 14.342}


def load_dataset(name):
    """(dataframe, cells) under the exact row set each benchmark used."""
    if name == "oxford":
        df = pd.read_csv(OXFORD_FEATURES)
    else:
        df, _ = ncb.load(name)
    return df, sorted(df.cell.unique())


def dummy_percell(df, cells, variant):
    """LOCO train-mean predictor. One row per (cell, variant); seed-invariant."""
    per_cell = {c: g.sort_values("cycle").reset_index(drop=True) for c, g in df.groupby("cell")}
    rows = []
    for cell in cells:
        tr_cells = [c for c in cells if c != cell]
        yte = per_cell[cell][TARGET].to_numpy()
        if variant == "pooled_row_mean":            # the Oxford `Mean` construction
            mu = np.concatenate([per_cell[c][TARGET].to_numpy() for c in tr_cells]).mean()
        elif variant == "cell_mean_of_means":       # cell-balanced alternative
            mu = np.mean([per_cell[c][TARGET].to_numpy().mean() for c in tr_cells])
        elif variant == "all_cells_leaky":          # invalid control: held-out cell included
            mu = np.concatenate([per_cell[c][TARGET].to_numpy() for c in cells]).mean()
        pred = np.full(len(yte), mu)
        rows.append(dict(variant=variant, cell=cell, n_test=len(yte),
                         train_mean=float(mu), **dls.metrics(yte, pred)))
    return pd.DataFrame(rows)


def dispersion(percell, dataset):
    """Seed SD of the fold-average MAE, plus the per-cell MAE distribution."""
    seedm = percell.groupby(["model", "k", "seed"])["mae"].mean()          # fold average
    agg = seedm.groupby(["model", "k"]).agg(["mean", "std", "size"])
    cellm = percell.groupby(["model", "k", "cell"])["mae"].mean()          # seed-averaged
    rows = []
    for (model, k), r in agg.iterrows():
        c = cellm.loc[(model, k)]
        rows.append(dict(dataset=dataset, model=model, k=int(k),
                         mae_foldavg=r["mean"], mae_seed_sd=r["std"], n_seeds=int(r["size"]),
                         mae_median_cell=float(c.median()),
                         mae_worst_cell=float(c.max()), worst_cell=str(c.idxmax()),
                         mae_best_cell=float(c.min()), best_cell=str(c.idxmin()),
                         n_cells=int(c.size)))
    return pd.DataFrame(rows).sort_values("mae_foldavg")


def main():
    # ---------------------------------------------------------- 1. dummy baselines
    percell, summary = [], []
    for name in ["oxford", "nasa4", "nasart", "calce"]:
        df, cells = load_dataset(name)
        for variant in ["pooled_row_mean", "cell_mean_of_means", "all_cells_leaky"]:
            pc = dummy_percell(df, cells, variant)
            pc.insert(0, "dataset", name)
            percell.append(pc)
            summary.append(dict(
                dataset=name, variant=variant, n_cells=len(cells), n_rows=len(df),
                mae=pc.mae.mean(), rmse=pc.rmse.mean(), r2=pc.r2.mean(), mape=pc.mape.mean(),
                mae_seed_sd=0.0,                       # deterministic: no stochastic step
                mae_median_cell=float(pc.mae.median()),
                mae_worst_cell=float(pc.mae.max()),
                worst_cell=str(pc.loc[pc.mae.idxmax(), "cell"])))
        print(f"{name}: {len(df)} rows, {len(cells)} cells", flush=True)

    percell = pd.concat(percell, ignore_index=True)
    summary = pd.DataFrame(summary)
    percell.to_csv(OUT / "dummy_baseline_percell.csv", index=False)
    summary.to_csv(OUT / "dummy_baseline_summary.csv", index=False)

    # ---------------------------------------------------------- 2. fidelity control
    ox = summary.query("dataset == 'oxford' and variant == 'pooled_row_mean'").iloc[0]
    delta = abs(ox.mae - OXFORD_SHIPPED_MEAN_MAE)
    print(f"\nOXFORD FIDELITY CONTROL: computed {ox.mae:.12f} vs stored "
          f"{OXFORD_SHIPPED_MEAN_MAE:.12f} | abs delta {delta:.3e} | "
          f"{'PASS' if delta < 1e-9 else 'FAIL'}")

    print("\nCheck against the earlier table:")
    for ds, quoted in EARLIER_TABLE.items():
        for v in ["pooled_row_mean", "cell_mean_of_means", "all_cells_leaky"]:
            got = float(summary.query("dataset == @ds and variant == @v").iloc[0].mae)
            print(f"  {ds:7s} {v:19s} {got:8.3f}  quoted {quoted:7.3f}  "
                  f"delta {got - quoted:+8.3f}")

    # ---------------------------------------------------------- 3. dispersion
    disp = []
    for ds, path in [("oxford", OUT / "dl_loco_percell.csv"),
                     ("nasa4", OUT / "nasa4_loco_percell.csv"),
                     ("nasart", OUT / "nasart_loco_percell.csv"),
                     ("calce", OUT / "calce_loco_percell.csv")]:
        disp.append(dispersion(pd.read_csv(path), ds))
    # Oxford's tabular results are in a different file with a different column layout
    ox_tab = pd.read_csv(OUT / "oxford" / "loco_c1dc_sg11.csv").rename(
        columns={"test_cell": "cell"})
    ox_tab["k"] = 1
    disp.append(dispersion(ox_tab, "oxford_tabular"))

    # the dummy, in the same shape, so it can be read on the same axis
    for ds in ["oxford", "nasa4", "nasart", "calce"]:
        s = summary.query("dataset == @ds and variant == 'pooled_row_mean'").iloc[0]
        disp.append(pd.DataFrame([dict(
            dataset=ds, model="Train-mean (dummy)", k=1, mae_foldavg=s.mae,
            mae_seed_sd=0.0, n_seeds=len(SEEDS), mae_median_cell=s.mae_median_cell,
            mae_worst_cell=s.mae_worst_cell, worst_cell=s.worst_cell,
            mae_best_cell=float(percell.query(
                "dataset == @ds and variant == 'pooled_row_mean'").mae.min()),
            best_cell=str(percell.query(
                "dataset == @ds and variant == 'pooled_row_mean'").sort_values("mae").iloc[0].cell),
            n_cells=int(s.n_cells))]))

    disp = pd.concat(disp, ignore_index=True)
    dummy_mae = summary.query("variant == 'pooled_row_mean'").set_index("dataset").mae
    disp["ratio_to_train_mean"] = disp.mae_foldavg / disp.dataset.str.replace(
        "_tabular", "", regex=False).map(dummy_mae)
    disp.to_csv(OUT / "dummy_baseline_dispersion.csv", index=False)

    # ---------------------------------------------------------- 4. degradation ratios
    rows = []
    for ds in ["oxford", "nasa4", "nasart", "calce"]:
        d = disp[(disp.dataset == ds) & (disp.model != "Train-mean (dummy)")]
        if ds == "oxford":
            d = d[d.k.isin([1, 5])]            # k=10 is the secondary sequence length
        best = d.loc[d.mae_foldavg.idxmin()]
        dummy = float(summary.query(
            "dataset == @ds and variant == 'pooled_row_mean'").iloc[0].mae)
        rows.append(dict(dataset=ds, best_model=best.model, best_k=int(best.k),
                         best_mae=best.mae_foldavg, train_mean_mae=dummy,
                         ratio=best.mae_foldavg / dummy,
                         skill_pct=100 * (1 - best.mae_foldavg / dummy)))
    ratios = pd.DataFrame(rows)
    ratios.to_csv(OUT / "dummy_baseline_ratios.csv", index=False)
    print("\n" + ratios.round(4).to_string(index=False))
    print("\n" + disp.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
