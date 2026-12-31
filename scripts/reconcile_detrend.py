"""Reconcile the sign disagreement on the de-trended causal-EFC correlation.

Two computations of the same quantity disagreed:
  clean-room script (cleanroom_oxford.py)  ->  mean within-cell r = +0.3386
  independent recompute from the feature CSV  ->  mean within-cell r = -0.5182

Reads only the clean-room output files. Re-runs no model, re-reads no .mat.

Usage:  python3 scripts/reconcile_detrend.py
"""

import os
import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
from statsmodels.nonparametric.smoothers_lowess import lowess

FEATS = os.path.expanduser(
    "~/battery-data/oxford/cleanroom/cleanroom_oxford_features.csv")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "outputs")
TARGET = "soh_c1dc"


def detrended_r(d, feat, deg):
    """Residual correlation after removing a degree-`deg` polynomial in cycle."""
    x = d["cycle"].values.astype(float)
    rx = d[feat].values - np.polyval(np.polyfit(x, d[feat].values, deg), x)
    ry = d[TARGET].values - np.polyval(np.polyfit(x, d[TARGET].values, deg), x)
    return float(np.corrcoef(rx, ry)[0, 1])


def detrended_r_spline(d, feat, s_factor=1.0):
    """Same, with a smoothing spline instead of a polynomial."""
    x = d["cycle"].values.astype(float)
    out = []
    for col in (feat, TARGET):
        y = d[col].values
        sp = UnivariateSpline(x, y, k=3, s=s_factor * len(x) * y.var())
        out.append(y - sp(x))
    return float(np.corrcoef(out[0], out[1])[0, 1])


def detrended_r_lowess(d, feat, frac=0.3):
    x = d["cycle"].values.astype(float)
    out = []
    for col in (feat, TARGET):
        y = d[col].values
        fit = lowess(y, x, frac=frac, return_sorted=False)
        out.append(y - fit)
    return float(np.corrcoef(out[0], out[1])[0, 1])


def summarise(per_cell):
    v = np.array(list(per_cell.values()))
    return v.mean(), v.min(), v.max()


def main():
    df = pd.read_csv(FEATS)

    # The causal feature is undefined at each cell's first checkpoint (no prior
    # interval). cleanroom_oxford.py stores a placeholder 0.0 there via
    # .fillna(0.0) and drops those rows before every causal analysis.
    first = df.groupby("cell").cumcount() == 0
    df_c = df[~first].copy()

    print(f"rows total {len(df)}   causal-valid rows {len(df_c)}   "
          f"placeholder rows dropped {int(first.sum())}")
    ph = df[first]
    print(f"placeholder d_efc_causal values: {sorted(set(ph.d_efc_causal))}  "
          f"vs valid-row range [{df_c.d_efc_causal.min():.4f}, "
          f"{df_c.d_efc_causal.max():.4f}]")

    # sanity: d_efc_causal is exactly the lag-1 efc increment
    lag = df.groupby("cell", sort=False)["efc_inc"].shift(1)
    err = (df_c["d_efc_causal"] - lag[~first]).abs().max()
    print(f"check  d_efc_causal == lag1(efc_inc) on valid rows: max|diff| {err:.2e}")

    # ---------------------------------------------------------- reconciliation
    rows = []
    for feat in ["d_efc_leaky", "d_efc_causal"]:
        for label, frame in [("all_rows", df), ("drop_first_per_cell", df_c)]:
            raw = {c: float(np.corrcoef(g[feat], g[TARGET])[0, 1])
                   for c, g in frame.groupby("cell", sort=False)}
            dt = {c: detrended_r(g, feat, 3)
                  for c, g in frame.groupby("cell", sort=False)}
            rm, rlo, rhi = summarise(raw)
            dm, dlo, dhi = summarise(dt)
            rows.append({"feature": feat, "row_set": label, "n_rows": len(frame),
                         "raw_r_mean": rm, "raw_r_min": rlo, "raw_r_max": rhi,
                         "detrended_r_mean": dm, "detrended_r_min": dlo,
                         "detrended_r_max": dhi})
    rec = pd.DataFrame(rows)
    rec.to_csv(f"{OUT}/detrend_reconciliation.csv", index=False)
    print("\n[1] reconciliation (cubic de-trend, mean over 8 cells)")
    print(rec.to_string(index=False, float_format=lambda v: f"{v: .5f}"))

    # ------------------------------------------------- per-cell causal table
    per = []
    for c, g in df_c.groupby("cell", sort=False):
        gall = df[df.cell == c]
        per.append({
            "cell": c, "n_rows": len(g),
            "raw_r": float(np.corrcoef(g["d_efc_causal"], g[TARGET])[0, 1]),
            "detrended_r_deg3": detrended_r(g, "d_efc_causal", 3),
            "raw_r_incl_placeholder":
                float(np.corrcoef(gall["d_efc_causal"], gall[TARGET])[0, 1]),
            "detrended_r_deg3_incl_placeholder":
                detrended_r(gall, "d_efc_causal", 3),
        })
    per = pd.DataFrame(per)
    per.loc[len(per)] = ["MEAN", per.n_rows.sum()] + list(
        per[per.columns[2:]].mean().values)
    per.to_csv(f"{OUT}/detrend_percell_causal.csv", index=False)
    print("\n[2] per-cell, causal variant")
    print(per.to_string(index=False, float_format=lambda v: f"{v: .5f}"))

    # ---------------------------------------------------- degree sensitivity
    sweep = []
    for feat, frame in [("d_efc_leaky", df), ("d_efc_causal", df_c)]:
        for deg in [1, 2, 3, 4, 5]:
            dt = {c: detrended_r(g, feat, deg)
                  for c, g in frame.groupby("cell", sort=False)}
            m, lo, hi = summarise(dt)
            sweep.append({"feature": feat, "smoother": f"poly_deg{deg}",
                          "r_mean": m, "r_min": lo, "r_max": hi,
                          "n_cells_negative": int(sum(v < 0 for v in dt.values()))})
        for frac in [0.2, 0.3, 0.5]:
            dt = {c: detrended_r_lowess(g, feat, frac)
                  for c, g in frame.groupby("cell", sort=False)}
            m, lo, hi = summarise(dt)
            sweep.append({"feature": feat, "smoother": f"lowess_frac{frac}",
                          "r_mean": m, "r_min": lo, "r_max": hi,
                          "n_cells_negative": int(sum(v < 0 for v in dt.values()))})
        for s in [0.01, 0.1]:
            dt = {c: detrended_r_spline(g, feat, s)
                  for c, g in frame.groupby("cell", sort=False)}
            m, lo, hi = summarise(dt)
            sweep.append({"feature": feat, "smoother": f"spline_s{s}",
                          "r_mean": m, "r_min": lo, "r_max": hi,
                          "n_cells_negative": int(sum(v < 0 for v in dt.values()))})
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(f"{OUT}/detrend_degree_sweep.csv", index=False)
    print("\n[3] smoother sensitivity (correct row set per feature)")
    print(sweep.to_string(index=False, float_format=lambda v: f"{v: .5f}"))

    # same sweep on the wrong (placeholder-included) row set, for the record
    wrong = []
    for deg in [1, 2, 3, 4, 5]:
        dt = {c: detrended_r(g, "d_efc_causal", deg)
              for c, g in df.groupby("cell", sort=False)}
        m, lo, hi = summarise(dt)
        wrong.append({"feature": "d_efc_causal", "row_set": "all_rows",
                      "smoother": f"poly_deg{deg}", "r_mean": m,
                      "r_min": lo, "r_max": hi})
    wrong = pd.DataFrame(wrong)
    wrong.to_csv(f"{OUT}/detrend_degree_sweep_placeholder_included.csv",
                 index=False)
    print("\n[4] same sweep with the placeholder rows left in (the error)")
    print(wrong.to_string(index=False, float_format=lambda v: f"{v: .5f}"))

    # ---------------------------------------------------------- mechanism
    # d_efc_causal[k] == efc_inc[k-1] == d_efc_leaky[k-1]. So the de-trended
    # causal correlation should be the lag-1 serial correlation of the residual
    # capacity fluctuation, not any label-autoregressive channel.
    mech = []
    for c, g in df_c.groupby("cell", sort=False):
        x = g["cycle"].values.astype(float)
        ry = g[TARGET].values - np.polyval(
            np.polyfit(x, g[TARGET].values, 3), x)
        rl = g["d_efc_leaky"].values - np.polyval(
            np.polyfit(x, g["d_efc_leaky"].values, 3), x)
        mech.append({
            "cell": c,
            "detrended_r_causal": detrended_r(g, "d_efc_causal", 3),
            "lag1_autocorr_soh_resid": float(np.corrcoef(ry[1:], ry[:-1])[0, 1]),
            "r_soh_resid_k_vs_leaky_resid_km1":
                float(np.corrcoef(ry[1:], rl[:-1])[0, 1]),
        })
    mech = pd.DataFrame(mech)
    mech.loc[len(mech)] = ["MEAN"] + list(mech[mech.columns[1:]].mean().values)
    mech.to_csv(f"{OUT}/detrend_mechanism.csv", index=False)
    print("\n[5] mechanism: is the residual causal signal just lag-1 serial correlation?")
    print(mech.to_string(index=False, float_format=lambda v: f"{v: .5f}"))

    print(f"\nwrote {OUT}/detrend_reconciliation.csv, detrend_percell_causal.csv, "
          f"detrend_degree_sweep.csv, detrend_degree_sweep_placeholder_included.csv, "
          f"detrend_mechanism.csv")


if __name__ == "__main__":
    main()
