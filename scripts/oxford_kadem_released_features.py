"""Port of Kadem & Kadem's released feature code (Zenodo 10.5281/zenodo.17458055, 2025-10-27).

Line-by-line translation of `FeatureEngineering/data featuring/feature_eng.m` and `IC_analysis.m`
(archive MD5 b99bdc81b9937c1a70e85fe5a4a919d0). The released AutoML scripts read exactly the
per-cell CSVs this code writes: inputs `Cycle, Peak, Mean_Temperature`, target `SoH`.

- Cycle: the cycle number parsed from the field name (cyc0100 -> 100), not throughput.
- Peak: max of sgolayfilt(dQ/dV, order 3, frame 7), dQ/dV = sum(dQ)/sum(dV) over a moving
  200-sample window on C1ch, q in Ah. NaN when C1ch has <= 200 samples.
- Mean_Temperature: mean of C1ch.T.
- SoH: 100 * OCVch.q(end) / OCVch.q(end) of the first characterisation entry.
No row is excluded and no temperature is repaired: the released code does neither.

Output also carries the column names of the runner (cell, efc, ic_peak, t_mean, soh_pct) so that
`oxford_run_loco.py --efc-col Cycle` can consume it unchanged.

Usage:
    python oxford_kadem_released_features.py -o <out.csv> [--paper-cleaning]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
from scipy.signal import savgol_filter

MAT = Path.home() / "battery-data/oxford/Oxford_Battery_Degradation_Dataset_1.mat"
SG_WINDOW, SG_ORDER, WINDOW_SIZE = 7, 3, 200


def ic_analysis(seg):
    """IC_analysis.m: moving-window dQ/dV, SG-smoothed, maximum."""
    v = np.asarray(seg.v, dtype=float)
    q = np.asarray(seg.q, dtype=float) / 1000.0
    n = len(q)
    # sum(diff(x(k:k+W-1))) == x(k+W-1) - x(k)
    k = np.arange(n - WINDOW_SIZE)
    with np.errstate(divide="ignore", invalid="ignore"):
        dqdv = (q[k + WINDOW_SIZE - 1] - q[k]) / (v[k + WINDOW_SIZE - 1] - v[k])
    # MATLAB sgolayfilt fits the edge frames by polynomial, as scipy's mode="interp"
    smoothed = savgol_filter(dqdv, SG_WINDOW, SG_ORDER, mode="interp")
    return float(np.nanmax(smoothed))  # MATLAB max ignores NaN


def build():
    d = scipy.io.loadmat(MAT, squeeze_me=True, struct_as_record=False)
    rows = []
    for i in range(1, 9):
        cell = f"Cell{i}"
        q_ref = None
        for name in d[cell]._fieldnames:
            if not name.startswith("cyc"):
                continue
            e = getattr(d[cell], name)
            try:
                q_end = float(np.asarray(e.OCVch.q)[-1])
            except AttributeError:
                continue
            if q_ref is None:
                q_ref = q_end
            c1 = getattr(e, "C1ch", None)
            n_c1 = len(np.asarray(c1.q)) if c1 is not None else 0
            rows.append(dict(
                cell=cell,
                Cycle=int(name[3:]),
                Peak=ic_analysis(c1) if n_c1 > WINDOW_SIZE else np.nan,
                Mean_Temperature=float(np.mean(c1.T)) if c1 is not None else np.nan,
                SoH=100.0 * q_end / q_ref,
            ))
    df = pd.DataFrame(rows).sort_values(["cell", "Cycle"]).reset_index(drop=True)
    return df.assign(efc=df.Cycle, ic_peak=df.Peak, t_mean=df.Mean_Temperature, soh_pct=df.SoH)


def paper_cleaning(df):
    """The two edits the article describes but the released code does not perform."""
    df = df[~((df.cell == "Cell5") & (df.Cycle == 5000))].copy()
    bad = df.index[(df.cell == "Cell1") & (df.Mean_Temperature < 20.0)]
    assert len(bad) == 1
    c1 = df[df.cell == "Cell1"]
    pos = c1.index.get_loc(bad[0])
    fixed = float(c1.iloc[[pos - 1, pos + 1]].Mean_Temperature.mean())
    df.loc[bad, ["Mean_Temperature", "t_mean"]] = fixed
    return df.reset_index(drop=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--paper-cleaning", action="store_true")
    p.add_argument("-o", "--out", required=True)
    a = p.parse_args()
    out = build()
    if a.paper_cleaning:
        out = paper_cleaning(out)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(out.groupby("cell").agg(n=("SoH", "size"), soh_first=("SoH", "first"),
                                  soh_min=("SoH", "min"), peak_na=("Peak", lambda s: s.isna().sum()),
                                  peak_inf=("Peak", lambda s: np.isinf(s).sum())))
    print(f"\n{len(out)} rows -> {a.out}")
