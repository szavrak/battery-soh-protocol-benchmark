"""Build the Kadem & Kadem (2026) 3-D feature table from Oxford Dataset 1.

Features per characterisation point: EFC, primary IC peak (max dQ/dV on C1ch), mean temperature.
Target: SoH = C_current / 740 mAh, C_current from the C1dc discharge segment.

Usage:
    python oxford_build_features.py [--sg-window 11 --sg-poly 3] -o <out.csv>
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
from scipy.signal import savgol_filter

MAT = Path.home() / "battery-data/oxford/Oxford_Battery_Degradation_Dataset_1.mat"
C_NOM = 740.0  # mAh, nominal (paper uses nominal, not measured initial)
DT = 20.0      # s, standardised time step for the IC computation
V_LO, V_HI = 3.4, 4.2


def seconds(t):
    """Oxford `t` is a MATLAB datenum (days) despite the readme saying seconds."""
    return (t - t[0]) * 86400.0


def ic_peak(seg, sg_window, sg_poly):
    """max(dQ/dV) on a 20 s grid with a Savitzky-Golay filter on voltage.

    dQ/dV = I / (dV/dt), I = dq/dt. Peak taken over [3.4, 4.2] V.
    """
    t, v, q = seconds(seg.t), np.asarray(seg.v), np.asarray(seg.q)
    grid = np.arange(0.0, t[-1], DT)
    vg = np.interp(grid, t, v)
    qg = np.interp(grid, t, q)
    if len(grid) < sg_window:
        return np.nan
    vs = savgol_filter(vg, sg_window, sg_poly)
    dv = np.gradient(vs, DT)
    dq = np.gradient(qg, DT)
    with np.errstate(divide="ignore", invalid="ignore"):
        ic = dq / dv
    m = (vs >= V_LO) & (vs <= V_HI) & np.isfinite(ic) & (dv > 0)
    return float(np.max(ic[m])) if m.any() else np.nan


def build(sg_window=11, sg_poly=3):
    d = scipy.io.loadmat(MAT, squeeze_me=True, struct_as_record=False)
    rows = []
    for cell in [f"Cell{i}" for i in range(1, 9)]:
        cyc_throughput = 0.0
        drive_throughput = 0.0
        for name in sorted(d[cell]._fieldnames):
            e = getattr(d[cell], name)
            cycle = int(name[3:])
            q_dc = float(np.abs(e.C1dc.q).max())
            q_ch = float(np.abs(e.C1ch.q).max())
            # characterisation-only throughput: (1/C_nom) * int |I| dt over the 1C cycle
            cyc_throughput += (q_ch + q_dc) / C_NOM
            # drive-cycle-inclusive variant: 100 Artemis cycles per interval, each ~1 full
            # charge + discharge at the current capacity (an assumption)
            drive_throughput += 100.0 * (2.0 * q_dc / C_NOM) if cycle > 0 else 0.0
            T = np.concatenate([np.asarray(e.C1ch.T), np.asarray(e.C1dc.T)])
            rows.append(
                dict(
                    cell=cell,
                    cycle=cycle,
                    efc=cyc_throughput,
                    efc_drive=cyc_throughput + drive_throughput,
                    ic_peak=ic_peak(e.C1ch, sg_window, sg_poly),
                    t_mean=float(T.mean()),
                    capacity_mah=q_dc,
                    soh_pct=100.0 * q_dc / C_NOM,
                    # sensitivity target: pseudo-OCV charge capacity, which reproduces the
                    # paper's stated Cell5 83 % -> 74 % drop exactly (C1dc gives 81.8 -> 61.6)
                    soh_pct_ocvch=100.0 * float(np.abs(e.OCVch.q).max()) / C_NOM,
                )
            )
    return pd.DataFrame(rows)


def clean(df):
    """The paper's two documented edits, and nothing else."""
    df = df.copy()
    n0 = len(df)
    df = df[~((df.cell == "Cell5") & (df.cycle == 5000))]
    assert len(df) == n0 - 1, "Cell5/cyc5000 edit did not fire"

    bad = (df.cell == "Cell1") & (df.t_mean < 20.0)
    assert bad.sum() == 1, f"expected 1 Cell1 temperature anomaly, found {bad.sum()}"
    idx = df.index[bad][0]
    c1 = df[df.cell == "Cell1"].sort_values("cycle")
    pos = c1.index.get_loc(idx)
    neighbours = c1.iloc[[pos - 1, pos + 1]].t_mean
    df.loc[idx, "t_mean"] = float(neighbours.mean())
    return df.reset_index(drop=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sg-window", type=int, default=11)
    p.add_argument("--sg-poly", type=int, default=3)
    p.add_argument("-o", "--out", required=True)
    a = p.parse_args()
    out = clean(build(a.sg_window, a.sg_poly))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(out.groupby("cell").agg(n=("soh_pct", "size"), soh_max=("soh_pct", "max"),
                                  soh_min=("soh_pct", "min"), ic_na=("ic_peak", lambda s: s.isna().sum())))
    print(f"\n{len(out)} rows -> {a.out}")
