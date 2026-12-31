"""Build the 3-feature LOCO table from the NASA PCoE battery ageing data.

One row per discharge cycle that carries a `Capacity` field. The IC peak and the
mean temperature come from the charge cycle immediately preceding that discharge.

Usage:
    python scripts/build_nasa_features.py --sg-window 21 --sg-poly 3 \
        -o ~/battery-data/nasa/derived/nasa_features_sg21p3.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nasa_calce_features import ic_peak_from_cc, ic_peak_vgrid, trapz_ah  # noqa: E402

ROOT = Path.home() / "battery-data/nasa/extracted"
Q_NOM = 2.0     # Ah, rated capacity (README: "30% fade in rated capacity, from 2Ahr to 1.4Ahr")
DT = 10.0       # s, resampling grid (native charge sampling is ~9.6 s)
DV = 0.005      # V, voltage grid for the ICA variant
V_LO, V_HI = 3.4, 4.19   # 4.19 keeps the CV plateau out of the peak search

# B0025-B0028 ship twice; the "25-44" package is the longer record. One path per cell.
SUBGROUP = {
    "1. BatteryAgingARC-FY08Q4": ["B0005", "B0006", "B0007", "B0018"],
    "3. BatteryAgingARC_25-44": ["B0025", "B0026", "B0027", "B0028", "B0029", "B0030",
                                 "B0031", "B0032", "B0033", "B0034", "B0036", "B0038",
                                 "B0039", "B0040", "B0041", "B0042", "B0043", "B0044"],
    "4. BatteryAgingARC_45_46_47_48": ["B0045", "B0046", "B0047", "B0048"],
    "5. BatteryAgingARC_49_50_51_52": ["B0049", "B0050", "B0051", "B0052"],
    "6. BatteryAgingARC_53_54_55_56": ["B0053", "B0054", "B0055", "B0056"],
}


def cell_rows(path, cell, windows, sg_poly):
    d = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)
    cycles = d[cell].cycle
    rows = []
    efc = 0.0            # causal: throughput strictly before the current discharge
    efc_incl = 0.0       # Oxford convention: includes the current discharge
    pending = None       # the most recent charge cycle
    idx = 0
    for c in cycles:
        if c.type == "charge":
            t = np.asarray(c.data.Time, float)
            i = np.asarray(c.data.Current_measured, float)
            v = np.asarray(c.data.Voltage_measured, float)
            temp = np.asarray(c.data.Temperature_measured, float)
            q = np.concatenate([[0.0], np.cumsum(np.diff(t) * np.abs(i[:-1])) / 3600.0])
            cc = i > 0.5 * np.median(i[i > 0]) if (i > 0).any() else np.zeros(len(i), bool)
            pending = dict(q_ch=trapz_ah(t, i), t_ch=temp,
                           amb=float(c.ambient_temperature))
            for w in windows:
                pending[f"ic_t_w{w}"] = ic_peak_from_cc(t, v, q, DT, w, sg_poly,
                                                        V_LO, V_HI, cc)
                pending[f"ic_v_w{w}"] = ic_peak_vgrid(v, q, DV, w, sg_poly,
                                                      V_LO, V_HI, cc)
        elif c.type == "discharge" and hasattr(c.data, "Capacity"):
            capv = np.atleast_1d(c.data.Capacity)
            if capv.size == 0 or not np.isfinite(capv[0]):
                continue                 # discharge run with no recorded capacity
            cap = float(capv[0])
            t = np.asarray(c.data.Time, float)
            i = np.asarray(c.data.Current_measured, float)
            temp = np.asarray(c.data.Temperature_measured, float)
            q_dc = trapz_ah(t, i)
            if pending is None:      # discharge with no preceding charge in the record
                continue
            efc += pending["q_ch"] / Q_NOM
            efc_incl += (pending["q_ch"] + q_dc) / Q_NOM
            rows.append(dict(
                cell=cell, cycle=idx,
                efc=efc, efc_incl=efc_incl,
                t_mean=float(np.nanmean(np.concatenate([pending["t_ch"], temp]))),
                ambient_c=pending["amb"],
                capacity_ah=cap, q_dc_int_ah=q_dc,
                v_min=float(np.asarray(c.data.Voltage_measured, float).min()),
                n_pts_dc=len(t),
                soh_pct=100.0 * cap / Q_NOM,
                **{k: v for k, v in pending.items() if k.startswith("ic_")},
            ))
            efc += q_dc / Q_NOM
            idx += 1
            pending = None
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sg-windows", type=int, nargs="+", default=[9, 15, 21, 31, 41])
    p.add_argument("--sg-poly", type=int, default=3)
    p.add_argument("-o", "--out", required=True)
    a = p.parse_args()

    rows = []
    for sub, cells in SUBGROUP.items():
        for cell in cells:
            f = ROOT / sub / f"{cell}.mat"
            rows += cell_rows(f, cell, a.sg_windows, a.sg_poly)
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)

    s = df.groupby("cell").agg(
        n=("soh_pct", "size"), soh_max=("soh_pct", "max"), soh_min=("soh_pct", "min"),
        ic_na=("ic_v_w21", lambda x: int(x.isna().sum())),
        amb=("ambient_c", "median"), t_mean=("t_mean", "mean"))
    print(s.round(2).to_string())
    print(f"\n{len(df)} rows, {df.cell.nunique()} cells -> {a.out}")


if __name__ == "__main__":
    main()
