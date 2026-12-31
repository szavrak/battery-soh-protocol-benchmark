"""Build the LOCO feature table from the CALCE CS2 prismatic-LCO cells.

One row per complete charge/discharge cycle. The Arbin export carries no
temperature channel, so only 2 of the Oxford 3 features exist here
(`efc`, `ic_peak`); this is reported, not imputed.

Usage:
    python scripts/build_calce_features.py --sg-window 21 --sg-poly 3 \
        -o ~/battery-data/calce/derived/calce_features_sg21p3.csv
"""

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nasa_calce_features import ic_peak_from_cc, ic_peak_vgrid  # noqa: E402

ROOT = Path.home() / "battery-data/calce"
CELLS = ["CS2_35", "CS2_36", "CS2_37", "CS2_38"]
Q_NOM = 1.1     # Ah, rated (verified: CC charge 0.55 A = C/2, CC discharge 1.1 A = 1C)
DT = 30.0       # s, resampling grid (native sampling is ~30 s)
DV = 0.005      # V, voltage grid for the ICA variant
V_LO, V_HI = 3.4, 4.19


def read_file(path):
    xl = pd.ExcelFile(path)
    sheets = [s for s in xl.sheet_names if s.startswith("Channel")]
    return pd.concat([xl.parse(s) for s in sheets], ignore_index=True)


def cycle_row(g, windows, sg_poly):
    i = g["Current(A)"].to_numpy(float)
    v = g["Voltage(V)"].to_numpy(float)
    t = g["Test_Time(s)"].to_numpy(float)
    qc = g["Charge_Capacity(Ah)"].to_numpy(float)
    qd = g["Discharge_Capacity(Ah)"].to_numpy(float)
    chg, dch = i > 0.01, i < -0.01
    if chg.sum() < 10 or dch.sum() < 5:
        return None
    if v[chg].max() < 4.15 or v[dch].min() > 2.75:
        return None                       # truncated cycle (file boundary)
    q_ch = float(qc.max() - qc.min())
    q_dc = float(qd.max() - qd.min())
    cc = i > 0.5 * np.median(i[chg])
    out = dict(q_ch=q_ch, q_dc=q_dc, v_min=float(v[dch].min()), n_pts=int(len(g)))
    for w in windows:
        out[f"ic_t_w{w}"] = ic_peak_from_cc(t, v, qc - qc.min(), DT, w, sg_poly,
                                            V_LO, V_HI, cc)
        out[f"ic_v_w{w}"] = ic_peak_vgrid(v, qc - qc.min(), DV, w, sg_poly,
                                          V_LO, V_HI, cc)
    return out


def cell_rows(cell, windows, sg_poly):
    files = sorted(glob.glob(str(ROOT / cell / cell / "*.xlsx")))
    frames = []
    for f in files:
        d = read_file(f)
        frames.append((pd.to_datetime(d["Date_Time"]).min(), Path(f).name, d))
    frames.sort(key=lambda x: x[0])

    rows, efc, efc_incl, idx = [], 0.0, 0.0, 0
    for _, fname, d in frames:
        for ci, g in d.groupby("Cycle_Index", sort=True):
            r = cycle_row(g.sort_values("Data_Point"), windows, sg_poly)
            if r is None:
                continue
            efc += r["q_ch"] / Q_NOM
            efc_incl += (r["q_ch"] + r["q_dc"]) / Q_NOM
            rows.append(dict(cell=cell, cycle=idx, efc=efc, efc_incl=efc_incl,
                             capacity_ah=r["q_dc"], soh_pct=100.0 * r["q_dc"] / Q_NOM,
                             v_min=r["v_min"], n_pts=r["n_pts"],
                             src_file=fname, file_cycle=int(ci),
                             **{k: v for k, v in r.items() if k.startswith("ic_")}))
            efc += r["q_dc"] / Q_NOM
            idx += 1
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sg-windows", type=int, nargs="+", default=[9, 15, 21, 31, 41])
    p.add_argument("--sg-poly", type=int, default=3)
    p.add_argument("-o", "--out", required=True)
    a = p.parse_args()

    rows = []
    for c in CELLS:
        r = cell_rows(c, a.sg_windows, a.sg_poly)
        print(f"{c}: {len(r)} cycles")
        rows += r
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.groupby("cell").agg(n=("soh_pct", "size"), soh_max=("soh_pct", "max"),
                                 soh_min=("soh_pct", "min"),
                                 ic_na=("ic_v_w21", lambda x: int(x.isna().sum()))).round(2).to_string())
    print(f"\n{len(df)} rows -> {a.out}")


if __name__ == "__main__":
    main()
