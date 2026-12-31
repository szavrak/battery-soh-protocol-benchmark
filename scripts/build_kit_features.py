"""Build the per-(cell, check-up) feature table for the KIT n=76 benchmark.

Target: SOH(k) = Q_CU(k) / Q_CU(0).  Features come from check-up campaign k-1
(diagnostics are recorded after the discharge that defines Q_CU, so campaign k is
not prospectively available) and from the aging cycles that ran in between.

Writes ~/battery-data/kit/derived/kit_features.parquet  and a
schema report to outputs/kit_schema_report.csv.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kit_features import (DESIGN, EIS_COLS, EOC_COLS, PLS_COLS, eis_features,  # noqa: E402
                          eoc_features, pls_features)

KIT = os.path.expanduser("~/battery-data/kit/extracted")
DER = os.path.expanduser("~/battery-data/kit/derived")
OUT = Path(__file__).resolve().parents[1] / "outputs"


def build_cell(cell, cu_cell):
    """cu_cell: this cell's check-up rows, sorted by check-up index."""
    t_cu = cu_cell.timestamp_s.to_numpy()

    eis = pd.read_csv(f"{KIT}/cell_eisv2/cell_eisv2_{cell}.csv", sep=";", usecols=EIS_COLS)
    pls = pd.read_csv(f"{KIT}/cell_plsv2/cell_plsv2_{cell}.csv", sep=";", usecols=PLS_COLS)
    eoc = pd.read_csv(f"{KIT}/cell_eocv2/cell_eocv2_{cell}.csv", sep=";", usecols=EOC_COLS)

    # timing check: no diagnostic may precede the check-up-0 discharge
    n_early = int((eis.timestamp_s < t_cu[0]).sum() + (pls.timestamp_s < t_cu[0]).sum())

    f = eis_features(eis, t_cu).join(pls_features(pls, t_cu), how="outer")
    f = f.join(eoc_features(eoc, t_cu), how="outer")
    f.index.name = "camp"
    f = f.reset_index()
    f["cell"] = cell
    return f, n_early


def main():
    cfg = pd.read_parquet(f"{DER}/cell_cfg.parquet")
    cu = pd.read_parquet(f"{DER}/checkups.parquet")
    cfg = cfg[cfg.parameter_id != 0]

    cu = cu.merge(cfg[["cell", "parameter_id"] + DESIGN], on="cell")
    n0 = len(cu)
    cu = cu[cu.t_start_degC.between(20, 30)]          # protocol 26 / check-up 11
    print(f"temperature validity filter dropped {n0 - len(cu)} of {n0} check-up rows")
    cu = cu.sort_values(["cell", "num_cycles_checkup"]).reset_index(drop=True)

    parts, early = [], 0
    for i, (cell, g) in enumerate(cu.groupby("cell", sort=True)):
        f, ne = build_cell(cell, g)
        early += ne
        parts.append(f)
        if (i + 1) % 40 == 0:
            print(f"  {i + 1}/228 cells")
    feats = pd.concat(parts, ignore_index=True)
    print(f"TIMING CHECK: diagnostics recorded before the check-up-0 discharge: {early} "
          f"(0 required for the campaign-(k-1) rule to be strictly causal)")

    # target side: one row per (cell, check-up k >= 1); features come from campaign k-1
    ref = cu[cu.num_cycles_checkup == 0].set_index("cell")
    assert len(ref) == 228
    cu["q_ref_Ah"] = cu.cell.map(ref.q_cu_dischg_Ah)
    cu["t0_s"] = cu.cell.map(ref.timestamp_s)
    cu["soh"] = cu.q_cu_dischg_Ah / cu.q_ref_Ah
    cu["elapsed_days"] = (cu.timestamp_s - cu.t0_s) / 86400.0
    cu["checkup_index"] = cu.num_cycles_checkup.astype(int)
    # campaign index of the PREVIOUS check-up in this cell's own (filtered) series
    cu["camp"] = cu.groupby("cell").cumcount() - 1

    tab = cu[cu.camp >= 0][["cell", "parameter_id", "checkup_index", "camp",
                            "elapsed_days", "q_ref_Ah", "soh", "q_cu_dischg_Ah"] + DESIGN]
    tab = tab.rename(columns={"q_cu_dischg_Ah": "q_cu_Ah"})
    tab = tab.merge(feats, on=["cell", "camp"], how="left")

    # derived, strictly causal throughput deltas (set B)
    tab = tab.sort_values(["cell", "checkup_index"]).reset_index(drop=True)
    g = tab.groupby("cell")
    tab["d_thru_cyc_Ah"] = g.cu_thru_cyc_Ah.diff().fillna(tab.cu_thru_cyc_Ah)
    tab["d_thru_sum_Ah"] = g.cu_thru_sum_Ah.diff().fillna(tab.cu_thru_sum_Ah)
    tab["d_ncyc_op"] = g.cu_ncyc_op.diff().fillna(tab.cu_ncyc_op)
    tab["efc"] = tab.cu_thru_cyc_Ah / 3.0
    tab["d_efc"] = tab.d_thru_cyc_Ah / 3.0
    # strictly causal, current-window: state just before the check-up-k discharge
    tab["d_pre_thru_cyc_Ah"] = g.pre_thru_cyc_Ah.diff().fillna(tab.pre_thru_cyc_Ah)
    tab["d_pre_thru_sum_Ah"] = g.pre_thru_sum_Ah.diff().fillna(tab.pre_thru_sum_Ah)
    tab["d_pre_ncyc_op"] = g.pre_ncyc_op.diff().fillna(tab.pre_ncyc_op)
    tab["pre_efc"] = tab.pre_thru_cyc_Ah / 3.0
    # set C: the lagged capacity itself
    tab["soh_lag1"] = tab.cu_q_Ah / tab.q_ref_Ah
    tab["d_soh_lag"] = g.soh_lag1.diff() if "soh_lag1" in tab else np.nan
    tab["d_soh_lag"] = tab.groupby("cell").soh_lag1.diff()

    assert tab.parameter_id.nunique() == 76 and tab.cell.nunique() == 228
    assert tab.soh.notna().all()
    tab.to_parquet(f"{DER}/kit_features.parquet")

    print(f"\n{len(tab)} rows | {tab.cell.nunique()} cells | {tab.parameter_id.nunique()} protocols")
    print(f"SOH range {tab.soh.min():.4f}-{tab.soh.max():.4f}; check-up index "
          f"{tab.checkup_index.min()}-{tab.checkup_index.max()}")
    print(tab.groupby("parameter_id").cell.nunique().value_counts().to_dict(),
          "= {cells per protocol: n protocols}")

    miss = tab.isna().mean().sort_values(ascending=False)
    rep = pd.DataFrame({"column": miss.index, "missing_frac": miss.values})
    rep["dtype"] = [str(tab[c].dtype) for c in rep.column]
    rep["n_unique"] = [int(tab[c].nunique()) for c in rep.column]
    OUT.mkdir(exist_ok=True)
    rep.to_csv(OUT / "kit_schema_report.csv", index=False)
    print("\ncolumns with any missing values:")
    print(rep[rep.missing_frac > 0].to_string(index=False))


if __name__ == "__main__":
    main()
