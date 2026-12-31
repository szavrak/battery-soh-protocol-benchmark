"""Read-only provenance, timing and single-feature audit of the stored KIT set A.

No benchmark fitting or file replacement. Writes outputs/kit_provenance_*.csv/json.
Run: python scripts/audit_kit_feature_provenance.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kit_features import (EIS_COLS, EOC_COLS, PLS_COLS, eis_features, eoc_features,
                          feature_columns, pls_features)

DER = Path.home() / "battery-data/kit/derived"
RAW = Path.home() / "battery-data/kit/extracted"
OUT = ROOT / "outputs"
CU_MAP = {"cu_ce": "coulomb_efficiency", "cu_ee": "energy_efficiency",
          "cu_ocv_start": "ocv_est_start_V", "cu_ocv_end": "ocv_est_end_V",
          "cu_soc_start": "soc_est_start", "cu_soc_end": "soc_est_end",
          "cu_t_start": "t_start_degC"}


def main():
    feature_path = DER / "kit_features.parquet"
    checkup_path = DER / "checkups.parquet"
    dictionary_path = RAW / "Unnamed entity/Data Structure v05.3.xlsx"
    tab = pd.read_parquet(feature_path).sort_values(["cell", "checkup_index"])
    cu = pd.read_parquet(checkup_path)
    feats = feature_columns(tab, "A")
    assert len(feats) == 54
    assert not {"cap_aged_est_Ah", "soh_cap", "q_cu_Ah", "soh_lag1", "cu_q_Ah"} & set(feats)
    fingerprints = []
    for p in [feature_path, checkup_path, dictionary_path, ROOT / "src/kit_features.py"]:
        fingerprints.append(dict(path=str(p).replace(str(ROOT) + '/', '').replace(str(Path.home()) + '/', '~/'), sha256=hashlib.sha256(p.read_bytes()).hexdigest()))

    dictionary = load_workbook(dictionary_path, read_only=True, data_only=True)
    terms = {"timestamp_s", "cyc_duration_s", "soc_est_start", "soc_est_end",
             "ocv_est_start_V", "ocv_est_end_V", "coulomb_efficiency", "energy_efficiency",
             "soc_est", "ocv_est_V", "cap_aged_est_Ah", "z_ref_init_mOhm"}
    definitions = []
    for sheet in ["EOCV2", "EISV2", "LOGEXT"]:
        for row in dictionary[sheet].iter_rows():
            if row[0].value in terms:
                description = next(c for c in reversed(row) if c.value is not None)
                definitions.append(dict(sheet=sheet, field=row[0].value, row=row[0].row,
                                        description_cell=description.coordinate,
                                        description=description.value))
    dictionary.close()
    pd.DataFrame(definitions).to_csv(OUT / "kit_provenance_dictionary.csv", index=False)

    timing = []
    checked = 0
    for cell, targets in tab.groupby("cell"):
        valid = cu[(cu.cell == cell) & cu.t_start_degC.between(20, 30)].sort_values("num_cycles_checkup")
        times = valid.timestamp_s.to_numpy()
        eoc_path = RAW / "cell_eocv2" / f"cell_eocv2_{cell}.csv"
        eis_path = RAW / "cell_eisv2" / f"cell_eisv2_{cell}.csv"
        pls_path = RAW / "cell_plsv2" / f"cell_plsv2_{cell}.csv"
        for p in [eoc_path, eis_path, pls_path]:
            fingerprints.append(dict(path=str(p).replace(str(ROOT) + '/', '').replace(str(Path.home()) + '/', '~/'), sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        eoc = pd.read_csv(eoc_path, sep=";", usecols=EOC_COLS)
        eis = pd.read_csv(eis_path, sep=";", usecols=EIS_COLS)
        pls = pd.read_csv(pls_path, sep=";", usecols=PLS_COLS)
        # Reproduce the stored electrical features before assessing their source times.
        rebuilt = eis_features(eis, times).join(pls_features(pls, times), how="outer")
        rebuilt = rebuilt.join(eoc_features(eoc, times), how="outer")
        electrical = [c for c in feats if c.startswith(("cu_", "cyc_", "eis_", "pls_"))]
        actual = targets[electrical].to_numpy()
        expected = rebuilt.reindex(targets.camp)[electrical].to_numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10, equal_nan=True)
        all_checkups = eoc[(eoc.cyc_condition == 2) & (eoc.cyc_charged == 0)].sort_values("timestamp_s")
        assert np.isclose(targets.q_ref_Ah, -all_checkups.iloc[0].delta_q_dischg_Ah).all()
        for target in targets.itertuples():
            position = int(target.camp)
            previous = valid.iloc[position]
            current = valid.iloc[position + 1]
            assert int(current.num_cycles_checkup) == target.checkup_index
            assert np.isclose(target.soh, current.q_cu_dischg_Ah / target.q_ref_Ah)
            raw_previous = all_checkups[all_checkups.num_cycles_checkup == previous.num_cycles_checkup].iloc[0]
            for derived, raw in CU_MAP.items():
                np.testing.assert_allclose(getattr(target, derived), raw_previous[raw], equal_nan=True)
            np.testing.assert_allclose(target.cu_q_Ah, previous.q_cu_dischg_Ah)
            early, late = times[position], times[position + 1]
            duration = float(eoc.loc[eoc.timestamp_s == late, "cyc_duration_s"].iloc[0])
            selections = {
                "previous_checkup": pd.Series([previous.timestamp_s]),
                "eis": eis.loc[(eis.is_rt == 1) & (eis.valid == 1) &
                               eis.timestamp_s.ge(early) & eis.timestamp_s.lt(late), "timestamp_s"],
                "pulse": pls.loc[(pls.is_rt == 1) & pls.timestamp_s.ge(early) &
                                 pls.timestamp_s.lt(late), "timestamp_s"],
                "aging_cycles": eoc.loc[(eoc.cyc_condition == 1) & (eoc.cyc_charged == 0) &
                                        eoc.timestamp_s.ge(early) & eoc.timestamp_s.lt(late), "timestamp_s"],
            }
            for family, source_times in selections.items():
                latest = source_times.max()
                timing.append(dict(cell=cell, parameter_id=int(target.parameter_id),
                                   checkup_index=target.checkup_index, family=family,
                                   n_source_rows=len(source_times), source_latest_s=latest,
                                   target_timestamp_s=late,
                                   gap_to_target_timestamp_s=late - latest,
                                   gap_to_inferred_discharge_start_s=late - duration - latest))
        checked += 1
        if checked % 40 == 0:
            print(f"Raw provenance checked: {checked}/228 cells", flush=True)
    timing = pd.DataFrame(timing)
    timing.to_csv(OUT / "kit_provenance_timing.csv", index=False)
    present = timing.n_source_rows.gt(0)
    assert timing.loc[present, "gap_to_target_timestamp_s"].gt(0).all()

    # One global line per held-out protocol. Median imputation is training-fold-only.
    probes = []
    correlations = []
    fold_rows = []
    audited_features = [c for c in feats if c.startswith(("cu_", "cyc_"))]
    for col in audited_features:
        for cell, g in tab.groupby("cell"):
            g = g.dropna(subset=[col, "soh"])
            if len(g) >= 3 and g[col].std() > 0 and g.soh.std() > 0:
                correlations.append(dict(feature=col, cell=cell,
                                         r=float(np.corrcoef(g[col], g.soh)[0, 1]), n=len(g)))
        for held in sorted(tab.parameter_id.unique()):
            tr, te = tab[tab.parameter_id != held], tab[tab.parameter_id == held]
            median = tr[col].median()
            assert np.isfinite(median)
            x = tr[col].fillna(median).to_numpy()
            z = te[col].fillna(median).to_numpy()
            if np.ptp(x) == 0:
                pred = np.full(len(te), tr.soh.mean())
            else:
                slope, intercept = np.polyfit(x, tr.soh, 1)
                pred = slope * z + intercept
            fold_rows.append(dict(feature=col, parameter_id=int(held), n_rows=len(te),
                                  mae_pp=float(np.mean(np.abs(pred - te.soh)) * 100)))
        f = pd.DataFrame(fold_rows)
        f = f[f.feature == col]
        rs = [abs(r["r"]) for r in correlations if r["feature"] == col]
        probes.append(dict(feature=col, n_protocols=len(f), n_rows=len(tab),
                           observed_rows=int(tab[col].notna().sum()),
                           median_abs_within_cell_r=float(np.median(rs)) if rs else np.nan,
                           cells_with_correlation=len(rs),
                           lopo_mae_pp=f.mae_pp.mean(), worst_protocol_mae_pp=f.mae_pp.max()))
    pd.DataFrame(probes).to_csv(OUT / "kit_provenance_probes.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(OUT / "kit_provenance_probe_folds.csv", index=False)
    pd.DataFrame(correlations).to_csv(OUT / "kit_provenance_correlations.csv", index=False)
    provenance = dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      inputs=fingerprints, n_cells=checked, n_rows=len(tab),
                      prediction_clock="elapsed_days at target EOC timestamp; other electrical inputs historical",
                      n_inferred_start_violations=int((timing.loc[present, "gap_to_inferred_discharge_start_s"] <= 0).sum()),
                      n_electrical_features=len(electrical), audited_features=audited_features)
    (OUT / "kit_provenance_inputs.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(timing.groupby("family").agg(
        rows=("n_source_rows", "size"), present=("n_source_rows", lambda s: int(s.gt(0).sum())),
        min_gap_s=("gap_to_target_timestamp_s", "min"),
        min_inferred_start_gap_s=("gap_to_inferred_discharge_start_s", "min")).to_string())
    print(pd.DataFrame(probes).sort_values("lopo_mae_pp").round(4).to_string(index=False))
    print("Rebuilt electrical features match every stored row; lagged check-up values verified.")


if __name__ == "__main__":
    main()
