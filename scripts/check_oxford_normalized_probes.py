"""Check whether self-referenced labels remove the Oxford measurement proxy.

Single-feature global LOCO OLS only; no primary benchmark is changed. Initial-cell
denominators use the first characterization entry, available for subsequent entries.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path.home() / "battery-data/oxford/cleanroom/cleanroom_oxford_features.csv"
OUT = ROOT / "outputs"


def main():
    d = pd.read_csv(SOURCE).sort_values(["cell", "cycle"]).reset_index(drop=True)
    initial = d.groupby("cell").first()
    d["q_normalized"] = 100 * d.C1dc_q_abs / d.cell.map(initial.C1dc_q_abs)
    d["throughput_normalized"] = 100 * d.d_efc_leaky / d.cell.map(initial.efc_inc)
    d["causal_throughput_normalized"] = 100 * d.d_efc_causal / d.cell.map(initial.efc_inc)
    np.testing.assert_allclose(d.q_normalized, d.soh_selfref, rtol=1e-12)
    first = d.groupby("cell").cumcount().eq(0)
    features = ["C1dc_q_abs", "d_efc_leaky", "q_normalized", "throughput_normalized",
                "d_efc_causal", "causal_throughput_normalized"]
    rows = []
    folds = []
    for subset, mask in [("all_entries", np.ones(len(d), dtype=bool)),
                         ("after_initial_entry", ~first)]:
        for feature in features:
            if subset == "all_entries" and "causal" in feature:
                continue  # causal first-row difference is an undefined fill placeholder
            data = d.loc[mask]
            losses = []
            for cell in sorted(data.cell.unique()):
                tr, te = data[data.cell != cell], data[data.cell == cell]
                slope, intercept = np.polyfit(tr[feature], tr.soh_selfref, 1)
                pred = slope * te[feature] + intercept
                loss = float(np.mean(np.abs(pred - te.soh_selfref)))
                losses.append(loss)
                folds.append(dict(subset=subset, feature=feature, cell=cell,
                                  n_rows=len(te), mae_pp=loss))
            rows.append(dict(subset=subset, feature=feature, target="soh_selfref",
                             n_rows=len(data), n_cells=data.cell.nunique(),
                             loco_mae_pp=float(np.mean(losses)), worst_cell_mae_pp=max(losses)))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "oxford_normalized_probes.csv", index=False)
    pd.DataFrame(folds).to_csv(OUT / "oxford_normalized_probe_folds.csv", index=False)
    (OUT / "oxford_normalized_probe_provenance.json").write_text(json.dumps(dict(
        source=str(SOURCE), source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        target="100 * current C1 discharge capacity / first-entry C1 discharge capacity",
        qualification="current-measurement probes are diagnostic controls, not prospective estimators",
        no_model_selection_on_test_cells=True), indent=2) + "\n")
    print(result.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
