"""Match KIT prediction errors to complete-triplet replicate dispersion.

No fitting. Existing prediction parts and published replicate summaries are read-only.
Writes outputs/kit_matched_reference_*.csv and an input-provenance JSON file.
Run: python scripts/align_kit_replicate_reference.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DER = Path.home() / "battery-data/kit/derived"
OUT = ROOT / "outputs"
EDGES = [(0.98, 1.01), (0.95, 0.98), (0.90, 0.95), (0.85, 0.90),
         (0.80, 0.85), (0.75, 0.80), (0.70, 0.75), (0.00, 0.70)]
KEY = ["parameter_id", "cell", "checkup_index"]
GROUP = ["parameter_id", "checkup_index"]
N_BOOT = 20000
BOOT_SEED = 20261024


def bin_labels(values):
    labels = pd.Series("", index=values.index)
    for lo, hi in EDGES:
        labels.loc[values.ge(lo) & values.lt(hi)] = f"[{lo:.2f}, {hi:.2f})"
    assert labels.ne("").all(), "SOH outside declared bins"
    return labels


def interval(values):
    finite = np.asarray(values)[np.isfinite(values)]
    return (*np.quantile(finite, [0.025, 0.975]), len(finite))


def main():
    paths = sorted((DER / "kit_parts").glob("*_A_N0.csv"))
    assert len(paths) == 11, "Expected all 11 full-data models"
    parts = [pd.read_csv(p, usecols=["model", "seed", *KEY, "y", "pred"])
             for p in paths]
    preds = pd.concat(parts, ignore_index=True)
    assert not preds.isna().any().any()
    assert np.isfinite(preds[["y", "pred"]].to_numpy()).all()
    assert not preds.duplicated(["model", "seed", *KEY]).any()
    assert set(preds.seed) == set(range(5))
    assert preds.model.nunique() == 11
    assert preds.groupby("model").seed.nunique().eq(5).all()
    assert preds.parameter_id.gt(0).all()
    base = (preds[(preds.model == "XGBoost") & (preds.seed == 0)]
            .sort_values(KEY).reset_index(drop=True))
    reference = base[[*KEY, "y"]]
    for _, d in preds.groupby(["model", "seed"]):
        pd.testing.assert_frame_equal(
            d[[*KEY, "y"]].sort_values(KEY).reset_index(drop=True), reference)
    assert len(reference) == 3768
    assert reference.parameter_id.nunique() == 76

    base["replicate"] = base.cell.str.extract(r"^P\d+_(\d+)_", expand=False).astype(int)
    assert set(base.replicate) == {1, 2, 3}
    sizes = base.groupby(GROUP).cell.transform("nunique")
    complete = base[sizes == 3].copy()
    assert complete.groupby(GROUP).replicate.nunique().eq(3).all()
    complete["triplet_mean_soh"] = complete.groupby(GROUP).y.transform("mean")
    complete["bin"] = bin_labels(complete.triplet_mean_soh)
    complete["within_sq_pp"] = ((complete.y - complete.triplet_mean_soh) * 100) ** 2
    triplets = complete.groupby([*GROUP, "bin"]).agg(
        ssw_pp=("within_sq_pp", "sum")).reset_index()
    cfg_path = DER / "cell_cfg.parquet"
    cfg = pd.read_parquet(cfg_path, columns=["parameter_id", "age_type"])
    cfg = cfg.drop_duplicates()
    assert not cfg.parameter_id.duplicated().any()
    triplets = triplets.merge(cfg, on="parameter_id", validate="many_to_one")

    published_path = OUT / "sigma_within_by_soh_level.csv"
    published = pd.read_csv(published_path).set_index("soh_bin")
    original_path = OUT / "kit_noise_floor_ratio_A_N0.csv"
    original_metrics = pd.read_csv(original_path).set_index(["model", "bin"])
    for label, d in triplets.groupby("bin"):
        assert len(d) == published.loc[label, "n_triplets"]
        np.testing.assert_allclose(
            np.sqrt(d.ssw_pp.sum() / (2 * len(d))),
            published.loc[label, "sigma_within_pct"], rtol=1e-10)

    labels = [f"[{lo:.2f}, {hi:.2f})" for lo, hi in EDGES]
    protocols = sorted(base.parameter_id.unique())
    counts = np.random.default_rng(BOOT_SEED).multinomial(
        len(protocols), np.full(len(protocols), 1 / len(protocols)), size=N_BOOT)
    stats = []
    population = []
    old_labels = bin_labels(base.y)
    complete_individual_labels = bin_labels(complete.y)
    for label in labels:
        d = triplets[triplets.bin == label]
        assigned = complete[complete.bin == label]
        population.append(dict(
            bin=label, original_individual_rows=int((old_labels == label).sum()),
            complete_individual_rows=int((complete_individual_labels == label).sum()),
            matched_triplet_mean_rows=len(assigned), n_triplets=len(d),
            n_protocols=d.parameter_id.nunique(),
            individual_to_triplet_bin_migrations=int(
                (bin_labels(assigned.y) != label).sum())))
    pd.DataFrame(population).to_csv(OUT / "kit_matched_reference_population.csv", index=False)

    composition = []
    for (label, mode), d in triplets.groupby(["bin", "age_type"]):
        composition.append(dict(bin=label, age_type=int(mode), n_triplets=len(d),
                                n_protocols=d.parameter_id.nunique(),
                                sigma_within_pp=np.sqrt(d.ssw_pp.sum() / (2 * len(d)))))
    pd.DataFrame(composition).to_csv(OUT / "kit_matched_reference_composition.csv", index=False)

    membership = complete[[*KEY, "bin"]]
    matched = preds.merge(membership, on=KEY, validate="many_to_one")
    matched["error_pp"] = (matched.pred - matched.y) * 100
    matched["error_mean_pp"] = matched.groupby(["model", "seed", *GROUP]).error_pp.transform("mean")
    matched["error_sq_pp"] = matched.error_pp ** 2
    matched["error_mean_sq_pp"] = matched.error_mean_pp ** 2
    matched["error_within_sq_pp"] = (matched.error_pp - matched.error_mean_pp) ** 2
    cells = matched.groupby(["model", *KEY, "bin"])[
        ["error_sq_pp", "error_mean_sq_pp", "error_within_sq_pp"]].mean().reset_index()
    # Mean squared errors over the 5 fitted seeds, not errors of an ensemble prediction.
    for model, md in cells.groupby("model"):
        old = preds[preds.model == model]
        old_bin = bin_labels(old.y)
        complete_model = matched[matched.model == model]
        complete_bin = bin_labels(complete_model.y)
        for label in ["pooled", *labels]:
            t = triplets if label == "pooled" else triplets[triplets.bin == label]
            d = md if label == "pooled" else md[md.bin == label]
            original = old if label == "pooled" else old[old_bin == label]
            individual_complete = (complete_model if label == "pooled" else
                                   complete_model[complete_bin == label])
            n = len(d)
            assert n == 3 * len(t)
            mse = d.error_sq_pp.mean()
            between_mse = d.error_mean_sq_pp.mean()
            within_mse = d.error_within_sq_pp.mean()
            np.testing.assert_allclose(mse, between_mse + within_mse, rtol=1e-12)
            sd = np.sqrt(t.ssw_pp.sum() / (2 * len(t)))
            sd_sums = t.groupby("parameter_id").ssw_pp.sum().reindex(protocols, fill_value=0).to_numpy()
            nt_sums = t.groupby("parameter_id").size().reindex(protocols, fill_value=0).to_numpy()
            sse_sums = d.groupby("parameter_id").error_sq_pp.sum().reindex(protocols, fill_value=0).to_numpy()
            boot_ssw = counts @ sd_sums
            boot_sse = counts @ sse_sums
            boot_nt = counts @ nt_sums
            with np.errstate(divide="ignore", invalid="ignore"):
                boot_rmse = np.sqrt(boot_sse / (3 * boot_nt))
                boot_sd = np.sqrt(boot_ssw / (2 * boot_nt))
                boot_ratio = boot_rmse / boot_sd
            rmse_lo, rmse_hi, _ = interval(boot_rmse)
            sd_lo, sd_hi, _ = interval(boot_sd)
            ratio_lo, ratio_hi, valid = interval(boot_ratio)
            old_rmse = np.sqrt(np.mean(((original.pred - original.y) * 100) ** 2))
            old_sd = 1.504 if label == "pooled" else round(published.loc[label, "sigma_within_pct"], 3)
            np.testing.assert_allclose(old_rmse, original_metrics.loc[(model, label), "rmse"], rtol=1e-10)
            np.testing.assert_allclose(old_rmse / old_sd, original_metrics.loc[(model, label), "ratio"], rtol=1e-10)
            stats.append(dict(
                model=model, bin=label, n_rows=n, n_triplets=len(t),
                n_protocols=t.parameter_id.nunique(), n_seeds=5,
                rmse_pp=np.sqrt(mse), rmse_ci_lo=rmse_lo, rmse_ci_hi=rmse_hi,
                sigma_within_pp=sd, sigma_ci_lo=sd_lo, sigma_ci_hi=sd_hi,
                ratio=np.sqrt(mse) / sd, ratio_ci_lo=ratio_lo, ratio_ci_hi=ratio_hi,
                bootstrap_valid=valid,
                empirical_triplet_mean_rmse_pp=sd * np.sqrt(2 / 3),
                triplet_mean_error_mse_pp=between_mse, within_triplet_error_mse_pp=within_mse,
                complete_individual_n_rows=len(individual_complete) // 5,
                complete_individual_rmse_pp=np.sqrt(individual_complete.error_sq_pp.mean()),
                original_rmse_pp=old_rmse, original_sigma_within_pp=old_sd,
                original_ratio=old_rmse / old_sd))
    result = pd.DataFrame(stats)
    result.to_csv(OUT / "kit_matched_reference_metrics.csv", index=False)
    provenance = dict(
        tag="A_N0", n_bootstrap=N_BOOT, bootstrap_seed=BOOT_SEED,
        bootstrap_unit="protocol; 76 draws; all checkpoints and siblings move together",
        inference_scope="conditional on stored fitted models; no retraining or seed resampling",
        n_original_rows=len(base), n_complete_rows=len(complete),
        n_incomplete_rows=len(base) - len(complete),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        numpy_version=np.__version__, pandas_version=pd.__version__,
        inputs=[dict(path=str(p).replace(str(ROOT) + '/', '').replace(str(Path.home()) + '/', '~/'), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                for p in [*paths, cfg_path, published_path, original_path]])
    (OUT / "kit_matched_reference_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Matched {len(complete)}/{len(base)} rows; {len(triplets)} complete triplets")
    print(result[result.model == "XGBoost"][[
        "bin", "n_protocols", "n_rows", "rmse_pp", "sigma_within_pp", "ratio",
        "ratio_ci_lo", "ratio_ci_hi", "original_ratio"]].round(4).to_string(index=False))
    print("Input hashes, published replicate SD reproduction and MSE decomposition verified.")


if __name__ == "__main__":
    main()
