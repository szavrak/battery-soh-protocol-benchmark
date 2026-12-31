"""Score stored small-dataset predictions on identical points for all 11 models.

Oxford tabular replay/grouped-inner predictions come from
validate_oxford_tabular_predictions.py. No fitting is performed in this collector.
Original tables and prediction parts are read-only.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
BASE = Path.home() / "battery-data"
MODELS = ["RandomForest", "ExtraTrees", "HistGradientBoosting", "XGBoost", "LightGBM",
          "Ridge", "MLP", "GRU", "LSTM", "TCN", "Transformer"]
TREES = {"RandomForest", "ExtraTrees", "HistGradientBoosting", "XGBoost", "LightGBM"}
SEQUENCES = {"GRU", "LSTM", "TCN", "Transformer"}
KEY = ["seed", "cell", "point_idx"]


def exact_signed_rank(differences):
    """Conditional sign enumeration, including tied absolute ranks and zero removal."""
    d = np.asarray(differences)
    d = d[d != 0]
    if len(d) == 0:
        return 1.0
    ranks = rankdata(np.abs(d))
    total = ranks.sum()
    observed = min(ranks[d > 0].sum(), ranks[d < 0].sum())
    signs = ((np.arange(2 ** len(d))[:, None] >> np.arange(len(d))) & 1)
    positive = signs @ ranks
    null = np.minimum(positive, total - positive)
    return float(np.mean(null <= observed + 1e-10))


def main():
    paths = []
    summaries = []
    percell = []
    test_rows = []
    coverage = []
    for dataset, folder in [("oxford", "oxford/derived/dl_parts"),
                            ("nasa4", "nasa/derived/parts_nasa4"),
                            ("nasart", "nasa/derived/parts_nasart"),
                            ("calce", "calce/derived/parts_calce")]:
        files = sorted((BASE / folder).glob("*_N0.csv"))
        paths.extend(files)
        source = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
        source = source[source.model.isin(MODELS) &
                        (((source.model.isin(SEQUENCES)) & source.k.eq(5)) |
                         ((~source.model.isin(SEQUENCES)) & source.k.eq(1)))].copy()
        arms = ["stored"]
        if dataset == "oxford":
            p = OUT / "validation/oxford_tabular_predictions.csv"
            paths.append(p)
            trees = pd.read_csv(p)
            arms = ["saved_config_replay", "grouped_inner"]
        for arm in arms:
            d = source.copy()
            if dataset == "oxford":
                d = pd.concat([d[~d.model.isin(TREES)], trees[trees.arm == arm]], ignore_index=True)
            assert set(d.model) == set(MODELS)
            assert not d.duplicated(["model", *KEY]).any()
            assert d.groupby("model").seed.nunique().eq(5).all()
            canonical = d[(d.model == "XGBoost") & (d.seed == 0)][["cell", "point_idx", "y"]]
            assert not canonical.duplicated(["cell", "point_idx"]).any()
            canonical = canonical.rename(columns={"y": "canonical_y"})
            d = d.merge(canonical, on=["cell", "point_idx"], validate="many_to_one")
            max_y_difference = float(np.max(np.abs(d.y - d.canonical_y)))
            assert max_y_difference < 1e-5  # Stored neural targets were float32.
            cells = sorted(canonical.cell.unique())
            # Baseline fit uses all native training-cell labels, irrespective of scoring subset.
            dummy = []
            for seed in range(5):
                for held in cells:
                    tr = canonical[canonical.cell != held]
                    te = canonical[canonical.cell == held]
                    dummy.append(pd.DataFrame(dict(model="Mean", k=1, seed=seed, cell=held,
                                                   point_idx=te.point_idx, y=te.canonical_y,
                                                   canonical_y=te.canonical_y, pred=tr.canonical_y.mean())))
            d = pd.concat([d, *dummy], ignore_index=True)
            common_keys = None
            for _, group in d.groupby("model"):
                keys = set(map(tuple, group[KEY].to_numpy()))
                common_keys = keys if common_keys is None else common_keys & keys
            expected = d[(d.model == "XGBoost") & d.point_idx.ge(4)]
            assert common_keys == set(map(tuple, expected[KEY].to_numpy()))
            common_mask = np.array([tuple(r) in common_keys for r in d[KEY].to_numpy()])
            coverage.append(dict(dataset=dataset, arm=arm, n_cells=len(cells),
                                  native_unique_rows=len(canonical),
                                  common_unique_rows=len(common_keys) // 5,
                                  excluded_warmup_rows=4 * len(cells),
                                  max_target_roundoff_pp=max_y_difference))
            for subset, selected in [("native", d), ("common_idx_ge_4", d[common_mask])]:
                selected = selected.copy()
                selected["target"] = selected.y if subset == "native" else selected.canonical_y
                selected["abs_error"] = np.abs(selected.pred - selected.target)
                selected["sq_error"] = (selected.pred - selected.target) ** 2
                pc = selected.groupby(["model", "seed", "cell"]).agg(
                    mae=("abs_error", "mean"), mse=("sq_error", "mean"), n_rows=("y", "size")).reset_index()
                pc["rmse"] = np.sqrt(pc.mse)
                pc.insert(0, "subset", subset)
                pc.insert(0, "arm", arm)
                pc.insert(0, "dataset", dataset)
                percell.append(pc)
                seed = pc.groupby(["model", "seed"])[["mae", "rmse"]].mean().reset_index()
                summary = seed.groupby("model").agg(
                    mae_mean=("mae", "mean"), mae_seed_sd=("mae", "std"),
                    rmse_mean=("rmse", "mean"), rmse_seed_sd=("rmse", "std")).reset_index()
                summary["rank"] = summary.mae_mean.rank(method="average")
                summary.insert(0, "subset", subset)
                summary.insert(0, "arm", arm)
                summary.insert(0, "dataset", dataset)
                summaries.append(summary)
                matrix = pc[pc.model.isin(MODELS)].groupby(["cell", "model"]).mae.mean().unstack()[MODELS]
                statistic, probability = friedmanchisquare(*(matrix[c] for c in MODELS))
                pair_p = []
                for i, first in enumerate(MODELS):
                    for second in MODELS[i + 1:]:
                        pair_p.append(exact_signed_rank(matrix[first] - matrix[second]))
                ordered = sorted(pair_p)
                rejected = 0
                for i, probability_pair in enumerate(ordered):
                    if probability_pair > 0.05 / (len(ordered) - i):
                        break
                    rejected += 1
                lookup = summary.set_index("model").mae_mean
                test_rows.append(dict(dataset=dataset, arm=arm, subset=subset,
                                      n_cells=len(cells), n_models=len(MODELS),
                                      friedman_chi2=statistic, friedman_p=probability,
                                      exact_wilcoxon_holm_pairs=rejected, n_comparisons=len(pair_p),
                                      max_sequence_mae=max(lookup[m] for m in SEQUENCES),
                                      min_tree_mae=min(lookup[m] for m in TREES),
                                      all_sequences_below_all_trees=bool(
                                          max(lookup[m] for m in SEQUENCES) < min(lookup[m] for m in TREES))))
    all_summaries = pd.concat(summaries, ignore_index=True)
    all_summaries.to_csv(OUT / "small_common_rows_summary.csv", index=False)
    pd.concat(percell, ignore_index=True).to_csv(OUT / "small_common_rows_percell.csv", index=False)
    pd.DataFrame(coverage).to_csv(OUT / "small_common_rows_coverage.csv", index=False)
    pd.DataFrame(test_rows).to_csv(OUT / "small_common_rows_statistics.csv", index=False)
    provenance = dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      n_models=11, n_seeds=5, common_subset="point_idx >= 4, exact key intersection verified",
                      common_targets="canonical full-precision tabular labels; float32 neural roundoff checked",
                      inference="conditional exploratory comparisons; folds share training data",
                      inputs=[dict(path=str(p).replace(str(ROOT) + '/', '').replace(str(Path.home()) + '/', '~/'), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                              for p in sorted(set(paths))])
    (OUT / "small_common_rows_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(pd.DataFrame(coverage).to_string(index=False))
    print(all_summaries[all_summaries.subset.eq("common_idx_ge_4")].pivot_table(
        index="model", columns=["dataset", "arm"], values="mae_mean").round(4).to_string())
    print(pd.DataFrame(test_rows).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
