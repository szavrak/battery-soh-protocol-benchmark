# Protocol-Disjoint Benchmarking of Lithium-Ion State-of-Health Estimators

Code and stored results for the article by Sultan Zavrak, Ali İhsan Aygün and Osman Dikmen
(Duzce University).

Eleven model families are tested on the KIT campaign (76 aging protocols, 228 cells) by holding out
one whole protocol at a time, and on four small sets from Oxford, NASA and CALCE by holding out one
cell at a time.

## Contents

| Path | Content |
|---|---|
| `src/` | Feature definitions and neural network models |
| `scripts/` | Feature builders, benchmark runners, checks and statistics |
| `outputs/` | Stored results: per protocol, per cell and per seed, with input hashes |
| `stored-predictions.tar.xz` | Point predictions of all models (11 MB, 152 MB unpacked) |
| `requirements.txt` | Library versions. Python 3.12, CPU only |

## Recompute the statistics without training

```sh
pip install -r requirements.txt
tar -xJf stored-predictions.tar.xz -C ~          # creates ~/battery-data
python scripts/friedman_table.py                 # Friedman tests (Table 5)
python scripts/run_significance_tests.py         # rank tests
python scripts/rescore_small_datasets_common_rows.py   # small sets on common rows
```

The results are written to `outputs/`.

## Full run

The raw data are not redistributed. Get them from their publishers and unpack them below `~/battery-data`:

| Data | Source | Folder |
|---|---|---|
| KIT, result data v2 | <https://doi.org/10.35097/1969> | `kit/extracted` |
| Oxford Battery Degradation Dataset 1 | <https://doi.org/10.5287/bodleian:KO2kdmYGg> | `oxford` |
| NASA battery data | <https://data.nasa.gov/dataset/li-ion-battery-aging-datasets> | `nasa/extracted` |
| CALCE CS2-35 to CS2-38 | <https://calce.umd.edu/battery-data> | `calce` |

```sh
export OMP_NUM_THREADS=1        # needed when LightGBM and torch share a process tree

# features
python scripts/extract_checkups.py
python scripts/build_kit_features.py
python scripts/oxford_build_features.py --sg-window 11 --sg-poly 3 -o ~/battery-data/oxford/derived/oxford_features_sg11p3.csv
python scripts/build_nasa_features.py -o ~/battery-data/nasa/derived/nasa_features.csv
python scripts/build_calce_features.py -o ~/battery-data/calce/derived/calce_features.csv

# KIT benchmark, one process per model
for m in RandomForest ExtraTrees HistGradientBoosting XGBoost LightGBM Ridge; do
  python scripts/run_kit_benchmark.py --stage tab-one --model $m --set A --seeds 5
done
python scripts/run_kit_benchmark.py --stage dl-one --model MLP --k 1 --set A --seeds 5
for m in GRU LSTM TCN Transformer; do
  python scripts/run_kit_benchmark.py --stage dl-one --model $m --k 5 --set A --seeds 5
done
python scripts/run_kit_benchmark.py --stage collect --set A --limit 0
python scripts/run_kit_benchmark.py --stage stats --set A --limit 0
```

On an Apple M1 Max the tabular models take from seconds to about an hour each. The TCN takes about 11.5 hours.
The docstring of each script gives its options.

## Which script supports which result

| Article | Script |
|---|---|
| KIT accuracy (Table 3) | `run_kit_benchmark.py` |
| One cell versus one protocol held out | `run_kit_split_comparison.py` |
| Feature groups removed | `run_kit_ablation.py` |
| Replicate dispersion (Section 3.2) | `run_variance_decomposition.py`, `align_kit_replicate_reference.py` |
| Small sets (Table 4) | `run_nasa_calce_benchmark.py`, `run_dl_sweep.py`, `oxford_run_loco.py`, `validate_oxford_tabular_predictions.py`, `rescore_small_datasets_common_rows.py`, `compute_dummy_baselines.py` |
| Friedman and signed-rank tests (Table 5) | `friedman_table.py`, `run_significance_tests.py` |
| Resampling checks (Supporting Information S3) | `run_effective_n_bootstrap.py` |
| Feature timing on KIT (Supporting Information S1.2) | `audit_kit_feature_provenance.py` |
| Oxford measurement case (Section 3.4, Supporting Information S4) | `cleanroom_oxford.py`, `check_oxford_normalized_probes.py`, `rerun_oxford_causal_efc.py`, `reconcile_detrend.py`, `oxford_kadem_released_features.py`, `oxford_sg_sweep.py` |

In some result tables, the column `arm` names the variant of an experiment.

## License

The MIT License in `LICENSE` covers the code in `src/` and `scripts/`. It does not cover the stored results and
predictions in `outputs/` and `stored-predictions.tar.xz`, which derive from the datasets below and stay subject to their terms.

## Data terms

KIT is published under CC BY 4.0 and Oxford under the Open Database License. NASA and CALCE state no license; cite the source.
The stored predictions contain the measured state of health next to the predicted value.
