"""Leave-one-feature-group-out ablation for the KIT LOPO benchmark.

Tree gain share is unreliable under multicollinearity.  This script measures what the
model actually loses when a feature group is removed, and how far each group gets alone.

Protocol is identical to scripts/run_kit_benchmark.py --stage tab-one: leave-one-
protocol-out over 76 protocols, protocol-grouped inner selection of one config from the
3-point XGBoost grid, imputer + scaler fitted on training protocols only, 5 seeds.
Only the feature column list changes.

Stages
  groups  one (variant, seed) LOPO run -> a part CSV
  single  one-feature LOPO models, one feature per invocation
  perm    held-out marginal-replacement importance, individual and grouped
  collect aggregate the part CSVs into outputs/kit_ablation_*.csv
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from run_kit_benchmark import (TAB_CONFIGS, inner_split, load, make_tab,  # noqa: E402
                               per_protocol, run_tabular)
from kit_features import feature_columns  # noqa: E402

DER = Path(os.path.expanduser("~/battery-data/kit/derived"))
PARTS = DER / "kit_ablation_parts"
OUT = ROOT / "outputs"
MODEL = "XGBoost"
N_PERM_REPEATS = 10


def groups(tab, feats):
    """Feature-group membership, derived from src/kit_features.py naming."""
    design = feature_columns(tab, "D")
    g = {
        "impedance": [c for c in feats if c.startswith("eis_")],
        "pulse": [c for c in feats if c.startswith("pls_")],
        "efficiency": [c for c in feats if c.startswith(("cu_", "cyc_"))],
        "design": [c for c in feats if c in design],
    }
    # Throughput / cycle-count features are set-B only and absent from set A by
    # construction, so there is no 5th group to remove from the main model.
    g["throughput"] = []
    assert sum(len(v) for v in g.values()) == len(feats), "groups must partition set A"
    return g


SELF_REF = ["eis_zratio_s10", "eis_zratio_s50", "eis_zratio_s90",
            "eis_re_1000Hz_grow", "eis_re_1Hz_grow", "eis_re_0.1Hz_grow",
            "eis_im_min_grow"]

# Leave-one-feature-out candidates: the highest-ranked features under held-out
# permutation, plus elapsed_days (which has a very small share of the tree gain).
LOFO = ["cu_ocv_end", "cyc_ee", "eis_re_1Hz_grow", "cyc_ce", "age_type",
        "eis_z_s50", "elapsed_days"]


def variants(tab, feats):
    g = groups(tab, feats)
    v = {"full": list(feats)}
    for name, cols in g.items():
        if not cols:
            continue
        v[f"drop_{name}"] = [c for c in feats if c not in cols]
        v[f"only_{name}"] = list(cols)
    v["drop_eis_zratio_s50"] = [c for c in feats if c != "eis_zratio_s50"]
    v["drop_eis_zratio_all"] = [c for c in feats if not c.startswith("eis_zratio_")]
    v["drop_eis_selfref"] = [c for c in feats if c not in SELF_REF]
    v["only_eis_selfref"] = [c for c in feats if c in SELF_REF]
    # both diagnostic families at once: tests whether impedance and the efficiency /
    # OCV block are substitutes for each other rather than independent contributors.
    v["drop_impedance_efficiency"] = [c for c in feats
                                      if c not in g["impedance"] + g["efficiency"]]
    for c in LOFO:
        v[f"drop_{c}"] = [x for x in feats if x != c]
    return v


# ------------------------------------------------------------------ permutation

def perm_importance(tab, feats, seed, rng_seed=0):
    """Held-out marginal-replacement importance.

    For every LOPO fold the model is fitted exactly as in the benchmark, then the
    held-out protocol's rows are re-scored with one feature (or one whole group)
    replaced by values drawn with replacement from the TRAINING protocols' rows.
    Groups are drawn jointly (one random training row supplies the whole block), so
    within-group correlation is preserved and only the group's association with the
    target is broken.  Importance is the increase in protocol-balanced LOPO MAE.
    Never computed on training data.
    """
    G = {k: v for k, v in groups(tab, feats).items() if v}
    blocks = {f"feature::{c}": [c] for c in feats}
    blocks.update({f"group::{k}": v for k, v in G.items()})
    idx = {c: feats.index(c) for c in feats}

    prot = sorted(tab.parameter_id.unique())
    X = tab[feats].to_numpy(np.float64)
    y = tab.soh.to_numpy(np.float64)
    rng = np.random.default_rng(rng_seed + 1000 * seed)
    rows = []
    for held in prot:
        tr = [p for p in prot if p != held]
        inner, val = inner_split(tr, seed)
        mi = tab.parameter_id.isin(inner).to_numpy()
        mv = tab.parameter_id.isin(val).to_numpy()
        best = None
        for ci, cfg in enumerate(TAB_CONFIGS[MODEL]):
            m = make_tab(MODEL, cfg, seed).fit(X[mi], y[mi])
            e = float(np.mean(np.abs(m.predict(X[mv]) - y[mv])))
            if best is None or e < best[0]:
                best = (e, ci)
        mt = tab.parameter_id.isin(tr).to_numpy()
        me = (tab.parameter_id == held).to_numpy()
        m = make_tab(MODEL, TAB_CONFIGS[MODEL][best[1]], seed).fit(X[mt], y[mt])
        Xe, ye = X[me], y[me]
        Xtr = X[mt]
        base = float(np.mean(np.abs(m.predict(Xe) - ye))) * 100.0
        rows.append(dict(seed=seed, parameter_id=held, block="baseline", mae=base))
        for bname, cols in blocks.items():
            j = [idx[c] for c in cols]
            maes = []
            for _ in range(N_PERM_REPEATS):
                Xp = Xe.copy()
                donor = rng.integers(0, len(Xtr), size=len(Xe))
                Xp[:, j] = Xtr[np.ix_(donor, j)]
                maes.append(float(np.mean(np.abs(m.predict(Xp) - ye))) * 100.0)
            rows.append(dict(seed=seed, parameter_id=held, block=bname,
                             mae=float(np.mean(maes))))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ aggregation

def summarise_parts(pattern, label_from):
    from scipy import stats as sst
    parts = sorted(PARTS.glob(pattern))
    if not parts:
        raise SystemExit(f"no parts matching {pattern}")
    pp = []
    for p in parts:
        d = pd.read_csv(p)
        d["model"] = label_from(p.name)
        pp.append(per_protocol(d))
    pp = pd.concat(pp, ignore_index=True)

    seedm = pp.groupby(["model", "seed"])[["mae", "rmse", "r2"]].mean().reset_index()
    agg = seedm.groupby("model").agg(
        n_seeds=("mae", "size"), mae_mean=("mae", "mean"), mae_sd=("mae", "std"),
        rmse_mean=("rmse", "mean"), r2_mean=("r2", "mean")).reset_index()

    # paired Wilcoxon over the 76 protocols against the full 54-column model
    mat = pp.groupby(["model", "parameter_id"])["mae"].mean().unstack()
    if "full" in mat.index:
        ref = mat.loc["full"]
        stat = []
        for m in mat.index:
            d = (mat.loc[m] - ref).dropna()
            p = np.nan if m == "full" else sst.wilcoxon(d).pvalue
            stat.append(dict(model=m, delta_vs_full=float(d.mean()),
                             protocols_worse=int((d > 0).sum()), p_wilcoxon=p))
        agg = agg.merge(pd.DataFrame(stat), on="model")
    return agg.sort_values("mae_mean"), pp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["groups", "single", "perm", "collect", "list"])
    ap.add_argument("--variant")
    ap.add_argument("--feature")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tab, feats = load("A")
    PARTS.mkdir(parents=True, exist_ok=True)

    if args.stage == "list":
        for k, v in groups(tab, feats).items():
            print(f"{k:12s} {len(v):2d}  {' '.join(v)}")
        for k, v in variants(tab, feats).items():
            print(f"variant {k:24s} {len(v):2d} columns")
        return

    if args.stage == "collect":
        gsum, gpp = summarise_parts("g_*.csv", lambda n: n[2:].rsplit("_s", 1)[0])
        gsum.to_csv(OUT / "kit_ablation_groups.csv", index=False)
        gpp.to_csv(OUT / "kit_ablation_groups_perprotocol.csv", index=False)
        print(gsum.round(4).to_string(index=False))
        if list(PARTS.glob("f_*.csv")):
            ssum, _ = summarise_parts("f_*.csv", lambda n: n[2:].rsplit("_s", 1)[0])
            ssum.to_csv(OUT / "kit_ablation_single.csv", index=False)
            print("\nsingle-feature models, best 10:")
            print(ssum.head(10).round(4).to_string(index=False))
        pf = sorted(PARTS.glob("perm_*.csv"))
        if pf:
            d = pd.concat([pd.read_csv(p) for p in pf], ignore_index=True)
            bal = d.groupby(["block", "seed"]).mae.mean().unstack("block")
            base = bal.pop("baseline")
            imp = bal.sub(base, axis=0)
            res = pd.DataFrame(dict(delta_mae_pp=imp.mean(), sd=imp.std(),
                                    n_seeds=imp.count())).reset_index()
            res = res.sort_values("delta_mae_pp", ascending=False)
            res.to_csv(OUT / "kit_ablation_permutation.csv", index=False)
            print(f"\nheld-out marginal-replacement importance (baseline MAE "
                  f"{base.mean():.4f} pp):")
            print(res.head(15).round(4).to_string(index=False))
        return

    t0 = time.perf_counter()
    if args.stage == "perm":
        f = PARTS / f"perm_s{args.seed}.csv"
        if f.exists():
            print(f"skip {f.name}")
            return
        perm_importance(tab, feats, args.seed).to_csv(f, index=False)
    elif args.stage == "groups":
        cols = variants(tab, feats)[args.variant]
        f = PARTS / f"g_{args.variant}_s{args.seed}.csv"
        if f.exists():
            print(f"skip {f.name}")
            return
        run_tabular(MODEL, tab, cols, [args.seed]).to_csv(f, index=False)
    else:
        f = PARTS / f"f_{args.feature}_s{args.seed}.csv"
        if f.exists():
            print(f"skip {f.name}")
            return
        run_tabular(MODEL, tab, [args.feature], [args.seed]).to_csv(f, index=False)
    print(f"{f.name}: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
