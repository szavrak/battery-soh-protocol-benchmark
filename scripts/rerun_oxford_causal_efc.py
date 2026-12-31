"""Rebuild the Oxford feature table with a CAUSAL EFC and re-run the LOCO benchmark.

The defect: `oxford_build_features.py` accumulates the current characterisation
point's C1dc discharge charge into EFC, so EFC(k) - EFC(k-1) contains the target
up to a constant. Measured on the Oxford .mat, the four segments of every one of
the 519 characterisation entries run in the order

    C1dc -> C1ch -> OCVdc -> OCVch

so the 1C discharge that defines `soh_pct` is the FIRST thing that happens at a
characterisation point. A throughput counter that is strictly causal with respect
to that measurement therefore contains nothing from the current point at all:

    efc(k)      = (1/740 mAh) * sum_{j<k} (|q_C1ch(j)| + |q_C1dc(j)|)     causal
    efc_incl(k) = efc(k) + (|q_C1ch(k)| + |q_C1dc(k)|) / 740 mAh          leaky (old `efc`)

Same convention as `src/nasa_calce_features.py` / `build_nasa_features.py`, but
stricter: on NASA the charge precedes the discharge, so the causal EFC there may
include the current cycle's charge. On Oxford it may not.

IC peak and mean temperature are untouched.

Stages:
    features  build the causal table                (~2 min)
    channel   within-cell corr(diff EFC, SOH)       (seconds)
    trees     nested LOCO, tree/kernel models       (~25 min per target)
    dl-one    one (model, k, N) sequence job        (minutes)
    collect   merge the sequence parts into tables
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oxford_build_features import C_NOM, MAT, clean, ic_peak  # noqa: E402
import oxford_run_loco  # noqa: E402

# NOTE: `run_dl_sweep` (and therefore torch) is imported lazily inside the sequence
# stages. Importing torch into the parent process segfaults the joblib/loky workers
# that GridSearchCV forks in the `trees` stage (torch + fork + OpenMP on macOS).

DERIVED = Path.home() / "battery-data/oxford/derived"
FEATURES_CSV = DERIVED / "oxford_features_causal_sg11p3.csv"
PARTS = DERIVED / "dl_parts_causal"


# ------------------------------------------------------------------ features

def build_causal(sg_window=11, sg_poly=3):
    d = scipy.io.loadmat(MAT, squeeze_me=True, struct_as_record=False)
    rows = []
    for cell in [f"Cell{i}" for i in range(1, 9)]:
        efc = 0.0  # throughput strictly before the current point's C1dc
        for name in sorted(d[cell]._fieldnames):
            e = getattr(d[cell], name)
            q_dc = float(np.abs(e.C1dc.q).max())
            q_ch = float(np.abs(e.C1ch.q).max())
            T = np.concatenate([np.asarray(e.C1ch.T), np.asarray(e.C1dc.T)])
            rows.append(
                dict(
                    cell=cell,
                    cycle=int(name[3:]),
                    efc=efc,
                    efc_incl=efc + (q_ch + q_dc) / C_NOM,
                    ic_peak=ic_peak(e.C1ch, sg_window, sg_poly),
                    t_mean=float(T.mean()),
                    capacity_mah=q_dc,
                    soh_pct=100.0 * q_dc / C_NOM,
                    soh_pct_ocvch=100.0 * float(np.abs(e.OCVch.q).max()) / C_NOM,
                )
            )
            efc += (q_ch + q_dc) / C_NOM
    return pd.DataFrame(rows)


def check_against_leaky(df):
    """The only column that may differ from the shipped table is EFC."""
    old = pd.read_csv(DERIVED / "oxford_features_sg11p3.csv")
    assert len(old) == len(df), (len(old), len(df))
    m = old.merge(df, on=["cell", "cycle"], suffixes=("_old", "_new"))
    assert len(m) == len(old)
    for c in ["ic_peak", "t_mean", "capacity_mah", "soh_pct", "soh_pct_ocvch"]:
        d = np.abs(m[f"{c}_old"] - m[f"{c}_new"]).max()
        assert d < 1e-9 * np.abs(m[f"{c}_old"]).max(), f"{c} changed by {d}"
    d = np.abs(m["efc_old"] - m["efc_incl"]).max()
    print(f"ic_peak/t_mean/targets match the leaky table to CSV round-off; "
          f"max|efc_old - efc_incl_new| = {d:.3e}")


# ------------------------------------------------------------------ channel

def channel(df, out):
    """Within-cell correlation between the differenced EFC and SOH."""
    rows = []
    for cell, g in df.groupby("cell"):
        g = g.sort_values("cycle")
        for col in ["efc_incl", "efc"]:
            for tgt in ["soh_pct", "soh_pct_ocvch"]:
                dd = np.diff(g[col].to_numpy())
                y = g[tgt].to_numpy()[1:]
                rows.append(dict(cell=cell, efc_col=col, target=tgt, n=len(y),
                                 r=float(np.corrcoef(dd, y)[0, 1]),
                                 r_level=float(np.corrcoef(g[col].to_numpy(),
                                                           g[tgt].to_numpy())[0, 1])))
    r = pd.DataFrame(rows)
    r.to_csv(out, index=False)
    print(r.pivot_table(index="cell", columns=["efc_col", "target"], values="r").round(4).to_string())

    # How exploitable is it in practice? LOCO probe: ONE global straight line from the
    # differenced EFC to SOH, fit on 7 cells, scored on the 8th. No other feature.
    probe = []
    for col in ["efc_incl", "efc"]:
        d = df.sort_values(["cell", "cycle"]).copy()
        d["dx"] = d.groupby("cell")[col].diff()
        d = d.dropna(subset=["dx"])
        for tgt in ["soh_pct", "soh_pct_ocvch"]:
            maes = []
            for cell in sorted(d.cell.unique()):
                tr, te = d[d.cell != cell], d[d.cell == cell]
                a, b = np.polyfit(tr.dx, tr[tgt], 1)
                maes.append(float(np.mean(np.abs(a * te.dx + b - te[tgt]))))
            probe.append(dict(efc_col=col, target=tgt, loco_mae=float(np.mean(maes)),
                              worst_cell_mae=float(np.max(maes))))
    pr = pd.DataFrame(probe)
    pr.to_csv(str(out).replace(".csv", "_probe.csv"), index=False)
    print("\nLOCO oracle probe (single feature = differenced EFC, OLS):")
    print(pr.round(4).to_string(index=False))
    return r


# ------------------------------------------------------------------ compare

LEAKY_PARTS = Path.home() / "battery-data/oxford/derived/dl_parts"


def _dl_table(parts_dir, N):
    """Per-(model,k) LOCO MAE mean+/-SD over seeds, from per-point prediction parts."""
    import run_dl_sweep
    files = sorted(parts_dir.glob(f"*_N{N}.csv"))
    if not files:
        return None
    preds = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    agg, cellm = run_dl_sweep.summarise(preds, tag="native")
    return agg, cellm


def compare():
    """Before (leaky EFC) vs after (causal EFC), per model, trees and sequence models."""
    rows = []

    # --- trees. `before` = the shipped reproduction CSVs, plus an in-run efc_incl control.
    tree_files = [
        ("soh_pct", "before (shipped)", Path("outputs/oxford/loco_c1dc_sg11.csv")),
        ("soh_pct", "before (re-run efc_incl)", Path("outputs/oxford_causal/loco_soh_pct_efc_incl.csv")),
        ("soh_pct", "after (causal efc)", Path("outputs/oxford_causal/loco_soh_pct_efc.csv")),
        ("soh_pct_ocvch", "before (shipped)", Path("outputs/oxford/loco_ocvch_sg11.csv")),
        ("soh_pct_ocvch", "before (re-run efc_incl)",
         Path("outputs/oxford_causal/loco_soh_pct_ocvch_efc_incl.csv")),
        ("soh_pct_ocvch", "after (causal efc)", Path("outputs/oxford_causal/loco_soh_pct_ocvch_efc.csv")),
    ]
    for target, tag, f in tree_files:
        if not f.exists():
            print(f"MISSING {f}")
            continue
        d = pd.read_csv(f)
        d = d[d.model != "FLAML"]
        per_seed = d.groupby(["model", "seed"])[["mae", "rmse"]].mean()
        for model, g in per_seed.groupby("model"):
            rows.append(dict(family="tree/kernel", target=target, variant=tag, model=model, k=1,
                             mae=g.mae.mean(), mae_sd=g.mae.std(),
                             rmse=g.rmse.mean(), n_seeds=len(g)))

    # --- sequence models. `before` = the leaky-EFC parts written by run_dl_sweep.
    for tag, d in [("before (leaky efc)", LEAKY_PARTS), ("after (causal efc)", PARTS)]:
        got = _dl_table(d, 0)
        if got is None:
            print(f"MISSING sequence parts in {d}")
            continue
        agg, _ = got
        for _, r in agg.iterrows():
            rows.append(dict(family="sequence/NN", target="soh_pct", variant=tag,
                             model=r.model, k=int(r.k), mae=r.mae_mean, mae_sd=r.mae_sd,
                             rmse=r.rmse_mean, n_seeds=5))

    out = pd.DataFrame(rows)
    out.to_csv("outputs/oxford_causal_before_after.csv", index=False)

    piv = out.pivot_table(index=["family", "target", "model", "k"], columns="variant", values="mae")
    for b in ["before (shipped)", "before (leaky efc)", "before (re-run efc_incl)"]:
        if b in piv.columns:
            piv[f"delta vs {b}"] = piv["after (causal efc)"] - piv[b]
    print(piv.round(4).to_string())

    # early-life
    el = []
    for N in (8, 16, 23):
        for tag, d in [("before (leaky efc)", LEAKY_PARTS), ("after (causal efc)", PARTS)]:
            got = _dl_table(d, N)
            if got is None:
                continue
            agg, _ = got
            for _, r in agg.iterrows():
                el.append(dict(N=N, variant=tag, model=r.model, k=int(r.k),
                               mae=r.mae_mean, mae_sd=r.mae_sd, rmse=r.rmse_mean))
    if el:
        e = pd.DataFrame(el)
        e.to_csv("outputs/oxford_causal_earlylife_before_after.csv", index=False)
        pe = e.pivot_table(index=["model", "k", "N"], columns="variant", values="mae")
        if "before (leaky efc)" in pe.columns:
            pe["delta"] = pe["after (causal efc)"] - pe["before (leaky efc)"]
        print("\n--- early life")
        print(pe.round(4).to_string())


# ------------------------------------------------------------------ main

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True,
                   choices=["features", "channel", "trees", "dl-one", "collect", "compare"])
    p.add_argument("--target", default="soh_pct")
    p.add_argument("--efc-col", default="efc")
    p.add_argument("--model")
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("-o", "--out")
    a = p.parse_args()

    DERIVED.mkdir(parents=True, exist_ok=True)
    PARTS.mkdir(parents=True, exist_ok=True)

    if a.stage == "features":
        df = clean(build_causal())
        check_against_leaky(df)
        df.to_csv(FEATURES_CSV, index=False)
        print(df.groupby("cell").agg(n=("soh_pct", "size"), efc_max=("efc", "max"),
                                     efc_incl_max=("efc_incl", "max")).round(3).to_string())
        print(f"\n{len(df)} rows -> {FEATURES_CSV}")
        return

    df = pd.read_csv(FEATURES_CSV)

    if a.stage == "channel":
        channel(df, a.out)
        return

    if a.stage == "trees":
        res = oxford_run_loco.run(df, a.target, list(range(a.seeds)), 0, a.efc_col, None)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        res.to_csv(a.out, index=False)
        per_seed = res.groupby(["model", "seed"]).mae.mean()
        print(per_seed.groupby("model").agg(["mean", "std"]).round(4).to_string())
        return

    if a.stage == "compare":
        compare()
        return

    import run_dl_sweep
    import torch
    torch.set_num_threads(1)

    if a.stage == "dl-one":
        f = PARTS / f"{a.model}_k{a.k}_N{a.limit}.csv"
        if f.exists():
            print(f"skip {f.name}")
            return
        cells = sorted(df.cell.unique())
        seeds = list(range(a.seeds))
        lim = a.limit or None
        if a.model in ("Mean", "Ridge"):
            out = run_dl_sweep.run_ref(a.model, df, cells, seeds, train_limit=lim)
        else:
            out = run_dl_sweep.run_variant(a.model, a.k, df, cells, seeds, train_limit=lim)
        if out is None:
            print(f"{f.name}: NO SEQUENCES AVAILABLE")
            return
        out.to_csv(f, index=False)
        print(f"wrote {f.name}")
        return

    # collect
    def load(N):
        parts = sorted(PARTS.glob(f"*_N{N}.csv"))
        return pd.concat([pd.read_csv(x) for x in parts], ignore_index=True), parts

    preds, parts = load(0)
    print(f"full: {len(parts)} parts, {len(preds)} rows")
    agg, cellm = run_dl_sweep.summarise(preds, tag="native")
    agg.to_csv("outputs/oxford_causal_dl_loco_full.csv", index=False)
    cellm.to_csv("outputs/oxford_causal_dl_loco_percell.csv", index=False)
    print(agg.sort_values("mae_mean").to_string(index=False))

    rows = []
    for N in (8, 16, 23):
        pr, parts = load(N)
        ag, _ = run_dl_sweep.summarise(pr, tag="native")
        ag.insert(0, "N", N)
        rows.append(ag)
        print(f"--- N={N} ({len(parts)} parts)")
        print(ag.sort_values("mae_mean").to_string(index=False))
    pd.concat(rows, ignore_index=True).to_csv("outputs/oxford_causal_dl_earlylife.csv", index=False)


if __name__ == "__main__":
    main()
