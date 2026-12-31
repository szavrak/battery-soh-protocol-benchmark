"""Between-vs-within-protocol variance decomposition (ICC) and the empirical noise
floor for the KIT triplicate grid.

One-way random-effects model with the aging protocol (parameter_id) as the grouping
factor over the 76 x 3 design. Balanced formulas are used, so only protocols whose
three replicates are all present at the checkpoint in question enter an estimate.

Inputs : ~/battery-data/kit/derived/{cell_cfg,checkups}.parquet  (extract_checkups.py)
Outputs: outputs/noise_floor.csv, outputs/icc_scalar_targets.csv,
         outputs/sigma_within_by_factor.csv, outputs/protocol_divergence.csv
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import chi2, f as f_dist

DERIVED = os.path.expanduser("~/battery-data/kit/derived")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{PROJ}/outputs"

Q_NOMINAL_AH = 3.0          # cell nominal capacity, recovered from KIT's own soh_cap definition
CU_T_RANGE = (20.0, 30.0)   # a check-up is only comparable if measured at room temperature
CHECKPOINTS = [1, 2, 3, 5, 8, 12, 16, 20, 24, 28]
EFC_POINTS = [50, 100, 200, 400, 800]
FACTORS = ["age_type", "age_temp", "age_soc", "age_chg_rate", "age_dischg_rate",
           "age_profile"]


# ----------------------------------------------------------------- statistics
def icc_oneway(y):
    """y: (k, 3) array, one row per protocol. Balanced one-way random effects."""
    k, n = y.shape
    gm = y.mean(1)
    msb = n * ((gm - y.mean()) ** 2).sum() / (k - 1)
    ssw = ((y - gm[:, None]) ** 2).sum()
    df_w = k * (n - 1)
    msw = ssw / df_w
    s2b = max((msb - msw) / n, 0.0)
    icc = s2b / (s2b + msw) if s2b + msw > 0 else np.nan

    f_obs = msb / msw
    fl = f_obs / f_dist.ppf(0.975, k - 1, df_w)
    fu = f_obs / f_dist.ppf(0.025, k - 1, df_w)
    return dict(
        k_protocols=k, df_within=df_w,
        sigma_between=np.sqrt(s2b), sigma_within=np.sqrt(msw),
        icc=icc,
        icc_lo=(fl - 1) / (fl + n - 1), icc_hi=(fu - 1) / (fu + n - 1),
        sigma_within_lo=np.sqrt(ssw / chi2.ppf(0.975, df_w)),
        sigma_within_hi=np.sqrt(ssw / chi2.ppf(0.025, df_w)),
        inflation=1 / np.sqrt(1 - icc) if icc is not np.nan and icc < 1 else np.nan,
        ssw=ssw,
    )


def icc_pooled_over_checkpoints(cu, ks, restrict=None, value="soh"):
    """Pool the one-way ANOVA over several checkpoints: protocols are the groups and
    the grand mean is taken within each checkpoint, so no aging-state effect leaks
    into sigma_between. Nominal df; repeated checkpoints of one triplet are
    correlated, so the effective df is smaller than reported."""
    ssb = ssw = df_b = df_w = 0.0
    used = []
    for k in ks:
        d = cu[cu.k == k]
        if restrict is not None:
            d = d[d.parameter_id.isin(restrict)]
        y, pids = complete_triplets(d, value)
        if len(y) < 2:
            continue
        gm = y.mean(1)
        ssb += 3 * ((gm - y.mean()) ** 2).sum()
        ssw += ((y - gm[:, None]) ** 2).sum()
        df_b += len(y) - 1
        df_w += len(y) * 2
        used.append((k, len(y)))
    msb, msw = ssb / df_b, ssw / df_w
    s2b = max((msb - msw) / 3, 0.0)
    icc = s2b / (s2b + msw)
    fl = (msb / msw) / f_dist.ppf(0.975, df_b, df_w)
    fu = (msb / msw) / f_dist.ppf(0.025, df_b, df_w)
    return dict(
        checkpoints=str(used), df_between=int(df_b), df_within=int(df_w),
        sigma_within=np.sqrt(msw), sigma_between=np.sqrt(s2b), icc=icc,
        icc_lo=(fl - 1) / (fl + 2), icc_hi=(fu - 1) / (fu + 2),
        inflation=1 / np.sqrt(1 - icc),
        sigma_within_lo=np.sqrt(ssw / chi2.ppf(0.975, df_w)),
        sigma_within_hi=np.sqrt(ssw / chi2.ppf(0.025, df_w)))


def complete_triplets(df, value):
    """(k, 3) matrix of `value` for protocols with all 3 replicates present."""
    w = df.pivot_table(index="parameter_id", columns="parameter_nr", values=value)
    w = w.reindex(columns=[1.0, 2.0, 3.0]).dropna()
    return w.values, w.index.values


# ------------------------------------------------------------------ data prep
def load():
    cfg = pd.read_parquet(f"{DERIVED}/cell_cfg.parquet")
    cu = pd.read_parquet(f"{DERIVED}/checkups.parquet")
    keep = ["cell", "parameter_id", "parameter_nr", "slave_id"] + FACTORS + \
           ["V_max_cyc_V", "V_min_cyc_V"]
    cu = cu.merge(cfg[keep], on="cell")
    cu = cu[cu.parameter_id > 0].copy()          # drop the 12 calibration cells
    cu["k"] = cu.num_cycles_checkup.astype(int)

    bad_t = ~cu.t_start_degC.between(*CU_T_RANGE)
    print(f"excluded {bad_t.sum()} check-ups measured outside "
          f"{CU_T_RANGE[0]}-{CU_T_RANGE[1]} degC:")
    print(cu.loc[bad_t, ["cell", "k", "t_start_degC", "q_cu_dischg_Ah"]].to_string(index=False))
    cu = cu[~bad_t].copy()

    t0 = cu[cu.k == 0].set_index("cell")
    cu["q_ref_k0"] = cu.cell.map(t0.q_cu_dischg_Ah)
    med3 = (cu[cu.k <= 2].groupby("cell").q_cu_dischg_Ah
            .agg(["median", "size"]))
    cu["q_ref_med3"] = cu.cell.map(med3["median"].where(med3["size"] == 3))
    cu["days"] = (cu.timestamp_s - cu.cell.map(t0.timestamp_s)) / 86400.0
    cu["soh"] = cu.q_cu_dischg_Ah / cu.q_ref_k0
    cu["soh_med3"] = cu.q_cu_dischg_Ah / cu.q_ref_med3
    cu["efc"] = cu.total_q_dischg_cyc_OT_Ah / Q_NOMINAL_AH
    return cfg, cu


def crossing(df, level, xcol):
    """First linear-interpolated crossing of SOH below `level`, in units of xcol."""
    out = {}
    for cell, g in df.groupby("cell"):
        g = g.sort_values("k")
        s, x = g.soh.values, g[xcol].values
        below = np.nonzero(s < level)[0]
        if len(below) == 0 or below[0] == 0:
            continue                                    # censored, or already below
        i = below[0]
        w = (s[i - 1] - level) / (s[i - 1] - s[i])
        out[cell] = x[i - 1] + w * (x[i] - x[i - 1])
    return pd.Series(out, name=f"x_to_{int(level * 100)}")


def interp_at(df, xcol, xq, ycol="soh"):
    """SOH interpolated at a matched value of xcol (no extrapolation)."""
    out = {}
    for cell, g in df.groupby("cell"):
        g = g.sort_values(xcol)
        x, y = g[xcol].values, g[ycol].values
        if len(x) < 2 or xq < x[0] or xq > x[-1]:
            continue
        out[cell] = float(np.interp(xq, x, y))
    return pd.Series(out)


# ----------------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    cfg, cu = load()

    agg = cfg[cfg.parameter_id > 0].groupby("parameter_id").size()
    print(f"\nprotocols: {len(agg)}; replicates per protocol: "
          f"{agg.value_counts().to_dict()}; aging cells: {int(agg.sum())}")
    print(f"calibration cells (parameter_id == 0): "
          f"{(cfg.parameter_id == 0).sum()} -- excluded, and they carry no check-up rows")

    n_cu = cu.groupby("cell").size()
    print(f"\nusable check-ups per cell: min {n_cu.min()}, q25 {n_cu.quantile(.25):.0f}, "
          f"median {n_cu.median():.0f}, q75 {n_cu.quantile(.75):.0f}, max {n_cu.max()}; "
          f"total {len(cu)} rows over {cu.cell.nunique()} cells")

    meta = cfg[cfg.parameter_id > 0].drop_duplicates("parameter_id").set_index("parameter_id")

    # ---- negative control: raw BOL capacity, before any aging has happened
    rows = []
    y, _ = complete_triplets(cu[cu.k == 0], "q_cu_dischg_Ah")
    r = icc_oneway(y)
    r.update(target="Q_checkup0_Ah (BOL negative control)", checkpoint=0, days=0.0, unit="Ah")
    rows.append(r)

    # ---- SOH at matched check-up index (== matched calendar time)
    for k in CHECKPOINTS:
        sub = cu[cu.k == k]
        if sub.empty:
            continue
        y, _ = complete_triplets(sub, "soh")
        if len(y) < 5:
            continue
        r = icc_oneway(y)
        r.update(target="SOH (Q_ref = check-up 0)", checkpoint=k,
                 days=float(sub.days.median()), unit="SOH fraction")
        rows.append(r)
        # sensitivity: raw capacity, and the median-of-first-3 reference
        for val, name in [("q_cu_dischg_Ah", "Q_checkup_Ah (unnormalised)"),
                          ("soh_med3", "SOH (Q_ref = median of check-ups 0-2)")]:
            y2, _ = complete_triplets(sub, val)
            if len(y2) < 5:
                continue
            r2 = icc_oneway(y2)
            r2.update(target=name, checkpoint=k, days=float(sub.days.median()),
                      unit="Ah" if val.startswith("q") else "SOH fraction")
            rows.append(r2)

    nf = pd.DataFrame(rows)
    nf["sigma_within_pct"] = np.where(nf.unit == "SOH fraction",
                                      nf.sigma_within * 100, np.nan)
    cols = ["target", "checkpoint", "days", "unit", "k_protocols", "df_within",
            "sigma_within", "sigma_within_lo", "sigma_within_hi", "sigma_within_pct",
            "sigma_between", "icc", "icc_lo", "icc_hi", "inflation"]
    nf[cols].to_csv(f"{OUT}/noise_floor.csv", index=False)
    print("\n=== noise floor / ICC at matched check-ups ===")
    print(nf[nf.target.str.startswith("SOH (Q_ref = check-up 0)") |
             nf.target.str.contains("negative control")][cols].to_string(index=False))

    # pooled sigma_within over all complete-triplet checkpoints, k >= 1
    pooled = {}
    for name, col in [("all", None), ("age_type=1", 1), ("age_type=2", 2), ("age_type=3", 3)]:
        d = cu if col is None else cu[cu.age_type == col]
        ssw = dfw = 0.0
        for k in sorted(d.k.unique()):
            if k == 0:
                continue
            y, _ = complete_triplets(d[d.k == k], "soh")
            if len(y) == 0:
                continue
            ssw += ((y - y.mean(1)[:, None]) ** 2).sum()
            dfw += y.shape[0] * 2
        pooled[name] = (np.sqrt(ssw / dfw), dfw,
                        np.sqrt(ssw / chi2.ppf(0.975, dfw)),
                        np.sqrt(ssw / chi2.ppf(0.025, dfw)))
    print("\npooled sigma_within over all check-ups k>=1 (SOH fraction) "
          "[nominal df; repeated check-ups of one triplet are correlated]:")
    for kk, (s, d, lo, hi) in pooled.items():
        print(f"  {kk:<12} sigma_within = {s:.5f} ({s*100:.3f} %)  "
              f"95% CI [{lo:.5f}, {hi:.5f}]  nominal df = {int(d)}")

    # ---- pooled-over-checkpoints ICC, and the same on fixed (balanced) panels
    #      the checkpoint-wise rows above sit on different surviving protocol subsets,
    #      so a fixed panel is needed before sigma_within(k) can be read as a trend
    all_k = sorted(kk for kk in cu.k.unique() if kk >= 1)
    panel12 = set(complete_triplets(cu[cu.k == 12], "soh")[1])
    panel28 = set(complete_triplets(cu[cu.k == 28], "soh")[1])
    prows = []
    for name, ks, restrict in [
            ("all protocols, k>=1 (unbalanced panel)", all_k, None),
            ("all protocols, checkpoint subset", CHECKPOINTS, None),
            (f"fixed panel: {len(panel12)} protocols alive at k=12, k=1..12",
             list(range(1, 13)), panel12),
            (f"fixed panel: {len(panel28)} protocols alive at k=28, k=1..28",
             list(range(1, 29)), panel28),
            ("age_type=1 (calendar), k>=1", all_k,
             set(meta[meta.age_type == 1].index)),
            ("age_type=2 (cyclic), k>=1", all_k, set(meta[meta.age_type == 2].index)),
            ("age_type=3 (profile), k>=1", all_k, set(meta[meta.age_type == 3].index)),
    ]:
        r = icc_pooled_over_checkpoints(cu, ks, restrict)
        r["subset"] = name
        prows.append(r)
    pl = pd.DataFrame(prows)
    pcols = ["subset", "df_between", "df_within", "sigma_within", "sigma_within_lo",
             "sigma_within_hi", "sigma_between", "icc", "icc_lo", "icc_hi", "inflation"]
    pl[pcols + ["checkpoints"]].to_csv(f"{OUT}/icc_pooled.csv", index=False)
    print("\n=== pooled-over-checkpoints ICC (SOH, Q_ref = check-up 0) ===")
    print(pl[pcols].to_string(index=False))

    print("\n=== sigma_within(k) on the fixed panel of "
          f"{len(panel28)} protocols that reach k=28 ===")
    for k in CHECKPOINTS:
        y, _ = complete_triplets(cu[(cu.k == k) & (cu.parameter_id.isin(panel28))], "soh")
        if len(y) == 0:
            continue
        r = icc_oneway(y)
        print(f"  k={k:2d}  n_prot={r['k_protocols']:2d}  "
              f"sigma_within={r['sigma_within']*100:6.3f} %  ICC={r['icc']:.4f}  "
              f"mean SOH={y.mean():.4f}")

    # ---- scalar per-cell degradation summaries
    srows = []
    scalars = {}
    for lvl in (0.95, 0.90):
        for xcol, unit in [("k", "check-ups"), ("days", "days")]:
            s = crossing(cu, lvl, xcol)
            scalars[f"{unit}_to_{int(lvl*100)}"] = s
            d = cu[["cell", "parameter_id", "parameter_nr"]].drop_duplicates().merge(
                s.rename("v"), left_on="cell", right_index=True)
            y, _ = complete_triplets(d, "v")
            r = icc_oneway(y)
            r.update(target=f"{unit} to {int(lvl*100)}% SOH", unit=unit,
                     n_cells_reaching=len(s))
            srows.append(r)

    fade = ((1 - cu[cu.k == 3].set_index("cell").soh) /
            cu[cu.k == 3].set_index("cell").days)
    scalars["fade_rate_per_day_k3"] = fade
    d = cu[["cell", "parameter_id", "parameter_nr"]].drop_duplicates().merge(
        fade.rename("v"), left_on="cell", right_index=True)
    y, _ = complete_triplets(d, "v")
    r = icc_oneway(y)
    r.update(target="early fade rate (1-SOH at check-up 3)/days",
             unit="SOH fraction per day", n_cells_reaching=len(fade))
    srows.append(r)

    sc = pd.DataFrame(srows)
    scols = ["target", "unit", "n_cells_reaching", "k_protocols", "df_within",
             "sigma_within", "sigma_within_lo", "sigma_within_hi", "sigma_between",
             "icc", "icc_lo", "icc_hi", "inflation"]
    sc[scols].to_csv(f"{OUT}/icc_scalar_targets.csv", index=False)
    print("\n=== ICC on scalar per-cell degradation summaries ===")
    print(sc[scols].to_string(index=False))

    # ---- matched equivalent-full-cycle checkpoints (cyclic + profile modes only)
    cyc = cu[cu.age_type.isin([2, 3])]
    erows = []
    for e in EFC_POINTS:
        s = interp_at(cyc, "efc", e)
        d = cyc[["cell", "parameter_id", "parameter_nr"]].drop_duplicates().merge(
            s.rename("v"), left_on="cell", right_index=True)
        y, _ = complete_triplets(d, "v")
        if len(y) < 5:
            print(f"  EFC {e}: only {len(y)} complete triplets -- skipped")
            continue
        r = icc_oneway(y)
        r.update(target=f"SOH at {e} EFC (age_type 2 and 3 only)", checkpoint=e,
                 unit="SOH fraction", n_cells=len(s))
        erows.append(r)
    ef = pd.DataFrame(erows)
    if len(ef):
        ef.to_csv(f"{OUT}/icc_efc_checkpoints.csv", index=False)
        print("\n=== ICC at matched equivalent full cycles ===")
        print(ef[["target", "n_cells", "k_protocols", "df_within", "sigma_within",
                  "sigma_between", "icc", "icc_lo", "icc_hi", "inflation"]]
              .to_string(index=False))

    # ---- noise floor as a function of aging state, binned by triplet-mean SOH.
    #      This is composition-free in a way the checkpoint-wise rows are not: every
    #      (protocol, check-up) triplet is assigned to the bin of its own mean SOH.
    brows = []
    edges = [1.01, 0.98, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.0]
    trip = []
    for k in sorted(kk for kk in cu.k.unique() if kk >= 1):
        y, pids = complete_triplets(cu[cu.k == k], "soh")
        for row, pid in zip(y, pids):
            trip.append((pid, k, row.mean(), ((row - row.mean()) ** 2).sum()))
    trip = pd.DataFrame(trip, columns=["parameter_id", "k", "mean_soh", "ssw"])
    for hi, lo in zip(edges[:-1], edges[1:]):
        b = trip[(trip.mean_soh < hi) & (trip.mean_soh >= lo)]
        if len(b) < 5:
            continue
        dfw = 2 * len(b)
        s = np.sqrt(b.ssw.sum() / dfw)
        brows.append(dict(soh_bin=f"[{lo:.2f}, {hi:.2f})", n_triplets=len(b), df=dfw,
                          sigma_within=s, sigma_within_pct=s * 100,
                          ci_lo=np.sqrt(b.ssw.sum() / chi2.ppf(0.975, dfw)),
                          ci_hi=np.sqrt(b.ssw.sum() / chi2.ppf(0.025, dfw))))
    sb = pd.DataFrame(brows)
    sb.to_csv(f"{OUT}/sigma_within_by_soh_level.csv", index=False)
    print("\n=== noise floor by aging state (bin of the triplet-mean SOH) ===")
    print(sb.to_string(index=False))

    # ---- sigma_within by grid factor (pooled over checkpoints k >= 1)
    frows = []
    for fac in FACTORS:
        for lvl, d in cu.groupby(fac):
            ssw = dfw = 0.0
            for k in sorted(d.k.unique()):
                if k == 0:
                    continue
                y, _ = complete_triplets(d[d.k == k], "soh")
                if len(y) == 0:
                    continue
                ssw += ((y - y.mean(1)[:, None]) ** 2).sum()
                dfw += y.shape[0] * 2
            if dfw < 10:
                continue
            y3, _ = complete_triplets(d[d.k == 3], "soh")
            frows.append(dict(
                factor=fac, level=lvl, n_protocols=d.parameter_id.nunique(),
                sigma_within_pooled=np.sqrt(ssw / dfw), df=int(dfw),
                ci_lo=np.sqrt(ssw / chi2.ppf(0.975, dfw)),
                ci_hi=np.sqrt(ssw / chi2.ppf(0.025, dfw)),
                sigma_within_k3=(np.sqrt(((y3 - y3.mean(1)[:, None]) ** 2).sum()
                                         / (y3.shape[0] * 2)) if len(y3) else np.nan),
                n_triplets_k3=len(y3)))
    fb = pd.DataFrame(frows)
    fb.to_csv(f"{OUT}/sigma_within_by_factor.csv", index=False)
    print("\n=== pooled sigma_within by grid factor (SOH fraction, k>=1) ===")
    print(fb.to_string(index=False))

    # ---- protocols whose replicates diverge
    div = []
    for pid, d in cu.groupby("parameter_id"):
        w = d.pivot_table(index="k", columns="parameter_nr", values="soh")
        w = w.reindex(columns=[1.0, 2.0, 3.0]).dropna()
        if w.empty:
            continue
        rng = (w.max(1) - w.min(1))
        pre = rng[w.mean(1) >= 0.80]
        div.append(dict(parameter_id=pid, age_type=meta.age_type[pid],
                        age_temp=meta.age_temp[pid], age_soc=meta.age_soc[pid],
                        age_chg_rate=meta.age_chg_rate[pid],
                        age_dischg_rate=meta.age_dischg_rate[pid],
                        age_profile=meta.age_profile[pid],
                        n_common_checkups=len(w), max_replicate_range=rng.max(),
                        k_at_max=int(rng.idxmax()),
                        mean_soh_at_max=float(w.mean(1)[rng.idxmax()]),
                        max_range_above_80pct=(pre.max() if len(pre) else np.nan),
                        n_checkups_per_replicate=str(sorted(
                            d.groupby("parameter_nr").size().tolist()))))
    dv = pd.DataFrame(div).sort_values("max_replicate_range", ascending=False)
    dv.to_csv(f"{OUT}/protocol_divergence.csv", index=False)
    print("\n=== 12 protocols with the widest replicate spread (max range over "
          "common check-ups) ===")
    print(dv.head(12).to_string(index=False))
    print("\n=== 8 protocols with the widest replicate spread while still above "
          "80% SOH (pre-knee) ===")
    print(dv.sort_values("max_range_above_80pct", ascending=False)
          .head(8).to_string(index=False))

    print(f"\nwrote CSVs to {OUT}")


if __name__ == "__main__":
    main()
