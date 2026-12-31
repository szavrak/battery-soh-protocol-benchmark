"""Independent reconstruction of the Oxford throughput feature and its relation to the target.

Written from the raw .mat file and the dataset readme only. No code, constant or
intermediate file from the Oxford pipeline in this repository was read or imported.

Outputs go to ~/battery-data/oxford/cleanroom/ (never to derived/).

Usage:  python3 scripts/cleanroom_oxford.py
"""

import os
import numpy as np
import pandas as pd
import scipy.io

SEED = 0
np.random.seed(SEED)

MAT = os.path.expanduser("~/battery-data/oxford/Oxford_Battery_Degradation_Dataset_1.mat")
OUT = os.path.expanduser("~/battery-data/oxford/cleanroom")
C_NOM = 740.0  # mAh, Kokam SLPB533459H4 nominal capacity (readme)
SEGMENTS = ["C1dc", "C1ch", "OCVdc", "OCVch"]

# Cell5/cyc5000 is an aborted end-of-life characterisation: SOH falls 81.8 -> 61.6 pp
# in one step and the four segments disagree with each other (q_OCVch = 554 mAh against
# q_C1dc = 456 mAh, a ratio seen nowhere else). Excluding it takes 519 entries to 518,
# which is the row count of the table from oxford_build_features.py.
EXCLUDE = [("Cell5", "cyc5000")]


# ---------------------------------------------------------------- extraction

def segment_stats(seg):
    """Scalars derivable from one raw segment (t days, v V, q mAh, T degC)."""
    t = np.asarray(seg.t, dtype=float)
    v = np.asarray(seg.v, dtype=float)
    q = np.asarray(seg.q, dtype=float)
    T = np.asarray(seg.T, dtype=float)
    return {
        "t_start": t[0],
        "t_end": t[-1],
        "dur_s": (t[-1] - t[0]) * 86400.0,
        "q_abs": float(np.abs(q).max()),          # coulomb count over the segment
        "q_end": float(q[-1]),
        "energy_mwh": float(np.abs(np.trapezoid(v, q))),
        "v_min": float(v.min()),
        "v_max": float(v.max()),
        "T_mean": float(T.mean()),
        "n": len(t),
    }


def extract():
    mat = scipy.io.loadmat(MAT, squeeze_me=True, struct_as_record=False)
    rows = []
    for cell in [k for k in mat if not k.startswith("__")]:
        cobj = mat[cell]
        for ent in cobj._fieldnames:                      # cyc0000, cyc0100, ...
            eobj = getattr(cobj, ent)
            row = {"cell": cell, "entry": ent, "cycle": int(ent[3:])}
            for s in SEGMENTS:
                for k, val in segment_stats(getattr(eobj, s)).items():
                    row[f"{s}_{k}"] = val
            rows.append(row)
    df = pd.DataFrame(rows).sort_values(["cell", "cycle"]).reset_index(drop=True)
    return df


# ------------------------------------------------- targets, feature, probes

def build(df):
    # --- targets (both variants used in the article), from raw coulomb counts
    df["soh_c1dc"] = 100.0 * df["C1dc_q_abs"] / C_NOM
    df["soh_ocvch"] = 100.0 * df["OCVch_q_abs"] / C_NOM

    # --- charge throughput counter over the 1C characterisation pair
    inc = (df["C1ch_q_abs"] + df["C1dc_q_abs"]) / C_NOM
    df["efc_inc"] = inc
    g = df.groupby("cell", sort=False)
    df["efc_leaky"] = g["efc_inc"].cumsum()                       # includes point k
    df["efc_causal"] = df["efc_leaky"] - df["efc_inc"]            # only j < k

    # --- first differences (the feature under study)
    df["d_efc_leaky"] = df.groupby("cell", sort=False)["efc_leaky"].diff().fillna(
        df["efc_leaky"])                                          # k=0: efc(0) - 0
    df["d_efc_causal"] = df.groupby("cell", sort=False)["efc_causal"].diff().fillna(0.0)
    return df


def loco_ols(df, feat, target):
    """One feature, one global OLS line fit on 7 cells, scored on the 8th."""
    cells = sorted(df["cell"].unique())
    per = {}
    for held in cells:
        tr = df[df["cell"] != held]
        te = df[df["cell"] == held]
        b, a = np.polyfit(tr[feat].values, tr[target].values, 1)
        pred = a + b * te[feat].values
        per[held] = float(np.mean(np.abs(pred - te[target].values)))
    return float(np.mean(list(per.values()))), max(per.values()), per


def within_cell_r(df, feat, target):
    return {c: float(np.corrcoef(d[feat], d[target])[0, 1])
            for c, d in df.groupby("cell", sort=False)}


def detrended_r(df, feat, target, deg=3):
    """Correlate residuals after removing a smooth trend in cycle number from both."""
    out = {}
    for c, d in df.groupby("cell", sort=False):
        x = d["cycle"].values.astype(float)
        rx = d[feat].values - np.polyval(np.polyfit(x, d[feat].values, deg), x)
        ry = d[target].values - np.polyval(np.polyfit(x, d[target].values, deg), x)
        out[c] = float(np.corrcoef(rx, ry)[0, 1])
    return out


# ---------------------------------------------------------------------- main

def main():
    os.makedirs(OUT, exist_ok=True)
    full = extract()
    full.to_csv(f"{OUT}/cleanroom_oxford_raw.csv", index=False)
    keep = ~full.set_index(["cell", "entry"]).index.isin(EXCLUDE)
    df = build(full[keep].reset_index(drop=True))
    print(f"entries: {len(full)}  after exclusion: {len(df)}  "
          f"cells: {df['cell'].nunique()}")
    print("  BOL soh_c1dc per cell (first entry): " + "  ".join(
        f"{c}:{d['soh_c1dc'].iloc[0]:.2f}" for c, d in df.groupby("cell", sort=False)))
    print(f"  targets: r(soh_c1dc, soh_ocvch) = "
          f"{np.corrcoef(df.soh_c1dc, df.soh_ocvch)[0,1]:.5f}, "
          f"mean gap {(df.soh_ocvch - df.soh_c1dc).mean():+.3f} pp")
    # sensitivity: normalise each cell by its own first 1C discharge capacity
    df["soh_selfref"] = 100.0 * df["C1dc_q_abs"] / df.groupby("cell")[
        "C1dc_q_abs"].transform("first")

    # ---- 1. segment ordering, empirically from timestamps
    order_counts = {}
    for _, r in df.iterrows():
        key = " -> ".join(sorted(SEGMENTS, key=lambda s: r[f"{s}_t_start"]))
        order_counts[key] = order_counts.get(key, 0) + 1
    print("\n[1] segment start-time orderings:", order_counts)
    gap = (df["C1ch_t_start"] - df["C1dc_t_end"]) * 86400
    print(f"    gap C1dc_end -> C1ch_start (s): min {gap.min():.1f} "
          f"median {gap.median():.1f} max {gap.max():.1f}")
    print(f"    C1dc duration (s): median {df['C1dc_dur_s'].median():.0f}   "
          f"C1ch duration (s): median {df['C1ch_dur_s'].median():.0f}")
    span = (df["OCVch_t_end"] - df["C1dc_t_start"]) * 24
    print(f"    whole characterisation span (h): median {span.median():.1f}")
    prev_end = df.groupby("cell")["OCVch_t_end"].shift(1)
    lag = (df["C1dc_t_start"] - prev_end) * 24
    print(f"    gap prev entry end -> this C1dc start (h): min {lag.min():.2f} "
          f"n_negative {int((lag < 0).sum())}")
    print(f"    efc increment: mean {df['efc_inc'].mean():.4f} "
          f"sd {df['efc_inc'].std():.4f}; efc level sd {df['efc_leaky'].std():.2f}")

    # the causal feature is undefined at each cell's first point (no prior interval)
    df_c = df[df.groupby("cell").cumcount() > 0].copy()
    print(f"    rows for causal analyses (first point per cell dropped): {len(df_c)}")

    # ---- 2. within-cell correlations
    print("\n[2] within-cell r (differenced EFC vs SOH)")
    lk = within_cell_r(df, "d_efc_leaky", "soh_c1dc")
    lo = within_cell_r(df, "d_efc_leaky", "soh_ocvch")
    ca = within_cell_r(df_c, "d_efc_causal", "soh_c1dc")
    ca_all = within_cell_r(df, "d_efc_causal", "soh_c1dc")
    for c in sorted(lk):
        print(f"    {c}  leaky/c1dc {lk[c]:.5f}   causal/c1dc {ca[c]:.5f}"
              f"   (causal keeping the k=0 zero: {ca_all[c]:.5f})"
              f"   leaky/ocvch {lo[c]:.5f}")

    # de-trended control + within-cell permutation surrogate
    print("\n[2b] de-trended (cubic in cycle removed from both) within-cell r")
    dt = detrended_r(df, "d_efc_leaky", "soh_c1dc")
    dtc = detrended_r(df_c, "d_efc_causal", "soh_c1dc")
    for c in sorted(dt):
        print(f"    {c}  leaky {dt[c]:.5f}   causal {dtc[c]:.5f}")
    rng = np.random.default_rng(SEED)
    surr = []
    for _ in range(1000):
        vals = []
        for c, d in df.groupby("cell", sort=False):
            y = rng.permutation(d["soh_c1dc"].values)
            vals.append(np.corrcoef(d["d_efc_leaky"].values, y)[0, 1])
        surr.append(np.mean(vals))
    print(f"    within-cell shuffled surrogate (1000 draws, seed {SEED}): "
          f"mean r {np.mean(surr):+.4f}, 97.5th pct {np.percentile(surr, 97.5):+.4f}"
          f"  vs observed mean r {np.mean(list(lk.values())):.5f}")

    # ---- 3. single-feature global-OLS LOCO probe
    print("\n[3] single-feature global-OLS LOCO MAE (SOH percentage points)")
    proxies = [
        ("d_efc_leaky", "differenced EFC, includes point k"),
        ("d_efc_causal", "differenced EFC, strictly j<k"),
        ("C1dc_q_abs", "1C discharge capacity (defines the target)"),
        ("C1ch_q_abs", "1C charge capacity"),
        ("OCVdc_q_abs", "pseudo-OCV discharge capacity"),
        ("OCVch_q_abs", "pseudo-OCV charge capacity"),
        ("C1dc_dur_s", "1C discharge duration"),
        ("C1ch_dur_s", "1C charge duration (CC+CV)"),
        ("OCVdc_dur_s", "pseudo-OCV discharge duration"),
        ("OCVch_dur_s", "pseudo-OCV charge duration"),
        ("C1dc_energy_mwh", "1C discharge energy"),
        ("C1ch_energy_mwh", "1C charge energy"),
        ("OCVdc_energy_mwh", "pseudo-OCV discharge energy"),
        ("OCVch_energy_mwh", "pseudo-OCV charge energy"),
        ("ce_c1", "1C coulombic efficiency q_dc/q_ch"),
        ("efc_leaky", "EFC level (not differenced)"),
        ("cycle", "cycle number"),
        ("C1dc_T_mean", "mean temperature, 1C discharge"),
    ]
    df["ce_c1"] = df["C1dc_q_abs"] / df["C1ch_q_abs"]
    df_c["ce_c1"] = df_c["C1dc_q_abs"] / df_c["C1ch_q_abs"]
    res = []
    for feat, desc in proxies:
        for tgt in ["soh_c1dc", "soh_ocvch", "soh_selfref"]:
            frame = df_c if feat == "d_efc_causal" else df
            mae, worst, per = loco_ols(frame, feat, tgt)
            res.append({"feature": feat, "description": desc, "target": tgt,
                        "n_rows": len(frame), "loco_mae_pp": mae,
                        "worst_cell_pp": worst,
                        **{f"mae_{k}": v for k, v in per.items()}})
    probe = pd.DataFrame(res)
    probe.to_csv(f"{OUT}/cleanroom_probe.csv", index=False)
    for tgt in ["soh_c1dc", "soh_ocvch", "soh_selfref"]:
        print(f"  target = {tgt}")
        sub = probe[probe.target == tgt].sort_values("loco_mae_pp")
        for _, r in sub.iterrows():
            print(f"    {r.loco_mae_pp:8.4f}  worst {r.worst_cell_pp:7.4f}  "
                  f"{r.feature:20s} {r.description}")

    # ---- 4. algebraic test of the mechanism
    print("\n[4] q_charge / q_discharge per characterisation (1C pair)")
    ratio = df["C1ch_q_abs"] / df["C1dc_q_abs"]
    df["ratio_ch_dc"] = ratio
    print(f"    pooled: mean {ratio.mean():.5f}  sd {ratio.std():.5f}  "
          f"min {ratio.min():.5f}  max {ratio.max():.5f}")
    for c, d in df.groupby("cell", sort=False):
        rr = d["ratio_ch_dc"]
        print(f"    {c}  mean {rr.mean():.5f}  sd {rr.std():.5f}  "
              f"range [{rr.min():.5f}, {rr.max():.5f}]  "
              f"r(ratio, cycle) {np.corrcoef(rr, d['cycle'])[0,1]:+.3f}")
    # exact-algebra residual: d_efc_leaky vs (1+mean_ratio)*soh/100
    k_hat = 1.0 + ratio.mean()
    resid_pp = 100.0 * df["d_efc_leaky"] / k_hat - df["soh_c1dc"]
    print(f"\n    if d_efc = k * SOH/100 with a single global k = {k_hat:.5f}:")
    print(f"      residual in pp: mean {resid_pp.mean():+.4f}  sd {resid_pp.std():.4f}  "
          f"MAE {resid_pp.abs().mean():.4f}  max|.| {resid_pp.abs().max():.4f}")

    # exact identity check and the share of the feature that IS the target
    ident = (df["d_efc_leaky"] * C_NOM) - (df["C1dc_q_abs"] + df["C1ch_q_abs"])
    share = df["C1dc_q_abs"] / (df["C1dc_q_abs"] + df["C1ch_q_abs"])
    print(f"    identity 740*d_efc - (q_dc + q_ch): max|.| {np.abs(ident).max():.2e} mAh")
    print(f"    share of the feature that is literally q_dc: mean {share.mean():.4f} "
          f"sd {share.std():.4f}")
    b, a = np.polyfit(df["d_efc_leaky"], df["soh_c1dc"], 1)
    print(f"    global OLS  SOH = {a:+.4f} + {b:.4f} * d_efc   "
          f"(algebraic slope 100/k = {100/k_hat:.4f})")
    # is the residual curvature explained by the ratio drifting with age?
    br, ar = np.polyfit(df["soh_c1dc"], ratio, 1)
    print(f"    ratio vs SOH: ratio = {ar:+.5f} + {br:.6f} * SOH, "
          f"r = {np.corrcoef(df['soh_c1dc'], ratio)[0,1]:+.4f}")

    df.to_csv(f"{OUT}/cleanroom_oxford_features.csv", index=False)
    print(f"\nwrote {OUT}/cleanroom_oxford_features.csv and cleanroom_probe.csv")


if __name__ == "__main__":
    main()
