"""Statistical tests for the model comparisons in the article.

Read-only: no model is re-run. Everything below is computed from existing per-cell
result CSVs plus Kadem & Kadem (2026) Table 5, transcribed by hand.

Procedure follows Demsar (2006), JMLR 7:1-30: Friedman over a methods x folds matrix,
Iman-Davenport correction, Nemenyi post-hoc with a critical difference, plus
Wilcoxon signed-rank with Holm correction for the named pairs.

Usage:
    python3 scripts/run_significance_tests.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
ALPHA = 0.05
RNG = np.random.default_rng(0)
N_PERM = 200_000

# Kadem & Kadem (2026) PeerJ CS 12:e3497, Table 5, Dataset 1 (Oxford), 900 s budget.
# MAE in % SOH, per framework per cell. Transcribed from the published table.
KADEM = pd.DataFrame(
    {
        "PyCaret":     [0.4021, 0.4874, 0.4929, 0.6099, 0.2235, 0.2984, 1.1118, 0.6327],
        "AutoGluon":   [0.3145, 0.4892, 0.4479, 1.0257, 0.5632, 0.7271, 1.5179, 0.6162],
        "EvalML":      [0.4359, 0.7270, 0.5452, 0.3984, 0.2308, 0.2726, 1.1131, 0.5987],
        "FLAML":       [0.3220, 0.4978, 0.3910, 0.4937, 0.2276, 0.7177, 1.0793, 0.8944],
        "H2O":         [0.3689, 0.5305, 0.4176, 1.2054, 0.2353, 0.7127, 1.0792, 0.6149],
        "TPOT":        [0.3867, 0.5461, 0.5014, 0.6179, 0.3018, 0.4032, 0.9676, 0.6552],
        "LazyPredict": [0.3494, 0.5429, 0.4133, 0.4193, 0.2143, 0.3210, 0.9198, 0.4646],
    },
    index=[f"Cell{i}" for i in range(1, 9)],
).T

COMMON = ["RandomForest", "ExtraTrees", "HistGradientBoosting", "LightGBM", "XGBoost",
          "Ridge", "MLP", "GRU", "LSTM", "TCN", "Transformer"]
SEQ = ["GRU", "LSTM", "TCN", "Transformer"]
TREES = ["RandomForest", "ExtraTrees", "HistGradientBoosting", "LightGBM", "XGBoost"]


# ---------------------------------------------------------------- data loading

def oxford_matrix(tab_file="outputs/oxford/loco_c1dc_sg11.csv"):
    """methods x cells matrix of seed-averaged LOCO MAE for Oxford."""
    tab = pd.read_csv(ROOT / tab_file).rename(columns={"test_cell": "cell"})
    tab = tab[["model", "seed", "cell", "mae"]]
    dl = pd.read_csv(OUT / "dl_loco_percell.csv")
    dl = dl[((dl.k == 5) & dl.model.isin(SEQ)) | dl.model.isin(["MLP", "Ridge"])]
    both = pd.concat([tab, dl[["model", "seed", "cell", "mae"]]], ignore_index=True)
    return both.groupby(["model", "cell"])["mae"].mean().unstack()


def ours_matrix(ds):
    d = pd.read_csv(OUT / f"{ds}_loco_percell.csv")
    d = d[((d.k == 5) & d.model.isin(SEQ)) | (d.k == 1)]
    return d.groupby(["model", "cell"])["mae"].mean().unstack()


# ------------------------------------------------------------------ core tests

def q_nemenyi(k, alpha=ALPHA):
    """Studentized-range critical value used by the Nemenyi test (Demsar Table 5)."""
    return stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)


def friedman(mat):
    """Friedman + Iman-Davenport + a within-block permutation p on a methods x folds matrix."""
    k, N = mat.shape
    ranks = np.apply_along_axis(stats.rankdata, 0, mat.values)  # rank methods within each fold
    mean_ranks = ranks.mean(axis=1)
    chi2, p_chi2 = stats.friedmanchisquare(*[row for row in mat.values])
    denom = N * (k - 1) - chi2
    if denom > 0:
        f_id = (N - 1) * chi2 / denom
        p_id = stats.f.sf(f_id, k - 1, (k - 1) * (N - 1))
    else:
        f_id, p_id = np.inf, 0.0

    # exact null: ranks are exchangeable within each fold, so each fold contributes an
    # independent uniform permutation of 1..k. No ties occur in these matrices.
    obs = ((mean_ranks - (k + 1) / 2) ** 2).sum()
    hits, chunk = 0, 20_000
    for start in range(0, N_PERM, chunk):
        c = min(chunk, N_PERM - start)
        draw = RNG.random((c, N, k)).argsort(axis=2) + 1.0   # (c, N, k)
        mr = draw.mean(axis=1)                               # (c, k)
        hits += int((((mr - (k + 1) / 2) ** 2).sum(axis=1) >= obs - 1e-12).sum())
    p_perm = (1 + hits) / (N_PERM + 1)

    cd = q_nemenyi(k) * np.sqrt(k * (k + 1) / (6 * N))
    return dict(k=k, N=N, chi2_F=chi2, p_chi2=p_chi2, F_ID=f_id, p_ID=p_id,
                p_perm=p_perm, CD=cd,
                mean_ranks=pd.Series(mean_ranks, index=mat.index).sort_values(),
                rank_spread=float(mean_ranks.max() - mean_ranks.min()))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, order preserved."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (m - i) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj


def paired_tests(mat, pairs, label):
    """Wilcoxon signed-rank + paired t for named pairs, Holm-corrected within the family."""
    rows = []
    for a, b in pairs:
        d = mat.loc[a].values - mat.loc[b].values
        n = len(d)
        try:
            w_p = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue
        except ValueError:
            w_p = 1.0
        t_p = stats.ttest_rel(mat.loc[a].values, mat.loc[b].values).pvalue
        rows.append(dict(family=label, a=a, b=b, n=n, mean_a=mat.loc[a].mean(),
                         mean_b=mat.loc[b].mean(), delta=d.mean(), sd_diff=d.std(ddof=1),
                         wins_a=int((d < 0).sum()), p_wilcoxon=w_p, p_ttest=t_p))
    df = pd.DataFrame(rows)
    df["p_wilcoxon_holm"] = holm(df.p_wilcoxon)
    df["p_ttest_holm"] = holm(df.p_ttest)
    df["mde_power80"] = [mde_paired_t(r.n, r.sd_diff) for r in df.itertuples()]
    df["n_needed_power80"] = [required_n(r.delta, r.sd_diff) for r in df.itertuples()]
    return df


def two_way(mat):
    """Additive two-way decomposition of the methods x folds MAE table (no replication)."""
    k, N = mat.shape
    v = mat.values
    grand = v.mean()
    ss_tot = ((v - grand) ** 2).sum()
    ss_cell = k * ((v.mean(axis=0) - grand) ** 2).sum()
    ss_model = N * ((v.mean(axis=1) - grand) ** 2).sum()
    ss_res = ss_tot - ss_cell - ss_model
    df_res = (k - 1) * (N - 1)
    ms_res = ss_res / df_res
    f_model = (ss_model / (k - 1)) / ms_res
    f_cell = (ss_cell / (N - 1)) / ms_res
    return dict(n_methods=k, n_cells=N,
                ss_cell_frac=ss_cell / ss_tot, ss_model_frac=ss_model / ss_tot,
                ss_resid_frac=ss_res / ss_tot, cell_over_model=ss_cell / ss_model,
                F_model=f_model, p_model=stats.f.sf(f_model, k - 1, df_res),
                F_cell=f_cell, p_cell=stats.f.sf(f_cell, N - 1, df_res))


def mde_paired_t(n, sd, power=0.80, alpha=ALPHA):
    """Smallest paired mean difference detectable with the given power (exact noncentral t)."""
    tcrit = stats.t.ppf(1 - alpha / 2, n - 1)

    def gap(delta):
        nc = delta * np.sqrt(n) / sd
        pw = stats.nct.sf(tcrit, n - 1, nc) + stats.nct.cdf(-tcrit, n - 1, nc)
        return pw - power

    hi = sd  # expand until the target power is exceeded (nct is numerically fragile far out)
    while gap(hi) < 0 and hi < 20 * sd:
        hi *= 1.5
    return optimize.brentq(gap, 1e-9, hi)


def required_n(delta, sd, power=0.80, alpha=ALPHA, nmax=2000):
    """Number of paired folds needed to detect `delta` with the given power."""
    for n in range(3, nmax):
        nc = abs(delta) * np.sqrt(n) / sd
        tcrit = stats.t.ppf(1 - alpha / 2, n - 1)
        if stats.nct.sf(tcrit, n - 1, nc) + stats.nct.cdf(-tcrit, n - 1, nc) >= power:
            return n
    return np.nan


def pair_sd_summary(mat):
    """Distribution of the per-fold paired-difference SD over all method pairs."""
    names = list(mat.index)
    sds = [np.std(mat.loc[a].values - mat.loc[b].values, ddof=1)
           for i, a in enumerate(names) for b in names[i + 1:]]
    return np.array(sds)


# ------------------------------------------------------------------------ main

def main():
    matrices = {
        "kadem_frameworks": KADEM,
        "oxford": oxford_matrix(),
        "nasa4": ours_matrix("nasa4")[["B0005", "B0006", "B0007", "B0018"]],
        "calce": ours_matrix("calce"),
        "nasart": ours_matrix("nasart"),
    }
    for name in ["nasa4", "calce", "nasart"]:
        matrices[name] = matrices[name].loc[[m for m in COMMON if m in matrices[name].index]]
    matrices["oxford"] = matrices["oxford"].loc[
        [m for m in COMMON if m in matrices["oxford"].index]]
    # Demsar's setting is methods x independent datasets; the closest thing available is
    # the 16 disjoint cells of Oxford + NASA-4 + CALCE (NASA-RT re-uses the NASA-4 cells).
    pooled = pd.concat([matrices["oxford"], matrices["nasa4"], matrices["calce"]], axis=1)
    matrices["pooled_16cells"] = pooled.loc[COMMON]
    matrices["pooled_16cells_sequence_only"] = pooled.loc[SEQ]
    matrices["oxford_sequence_only"] = matrices["oxford"].loc[SEQ]
    matrices["nasa4_sequence_only"] = matrices["nasa4"].loc[SEQ]
    matrices["calce_sequence_only"] = matrices["calce"].loc[SEQ]

    # cross-paper matrix: Kadem's 7 frameworks + our two RandomForest configurations
    rf_c1dc = pd.read_csv(ROOT / "outputs/oxford/loco_c1dc_sg11.csv")
    rf_c1dc = (rf_c1dc[rf_c1dc.model == "RandomForest"]
               .groupby("test_cell")["mae"].mean().rename("ours_RF_C1dc"))
    rf_ocv = pd.read_csv(ROOT / "outputs/oxford/loco_ocvch_sg11.csv")
    rf_ocv = (rf_ocv[rf_ocv.model == "RandomForest"]
              .groupby("test_cell")["mae"].mean().rename("ours_RF_OCVch"))
    ours = pd.concat([rf_c1dc, rf_ocv], axis=1).T
    ours.columns = KADEM.columns
    matrices["cross_paper"] = pd.concat([KADEM, ours])

    # ---- Friedman / Nemenyi -------------------------------------------------
    fried = {name: friedman(mat) for name, mat in matrices.items()}
    fried_rows, rank_rows = [], []
    for name, mat in matrices.items():
        r = fried[name]
        fried_rows.append(dict(matrix=name, **{k_: v for k_, v in r.items()
                                               if k_ != "mean_ranks"}))
        for m, mr in r["mean_ranks"].items():
            rank_rows.append(dict(matrix=name, method=m, mean_rank=mr,
                                  mean_mae=mat.loc[m].mean()))
        print(f"\n=== {name}: k={r['k']} N={r['N']}  chi2_F={r['chi2_F']:.3f} "
              f"p={r['p_chi2']:.4f} | F_ID={r['F_ID']:.3f} p={r['p_ID']:.4f} "
              f"| p_perm={r['p_perm']:.4f} | CD={r['CD']:.3f} "
              f"| rank spread={r['rank_spread']:.3f}")
        print(r["mean_ranks"].round(3).to_string())

    pd.DataFrame(fried_rows).to_csv(OUT / "significance_friedman.csv", index=False)
    pd.DataFrame(rank_rows).to_csv(OUT / "significance_mean_ranks.csv", index=False)

    # ---- Nemenyi pairwise ---------------------------------------------------
    nem = []
    for name, mat in matrices.items():
        r = fried[name]
        mr, cd = r["mean_ranks"], r["CD"]
        names = list(mr.index)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                diff = abs(mr[a] - mr[b])
                z = diff / np.sqrt(r["k"] * (r["k"] + 1) / (6 * r["N"]))
                nem.append(dict(matrix=name, a=a, b=b, rank_diff=diff, CD=cd,
                                significant=bool(diff > cd),
                                p_unadjusted=2 * stats.norm.sf(z)))
    nem = pd.DataFrame(nem)
    nem.to_csv(OUT / "significance_nemenyi_pairs.csv", index=False)

    # ---- named pairs -------------------------------------------------------
    fams = []
    ox = matrices["oxford"]
    fams.append(paired_tests(ox, [("RandomForest", "GRU"), ("XGBoost", "GRU"),
                                  ("ExtraTrees", "GRU"), ("GRU", "LSTM"),
                                  ("GRU", "TCN"), ("GRU", "Transformer"),
                                  ("GRU", "MLP"), ("GRU", "Ridge")],
                             "oxford_named"))
    for ds in ["nasa4", "calce"]:
        m = matrices[ds]
        fams.append(paired_tests(m, [("GRU", "LSTM"), ("GRU", "TCN"),
                                     ("GRU", "Transformer"), ("GRU", "RandomForest"),
                                     ("GRU", "ExtraTrees"), ("GRU", "Ridge")],
                                 f"{ds}_named"))
    pool = matrices["pooled_16cells"]
    fams.append(paired_tests(pool, [("GRU", m) for m in COMMON if m != "GRU"],
                             "pooled16_GRU_vs_rest"))
    kad = matrices["kadem_frameworks"]
    fams.append(paired_tests(kad, [("LazyPredict", f) for f in kad.index
                                   if f != "LazyPredict"], "kadem_lazypredict_vs_rest"))
    cp = matrices["cross_paper"]
    fams.append(paired_tests(cp, [("ours_RF_OCVch", f) for f in KADEM.index],
                             "ours_RF_OCVch_vs_kadem"))
    fams.append(paired_tests(cp, [("ours_RF_C1dc", f) for f in KADEM.index],
                             "ours_RF_C1dc_vs_kadem"))
    # all-pairs Wilcoxon+Holm: the honest alternative to Nemenyi when every pair is of
    # interest. Holm is applied over the full k(k-1)/2 family, not a hand-picked subset.
    for name in ["kadem_frameworks", "oxford", "nasa4", "calce", "pooled_16cells"]:
        m = matrices[name]
        names = list(m.index)
        allp = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
        fams.append(paired_tests(m, allp, f"{name}_ALLPAIRS"))
    pairwise = pd.concat(fams, ignore_index=True)
    pairwise.to_csv(OUT / "significance_pairwise.csv", index=False)
    print("\n=== named pairs")
    print(pairwise.round(4).to_string(index=False))

    # ---- family-level: sequence vs tabular ----------------------------------
    fam_rows = []
    for name in ["oxford", "nasa4", "calce", "nasart"]:
        m = matrices[name]
        seq = m.loc[[s for s in SEQ if s in m.index]].mean(axis=0)
        tre = m.loc[[t for t in TREES if t in m.index]].mean(axis=0)
        d = seq - tre
        n_bt = int(sum((m.loc[s] < m.loc[t]).all() for s in SEQ for t in TREES
                       if s in m.index and t in m.index))
        fam_rows.append(dict(dataset=name, n_cells=m.shape[1],
                             seq_mean=seq.mean(), tree_mean=tre.mean(),
                             delta=d.mean(), sd_diff=d.std(ddof=1),
                             cells_seq_wins=int((d < 0).sum()),
                             seq_tree_pairs_dominating=n_bt,
                             seq_tree_pairs_total=len(SEQ) * len(TREES),
                             p_wilcoxon=stats.wilcoxon(d).pvalue,
                             p_ttest=stats.ttest_1samp(d, 0).pvalue))
    fam = pd.DataFrame(fam_rows)
    fam["p_wilcoxon_holm"] = holm(fam.p_wilcoxon)
    fam.to_csv(OUT / "significance_family_seq_vs_tree.csv", index=False)
    print("\n=== sequence family vs tree family")
    print(fam.round(4).to_string(index=False))

    # ---- two-way decomposition ---------------------------------------------
    published = {"oxford": 4.16, "nasa4": 0.34, "calce": 0.11, "nasart": 123.7}
    tw = []
    for name in ["oxford", "nasa4", "calce", "nasart"]:
        d = two_way(matrices[name])
        d["dataset"] = name
        d["published_cell_over_model"] = published[name]
        d["abs_diff_vs_published"] = abs(d["cell_over_model"] - published[name])
        tw.append(d)
    tw = pd.DataFrame(tw)
    tw.to_csv(OUT / "significance_two_way.csv", index=False)
    print("\n=== two-way decomposition (recomputed)")
    print(tw.round(4).to_string(index=False))

    # ---- power / minimum detectable effect ---------------------------------
    pw = []
    for name in ["kadem_frameworks", "oxford", "nasa4", "calce", "nasart"]:
        mat = matrices[name]
        sds = pair_sd_summary(mat)
        n = mat.shape[1]
        for tag, sd in [("median_pair", float(np.median(sds))),
                        ("q25_pair", float(np.quantile(sds, 0.25))),
                        ("q75_pair", float(np.quantile(sds, 0.75)))]:
            pw.append(dict(matrix=name, n_folds=n, sd_source=tag, sd_diff=sd,
                           mde_power80=mde_paired_t(n, sd),
                           mde_power50=mde_paired_t(n, sd, power=0.50),
                           observed_method_spread=float(mat.mean(axis=1).max()
                                                        - mat.mean(axis=1).min())))
    pw = pd.DataFrame(pw)
    pw.to_csv(OUT / "significance_power.csv", index=False)
    print("\n=== minimum detectable paired difference (percentage points of MAE)")
    print(pw.round(4).to_string(index=False))

    # ---- Bonferroni-Dunn: one control method against all others -------------
    bd = []
    for name, ctrl in [("kadem_frameworks", "LazyPredict"), ("oxford", "GRU"),
                       ("nasa4", "GRU"), ("calce", "GRU"), ("pooled_16cells", "GRU")]:
        r = fried[name]
        k, N = r["k"], r["N"]
        z = stats.norm.ppf(1 - ALPHA / (2 * (k - 1)))
        cd_bd = z * np.sqrt(k * (k + 1) / (6 * N))
        for m, mr in r["mean_ranks"].items():
            if m == ctrl:
                continue
            bd.append(dict(matrix=name, control=ctrl, other=m,
                           rank_diff=mr - r["mean_ranks"][ctrl], CD_BD=cd_bd,
                           significant=bool(mr - r["mean_ranks"][ctrl] > cd_bd)))
    bd = pd.DataFrame(bd)
    bd.to_csv(OUT / "significance_bonferroni_dunn.csv", index=False)
    print("\n=== Bonferroni-Dunn (control vs rest)")
    print(bd.groupby(["matrix", "control"])
          .agg(n_compared=("significant", "size"), n_significant=("significant", "sum"),
               CD_BD=("CD_BD", "first")).round(3).to_string())

    # ---- comparison with the published averages ------------------------------------
    lp = KADEM.loc["LazyPredict"]
    sd_lp = float((matrices["cross_paper"].loc["ours_RF_OCVch"] - lp).std(ddof=1))
    head = []
    for label, ours_mean in [("ours_RF_OCVch_SG11", float(
            matrices["cross_paper"].loc["ours_RF_OCVch"].mean())),
            ("ours_RF_OCVch_SG21_sweep_optimum", 0.398128),
            ("ours_RF_C1dc_SG21_sweep_optimum", 0.538920)]:
        delta = float(lp.mean()) - ours_mean
        head.append(dict(config=label, our_mean_mae=ours_mean,
                         lazypredict_mean_mae=float(lp.mean()), delta_pp=delta,
                         sd_paired_diff_proxy=sd_lp,
                         mde_n8_power80=mde_paired_t(8, sd_lp),
                         n_cells_needed_power80=required_n(delta, sd_lp)))
    head = pd.DataFrame(head)
    head.to_csv(OUT / "significance_cross_paper.csv", index=False)
    print("\n=== comparison with the published averages")
    print(head.round(4).to_string(index=False))

    # smallest attainable p-values for rank tests at these n
    # ... and how badly the SD itself is pinned down at these n (chi-square CI on sigma).
    lim = []
    for n in [4, 8, 11, 16]:
        df_ = n - 1
        lo = np.sqrt(df_ / stats.chi2.ppf(1 - ALPHA / 2, df_))
        hi = np.sqrt(df_ / stats.chi2.ppf(ALPHA / 2, df_))
        lim.append(dict(n=n,
                        min_p_wilcoxon=float(stats.wilcoxon(np.arange(1, n + 1)).pvalue),
                        min_p_sign=2 * 0.5 ** n,
                        can_reject_at_005=bool(2 * 0.5 ** n <= ALPHA),
                        sd_ci_lo_multiplier=lo, sd_ci_hi_multiplier=hi,
                        sd_ci_width_factor=hi / lo))
    lim = pd.DataFrame(lim)
    lim.to_csv(OUT / "significance_rank_test_limits.csv", index=False)
    print("\n=== smallest attainable two-sided p for rank tests")
    print(lim.to_string(index=False))


if __name__ == "__main__":
    main()
