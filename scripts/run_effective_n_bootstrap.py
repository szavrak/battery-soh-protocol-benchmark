"""How many pairwise model differences remain when folds are not independent?

Read-only on results: no model is re-run. Everything is resampling and
recomputation from the stored per-protocol / per-cell MAE tables.

Six tasks:
  1. effective sample size n_eff for the KIT LOPO design (several estimators)
  2. block bootstrap over protocols (the unit of independence)
  3. sensitivity of the resolved-pair count to an assumed n_eff
  4. separations that involve Ridge or MLP versus those among the other models
  5. the same bootstrap on Oxford / NASA-4 / CALCE
  6. sign test alongside Wilcoxon signed-rank

Usage:
    python3 scripts/run_effective_n_bootstrap.py
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
SEED = 20260801
B = 20_000
ALPHA = 0.05
STRAW = {"Ridge", "MLP"}

SEQ = ["GRU", "LSTM", "TCN", "Transformer"]
COMMON = ["RandomForest", "ExtraTrees", "HistGradientBoosting", "LightGBM", "XGBoost",
          "Ridge", "MLP", "GRU", "LSTM", "TCN", "Transformer"]


# ---------------------------------------------------------------- data loading

def kit_matrix():
    """models x 76 protocols, MAE averaged over the 5 seeds (matrix A_N0)."""
    pp = pd.read_csv(OUT / "kit_perprotocol_A_N0.csv")
    mat = pp.groupby(["model", "parameter_id"])["mae"].mean().unstack()
    return mat.loc[[m for m in COMMON if m in mat.index]]


def kit_seed_cube():
    """models x protocols x seeds MAE cube, for the seed-variance component."""
    pp = pd.read_csv(OUT / "kit_perprotocol_A_N0.csv")
    cube = pp.set_index(["model", "parameter_id", "seed"])["mae"].unstack("seed")
    models = [m for m in COMMON if m in cube.index.get_level_values(0)]
    return cube.loc[models]


def oxford_matrix():
    tab = pd.read_csv(OUT / "oxford" / "loco_c1dc_sg11.csv").rename(
        columns={"test_cell": "cell"})[["model", "seed", "cell", "mae"]]
    dl = pd.read_csv(OUT / "dl_loco_percell.csv")
    dl = dl[((dl.k == 5) & dl.model.isin(SEQ)) | dl.model.isin(["MLP", "Ridge"])]
    both = pd.concat([tab, dl[["model", "seed", "cell", "mae"]]], ignore_index=True)
    mat = both.groupby(["model", "cell"])["mae"].mean().unstack()
    return mat.loc[[m for m in COMMON if m in mat.index]]


def small_matrix(ds):
    d = pd.read_csv(OUT / f"{ds}_loco_percell.csv")
    d = d[((d.k == 5) & d.model.isin(SEQ)) | (d.k == 1)]
    mat = d.groupby(["model", "cell"])["mae"].mean().unstack()
    return mat.loc[[m for m in COMMON if m in mat.index]]


# ------------------------------------------------------------------- utilities

def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj


def all_pairs(names):
    return [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]


def friedman_chi2(vals):
    """Friedman chi2 on a (k models x N folds) array; smaller MAE ranks first."""
    k, N = vals.shape
    ranks = np.apply_along_axis(stats.rankdata, 0, vals)
    mean_ranks = ranks.mean(axis=1)
    chi2 = 12 * N / (k * (k + 1)) * ((mean_ranks - (k + 1) / 2) ** 2).sum()
    return chi2, mean_ranks


def q_nemenyi(k, alpha=ALPHA):
    return stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)


# ---------------------------------------------------- TASK 1: effective n

def neff_nadeau_bengio(n):
    """Nadeau & Bengio (2003) corrected resampled t: Var = (1/n + n_test/n_train) s^2.

    Assumption: the fold-to-fold covariance is the one induced by the train/test
    split ratio of a random-subsampling design. For LOPO n_test/n_train = 1/(n-1).
    """
    inflation = (1 / n + 1 / (n - 1)) * n
    return n / inflation, inflation


def neff_design_icc(mat, design, cluster_cols):
    """Design effect from the intra-cluster correlation of the paired differences.

    Assumption: protocols sharing a design cluster (e.g. same aging mode and
    temperature) are exchangeable within the cluster; folds in different clusters
    are independent. One-way random-effects ICC per model pair, DEFF = 1+(m_bar-1)*rho.
    """
    key = design.set_index("parameter_id")[cluster_cols].astype(str).agg("|".join, axis=1)
    groups, uniq = pd.factorize(key.reindex(mat.columns.astype(float)).values)
    uniq = np.arange(len(uniq))
    sizes = np.array([(groups == g).sum() for g in uniq])
    m_bar = sizes.mean()
    rows = []
    for a, b in all_pairs(list(mat.index)):
        d = mat.loc[a].values - mat.loc[b].values
        gm = np.array([d[groups == g].mean() for g in uniq])
        grand = d.mean()
        ss_b = float((sizes * (gm - grand) ** 2).sum())
        ss_w = float(sum(((d[groups == g] - gm[i]) ** 2).sum() for i, g in enumerate(uniq)))
        k_g = len(uniq)
        n = len(d)
        df_b, df_w = k_g - 1, n - k_g
        ms_b, ms_w = ss_b / df_b, ss_w / df_w
        # unbalanced one-way ANOVA ICC (Searle): m0 = (N - sum m_i^2/N)/(k-1)
        m0 = (n - (sizes ** 2).sum() / n) / df_b
        var_b = max((ms_b - ms_w) / m0, 0.0)
        rho = var_b / (var_b + ms_w) if (var_b + ms_w) > 0 else 0.0
        deff = 1 + (m_bar - 1) * rho
        rows.append(dict(a=a, b=b, icc=rho, deff=deff, neff=n / deff))
    return pd.DataFrame(rows), m_bar, len(uniq)


def neff_seed_component(cube):
    """Shared-randomness n_eff from the seed main effect on the paired differences.

    d[i, s] = mu + protocol_i + seed_s + eps. The seed main effect moves every fold
    together, so Var(mean_i d) = sigma^2/n + (n-1)/n * gamma_seed, with
    gamma_seed = Var(seed effect). n_eff = n / (1 + (n-1)*gamma/sigma^2).
    This captures ONLY the training-stochasticity share of the fold covariance; the
    data-overlap share is not identifiable (Bengio & Grandvalet 2004, Thm 3).
    """
    models = list(cube.index.get_level_values(0).unique())
    rows = []
    for a, b in all_pairs(models):
        d = (cube.loc[a] - cube.loc[b]).values          # protocols x seeds
        n, S = d.shape
        grand = d.mean()
        seed_eff = d.mean(axis=0) - grand
        prot_eff = d.mean(axis=1) - grand
        resid = d - grand - prot_eff[:, None] - seed_eff[None, :]
        ms_seed = n * (seed_eff ** 2).sum() / (S - 1)
        ms_res = (resid ** 2).sum() / ((n - 1) * (S - 1))
        gamma = max((ms_seed - ms_res) / n, 0.0)         # Var of the seed main effect
        gamma_avg = gamma / S                            # after averaging over S seeds
        sigma2 = d.mean(axis=1).var(ddof=1)              # Var of the seed-averaged fold diff
        infl = 1 + (n - 1) * gamma_avg / sigma2 if sigma2 > 0 else np.nan
        rows.append(dict(a=a, b=b, gamma_seed=gamma, gamma_after_avg=gamma_avg,
                         sigma2_fold=sigma2, inflation=infl, neff=n / infl))
    return pd.DataFrame(rows)


# ------------------------------------------------- TASK 2/5: block bootstrap

def block_bootstrap(mat, B=B, seed=SEED, want_friedman=True):
    """Resample the columns (independent units) with replacement.

    Returns per-replicate model means, pairwise differences, Friedman chi2 and
    mean ranks. Columns are protocol-level (KIT) or cell-level (small datasets)
    aggregates, so replicates inside a unit can never be split.
    """
    vals = mat.values
    k, n = vals.shape
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    cube = vals[:, idx]                                  # k x B x n
    means = cube.mean(axis=2).T                          # B x k
    pairs = all_pairs(list(mat.index))
    pi = {m: i for i, m in enumerate(mat.index)}
    diffs = np.stack([means[:, pi[a]] - means[:, pi[b]] for a, b in pairs], axis=1)
    chi2s, ranks = None, None
    if want_friedman:
        ranks = stats.rankdata(cube, axis=0).mean(axis=2).T   # B x k
        chi2s = 12 * n / (k * (k + 1)) * ((ranks - (k + 1) / 2) ** 2).sum(axis=1)
    return dict(pairs=pairs, means=means, diffs=diffs, chi2=chi2s, mean_ranks=ranks)


def bootstrap_resolution(mat, boot, label):
    """Per-pair bootstrap CIs plus three multiplicity-controlled resolved counts."""
    pairs, diffs = boot["pairs"], boot["diffs"]
    obs = np.array([mat.loc[a].mean() - mat.loc[b].mean() for a, b in pairs])
    se = diffs.std(axis=0, ddof=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5], axis=0)

    # studentized bootstrap null (centre at the observed difference)
    t_obs = np.abs(obs) / se
    t_null = np.abs(diffs - obs) / se                    # B x P
    p_boot = (1 + (t_null >= t_obs).sum(axis=0)) / (len(diffs) + 1)
    p_boot_holm = holm(p_boot)

    # single-step max-t (Westfall-Young) simultaneous band
    maxt = t_null.max(axis=1)
    c_ss = np.quantile(maxt, 1 - ALPHA)
    sim_lo, sim_hi = obs - c_ss * se, obs + c_ss * se

    # step-down max-t
    order = np.argsort(-t_obs)
    reject = np.zeros(len(pairs), bool)
    remaining = list(order)
    for pos, j in enumerate(order):
        c = np.quantile(t_null[:, remaining].max(axis=1), 1 - ALPHA)
        if t_obs[j] > c:
            reject[j] = True
            remaining = list(order[pos + 1:])
        else:
            break

    df = pd.DataFrame(dict(
        family=label,
        a=[a for a, _ in pairs], b=[b for _, b in pairs],
        delta=obs, boot_se=se, ci_lo=lo, ci_hi=hi,
        ci_excludes_zero=(lo > 0) | (hi < 0),
        t_obs=t_obs, p_boot=p_boot, p_boot_holm=p_boot_holm,
        holm_resolved=p_boot_holm < ALPHA,
        simult_lo=sim_lo, simult_hi=sim_hi,
        maxt_singlestep=(sim_lo > 0) | (sim_hi < 0),
        maxt_stepdown=reject,
        straw_man=[(a in STRAW) or (b in STRAW) for a, b in pairs],
    ))
    return df, c_ss


def null_calibration(mat, n_units, R=1000, B=2000, seed=SEED):
    """Family-wise type-I error of the bootstrap max-t procedure, measured.

    Null: models are exchangeable within a fold (the Friedman null). Built by
    permuting the k model values inside each column of a random n_units-column
    subset of the real matrix, so the fold-to-fold heterogeneity is real and only
    the model effect is destroyed. A valid procedure rejects any pair 5% of the time.
    """
    vals = mat.values
    k, N = vals.shape
    rng = np.random.default_rng(seed)
    hits = 0
    null_maxt = np.empty(R)
    for r in range(R):
        cols = rng.choice(N, size=n_units, replace=n_units > N)
        sub = vals[:, cols].copy()
        for j in range(n_units):
            sub[:, j] = sub[rng.permutation(k), j]
        m = pd.DataFrame(sub, index=mat.index)
        bo = block_bootstrap(m, B=B, seed=int(rng.integers(1 << 31)), want_friedman=False)
        rr, _ = bootstrap_resolution(m, bo, "null")
        hits += int(rr.maxt_stepdown.any())
        null_maxt[r] = rr.t_obs.max()
    return dict(fwer_maxt_stepdown=hits / R,
                calibrated_crit=float(np.quantile(null_maxt, 1 - ALPHA)))


# ------------------------------------------------- TASK 3: sensitivity sweep

def sensitivity(mat, neff_grid):
    """Resolved-pair counts and the omnibus under an assumed effective n."""
    k, n = mat.shape
    pairs = all_pairs(list(mat.index))
    d = np.stack([mat.loc[a].values - mat.loc[b].values for a, b in pairs])
    mean_d = d.mean(axis=1)
    sd_d = d.std(axis=1, ddof=1)
    p_wil = np.array([stats.wilcoxon(x, alternative="two-sided").pvalue for x in d])
    z_wil = stats.norm.isf(p_wil / 2)                    # normal-scale signed-rank z
    chi2_obs, mean_ranks = friedman_chi2(mat.values)
    chi2_crit = stats.chi2.isf(ALPHA, k - 1)
    q = q_nemenyi(k)
    rank_gaps = np.array([abs(mean_ranks[list(mat.index).index(a)]
                              - mean_ranks[list(mat.index).index(b)]) for a, b in pairs])

    rows = []
    for ne in neff_grid:
        t = mean_d / (sd_d / np.sqrt(ne))
        p_t = 2 * stats.t.sf(np.abs(t), df=ne - 1)
        p_t_holm = holm(p_t)
        p_w = 2 * stats.norm.sf(np.abs(z_wil) * np.sqrt(ne / n))
        p_w_holm = holm(p_w)
        cd = q * np.sqrt(k * (k + 1) / (6 * ne))
        chi2_e = chi2_obs * ne / n
        rows.append(dict(
            n_eff=ne,
            friedman_chi2=chi2_e, friedman_p=stats.chi2.sf(chi2_e, k - 1),
            friedman_rejects=bool(chi2_e > chi2_crit),
            ttest_holm_resolved=int((p_t_holm < ALPHA).sum()),
            wilcoxon_holm_resolved=int((p_w_holm < ALPHA).sum()),
            nemenyi_resolved=int((rank_gaps > cd).sum()), CD=cd,
            ttest_holm_competitive=int(((p_t_holm < ALPHA)
                                        & ~np.array([(a in STRAW) or (b in STRAW)
                                                     for a, b in pairs])).sum()),
        ))
    return pd.DataFrame(rows)


# --------------------------------------------- TASK 6: sign vs signed-rank

def sign_vs_signedrank(mat, label):
    rows = []
    for a, b in all_pairs(list(mat.index)):
        d = mat.loc[a].values - mat.loc[b].values
        nz = d[d != 0]
        wins_a = int((nz < 0).sum())                     # a better = lower MAE
        w = stats.wilcoxon(d, alternative="two-sided")
        wplus = float(stats.rankdata(np.abs(nz))[nz > 0].sum())
        p_sign = stats.binomtest(wins_a, len(nz), 0.5).pvalue
        m = len(nz)
        # W_plus > m(m+1)/4 means the positive differences carry the mass, i.e. b better
        rows.append(dict(family=label, a=a, b=b, n=len(d), n_nonzero=m,
                         wins_a=wins_a, wins_b=m - wins_a,
                         delta=d.mean(), W_plus=wplus, W_null=m * (m + 1) / 4,
                         p_wilcoxon=w.pvalue, p_sign=p_sign,
                         dir_mean="a" if d.mean() < 0 else "b",
                         dir_signedrank="b" if wplus > m * (m + 1) / 4 else "a",
                         dir_sign="a" if wins_a > m / 2 else "b"))
    df = pd.DataFrame(rows)
    df["p_wilcoxon_holm"] = holm(df.p_wilcoxon)
    df["p_sign_holm"] = holm(df.p_sign)
    df["dir_disagree"] = df.dir_signedrank != df.dir_sign
    df["dir_disagree_mean_vs_sign"] = df.dir_mean != df.dir_sign
    df["sig_disagree"] = (df.p_wilcoxon_holm < ALPHA) != (df.p_sign_holm < ALPHA)
    return df


# ----------------------------------------------------------------------- main

def main():
    rng_note = f"seed={SEED}, B={B}"
    print(rng_note)

    kit = kit_matrix()
    k, n = kit.shape
    print(f"KIT matrix {k} models x {n} protocols")

    # ---- TASK 1
    ne_nb, infl_nb = neff_nadeau_bengio(n)
    design = pd.read_csv(OUT / "protocol_divergence.csv")
    icc_tt, m_bar_tt, ncl_tt = neff_design_icc(kit, design, ["age_type", "age_temp"])
    icc_t, m_bar_t, ncl_t = neff_design_icc(kit, design, ["age_type"])
    seed_tab = neff_seed_component(kit_seed_cube())

    neff_rows = [
        dict(method="naive (folds independent)", assumption="Cov(e_i,e_j)=0",
             neff_median=float(n), neff_lo=float(n), neff_hi=float(n)),
        dict(method="Nadeau-Bengio corrected variance",
             assumption="random-subsampling covariance, n_test/n_train=1/75",
             neff_median=ne_nb, neff_lo=ne_nb, neff_hi=ne_nb),
        dict(method="design-cluster ICC (age_type x age_temp, 12 clusters)",
             assumption=f"exchangeable within cluster, m_bar={m_bar_tt:.2f}",
             neff_median=float(icc_tt.neff.median()),
             neff_lo=float(icc_tt.neff.min()), neff_hi=float(icc_tt.neff.max())),
        dict(method="design-cluster ICC (age_type, 3 clusters)",
             assumption=f"exchangeable within aging mode, m_bar={m_bar_t:.2f}",
             neff_median=float(icc_t.neff.median()),
             neff_lo=float(icc_t.neff.min()), neff_hi=float(icc_t.neff.max())),
        dict(method="seed main-effect covariance (training stochasticity only)",
             assumption="d[i,s]=mu+prot+seed+eps; LOWER BOUND on total covariance",
             neff_median=float(seed_tab.neff.median()),
             neff_lo=float(seed_tab.neff.min()), neff_hi=float(seed_tab.neff.max())),
    ]
    neff = pd.DataFrame(neff_rows)
    neff.to_csv(OUT / "effn_neff_estimates.csv", index=False)
    icc_tt.to_csv(OUT / "effn_neff_icc_per_pair.csv", index=False)
    seed_tab.to_csv(OUT / "effn_neff_seed_component.csv", index=False)
    print(neff.to_string(index=False))

    # ---- TASK 2
    boot = block_bootstrap(kit)
    res, c_ss = bootstrap_resolution(kit, boot, "kit_A_N0")
    res.to_csv(OUT / "effn_bootstrap_pairs_kit.csv", index=False)
    chi2_obs, mean_ranks = friedman_chi2(kit.values)
    chi2_crit = stats.chi2.isf(ALPHA, k - 1)
    boot_ranks = pd.DataFrame(boot["mean_ranks"], columns=kit.index)
    rank_ci = pd.DataFrame(dict(
        model=kit.index, mean_rank=mean_ranks,
        rank_lo=boot_ranks.quantile(0.025).values,
        rank_hi=boot_ranks.quantile(0.975).values))
    rank_ci.to_csv(OUT / "effn_bootstrap_mean_ranks_kit.csv", index=False)

    summary = dict(
        seed=SEED, B=B, k=k, n_units=n,
        friedman_chi2_obs=chi2_obs, friedman_chi2_crit_df9=chi2_crit,
        friedman_chi2_boot_lo=float(np.percentile(boot["chi2"], 2.5)),
        friedman_chi2_boot_hi=float(np.percentile(boot["chi2"], 97.5)),
        friedman_boot_frac_reject=float((boot["chi2"] > chi2_crit).mean()),
        maxt_critical_value=c_ss,
        n_ci_excludes_zero=int(res.ci_excludes_zero.sum()),
        n_holm_bootstrap=int(res.holm_resolved.sum()),
        n_maxt_singlestep=int(res.maxt_singlestep.sum()),
        n_maxt_stepdown=int(res.maxt_stepdown.sum()),
        n_pairs=len(res))
    print({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in summary.items()})

    # ---- TASK 4
    part = []
    for flag, name in [(True, "straw-man (Ridge or MLP)"), (False, "competitive")]:
        sub = res[res.straw_man == flag]
        part.append(dict(partition=name, n_pairs=len(sub),
                         naive_wilcoxon_holm=np.nan,
                         boot_ci_excludes_zero=int(sub.ci_excludes_zero.sum()),
                         boot_holm=int(sub.holm_resolved.sum()),
                         boot_maxt_stepdown=int(sub.maxt_stepdown.sum())))
    naive = pd.read_csv(OUT / "kit_stats_pairwise_A_N0.csv")
    naive["straw_man"] = [(a in STRAW) or (b in STRAW) for a, b in zip(naive.a, naive.b)]
    for row, flag in zip(part, [True, False]):
        row["naive_wilcoxon_holm"] = int(
            ((naive.p_wilcoxon_holm < ALPHA) & (naive.straw_man == flag)).sum())
    part = pd.DataFrame(part)
    part.to_csv(OUT / "effn_partition_strawman.csv", index=False)
    print(part.to_string(index=False))

    # ---- TASK 3
    grid = sorted({76, 50, 40, 30, 20, 15, 10, 8}
                  | {round(float(v), 2) for v in neff.neff_median}, reverse=True)
    sweep = sensitivity(kit, grid)
    sweep["source"] = ["task1 estimate" if v not in (76, 50, 40, 30, 20, 15, 10, 8)
                       else "grid" for v in sweep.n_eff]
    sweep.to_csv(OUT / "effn_sensitivity_kit.csv", index=False)
    print(sweep.to_string(index=False))
    fine = sensitivity(kit, np.arange(2.0, 76.25, 0.25))
    fine.to_csv(OUT / "effn_sensitivity_kit_fine.csv", index=False)
    breaks = {}
    for tgt in (20, 10, 1):
        ok = fine[fine.ttest_holm_resolved >= tgt]
        breaks[f"neff_min_for_{tgt}_pairs"] = float(ok.n_eff.min()) if len(ok) else np.nan
    okf = fine[fine.friedman_rejects]
    breaks["neff_min_friedman_rejects"] = float(okf.n_eff.min()) if len(okf) else np.nan
    for tgt in (20, 10, 1):
        ok = fine[fine.wilcoxon_holm_resolved >= tgt]
        breaks[f"neff_min_for_{tgt}_pairs_wilcoxon"] = float(ok.n_eff.min()) if len(ok) else np.nan
    print(breaks)

    # ---- TASK 5
    small = []
    small_pairs = []
    for name, mat in [("oxford", oxford_matrix()), ("nasa4", small_matrix("nasa4")),
                      ("calce", small_matrix("calce"))]:
        bo = block_bootstrap(mat, seed=SEED + 1)
        r, c = bootstrap_resolution(mat, bo, name)
        small_pairs.append(r)
        c2, mr = friedman_chi2(mat.values)
        small.append(dict(dataset=name, k=mat.shape[0], n_units=mat.shape[1],
                          n_pairs=len(r),
                          friedman_chi2_obs=c2,
                          friedman_chi2_crit=stats.chi2.isf(ALPHA, mat.shape[0] - 1),
                          friedman_boot_frac_reject=float(
                              (bo["chi2"] > stats.chi2.isf(ALPHA, mat.shape[0] - 1)).mean()),
                          maxt_critical_value=c,
                          n_ci_excludes_zero=int(r.ci_excludes_zero.sum()),
                          n_holm_bootstrap=int(r.holm_resolved.sum()),
                          n_maxt_stepdown=int(r.maxt_stepdown.sum())))
    small = pd.DataFrame(small)
    pd.concat(small_pairs, ignore_index=True).to_csv(
        OUT / "effn_bootstrap_pairs_small.csv", index=False)
    print(small.to_string(index=False))

    # ---- bootstrap validity check: measured FWER under the Friedman null,
    #      plus a permutation-calibrated critical value that restores 5% FWER
    cal = []
    for name, mat, units in ([("kit_A_N0", kit, u) for u in (76, 40, 20, 8, 4)]
                             + [("oxford", oxford_matrix(), 8),
                                ("nasa4", small_matrix("nasa4"), 4),
                                ("calce", small_matrix("calce"), 4)]):
        c = null_calibration(mat, units)
        row = dict(matrix=name, k=mat.shape[0], n_units=units,
                   distinct_resamples=math.comb(2 * units - 1, units), **c)
        if units == mat.shape[1]:
            r = {"kit_A_N0": res}.get(name)
            if r is None:
                r = [x for x in small_pairs if x.family.iloc[0] == name][0]
            row["resolved_uncalibrated"] = int(r.maxt_stepdown.sum())
            row["resolved_calibrated"] = int((r.t_obs > c["calibrated_crit"]).sum())
        cal.append(row)
    cal = pd.DataFrame(cal)
    cal.to_csv(OUT / "effn_bootstrap_null_calibration.csv", index=False)
    print(cal.to_string(index=False))

    kit_crit = float(cal.loc[(cal.matrix == "kit_A_N0") & (cal.n_units == 76),
                             "calibrated_crit"].iloc[0])
    res["maxt_calibrated"] = res.t_obs > kit_crit
    res.to_csv(OUT / "effn_bootstrap_pairs_kit.csv", index=False)
    part["boot_maxt_calibrated"] = [
        int((res.maxt_calibrated & (res.straw_man == f)).sum()) for f in (True, False)]
    part.to_csv(OUT / "effn_partition_strawman.csv", index=False)
    print(part.to_string(index=False))

    allsum = pd.concat([pd.DataFrame([dict(dataset="kit_A_N0", **{
        kk: v for kk, v in summary.items() if kk not in ("seed", "B")})]),
        small], ignore_index=True)
    allsum.to_csv(OUT / "effn_bootstrap_summary.csv", index=False)

    # ---- TASK 6
    signs = [sign_vs_signedrank(kit, "kit_A_N0"),
             sign_vs_signedrank(oxford_matrix(), "oxford"),
             sign_vs_signedrank(small_matrix("nasa4"), "nasa4"),
             sign_vs_signedrank(small_matrix("calce"), "calce")]
    signs = pd.concat(signs, ignore_index=True)
    signs.to_csv(OUT / "effn_sign_vs_signedrank.csv", index=False)
    print("sign vs signed-rank: direction disagreements",
          int(signs.dir_disagree.sum()),
          "| mean vs sign direction disagreements",
          int(signs.dir_disagree_mean_vs_sign.sum()),
          "| significance disagreements", int(signs.sig_disagree.sum()))
    print(signs[signs.dir_disagree | signs.sig_disagree][
        ["family", "a", "b", "wins_a", "wins_b", "delta", "W_plus", "W_null",
         "dir_signedrank", "dir_sign", "p_wilcoxon_holm", "p_sign_holm"]].to_string(index=False))
    print("\nRandomForest vs XGBoost check:")
    print(signs[(signs.family == "kit_A_N0") & (signs.a == "RandomForest")
                & (signs.b == "XGBoost")].to_string(index=False))
    print("\nKIT pairs resolved by the calibrated bootstrap:")
    print(res[res.maxt_calibrated].sort_values("t_obs", ascending=False)[
        ["a", "b", "delta", "ci_lo", "ci_hi", "t_obs", "straw_man"]].to_string(index=False))
    print("\nKIT pairs resolved naively (Wilcoxon+Holm) but NOT by the bootstrap:")
    nm = naive.merge(res[["a", "b", "maxt_calibrated"]], on=["a", "b"])
    print(nm[(nm.p_wilcoxon_holm < ALPHA) & ~nm.maxt_calibrated][
        ["a", "b", "delta", "wins_a", "p_wilcoxon_holm"]].to_string(index=False))

    pd.DataFrame([dict(**breaks, **summary)]).to_csv(
        OUT / "effn_breakpoints.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
