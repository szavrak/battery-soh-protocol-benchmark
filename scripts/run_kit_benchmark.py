"""Leave-one-protocol-out SOH benchmark on the KIT triplicate grid (n = 76 protocols).

Protocol
  outer  : LOPO over the 76 aging protocols; all 3 replicates of the held-out
           protocol are scored, none of them is ever in training.
  inner  : 15 of the 75 training protocols held out (rotated by seed) to pick one
           config per model; the model is then refit on all 75 training protocols.
  scaler : median imputer + StandardScaler fit on the training protocols only.
  seqs   : built per cell AFTER the split, ordered by check-up index, left-padded
           by edge repetition so every row is scorable and all 76 protocols survive.
  metrics: MAE / RMSE / R2 in SOH percentage units, per protocol, averaged over the
           76 protocols, plus the worst protocol. 5 seeds, mean +/- SD.

Stages
  shortcut  the Oxford throughput-shortcut test + single-feature oracle probe
  tab-one   one tabular model (all seeds, all folds)
  dl-one    one torch model
  collect   assemble the reported tables
  stats     Friedman / Nemenyi / Wilcoxon+Holm / MDE
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kit_features import feature_columns  # noqa: E402

DER = Path(os.path.expanduser("~/battery-data/kit/derived"))
PARTS = DER / "kit_parts"
OUT = ROOT / "outputs"
N_INNER = 15          # training protocols held out for inner selection
MAX_EPOCHS = 200
PATIENCE = 25
DL_CONFIGS = [(1e-3, 32), (3e-3, 64)]

TAB_CONFIGS = {
    "RandomForest": [dict(n_estimators=300, min_samples_leaf=1),
                     dict(n_estimators=300, min_samples_leaf=4),
                     dict(n_estimators=300, max_features=0.5, min_samples_leaf=2)],
    "ExtraTrees": [dict(n_estimators=300, min_samples_leaf=1),
                   dict(n_estimators=300, min_samples_leaf=4),
                   dict(n_estimators=300, max_features=0.5, min_samples_leaf=2)],
    "HistGradientBoosting": [dict(max_iter=300, learning_rate=0.05),
                             dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=15),
                             dict(max_iter=600, learning_rate=0.03)],
    "XGBoost": [dict(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8),
                dict(n_estimators=400, learning_rate=0.1, max_depth=4, subsample=0.8),
                dict(n_estimators=800, learning_rate=0.03, max_depth=6, subsample=0.8)],
    "LightGBM": [dict(n_estimators=400, learning_rate=0.05, num_leaves=31),
                 dict(n_estimators=400, learning_rate=0.1, num_leaves=15),
                 dict(n_estimators=800, learning_rate=0.03, num_leaves=31)],
    "Ridge": [dict(alpha=a) for a in (0.01, 1.0, 100.0)],
}


def make_tab(name, cfg, seed):
    if name == "RandomForest":
        m = RandomForestRegressor(random_state=seed, n_jobs=2, **cfg)
    elif name == "ExtraTrees":
        m = ExtraTreesRegressor(random_state=seed, n_jobs=2, **cfg)
    elif name == "HistGradientBoosting":
        m = HistGradientBoostingRegressor(random_state=seed, **cfg)
    elif name == "XGBoost":
        from xgboost import XGBRegressor
        m = XGBRegressor(random_state=seed, n_jobs=2, tree_method="hist", **cfg)
    elif name == "LightGBM":
        from lightgbm import LGBMRegressor
        m = LGBMRegressor(random_state=seed, n_jobs=2, verbose=-1, **cfg)
    elif name == "Ridge":
        m = Ridge(random_state=None, **cfg)
    else:
        raise ValueError(name)
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("sc", StandardScaler()), ("m", m)])


# ------------------------------------------------------------------ data

def load(feature_set):
    tab = pd.read_parquet(DER / "kit_features.parquet")
    tab = tab.sort_values(["cell", "checkup_index"]).reset_index(drop=True)
    feats = feature_columns(tab, feature_set)
    return tab, feats


def inner_split(protocols, seed):
    """Deterministic rotation: 15 of the 75 training protocols, rotated by seed."""
    p = np.asarray(sorted(protocols))
    start = (seed * N_INNER) % len(p)
    idx = (np.arange(N_INNER) + start) % len(p)
    val = set(p[idx].tolist())
    return [x for x in p if x not in val], sorted(val)


def train_limit_mask(tab, protocols, n_first):
    """Rows of `protocols` restricted to each cell's first n_first check-ups."""
    m = tab.parameter_id.isin(protocols)
    if not n_first:
        return m
    rank = tab.groupby("cell").cumcount()
    return m & (rank < n_first)


# ------------------------------------------------------------------ sequences

def build_seqs(tab, feats, k):
    """Per cell: (n_rows, k, n_feat) with left edge padding. Returns dict cell -> X."""
    out = {}
    for cell, g in tab.groupby("cell", sort=True):
        f = g[feats].to_numpy(np.float32)
        pad = np.repeat(f[:1], k - 1, axis=0) if k > 1 else np.zeros((0, f.shape[1]), np.float32)
        fp = np.concatenate([pad, f], axis=0)
        out[cell] = np.stack([fp[i:i + k] for i in range(len(f))]).astype(np.float32)
    return out


def fit_torch(name, Xtr, ytr, Xva, yva, lr, hidden, seed, fixed_epochs=None):
    import torch
    from dl_models import build
    torch.manual_seed(seed)
    model = build(name, Xtr.shape[2], Xtr.shape[1], hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = torch.nn.MSELoss()
    xt, yt = torch.tensor(Xtr), torch.tensor(ytr)
    bs = 256
    g = torch.Generator().manual_seed(seed)
    best, best_ep, best_state = np.inf, 1, None
    n_ep = fixed_epochs or MAX_EPOCHS
    for ep in range(1, n_ep + 1):
        model.train()
        perm = torch.randperm(len(xt), generator=g)
        for i in range(0, len(xt), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            lossf(model(xt[b]), yt[b]).backward()
            opt.step()
        if fixed_epochs:
            continue
        model.eval()
        with torch.no_grad():
            pv = model(torch.tensor(Xva)).numpy()
        v = float(np.mean(np.abs(pv - yva)))
        if v < best - 1e-7:
            best, best_ep = v, ep
            best_state = {kk: vv.detach().clone() for kk, vv in model.state_dict().items()}
        elif ep - best_ep >= PATIENCE:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_ep, best


# ------------------------------------------------------------------ runners

def run_tabular(name, tab, feats, seeds, n_first=0):
    prot = sorted(tab.parameter_id.unique())
    X = tab[feats].to_numpy(np.float64)
    y = tab.soh.to_numpy(np.float64)
    rows = []
    for seed in seeds:
        for held in prot:
            tr = [p for p in prot if p != held]
            inner, val = inner_split(tr, seed)
            mi = train_limit_mask(tab, inner, n_first).to_numpy()
            mv = tab.parameter_id.isin(val).to_numpy()
            best = None
            for ci, cfg in enumerate(TAB_CONFIGS[name]):
                m = make_tab(name, cfg, seed).fit(X[mi], y[mi])
                v = float(np.mean(np.abs(m.predict(X[mv]) - y[mv])))
                if best is None or v < best[0]:
                    best = (v, ci)
            mt = train_limit_mask(tab, tr, n_first).to_numpy()
            me = (tab.parameter_id == held).to_numpy()
            t0 = time.perf_counter()
            m = make_tab(name, TAB_CONFIGS[name][best[1]], seed).fit(X[mt], y[mt])
            pred = m.predict(X[me])
            rows.append(pd.DataFrame(dict(
                model=name, seed=seed, parameter_id=held,
                cell=tab.cell.to_numpy()[me], checkup_index=tab.checkup_index.to_numpy()[me],
                y=y[me], pred=pred, cfg=best[1], fit_s=time.perf_counter() - t0)))
    return pd.concat(rows, ignore_index=True)


def run_dl(name, k, tab, feats, seeds, n_first=0):
    import torch
    from dl_models import n_params
    torch.set_num_threads(2)
    prot = sorted(tab.parameter_id.unique())
    seqs = build_seqs(tab, feats, k)
    cells = tab.cell.to_numpy()
    y_all = tab.soh.to_numpy(np.float32)
    # row order inside each cell matches build_seqs (tab is sorted by cell, index)
    cell_rows = {c: np.where(cells == c)[0] for c in seqs}
    rows = []
    for seed in seeds:
        for held in prot:
            tr = [p for p in prot if p != held]
            inner, val = inner_split(tr, seed)

            def gather(protocols, limit):
                m = train_limit_mask(tab, protocols, limit).to_numpy()
                Xs, ys = [], []
                for c, ridx in cell_rows.items():
                    sel = m[ridx]
                    if sel.any():
                        Xs.append(seqs[c][sel])
                        ys.append(y_all[ridx][sel])
                return np.concatenate(Xs), np.concatenate(ys)

            Xi, yi = gather(inner, n_first)
            Xv, yv = gather(val, n_first)
            mu = Xi.reshape(-1, Xi.shape[-1]).mean(0)
            sd = Xi.reshape(-1, Xi.shape[-1]).std(0) + 1e-8
            mu = np.nan_to_num(mu)
            ym, ys_ = yi.mean(), yi.std() + 1e-8

            def prep(X, y):
                Xz = np.nan_to_num((X - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)
                return Xz.astype(np.float32), ((y - ym) / ys_).astype(np.float32)

            si, ti = prep(Xi, yi)
            sv, tv = prep(Xv, yv)
            best = None
            for lr, hidden in DL_CONFIGS:
                _, ep, v = fit_torch(name, si, ti, sv, tv, lr, hidden, seed)
                if best is None or v < best[0]:
                    best = (v, lr, hidden, ep)
            _, lr, hidden, ep = best

            Xt, yt = gather(tr, n_first)
            mu = Xt.reshape(-1, Xt.shape[-1]).mean(0)
            sd = Xt.reshape(-1, Xt.shape[-1]).std(0) + 1e-8
            mu = np.nan_to_num(mu)
            ym, ys_ = yt.mean(), yt.std() + 1e-8
            st, tt = prep(Xt, yt)
            me = (tab.parameter_id == held).to_numpy()
            Xe, ye = gather([held], 0)
            se, _ = prep(Xe, ye)
            t0 = time.perf_counter()
            model, _, _ = fit_torch(name, st, tt, None, None, lr, hidden, seed,
                                    fixed_epochs=max(ep, 5))
            model.eval()
            with torch.no_grad():
                pred = model(torch.tensor(se)).numpy() * ys_ + ym
            rows.append(pd.DataFrame(dict(
                model=name, seed=seed, parameter_id=held,
                cell=tab.cell.to_numpy()[me], checkup_index=tab.checkup_index.to_numpy()[me],
                y=tab.soh.to_numpy()[me], pred=pred.astype(np.float64),
                cfg=hidden, fit_s=time.perf_counter() - t0,
                params=n_params(model))))
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------ metrics

def per_protocol(preds):
    """MAE / RMSE / R2 in SOH percentage points, per (model, seed, protocol)."""
    d = preds.copy()
    d["e"] = (d.pred - d.y) * 100.0
    d["yp"] = d.y * 100.0

    def f(g):
        ss = float(np.sum((g.yp - g.yp.mean()) ** 2))
        return pd.Series(dict(
            mae=float(np.mean(np.abs(g.e))),
            rmse=float(np.sqrt(np.mean(g.e ** 2))),
            r2=float(1 - np.sum(g.e ** 2) / ss) if ss > 0 else np.nan,
            n=len(g)))
    return d.groupby(["model", "seed", "parameter_id"]).apply(f, include_groups=False).reset_index()


def summarise(pp):
    seedm = pp.groupby(["model", "seed"])[["mae", "rmse", "r2"]].mean().reset_index()
    agg = seedm.groupby("model").agg(
        mae_mean=("mae", "mean"), mae_sd=("mae", "std"),
        rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
        r2_mean=("r2", "mean"), r2_sd=("r2", "std")).reset_index()
    w = pp.groupby(["model", "parameter_id"])["mae"].mean().reset_index()
    worst = w.loc[w.groupby("model")["mae"].idxmax()].rename(
        columns={"parameter_id": "worst_protocol", "mae": "worst_protocol_mae"})
    return agg.merge(worst, on="model").sort_values("mae_mean")


# ------------------------------------------------------------------ shortcut test

def shortcut_test(tab):
    """Does the Oxford EFC shortcut reproduce on KIT?"""
    tab = tab.copy()
    tab["cyc_q_norm"] = tab.cyc_q_dischg / tab.q_ref_Ah   # Oxford's q_dc / C_nom analogue
    rows = []
    for col in ["d_pre_thru_cyc_Ah", "d_pre_thru_sum_Ah", "d_pre_ncyc_op",
                "d_thru_cyc_Ah", "d_thru_sum_Ah", "cyc_q_dischg", "cyc_q_norm"]:
        for cell, g in tab.groupby("cell"):
            g = g.dropna(subset=[col, "soh"])
            if len(g) < 3 or g[col].std() == 0:
                continue
            rows.append(dict(feature=col, cell=cell,
                             parameter_id=int(g.parameter_id.iloc[0]),
                             age_type=int(g.age_type.iloc[0]),
                             r=float(np.corrcoef(g[col], g.soh)[0, 1]), n=len(g)))
    corr = pd.DataFrame(rows)

    probe = []
    prot = sorted(tab.parameter_id.unique())
    for col in ["d_pre_thru_cyc_Ah", "d_pre_thru_sum_Ah", "d_pre_ncyc_op",
                "pre_thru_cyc_Ah", "cyc_q_dischg", "cyc_q_norm", "soh_lag1"]:
        d = tab[["parameter_id", "cell", "soh", col]].dropna()
        errs = []
        for held in prot:
            tr, te = d[d.parameter_id != held], d[d.parameter_id == held]
            if len(te) == 0 or tr[col].std() == 0:
                continue
            b, a = np.polyfit(tr[col], tr.soh, 1)
            p = a + b * te[col]
            errs.append(dict(parameter_id=held, mae=float(np.mean(np.abs(p - te.soh))) * 100))
        e = pd.DataFrame(errs)
        probe.append(dict(feature=col, n_protocols=len(e), n_rows=len(d),
                          lopo_mae_pp=e.mae.mean(), worst_protocol_mae_pp=e.mae.max()))
    return corr, pd.DataFrame(probe)


# ------------------------------------------------------------------ statistics

# Measured pooled within-protocol replicate SD (run_variance_decomposition.py).
SIGMA_W_POOLED = 1.504
SIGMA_W_BY_SOH = [((0.98, 1.01), 0.106), ((0.95, 0.98), 0.187), ((0.90, 0.95), 0.303),
                  ((0.85, 0.90), 0.767), ((0.80, 0.85), 0.878), ((0.75, 0.80), 1.239),
                  ((0.70, 0.75), 2.190), ((0.00, 0.70), 6.002)]


def mde_paired(n, sd, power=0.80, alpha=0.05):
    """Smallest detectable paired mean difference. scipy's noncentral t returns NaN at
    df = 75 for the noncentralities involved here, so power is evaluated with the normal
    approximation to the noncentral t against a t critical value (df = 75, error < 1 %)."""
    from scipy import stats as sst
    tcrit = sst.t.ppf(1 - alpha / 2, n - 1)

    def pw(delta):
        nc = delta * np.sqrt(n) / sd
        return sst.norm.cdf(nc - tcrit) + sst.norm.cdf(-nc - tcrit)

    lo, hi = 0.0, sd * 5
    for _ in range(200):
        mid = (lo + hi) / 2
        if pw(mid) < power:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def required_n_paired(delta, sd, power=0.80, alpha=0.05, nmax=100000):
    from scipy import stats as sst
    if delta == 0:
        return np.nan
    n = 3
    while n < nmax:
        tcrit = sst.t.ppf(1 - alpha / 2, n - 1)
        nc = abs(delta) * np.sqrt(n) / sd
        if sst.norm.cdf(nc - tcrit) + sst.norm.cdf(-nc - tcrit) >= power:
            return n
        n += 1
    return np.nan


def paired_tests_local(mat, pairs, label):
    from scipy import stats as sst
    import run_significance_tests as S
    rows = []
    for a, b in pairs:
        d = mat.loc[a].values - mat.loc[b].values
        rows.append(dict(family=label, a=a, b=b, n=len(d),
                         mean_a=mat.loc[a].mean(), mean_b=mat.loc[b].mean(),
                         delta=d.mean(), sd_diff=d.std(ddof=1),
                         wins_a=int((d < 0).sum()),
                         p_wilcoxon=sst.wilcoxon(d, alternative="two-sided").pvalue,
                         p_ttest=sst.ttest_rel(mat.loc[a].values, mat.loc[b].values).pvalue))
    df = pd.DataFrame(rows)
    df["p_wilcoxon_holm"] = S.holm(df.p_wilcoxon)
    df["p_ttest_holm"] = S.holm(df.p_ttest)
    df["mde_power80"] = [mde_paired(r.n, r.sd_diff) for r in df.itertuples()]
    df["n_needed_power80"] = [required_n_paired(r.delta, r.sd_diff) for r in df.itertuples()]
    return df


def run_stats(tag):
    """Friedman / Nemenyi / Wilcoxon+Holm / MDE over the 76 protocols."""
    import run_significance_tests as S

    pp = pd.read_csv(OUT / f"kit_perprotocol_{tag}.csv")
    mat = pp.groupby(["model", "parameter_id"])["mae"].mean().unstack()
    mat = mat.loc[[m for m in S.COMMON if m in mat.index]]
    assert mat.notna().all().all(), "every model must cover every protocol"

    fr = S.friedman(mat)
    names = list(mat.index)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    pw = paired_tests_local(mat, pairs, f"kit_{tag}_all_pairs")

    mr = fr["mean_ranks"]
    nem = []
    for a, b in pairs:
        gap = abs(mr[a] - mr[b])
        nem.append(dict(a=a, b=b, rank_a=mr[a], rank_b=mr[b], rank_gap=gap,
                        CD=fr["CD"], significant=bool(gap > fr["CD"])))
    nem = pd.DataFrame(nem).sort_values("rank_gap", ascending=False)

    sds = S.pair_sd_summary(mat)
    n = mat.shape[1]
    power = dict(matrix=tag, k=mat.shape[0], n_folds=n,
                 sd_paired_diff_median=float(np.median(sds)),
                 sd_paired_diff_q1=float(np.percentile(sds, 25)),
                 sd_paired_diff_q3=float(np.percentile(sds, 75)),
                 mde_power80=mde_paired(n, float(np.median(sds))),
                 mde_power50=mde_paired(n, float(np.median(sds)), power=0.50),
                 method_spread=float(mat.mean(axis=1).max() - mat.mean(axis=1).min()),
                 min_two_sided_rank_p=2 * 0.5 ** n)
    two = S.two_way(mat)

    fr_row = {k: v for k, v in fr.items() if k != "mean_ranks"}
    fr_row["matrix"] = tag
    fr_row["nemenyi_resolved"] = int(nem.significant.sum())
    fr_row["nemenyi_pairs"] = len(nem)
    fr_row["wilcoxon_holm_resolved"] = int((pw.p_wilcoxon_holm < 0.05).sum())
    fr_row.update({f"twoway_{k}": v for k, v in two.items()})

    pd.DataFrame([fr_row]).to_csv(OUT / f"kit_stats_friedman_{tag}.csv", index=False)
    mr.rename("mean_rank").to_frame().to_csv(OUT / f"kit_stats_mean_ranks_{tag}.csv")
    nem.to_csv(OUT / f"kit_stats_nemenyi_{tag}.csv", index=False)
    pw.to_csv(OUT / f"kit_stats_pairwise_{tag}.csv", index=False)
    pd.DataFrame([power]).to_csv(OUT / f"kit_stats_power_{tag}.csv", index=False)

    print(f"Friedman chi2={fr['chi2_F']:.2f} p={fr['p_chi2']:.3g} | Iman-Davenport "
          f"p={fr['p_ID']:.3g} | permutation p={fr['p_perm']:.3g}")
    print(f"CD = {fr['CD']:.3f}, rank spread = {fr['rank_spread']:.3f}")
    print(f"Nemenyi resolved {int(nem.significant.sum())} / {len(nem)}; "
          f"Wilcoxon+Holm resolved {int((pw.p_wilcoxon_holm < 0.05).sum())} / {len(pw)}")
    print(f"MDE at n={n}, 80% power: {power['mde_power80']:.4f} pp "
          f"(median paired-diff SD {power['sd_paired_diff_median']:.4f})")
    print(mr.to_string())
    return fr_row


def run_floor(tag):
    """Model RMSE against the measured replicate noise floor, pooled and by SOH bin."""
    parts = sorted(PARTS.glob(f"*_{tag}.csv"))
    preds = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    preds["e"] = (preds.pred - preds.y) * 100.0
    rows = []
    for model, g in preds.groupby("model"):
        pooled = float(np.sqrt(np.mean(g.e ** 2)))
        rows.append(dict(model=model, bin="pooled", n=len(g), sigma_within=SIGMA_W_POOLED,
                         rmse=pooled, ratio=pooled / SIGMA_W_POOLED,
                         mae=float(np.mean(np.abs(g.e)))))
        for (lo, hi), sw in SIGMA_W_BY_SOH:
            s = g[(g.y >= lo) & (g.y < hi)]
            if len(s) == 0:
                continue
            r = float(np.sqrt(np.mean(s.e ** 2)))
            rows.append(dict(model=model, bin=f"[{lo:.2f}, {hi:.2f})", n=len(s),
                             sigma_within=sw, rmse=r, ratio=r / sw,
                             mae=float(np.mean(np.abs(s.e)))))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"kit_noise_floor_ratio_{tag}.csv", index=False)
    print(out[out.bin == "pooled"].sort_values("rmse").round(3).to_string(index=False))
    return out


def run_earlylife(fset, limits):
    """Spearman rho of the early-life model ranking against the full-data ranking."""
    from scipy import stats as sstats
    full = pd.read_csv(OUT / f"kit_benchmark_{fset}_N0.csv").set_index("model")
    rows, tabs = [], []
    for N in limits:
        f = OUT / f"kit_benchmark_{fset}_N{N}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f).set_index("model")
        common = [m for m in full.index if m in d.index]
        rho, p = sstats.spearmanr(full.loc[common, "mae_mean"], d.loc[common, "mae_mean"])
        rows.append(dict(N=N, n_models=len(common), spearman_rho=rho, p=p,
                         best_full=full.mae_mean.idxmin(), best_early=d.mae_mean.idxmin(),
                         mae_full_best=full.mae_mean.min(), mae_early_best=d.mae_mean.min()))
        t = d.loc[common, ["mae_mean", "mae_sd"]].reset_index()
        t.insert(0, "N", N)
        tabs.append(t)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / f"kit_earlylife_rank_{fset}.csv", index=False)
    if tabs:
        pd.concat(tabs, ignore_index=True).to_csv(OUT / f"kit_earlylife_table_{fset}.csv",
                                                  index=False)
    print(res.round(4).to_string(index=False))
    return res


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["shortcut", "tab-one", "dl-one", "collect", "stats",
                             "floor", "earlylife"])
    ap.add_argument("--model")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--set", dest="fset", default="A")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    PARTS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    tag = f"{args.fset}_N{args.limit}"
    if args.stage == "stats":
        sys.path.insert(0, str(ROOT / "scripts"))
        run_stats(tag)
        return
    if args.stage == "floor":
        run_floor(tag)
        return
    if args.stage == "earlylife":
        run_earlylife(args.fset, [3, 6, 8])
        return

    tab, feats = load(args.fset)
    seeds = list(range(args.seeds))

    if args.stage == "shortcut":
        tab_b, _ = load("C")
        corr, probe = shortcut_test(tab_b)
        corr.to_csv(OUT / "kit_shortcut_correlations.csv", index=False)
        probe.to_csv(OUT / "kit_shortcut_probe.csv", index=False)
        print("within-cell |r| between the first difference of a throughput feature and SOH:")
        print(corr.groupby(["feature", "age_type"]).r.describe()[
            ["count", "mean", "50%", "min", "max"]].round(4).to_string())
        print("\nsingle-feature OLS oracle probe, leave-one-protocol-out:")
        print(probe.round(4).to_string(index=False))
        return

    if args.stage == "collect":
        parts = sorted(PARTS.glob(f"*_{args.fset}_N{args.limit}.csv"))
        preds = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        pp = per_protocol(preds)
        tag = f"{args.fset}_N{args.limit}"
        pp.to_csv(OUT / f"kit_perprotocol_{tag}.csv", index=False)
        summ = summarise(pp)
        summ.to_csv(OUT / f"kit_benchmark_{tag}.csv", index=False)
        print(f"{len(parts)} parts, {len(preds)} predictions, "
              f"{preds.parameter_id.nunique()} protocols, {preds.model.nunique()} models")
        print(summ.round(4).to_string(index=False))
        return

    name = args.model
    f = PARTS / f"{name}_k{args.k}_{args.fset}_N{args.limit}.csv"
    if f.exists():
        print(f"skip {f.name}")
        return
    t0 = time.perf_counter()
    if args.stage == "tab-one":
        p = run_tabular(name, tab, feats, seeds, n_first=args.limit)
    else:
        p = run_dl(name, args.k, tab, feats, seeds, n_first=args.limit)
    p.to_csv(f, index=False)
    print(f"{f.name}: {len(p)} rows, {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
