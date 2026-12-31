"""Early-life variant of the Oxford LOCO reproduction.

(a) Train on only the first N characterisation points of each training cell, test on the
    held-out cell -- on all its points, and separately on the points beyond index N.
(b) Extrapolate cycles-to-80%-SOH for the held-out cell from its own first N points.
    Cells that never reach 80% within the record are censored and excluded, not imputed.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).parent))
from oxford_run_loco import add_boosters, grids, metrics  # noqa: E402

from sklearn.model_selection import GridSearchCV, KFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

FEATS = ["efc", "ic_peak", "t_mean"]
EOL = 80.0


def early_loco(df, target, seeds, Ns, only):
    cells = sorted(df.cell.unique())
    rows = []
    for seed in seeds:
        models = [m for m in add_boosters(grids(seed), seed) if not only or m[0] in only]
        for N in Ns:
            for cell in cells:
                tr = (df[df.cell != cell].sort_values(["cell", "cycle"])
                      .groupby("cell").head(N))
                te = df[df.cell == cell].sort_values("cycle")
                late = te.iloc[N:]
                Xtr, ytr = tr[FEATS].values, tr[target].values
                inner = KFold(n_splits=10, shuffle=True, random_state=seed)
                for name, est, grid in models:
                    pipe = Pipeline([("s", StandardScaler()), ("m", est)])
                    if grid:
                        gs = GridSearchCV(pipe, grid, cv=inner,
                                          scoring="neg_mean_absolute_error", n_jobs=-1)
                        gs.fit(Xtr, ytr)
                        best = gs.best_estimator_
                    else:
                        best = pipe.fit(Xtr, ytr)
                    rows.append(dict(seed=seed, N=N, model=name, test_cell=cell,
                                     n_train=len(tr), scope="all", n_test=len(te),
                                     **metrics(te[target].values, best.predict(te[FEATS].values))))
                    rows.append(dict(seed=seed, N=N, model=name, test_cell=cell,
                                     n_train=len(tr), scope="beyond_N", n_test=len(late),
                                     **metrics(late[target].values, best.predict(late[FEATS].values))))
            print(f"  seed {seed} N={N} done", flush=True)
    return pd.DataFrame(rows)


def eol_extrapolation(df, target, Ns):
    """Cycles-to-80%-SOH from each cell's own first N points, versus the observed crossing."""
    rows = []
    for cell, g in df.groupby("cell"):
        g = g.sort_values("cycle")
        below = g[g[target] < EOL]
        if below.empty:
            rows.append(dict(cell=cell, censored=True, true_eol=np.nan,
                             min_soh=g[target].min()))
            continue
        # linear interpolation between the bracketing characterisation points
        i = below.index[0]
        prev = g[g.cycle < g.loc[i, "cycle"]].iloc[-1]
        f = (prev[target] - EOL) / (prev[target] - g.loc[i, target])
        true_eol = prev.cycle + f * (g.loc[i, "cycle"] - prev.cycle)
        rec = dict(cell=cell, censored=False, true_eol=true_eol, min_soh=g[target].min())
        for N in Ns:
            head = g.head(N)
            for deg, tag in [(1, "lin"), (2, "quad")]:
                c = np.polyfit(head.cycle.values, head[target].values, deg)
                r = np.roots(np.r_[c[:-1], c[-1] - EOL])
                r = r[np.isreal(r)].real
                r = r[r > head.cycle.max()]
                rec[f"pred_N{N}_{tag}"] = float(r.min()) if len(r) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--target", default="soh_pct")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--Ns", type=int, nargs="+", default=[8, 16, 23])
    p.add_argument("--models", nargs="*", default=None)
    p.add_argument("-o", "--outdir", required=True)
    a = p.parse_args()

    df = pd.read_csv(a.features)
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    res = early_loco(df, a.target, list(range(a.seeds)), a.Ns, a.models)
    res.to_csv(outdir / "oxford_early_life_loco.csv", index=False)
    print(res[res.scope == "all"].groupby(["N", "model"])[["mae", "rmse"]].mean().round(3).to_string())

    eol = eol_extrapolation(df, a.target, a.Ns)
    eol.to_csv(outdir / "oxford_early_life_eol.csv", index=False)
    print("\n" + eol.round(1).to_string(index=False))
