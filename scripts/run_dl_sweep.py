"""Deep-learning / sequence-model sweep for Oxford SOH under leave-one-cell-out.

Protocol (identical outer loop to the tree/AutoML reproduction):
  outer  : LOCO, 8 folds, the held-out cell never touches training or selection
  inner  : 2 of the 7 training cells held out (rotated by seed) for early stopping
           and config selection; the model is then refit on all 7 training cells
           for the selected epoch budget
  scaler : StandardScaler on features and target, fit on the fitting cells only
  metrics: MAE / RMSE / R2 / MAPE in SOH percentage units, per cell and averaged
  seeds  : 5

Sequences are built from consecutive characterization points of one cell, ordered
by `cycle`; they never span a cell boundary. Input = last k points x 3 features,
target = soh_pct at the final point. The tabular MLP is the k = 1 case.

Usage:
    python scripts/run_dl_sweep.py --out-dir outputs [--early-life]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dl_models import build, n_params  # noqa: E402

FEATURES = ["efc", "ic_peak", "t_mean"]
TARGET = "soh_pct"
DEVICE = torch.device("cpu")  # models are tiny; CPU beats MPS launch overhead here
MAX_EPOCHS = 300
PATIENCE = 40
CONFIGS = [(1e-3, 32), (1e-3, 64), (3e-3, 32), (3e-3, 64)]  # (lr, hidden)


# ---------------------------------------------------------------- data

def cell_seqs(rows, k):
    """(X, y, point_idx) for one cell's rows, already sorted by cycle."""
    f = rows[FEATURES].to_numpy(np.float32)
    y = rows[TARGET].to_numpy(np.float32)
    n = len(rows)
    idx = np.arange(k - 1, n)
    if len(idx) == 0:
        return np.zeros((0, k, len(FEATURES)), np.float32), y[idx], idx
    X = np.stack([f[i - k + 1:i + 1] for i in idx]).astype(np.float32)
    return X, y[idx], idx


def stack(seqs, cells):
    X = np.concatenate([seqs[c][0] for c in cells])
    y = np.concatenate([seqs[c][1] for c in cells])
    return X, y


def scale(Xtr, ytr, *others):
    mu = Xtr.reshape(-1, Xtr.shape[-1]).mean(0)
    sd = Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-8
    ym, ys = ytr.mean(), ytr.std() + 1e-8
    out = [((Xtr - mu) / sd, (ytr - ym) / ys)]
    for X, y in others:
        out.append(((X - mu) / sd, (y - ym) / ys))
    return out, (ym, ys)


# ---------------------------------------------------------------- training

def fit(name, Xtr, ytr, Xva, yva, ym, ys, lr, hidden, seed, max_epochs=MAX_EPOCHS,
        fixed_epochs=None):
    """Train one model. Returns (model, best_epoch, best_val_mae_pct, seconds)."""
    torch.manual_seed(seed)
    k = Xtr.shape[1]
    model = build(name, Xtr.shape[2], k, hidden).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.MSELoss()

    xt = torch.tensor(Xtr, device=DEVICE)
    yt = torch.tensor(ytr, device=DEVICE)
    bs = min(32, len(xt))
    g = torch.Generator().manual_seed(seed)

    best, best_ep, best_state = np.inf, 1, None
    t0 = time.perf_counter()
    n_ep = fixed_epochs if fixed_epochs else max_epochs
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
            pv = model(torch.tensor(Xva, device=DEVICE)).cpu().numpy() * ys + ym
        vmae = float(np.mean(np.abs(pv - (yva * ys + ym))))
        if vmae < best - 1e-6:
            best, best_ep = vmae, ep
            best_state = {k_: v.detach().clone() for k_, v in model.state_dict().items()}
        elif ep - best_ep >= PATIENCE:
            break
    secs = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_ep, best, secs


def predict(model, X, ym, ys):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X, device=DEVICE)).cpu().numpy() * ys + ym


# ---------------------------------------------------------------- sweep

def run_variant(name, k, df, cells, seeds, train_limit=None):
    """LOCO x seeds for one (model, k). Returns per-point prediction rows."""
    per_cell = {c: g.sort_values("cycle").reset_index(drop=True) for c, g in df.groupby("cell")}
    full = {c: cell_seqs(r, k) for c, r in per_cell.items()}
    if train_limit:
        short = {c: cell_seqs(r.iloc[:train_limit], k) for c, r in per_cell.items()}
    else:
        short = full

    rows = []
    for seed in seeds:
        for test_cell in cells:
            tr_cells = [c for c in cells if c != test_cell]
            v0 = (2 * seed) % 7
            val_cells = [tr_cells[v0], tr_cells[(v0 + 1) % 7]]
            inner = [c for c in tr_cells if c not in val_cells]
            if min(len(short[c][1]) for c in inner + val_cells) == 0:
                continue  # no sequences available at this k / train_limit

            Xi, yi = stack(short, inner)
            Xv, yv = stack(short, val_cells)
            (si, sv), (ym, ys) = scale(Xi, yi, (Xv, yv))

            best = None
            for lr, hidden in CONFIGS:
                _, ep, vmae, _ = fit(name, si[0], si[1], sv[0], sv[1], ym, ys, lr, hidden, seed)
                if best is None or vmae < best[0]:
                    best = (vmae, lr, hidden, ep)
            _, lr, hidden, ep = best

            Xt, yt = stack(short, tr_cells)
            Xe, ye, pidx = full[test_cell]
            (st, se), (ym, ys) = scale(Xt, yt, (Xe, ye))
            model, _, _, secs = fit(name, st[0], st[1], None, None, ym, ys, lr, hidden,
                                    seed, fixed_epochs=max(ep, 5))
            pred = predict(model, se[0], ym, ys)

            rows.append(pd.DataFrame(dict(
                model=name, k=k, seed=seed, cell=test_cell, point_idx=pidx,
                y=ye, pred=pred, params=n_params(model), hidden=hidden, lr=lr,
                epochs=max(ep, 5), train_s=secs)))
    return pd.concat(rows, ignore_index=True) if rows else None


def run_ref(name, df, cells, seeds, train_limit=None):
    """Ridge / Mean reference rows on the same LOCO protocol (tabular, k = 1)."""
    per_cell = {c: g.sort_values("cycle").reset_index(drop=True) for c, g in df.groupby("cell")}
    rows = []
    for seed in seeds:
        for test_cell in cells:
            tr_cells = [c for c in cells if c != test_cell]
            v0 = (2 * seed) % 7
            val_cells = [tr_cells[v0], tr_cells[(v0 + 1) % 7]]
            inner = [c for c in tr_cells if c not in val_cells]

            def xy(cs):
                r = pd.concat([per_cell[c].iloc[:train_limit] if train_limit else per_cell[c]
                               for c in cs])
                return r[FEATURES].to_numpy(), r[TARGET].to_numpy()

            Xi, yi = xy(inner)
            Xv, yv = xy(val_cells)
            Xt, yt = xy(tr_cells)
            te = per_cell[test_cell]
            Xe, ye = te[FEATURES].to_numpy(), te[TARGET].to_numpy()

            t0 = time.perf_counter()
            if name == "Mean":
                pred = np.full(len(ye), yt.mean())
                npar = 1
            else:
                mu, sd = Xi.mean(0), Xi.std(0) + 1e-8
                best_a = min([1e-3, 1e-2, 1e-1, 1.0, 10.0],
                             key=lambda a: np.mean(np.abs(
                                 Ridge(alpha=a).fit((Xi - mu) / sd, yi).predict((Xv - mu) / sd) - yv)))
                mu, sd = Xt.mean(0), Xt.std(0) + 1e-8
                m = Ridge(alpha=best_a).fit((Xt - mu) / sd, yt)
                pred = m.predict((Xe - mu) / sd)
                npar = Xe.shape[1] + 1
            secs = time.perf_counter() - t0
            rows.append(pd.DataFrame(dict(
                model=name, k=1, seed=seed, cell=test_cell,
                point_idx=np.arange(len(ye)), y=ye, pred=pred, params=npar,
                hidden=0, lr=0.0, epochs=0, train_s=secs)))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- metrics

def metrics(y, p):
    e = p - y
    return dict(mae=float(np.mean(np.abs(e))),
                rmse=float(np.sqrt(np.mean(e ** 2))),
                r2=float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)),
                mape=float(np.mean(np.abs(e / y)) * 100))


def summarise(preds, min_idx=None, tag=""):
    """Per-(model,k,seed) fold-averaged metrics, then mean +/- SD over seeds."""
    d = preds if min_idx is None else preds[preds.point_idx >= min_idx]
    cellm = (d.groupby(["model", "k", "seed", "cell"])
             .apply(lambda g: pd.Series(metrics(g.y.to_numpy(), g.pred.to_numpy())),
                    include_groups=False)
             .reset_index())
    seedm = cellm.groupby(["model", "k", "seed"])[["mae", "rmse", "r2", "mape"]].mean().reset_index()
    agg = seedm.groupby(["model", "k"]).agg(
        mae_mean=("mae", "mean"), mae_sd=("mae", "std"),
        rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
        r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
        mape_mean=("mape", "mean"), mape_sd=("mape", "std")).reset_index()
    # worst cell = the cell with the highest seed-averaged MAE
    w = cellm.groupby(["model", "k", "cell"])["mae"].mean().reset_index()
    worst = w.loc[w.groupby(["model", "k"])["mae"].idxmax()].rename(
        columns={"cell": "worst_cell", "mae": "worst_cell_mae"})
    agg = agg.merge(worst, on=["model", "k"])
    meta = d.groupby(["model", "k"]).agg(
        params=("params", "median"), train_s=("train_s", "mean"),
        epochs=("epochs", "mean"), n_pred=("y", "size")).reset_index()
    agg = agg.merge(meta, on=["model", "k"])
    agg.insert(0, "subset", tag)
    return agg, cellm


def latency(name, k, hidden, n_feat=3, reps=200):
    torch.manual_seed(0)
    m = build(name, n_feat, k, hidden).to(DEVICE).eval()
    x = torch.randn(1, k, n_feat, device=DEVICE)
    with torch.no_grad():
        for _ in range(20):
            m(x)
        t0 = time.perf_counter()
        for _ in range(reps):
            m(x)
        return (time.perf_counter() - t0) / reps * 1000, n_params(m)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features",
                    default=str(Path.home() / "battery-data/oxford/derived/oxford_features_sg11p3.csv"))
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--stage", choices=["one", "collect", "latency"], default="one")
    ap.add_argument("--model", help="model name for --stage one")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="early-life: first N points per training cell")
    args = ap.parse_args()

    df = pd.read_csv(args.features)
    cells = sorted(df.cell.unique())
    seeds = list(range(args.seeds))
    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)
    derived = Path.home() / "battery-data/oxford/derived/dl_parts"
    derived.mkdir(parents=True, exist_ok=True)

    seq_models = ["LSTM", "GRU", "BiLSTM", "CNN1D", "TCN", "Transformer"]

    if args.stage == "latency":
        rows = []
        for m in ["MLP"] + seq_models:
            for k in ([1] if m == "MLP" else [5, 10]):
                for h in (32, 64):
                    ms, npar = latency(m, k, h)
                    rows.append(dict(model=m, k=k, hidden=h, latency_ms=ms, params=npar))
        pd.DataFrame(rows).to_csv(out / "dl_latency.csv", index=False)
        print(pd.DataFrame(rows).to_string(index=False))
        return

    if args.stage == "one":
        lim = args.limit or None
        f = derived / f"{args.model}_k{args.k}_N{args.limit}.csv"
        if f.exists():
            print(f"skip {f.name}")
            return
        t0 = time.perf_counter()
        if args.model in ("Mean", "Ridge"):
            p = run_ref(args.model, df, cells, seeds, train_limit=lim)
        else:
            p = run_variant(args.model, args.k, df, cells, seeds, train_limit=lim)
        if p is None:
            print(f"{f.name}: NO SEQUENCES AVAILABLE")
            return
        p.to_csv(f, index=False)
        print(f"{f.name}: {time.perf_counter() - t0:.1f}s")
        return

    # collect: merge the per-variant parts into the reported tables
    def load(N):
        parts = sorted(derived.glob(f"*_N{N}.csv"))
        return pd.concat([pd.read_csv(x) for x in parts], ignore_index=True), parts

    preds, parts = load(0)
    print(f"full: {len(parts)} parts, {len(preds)} rows")
    a1, cellm = summarise(preds, tag="native")
    a2, _ = summarise(preds, min_idx=9, tag="common_idx>=9")
    pd.concat([a1, a2], ignore_index=True).to_csv(out / "dl_loco_full.csv", index=False)
    cellm.to_csv(out / "dl_loco_percell.csv", index=False)
    print(a1.sort_values("mae_mean").to_string(index=False))

    rows = []
    for N in (8, 16, 23):
        p, parts = load(N)
        a, _ = summarise(p, tag="native")
        a.insert(0, "N", N)
        rows.append(a)
        print(f"--- N={N} ({len(parts)} parts)")
        print(a.sort_values("mae_mean").to_string(index=False))
    pd.concat(rows, ignore_index=True).to_csv(out / "dl_earlylife.csv", index=False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
