"""Train the yield models and write predictions for every county-year and issue date.

  trend : county trend line fitted on earlier years (in prepare.py)
  xgb   : gradient-boosted trees on engineered features, one model per issue date
  nn    : GRU over quarter-month weather steps, one network for all issue dates
  merge : join everything into results/predictions.parquet

Both learned models predict the departure from the county trend. Training uses 2000-2017,
early stopping and settings use 2018-2020, and 2021-2025 is only scored in evaluate.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# XGBoost and PyTorch ship separate OpenMP runtimes that crash or hang together on macOS,
# so each model family runs in its own process.
MODE = sys.argv[1] if len(sys.argv) > 1 else "xgb"
if MODE == "xgb":
    import xgboost as xgb
elif MODE == "nn":
    import torch
    import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "results"
ISSUES = ["jun", "jul", "aug", "sep"]
STATES = ["IA", "IL", "IN", "NE", "MN", "OH", "SD", "WI", "MO", "KS", "ND", "MI"]

STATIC = ["trend", "hist_mean10", "hist_resid_sd", "prev_anom", "lat", "lon"]
WEATHER = ["gdd_cum", "kdd_cum", "prcp_cum", "rad_mean", "vpd_mean", "hot_days", "prcp_min30",
           "kdd_silk", "prcp_silk", "vpd_silk"] + [
    f"{v}_{m}" for m in ["apr", "may", "jun", "jul", "aug"] for v in ["gdd", "kdd", "prcp", "vpd", "tmax"]]
XGB_FEATURES = STATIC + ["state_code"] + WEATHER
XGB_GRID = [
    {"max_depth": 4, "learning_rate": 0.03, "min_child_weight": 10},
    {"max_depth": 6, "learning_rate": 0.03, "min_child_weight": 20},
    {"max_depth": 3, "learning_rate": 0.05, "min_child_weight": 5},
]


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


# XGBoost
def run_xgb(df):
    df = df.assign(state_code=df.state_alpha.map({s: i for i, s in enumerate(STATES)}))
    preds, info = [], {}
    for issue in ISSUES:
        d = df[df.issue == issue]
        tr, va = d[d.split == "train"], d[d.split == "val"]
        best = None
        for params in XGB_GRID:
            m = xgb.XGBRegressor(n_estimators=3000, subsample=0.8, colsample_bytree=0.7,
                                 early_stopping_rounds=150, random_state=0, n_jobs=8, **params)
            m.fit(tr[XGB_FEATURES], tr.anom, eval_set=[(va[XGB_FEATURES], va.anom)], verbose=False)
            score = rmse(va.anom, m.predict(va[XGB_FEATURES]))
            if best is None or score < best[0]:
                best = (score, params, m)
        score, params, m = best
        imp = pd.Series(m.feature_importances_, index=XGB_FEATURES).sort_values(ascending=False)
        info[issue] = {**params, "val_rmse": round(score, 2), "trees": int(m.best_iteration) + 1,
                       "top_features": imp.head(8).round(3).to_dict()}
        p = d[["fips", "year", "issue"]].copy()
        p["xgb"] = d.trend.to_numpy() + m.predict(d[XGB_FEATURES])
        preds.append(p)
        print("xgb", issue, round(score, 2), params, flush=True)
    return pd.concat(preds), info


# GRU
STEP_VARS = ["tmax", "tmin", "prcp", "rad", "rh", "gdd", "kdd", "vpd"]
N_STEPS = 20                                 # 1 Apr to 31 Aug, four steps per month
ISSUE_STEP = {"jun": 7, "jul": 11, "aug": 15, "sep": 19}  # last step before each issue date
NN_STATIC = ["trend", "hist_resid_sd", "prev_anom", "prev_missing", "lat", "lon"]
SCALE = 20.0                                 # anomalies are trained in units of 20 bu/acre
# compared with seed 0 on the validation years; the best one is then trained with every seed
NN_GRID = [
    {"hidden": 64, "dropout": 0.2, "lr": 1e-3, "weight_decay": 1e-3, "county_drop": 0.1},
    {"hidden": 64, "dropout": 0.3, "lr": 3e-4, "weight_decay": 1e-2, "county_drop": 0.3},
    {"hidden": 32, "dropout": 0.3, "lr": 1e-3, "weight_decay": 1e-2, "county_drop": 0.3},
]


def build_tensors(df, steps):
    base = df[df.issue == "sep"].copy()
    base["prev_missing"] = base.prev_anom.isna().astype(float)
    base["prev_anom"] = base.prev_anom.fillna(0.0)
    tr = base[base.split == "train"]
    mu, sd = tr[NN_STATIC].mean(), tr[NN_STATIC].std().replace(0, 1)
    mu["prev_missing"], sd["prev_missing"] = 0.0, 1.0
    st = steps.set_index(["fips", "year", "step"])[STEP_VARS]
    smu = steps[steps.year <= 2017][STEP_VARS].mean()
    ssd = steps[steps.year <= 2017][STEP_VARS].std()
    idx = pd.MultiIndex.from_product([base.fips.unique(), sorted(base.year.unique()), range(N_STEPS)],
                                     names=["fips", "year", "step"])
    st = ((st.reindex(idx) - smu) / ssd).fillna(0.0)
    cube = st.to_numpy().reshape(base.fips.nunique(), base.year.nunique(), N_STEPS, len(STEP_VARS))
    fpos = {f: i for i, f in enumerate(base.fips.unique())}
    ypos = {y: i for i, y in enumerate(sorted(base.year.unique()))}
    seq = cube[base.fips.map(fpos).to_numpy(), base.year.map(ypos).to_numpy()]
    # counties are indexed from 1; 0 is kept for counties never seen in training
    train_fips = sorted(tr.fips.unique())
    cid = base.fips.map({f: i + 1 for i, f in enumerate(train_fips)}).fillna(0).astype(int)
    sid = base.state_alpha.map({s: i for i, s in enumerate(STATES)})
    # target: anomaly at each issue date is the same number, the final-yield anomaly
    sets = {}
    for s in ("train", "val", "test"):
        m = (base.split == s).to_numpy()
        sets[s] = {
            "seq": torch.tensor(seq[m], dtype=torch.float32),
            "static": torch.tensor(((base[NN_STATIC] - mu) / sd).to_numpy()[m], dtype=torch.float32),
            "cid": torch.tensor(cid.to_numpy()[m]), "sid": torch.tensor(sid.to_numpy()[m]),
            "y": torch.tensor(base.anom.to_numpy()[m] / SCALE, dtype=torch.float32),
            "keys": base.loc[m, ["fips", "year", "trend"]].reset_index(drop=True),
        }
    return sets, len(train_fips) + 1


if MODE == "nn":
    class YieldGRU(nn.Module):
        def __init__(self, n_in, n_static, n_county, n_state, hidden=64, dropout=0.2):
            super().__init__()
            self.county = nn.Embedding(n_county, 8)
            self.state = nn.Embedding(n_state, 4)
            n_ctx = n_static + 8 + 4
            self.inp = nn.Linear(n_in + n_ctx, hidden)
            self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, dropout=dropout)
            self.head = nn.Sequential(nn.Linear(hidden + n_ctx, hidden), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(hidden, 1))

        def forward(self, seq, static, cid, sid):
            ctx = torch.cat([static, self.county(cid), self.state(sid)], -1)
            ctx_t = ctx[:, None].expand(-1, seq.shape[1], -1)
            h, _ = self.gru(torch.relu(self.inp(torch.cat([seq, ctx_t], -1))))
            steps = list(ISSUE_STEP.values())
            h = h[:, steps]  # causal: the output at step k has only seen weather up to k
            return self.head(torch.cat([h, ctx[:, None].expand(-1, len(steps), -1)], -1)).squeeze(-1)

    def batches(S, idx, bs):
        for b in range(0, len(idx), bs):
            i = idx[b:b + bs]
            yield S["seq"][i], S["static"][i], S["cid"][i], S["sid"][i], S["y"][i]

    @torch.no_grad()
    def predict(m, S):
        m.eval()
        return torch.cat([m(a, b, c, d) for a, b, c, d, _ in batches(S, torch.arange(len(S["y"])), 1024)]).numpy()

    def train_nn(sets, n_county, seed, cfg, epochs=150, patience=15):
        torch.manual_seed(seed); np.random.seed(seed)
        tr, va = sets["train"], sets["val"]
        m = YieldGRU(len(STEP_VARS), len(NN_STATIC), n_county, len(STATES), cfg["hidden"], cfg["dropout"])
        opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=6)
        best, best_state, wait = np.inf, None, 0
        for ep in range(epochs):
            m.train()
            for seq, st, cid, sid, y in batches(tr, torch.randperm(len(tr["y"])), 256):
                # county dropout: sometimes hide the county so the network also learns from state and weather
                cid = torch.where(torch.rand(len(cid)) < cfg["county_drop"], torch.zeros_like(cid), cid)
                loss = nn.functional.mse_loss(m(seq, st, cid, sid), y[:, None].expand(-1, 4))
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            v = predict(m, va)
            vl = float(np.sqrt(np.mean((v - va["y"].numpy()[:, None]) ** 2)) * SCALE)
            sched.step(vl)
            if vl < best - 1e-3:
                best, wait = vl, 0
                best_state = {k: x.detach().clone() for k, x in m.state_dict().items()}
            else:
                wait += 1
                if wait >= patience:
                    break
        m.load_state_dict(best_state)
        return m, best, ep + 1


def run_nn(df, seeds):
    torch.set_num_threads(4)
    steps = pd.read_parquet(DATA / "steps.parquet")
    sets, n_county = build_tensors(df, steps)
    print("nn samples", {s: len(sets[s]["y"]) for s in sets}, flush=True)
    grid = []
    for k, cfg in enumerate(NN_GRID):
        m, vl, ep = train_nn(sets, n_county, seeds[0], cfg)
        grid.append((vl, k, m, ep))
        print("nn config", k, cfg, "val rmse", round(vl, 2), "epochs", ep, flush=True)
    _, best_k, m0, ep0 = min(grid, key=lambda g: g[0])
    cfg = NN_GRID[best_k]
    per_seed, info = [], [{"grid": [{**NN_GRID[k], "val_rmse": round(v, 2)} for v, k, _, _ in grid], "chosen": cfg}]
    for seed in seeds:
        if seed == seeds[0]:
            m, vl, ep = m0, grid[best_k][0], ep0
        else:
            m, vl, ep = train_nn(sets, n_county, seed, cfg)
        frames = []
        for s in ("train", "val", "test"):
            z = predict(m, sets[s]) * SCALE
            k = sets[s]["keys"]
            for j, issue in enumerate(ISSUES):
                frames.append(pd.DataFrame({"fips": k.fips, "year": k.year, "issue": issue,
                                            f"nn_s{seed}": k.trend + z[:, j]}))
        per_seed.append(pd.concat(frames).set_index(["fips", "year", "issue"]))
        info.append({"seed": seed, "val_rmse_mean_over_issues": round(vl, 2), "epochs": ep})
        print("nn seed", seed, round(vl, 2), ep, flush=True)
    stack = pd.concat(per_seed, axis=1)
    stack["nn"] = stack.mean(axis=1)
    return stack.reset_index(), info


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    df = pd.read_parquet(DATA / "features.parquet")
    if MODE == "xgb":
        xp, xinfo = run_xgb(df)
        xp.to_parquet(OUT / "pred_xgb.parquet")
        json.dump(xinfo, open(OUT / "info_xgb.json", "w"), indent=2)
    elif MODE == "nn":
        seeds = list(range(int(sys.argv[2]) if len(sys.argv) > 2 else 5))
        npred, ninfo = run_nn(df, seeds)
        npred.to_parquet(OUT / "pred_nn.parquet")
        json.dump(ninfo, open(OUT / "info_nn.json", "w"), indent=2)
    else:  # merge
        base = df[["fips", "year", "issue", "split", "state_alpha", "yield", "trend"]]
        xp = pd.read_parquet(OUT / "pred_xgb.parquet")
        npred = pd.read_parquet(OUT / "pred_nn.parquet")
        res = base.merge(xp, on=["fips", "year", "issue"]).merge(npred, on=["fips", "year", "issue"])
        res.to_parquet(OUT / "predictions.parquet")
        info = {"xgb": json.load(open(OUT / "info_xgb.json")), "nn": json.load(open(OUT / "info_nn.json"))}
        json.dump(info, open(OUT / "training_info.json", "w"), indent=2)
        print("saved", len(res))
