"""Score validation and test years, write metrics, README figures and the dashboard data file."""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PatchCollection  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
WEB = ROOT / "web"
DATA = ROOT / "data" / "processed"
ISSUES = ["jun", "jul", "aug", "sep"]
ISSUE_LABEL = {"jun": "1 Jun", "jul": "1 Jul", "aug": "1 Aug", "sep": "1 Sep"}
MODELS = ["trend", "xgb", "nn", "blend"]
LEARNED = ["xgb", "nn", "blend"]
LABEL = {"trend": "County trend", "xgb": "XGBoost", "nn": "GRU", "blend": "XGBoost + GRU average"}
STATE_NAME = {"IA": "Iowa", "IL": "Illinois", "IN": "Indiana", "NE": "Nebraska", "MN": "Minnesota",
              "OH": "Ohio", "SD": "South Dakota", "WI": "Wisconsin", "MO": "Missouri", "KS": "Kansas",
              "ND": "North Dakota", "MI": "Michigan"}

INK, MUTED, GRID = "#17232D", "#6B7780", "#E3E7E6"
COL = {"actual": INK, "trend": "#98A2A7", "xgb": "#2A78D6", "nn": "#EB6834", "blend": "#1BAF7A"}


def scores(d, m):
    y, p, t = d["yield"].to_numpy(), d[m].to_numpy(), d["trend"].to_numpy()
    e = p - y
    a = y - t
    return {
        "rmse": round(float(np.sqrt(np.mean(e ** 2))), 2),
        "mae": round(float(np.mean(np.abs(e))), 2),
        "rrmse": round(float(np.sqrt(np.mean(e ** 2)) / y.mean() * 100), 2),
        "mape": round(float(np.mean(np.abs(e) / y) * 100), 2),
        "bias": round(float(e.mean()), 2),
        # R2 of the yield anomaly (departure from trend); the trend itself scores <= 0
        "r2_anom": round(float(1 - np.sum(e ** 2) / np.sum((a - a.mean()) ** 2)), 3),
        "n": int(len(d)),
    }


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    FIG.mkdir(exist_ok=True)
    p = pd.read_parquet(RES / "predictions.parquet")
    p["blend"] = (p["xgb"] + p["nn"]) / 2
    seed_cols = sorted(c for c in p.columns if c.startswith("nn_s"))
    info = json.load(open(RES / "training_info.json"))
    counties = pd.read_parquet(DATA / "counties.parquet").set_index("fips")

    M = {"val": {}, "test": {}}
    for split in ("val", "test"):
        d = p[p.split == split]
        for issue in ISSUES + ["all"]:
            di = d if issue == "all" else d[d.issue == issue]
            M[split][issue] = {m: scores(di, m) for m in MODELS}
    # headline model: lowest validation RMSE over all issue dates
    best = min(LEARNED, key=lambda m: M["val"]["all"][m]["rmse"])

    test = p[p.split == "test"]
    seeds = {}
    for issue in ISSUES + ["all"]:
        di = test if issue == "all" else test[test.issue == issue]
        r = [scores(di.assign(s=di[c]), "s")["rmse"] for c in seed_cols]
        seeds[issue] = {"mean": round(float(np.mean(r)), 2), "sd": round(float(np.std(r)), 2), "n": len(r)}
    by_year = {int(yr): {issue: {m: scores(g[g.issue == issue], m)["rmse"] for m in MODELS} for issue in ISSUES}
               for yr, g in test.groupby("year")}
    by_state = {st: {m: scores(g[g.issue == "aug"], m)["rmse"] for m in MODELS}
                for st, g in test.groupby("state_alpha")}
    years = sorted(test.year.unique())
    worst = max(years, key=lambda yr: by_year[int(yr)]["aug"]["trend"])
    metrics = {"val": M["val"], "test": M["test"], "nn_seeds": seeds, "best": best,
               "test_by_year": by_year, "test_by_state_aug": by_state, "worst_year": int(worst),
               "years": {s: [int(p[p.split == s].year.min()), int(p[p.split == s].year.max())]
                         for s in ("train", "val", "test")},
               "rows": {s: int((p[(p.split == s) & (p.issue == "sep")]).shape[0]) for s in ("train", "val", "test")},
               "training": info}
    json.dump(metrics, open(RES / "metrics.json", "w"), indent=2)

    # dashboard data
    yields = pd.read_parquet(DATA / "yields.parquet")
    hist_years = list(range(2000, years[-1] + 1))
    pred_years = list(range(metrics["years"]["val"][0], years[-1] + 1))
    fips = sorted(p.fips.unique())
    act = yields.pivot(index="fips", columns="year", values="yield").reindex(index=fips, columns=hist_years)
    trd = yields.pivot(index="fips", columns="year", values="trend").reindex(index=fips, columns=hist_years)
    r1 = lambda v: None if pd.isna(v) else round(float(v), 1)  # noqa: E731
    dash = {
        "counties": {f: [counties.loc[f, "name"], counties.loc[f, "state_alpha"]] for f in fips},
        "hist_years": hist_years, "pred_years": pred_years, "test_years": [int(y) for y in years],
        "actual": {f: [r1(v) for v in act.loc[f]] for f in fips},
        "trend": {f: [r1(v) for v in trd.loc[f]] for f in fips},
        "pred": {}, "labels": LABEL, "issues": ISSUE_LABEL, "states": STATE_NAME,
        "metrics": {"test": M["test"], "val": M["val"]}, "seeds": seeds, "best": best,
        "by_year": by_year, "worst_year": int(worst), "periods": metrics["years"], "rows": metrics["rows"],
    }
    pv = p[p.year.isin(pred_years)]
    for m in MODELS:
        dash["pred"][m] = {}
        for issue in ISSUES:
            t = pv[pv.issue == issue].pivot(index="fips", columns="year", values=m).reindex(index=fips, columns=pred_years)
            dash["pred"][m][issue] = {f: [r1(v) for v in t.loc[f]] for f in fips}
    (WEB / "data.js").write_text("window.CORN = " + json.dumps(dash, separators=(",", ":")) + ";\n")

    # README figures
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    x = np.arange(len(ISSUES))

    # 1. error by issue date
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for m in MODELS:
        v = [M["test"][i][m]["rmse"] for i in ISSUES]
        ax.plot(x, v, color=COL[m], lw=2, marker="o", ms=5, ls="--" if m == "trend" else "-", label=LABEL[m])
    lo = [seeds[i]["mean"] - seeds[i]["sd"] for i in ISSUES]
    hi = [seeds[i]["mean"] + seeds[i]["sd"] for i in ISSUES]
    ax.fill_between(x, lo, hi, color=COL["nn"], alpha=0.15, lw=0, label="GRU seed spread (± 1 SD)")
    ax.set_xticks(x, [f"Issued {ISSUE_LABEL[i]}" for i in ISSUES])
    ax.set_ylabel("RMSE (bu/acre)", color=MUTED)
    style(ax)
    ax.legend(frameon=False, ncol=3, fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.12))
    ax.set_title(f"Test-year error by issue date ({years[0]}-{years[-1]}, {M['test']['sep']['trend']['n']:,} county-years)",
                 fontsize=11, color=INK, loc="left")
    fig.savefig(FIG / "error_by_issue.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2. error by test year, 1 Aug forecasts
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    xs = np.arange(len(years)); w = 0.2
    for k, m in enumerate(MODELS):
        ax.bar(xs + (k - 1.5) * w, [by_year[int(yr)]["aug"][m] for yr in years], w * 0.9, color=COL[m], label=LABEL[m])
    ax.set_xticks(xs, [str(y) for y in years])
    ax.set_ylabel("RMSE (bu/acre)", color=MUTED)
    style(ax)
    ax.legend(frameon=False, ncol=4, fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.1))
    ax.set_title("Error by test year, forecasts issued 1 Aug", fontsize=11, color=INK, loc="left")
    fig.savefig(FIG / "error_by_year.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 3. county map: forecast minus actual in the worst test year, headline model, 1 Aug
    geo = json.load(open(WEB / "counties.geojson"))
    d = test[(test.year == worst) & (test.issue == "aug")].set_index("fips")
    err = (d[best] - d["yield"]).to_dict()
    lim = float(np.nanpercentile(np.abs(list(err.values())), 95))
    cmap, norm = matplotlib.colormaps["RdBu"], TwoSlopeNorm(0, -lim, lim)
    fig, ax = plt.subplots(figsize=(8, 5.4))
    patches, cols = [], []
    for f in geo["features"]:
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        v = err.get(f["properties"]["name"])
        for poly in polys:
            patches.append(Polygon(poly[0], closed=True))
            cols.append("#C9CCC8" if v is None else cmap(norm(-v)))  # red = forecast too high
    ax.add_collection(PatchCollection(patches, facecolor=cols, edgecolor="white", lw=0.25))
    for line in json.load(open(WEB / "states.json")):
        a = np.array(line)
        ax.plot(a[:, 0], a[:, 1], color="#5E6A72", lw=0.6)
    ax.autoscale_view(); ax.set_aspect(1.3); ax.axis("off")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim))
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.035, pad=0.02, aspect=30, shrink=0.6)
    cb.set_label("Actual minus forecast (bu/acre). Red: forecast too high", color=MUTED, fontsize=9)
    cb.outline.set_visible(False); cb.ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_title(f"County errors, {LABEL[best]}, issued 1 Aug {worst}\n(grey: no published yield)",
                 fontsize=11, color=INK, loc="left")
    fig.savefig(FIG / "map_error.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # README results table
    rows = ["| Issue date | County trend | XGBoost | GRU | Average | GRU seed spread |",
            "|---|---:|---:|---:|---:|---:|"]
    for issue in ISSUES + ["all"]:
        v = [M["test"][issue][m]["rmse"] for m in MODELS]
        cells = [f"**{x:.1f}**" if x == min(v) else f"{x:.1f}" for x in v]
        name = ISSUE_LABEL.get(issue, "All four")
        rows.append(f"| {name} | " + " | ".join(cells) + f" | ± {seeds[issue]['sd']:.2f} |")
    rows2 = ["| Metric, all issue dates | County trend | XGBoost | GRU | Average |", "|---|---:|---:|---:|---:|"]
    for k, lab, fmt in [("rrmse", "Relative RMSE (%)", "{:.1f}"), ("mape", "MAPE (%)", "{:.1f}"),
                        ("r2_anom", "R² of yield anomaly", "{:.2f}"), ("bias", "Bias (bu/acre)", "{:+.1f}")]:
        rows2.append(f"| {lab} | " + " | ".join(fmt.format(M["test"]["all"][m][k] + 0.0).replace("-0.00", "0.00")
                                                 for m in MODELS) + " |")
    A = M["test"]
    gain = (1 - A["all"][best]["rmse"] / A["all"]["trend"]["rmse"]) * 100
    wy = by_year[int(worst)]["aug"]
    val_order = sorted(LEARNED, key=lambda m: M["val"]["all"][m]["rmse"])
    test_best = min(LEARNED, key=lambda m: A["all"][m]["rmse"])
    text = (f"RMSE in bu/acre over {metrics['rows']['test']:,} county-years per issue date ({years[0]} to {years[-1]}), "
            "lower is better. Bold marks the best model in each row. Seed spread is the standard deviation of "
            f"single-run GRU RMSE over {seeds['all']['n']} seeds.\n\n" + "\n".join(rows) + "\n\n" + "\n".join(rows2) + "\n\n"
            f"Validation RMSE ({metrics['years']['val'][0]} to {metrics['years']['val'][1]}, all issue dates): "
            + ", ".join(f"{LABEL[m]} {M['val']['all'][m]['rmse']:.1f}" for m in val_order)
            + f", county trend {M['val']['all']['trend']['rmse']:.1f}. "
            f"{LABEL[best]} had the lowest validation error and is the headline model. "
            f"On the test years it cuts the trend error by {gain:.0f}% overall, from "
            f"{A['jun'][best]['rmse']:.1f} bu/acre on 1 Jun to {A['sep'][best]['rmse']:.1f} on 1 Sep.")
    no_gain = [ISSUE_LABEL[i] for i in ISSUES if A[i][best]["rmse"] >= A[i]["trend"]["rmse"] - 0.05]
    if no_gain:
        text += (f" On {' and '.join(no_gain)} it is no better than the trend: little of the season's weather "
                 "has happened by then, so most of the gain comes from July and August.")
    hard = sorted(by_state, key=lambda st: -by_state[st][best])[:3]
    text += (" By state, 1 Aug errors are largest in " + ", ".join(STATE_NAME[st] for st in hard[:-1])
             + f" and {STATE_NAME[hard[-1]]} (" + ", ".join(f"{by_state[st][best]:.1f}" for st in hard)
             + f" bu/acre) and smallest in {STATE_NAME[min(by_state, key=lambda st: by_state[st][best])]}"
             f" ({min(v[best] for v in by_state.values()):.1f}).")
    if test_best != best:
        text += f" On the test years {LABEL[test_best]} scored slightly better; the choice was made on validation and is kept."
    text += (f" The hardest test year for the trend was {worst} "
             f"(1 Aug RMSE: trend {wy['trend']:.1f}, {LABEL[best]} {wy[best]:.1f}).")
    readme = (ROOT / "README.md").read_text()
    start, end = "<!--RESULTS-->", "<!--/RESULTS-->"
    readme = readme[:readme.index(start)] + start + "\n" + text + "\n" + end + readme[readme.index(end) + len(end):]
    (ROOT / "README.md").write_text(readme)

    print(text)
    print("by year", json.dumps(by_year))
    print("by state aug", json.dumps(by_state))


if __name__ == "__main__":
    main()
