"""Build the county-year tables used by every model.

Forecast setting: on 1 Jun, 1 Jul, 1 Aug and 1 Sep of year Y, forecast each county's final
corn grain yield for Y. Inputs: weather from 1 Apr of Y up to the day before the issue date,
and yields from years before Y (through a per-county trend). Nothing from later in the season
and no yield from year Y is used.

Outputs in data/processed/:
  counties.parquet  one row per county (FIPS, name, state, centroid, POWER cell)
  yields.parquet    county yields 1980-2025 plus the trend value for each year
  steps.parquet     quarter-month weather steps, 1 Apr to 31 Aug, per county-year
  features.parquet  one row per county-year-issue date with engineered features
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

STATE_FIPS = {"IA": "19", "IL": "17", "IN": "18", "NE": "31", "MN": "27", "OH": "39", "SD": "46",
              "WI": "55", "MO": "29", "KS": "20", "ND": "38", "MI": "26"}
FIPS_STATE = {v: k for k, v in STATE_FIPS.items()}
ISSUES = {"jun": 6, "jul": 7, "aug": 8, "sep": 9}  # issue on the 1st of this month
SEASON_MONTHS = [4, 5, 6, 7, 8]                    # weather window: 1 Apr to 31 Aug
SPLITS = {"train": (2000, 2017), "val": (2018, 2020), "test": (2021, 2025)}
MIN_HISTORY = 10                                   # past yields needed to fit a trend


# counties
def county_table() -> pd.DataFrame:
    import shapefile
    from shapely.geometry import shape

    sf = shapefile.Reader(str(RAW / "census" / "cb_2023_us_county_20m.shp"))
    rows = []
    for sr in sf.iterShapeRecords():
        rec = sr.record.as_dict()
        if rec["STATEFP"] not in FIPS_STATE:
            continue
        g = shape(sr.shape.__geo_interface__)
        c = g.centroid
        rows.append({"fips": rec["GEOID"], "name": rec["NAME"], "state_alpha": FIPS_STATE[rec["STATEFP"]],
                     "lat": c.y, "lon": c.x})
    c = pd.DataFrame(rows)
    # POWER meteorology grid: 0.5 deg latitude x 0.625 deg longitude
    c["cell_lat"] = (np.round(c.lat / 0.5) * 0.5).round(2)
    c["cell_lon"] = (np.round(c.lon / 0.625) * 0.625).round(3)
    return c.sort_values("fips").reset_index(drop=True)


# yields and trend
def load_yields() -> pd.DataFrame:
    rows = []
    for f in sorted((RAW / "nass").glob("*.json")):
        for r in json.loads(f.read_text()):
            if r["county_code"] in ("998", "999") or "OTHER" in r["county_name"]:
                continue
            v = r["Value"].replace(",", "").strip()
            if not v.replace(".", "").isdigit():  # "(D)" and similar = suppressed
                continue
            rows.append({"fips": r["state_fips_code"] + r["county_code"], "year": int(r["year"]),
                         "yield": float(v)})
    y = pd.DataFrame(rows).drop_duplicates(["fips", "year"])
    y = y[y["yield"] > 0]  # a few zero entries in small counties, not real harvests
    return y.sort_values(["fips", "year"]).reset_index(drop=True)


def theil_sen(x, y):
    i, j = np.triu_indices(len(x), 1)
    slope = np.median((y[j] - y[i]) / (x[j] - x[i]))
    return slope, np.median(y - slope * x)


def add_trend(y: pd.DataFrame) -> pd.DataFrame:
    """Trend value for year Y from a Theil-Sen line through the county's yields before Y."""
    out = []
    for fips, g in y.groupby("fips"):
        yrs, vals = g.year.to_numpy(float), g["yield"].to_numpy(float)
        tr, mean, sd = [], [], []
        for k, yr in enumerate(yrs):
            past = yrs < yr
            if past.sum() < MIN_HISTORY:
                tr.append(np.nan); mean.append(np.nan); sd.append(np.nan)
                continue
            b, a = theil_sen(yrs[past], vals[past])
            res = vals[past] - (a + b * yrs[past])
            tr.append(a + b * yr)
            mean.append(vals[past][-10:].mean())
            sd.append(res.std())
        out.append(g.assign(trend=tr, hist_mean10=mean, hist_resid_sd=sd))
    y = pd.concat(out)
    y.loc[y.trend < 20, "trend"] = np.nan  # degenerate fits in a few marginal counties
    y["anom"] = y["yield"] - y["trend"]
    # last year's departure from its own trend (known before the season starts)
    y = y.sort_values(["fips", "year"])
    prev = y.groupby("fips")[["year", "anom"]].shift(1)
    y["prev_anom"] = np.where(prev.year == y.year - 1, prev.anom, np.nan)
    return y.reset_index(drop=True)


# weather
def load_cell(la, lo) -> pd.DataFrame:
    js = json.loads((RAW / "power" / f"{la:.2f}_{lo:.3f}.json").read_text())
    w = pd.DataFrame(js)
    w.index = pd.to_datetime(w.index, format="%Y%m%d")
    return w.replace(-999.0, np.nan).rename(columns={
        "T2M_MAX": "tmax", "T2M_MIN": "tmin", "PRECTOTCORR": "prcp", "ALLSKY_SFC_SW_DWN": "rad", "RH2M": "rh"})


def es(t):
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))  # kPa


def daily_vars(w: pd.DataFrame) -> pd.DataFrame:
    w = w[w.index.month.isin(SEASON_MONTHS)].copy()
    w = w.ffill(limit=3)  # carry forward only, so no later day leaks in (no gaps in practice)
    tmax, tmin = w.tmax, w.tmin
    # growing degree days, base 10 C, both temperatures capped at 30 C (corn convention)
    w["gdd"] = ((tmax.clip(10, 30) + tmin.clip(10, 30)) / 2 - 10).clip(lower=0)
    # killing degree days: heat above 30 C, from daily maximum
    w["kdd"] = (tmax - 30).clip(lower=0)
    # vapour pressure deficit at the daily maximum, kPa
    ea = es((tmax + tmin) / 2) * w.rh / 100
    w["vpd"] = (es(tmax) - ea).clip(lower=0)
    w["hot"] = (tmax >= 32).astype(float)
    return w


def quarter_month_steps(w: pd.DataFrame) -> pd.DataFrame:
    """Four steps per month (days 1-7, 8-14, 15-21, 22-end), so issue dates fall on step boundaries."""
    q = np.minimum((w.index.day - 1) // 7, 3)
    key = pd.DataFrame({"year": w.index.year, "month": w.index.month, "q": q}, index=w.index)
    agg = w.groupby([key.year, key.month, key.q]).agg(
        tmax=("tmax", "mean"), tmin=("tmin", "mean"), prcp=("prcp", "sum"), rad=("rad", "mean"),
        rh=("rh", "mean"), gdd=("gdd", "sum"), kdd=("kdd", "sum"), vpd=("vpd", "mean"))
    agg = agg.reset_index()
    agg["step"] = (agg.month - SEASON_MONTHS[0]) * 4 + agg.q
    return agg


MONTH_NAMES = dict(zip(SEASON_MONTHS, ["apr", "may", "jun", "jul", "aug"]))


def season_features(d: pd.DataFrame, issue_month: int) -> pd.DataFrame:
    """Engineered features per year from one cell's daily weather, cut at the issue date."""
    d = d[d.index.month < issue_month]
    yr = d.index.year
    g = d.groupby(yr)
    f = pd.DataFrame({
        "gdd_cum": g.gdd.sum(), "kdd_cum": g.kdd.sum(), "prcp_cum": g.prcp.sum(),
        "rad_mean": g.rad.mean(), "vpd_mean": g.vpd.mean(), "hot_days": g.hot.sum(),
        # driest run of 30 days so far
        "prcp_min30": g.prcp.apply(lambda s: s.rolling(30).sum().min()),
    })
    # monthly blocks; months not yet finished stay missing
    mon = d.groupby([yr, d.index.month]).agg(gdd=("gdd", "sum"), kdd=("kdd", "sum"), prcp=("prcp", "sum"),
                                              vpd=("vpd", "mean"), tmax=("tmax", "mean")).unstack()
    for m, name in MONTH_NAMES.items():
        for v in ["gdd", "kdd", "prcp", "vpd", "tmax"]:
            f[f"{v}_{name}"] = mon[(v, m)] if m < issue_month else np.nan
    # silking window, roughly 10 Jul to 10 Aug, only once it has fully passed
    if issue_month >= 9:
        doy = d.index.day_of_year - np.where(d.index.is_leap_year, 1, 0)
        s = d[(doy >= 191) & (doy <= 222)]
        gs = s.groupby(s.index.year)
        f["kdd_silk"], f["prcp_silk"], f["vpd_silk"] = gs.kdd.sum(), gs.prcp.sum(), gs.vpd.mean()
    else:
        f["kdd_silk"] = f["prcp_silk"] = f["vpd_silk"] = np.nan
    f.index.name = "year"
    return f.reset_index()


def split_of(year):
    for s, (a, b) in SPLITS.items():
        if a <= year <= b:
            return s
    return None


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    counties = county_table()
    y = add_trend(load_yields())
    y = y[y.fips.isin(counties.fips)]
    y.to_parquet(OUT / "yields.parquet")

    target = y[(y.year >= SPLITS["train"][0]) & y.trend.notna()].copy()
    target["split"] = target.year.map(split_of)
    target = target[target.split.notna()]
    used = counties[counties.fips.isin(target.fips)].copy()

    feats, steps = [], []
    cells = used.groupby(["cell_lat", "cell_lon"]).fips.apply(list)
    for (la, lo), fips_list in cells.items():
        f = RAW / "power" / f"{la:.2f}_{lo:.3f}.json"
        if not f.exists():
            print("missing weather cell", la, lo)
            continue
        d = daily_vars(load_cell(la, lo))
        st = quarter_month_steps(d)
        sf = pd.concat([season_features(d, m).assign(issue=issue, issue_month=m) for issue, m in ISSUES.items()])
        for fips in fips_list:
            yrs = target.year[target.fips == fips]
            steps.append(st[st.year.isin(yrs)].assign(fips=fips))
            feats.append(sf[sf.year.isin(yrs)].assign(fips=fips))
    F = pd.concat(feats).merge(
        target[["fips", "year", "yield", "trend", "anom", "hist_mean10", "hist_resid_sd", "prev_anom", "split"]],
        on=["fips", "year"]).merge(used[["fips", "state_alpha", "lat", "lon"]], on="fips")
    F.to_parquet(OUT / "features.parquet")
    pd.concat(steps).to_parquet(OUT / "steps.parquet")
    used.to_parquet(OUT / "counties.parquet")

    one = F[F.issue == "sep"]
    print("county-years", len(one), "counties", one.fips.nunique(), "years", one.year.min(), "-", one.year.max())
    print(one.groupby("split").agg(rows=("yield", "size"), counties=("fips", "nunique"), mean=("yield", "mean")).round(1))
    print(one.groupby("state_alpha").fips.nunique().to_dict())
