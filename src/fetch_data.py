"""Download county corn yields (NASS), county boundaries (Census) and daily weather (NASA POWER).

  python src/fetch_data.py nass      # yields, one call per state
  python src/fetch_data.py counties  # boundary file
  python src/fetch_data.py power     # weather, one call per POWER grid cell (needs counties)
  python src/fetch_data.py           # all three

Raw responses are cached under data/raw/, so reruns only fetch what is missing.
"""
import io
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
STATES = ["IA", "IL", "IN", "NE", "MN", "OH", "SD", "WI", "MO", "KS", "ND", "MI"]
FIRST_YEAR, LAST_YEAR = 2000, 2025
YIELD_FIRST_YEAR = 1980  # earlier yields only feed the trend
HEADERS = {"User-Agent": "us-corn-yield portfolio project (research use)"}

COUNTY_URL = "https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_county_20m.zip"
POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
POWER_PARAMS = "T2M_MAX,T2M_MIN,PRECTOTCORR,ALLSKY_SFC_SW_DWN,RH2M"


def get(url, params=None, timeout=300, tries=6):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r
        except Exception as e:  # noqa: BLE001
            wait = min(10 * 2 ** k, 300)
            print(f"  retry {k + 1}/{tries} in {wait}s: {str(e)[:120]}", file=sys.stderr, flush=True)
            time.sleep(wait)
    raise RuntimeError(f"giving up on {url}")


def fetch_nass():
    load_dotenv(ROOT / ".env")
    key = os.environ["NASS_API_KEY"]
    out = RAW / "nass"
    out.mkdir(parents=True, exist_ok=True)
    for st in STATES:
        f = out / f"{st}.json"
        if f.exists():
            continue
        params = {
            "key": key, "source_desc": "SURVEY", "commodity_desc": "CORN", "statisticcat_desc": "YIELD",
            "agg_level_desc": "COUNTY", "unit_desc": "BU / ACRE",
            "prodn_practice_desc": "ALL PRODUCTION PRACTICES", "util_practice_desc": "GRAIN",
            "state_alpha": st, "year__GE": YIELD_FIRST_YEAR, "format": "JSON",
        }
        r = get("https://quickstats.nass.usda.gov/api/api_GET/", params=params, timeout=180)
        rows = r.json()["data"]
        f.write_text(json.dumps(rows))
        print("nass", st, len(rows), flush=True)
        time.sleep(2)


def fetch_counties():
    out = RAW / "census"
    if (out / "cb_2023_us_county_20m.shp").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    r = get(COUNTY_URL)
    zipfile.ZipFile(io.BytesIO(r.content)).extractall(out)
    print("counties", sorted(p.name for p in out.iterdir()), flush=True)


def power_cells():
    """POWER meteorology is on a 0.5 x 0.625 degree grid, so nearby counties share a cell."""
    from prepare import county_table, load_yields  # local import: needs boundaries and yields
    c = county_table()
    y = load_yields()
    # only counties with a published yield since 2000
    n = y[y.year >= FIRST_YEAR].groupby("fips").size()
    c = c[c.state_alpha.isin(STATES) & c.fips.isin(n.index)]
    return sorted(set(zip(c.cell_lat, c.cell_lon)))


def fetch_power():
    out = RAW / "power"
    out.mkdir(parents=True, exist_ok=True)
    todo = [(la, lo) for la, lo in power_cells() if not (out / f"{la:.2f}_{lo:.3f}.json").exists()]
    print("power cells to fetch:", len(todo), flush=True)

    def one(cell):
        la, lo = cell
        params = {"parameters": POWER_PARAMS, "community": "AG", "latitude": la, "longitude": lo,
                  "start": f"{FIRST_YEAR}0101", "end": f"{LAST_YEAR}1231", "format": "JSON"}
        r = get(POWER_URL, params=params, timeout=600)
        js = r.json()
        (out / f"{la:.2f}_{lo:.3f}.json").write_text(json.dumps(js["properties"]["parameter"]))
        return cell

    done = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(one, c) for c in todo]
        for fu in as_completed(futs):
            try:
                fu.result()
            except Exception as e:  # noqa: BLE001
                print("failed", e, file=sys.stderr, flush=True)
            done += 1
            if done % 25 == 0 or done == len(todo):
                print(f"power {done}/{len(todo)}", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("nass", "all"):
        fetch_nass()
    if what in ("counties", "all"):
        fetch_counties()
    if what in ("power", "all"):
        fetch_power()
