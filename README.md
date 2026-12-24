# In-season corn yield forecasting for the US Corn Belt

County corn yield forecasts for about 1,000 counties in 12 Corn Belt states, issued on 1 June, 1 July, 1 August and 1 September. Built from public USDA NASS yields and NASA POWER weather.

Results page: https://ryminhsu.github.io/us-corn-yield/

![County errors](figures/map_error.png)

## Setup

A forecast for year Y may use weather from 1 April up to the issue date and county yields from earlier years. Nothing from later in the season, and no yield from year Y.

| Period | Years | Used for |
|---|---|---|
| Train | 2000 to 2017 | fitting |
| Validation | 2018 to 2020 | early stopping, model choice |
| Test | 2021 to 2025 | final scores |

## Results

<!--RESULTS-->
RMSE in bu/acre over 3,808 county-years per issue date (2021 to 2025), lower is better. Bold marks the best model in each row. Seed spread is the standard deviation of single-run GRU RMSE over 5 seeds.

| Issue date | County trend | XGBoost | GRU | Average | GRU seed spread |
|---|---:|---:|---:|---:|---:|
| 1 Jun | **20.3** | 21.2 | 20.5 | 20.4 | ± 0.24 |
| 1 Jul | 20.3 | 20.4 | 20.0 | **19.4** | ± 0.42 |
| 1 Aug | 20.3 | 17.9 | 17.5 | **17.1** | ± 0.38 |
| 1 Sep | 20.3 | 17.2 | 17.2 | **16.6** | ± 0.33 |
| All four | 20.3 | 19.2 | 18.9 | **18.4** | ± 0.31 |

| Metric, all issue dates | County trend | XGBoost | GRU | Average |
|---|---:|---:|---:|---:|
| Relative RMSE (%) | 11.8 | 11.2 | 11.0 | 10.8 |
| MAPE (%) | 11.1 | 10.1 | 10.1 | 9.8 |
| R² of yield anomaly | 0.00 | 0.10 | 0.14 | 0.17 |
| Bias (bu/acre) | -0.2 | -0.8 | -2.3 | -1.5 |

Validation RMSE (2018 to 2020, all issue dates): XGBoost + GRU average 16.3, GRU 16.7, XGBoost 16.8, county trend 18.4. XGBoost + GRU average had the lowest validation error and is the headline model. On the test years it cuts the trend error by 9% overall, from 20.4 bu/acre on 1 Jun to 16.6 on 1 Sep. On 1 Jun it is no better than the trend: little of the season's weather has happened by then, so most of the gain comes from July and August. By state, 1 Aug errors are largest in Kansas, South Dakota and Nebraska (23.6, 22.9, 22.2 bu/acre) and smallest in Illinois (11.3). The hardest test year for the trend was 2022 (1 Aug RMSE: trend 22.6, XGBoost + GRU average 19.0).
<!--/RESULTS-->

![Error by issue date](figures/error_by_issue.png)

## Models

All models predict the departure from the county trend, which is added back afterwards.

- **County trend**: Theil-Sen line through past yields. No weather. The reference.
- **XGBoost**: one model per issue date, with season-to-date heat, rain, radiation and dryness features plus yield history.
- **GRU**: one network for all counties, reading weather in quarter-month steps and giving a forecast at each issue date. Averaged over 5 seeds.
- **Average** of XGBoost and GRU.

## Limitations

- The rest of the season's weather is unknown, which is most of the error in June and July.
- One weather cell (about 50 km) per county, at the centroid.
- No planting dates, soil, irrigation or crop condition data.

## Run it

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
echo "NASS_API_KEY=your-key" > .env      # free key from quickstats.nass.usda.gov/api
.venv/bin/python src/fetch_data.py        # about an hour, ~560 MB
.venv/bin/python src/prepare.py
.venv/bin/python src/make_map.py
.venv/bin/python src/train.py xgb
.venv/bin/python src/train.py nn 5
.venv/bin/python src/train.py merge
.venv/bin/python src/evaluate.py
.venv/bin/python src/build_dashboard.py
```

XGBoost and PyTorch run in separate processes because their OpenMP runtimes clash on macOS.

## Data

- Yields: [USDA NASS Quick Stats](https://quickstats.nass.usda.gov/), public domain
- Weather: [NASA POWER](https://power.larc.nasa.gov/). "These data were obtained from the NASA Langley Research Center POWER Project funded through the NASA Earth Science Directorate Applied Science Program."
- County boundaries: [US Census Bureau](https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.html), public domain

Raw data is not stored here; `fetch_data.py` downloads it.
