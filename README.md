# In-season county corn yield forecasting for the US Corn Belt

Forecasts of final corn grain yield for about a thousand counties in twelve Corn Belt states, issued four times during the growing season, built from public USDA and NASA data.

**Interactive results:** https://ryminhsu.github.io/us-corn-yield/

![County errors](figures/map_error.png)

## The task

On 1 June, 1 July, 1 August and 1 September of year Y, forecast each county's final corn grain yield (bu/acre, as published by USDA NASS) for year Y.

The forecast may use:

- daily weather from 1 April of year Y up to the day before the issue date,
- county yields from years before Y, through a county trend line and simple history features.

It may not use weather after the issue date, any yield from year Y, or a trend fitted with year Y or later. States: Iowa, Illinois, Indiana, Nebraska, Minnesota, Ohio, South Dakota, Wisconsin, Missouri, Kansas, North Dakota and Michigan.

| Period | Years | Used for |
|---|---|---|
| Train | 2000 to 2017 | fitting |
| Validation | 2018 to 2020 | early stopping, settings, choosing the headline model |
| Test | 2021 to 2025 | final scores, used once |

The 2012 drought is in the training years, so it is not part of the scores below.

## Results (test years)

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

![Error by test year](figures/error_by_year.png)

## Models

All learned models predict the departure from the county trend; the trend is added back afterwards.

- **County trend.** The reference. A Theil-Sen line through the county's yields from 1980 up to the year before the target year (at least 10 years), extended one year. No weather.
- **XGBoost.** One model per issue date. Features: season-to-date growing degree days (base 10 °C, cap 30 °C), heat above 30 °C (killing degree days), days at or above 32 °C, rainfall, driest 30-day spell, radiation, vapour pressure deficit, the same by month for completed months, and the silking window (10 July to 10 August) once it has passed; plus the trend value, the mean of the last ten yields, the county's past scatter around its trend, last year's departure from trend, state and centroid. Three tree settings were compared on the validation years.
- **GRU.** One recurrent network for all counties and issue dates. Weather is summarised in quarter-month steps (four per month, 1 April to 31 August), and the network gives a forecast at the end of May, June, July and August, which match the four issue dates. Because the network only reads forward in time, the forecast for an issue date never sees later weather. County and state embeddings and the same history features enter at every step. Trained with MSE and early stopping on the validation years. Three settings (size, dropout, learning rate, weight decay) were compared with one seed on the validation years, and the best was trained with five random seeds. The forecast is the mean of the five runs.
- **Average of XGBoost and GRU.**

## Limitations

- Weather after the issue date is unknown, and the models do not forecast it. Most of the error on 1 June and 1 July is the rest of the season's weather.
- One weather grid cell (about 50 km) per county, at the county centroid, rather than over the cropland.
- No planting dates, soil, irrigation share or crop condition reports. Irrigated counties in Nebraska and Kansas are mixed with rain-fed ones.
- The models are not refitted on the validation years before the test years. Refitting would likely help a little.
- NASS stopped publishing yields for many small counties in later years, so the set of counties varies by year.

## Run it

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
echo "NASS_API_KEY=your-key" > .env            # free key from quickstats.nass.usda.gov/api
.venv/bin/python src/fetch_data.py              # yields, boundaries, weather (about an hour, ~560 MB)
.venv/bin/python src/prepare.py
.venv/bin/python src/make_map.py
.venv/bin/python src/train.py xgb
.venv/bin/python src/train.py nn 5              # 5 GRU seeds
.venv/bin/python src/train.py merge
.venv/bin/python src/evaluate.py
.venv/bin/python src/build_dashboard.py         # writes docs/index.html
```

XGBoost and PyTorch run in separate processes because their OpenMP runtimes conflict on macOS.

## Data

- Yields: [USDA NASS Quick Stats](https://quickstats.nass.usda.gov/), survey county estimates, corn for grain, yield in bu/acre. Public domain.
- Weather: [NASA POWER](https://power.larc.nasa.gov/) daily point API (MERRA-2 meteorology, CERES radiation). Free to use with acknowledgement: "These data were obtained from the NASA Langley Research Center POWER Project funded through the NASA Earth Science Directorate Applied Science Program."
- County boundaries: [US Census Bureau cartographic boundary files](https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.html), 2023, 1:20,000,000. Public domain.

Raw data is not stored in this repository; `fetch_data.py` downloads it.
