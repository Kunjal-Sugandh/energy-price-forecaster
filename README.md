# ⚡ Strom-Timing: Smart Energy Price Forecaster

Forecasting German day-ahead electricity prices using SMARD.de data,
with a Streamlit app that shows the cheapest hours to use electricity tomorrow.

**🔗 Live app: [strom-timing.streamlit.app](https://strom-timing.streamlit.app/)**

The app is for households on a **dynamic electricity tariff**, where the price changes every hour with the exchange price. It shows tomorrow's prices, the cheapest hours, warns about negative prices, and estimates how much three typical households save by moving flexible usage (EV charging, washing, heat pump) to cheap hours. The app is available in English and German.

![Strom-Timing app: tomorrow's cheapest hours](reports/figures/app_best_hours.png)

![Households tab: yearly savings and tomorrow's plan](reports/figures/app_households.png)

## How it works

```
SMARD.de prices ─────► download.py ─┐
Open-Meteo weather ──► weather.py  ─┴─► SQLite  data/energy.db
                                          ├─ measurements  (series, ts_utc, value)   one row per value
                                          ├─ hourly        (view)                    one row per hour
                                          └─ calendar      (ts_utc → German date, hour, weekday, month)
                                                 │
            sql/price_patterns.sql + sql_queries.py ──► price by hour / weekday / month, negative hours
            features.py + train.py ──────────────────► baselines vs. gradient boosting, errors by hour + season
            households.py ───────────────────────────► yearly cost: fixed vs. dynamic tariff, 3 households
            predict.py + app.py ─────────────────────► Streamlit app (EN / DE)
```

| Step | Files | Skills |
|---|---|---|
| 1. Data pipeline | `src/download.py`, `src/weather.py`, `src/database.py` | REST/JSON APIs, incremental loading, SQLite schema, upserts, data-quality checks |
| 2. SQL analysis | `sql/price_patterns.sql`, `src/sql_queries.py`, `src/analysis.py` | GROUP BY, JOIN, CASE, views, time zones |
| 3. Forecasting | `src/features.py`, `src/train.py`, `src/predict.py` | lag + calendar + weather features, time-based split, scikit-learn |
| 4. Household savings | `src/households.py` | simulation, tariff modelling |
| 5. App | `app.py` | Streamlit, Altair, translations |

## Choices I made

- **Period:** hourly data from 01.01.2023 until today (about 34,000 hours).
- **Prices:** day-ahead price for the bidding zone Germany-Luxembourg (SMARD filter 4169), plus consumption, solar and wind generation for the analysis.
- **Weather:** wind speed (120 m), solar radiation and temperature from Open-Meteo for **6 locations** (North Sea, Schleswig, Emsland, Brandenburg, Bavaria, Baden-Württemberg/Stuttgart) instead of one city. The price is set for all of Germany, and it depends most on wind in the north, so one city like Stuttgart would miss the most important driver.
- **Historical forecasts, not measured weather:** for training I use what the weather forecast *said* at the time (Open-Meteo Historical Forecast API). In real use the model only has a forecast, so it should learn from forecasts too.
- **Households:** an EV owner driving 12,000 km a year, a heat-pump home, and a flat with normal appliances.

## Results

### 1. Price patterns (SQL)

`python -m src.sql_queries` runs the four queries in `sql/price_patterns.sql` and saves them to `reports/sql/`.

- The cheapest hour is **03:00** (85.2 EUR/MWh on average), the most expensive is **19:00** (145.1).
- **Sundays** (72.2) are about 37 EUR/MWh cheaper than Wednesdays (108.9).
- Negative prices happen mostly from **April to September**, when there is a lot of solar power (e.g. 79 hours in July 2026, none in November).

More charts and findings: [`reports/findings.md`](reports/findings.md).

### 2. Forecast

Test set: the **last 365 days** (10.12.2025 – 10.12.2026), never seen during training. Training data: 2023 – 2025.

| Model | MAE (EUR/MWh) | RMSE | Cheapest-hour hit rate |
|---|---|---|---|
| **Gradient boosting + weather** | **21.8** | **37.5** | 77.8 % |
| Linear regression + weather | 24.3 | 40.9 | 81.1 % |
| Linear regression (prices only) | 31.5 | 49.2 | 79.7 % |
| Baseline: same hour yesterday | 34.4 | 57.5 | 72.3 % |
| Baseline: same hour last week | 46.1 | 73.8 | 74.0 % |

*MAE = average error. RMSE = like MAE, but big misses count more. Hit rate = how often the recommended hour is really one of the 3 cheapest hours of that day.*

Gradient boosting is **53 % better than the seasonal baseline** (same hour last week).

**Error by season (MAE, EUR/MWh):**

| Season | Baseline: last week | Gradient boosting |
|---|---|---|
| Winter | 35.1 | 20.0 |
| Spring | 42.6 | 19.7 |
| Summer | 35.3 | 19.0 |
| Autumn | 71.9 | 28.6 |

**Error by hour of day:** smallest at night (about 13 EUR/MWh at 02:00), largest in the early afternoon (about 31 at 13:00) and the evening peak (about 29 at 19:00). Night prices are stable. Afternoon prices depend on how much solar power there really is, and that is where weather forecast errors matter most.

![Error by hour](reports/figures/error_by_hour.png)
![Forecast vs actual](reports/figures/forecast_vs_actual.png)

### 3. Household savings

`python -m src.households` simulates every day of the test year. The household **plans** with our forecast but **pays** the actual price, so forecast mistakes cost real money.

Assumptions (2026): fixed tariff **35 ct/kWh**; dynamic tariff = wholesale price + 17.9 ct/kWh (grid fee, electricity tax, levies, concession fee, supplier margin) + 19 % VAT. Base fees are left out because both tariffs have them.

| Household | kWh/year | Fixed tariff | Dynamic, no planning | Dynamic + our forecast | Dynamic, perfect knowledge |
|---|---|---|---|---|---|
| EV owner (12,000 km) | 5,160 | 1,806 € | 1,997 € | **1,863 €** | 1,851 € |
| Heat-pump home | 7,425 | 2,599 € | 2,770 € | **2,701 €** | 2,695 € |
| Flat | 2,219 | 777 € | 827 € | **801 €** | 800 € |

What this shows:
- **Planning pays off:** moving flexible usage to cheap hours saves the EV owner **134 € a year**, compared to charging right after work.
- **The forecast is almost as good as knowing the future:** with perfect knowledge the EV owner would save only 12 € more.
- **But in this test year, the fixed tariff was still cheaper.** Wholesale prices in autumn 2026 were very high (November average 239 EUR/MWh), so the dynamic tariff averaged about 36 ct/kWh even with planning. A dynamic tariff wins once the fixed tariff costs more than about 36 ct/kWh, or in years with lower wholesale prices.

## Run it yourself

```bash
git clone https://github.com/Kunjal-Sugandh/energy-price-forecaster.git
cd energy-price-forecaster
conda create -n energy python=3.12 -y && conda activate energy
pip install -r requirements.txt

python -m src.download      # SMARD + weather: ~5-10 min the first time, then only new data
python -m src.sql_queries   # step 2: SQL analysis -> reports/sql/
python -m src.analysis      # extra charts -> reports/figures/
python -m src.train         # step 3: train and compare models, errors by hour and season
python -m src.households    # step 4: yearly savings for the 3 households
python -m src.predict       # tomorrow's prices in the terminal
streamlit run app.py        # step 5: the app
```

## Project structure

```
├── app.py                 Streamlit app (English / German)
├── sql/
│   └── price_patterns.sql the four analysis queries
├── src/
│   ├── config.py          paths, SMARD series ids, settings
│   ├── database.py        SQLite schema, view, read/write helpers
│   ├── download.py        SMARD downloader (incremental)
│   ├── weather.py         Open-Meteo weather forecasts
│   ├── sql_queries.py     builds the calendar table, runs the SQL file
│   ├── analysis.py        more analysis and charts
│   ├── features.py        lag, calendar, holiday and weather features
│   ├── train.py           model comparison, error breakdown
│   ├── households.py      household profiles and savings simulation
│   └── predict.py         forecast for the next days, cheapest time window
├── reports/               results (CSV, findings.md, figures)
├── data/                  SQLite database (not in git)
└── models/                trained model + test predictions (not in git)
```

## Limitations

- **Price spikes are still hard.** On calm, dark winter days the price can go above 500 EUR/MWh. Such days are rare in the training data, so the model underestimates them.
- **Autumn has the biggest errors** (MAE 28.6). Prices in autumn 2026 rose much higher than in earlier years, which the model had not seen before.
- **Weather from 6 points.** A weighted average over all German wind and solar parks would be more accurate.
- **No gas or CO2 prices.** When wind and sun are low, gas power plants set the price, so gas prices would probably help most.
- **Household profiles are simplified.** One standard daily shape, an EV that only charges at home in the evening and at night, and a heat pump whose demand depends only on outside temperature. Real homes vary a lot.
- **Tariff assumptions.** Grid fees differ by region, and some dynamic tariffs have a higher monthly fee. Results change with the fixed price you compare against.
- **One test year.** The savings depend on the price level of that year.

## License

Code: [MIT](LICENSE).

---
Data: Bundesnetzagentur | SMARD.de, licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Weather data by [Open-Meteo.com](https://open-meteo.com/), licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Tariff components: [BDEW Strompreisanalyse 2026](https://www.bdew.de/service/daten-und-grafiken/bdew-strompreisanalyse/).
