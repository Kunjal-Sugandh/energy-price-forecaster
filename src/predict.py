"""Step 4 of the pipeline: forecast tomorrow's hourly prices and find the best hours.

Run:  python -m src.predict

Note: the real day-ahead prices for tomorrow are published around 13:00 today.
- Before that, we show our FORECAST.
- After that (once SMARD has them), we show the OFFICIAL prices
  and our forecast next to them, so you can see how good the model was.
"""
from datetime import date, timedelta

import joblib
import numpy as np
import pandas as pd

from src.config import MODEL_PATH, TIMEZONE
from src.database import get_connection, load_hourly
from src.features import FEATURES, add_features

MAX_DAYS_AHEAD = 7


def load_model(path=MODEL_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError("No model found - run `python -m src.train` first.")
    return joblib.load(path)


def day_hours(day: date) -> pd.DatetimeIndex:
    """All hours of one local day (23 or 25 on daylight-saving days)."""
    start = pd.Timestamp(day, tz=TIMEZONE)
    end = pd.Timestamp(day + timedelta(days=1), tz=TIMEZONE)
    return pd.date_range(start, end, freq="h", inclusive="left")


def is_complete(prices: pd.Series, day: date) -> bool:
    hours = day_hours(day)
    return prices.reindex(hours).notna().all()


WEATHER_COLUMNS = ["wx_wind", "wx_sun", "wx_temp"]


def has_weather(hourly: pd.DataFrame, day: date) -> bool:
    if not all(c in hourly.columns for c in WEATHER_COLUMNS):
        return False
    return hourly["wx_wind"].reindex(day_hours(day)).notna().sum() >= 23


def _predict_one_day(hourly: pd.DataFrame, prices: pd.Series, target: date, bundle: dict) -> pd.Series:
    """Forecast one day, given complete prices up to the day before."""
    hours = day_hours(target)
    index = prices.index.union(hours)
    frame = pd.DataFrame({"price": prices}).reindex(index)
    for column in WEATHER_COLUMNS:
        if column in hourly.columns:
            frame[column] = hourly[column].reindex(index)
    features = add_features(frame).loc[hours, FEATURES]
    if features.drop(columns=["price_lag_24", "price_lag_168"]).isna().any().any():
        raise ValueError(f"Missing data for {target:%d.%m.%Y} (weather forecast or prices) - "
                         "run the download again.")
    return pd.Series(bundle["model"].predict(features), index=hours, name="forecast")


def forecast_day(hourly: pd.DataFrame, target: date, bundle: dict) -> pd.Series:
    """Forecast every hour of `target` using only prices BEFORE that day + the weather
    forecast. Days between the last known prices and `target` are forecast first,
    one after another, and used as if they were real prices."""
    prices = hourly["price"]
    prices = prices[prices.index < pd.Timestamp(target, tz=TIMEZONE)].dropna()

    # find the first incomplete day before the target
    day = target - timedelta(days=1)
    steps = 0
    while not is_complete(prices, day):
        day -= timedelta(days=1)
        steps += 1
        if steps > MAX_DAYS_AHEAD:
            raise ValueError("Data is too old to forecast - run the download again.")
    # ... and fill the days after it with forecasts
    day += timedelta(days=1)
    while day < target:
        filled = _predict_one_day(hourly, prices, day, bundle)
        prices = pd.concat([prices[prices.index < filled.index[0]], filled])
        day += timedelta(days=1)

    return _predict_one_day(hourly, prices, target, bundle)


def best_window(prices: pd.Series, n_hours: int):
    """Cheapest block of `n_hours` consecutive hours.
    Returns (start, end, average price) - end is the hour the block finishes."""
    rolling = prices.rolling(n_hours).mean().dropna()
    end_of_last_hour = rolling.idxmin()
    position = prices.index.get_loc(end_of_last_hour)
    start = prices.index[position - n_hours + 1]
    end = end_of_last_hour + pd.Timedelta(hours=1)
    return start, end, float(rolling.min())


def worst_window(prices: pd.Series, n_hours: int):
    start, end, _ = best_window(-prices, n_hours)
    return start, end, float(prices.loc[start:end - pd.Timedelta(hours=1)].mean())


def load_data() -> pd.DataFrame:
    conn = get_connection()
    hourly = load_hourly(conn)
    conn.close()
    return hourly


def day_prices(hourly: pd.DataFrame, bundle: dict, day: date, today: date) -> dict:
    """Official prices if they are published, otherwise our forecast."""
    official = hourly["price"].reindex(day_hours(day))
    has_official = bool(official.notna().all())
    forecast = forecast_day(hourly, day, bundle)
    prices = hourly["price"].dropna()
    last_day = prices.index.max().date() if len(prices) else None
    return {
        "date": day,
        "source": "official" if has_official else "forecast",
        "prices": official if has_official else forecast,
        "forecast": forecast,
        "official": official if has_official else None,
        "last_data_day": last_day,
        "data_is_old": last_day is None or last_day < today,
        "model_name": bundle["model_name"],
        # if the model was trained on this day's prices, comparing is not fair
        "model_saw_day": pd.Timestamp(bundle["trained_until"]) >= day_hours(day)[0],
    }


def available_days(hourly: pd.DataFrame, today: date | None = None) -> list[date]:
    """Tomorrow and every following day we have a weather forecast for."""
    today = today or pd.Timestamp.now(tz=TIMEZONE).date()
    days = []
    for n in range(1, MAX_DAYS_AHEAD + 1):
        day = today + timedelta(days=n)
        if has_weather(hourly, day):
            days.append(day)
        else:
            break
    return days


def tomorrow_prices(today: date | None = None) -> dict:
    today = today or pd.Timestamp.now(tz=TIMEZONE).date()
    return day_prices(load_data(), load_model(), today + timedelta(days=1), today)


def run() -> None:
    result = tomorrow_prices()
    prices = result["prices"]
    label = "OFFICIAL day-ahead prices" if result["source"] == "official" else "FORECAST"
    print(f"Tomorrow ({result['date']:%A, %d.%m.%Y}) - {label}")
    if result["data_is_old"]:
        print("(!) Data is older than today - run `python -m src.download` for a better forecast.")
    print()
    for ts, value in prices.items():
        bar = "#" * int(max(value, 0) / 5)
        print(f"  {ts:%H:%M}  {value:7.1f} EUR/MWh  {bar}")
    print()
    for hours, task in [(2, "washing machine"), (4, "charging an EV")]:
        start, end, avg = best_window(prices, hours)
        print(f"Best {hours}h for {task}: {start:%H:%M}-{end:%H:%M}  (avg {avg:.1f} EUR/MWh)")
    if result["official"] is not None and not result["model_saw_day"]:
        mae = np.mean(np.abs(result["forecast"] - result["official"]))
        print(f"\nOur forecast vs official prices: average error {mae:.1f} EUR/MWh")
    elif result["official"] is not None:
        print("\n(The model was trained including these prices, so comparing would not be fair.\n"
              " For honest results see `python -m src.train`.)")

    hourly, bundle = load_data(), load_model()
    today = pd.Timestamp.now(tz=TIMEZONE).date()
    print("\nNext days (daily average, cheapest 4 hours):")
    for day in available_days(hourly, today):
        r = day_prices(hourly, bundle, day, today)
        start, end, avg = best_window(r["prices"], 4)
        print(f"  {day:%a %d.%m.}  avg {r['prices'].mean():6.1f} EUR/MWh  "
              f"best 4h {start:%H:%M}-{end:%H:%M} ({avg:.1f})  [{r['source']}]")


if __name__ == "__main__":
    run()
