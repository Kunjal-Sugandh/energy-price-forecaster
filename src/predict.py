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


def forecast_day(prices: pd.Series, target: date, bundle: dict, _depth: int = 0) -> pd.Series:
    """Forecast every hour of `target` using only prices BEFORE that day.
    If the day before is missing, forecast it first (recursive forecast)."""
    prices = prices[prices.index < pd.Timestamp(target, tz=TIMEZONE)].dropna()
    previous = target - timedelta(days=1)
    if not is_complete(prices, previous):
        if _depth >= MAX_DAYS_AHEAD:
            raise ValueError("Data is too old to forecast - run the download again.")
        prev_forecast = forecast_day(prices, previous, bundle, _depth + 1)
        prices = pd.concat([prices, prev_forecast]).sort_index()
        prices = prices[~prices.index.duplicated(keep="last")]

    hours = day_hours(target)
    frame = pd.DataFrame({"price": prices}).reindex(prices.index.union(hours))
    features = add_features(frame).loc[hours, FEATURES]
    predicted = bundle["model"].predict(features)
    return pd.Series(predicted, index=hours, name="forecast")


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


def tomorrow_prices(today: date | None = None) -> dict:
    """Everything the app needs for tomorrow."""
    today = today or pd.Timestamp.now(tz=TIMEZONE).date()
    tomorrow = today + timedelta(days=1)

    conn = get_connection()
    hourly = load_hourly(conn)
    conn.close()
    prices = hourly["price"].dropna()
    bundle = load_model()

    forecast = forecast_day(prices, tomorrow, bundle)
    official = prices.reindex(day_hours(tomorrow))
    has_official = bool(official.notna().all())

    last_day = prices.index.max().date() if len(prices) else None
    return {
        "date": tomorrow,
        "source": "official" if has_official else "forecast",
        "prices": official if has_official else forecast,
        "forecast": forecast,
        "official": official if has_official else None,
        "last_data_day": last_day,
        "data_is_old": last_day is None or last_day < today,
        "model_name": bundle["model_name"],
    }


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
    if result["official"] is not None:
        mae = np.mean(np.abs(result["forecast"] - result["official"]))
        print(f"\nOur forecast vs official prices: average error {mae:.1f} EUR/MWh")


if __name__ == "__main__":
    run()
