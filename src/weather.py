"""Download weather FORECASTS from Open-Meteo and store them next to the SMARD data.

Why: electricity prices jump when there is little wind and sun (e.g. 03.12.2026,
558 EUR/MWh on average). Past prices can't see that coming - a weather forecast can.

Two sources (both free, no API key):
- Historical Forecast API: what the forecast SAID for past days -> used for training
- Forecast API: the forecast for the next days                 -> used for predictions

We download hourly wind speed, solar radiation and temperature for a few places
in Germany and store three "Germany averages" in the measurements table:
    wx_wind  - average wind speed at 120 m in the windy north (km/h)
    wx_sun   - average solar radiation in the sunny regions (W/m2)
    wx_temp  - average temperature (C) - cold = more heating = more demand

Run:  python -m src.weather        (python -m src.download also calls it)
"""
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

from src.config import (
    START_DATE,
    WEATHER_FORECAST_DAYS,
    WEATHER_FORECAST_URL,
    WEATHER_HISTORY_URL,
    WEATHER_LOCATIONS,
    WEATHER_VARIABLES,
)
from src.database import get_connection, last_timestamp, upsert_measurements

session = requests.Session()
session.headers["User-Agent"] = "energy-price-forecaster (student project)"


def get_json(url: str, params: dict, retries: int = 3) -> dict:
    for attempt in range(1, retries + 1):
        try:
            response = session.get(url, params=params, timeout=60)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as error:
            if attempt == retries:
                raise
            print(f"  ! {error} - retrying ({attempt}/{retries})")
            time.sleep(5 * attempt)


def fetch_location(url: str, lat: float, lon: float, extra: dict) -> pd.DataFrame:
    """Hourly weather for one place. Times are UTC (Open-Meteo default)."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(WEATHER_VARIABLES),
        "timezone": "GMT",
        **extra,
    }
    data = get_json(url, params)["hourly"]
    df = pd.DataFrame(data)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.set_index("time").apply(pd.to_numeric, errors="coerce")
    # some weather models have no 120 m wind -> estimate it from 10 m wind
    # (wind is stronger higher up; ~1.4x is a typical ratio over land)
    df["wind"] = df["wind_speed_120m"].fillna(df["wind_speed_10m"] * 1.4)
    return df


def combine(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Average the places into three Germany-wide weather series."""
    wind = [f["wind"] for name, f in frames.items() if WEATHER_LOCATIONS[name]["wind"]]
    sun = [f["shortwave_radiation"] for name, f in frames.items() if WEATHER_LOCATIONS[name]["solar"]]
    temp = [f["temperature_2m"] for f in frames.values()]
    return pd.DataFrame({
        "wx_wind": pd.concat(wind, axis=1).mean(axis=1),
        "wx_sun": pd.concat(sun, axis=1).mean(axis=1),
        "wx_temp": pd.concat(temp, axis=1).mean(axis=1),
    })


def save(conn, weather: pd.DataFrame) -> int:
    total = 0
    ts_ms = (weather.index.as_unit("ms").asi8).tolist()
    for column in weather.columns:
        values = weather[column].to_numpy()
        rows = [(t, float(v)) for t, v in zip(ts_ms, values) if not np.isnan(v)]
        total += upsert_measurements(conn, column, rows)
    return total


def year_chunks(start: date, end: date):
    """Split a long period into pieces of at most one year (smaller requests)."""
    while start <= end:
        stop = min(date(start.year, 12, 31), end)
        yield start, stop
        start = stop + timedelta(days=1)


def download_history(conn, start: date, end: date) -> int:
    total = 0
    for chunk_start, chunk_end in year_chunks(start, end):
        print(f"- past forecasts {chunk_start} to {chunk_end}")
        frames = {}
        for name, loc in WEATHER_LOCATIONS.items():
            frames[name] = fetch_location(WEATHER_HISTORY_URL, loc["lat"], loc["lon"], {
                "start_date": str(chunk_start), "end_date": str(chunk_end)})
            time.sleep(0.5)
        total += save(conn, combine(frames))
    return total


def download_forecast(conn) -> int:
    """The newest forecast (incl. the last few days, so there is no gap)."""
    print(f"- forecast for the next {WEATHER_FORECAST_DAYS} days")
    frames = {
        name: fetch_location(WEATHER_FORECAST_URL, loc["lat"], loc["lon"], {
            "past_days": 7, "forecast_days": WEATHER_FORECAST_DAYS})
        for name, loc in WEATHER_LOCATIONS.items()
    }
    return save(conn, combine(frames))


def run(start: str = START_DATE) -> None:
    conn = get_connection()
    today = date.today()
    last = last_timestamp(conn, "wx_wind")
    if last is None:
        history_start = date.fromisoformat(start) - timedelta(days=8)  # a week extra for lags
    else:
        history_start = pd.Timestamp(last, unit="ms").date() - timedelta(days=7)
    history_end = today - timedelta(days=3)

    print("Downloading weather forecasts from Open-Meteo ...")
    saved = 0
    if history_start <= history_end:
        saved += download_history(conn, history_start, history_end)
    saved += download_forecast(conn)
    print(f"  saved {saved} hourly weather values")
    conn.close()


if __name__ == "__main__":
    run()
