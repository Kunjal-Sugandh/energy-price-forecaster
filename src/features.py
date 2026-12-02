"""Turn the raw hourly price series into features a model can learn from.

Important design choice: prices in 2026 are much higher than in 2023-2025.
A model that learns ABSOLUTE prices keeps pulling its forecast back to the old
average (it predicted ~22 EUR/MWh too low). So the model learns RELATIVE values:
    "how much will hour h tomorrow differ from TODAY's average price?"
and we add today's average back afterwards (see RelativeToYesterday below).

Idea: to forecast the price of hour h TOMORROW we can only use information we
already have TODAY. Today's day-ahead prices are always known (they were
published yesterday), so we can use:
- calendar features: hour, weekday, month, weekend, public holiday
- lag features: the price 24h, 48h and 168h (one week) earlier
- yesterday's statistics: mean / min / max of the previous day
  (with fallbacks to earlier days when data is missing)
"""
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone

CATEGORICAL_FEATURES = ["hour", "dayofweek", "month"]
# relative features: all measured as "difference to yesterday's average price"
PRICE_FEATURES = [
    "is_weekend", "is_holiday",
    "rel_lag_24", "rel_lag_48", "rel_lag_168",
    "rel_prev_day_min", "rel_prev_day_max",
]
# weather forecast features (see src/weather.py)
WEATHER_FEATURES = [
    "wx_wind", "wx_sun", "wx_temp",                   # forecast for this hour
    "wind_power", "wind_power_day",                   # rough wind-turbine output (0-1)
    "sun_day", "temp_day",                            # forecast average of the whole day
    "wind_change", "sun_change", "temp_change",       # day average vs. yesterday
]
NUMERIC_FEATURES = PRICE_FEATURES + WEATHER_FEATURES
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
LEVEL = "prev_day_mean"   # yesterday's average price = the "level" we add back
# every column a row needs (model features + level + raw lags for the baselines)
FEATURES = MODEL_FEATURES + [LEVEL, "price_lag_24", "price_lag_168"]
TARGET = "price"


def easter_sunday(year: int) -> date:
    """Date of Easter Sunday (Gregorian 'anonymous' algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = (h + l - 7 * m + 114) % 31 + 1
    return date(year, month, day)


def german_holidays(year: int) -> set[date]:
    """Nationwide public holidays in Germany (demand drops like on a Sunday)."""
    easter = easter_sunday(year)
    return {
        date(year, 1, 1),                 # Neujahr
        easter - timedelta(days=2),       # Karfreitag
        easter + timedelta(days=1),       # Ostermontag
        date(year, 5, 1),                 # Tag der Arbeit
        easter + timedelta(days=39),      # Christi Himmelfahrt
        easter + timedelta(days=50),      # Pfingstmontag
        date(year, 10, 3),                # Tag der Deutschen Einheit
        date(year, 12, 25),               # 1. Weihnachtstag
        date(year, 12, 26),               # 2. Weihnachtstag
    }


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """df: DatetimeIndex in local time + a 'price' column (NaN for unknown hours).
    Returns a new DataFrame with the price and all feature columns."""
    out = df[[TARGET]].copy()
    idx = out.index
    has_weather = all(c in df.columns for c in ("wx_wind", "wx_sun", "wx_temp"))
    price = out[TARGET]

    # calendar features
    out["hour"] = idx.hour
    out["dayofweek"] = idx.day_of_week          # Monday=0 ... Sunday=6
    out["month"] = idx.month
    out["is_weekend"] = (idx.day_of_week >= 5).astype(int)
    holidays = set().union(*(german_holidays(y) for y in set(idx.year)))
    local_dates = np.array(idx.date)
    out["is_holiday"] = np.array([d in holidays for d in local_dates], dtype=int)

    # lag features: look up the price N hours earlier.
    # Real data has gaps (e.g. SMARD has no prices for 21.11.2026). If the value is
    # missing, use the next best one instead of throwing the whole hour away:
    #   24h ago missing  -> 48h ago -> 72h ago
    #   48h ago missing  -> 72h ago -> 24h ago
    #   1 week ago missing -> 2 weeks ago (same weekday)
    def lag(hours: int) -> pd.Series:
        return pd.Series(price.reindex(idx - pd.Timedelta(hours=hours)).to_numpy(), index=idx)

    fallbacks = {24: [48, 72], 48: [72, 24], 168: [336]}
    for main, backups in fallbacks.items():
        value = lag(main)
        for backup in backups:
            value = value.fillna(lag(backup))
        out[f"price_lag_{main}"] = value

    # statistics of the previous day (only if that day is (almost) complete);
    # if yesterday is missing, use the last complete day within 3 days
    daily = price.groupby(local_dates).agg(["mean", "min", "max", "count"])
    daily.loc[daily["count"] < 23, ["mean", "min", "max"]] = np.nan
    prev_dates = [d - timedelta(days=1) for d in local_dates]
    for stat in ("mean", "min", "max"):
        value = pd.Series(daily[stat].reindex(prev_dates).to_numpy(), index=idx)
        for days_back in (2, 3):
            earlier = [d - timedelta(days=days_back) for d in local_dates]
            value = value.fillna(pd.Series(daily[stat].reindex(earlier).to_numpy(), index=idx))
        out[f"prev_day_{stat}"] = value

    # relative versions (difference to yesterday's average)
    level = out[LEVEL]
    for lag in (24, 48, 168):
        out[f"rel_lag_{lag}"] = out[f"price_lag_{lag}"] - level
    out["rel_prev_day_min"] = out["prev_day_min"] - level
    out["rel_prev_day_max"] = out["prev_day_max"] - level

    if has_weather:
        out = out.join(weather_features(df, local_dates, prev_dates))
    else:
        for column in WEATHER_FEATURES:
            out[column] = np.nan
    return out


def wind_power(speed_kmh: pd.Series) -> pd.Series:
    """Very rough turbine power curve: nothing below ~10 km/h, full power
    from ~45 km/h, and roughly 'speed cubed' in between."""
    share = ((speed_kmh - 10) / (45 - 10)).clip(0, 1)
    return share ** 3


def weather_features(df: pd.DataFrame, local_dates, prev_dates) -> pd.DataFrame:
    w = df[["wx_wind", "wx_sun", "wx_temp"]].copy()
    w["wind_power"] = wind_power(w["wx_wind"])
    daily = w.groupby(local_dates).mean()
    # only trust a daily average if (almost) all hours have a forecast
    complete = w["wx_wind"].notna().groupby(local_dates).sum() >= 23
    daily.loc[~complete] = np.nan

    today = daily.reindex(local_dates)
    yesterday = daily.reindex(prev_dates)
    w["wind_power_day"] = today["wind_power"].to_numpy()
    w["sun_day"] = today["wx_sun"].to_numpy()
    w["temp_day"] = today["wx_temp"].to_numpy()
    w["wind_change"] = (today["wind_power"] - yesterday["wind_power"].to_numpy()).to_numpy()
    w["sun_change"] = (today["wx_sun"] - yesterday["wx_sun"].to_numpy()).to_numpy()
    w["temp_change"] = (today["wx_temp"] - yesterday["wx_temp"].to_numpy()).to_numpy()
    return w[WEATHER_FEATURES]


class RelativeToYesterday(BaseEstimator, RegressorMixin):
    """Wraps any scikit-learn model:
    fit:     learns  price - yesterday's average   from the relative features
    predict: model output + yesterday's average  = forecast in EUR/MWh"""

    def __init__(self, model, features=None):
        self.model = model
        self.features = features

    def _columns(self):
        return self.features or MODEL_FEATURES

    def fit(self, X, y):
        self.model_ = clone(self.model)
        self.model_.fit(X[self._columns()], y - X[LEVEL])
        return self

    def predict(self, X):
        return self.model_.predict(X[self._columns()]) + X[LEVEL].to_numpy()
