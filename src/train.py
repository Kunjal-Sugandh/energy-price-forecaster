"""Step 3 of the pipeline: train and compare forecasting models.

Run:  python -m src.train

We compare these approaches on the last TEST_DAYS days (data the models never saw):
1. Baseline "same hour yesterday"   - the simplest possible forecast
2. Baseline "same hour last week"
3. Linear regression using only past prices + calendar   (the old version)
4. Linear regression + weather forecasts
5. Gradient boosting + weather forecasts

The model with the lowest MAE is retrained on ALL data and saved to models/.
"""
import json
from datetime import timedelta

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import FIGURES_DIR, METRICS_PATH, MODEL_PATH, REPORTS_DIR, TEST_DAYS, TEST_PREDICTIONS_PATH
from src.database import get_connection, load_hourly
from src.features import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    PRICE_FEATURES,
    TARGET,
    RelativeToYesterday,
    add_features,
)


def build_dataset() -> pd.DataFrame:
    conn = get_connection()
    hourly = load_hourly(conn)
    conn.close()
    data = add_features(hourly)
    return data.dropna(subset=FEATURES + [TARGET])


def make_linear(numeric: list[str]) -> Pipeline:
    return Pipeline([
        ("prep", ColumnTransformer([
            ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numbers", StandardScaler(), numeric),
        ])),
        ("model", Ridge(alpha=1.0)),
    ])


def make_models() -> dict:
    """All models predict the difference to yesterday's average (see features.py)."""
    boosting = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31, random_state=42
    )
    return {
        "Linear regression (prices only)": RelativeToYesterday(
            make_linear(PRICE_FEATURES), features=CATEGORICAL_FEATURES + PRICE_FEATURES),
        "Linear regression + weather": RelativeToYesterday(make_linear(NUMERIC_FEATURES)),
        "Gradient boosting + weather": RelativeToYesterday(boosting),
    }


def cheapest_hour_hit_rate(test: pd.DataFrame, predicted: np.ndarray) -> float:
    """Product metric: on what % of days is the hour we RECOMMEND (predicted cheapest)
    really one of the 3 cheapest hours of that day?"""
    d = test[[TARGET]].copy()
    d["pred"] = predicted
    hits = []
    for _, day in d.groupby(d.index.date):
        if len(day) < 23:
            continue
        recommended = day["pred"].idxmin()
        hits.append(recommended in day[TARGET].nsmallest(3).index)
    return float(np.mean(hits)) if hits else float("nan")


def evaluate(name: str, test: pd.DataFrame, predicted) -> dict:
    y = test[TARGET]
    return {
        "model": name,
        "MAE": round(float(mean_absolute_error(y, predicted)), 2),
        "bias": round(float(np.mean(predicted - y)), 2),   # < 0 means too low on average
        "RMSE": round(float(np.sqrt(mean_squared_error(y, predicted))), 2),
        "cheapest_hour_hit_rate": round(cheapest_hour_hit_rate(test, predicted), 3),
    }


def plot_test_period(test: pd.DataFrame, predictions: dict, best: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({
        "actual": test[TARGET],
        "best": predictions[best],
        "baseline": predictions["Baseline: yesterday"],
    }, index=test.index)
    frame = frame[frame.index >= frame.index.max() - pd.Timedelta(days=14)]
    # put every hour on the axis, so missing hours show up as GAPS, not straight lines
    full = pd.date_range(frame.index.min(), frame.index.max(), freq="h")
    frame = frame.reindex(full)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(frame.index, frame["actual"], label="Actual", color="black", lw=1.5)
    ax.plot(frame.index, frame["best"], label=f"{best} forecast", color="#2a9d8f")
    ax.plot(frame.index, frame["baseline"], label="Baseline: yesterday",
            color="#e76f51", alpha=0.6, ls="--")
    ax.set(title="Forecast vs. actual - last 14 days of the test period", ylabel="EUR/MWh")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "forecast_vs_actual.png", dpi=120); plt.close(fig)


SEASONS = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
           6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}


def error_breakdown(test: pd.DataFrame, predictions: dict, models: list[str]) -> dict:
    """MAE per hour of the day and per season, for the chosen models."""
    errors = pd.DataFrame(
        {name: np.abs(predictions[name] - test[TARGET].to_numpy()) for name in models},
        index=test.index,
    )
    by_hour = errors.groupby(errors.index.hour).mean().round(1)
    by_hour.index.name = "hour"
    season = errors.index.month.map(SEASONS)
    by_season = errors.groupby(season).mean().round(1)
    by_season = by_season.reindex(["Winter", "Spring", "Summer", "Autumn"])
    by_season.index.name = "season"
    return {"by_hour": by_hour, "by_season": by_season}


def plot_error_by_hour(by_hour: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    for name in by_hour.columns:
        ax.plot(by_hour.index, by_hour[name], marker="o", label=name)
    ax.set(title="Average forecast error by hour of day (test year)",
           xlabel="Hour of day (German time)", ylabel="MAE (EUR/MWh)", xticks=range(24))
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "error_by_hour.png", dpi=120); plt.close(fig)


def save_test_predictions(test: pd.DataFrame, predictions: dict, best: str) -> None:
    """Keep the test-year forecasts: src/households.py uses them to simulate savings."""
    frame = pd.DataFrame({
        "actual": test[TARGET],
        "forecast": predictions[best],
        "baseline_last_week": predictions["Baseline: last week"],
    }, index=test.index)
    frame.index.name = "time"
    frame.to_csv(TEST_PREDICTIONS_PATH)


def run() -> None:
    data = build_dataset()
    if len(data) < 24 * 60:
        raise SystemExit("Not enough data to train (prices + weather) - run `python -m src.download` first.")

    split_date = data.index.max().normalize() - timedelta(days=TEST_DAYS)
    train, test = data[data.index < split_date], data[data.index >= split_date]
    print(f"Training rows: {len(train):,}  ({train.index.min():%d.%m.%Y} - {train.index.max():%d.%m.%Y})")
    print(f"Test rows:     {len(test):,}  ({test.index.min():%d.%m.%Y} - {test.index.max():%d.%m.%Y})\n")

    predictions = {
        "Baseline: yesterday": test["price_lag_24"].to_numpy(),
        "Baseline: last week": test["price_lag_168"].to_numpy(),
    }
    models = make_models()
    for name, model in models.items():
        print(f"Training {name} ...")
        model.fit(train[FEATURES], train[TARGET])
        predictions[name] = model.predict(test[FEATURES])

    results = [evaluate(name, test, pred) for name, pred in predictions.items()]
    table = pd.DataFrame(results).sort_values("MAE")
    print("\nResults on the test period (lower MAE/RMSE = better):")
    print(table.to_string(index=False))

    best = table[table["model"].isin(models)].iloc[0]["model"]
    print(f"\nBest model: {best} -> retraining on all data and saving.")
    plot_test_period(test, predictions, best)

    # where and when does the model make its biggest mistakes?
    breakdown = error_breakdown(test, predictions, ["Baseline: last week", best])
    print("\nMAE by season:")
    print(breakdown["by_season"].to_string())
    print("\nMAE by hour of day:")
    print(breakdown["by_hour"].to_string())
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    breakdown["by_hour"].to_csv(REPORTS_DIR / "errors_by_hour.csv")
    breakdown["by_season"].to_csv(REPORTS_DIR / "errors_by_season.csv")
    plot_error_by_hour(breakdown["by_hour"])
    save_test_predictions(test, predictions, best)

    final_model = make_models()[best]
    final_model.fit(data[FEATURES], data[TARGET])

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": final_model,
        "model_name": best,
        "features": FEATURES,
        "trained_until": str(data.index.max()),
    }, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({
        "best_model": best,
        "test_days": TEST_DAYS,
        "test_period": [str(test.index.min().date()), str(test.index.max().date())],
        "results": results,
        "mae_by_season": breakdown["by_season"].reset_index().to_dict(orient="records"),
    }, indent=2), encoding="utf-8")
    print(f"Saved model -> {MODEL_PATH}\nSaved metrics -> {METRICS_PATH}")


if __name__ == "__main__":
    run()
