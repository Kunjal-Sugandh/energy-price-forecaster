"""Central settings for the project: file paths, data series and time settings.

Every other script imports from here, so if you want to change something
(e.g. the start date of the download) you only change it in one place.
"""
from pathlib import Path

# --- Folders and files -------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent  # the project folder
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "energy.db"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "price_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# --- SMARD.de open data ------------------------------------------------------
# SMARD (Bundesnetzagentur) publishes every chart on its website as JSON files:
#   index:  {BASE}/{filter}/{region}/index_{resolution}.json
#   data:   {BASE}/{filter}/{region}/{filter}_{region}_{resolution}_{timestamp}.json
SMARD_BASE_URL = "https://www.smard.de/app/chart_data"
RESOLUTION = "hour"

# name in our database -> SMARD filter id + region
SERIES = {
    "price":         {"filter": 4169, "region": "DE-LU", "label": "Day-ahead price DE-LU (EUR/MWh)"},
    "load":          {"filter": 410,  "region": "DE",    "label": "Electricity consumption (MWh)"},
    "solar":         {"filter": 4068, "region": "DE",    "label": "Solar generation (MWh)"},
    "wind_onshore":  {"filter": 4067, "region": "DE",    "label": "Wind onshore generation (MWh)"},
    "wind_offshore": {"filter": 1225, "region": "DE",    "label": "Wind offshore generation (MWh)"},
}

# Download data from this date onwards (about 3 years is plenty for the model)
START_DATE = "2023-01-01"

# --- Weather forecasts (Open-Meteo, free, no API key) -------------------------
# Training uses PAST forecasts (what the forecast said at the time), so the model
# learns from the same kind of (imperfect) information it gets in real use.
WEATHER_HISTORY_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
WEATHER_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_VARIABLES = ["wind_speed_120m", "wind_speed_10m", "shortwave_radiation", "temperature_2m"]
WEATHER_FORECAST_DAYS = 7

# A few places that represent German wind, solar and demand
WEATHER_LOCATIONS = {
    "north_sea":    {"lat": 54.4, "lon": 6.5,  "wind": True,  "solar": False},  # offshore wind
    "schleswig":    {"lat": 54.3, "lon": 9.5,  "wind": True,  "solar": False},  # onshore wind
    "emsland":      {"lat": 52.8, "lon": 7.8,  "wind": True,  "solar": True},
    "brandenburg":  {"lat": 52.4, "lon": 13.6, "wind": True,  "solar": True},
    "bavaria":      {"lat": 48.4, "lon": 11.5, "wind": False, "solar": True},
    "baden_wuertt": {"lat": 48.7, "lon": 9.2,  "wind": False, "solar": True},
}
# aggregated weather series stored in the database (same table as SMARD data)
WEATHER_SERIES = ["wx_wind", "wx_sun", "wx_temp"]

# --- Time --------------------------------------------------------------------
TIMEZONE = "Europe/Berlin"  # SMARD timestamps are UTC; we show German local time

# --- Model -------------------------------------------------------------------
TEST_DAYS = 365  # the last year is kept aside to test the models honestly (covers all 4 seasons)
TEST_PREDICTIONS_PATH = MODELS_DIR / "test_predictions.csv"  # used by src/households.py
