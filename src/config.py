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

# --- Time --------------------------------------------------------------------
TIMEZONE = "Europe/Berlin"  # SMARD timestamps are UTC; we show German local time

# --- Model -------------------------------------------------------------------
TEST_DAYS = 90  # the last 90 days are kept aside to test the models honestly
