"""Step 4: how much can a household save with a dynamic tariff?

Run:  python -m src.households      (after python -m src.train)

For three example households we simulate the test year hour by hour:
- Fixed tariff:            every kWh costs the same.
- Dynamic, no planning:    the household uses power at its usual times.
- Dynamic, smart:          flexible usage (EV charging, washing, part of the
                           heat pump) is moved to the cheapest hours of the
                           FORECAST. The bill uses the ACTUAL prices, so
                           forecast mistakes cost real money, like in real life.
- Dynamic, perfect:        same, but with the actual prices known in advance
                           (best case, to see how good our forecast is).

All costs are energy costs only. Base fees (Grundgebühr) are left out because
both tariffs have them.
"""
import numpy as np
import pandas as pd

from src.config import REPORTS_DIR, TEST_PREDICTIONS_PATH
from src.database import get_connection, load_hourly

# --- Tariff assumptions (Germany, 2026, incl. 19% VAT) ------------------------
FIXED_TARIFF_CT = 35.0   # ct/kWh, typical new-customer fixed tariff in 2026
# A dynamic tariff = wholesale price + fixed add-ons, then VAT on top.
# Add-ons (net, ct/kWh): grid fee 9.2 + electricity tax 2.05 + levies 2.95
#                        + concession fee 1.67 + supplier margin ~2.0
DYNAMIC_ADDON_CT = 17.9
VAT = 0.19

# Heat pump: electricity needed per "degree-hour" below 15 C.
# Example: at 5 C outside the heat pump uses 10 * 0.075 = 0.75 kWh in that hour.
# This gives about 4,000 kWh per year, typical for a single-family house.
HEATING_LIMIT_C = 15.0
HEAT_PUMP_KWH_PER_DEGREE_HOUR = 0.075

# Normal household usage over the day (simplified German standard load profile H0):
# low at night, a bump in the morning, the highest use in the evening.
BASE_SHAPE = np.array([
    2.4, 2.1, 2.0, 2.0, 2.0, 2.3, 3.2, 4.2, 4.6, 4.5, 4.4, 4.6,   # 00-11
    4.9, 4.6, 4.1, 3.8, 3.9, 4.6, 5.6, 6.2, 6.0, 5.2, 4.2, 3.0,   # 12-23
])
BASE_SHAPE = BASE_SHAPE / BASE_SHAPE.sum()  # shares that add up to 1 per day

PROFILES = {
    "ev": {
        "name_en": "EV owner (12,000 km/year)",
        "name_de": "E-Auto-Besitzer (12.000 km/Jahr)",
        "base_kwh_year": 3000,                  # the rest of the house
        "flex_kwh_day": 12000 * 0.18 / 365,     # 18 kWh per 100 km -> ~5.9 kWh/day
        "max_kw": 11.0,                         # wallbox
        "allowed_hours": [*range(0, 7), *range(18, 24)],  # car is at home at night
        "usual_hours": [18, 19, 20, 21],        # without planning: plug in after work
    },
    "heat_pump": {
        "name_en": "Heat-pump home",
        "name_de": "Haus mit Wärmepumpe",
        "base_kwh_year": 3500,
        "flex_share": 0.3,                      # 30% can be shifted (house stores heat)
        "max_kw": 3.0,
        "allowed_hours": list(range(24)),
        "usual_hours": None,                    # follows the heat demand
    },
    "flat": {
        "name_en": "Flat with normal appliances",
        "name_de": "Wohnung mit normalen Geräten",
        "base_kwh_year": 2000,
        "flex_kwh_day": 0.6,                    # washing machine, dishwasher, dryer
        "max_kw": 2.0,
        "allowed_hours": list(range(7, 23)),    # no washing at night (neighbours)
        "usual_hours": [18, 19, 20],
    },
}


def dynamic_price_ct(wholesale_eur_mwh):
    """Household price on a dynamic tariff in ct/kWh (1 EUR/MWh = 0.1 ct/kWh)."""
    return (np.asarray(wholesale_eur_mwh) / 10 + DYNAMIC_ADDON_CT) * (1 + VAT)


def heat_pump_kwh(temps) -> np.ndarray:
    """Heat pump electricity per hour from the outside temperature."""
    return HEAT_PUMP_KWH_PER_DEGREE_HOUR * np.clip(HEATING_LIMIT_C - np.asarray(temps), 0, None)


def day_usage(profile: dict, hours: np.ndarray, temps=None) -> dict:
    """What a household needs on one day.

    Returns
      fixed:  kWh per hour that can NOT be moved
      flex:   kWh for the whole day that CAN be moved
      usual:  kWh per hour of the flexible part, if the household doesn't plan
      room:   how many flexible kWh fit into each hour (max power minus fixed use)
    """
    base = profile["base_kwh_year"] / 365 * BASE_SHAPE[hours]
    room = np.full(len(hours), profile["max_kw"])

    if "flex_share" in profile:  # heat pump: flexible amount depends on the weather
        heat = heat_pump_kwh(temps)
        fixed = base + heat * (1 - profile["flex_share"])
        usual = heat * profile["flex_share"]
        flex = usual.sum()
        room = room - heat * (1 - profile["flex_share"])
    else:
        fixed = base
        flex = profile["flex_kwh_day"]
        usual = fill_hours(np.arange(len(hours)), flex, room,
                           allowed=np.isin(hours, profile["usual_hours"]))

    allowed = np.isin(hours, profile["allowed_hours"])
    room = np.where(allowed, np.clip(room, 0, None), 0)
    return {"fixed": fixed, "flex": flex, "usual": usual, "room": room}


def fill_hours(order, kwh_needed: float, room, allowed=None) -> np.ndarray:
    """Put `kwh_needed` into the hours in the given order, each hour at most `room`."""
    usage = np.zeros(len(room))
    for i in order:
        if kwh_needed <= 0:
            break
        if allowed is not None and not allowed[i]:
            continue
        amount = min(room[i], kwh_needed)
        usage[i] = amount
        kwh_needed -= amount
    return usage


def plan_cheapest(prices, kwh_needed: float, room) -> np.ndarray:
    """Use the flexible kWh in the cheapest hours (by the given prices)."""
    cheapest_first = np.argsort(np.asarray(prices))
    return fill_hours(cheapest_first, kwh_needed, room, allowed=np.asarray(room) > 0)


def simulate_year(key: str, data: pd.DataFrame) -> dict:
    """Simulate one household over all days in `data` (actual, forecast, temp)."""
    profile = PROFILES[key]
    kwh = 0.0
    cost = {"fixed": 0.0, "dynamic_no_planning": 0.0, "dynamic_smart": 0.0, "dynamic_perfect": 0.0}

    for _, day in data.groupby(data.index.date):
        if len(day) < 23 or day.isna().any().any():
            continue  # skip days with missing prices or weather
        hours = day.index.hour.to_numpy()
        need = day_usage(profile, hours, day["temp"].to_numpy())
        price_ct = dynamic_price_ct(day["actual"])  # what the household really pays

        usage = {
            "dynamic_no_planning": need["fixed"] + need["usual"],
            "dynamic_smart": need["fixed"] + plan_cheapest(day["forecast"], need["flex"], need["room"]),
            "dynamic_perfect": need["fixed"] + plan_cheapest(day["actual"], need["flex"], need["room"]),
        }
        day_kwh = usage["dynamic_no_planning"].sum()
        kwh += day_kwh
        cost["fixed"] += day_kwh * FIXED_TARIFF_CT / 100
        for name, hourly_kwh in usage.items():
            cost[name] += (hourly_kwh * price_ct).sum() / 100   # ct -> EUR

    days = data.index.normalize().nunique()
    scale = 365 / days  # scale to exactly one year
    result = {"profile": profile["name_en"], "kwh_per_year": round(kwh * scale)}
    for name, eur in cost.items():
        result[f"{name}_eur"] = round(eur * scale)
    # average price per kWh with smart planning: a fixed tariff must be cheaper than this to win
    result["smart_avg_ct_per_kwh"] = round(100 * result["dynamic_smart_eur"] / result["kwh_per_year"], 1)
    result["saving_vs_fixed_eur"] = result["fixed_eur"] - result["dynamic_smart_eur"]
    result["saving_from_planning_eur"] = result["dynamic_no_planning_eur"] - result["dynamic_smart_eur"]
    return result


def load_test_year() -> pd.DataFrame:
    """Actual prices + our forecast for the test year (from train.py) + temperature."""
    if not TEST_PREDICTIONS_PATH.exists():
        raise SystemExit("No test predictions yet - run `python -m src.train` first.")
    data = pd.read_csv(TEST_PREDICTIONS_PATH, index_col="time")
    data.index = pd.to_datetime(data.index, utc=True).tz_convert("Europe/Berlin")
    conn = get_connection()
    weather = load_hourly(conn)["wx_temp"]
    conn.close()
    data["temp"] = weather.reindex(data.index)
    return data[["actual", "forecast", "temp"]]


def run() -> None:
    data = load_test_year()
    print(f"Simulating {data.index.min():%d.%m.%Y} - {data.index.max():%d.%m.%Y}")
    print(f"Fixed tariff: {FIXED_TARIFF_CT} ct/kWh | dynamic: (wholesale + {DYNAMIC_ADDON_CT} ct) + 19% VAT, "
          f"average {dynamic_price_ct(data['actual']).mean():.1f} ct/kWh\n")

    table = pd.DataFrame([simulate_year(key, data) for key in PROFILES])
    table.insert(0, "key", list(PROFILES))
    print(table.drop(columns="key").to_string(index=False))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORTS_DIR / "household_savings.csv", index=False)
    print(f"\nSaved -> {REPORTS_DIR / 'household_savings.csv'}")


if __name__ == "__main__":
    run()
