"""Step 5: the Streamlit app.

Run from the project folder:
    streamlit run app.py
"""
import json
from datetime import timedelta

import altair as alt
import pandas as pd
import streamlit as st

from src import analysis, download, train
from src.config import DB_PATH, FIGURES_DIR, METRICS_PATH, MODEL_PATH
from src.database import get_connection, load_hourly
from src.predict import available_days, best_window, day_prices, load_data, load_model, worst_window

st.set_page_config(page_title="Smart Energy Price Forecaster", page_icon="⚡", layout="wide")

APPLIANCES = {
    "Electric car (EV)":  {"hours": 4, "kwh": 30.0},
    "Washing machine":    {"hours": 2, "kwh": 1.0},
    "Dishwasher":         {"hours": 2, "kwh": 1.2},
    "Heat pump boost":    {"hours": 3, "kwh": 6.0},
    "Custom":             {"hours": 3, "kwh": 5.0},
}


# ---------------------------------------------------------------- helpers
def show_chart(chart):
    """Works with both older and newer Streamlit versions."""
    try:
        st.altair_chart(chart, width="stretch")
    except Exception:  # older Streamlit versions don't know width="stretch"
        st.altair_chart(chart, use_container_width=True)


@st.cache_data(ttl=600, show_spinner=False)
def cached_days():
    today = pd.Timestamp.now(tz="Europe/Berlin").date()
    hourly, bundle = load_data(), load_model()
    days = available_days(hourly, today) or [today + timedelta(days=1)]
    results = []
    for day in days:
        try:
            results.append(day_prices(hourly, bundle, day, today))
        except ValueError as error:  # e.g. no weather forecast for that day
            st.warning(str(error))
            break
    return results


@st.cache_data(ttl=600, show_spinner=False)
def cached_history():
    conn = get_connection()
    df = load_hourly(conn)
    renewables = analysis.sql_results(conn)["renewables"]
    conn.close()
    return df, renewables


def update_data(retrain: bool):
    with st.spinner("Downloading the newest data from SMARD.de ..."):
        download.run()
    if retrain or not MODEL_PATH.exists():
        with st.spinner("Training the forecast model ..."):
            train.run()
    st.cache_data.clear()
    st.rerun()


# ---------------------------------------------------------------- sidebar
st.sidebar.header("⚙️ Your appliance")
choice = st.sidebar.selectbox("What do you want to run?", list(APPLIANCES))
preset = APPLIANCES[choice]
n_hours = st.sidebar.slider("How many hours does it run?", 1, 24, preset["hours"])
kwh = st.sidebar.number_input("How much energy does it use (kWh)?", 0.1, 100.0, preset["kwh"], 0.5)

st.sidebar.divider()
st.sidebar.header("🔄 Data")
retrain = st.sidebar.checkbox("Also retrain the model", value=False)
if st.sidebar.button("Update data now"):
    update_data(retrain)

# ---------------------------------------------------------------- first run
st.title("⚡ Smart Energy Price Forecaster")
st.caption("Best hours to use electricity in the next days - German day-ahead prices "
           "(SMARD.de) + weather forecasts (Open-Meteo).")

if not DB_PATH.exists() or not MODEL_PATH.exists():
    st.info("No data or model yet. Click the button below - the first download "
            "takes a few minutes (about 3 years of hourly data).")
    if st.button("Download data and train model"):
        update_data(retrain=True)
    st.stop()

# ---------------------------------------------------------------- main
tab_tomorrow, tab_insights, tab_model = st.tabs(["📅 Best hours", "📊 Insights", "🤖 Model"])

with tab_tomorrow:
    results = cached_days()
    if not results:
        st.error("Could not make a forecast - click **Update data now** in the sidebar.")
        st.stop()
    labels = [("Tomorrow, " if i == 0 else "") + f"{r['date']:%A %d.%m.}" for i, r in enumerate(results)]
    picked = st.radio("Which day?", labels, horizontal=True)
    result = results[labels.index(picked)]
    prices = result["prices"]                     # EUR/MWh
    cents = prices / 10                           # 1 EUR/MWh = 0.1 ct/kWh

    if result["data_is_old"]:
        st.warning(f"The newest data is from {result['last_data_day']:%d.%m.%Y}. "
                   "Click **Update data now** in the sidebar for a better forecast.")
    if result["source"] == "official":
        st.success(f"Official day-ahead prices for **{result['date']:%A, %d.%m.%Y}** are already published.")
    else:
        st.info(f"Forecast for **{result['date']:%A, %d.%m.%Y}** "
                f"(model: {result['model_name']}, using the weather forecast). "
                "Official prices for the next day are published around 13:00.")

    n_hours = min(n_hours, len(prices))          # a day has 23-25 hours
    start, end, best_avg = best_window(prices, n_hours)
    _, _, worst_avg = worst_window(prices, n_hours)
    saving_eur = (worst_avg - best_avg) / 1000 * kwh   # EUR/MWh -> EUR/kWh

    c1, c2, c3 = st.columns(3)
    c1.metric("Best time to start", f"{start:%H:%M}")
    c1.caption(f"Runs until {end:%H:%M} ({n_hours} h)")
    c2.metric("Average price in that window", f"{best_avg / 10:.1f} ct/kWh")
    c2.caption(f"Worst {n_hours} h window: {worst_avg / 10:.1f} ct/kWh")
    c3.metric("Saving vs. the worst time", f"{saving_eur:.2f} €")
    c3.caption(f"for {kwh:g} kWh")

    chart_df = pd.DataFrame({
        "Hour": [t.strftime("%H:%M") for t in prices.index],
        "Price (ct/kWh)": cents.round(2).to_numpy(),
        "Recommended": [start <= t < end for t in prices.index],
    })
    bars = alt.Chart(chart_df).mark_bar().encode(
        x=alt.X("Hour:O", sort=None, title="Hour (German time)"),
        y=alt.Y("Price (ct/kWh):Q", title="Wholesale price (ct/kWh)"),
        color=alt.condition("datum.Recommended", alt.value("#2a9d8f"), alt.value("#c9ced6")),
        tooltip=["Hour", "Price (ct/kWh)"],
    )
    layers = bars
    if result["official"] is not None and not result["model_saw_day"]:
        compare = pd.DataFrame({"Hour": chart_df["Hour"],
                                "Our forecast (ct/kWh)": (result["forecast"] / 10).round(2).to_numpy()})
        line = alt.Chart(compare).mark_line(color="#e76f51", point=True).encode(
            x=alt.X("Hour:O", sort=None), y="Our forecast (ct/kWh):Q",
            tooltip=["Hour", "Our forecast (ct/kWh)"])
        layers = bars + line
        st.caption("Orange line = what our model had predicted.")
    show_chart(layers.properties(height=380))

    st.caption("These are wholesale (exchange) prices. Your bill also has grid fees and taxes "
               "(~20-25 ct/kWh), but with a dynamic tariff (e.g. Tibber, Rabot) the wholesale "
               "part changes every hour exactly like this.")

with tab_insights:
    history, renewables = cached_history()
    st.subheader("When is electricity cheapest?")
    profile = analysis.hourly_profile(history).reset_index().melt(
        id_vars="hour", var_name="Day type", value_name="EUR/MWh")
    profile_chart = alt.Chart(profile).mark_line(point=True).encode(
        x=alt.X("hour:Q", title="Hour of day (German time)",
                scale=alt.Scale(domain=[0, 23]), axis=alt.Axis(tickCount=24)),
        y=alt.Y("EUR/MWh:Q", title="Average price (EUR/MWh)"),
        color=alt.Color("Day type:N", scale=alt.Scale(domain=["Weekday", "Weekend"],
                                                      range=["#e76f51", "#2a9d8f"])),
        tooltip=["hour", "Day type", alt.Tooltip("EUR/MWh:Q", format=".1f")],
    ).properties(height=350)
    show_chart(profile_chart)
    st.caption("Average price (EUR/MWh) by hour of the day. Midday is cheap because of solar.")

    st.subheader("Solar + wind push prices down")
    st.dataframe(renewables, hide_index=True)

    st.subheader("Negative price hours per month")
    st.bar_chart(analysis.negative_hours_by_month(history))
    st.caption("When there is more solar/wind than Germany needs, producers pay to get rid of power.")

with tab_model:
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text())
        st.write(f"Best model: **{metrics['best_model']}** - tested on the last "
                 f"{metrics['test_days']} days ({metrics['test_period'][0]} to {metrics['test_period'][1]}), "
                 "which the model never saw during training.")
        table = pd.DataFrame(metrics["results"]).sort_values("MAE")
        table["cheapest_hour_hit_rate"] = (table["cheapest_hour_hit_rate"] * 100).round(1).astype(str) + " %"
        st.dataframe(table, hide_index=True)
        st.caption("MAE = average error in EUR/MWh. Bias = average over/under-forecast "
                   "(negative = too low). Hit rate = how often the hour we recommend "
                   "is really one of the 3 cheapest hours of the day.")
    plot = FIGURES_DIR / "forecast_vs_actual.png"
    if plot.exists():
        st.image(str(plot))
