"""Step 5: the Strom-Timing Streamlit app (English / German).

Run from the project folder:
    streamlit run app.py
"""
import json
from datetime import timedelta

import altair as alt
import pandas as pd
import streamlit as st

from src import analysis, download, train
from src.config import DB_PATH, FIGURES_DIR, METRICS_PATH, MODEL_PATH, REPORTS_DIR
from src.database import get_connection, load_hourly
from src.households import PROFILES, day_usage, dynamic_price_ct, plan_cheapest
from src.predict import available_days, best_window, day_prices, load_data, load_model, worst_window

st.set_page_config(page_title="Strom-Timing", page_icon="⚡", layout="wide")

# ---------------------------------------------------------------- texts
# Every text on the page in both languages. t("key") picks the right one.
TEXT = {
    "en": {
        "subtitle": "The cheapest hours to use electricity, for households on a dynamic tariff. "
                    "German day-ahead prices (SMARD.de) + weather forecasts (Open-Meteo).",
        "appliance": "⚙️ Your appliance",
        "what_run": "What do you want to run?",
        "how_long": "How many hours does it run?",
        "how_much": "How much energy does it use (kWh)?",
        "data": "🔄 Data",
        "retrain": "Also retrain the model",
        "update": "Update data now",
        "no_data": "No data or model yet. Click the button below. The first download takes a few minutes.",
        "first_run": "Download data and train model",
        "tab_best": "📅 Best hours", "tab_homes": "🏠 Households",
        "tab_insights": "📊 Insights", "tab_model": "🤖 Model",
        "no_forecast": "Could not make a forecast. Click **Update data now** in the sidebar.",
        "which_day": "Which day?", "tomorrow": "Tomorrow",
        "old_data": "The newest data is from {day}. Click **Update data now** for a better forecast.",
        "official": "Official day-ahead prices for **{day}** are already published.",
        "forecast": "Forecast for **{day}** (model: {model}). Official prices are published around 13:00.",
        "negative": "⚠️ Negative prices: {n} hour(s) below 0 ct/kWh ({hours}). "
                    "Good time for the EV, washing machine or heat pump!",
        "best_start": "Best time to start", "runs_until": "Runs until {end} ({n} h)",
        "avg_window": "Average price in that window", "worst_window": "Worst {n} h window: {price}",
        "saving": "Saving vs. the worst time", "for_kwh": "for {kwh} kWh",
        "hour_axis": "Hour (German time)", "price_axis": "Wholesale price (ct/kWh)",
        "orange": "Orange line = what our model had predicted.",
        "wholesale_note": "These are wholesale prices. A dynamic tariff adds grid fees, taxes and VAT "
                          "(about 21 ct/kWh in total), but the wholesale part changes every hour like this.",
        "homes_title": "How much can a household save?",
        "homes_intro": "Simulated over the test year: the household pays the ACTUAL hourly price, "
                       "but plans its flexible usage with our FORECAST. Fixed tariff: 35 ct/kWh.",
        "profile": "Household", "kwh_year": "kWh/year", "fixed": "Fixed tariff (€)",
        "no_planning": "Dynamic, no planning (€)", "smart": "Dynamic + forecast (€)",
        "perfect": "Dynamic, perfect knowledge (€)", "vs_fixed": "Saving vs. fixed (€)",
        "from_planning": "Saving from planning (€)",
        "no_savings": "No savings results yet. Run `python -m src.households`.",
        "plan_title": "Plan for {day}",
        "plan_caption": "Flexible usage moved to the cheapest hours. Costs incl. grid fees, taxes and VAT.",
        "flex_kwh": "Flexible energy", "plan_hours": "Recommended hours",
        "cost_usual": "Cost at usual times", "cost_plan": "Cost with plan",
        "cheapest": "When is electricity cheapest?", "hour_of_day": "Hour of day (German time)",
        "avg_price": "Average price (EUR/MWh)", "day_type": "Day type",
        "weekday": "Weekday", "weekend": "Weekend",
        "midday": "Average price by hour of the day. Midday is cheap because of solar.",
        "renewables": "Solar + wind push prices down",
        "neg_month": "Negative price hours per month",
        "neg_caption": "When there is more solar and wind than Germany needs, prices go below zero.",
        "best_model": "Best model: **{model}**, tested on {start} to {end}, which the model never saw in training.",
        "metrics_caption": "MAE / RMSE = average error in EUR/MWh (RMSE punishes big misses more). "
                           "Hit rate = how often the recommended hour is really one of the 3 cheapest.",
        "err_season": "Error by season (MAE, EUR/MWh)",
        "download_spinner": "Downloading the newest data ...", "train_spinner": "Training the model ...",
    },
    "de": {
        "subtitle": "Die günstigsten Stunden zum Stromverbrauch, für Haushalte mit dynamischem Tarif. "
                    "Day-Ahead-Preise (SMARD.de) + Wettervorhersagen (Open-Meteo).",
        "appliance": "⚙️ Ihr Gerät",
        "what_run": "Was möchten Sie laufen lassen?",
        "how_long": "Wie viele Stunden läuft es?",
        "how_much": "Wie viel Energie braucht es (kWh)?",
        "data": "🔄 Daten",
        "retrain": "Modell auch neu trainieren",
        "update": "Daten jetzt aktualisieren",
        "no_data": "Noch keine Daten oder kein Modell. Klicken Sie unten. Der erste Download dauert einige Minuten.",
        "first_run": "Daten laden und Modell trainieren",
        "tab_best": "📅 Beste Stunden", "tab_homes": "🏠 Haushalte",
        "tab_insights": "📊 Analyse", "tab_model": "🤖 Modell",
        "no_forecast": "Keine Prognose möglich. Klicken Sie auf **Daten jetzt aktualisieren**.",
        "which_day": "Welcher Tag?", "tomorrow": "Morgen",
        "old_data": "Die neuesten Daten sind vom {day}. Klicken Sie auf **Daten jetzt aktualisieren**.",
        "official": "Die offiziellen Day-Ahead-Preise für **{day}** sind bereits veröffentlicht.",
        "forecast": "Prognose für **{day}** (Modell: {model}). Offizielle Preise erscheinen gegen 13:00 Uhr.",
        "negative": "⚠️ Negative Preise: {n} Stunde(n) unter 0 ct/kWh ({hours}). "
                    "Gute Zeit für E-Auto, Waschmaschine oder Wärmepumpe!",
        "best_start": "Beste Startzeit", "runs_until": "Läuft bis {end} ({n} h)",
        "avg_window": "Durchschnittspreis in diesem Zeitraum", "worst_window": "Teuerste {n} h: {price}",
        "saving": "Ersparnis ggü. der teuersten Zeit", "for_kwh": "für {kwh} kWh",
        "hour_axis": "Uhrzeit", "price_axis": "Börsenstrompreis (ct/kWh)",
        "orange": "Orange Linie = unsere Prognose.",
        "wholesale_note": "Das sind Börsenpreise. Ein dynamischer Tarif addiert Netzentgelte, Steuern und "
                          "MwSt. (insgesamt ca. 21 ct/kWh), aber der Börsenanteil ändert sich stündlich so.",
        "homes_title": "Wie viel kann ein Haushalt sparen?",
        "homes_intro": "Simulation über das Testjahr: Der Haushalt zahlt den TATSÄCHLICHEN Stundenpreis, "
                       "plant aber mit unserer PROGNOSE. Festpreistarif: 35 ct/kWh.",
        "profile": "Haushalt", "kwh_year": "kWh/Jahr", "fixed": "Festpreis (€)",
        "no_planning": "Dynamisch, ohne Planung (€)", "smart": "Dynamisch + Prognose (€)",
        "perfect": "Dynamisch, perfektes Wissen (€)", "vs_fixed": "Ersparnis ggü. Festpreis (€)",
        "from_planning": "Ersparnis durch Planung (€)",
        "no_savings": "Noch keine Ergebnisse. Führen Sie `python -m src.households` aus.",
        "plan_title": "Plan für {day}",
        "plan_caption": "Flexibler Verbrauch in den günstigsten Stunden. Kosten inkl. Netzentgelte, Steuern und MwSt.",
        "flex_kwh": "Flexible Energie", "plan_hours": "Empfohlene Stunden",
        "cost_usual": "Kosten zur üblichen Zeit", "cost_plan": "Kosten mit Plan",
        "cheapest": "Wann ist Strom am günstigsten?", "hour_of_day": "Uhrzeit",
        "avg_price": "Durchschnittspreis (EUR/MWh)", "day_type": "Tagesart",
        "weekday": "Werktag", "weekend": "Wochenende",
        "midday": "Durchschnittspreis nach Uhrzeit. Mittags ist Strom wegen Solar günstig.",
        "renewables": "Sonne + Wind senken die Preise",
        "neg_month": "Stunden mit negativem Preis pro Monat",
        "neg_caption": "Wenn es mehr Sonnen- und Windstrom gibt als Deutschland braucht, fallen die Preise unter null.",
        "best_model": "Bestes Modell: **{model}**, getestet vom {start} bis {end}, Daten die das Modell nie gesehen hat.",
        "metrics_caption": "MAE / RMSE = durchschnittlicher Fehler in EUR/MWh (RMSE bestraft große Fehler stärker). "
                           "Trefferquote = wie oft die empfohlene Stunde wirklich zu den 3 günstigsten gehört.",
        "err_season": "Fehler nach Jahreszeit (MAE, EUR/MWh)",
        "download_spinner": "Lade die neuesten Daten ...", "train_spinner": "Trainiere das Modell ...",
    },
}
WEEKDAYS = {"en": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
            "de": ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]}
SEASONS_DE = {"Winter": "Winter", "Spring": "Frühling", "Summer": "Sommer", "Autumn": "Herbst"}

# appliance presets: (English name, German name) -> hours, kWh
APPLIANCES = [
    ("Electric car (EV)", "Elektroauto", 4, 30.0),
    ("Washing machine", "Waschmaschine", 2, 1.0),
    ("Dishwasher", "Geschirrspüler", 2, 1.2),
    ("Heat pump boost", "Wärmepumpe (Extra)", 3, 6.0),
    ("Custom", "Eigene Eingabe", 3, 5.0),
]

lang = "de" if st.sidebar.radio("🌐 Language / Sprache", ["English", "Deutsch"], horizontal=True) == "Deutsch" else "en"


def t(key: str, **values) -> str:
    """Text in the chosen language, with {placeholders} filled in."""
    return TEXT[lang][key].format(**values)


def day_name(day) -> str:
    return f"{WEEKDAYS[lang][day.weekday()]}, {day:%d.%m.%Y}"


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
            result = day_prices(hourly, bundle, day, today)
        except ValueError:  # e.g. no weather forecast for that day
            break
        result["temps"] = hourly["wx_temp"].reindex(result["prices"].index)
        results.append(result)
    return results


@st.cache_data(ttl=600, show_spinner=False)
def cached_history():
    conn = get_connection()
    df = load_hourly(conn)
    renewables = analysis.sql_results(conn)["renewables"]
    conn.close()
    return df, renewables


def update_data(retrain: bool):
    with st.spinner(t("download_spinner")):
        download.run()
    if retrain or not MODEL_PATH.exists():
        with st.spinner(t("train_spinner")):
            train.run()
    st.cache_data.clear()
    st.rerun()


# ---------------------------------------------------------------- sidebar
st.sidebar.header(t("appliance"))
names = [a[0] if lang == "en" else a[1] for a in APPLIANCES]
choice = names.index(st.sidebar.selectbox(t("what_run"), names))
_, _, preset_hours, preset_kwh = APPLIANCES[choice]
n_hours = st.sidebar.slider(t("how_long"), 1, 24, preset_hours)
kwh = st.sidebar.number_input(t("how_much"), 0.1, 100.0, preset_kwh, 0.5)

st.sidebar.divider()
st.sidebar.header(t("data"))
retrain = st.sidebar.checkbox(t("retrain"), value=False)
if st.sidebar.button(t("update")):
    update_data(retrain)

# ---------------------------------------------------------------- first run
st.title("⚡ Strom-Timing")
st.caption(t("subtitle"))

if not DB_PATH.exists() or not MODEL_PATH.exists():
    st.info(t("no_data"))
    if st.button(t("first_run")):
        update_data(retrain=True)
    st.stop()

# ---------------------------------------------------------------- main
tab_best, tab_homes, tab_insights, tab_model = st.tabs(
    [t("tab_best"), t("tab_homes"), t("tab_insights"), t("tab_model")])

results = cached_days()
if not results:
    st.error(t("no_forecast"))
    st.stop()

with tab_best:
    labels = [(t("tomorrow") + ", " if i == 0 else "") + day_name(r["date"]) for i, r in enumerate(results)]
    picked = st.radio(t("which_day"), labels, horizontal=True)
    result = results[labels.index(picked)]
    prices = result["prices"]                     # EUR/MWh
    cents = prices / 10                           # 1 EUR/MWh = 0.1 ct/kWh

    if result["data_is_old"]:
        st.warning(t("old_data", day=f"{result['last_data_day']:%d.%m.%Y}"))
    if result["source"] == "official":
        st.success(t("official", day=day_name(result["date"])))
    else:
        st.info(t("forecast", day=day_name(result["date"]), model=result["model_name"]))

    # negative-price alert
    negative = prices[prices < 0]
    if len(negative) > 0:
        hours = ", ".join(f"{ts:%H}:00" for ts in negative.index)
        st.error(t("negative", n=len(negative), hours=hours))

    n_hours = min(n_hours, len(prices))          # a day has 23-25 hours
    start, end, best_avg = best_window(prices, n_hours)
    _, _, worst_avg = worst_window(prices, n_hours)
    saving_eur = (worst_avg - best_avg) / 1000 * kwh   # EUR/MWh -> EUR/kWh

    c1, c2, c3 = st.columns(3)
    c1.metric(t("best_start"), f"{start:%H:%M}")
    c1.caption(t("runs_until", end=f"{end:%H:%M}", n=n_hours))
    c2.metric(t("avg_window"), f"{best_avg / 10:.1f} ct/kWh")
    c2.caption(t("worst_window", n=n_hours, price=f"{worst_avg / 10:.1f} ct/kWh"))
    c3.metric(t("saving"), f"{saving_eur:.2f} €")
    c3.caption(t("for_kwh", kwh=f"{kwh:g}"))

    chart_df = pd.DataFrame({
        "Hour": [ts.strftime("%H:%M") for ts in prices.index],
        "ct/kWh": cents.round(2).to_numpy(),
        "Recommended": [start <= ts < end for ts in prices.index],
    })
    bars = alt.Chart(chart_df).mark_bar().encode(
        x=alt.X("Hour:O", sort=None, title=t("hour_axis")),
        y=alt.Y("ct/kWh:Q", title=t("price_axis")),
        color=alt.condition("datum.Recommended", alt.value("#2a9d8f"), alt.value("#c9ced6")),
        tooltip=["Hour", "ct/kWh"],
    )
    layers = bars
    if result["official"] is not None and not result["model_saw_day"]:
        compare = pd.DataFrame({"Hour": chart_df["Hour"],
                                "Forecast (ct/kWh)": (result["forecast"] / 10).round(2).to_numpy()})
        line = alt.Chart(compare).mark_line(color="#e76f51", point=True).encode(
            x=alt.X("Hour:O", sort=None), y="Forecast (ct/kWh):Q",
            tooltip=["Hour", "Forecast (ct/kWh)"])
        layers = bars + line
        st.caption(t("orange"))
    show_chart(layers.properties(height=380))
    st.caption(t("wholesale_note"))

with tab_homes:
    # 1) yearly savings from src/households.py
    st.subheader(t("homes_title"))
    st.caption(t("homes_intro"))
    savings_file = REPORTS_DIR / "household_savings.csv"
    if savings_file.exists():
        savings = pd.read_csv(savings_file)
        savings["profile"] = [PROFILES[k][f"name_{lang}"] for k in savings["key"]]
        savings = savings.rename(columns={
            "profile": t("profile"), "kwh_per_year": t("kwh_year"), "fixed_eur": t("fixed"),
            "dynamic_no_planning_eur": t("no_planning"), "dynamic_smart_eur": t("smart"),
            "dynamic_perfect_eur": t("perfect"), "saving_vs_fixed_eur": t("vs_fixed"),
            "saving_from_planning_eur": t("from_planning"),
        }).drop(columns=["key", "smart_avg_ct_per_kwh"])
        st.dataframe(savings, hide_index=True)
    else:
        st.info(t("no_savings"))

    # 2) tomorrow's plan for each household
    tomorrow = results[0]
    st.subheader(t("plan_title", day=day_name(tomorrow["date"])))
    st.caption(t("plan_caption"))
    day_hours = tomorrow["prices"].index.hour.to_numpy()
    price_ct = dynamic_price_ct(tomorrow["prices"])
    for col, (key, profile) in zip(st.columns(len(PROFILES)), PROFILES.items()):
        temps = tomorrow["temps"].ffill().bfill().to_numpy()
        need = day_usage(profile, day_hours, temps)
        planned = plan_cheapest(tomorrow["prices"], need["flex"], need["room"])
        used_hours = [f"{h:02d}" for h, k in zip(day_hours, planned) if k > 0.01]
        col.markdown(f"**{profile[f'name_{lang}']}**")
        col.metric(t("flex_kwh"), f"{need['flex']:.1f} kWh")
        col.write(f"{t('plan_hours')}: {', '.join(used_hours)} h")
        col.metric(t("cost_plan"), f"{(planned * price_ct).sum() / 100:.2f} €",
                   delta=f"{((planned - need['usual']) * price_ct).sum() / 100:.2f} €", delta_color="inverse")
        col.caption(f"{t('cost_usual')}: {(need['usual'] * price_ct).sum() / 100:.2f} €")

with tab_insights:
    history, renewables = cached_history()
    st.subheader(t("cheapest"))
    profile = analysis.hourly_profile(history).rename(
        columns={"Weekday": t("weekday"), "Weekend": t("weekend")})
    profile = profile.reset_index().melt(id_vars="hour", var_name="day_type", value_name="EUR/MWh")
    profile_chart = alt.Chart(profile).mark_line(point=True).encode(
        x=alt.X("hour:Q", title=t("hour_of_day"), scale=alt.Scale(domain=[0, 23]), axis=alt.Axis(tickCount=24)),
        y=alt.Y("EUR/MWh:Q", title=t("avg_price")),
        color=alt.Color("day_type:N", title=t("day_type"),
                        scale=alt.Scale(domain=[t("weekday"), t("weekend")], range=["#e76f51", "#2a9d8f"])),
        tooltip=["hour", "day_type", alt.Tooltip("EUR/MWh:Q", format=".1f")],
    ).properties(height=350)
    show_chart(profile_chart)
    st.caption(t("midday"))

    st.subheader(t("renewables"))
    st.dataframe(renewables, hide_index=True)

    st.subheader(t("neg_month"))
    st.bar_chart(analysis.negative_hours_by_month(history))
    st.caption(t("neg_caption"))

with tab_model:
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text())
        st.write(t("best_model", model=metrics["best_model"],
                   start=metrics["test_period"][0], end=metrics["test_period"][1]))
        table = pd.DataFrame(metrics["results"]).sort_values("MAE")
        table["cheapest_hour_hit_rate"] = (table["cheapest_hour_hit_rate"] * 100).round(1).astype(str) + " %"
        st.dataframe(table, hide_index=True)
        st.caption(t("metrics_caption"))
        if "mae_by_season" in metrics:
            st.subheader(t("err_season"))
            seasons = pd.DataFrame(metrics["mae_by_season"])
            if lang == "de":
                seasons["season"] = seasons["season"].map(SEASONS_DE)
            st.dataframe(seasons, hide_index=True)
    for name in ["error_by_hour.png", "forecast_vs_actual.png"]:
        if (FIGURES_DIR / name).exists():
            st.image(str(FIGURES_DIR / name))
