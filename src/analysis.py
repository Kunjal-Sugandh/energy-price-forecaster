"""Step 2 of the pipeline: analyse the data with SQL + pandas.

Run:  python -m src.analysis
Creates charts in reports/figures/ and a summary in reports/findings.md.

Questions we answer:
1. When is electricity cheapest (hour of day, weekday vs weekend)?
2. How do solar and wind push prices down?
3. How often do prices go negative, and is it getting more common?
"""
import matplotlib

matplotlib.use("Agg")  # draw charts into files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, REPORTS_DIR
from src.database import get_connection, load_hourly

# ---------------------------------------------------------------------------
# Part A: questions answered directly with SQL
# ---------------------------------------------------------------------------
SQL_YEARLY = """
-- '+1 hour' shifts UTC to German winter time (good enough to group by year)
SELECT strftime('%Y', ts_utc / 1000, 'unixepoch', '+1 hour') AS year,
       COUNT(price)                                 AS hours,
       ROUND(AVG(price), 2)                         AS avg_price,
       ROUND(MIN(price), 2)                         AS min_price,
       ROUND(MAX(price), 2)                         AS max_price,
       SUM(CASE WHEN price < 0 THEN 1 ELSE 0 END)   AS negative_hours
FROM hourly
WHERE price IS NOT NULL
GROUP BY year
ORDER BY year;
"""

SQL_RENEWABLE_BUCKETS = """
SELECT CASE
         WHEN share < 0.25 THEN '1) < 25%'
         WHEN share < 0.50 THEN '2) 25-50%'
         WHEN share < 0.75 THEN '3) 50-75%'
         ELSE                   '4) >= 75%'
       END                                          AS renewable_share,
       COUNT(*)                                     AS hours,
       ROUND(AVG(price), 2)                         AS avg_price,
       ROUND(100.0 * SUM(price < 0) / COUNT(*), 1)  AS pct_negative
FROM (
    SELECT price,
           (COALESCE(solar, 0) + COALESCE(wind_onshore, 0) + COALESCE(wind_offshore, 0))
             / load AS share
    FROM hourly
    WHERE price IS NOT NULL AND load > 0
)
GROUP BY renewable_share
ORDER BY renewable_share;
"""

SQL_CHEAPEST_HOURS = """
SELECT datetime(ts_utc / 1000, 'unixepoch', '+1 hour') AS approx_german_time,
       price
FROM hourly
WHERE price IS NOT NULL
ORDER BY price ASC
LIMIT 10;
"""


def sql_results(conn) -> dict[str, pd.DataFrame]:
    return {
        "yearly": pd.read_sql_query(SQL_YEARLY, conn),
        "renewables": pd.read_sql_query(SQL_RENEWABLE_BUCKETS, conn),
        "cheapest": pd.read_sql_query(SQL_CHEAPEST_HOURS, conn),
    }


# ---------------------------------------------------------------------------
# Part B: questions answered with pandas (easier with real local time)
# ---------------------------------------------------------------------------
def hourly_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Average price per hour of the day, weekdays vs weekends."""
    d = df[["price"]].dropna().copy()
    d["hour"] = d.index.hour
    d["day_type"] = np.where(d.index.day_of_week >= 5, "Weekend", "Weekday")
    return d.pivot_table(index="hour", columns="day_type", values="price", aggfunc="mean")


def negative_hours_by_month(df: pd.DataFrame) -> pd.Series:
    neg = (df["price"] < 0).astype(int)
    return neg.groupby(df.index.strftime("%Y-%m")).sum()


def hour_month_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    d = df[["price"]].dropna().copy()
    d["hour"], d["month"] = d.index.hour, d.index.month
    return d.pivot_table(index="hour", columns="month", values="price", aggfunc="mean")


def price_vs_renewables(df: pd.DataFrame) -> pd.DataFrame:
    d = df[["price", "renewable_share"]].dropna()
    d = d[(d["renewable_share"] > 0) & (d["renewable_share"] < 1.5)]
    bins = pd.cut(d["renewable_share"], bins=[i / 10 for i in range(0, 16)])
    return d.groupby(bins, observed=True)["price"].agg(["mean", "median", "count"])


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def save_charts(df: pd.DataFrame) -> list[str]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    saved = []

    # 1. hourly profile
    fig, ax = plt.subplots(figsize=(9, 4.5))
    hourly_profile(df).plot(ax=ax, marker="o")
    ax.set(title="Average day-ahead price by hour of day",
           xlabel="Hour of day (German time)", ylabel="EUR/MWh")
    ax.set_xticks(range(0, 24, 2)); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "price_by_hour.png", dpi=120); plt.close(fig)
    saved.append("price_by_hour.png")

    # 2. price vs renewable share
    pv = price_vs_renewables(df)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = [f"{int(i.left * 100)}-{int(i.right * 100)}%" for i in pv.index]
    ax.bar(labels, pv["mean"], color="#2a9d8f")
    ax.axhline(0, color="black", lw=0.8)
    ax.set(title="Average price vs. share of solar + wind in consumption",
           xlabel="Solar + wind generation / consumption", ylabel="EUR/MWh")
    ax.tick_params(axis="x", rotation=45); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "price_vs_renewables.png", dpi=120); plt.close(fig)
    saved.append("price_vs_renewables.png")

    # 3. negative hours per month
    neg = negative_hours_by_month(df)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(neg.index, neg.values, color="#e76f51")
    ax.set(title="Hours with negative prices per month", ylabel="Hours")
    step = max(1, len(neg) // 12)
    ax.set_xticks(range(0, len(neg), step)); ax.set_xticklabels(neg.index[::step], rotation=45)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "negative_hours.png", dpi=120); plt.close(fig)
    saved.append("negative_hours.png")

    # 4. heatmap hour x month
    hm = hour_month_heatmap(df)
    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(hm.values, aspect="auto", cmap="RdYlGn_r", origin="lower")
    ax.set(title="Average price by hour and month (green = cheap)",
           xlabel="Month", ylabel="Hour of day")
    ax.set_xticks(range(len(hm.columns))); ax.set_xticklabels(hm.columns)
    ax.set_yticks(range(0, 24, 2))
    fig.colorbar(im, ax=ax, label="EUR/MWh")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "heatmap_hour_month.png", dpi=120); plt.close(fig)
    saved.append("heatmap_hour_month.png")
    return saved


# ---------------------------------------------------------------------------
def to_markdown(table: pd.DataFrame) -> str:
    """Small helper: DataFrame -> markdown table (no extra package needed)."""
    header = "| " + " | ".join(map(str, table.columns)) + " |"
    divider = "|" + "---|" * len(table.columns)
    rows = ["| " + " | ".join(map(str, row)) + " |" for row in table.itertuples(index=False)]
    return "\n".join([header, divider, *rows])


def write_findings(df, results) -> str:
    profile = hourly_profile(df)
    weekday = profile["Weekday"]
    total_hours = df["price"].notna().sum()
    neg_hours = int((df["price"] < 0).sum())
    renew = results["renewables"]

    lines = [
        "# Findings (generated automatically by `python -m src.analysis`)",
        "",
        f"Data: {df['price'].dropna().index.min():%d.%m.%Y} to {df['price'].dropna().index.max():%d.%m.%Y}, "
        f"{total_hours:,} hours of day-ahead prices (DE-LU).",
        "",
        "## 1. When is electricity cheapest?",
        f"- On weekdays the cheapest hour is on average **{weekday.idxmin()}:00** "
        f"({weekday.min():.1f} EUR/MWh), the most expensive is **{weekday.idxmax()}:00** "
        f"({weekday.max():.1f} EUR/MWh).",
        f"- Weekends are on average {profile['Weekday'].mean() - profile['Weekend'].mean():.1f} "
        "EUR/MWh cheaper than weekdays.",
        "",
        "## 2. Solar and wind push prices down",
        to_markdown(renew),
        "",
        "## 3. Negative prices",
        f"- {neg_hours:,} of {total_hours:,} hours "
        f"({100 * neg_hours / total_hours:.1f}%) had a negative price.",
        "",
        to_markdown(results["yearly"]),
        "",
        "## Charts",
        "![Price by hour](figures/price_by_hour.png)",
        "![Price vs renewables](figures/price_vs_renewables.png)",
        "![Negative hours](figures/negative_hours.png)",
        "![Heatmap](figures/heatmap_hour_month.png)",
    ]
    text = "\n".join(lines)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "findings.md").write_text(text, encoding="utf-8")
    return text


def run() -> None:
    conn = get_connection()
    results = sql_results(conn)
    df = load_hourly(conn)
    conn.close()

    if df["price"].dropna().empty:
        raise SystemExit("No data yet - run `python -m src.download` first.")

    for name, table in results.items():
        print(f"\n=== SQL: {name} ===")
        print(table.to_string(index=False))

    saved = save_charts(df)
    write_findings(df, results)
    print(f"\nSaved charts: {', '.join(saved)} -> {FIGURES_DIR}")
    print(f"Saved summary -> {REPORTS_DIR / 'findings.md'}")


if __name__ == "__main__":
    run()
