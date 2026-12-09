"""Step 2: run the SQL queries in sql/price_patterns.sql and save the results.

Run:  python -m src.sql_queries
Prints every result and saves it as a CSV file in reports/sql/.

Why a `calendar` table?
SMARD timestamps are in UTC. German time is UTC+1 in winter and UTC+2 in summer.
SQLite has no built-in time zones, so pandas converts each hour to German time
once and we store the result in a small lookup table. The SQL queries then JOIN
on it, so "hour 13" really means 13:00 German time all year round.
"""
import pandas as pd

from src.config import REPORTS_DIR, ROOT, TIMEZONE
from src.database import get_connection

SQL_FILE = ROOT / "sql" / "price_patterns.sql"
OUTPUT_DIR = REPORTS_DIR / "sql"


def build_calendar_table(conn) -> int:
    """Create (or refresh) the calendar table: one row per hour in the database."""
    ts = pd.read_sql_query("SELECT DISTINCT ts_utc FROM measurements ORDER BY ts_utc", conn)["ts_utc"]
    local = pd.to_datetime(ts, unit="ms", utc=True).dt.tz_convert(TIMEZONE)

    calendar = pd.DataFrame({
        "ts_utc": ts,
        "local_date": local.dt.strftime("%Y-%m-%d"),
        "local_hour": local.dt.hour,
        "weekday_nr": local.dt.day_of_week,  # 0 = Monday
        "weekday": local.dt.day_name(),
        "year_month": local.dt.strftime("%Y-%m"),
    })
    # replace the whole table each time, it only takes a second
    calendar.to_sql("calendar", conn, if_exists="replace", index=False)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_calendar_ts ON calendar (ts_utc)")
    conn.commit()
    return len(calendar)


def read_queries(path=SQL_FILE) -> dict[str, str]:
    """Split the .sql file into {query name: SQL text} using the '-- name:' lines."""
    queries = {}
    name = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("-- name:"):
            name = line.split(":", 1)[1].strip()
            queries[name] = ""
        elif name is not None:
            queries[name] += line + "\n"
    return queries


def run() -> None:
    conn = get_connection()
    rows = build_calendar_table(conn)
    print(f"calendar table: {rows} hours\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, sql in read_queries().items():
        result = pd.read_sql_query(sql, conn)
        result.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)
        print(f"=== {name} ({len(result)} rows) ===")
        print(result.to_string(index=False, max_rows=14))
        print()
    conn.close()
    print(f"Saved CSV files -> {OUTPUT_DIR}")


if __name__ == "__main__":
    run()
