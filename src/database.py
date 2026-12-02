"""Everything that talks to the SQLite database.

Design:
- ONE table `measurements` in "long" format: (series, ts_utc, value)
  e.g. ("price", 1735689600000, 87.3)
- ONE view `hourly` in "wide" format: one row per hour, one column per series.
  The view is built with SQL (CASE WHEN ... GROUP BY), so the pivot happens
  inside the database.
"""
import sqlite3

import pandas as pd

from src.config import DB_PATH, SERIES, TIMEZONE, WEATHER_SERIES

SCHEMA = """
CREATE TABLE IF NOT EXISTS measurements (
    series  TEXT    NOT NULL,   -- e.g. 'price', 'solar'
    ts_utc  INTEGER NOT NULL,   -- start of the hour, milliseconds since 1970 (UTC)
    value   REAL    NOT NULL,
    PRIMARY KEY (series, ts_utc)  -- the same hour can't be stored twice
);
"""


def _hourly_view_sql() -> str:
    """Build the SQL for the wide `hourly` view from the SERIES config."""
    columns = ",\n    ".join(
        f"MAX(CASE WHEN series = '{name}' THEN value END) AS {name}"
        for name in [*SERIES, *WEATHER_SERIES]
    )
    # DROP + CREATE so the view always matches the current config
    return f"""
DROP VIEW IF EXISTS hourly;
CREATE VIEW hourly AS
SELECT
    ts_utc,
    {columns}
FROM measurements
GROUP BY ts_utc;
"""


def get_connection(db_path=DB_PATH) -> sqlite3.Connection:
    """Open (and if needed create) the database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    conn.executescript(_hourly_view_sql())
    return conn


def upsert_measurements(conn, series: str, rows) -> int:
    """Insert rows [(ts_utc, value), ...]. Existing hours are overwritten
    (INSERT OR REPLACE), so running the download twice never creates duplicates."""
    data = [(series, int(ts), float(v)) for ts, v in rows if v is not None]
    conn.executemany(
        "INSERT OR REPLACE INTO measurements (series, ts_utc, value) VALUES (?, ?, ?)",
        data,
    )
    conn.commit()
    return len(data)


def last_timestamp(conn, series: str):
    """Latest stored hour for a series (ms UTC), or None if nothing is stored yet."""
    row = conn.execute(
        "SELECT MAX(ts_utc) FROM measurements WHERE series = ?", (series,)
    ).fetchone()
    return row[0]


def load_hourly(conn) -> pd.DataFrame:
    """Read the `hourly` view into pandas, indexed by German local time."""
    df = pd.read_sql_query("SELECT * FROM hourly ORDER BY ts_utc", conn)
    df["time"] = pd.to_datetime(df["ts_utc"], unit="ms", utc=True).dt.tz_convert(TIMEZONE)
    df = df.set_index("time").drop(columns="ts_utc")
    # derived columns
    df["wind"] = df["wind_onshore"].fillna(0) + df["wind_offshore"].fillna(0)
    df["renewable_share"] = (df["solar"].fillna(0) + df["wind"]) / df["load"]
    return df


def missing_hours(conn, series: str) -> pd.DatetimeIndex:
    """Hours between the first and last stored value that have no value."""
    ts = pd.read_sql_query(
        "SELECT ts_utc FROM measurements WHERE series = ? ORDER BY ts_utc", conn, params=(series,)
    )["ts_utc"]
    if ts.empty:
        return pd.DatetimeIndex([])
    stored = pd.to_datetime(ts, unit="ms", utc=True)
    expected = pd.date_range(stored.min(), stored.max(), freq="h")
    return expected.difference(pd.DatetimeIndex(stored)).tz_convert(TIMEZONE)


def table_summary(conn) -> pd.DataFrame:
    """How many hours of each series do we have, and from when to when?"""
    return pd.read_sql_query(
        """
        SELECT series,
               COUNT(*)                                       AS hours,
               datetime(MIN(ts_utc) / 1000, 'unixepoch')      AS first_hour_utc,
               datetime(MAX(ts_utc) / 1000, 'unixepoch')      AS last_hour_utc
        FROM measurements
        GROUP BY series
        ORDER BY series
        """,
        conn,
    )
