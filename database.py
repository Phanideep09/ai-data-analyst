"""
database.py — Universal database engine.

Creates SQLite tables from cleaned DataFrames, auto-detects primary keys,
and provides a simple query interface. Fully offline (SQLite is local-file
based, no server needed).
"""

import re
import sqlite3
from pathlib import Path

import pandas as pd


def detect_primary_key(df: pd.DataFrame) -> str | None:
    """Guess the primary key column: prefers an *_id / id-named column that's
    fully unique and non-null; falls back to any fully unique column."""
    id_pattern = re.compile(r"(^id$|_id$|^id_)", re.IGNORECASE)
    candidates = [col for col in df.columns if id_pattern.search(col)]

    for col in candidates:
        if df[col].is_unique and df[col].notna().all():
            return col

    # Fall back to any fully unique, fully non-null column
    for col in df.columns:
        if df[col].is_unique and df[col].notna().all():
            return col

    return None


def create_table(df: pd.DataFrame, table_name: str, db_path: str) -> dict:
    """
    Create (or replace) a SQLite table from a cleaned DataFrame.

    Returns metadata: {table_name, row_count, columns, primary_key}
    """
    safe_name = re.sub(r"[^a-zA-Z0-9_]", "_", table_name)
    conn = sqlite3.connect(db_path)
    try:
        df.to_sql(safe_name, conn, if_exists="replace", index=False)

        primary_key = detect_primary_key(df)
        if primary_key:
            safe_col = re.sub(r"[^a-zA-Z0-9_]", "_", primary_key)
            try:
                conn.execute(f'CREATE UNIQUE INDEX IF NOT EXISTS idx_{safe_name}_{safe_col} '
                             f'ON "{safe_name}" ("{primary_key}")')
            except sqlite3.OperationalError:
                pass  # index creation is best-effort, not critical

        conn.commit()
    finally:
        conn.close()

    return {
        "table_name": safe_name,
        "row_count": df.shape[0],
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "primary_key": primary_key,
    }


def get_schema(db_path: str) -> dict:
    """Return {table_name: [(col_name, col_type), ...]} for all tables in the DB."""
    conn = sqlite3.connect(db_path)
    try:
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        schema = {}
        for (table_name,) in tables:
            cols = conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()
            schema[table_name] = [(col[1], col[2]) for col in cols]  # (name, type)
        return schema
    finally:
        conn.close()


class UnsafeQueryError(ValueError):
    """Raised when SQL is anything other than a single read-only SELECT."""


_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex|truncate)\b",
    re.IGNORECASE)


def validate_select(sql: str) -> str:
    """Allow exactly one SELECT (or WITH ... SELECT) statement. Defence in depth:
    the connection is also opened read-only, so this check is a second lock, not the only one."""
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise UnsafeQueryError("Empty query.")
    # a ';' inside a quoted literal is fine ('a;b'); outside one it means a second statement
    outside_quotes = re.sub(r"'(?:[^']|'')*'", "''", cleaned)
    outside_quotes = re.sub(r'"(?:[^"]|"")*"', '""', outside_quotes)
    if ";" in outside_quotes:
        raise UnsafeQueryError("Only a single statement is allowed.")
    if not re.match(r"^(select|with)\b", outside_quotes, re.IGNORECASE):
        raise UnsafeQueryError("Only SELECT queries are allowed.")
    if _FORBIDDEN.search(outside_quotes):
        raise UnsafeQueryError("Query contains a write or admin keyword.")
    return cleaned


def _connect_readonly(db_path: str) -> sqlite3.Connection:
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.execute("PRAGMA query_only = ON")
    return conn


def run_query(db_path: str, sql: str) -> pd.DataFrame:
    """Execute a validated, read-only SELECT and return the result as a DataFrame.

    Two independent safeguards: validate_select() rejects anything but one SELECT,
    and the connection itself is opened read-only (mode=ro + query_only), so even a
    query that slipped past validation could not modify the database."""
    safe_sql = validate_select(sql)
    conn = _connect_readonly(db_path)
    try:
        return pd.read_sql_query(safe_sql, conn)
    finally:
        conn.close()


def get_sample_values(db_path: str, table_name: str, column_name: str, limit: int = 20) -> list:
    """Get distinct sample values from a column — used by the NLP engine to
    match user-mentioned values (e.g. 'New York') against actual data."""
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            f'SELECT DISTINCT "{column_name}" FROM "{table_name}" '
            f'WHERE "{column_name}" IS NOT NULL LIMIT {limit}'
        ).fetchall()
        return [r[0] for r in rows]
    finally:
        conn.close()
