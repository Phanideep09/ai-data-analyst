"""
ingestion.py — Universal data ingestion engine.

Handles CSV, TSV, Excel (multi-sheet), and JSON files with automatic
encoding and delimiter detection. Fully offline — no external services.
"""

import pandas as pd
import json
import io
from pathlib import Path

try:
    import chardet
    HAS_CHARDET = True
except ImportError:
    HAS_CHARDET = False


def detect_encoding(raw_bytes: bytes) -> str:
    """Detect file encoding, falling back to utf-8 if chardet isn't available
    or confidence is too low to trust."""
    if not HAS_CHARDET:
        return "utf-8"
    result = chardet.detect(raw_bytes[:100_000])  # sample first 100KB for speed
    encoding = result.get("encoding") or "utf-8"
    confidence = result.get("confidence") or 0
    if confidence < 0.5:
        return "utf-8"
    return encoding


def detect_delimiter(sample_text: str) -> str:
    """Guess the delimiter for a CSV-like file by counting candidate
    delimiters in the first line and picking the most frequent one."""
    first_line = sample_text.split("\n")[0]
    candidates = {",": 0, ";": 0, "\t": 0, "|": 0}
    for delim in candidates:
        candidates[delim] = first_line.count(delim)
    best = max(candidates, key=candidates.get)
    return best if candidates[best] > 0 else ","


def load_file(file_path: str, sheet_name=None) -> dict:
    """
    Load a file into one or more pandas DataFrames.

    Returns a dict: {table_name: DataFrame}
    - CSV/TSV/JSON return a single entry, keyed by the file's stem name.
    - Excel returns one entry per sheet (or just the requested sheet).
    """
    path = Path(file_path)
    suffix = path.suffix.lower()
    stem = path.stem

    if suffix in (".csv", ".tsv", ".txt"):
        with open(path, "rb") as f:
            raw = f.read()
        encoding = detect_encoding(raw)
        text_sample = raw[:5000].decode(encoding, errors="replace")
        delimiter = "\t" if suffix == ".tsv" else detect_delimiter(text_sample)

        df = pd.read_csv(path, encoding=encoding, sep=delimiter, engine="python",
                          on_bad_lines="warn")
        return {stem: df}

    elif suffix in (".xlsx", ".xls", ".xlsm"):
        excel_file = pd.ExcelFile(path)
        sheets_to_load = [sheet_name] if sheet_name else excel_file.sheet_names
        result = {}
        for sheet in sheets_to_load:
            result[sheet] = excel_file.parse(sheet)
        return result

    elif suffix == ".json":
        with open(path, "rb") as f:
            raw = f.read()
        encoding = detect_encoding(raw)
        data = json.loads(raw.decode(encoding, errors="replace"))
        # Handle both a flat list of records and a dict of tables
        if isinstance(data, list):
            return {stem: pd.json_normalize(data)}
        elif isinstance(data, dict):
            # If it looks like {table_name: [records]}, treat as multi-table
            if all(isinstance(v, list) for v in data.values()):
                return {k: pd.json_normalize(v) for k, v in data.items()}
            return {stem: pd.json_normalize(data)}
        else:
            raise ValueError("Unsupported JSON structure")

    else:
        raise ValueError(f"Unsupported file type: {suffix}")


def get_sheet_names(file_path: str) -> list:
    """For Excel files, list available sheets without loading all of them."""
    path = Path(file_path)
    if path.suffix.lower() in (".xlsx", ".xls", ".xlsm"):
        return pd.ExcelFile(path).sheet_names
    return []


def preview(df: pd.DataFrame, n: int = 10) -> dict:
    """Generate a quick preview summary for display before full processing."""
    return {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "head": df.head(n),
        "missing_per_column": df.isnull().sum().to_dict(),
        "memory_usage_mb": round(df.memory_usage(deep=True).sum() / 1_000_000, 2),
    }
