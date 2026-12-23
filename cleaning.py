"""
cleaning.py — Intelligent data cleaning & transformation engine.

Automatically detects and fixes common data quality issues, and produces
a detailed before/after report of everything it did. Fully offline.
"""

import pandas as pd
import numpy as np
import re
from dataclasses import dataclass, field


@dataclass
class CleaningOperation:
    severity: str  # HIGH, MED, LOW, INFO
    description: str


@dataclass
class CleaningReport:
    rows_before: int
    cols_before: int
    rows_after: int = 0
    cols_after: int = 0
    quality_before: float = 0.0
    quality_after: float = 0.0
    operations: list = field(default_factory=list)
    missing_before: int = 0
    missing_after: int = 0
    duplicates_removed: int = 0
    memory_before_mb: float = 0.0
    memory_after_mb: float = 0.0

    def add(self, severity: str, description: str):
        self.operations.append(CleaningOperation(severity, description))

    def to_dict(self):
        return {
            "rows_before": self.rows_before,
            "cols_before": self.cols_before,
            "rows_after": self.rows_after,
            "cols_after": self.cols_after,
            "quality_before": round(self.quality_before, 1),
            "quality_after": round(self.quality_after, 1),
            "missing_before": self.missing_before,
            "missing_after": self.missing_after,
            "duplicates_removed": self.duplicates_removed,
            "memory_before_mb": round(self.memory_before_mb, 2),
            "memory_after_mb": round(self.memory_after_mb, 2),
            "operations": [{"severity": op.severity, "description": op.description}
                            for op in self.operations],
        }


def compute_quality_score(df: pd.DataFrame) -> float:
    """
    Quality score (0-100) based on:
    - Completeness: fraction of non-null cells
    - Uniqueness: fraction of non-duplicate rows
    - Validity: fraction of columns with a consistent, non-object-catchall dtype
    """
    if df.shape[0] == 0 or df.shape[1] == 0:
        return 0.0

    total_cells = df.shape[0] * df.shape[1]
    completeness = 1 - (df.isnull().sum().sum() / total_cells)

    n_rows = df.shape[0]
    uniqueness = 1 - (df.duplicated().sum() / n_rows) if n_rows > 0 else 1

    # Validity: numeric/datetime/bool columns count as "valid typed",
    # object columns with highly consistent value patterns still count partially.
    valid_cols = 0
    for col in df.columns:
        dtype = df[col].dtype
        if pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_datetime64_any_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
            valid_cols += 1
        else:
            valid_cols += 0.7  # text columns aren't "invalid", just not strongly typed
    validity = valid_cols / df.shape[1]

    score = (completeness * 0.4 + uniqueness * 0.3 + validity * 0.3) * 100
    return max(0.0, min(100.0, score))


IDENTIFIER_NAME_PATTERN = re.compile(
    r"(zip|postal|phone|ssn|social.?security|account.?(no|num|number)|"
    r"routing|iban|swift|pin.?code)", re.IGNORECASE
)


def _has_meaningful_leading_zeros(series: pd.Series) -> bool:
    """True if converting to a number would silently destroy a leading zero,
    e.g. a zip code '02134' becoming 2134. Such columns are identifiers, not
    quantities, and should never be auto-converted to numeric."""
    sample = series.dropna().astype(str).str.strip()
    for val in sample.head(200):  # sampling is enough to catch the pattern
        if len(val) > 1 and val[0] == "0" and val.replace(".", "", 1).isdigit():
            return True
    return False


def _try_convert_numeric(series: pd.Series, column_name: str = "") -> pd.Series:
    """Attempt to convert a text column to numeric if most values qualify —
    but never for identifier-like columns (zip codes, phone numbers, etc.)
    where numeric conversion would destroy meaning (leading zeros) or where
    the column is clearly an identifier by name, not a quantity."""
    if IDENTIFIER_NAME_PATTERN.search(column_name):
        return series
    if _has_meaningful_leading_zeros(series):
        return series

    cleaned = series.astype(str).str.replace(",", "", regex=False).str.strip()
    converted = pd.to_numeric(cleaned, errors="coerce")
    non_null_original = series.notna().sum()
    if non_null_original == 0:
        return series
    success_rate = converted.notna().sum() / non_null_original
    if success_rate >= 0.9:
        return converted
    return series


def _try_convert_datetime(series: pd.Series) -> pd.Series:
    """Attempt to convert a text column to datetime if most values qualify."""
    converted = pd.to_datetime(series, errors="coerce", format="mixed")
    non_null_original = series.notna().sum()
    if non_null_original == 0:
        return series
    success_rate = converted.notna().sum() / non_null_original
    if success_rate >= 0.9:
        return converted
    return series


NULL_LIKE_STRINGS = {"", "na", "n/a", "null", "none", "nan", "-", "--", "unknown", "?"}


def clean_data(df: pd.DataFrame, outlier_strategy: str = "clip") -> tuple[pd.DataFrame, CleaningReport]:
    """
    Run the full automated cleaning pipeline on a DataFrame.

    Returns (cleaned_df, report).
    """
    report = CleaningReport(
        rows_before=df.shape[0],
        cols_before=df.shape[1],
        memory_before_mb=df.memory_usage(deep=True).sum() / 1_000_000,
    )
    report.missing_before = int(df.isnull().sum().sum())
    report.quality_before = compute_quality_score(df)

    work = df.copy()

    # 1. Normalize null-like string values to actual NaN
    for col in work.select_dtypes(include=["object", "str"]).columns:
        mask = work[col].astype(str).str.strip().str.lower().isin(NULL_LIKE_STRINGS)
        n_affected = mask.sum()
        if n_affected > 0:
            work.loc[mask, col] = np.nan

    # 2. Trim whitespace on all text columns
    trimmed_cols = []
    for col in work.select_dtypes(include=["object", "str"]).columns:
        before = work[col].copy()
        work[col] = work[col].apply(lambda x: re.sub(r"\s+", " ", x.strip()) if isinstance(x, str) else x)
        if not before.equals(work[col]):
            trimmed_cols.append(col)
    if trimmed_cols:
        report.add("LOW", f"Whitespace trimmed: {len(trimmed_cols)} text column(s) ({', '.join(trimmed_cols)})")

    # 3. Drop fully empty columns
    empty_cols = [col for col in work.columns if work[col].isnull().all()]
    if empty_cols:
        work = work.drop(columns=empty_cols)
        report.add("HIGH", f"Dropped fully empty column(s): {', '.join(empty_cols)}")

    # 4. Drop sparse columns (>70% missing)
    sparse_cols = []
    for col in work.columns:
        missing_frac = work[col].isnull().mean()
        if missing_frac > 0.7:
            sparse_cols.append((col, round(missing_frac * 100)))
    if sparse_cols:
        work = work.drop(columns=[c for c, _ in sparse_cols])
        for col, pct in sparse_cols:
            report.add("HIGH", f"Dropped sparse column '{col}' ({pct}% missing)")

    # 5. Drop fully empty rows
    n_before_empty_rows = work.shape[0]
    work = work.dropna(how="all")
    n_dropped_empty = n_before_empty_rows - work.shape[0]
    if n_dropped_empty > 0:
        report.add("MED", f"Dropped {n_dropped_empty} fully empty row(s)")

    # 6. Type inference and conversion (numeric, then datetime, for remaining object columns)
    for col in work.select_dtypes(include=["object", "str"]).columns:
        original = work[col]
        numeric_attempt = _try_convert_numeric(original, column_name=col)
        if not numeric_attempt.equals(original) and pd.api.types.is_numeric_dtype(numeric_attempt):
            work[col] = numeric_attempt
            report.add("MED", f"Type conversion: '{col}' → numeric")
            continue
        datetime_attempt = _try_convert_datetime(original)
        if pd.api.types.is_datetime64_any_dtype(datetime_attempt):
            work[col] = datetime_attempt
            report.add("MED", f"Type conversion: '{col}' → datetime")

    # 7. Standardize casing for likely categorical text columns (low cardinality).
    # Acronym-like values (all-uppercase, short) are preserved as-is rather than
    # title-cased, so "HR" stays "HR" instead of becoming "Hr".
    def _is_acronym(x):
        letters = [ch for ch in x if ch.isalpha()]
        return len(letters) > 0 and all(ch.isupper() for ch in letters) and len(x) <= 5

    def _canonical_casing(values) -> dict:
        """Map every case-variant of a value to ONE canonical form. Decided per
        column, not per value: if any variant is an acronym ('ER'), all variants
        ('er', 'Er') become that acronym — otherwise 'er' would be title-cased to
        'Er' and one category would silently split in two."""
        groups = {}
        for v in values:
            if isinstance(v, str) and v != "":
                groups.setdefault(v.lower(), []).append(v)
        mapping = {}
        for variants in groups.values():
            acronym = next((v for v in variants if _is_acronym(v)), None)
            canonical = acronym if acronym is not None else variants[0].title()
            for v in variants:
                mapping[v] = canonical
        return mapping

    for col in work.select_dtypes(include=["object", "str"]).columns:
        n_unique = work[col].nunique(dropna=True)
        if 0 < n_unique <= max(20, int(work.shape[0] * 0.2)):
            before = work[col].copy()
            mapping = _canonical_casing(work[col].dropna().unique())
            work[col] = work[col].map(lambda x: mapping.get(x, x) if isinstance(x, str) else x)
            if not before.equals(work[col]):
                report.add("LOW", f"Standardized casing: '{col}' → title case")

    # 8. Deduplicate exact duplicate rows
    n_before_dedup = work.shape[0]
    work = work.drop_duplicates()
    n_dupes = n_before_dedup - work.shape[0]
    if n_dupes > 0:
        report.add("HIGH", f"Deduplication: {n_dupes} duplicate row(s) removed")
    report.duplicates_removed = n_dupes

    # 9. Missing value imputation
    for col in work.columns:
        n_missing = work[col].isnull().sum()
        if n_missing == 0:
            continue
        if pd.api.types.is_numeric_dtype(work[col]):
            median_val = work[col].median()
            work[col] = work[col].fillna(median_val)
            report.add("MED", f"Imputed '{col}': {n_missing} missing value(s) filled with median ({round(median_val, 2)})")
        elif pd.api.types.is_datetime64_any_dtype(work[col]):
            work[col] = work[col].ffill()
            report.add("MED", f"Imputed '{col}': {n_missing} missing value(s) forward-filled")
        else:
            mode_series = work[col].mode()
            if len(mode_series) > 0:
                fill_val = mode_series[0]
                work[col] = work[col].fillna(fill_val)
                report.add("MED", f"Imputed '{col}': {n_missing} missing value(s) filled with mode ('{fill_val}')")

    # 10. Outlier handling on numeric columns (IQR method) — skip identifier-like
    # columns (zip codes, IDs, phone numbers), since clipping an identifier to
    # a statistical bound produces meaningless values.
    ID_LIKE_PATTERN = re.compile(r"(^id$|_id$|^id_|zip|postal|phone|ssn|code)", re.IGNORECASE)
    for col in work.select_dtypes(include=[np.number]).columns:
        if ID_LIKE_PATTERN.search(col):
            continue
        q1 = work[col].quantile(0.25)
        q3 = work[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_outliers = ((work[col] < lower) | (work[col] > upper)).sum()
        if n_outliers > 0:
            if outlier_strategy == "clip":
                work[col] = work[col].clip(lower, upper)
                report.add("MED", f"Outlier treatment: '{col}' — {n_outliers} value(s) clipped to [{round(lower,2)}, {round(upper,2)}]")
            else:
                report.add("INFO", f"Outlier flagged (not treated): '{col}' — {n_outliers} value(s) outside [{round(lower,2)}, {round(upper,2)}]")

    # 11. Flag likely ID columns (informational only)
    for col in work.columns:
        if work[col].nunique() == work.shape[0] and work.shape[0] > 0:
            if re.search(r"(^id$|_id$|^id_|code)", col, re.IGNORECASE):
                report.add("INFO", f"ID column flagged: '{col}' (unique identifier)")

    report.rows_after = work.shape[0]
    report.cols_after = work.shape[1]
    report.missing_after = int(work.isnull().sum().sum())
    report.memory_after_mb = work.memory_usage(deep=True).sum() / 1_000_000
    report.quality_after = compute_quality_score(work)

    return work, report
