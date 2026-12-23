"""
insights.py — Automated insight & pattern-detection engine.

Scans a cleaned DataFrame (optionally together with the raw one, so it can
judge what the cleaner changed) and returns a ranked list of plain-English
findings, each with a severity, supporting evidence, and a recommendation.
Fully offline: pandas + numpy only, no ML library and no LLM.

Design principle: **don't cry wolf.** Every "pattern" finding is backed by a
significance test, and the tests are corrected for multiple comparisons
(Bonferroni). Scanning 20 column pairs and reporting the best-looking one is
how you manufacture fake insights; here a result is only reported when it
survives that correction, and when nothing does, the engine says so
explicitly instead of staying silent or inventing something.

Insight types
-------------
 Overview            dataset profile
 Data quality        heavy imputation (and what it distorts), possible
                     duplicate records, constant columns, outliers the
                     cleaner had to clip
 Distribution        skewness, zero-inflation
 Categorical         dominance / imbalance, rare categories, identifier-like
                     columns
 Correlation         significant relationships between measures,
                     near-duplicate columns
 Segmentation        significant differences between groups (permutation test)
 Cohort/Seasonality  the same test across year / month derived from dates
 Temporal            date coverage, trend of a measure over time,
                     unusual years
 Concentration       Pareto-style "few categories drive most of the total"

Statistics used (all implemented here, no scipy):
 - Correlation significance: Fisher z-transform.
 - Group differences: permutation test on between-group sum of squares
   (effect size = eta-squared), seeded for reproducibility.
 - Multiple comparisons: Bonferroni.
"""

import math
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from cleaning import NULL_LIKE_STRINGS

SEVERITIES = ["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"]
_SEVERITY_RANK = {name: len(SEVERITIES) - i for i, name in enumerate(SEVERITIES)}

ID_LIKE = re.compile(r"(^id$|_id$|^id_|zip|postal|phone|ssn|code)", re.IGNORECASE)

ALPHA = 0.05
MAX_MEASURES = 10          # cap pairwise work on very wide tables
MAX_CATEGORICALS = 8
MIN_GROUP_SIZE = 5
MAX_SAMPLE_ROWS = 5_000    # permutation tests run on a random sample above this size (speed);
                           # effects big enough to matter are still found, tiny ones at huge n are not


@dataclass
class Insight:
    category: str
    severity: str                       # CRITICAL / HIGH / MEDIUM / LOW / INFO
    title: str
    message: str
    recommendation: str = ""
    columns: list = field(default_factory=list)
    score: float = 0.0                  # 0-100, used to order within a severity
    evidence: "pd.DataFrame | None" = None


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _fmt(x) -> str:
    if isinstance(x, (int, np.integer)):
        return f"{x:,}"
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:,.2f}" if abs(x) < 1000 else f"{x:,.0f}"


def _pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def _measures(df: pd.DataFrame) -> list:
    """Numeric columns that are real quantities (not IDs, flags or constants)."""
    out = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
            continue
        if ID_LIKE.search(str(c)) or s.nunique(dropna=True) < 2:
            continue
        out.append(c)
    return out


def _is_text(s: pd.Series) -> bool:
    return (not pd.api.types.is_numeric_dtype(s)
            and not pd.api.types.is_datetime64_any_dtype(s)
            and not pd.api.types.is_bool_dtype(s))


def _category_columns(df: pd.DataFrame, max_levels: int = 12) -> list:
    """Low-cardinality text columns usable as segments."""
    out = []
    n = len(df)
    for c in df.columns:
        s = df[c]
        if not _is_text(s) and not pd.api.types.is_bool_dtype(s):
            continue
        k = s.nunique(dropna=True)
        if 2 <= k <= max_levels and k / max(n, 1) <= 0.5:
            out.append(c)
    return out


def _date_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]


def _corr_pvalue(r: float, n: int) -> float:
    """Two-sided p-value for a correlation via the Fisher z-transform."""
    if n < 4:
        return 1.0
    if abs(r) >= 1.0:
        return 0.0
    z = math.atanh(r) * math.sqrt(n - 3)
    return math.erfc(abs(z) / math.sqrt(2))


def _between_ss(codes, y, n_groups, n_g, grand):
    means = np.bincount(codes, weights=y, minlength=n_groups) / n_g
    return float((n_g * (means - grand) ** 2).sum())


def _permutation_test(codes: np.ndarray, y: np.ndarray, n_groups: int,
                      alpha_corrected: float, rng) -> tuple:
    """Permutation test for 'do group means differ?'.

    Returns (p_value, eta_squared). Runs a cheap 1,000-shuffle screen first;
    only if that looks promising does it spend enough shuffles to resolve a
    Bonferroni-corrected threshold."""
    n_g = np.bincount(codes, minlength=n_groups)
    grand = float(y.mean())
    sst = float(((y - grand) ** 2).sum())
    if sst == 0:
        return 1.0, 0.0
    observed = _between_ss(codes, y, n_groups, n_g, grand)
    eta2 = observed / sst

    def run(n_perm):
        ge = 0
        for _ in range(n_perm):
            if _between_ss(codes, rng.permutation(y), n_groups, n_g, grand) >= observed:
                ge += 1
        return (ge + 1) / (n_perm + 1)

    p = run(1000)
    if p > ALPHA:                        # not even nominally significant
        return p, eta2
    needed = int(min(20_000, max(1000, math.ceil(30 / max(alpha_corrected, 1e-6)))))
    if needed > 1000:
        p = run(needed)
    return p, eta2


def _eta_label(eta2: float) -> str:
    if eta2 >= 0.14:
        return "large"
    if eta2 >= 0.06:
        return "medium"
    return "small"


# ---------------------------------------------------------------------------
# Individual insight generators
# ---------------------------------------------------------------------------

def _overview(df, raw) -> list:
    n_rows, n_cols = df.shape
    measures = _measures(df)
    cats = _category_columns(df)
    dates = _date_columns(df)
    profile = pd.DataFrame({
        "column": df.columns,
        "type": [("date" if c in dates else "number" if pd.api.types.is_numeric_dtype(df[c]) else "text")
                 for c in df.columns],
        "distinct": [int(df[c].nunique(dropna=True)) for c in df.columns],
    })
    msg = (f"{n_rows:,} rows × {n_cols} columns: {len(measures)} numeric measure(s), "
           f"{len(cats)} category column(s), {len(dates)} date column(s).")
    if raw is not None and raw.shape[0] != n_rows:
        msg += f" Cleaning removed {raw.shape[0] - n_rows:,} row(s) from the original {raw.shape[0]:,}."
    return [Insight("Overview", "INFO", "Dataset overview", msg,
                    columns=list(df.columns), evidence=profile)]


def _imputation(df, raw) -> list:
    out = []
    if raw is None:
        return out
    for col in df.columns:
        if col not in raw.columns:
            continue
        s = raw[col]
        missing = s.isna()
        if not pd.api.types.is_numeric_dtype(s):
            missing = missing | s.astype(str).str.strip().str.lower().isin(NULL_LIKE_STRINGS)
        rate = float(missing.mean()) if len(s) else 0.0
        if rate < 0.05:
            continue
        severity = ("CRITICAL" if rate >= 0.5 else "HIGH" if rate >= 0.3
                    else "MEDIUM" if rate >= 0.15 else "LOW")
        n_missing = int(missing.sum())
        detail = ""
        if _is_text(df[col]):
            clean_counts = df[col].value_counts(normalize=True)
            top_val, top_after = clean_counts.index[0], float(clean_counts.iloc[0])
            raw_present = s[~missing].astype(str).str.strip().str.title()
            if len(raw_present):
                before = float((raw_present == str(top_val).title()).mean())
                if top_after - before >= 0.02:
                    detail = (f" Filling gaps with the most common value raised '{top_val}' "
                              f"from {_pct(before)} to {_pct(top_after)} of rows — "
                              f"that share is partly manufactured.")
        elif pd.api.types.is_numeric_dtype(df[col]):
            raw_num = pd.to_numeric(s, errors="coerce").dropna()
            if len(raw_num):
                med = df[col].median()
                before = float((raw_num == med).mean())
                after = float((df[col] == med).mean())
                if after - before >= 0.02:
                    detail = (f" Median-filling made {_pct(after)} of rows share the exact value "
                              f"{_fmt(med)} (it was {_pct(before)} before), which flattens "
                              f"the real spread and weakens correlations.")
        out.append(Insight(
            "Data quality", severity,
            f"'{col}' had {_pct(rate)} missing values that were filled in",
            f"{n_missing:,} of {len(s):,} values of '{col}' were missing in the original file "
            f"and were imputed automatically.{detail}",
            "Treat any conclusion about this column as tentative. If possible, recover the "
            "missing values at the source, or re-run the analysis on complete rows only.",
            [col], score=min(100, rate * 150)))
    return out


def _duplicate_records(df) -> list:
    key_cols = [c for c in df.columns if not ID_LIKE.search(str(c))]
    if len(key_cols) < 2 or len(df) == 0:
        return []
    dup_mask = df.duplicated(subset=key_cols, keep=False)
    n_dup = int(dup_mask.sum())
    if n_dup == 0:
        return []
    share = n_dup / len(df)
    severity = "CRITICAL" if share >= 0.10 else "MEDIUM"
    return [Insight(
        "Data quality", severity, "Possible duplicate records with different IDs",
        f"{n_dup:,} rows ({_pct(share)}) are identical on every column except their ID, "
        f"so the same real-world record may have been entered more than once.",
        "Check whether these are genuine repeats (e.g. identical transactions) or double entry. "
        "If double entry, deduplicate on the business key before computing totals.",
        key_cols, score=min(100, share * 300),
        evidence=df[dup_mask].head(20))]


def _constant_columns(df) -> list:
    out = []
    for c in df.columns:
        s = df[c]
        if len(s) < 10:
            continue
        top_share = float(s.value_counts(normalize=True, dropna=False).iloc[0])
        if s.nunique(dropna=True) <= 1 or top_share >= 0.99:
            out.append(Insight(
                "Data quality", "LOW", f"'{c}' carries almost no information",
                f"{_pct(top_share)} of rows have the same value in '{c}'.",
                "Consider dropping it — it can't explain differences between records.",
                [c], score=10))
    return out


def _clipped_outliers(df, raw) -> list:
    out = []
    if raw is None:
        return out
    for c in _measures(df):
        if c not in raw.columns:
            continue
        rv = pd.to_numeric(raw[c], errors="coerce").dropna()
        if len(rv) < 20:
            continue
        q1, q3 = rv.quantile(0.25), rv.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outside = rv[(rv < lo) | (rv > hi)]
        if len(outside) == 0:
            continue
        share = len(outside) / len(rv)
        severity = "MEDIUM" if share >= 0.05 else "LOW"
        out.append(Insight(
            "Data quality", severity, f"'{c}' had {len(outside)} extreme value(s) that were clipped",
            f"In the raw file, {len(outside)} value(s) ({_pct(share)}) fell outside [{_fmt(lo)}, {_fmt(hi)}] "
            f"(the 1.5×IQR fences); the most extreme was {_fmt(float(outside.abs().max()) if (outside < 0).any() else float(outside.max()))}. "
            f"The cleaner capped them at the fences, so totals and averages of '{c}' are lower "
            f"than the raw file would give.",
            "Check whether these are data-entry errors (then clipping is right) or genuine "
            "extremes such as large customers (then clipping hides real signal — re-run with "
            "outlier_strategy='flag').",
            [c], score=min(100, 20 + share * 400)))
    return out


def _distribution(df) -> list:
    out = []
    for c in _measures(df):
        s = df[c].dropna()
        if len(s) < 20:
            continue
        skew = float(s.skew())
        zero_share = float((s == 0).mean())
        if abs(skew) >= 1:
            direction = "right (a long tail of large values)" if skew > 0 else "left (a long tail of small values)"
            out.append(Insight(
                "Distribution", "MEDIUM" if abs(skew) >= 2 else "LOW",
                f"'{c}' is strongly skewed to the {'right' if skew > 0 else 'left'}",
                f"Skewness is {skew:.2f}: the distribution leans {direction}. "
                f"The mean ({_fmt(float(s.mean()))}) and median ({_fmt(float(s.median()))}) differ, "
                f"so the 'average' is not a typical value.",
                "Report the median alongside the mean, and consider a log scale for charts.",
                [c], score=min(100, abs(skew) * 25)))
        if zero_share >= 0.3:
            out.append(Insight(
                "Distribution", "LOW", f"'{c}' is {_pct(zero_share, 0)} zeros",
                f"{_pct(zero_share)} of '{c}' values are exactly 0, which can distort averages.",
                "Decide whether zeros mean 'none' or 'not recorded', and analyse non-zero values separately if needed.",
                [c], score=zero_share * 50))
    return out


def _categorical_balance(df) -> list:
    out = []
    n = len(df)
    for c in df.columns:
        s = df[c]
        if not _is_text(s) or n < 10:
            continue
        k = s.nunique(dropna=True)
        if k / n > 0.9 and k > 10:
            out.append(Insight(
                "Categorical", "INFO", f"'{c}' looks like an identifier or free text",
                f"{k:,} distinct values across {n:,} rows, so grouping by '{c}' won't summarise anything.",
                "Use it as a label, not as a category to group by.", [c], score=0))
            continue
        if not (2 <= k <= 30):
            continue
        shares = s.value_counts(normalize=True)
        top_val, top_share = shares.index[0], float(shares.iloc[0])
        table = shares.rename("share").reset_index()
        table.columns = [c, "share"]
        if top_share >= 0.8:
            out.append(Insight(
                "Categorical", "HIGH", f"'{c}' is dominated by one value",
                f"'{top_val}' accounts for {_pct(top_share)} of rows, leaving little data for "
                f"{'the other value' if k == 2 else f'the other {k - 1} values'}.",
                "Comparisons involving the minority groups will be unreliable; consider stratified sampling for modelling.",
                [c], score=top_share * 100, evidence=table))
        elif top_share >= 0.6:
            out.append(Insight(
                "Categorical", "MEDIUM", f"'{c}' is imbalanced",
                f"'{top_val}' makes up {_pct(top_share)} of rows.",
                "Keep the imbalance in mind when comparing groups or training a model.",
                [c], score=top_share * 80, evidence=table))
        rare = shares[shares < 0.02]
        if k > 3 and len(rare) > 0 and len(rare) < k:
            out.append(Insight(
                "Categorical", "LOW", f"'{c}' has {len(rare)} rare value(s)",
                f"{len(rare)} value(s) each appear in under 2% of rows: {', '.join(map(str, rare.index[:5]))}"
                f"{'…' if len(rare) > 5 else ''}. They may be typos or categories worth merging.",
                "Check for spelling variants and consider grouping them as 'Other'.",
                [c], score=15, evidence=table))
    return out


def _correlations(df) -> list:
    measures = _measures(df)[:MAX_MEASURES]
    if len(measures) < 2:
        return []
    pairs = [(a, b) for i, a in enumerate(measures) for b in measures[i + 1:]]
    alpha = ALPHA / len(pairs)                       # Bonferroni
    out, tested = [], 0
    for a, b in pairs:
        sub = df[[a, b]].dropna()
        n = len(sub)
        if n < 10 or sub[a].nunique() < 2 or sub[b].nunique() < 2:
            continue
        tested += 1
        skewed = abs(sub[a].skew()) > 1 or abs(sub[b].skew()) > 1
        method = "spearman" if skewed else "pearson"
        r = float(sub[a].corr(sub[b], method=method))
        if math.isnan(r):
            continue
        p = _corr_pvalue(r, n)
        if p > alpha or abs(r) < 0.3:
            continue
        ar = abs(r)
        near_duplicate = ar >= 0.95
        severity = ("HIGH" if (ar >= 0.7 or near_duplicate) else "MEDIUM" if ar >= 0.5 else "LOW")
        direction = "rise together" if r > 0 else "move in opposite directions"
        strength = "very strong" if ar >= 0.8 else "strong" if ar >= 0.6 else "moderate" if ar >= 0.4 else "weak-to-moderate"
        rec = ("These are nearly the same information — drop one before modelling."
               if near_duplicate else
               "A correlation shows the two move together, not that one causes the other — "
               "look for a third factor driving both before acting on it.")
        out.append(Insight(
            "Correlation", severity,
            f"'{a}' and '{b}' have a {strength} {'positive' if r > 0 else 'negative'} relationship",
            f"They {direction} (r = {r:.2f}, {method.title()}, n = {n:,}, "
            f"significant after correcting for {len(pairs)} comparison(s)).",
            rec, [a, b], score=ar * 100,
            evidence=sub.sample(min(n, 300), random_state=0)))
    if tested and not out:
        out.append(Insight(
            "Correlation", "INFO", "No notable correlations between measures",
            f"Across {tested} pair(s) of numeric columns, none had a correlation of at least 0.3 "
            f"that survives a multiple-comparison correction. The measures look largely independent.",
            "", measures, score=0))
    return out


def _group_columns(df) -> list:
    """Segmenting columns: low-cardinality text/bool columns, plus year/month
    derived from date columns (cohort and seasonality views)."""
    cols = []                                    # (label, kind, Series)
    for c in _category_columns(df)[:MAX_CATEGORICALS]:
        cols.append((c, "segment", df[c].astype(str)))
    for c in _date_columns(df):
        d = df[c]
        years = d.dt.year
        n_years = years.nunique()
        if 3 <= n_years <= 15:
            cols.append((f"{c} (year)", "cohort", years.astype("Int64").astype(str)))
        span_days = (d.max() - d.min()).days if d.notna().any() else 0
        if span_days >= 2 * 365 and len(df) >= 120:
            cols.append((f"{c} (month)", "seasonality", d.dt.month.astype("Int64").astype(str)))
    return cols


def _group_differences(df) -> list:
    measures = _measures(df)[:MAX_MEASURES]
    groups = _group_columns(df)
    if not measures or not groups:
        return []
    n_tests = len(groups) * len(measures)
    alpha = ALPHA / n_tests                      # Bonferroni
    rng = np.random.default_rng(42)              # reproducible
    work = df
    if len(df) > MAX_SAMPLE_ROWS:
        work = df.sample(MAX_SAMPLE_ROWS, random_state=0)
    out, tested = [], 0
    for label, kind, gseries in groups:
        gs = gseries.loc[work.index]
        for m in measures:
            y_all = work[m]
            ok = y_all.notna() & gs.notna()
            counts = gs[ok].value_counts()
            keep = counts[counts >= MIN_GROUP_SIZE].index
            ok = ok & gs.isin(keep)
            if len(keep) < 2 or ok.sum() < 20:
                continue
            tested += 1
            levels = list(keep)
            codes = gs[ok].map({lv: i for i, lv in enumerate(levels)}).to_numpy(dtype=int)
            y = y_all[ok].to_numpy(dtype=float)
            p, eta2 = _permutation_test(codes, y, len(levels), alpha, rng)
            if p > alpha:
                continue
            table = (pd.DataFrame({label: gs[ok].to_numpy(), m: y})
                     .groupby(label)[m].agg(["count", "mean", "median"]).reset_index()
                     .sort_values("mean", ascending=False))
            hi, lo = table.iloc[0], table.iloc[-1]
            size = _eta_label(eta2)
            severity = {"large": "HIGH", "medium": "MEDIUM", "small": "LOW"}[size]
            noun = {"segment": "Segmentation", "cohort": "Cohort", "seasonality": "Seasonality"}[kind]
            out.append(Insight(
                noun, severity, f"'{m}' differs significantly across {label}",
                f"Average '{m}' is highest for {hi[label]} ({_fmt(float(hi['mean']))}) and lowest for "
                f"{lo[label]} ({_fmt(float(lo['mean']))}). {label} explains {_pct(eta2)} of the variation "
                f"({size} effect; permutation p = {p:.4f}, significant after correcting for "
                f"{n_tests} comparison(s)).",
                "This is a difference between groups, not proof of what causes it. "
                "Check whether another variable (e.g. role mix, seniority) is behind it.",
                [label, m], score=min(100, eta2 / 0.3 * 100), evidence=table))
    if tested and not out:
        out.append(Insight(
            "Segmentation", "INFO", "No significant differences between groups",
            f"Across {tested} comparison(s) of a measure by category/cohort, none showed a difference "
            f"that is statistically distinguishable from chance after correcting for multiple tests. "
            f"Group averages that look different in a chart are probably noise in this data.",
            "Avoid building a story on small gaps between group averages here.",
            [g[0] for g in groups], score=0))
    return out


def _temporal(df) -> list:
    out = []
    dates = _date_columns(df)
    measures = _measures(df)[:MAX_MEASURES]
    n_tests = max(1, len(dates) * len(measures))
    alpha = ALPHA / n_tests
    for dc in dates:
        d = df[dc].dropna()
        if len(d) < 20:
            continue
        span_days = (d.max() - d.min()).days
        years = d.dt.year.value_counts().sort_index()
        evidence = years.rename("rows").rename_axis("year").reset_index()
        out.append(Insight(
            "Temporal", "INFO", f"'{dc}' spans {d.min().date()} to {d.max().date()}",
            f"{len(d):,} dated rows covering {span_days / 365.25:.1f} year(s). "
            f"Busiest year: {int(years.idxmax())} ({int(years.max()):,} rows).",
            "", [dc], score=0, evidence=evidence))
        if len(years) >= 4:
            med = float(years.median())
            spikes = years[years > 2 * med]
            for yr, cnt in spikes.items():
                out.append(Insight(
                    "Temporal", "MEDIUM", f"Unusual spike in {int(yr)} rows",
                    f"{int(cnt):,} rows are dated {int(yr)}, more than double the typical year ({med:,.0f}).",
                    "Check for a bulk import, a backfill, or a real event that year.",
                    [dc], score=min(100, cnt / max(med, 1) * 25), evidence=evidence))
        if span_days < 365:
            continue
        x = ((d - d.min()).dt.days / 365.25)
        for m in measures:
            sub = pd.DataFrame({"t": ((df[dc] - d.min()).dt.days / 365.25), "y": df[m]}).dropna()
            if len(sub) < 20 or sub["y"].nunique() < 2:
                continue
            method = "spearman" if abs(sub["y"].skew()) > 1 else "pearson"
            r = float(sub["t"].corr(sub["y"], method=method))
            if math.isnan(r):
                continue
            p = _corr_pvalue(r, len(sub))
            if p > alpha or abs(r) < 0.2:
                continue
            slope = float(np.polyfit(sub["t"], sub["y"], 1)[0])
            ar = abs(r)
            out.append(Insight(
                "Temporal", "HIGH" if ar >= 0.5 else "MEDIUM" if ar >= 0.3 else "LOW",
                f"'{m}' is {'rising' if r > 0 else 'falling'} over time",
                f"'{m}' changes by about {_fmt(slope)} per year across '{dc}' "
                f"(r = {r:.2f}, n = {len(sub):,}, significant after correcting for {n_tests} test(s)).",
                "Check whether the trend is real or driven by a changing mix of records over time.",
                [dc, m], score=ar * 100,
                evidence=pd.DataFrame({f"{dc} (decimal year)": d.min().year + sub["t"],
                                       m: sub["y"]}).sample(min(len(sub), 300), random_state=0)))
    return out


def _concentration(df) -> list:
    out = []
    n = len(df)
    measures = [m for m in _measures(df)[:3] if (df[m].dropna() >= 0).all() and df[m].sum() > 0]
    cats = [c for c in df.columns
            if _is_text(df[c]) and 6 <= df[c].nunique() <= 200 and df[c].nunique() / max(n, 1) <= 0.5][:3]
    for c in cats:
        for m in measures:
            totals = df.groupby(c)[m].sum().sort_values(ascending=False)
            k = len(totals)
            top_n = max(1, math.ceil(0.2 * k))
            share = float(totals.iloc[:top_n].sum() / totals.sum())
            if share < 0.7:
                continue
            table = totals.head(5).rename(f"total {m}").reset_index()
            out.append(Insight(
                "Concentration", "MEDIUM" if share >= 0.8 else "LOW",
                f"A few '{c}' values drive most of '{m}'",
                f"The top {top_n} of {k} '{c}' values ({_pct(top_n / k, 0)}) account for {_pct(share)} "
                f"of total '{m}'. Leader: {totals.index[0]} ({_pct(float(totals.iloc[0] / totals.sum()))}).",
                "Prioritise the leaders, and check dependency risk if one of them is lost.",
                [c, m], score=share * 80, evidence=table))
    return out


def _drop_redundant(insights: list) -> list:
    """Remove findings that merely restate another one, so the list stays short:

    - A year-cohort difference for a measure that already has a significant
      trend over the same date column (the trend says it better).
    - Group differences for a column that is a near-duplicate (|r| >= 0.95)
      of another measure whose finding for the same grouping is already listed.
    """
    trends = {tuple(i.columns) for i in insights
              if i.category == "Temporal" and len(i.columns) == 2}
    near_dupes = []                                  # (kept, dropped)
    for i in insights:
        if i.category == "Correlation" and len(i.columns) == 2 and "drop one" in i.recommendation:
            near_dupes.append((i.columns[0], i.columns[1]))
    dropped_measures = {b for _, b in near_dupes}

    kept = []
    for i in insights:
        if i.category == "Cohort" and len(i.columns) == 2 and i.columns[0].endswith(" (year)"):
            if (i.columns[0][:-len(" (year)")], i.columns[1]) in trends:
                continue
        if i.category in ("Segmentation", "Cohort", "Seasonality") and len(i.columns) == 2:
            if i.columns[1] in dropped_measures:
                continue
        kept.append(i)
    return kept


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_insights(df: pd.DataFrame, raw_df: "pd.DataFrame | None" = None) -> list:
    """Run every detector and return insights ranked by severity, then score.

    df      the cleaned DataFrame
    raw_df  the original (pre-cleaning) DataFrame — optional, but needed for
            the 'what did cleaning change' insights (imputation, clipped outliers)
    """
    if df is None or df.empty:
        return []
    insights = []
    for fn in (_overview, _imputation, _clipped_outliers):
        insights += fn(df, raw_df)
    for fn in (_duplicate_records, _constant_columns, _distribution, _categorical_balance,
               _correlations, _group_differences, _temporal, _concentration):
        insights += fn(df)
    insights = _drop_redundant(insights)
    insights.sort(key=lambda i: (-_SEVERITY_RANK[i.severity], -i.score, i.title))
    return insights


INSIGHT_REQUEST = re.compile(
    r"\b(?:insights?|key (?:findings?|takeaways?)|what stands out|what(?:'s| is) interesting|"
    r"anything (?:interesting|unusual|odd|strange|notable|wrong)|interesting (?:patterns?|findings?)|"
    r"(?:any|find|spot|detect) (?:the )?(?:patterns?|anomal(?:y|ies))|"
    r"summar(?:y|ize|ise) (?:of )?(?:the |my |this )?(?:data|dataset)|"
    r"tell me about (?:the |my |this )?(?:data|dataset)|"
    r"overview of (?:the |my |this )?(?:data|dataset)|data quality)\b")


def is_insight_request(text: str) -> bool:
    """True for chat messages like 'any insights?' or 'what stands out in this
    data' — asks for the automated findings rather than a specific query."""
    return bool(INSIGHT_REQUEST.search(text.lower()))


def summarize(insights: list) -> dict:
    """Counts per severity, always including every level."""
    counts = {s: 0 for s in SEVERITIES}
    for i in insights:
        counts[i.severity] += 1
    return counts


def insights_to_markdown(insights: list, title: str = "Data insights report") -> str:
    """Render insights as a shareable Markdown report."""
    lines = [f"# {title}", ""]
    counts = summarize(insights)
    lines.append(" · ".join(f"**{k.title()}**: {v}" for k, v in counts.items() if v))
    lines.append("")
    for sev in SEVERITIES:
        group = [i for i in insights if i.severity == sev]
        if not group:
            continue
        lines += [f"## {sev.title()}", ""]
        for i in group:
            lines.append(f"### {i.title}")
            lines.append(f"*{i.category}* — {i.message}")
            if i.recommendation:
                lines.append(f"\n**Recommendation:** {i.recommendation}")
            lines.append("")
    return "\n".join(lines)
