"""
visualization.py — Auto-chart selection engine.

Given a query result DataFrame, automatically picks and builds the most
appropriate Plotly chart based on the shape and types of the data —
no manual chart-type selection needed.
"""

import re

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


def _col_types(df: pd.DataFrame):
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    datetime_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    text_cols = [c for c in df.columns if c not in numeric_cols and c not in datetime_cols]
    return numeric_cols, datetime_cols, text_cols


_ID_LIKE = re.compile(r"(^id$|_id$|^id_|zip|postal|phone|code)", re.IGNORECASE)


def _plottable_numeric(numeric_cols):
    """Numeric columns that are real measures — identifiers (employee_id, zip)
    make meaningless scatter plots, so they're excluded from scatter picks."""
    return [c for c in numeric_cols if not _ID_LIKE.search(c)]


def _looks_like_label_column(series: pd.Series) -> bool:
    """True if a text column looks like a human-readable label (names, etc.)
    rather than a low-cardinality category — i.e. mostly-unique short strings."""
    non_null = series.dropna()
    if len(non_null) == 0:
        return False
    uniqueness = non_null.nunique() / len(non_null)
    return uniqueness > 0.5


def auto_chart(df: pd.DataFrame, question: str = "", sort_column: str = None):
    """
    Pick and build the best chart for a result DataFrame.

    sort_column: if the query was a "top N" / "ranked rows" style result,
    passing the column it was sorted by lets this pick a bar chart of
    (label column vs sort_column) instead of a generic scatter plot.

    Returns a Plotly figure, or None if the data isn't chartable
    (e.g. a single scalar value, or too many rows/columns to make sense of).
    """
    if df is None or df.empty:
        return None

    numeric_cols, datetime_cols, text_cols = _col_types(df)
    n_rows, n_cols = df.shape

    # Single scalar result (e.g. "average salary") — no chart, just the number.
    if n_rows == 1 and n_cols == 1:
        return None

    # Ranked-rows result (e.g. "top 5 employees by salary"): if we know the
    # sort column and there's an identifiable label column (like a name),
    # a bar chart of label vs sort value tells the story much better than a
    # generic scatter plot across whichever numeric columns happen to exist.
    if sort_column and sort_column in numeric_cols and n_rows <= 50:
        label_candidates = [c for c in text_cols if _looks_like_label_column(df[c])]
        if label_candidates:
            label_col = label_candidates[0]
            fig = px.bar(df, x=label_col, y=sort_column,
                         title=f"{sort_column} by {label_col}")
            fig.update_layout(xaxis_tickangle=-30)
            return fig

    # Time series: a datetime column + at least one numeric column -> line chart
    if datetime_cols and numeric_cols:
        fig = px.line(df, x=datetime_cols[0], y=numeric_cols[0], markers=True,
                      title=f"{numeric_cols[0]} over {datetime_cols[0]}")
        return fig

    # One text/categorical column + one numeric column -> bar chart
    # (the most common case: "X by category" style results)
    if len(text_cols) == 1 and len(numeric_cols) == 1 and n_rows <= 50:
        fig = px.bar(df, x=text_cols[0], y=numeric_cols[0],
                     title=f"{numeric_cols[0]} by {text_cols[0]}")
        fig.update_layout(xaxis_tickangle=-30)
        return fig

    # Two category columns + one numeric (e.g. "count by department and city")
    # -> grouped bar chart, with the second category as the colour
    if len(text_cols) == 2 and len(numeric_cols) == 1 and n_rows <= 60:
        fig = px.bar(df, x=text_cols[0], y=numeric_cols[0], color=text_cols[1],
                     barmode="group",
                     title=f"{numeric_cols[0]} by {text_cols[0]} and {text_cols[1]}")
        fig.update_layout(xaxis_tickangle=-30)
        return fig

    # Two numeric columns -> scatter plot with a manual linear trendline
    # (numpy polyfit instead of plotly's built-in trendline="ols", which
    # would silently require the extra statsmodels dependency)
    measures = _plottable_numeric(numeric_cols)
    if len(measures) >= 2 and n_rows > 3:
        fig = px.scatter(df, x=measures[0], y=measures[1],
                         title=f"{measures[1]} vs {measures[0]}")
        if n_rows >= 10:
            x_vals = df[measures[0]].dropna()
            y_vals = df[measures[1]].dropna()
            common_idx = x_vals.index.intersection(y_vals.index)
            x_vals, y_vals = x_vals.loc[common_idx], y_vals.loc[common_idx]
            if len(x_vals) >= 2 and x_vals.nunique() > 1:
                slope, intercept = np.polyfit(x_vals, y_vals, 1)
                x_line = np.linspace(x_vals.min(), x_vals.max(), 50)
                y_line = slope * x_line + intercept
                fig.add_trace(go.Scatter(
                    x=x_line, y=y_line, mode="lines", name="trend",
                    line=dict(dash="dash"),
                ))
        return fig

    # Single numeric column with many rows -> histogram (distribution)
    if len(numeric_cols) == 1 and len(text_cols) == 0 and n_rows > 10:
        fig = px.histogram(df, x=numeric_cols[0], title=f"Distribution of {numeric_cols[0]}")
        return fig

    # One categorical column with few unique values and no numeric column ->
    # value counts as a bar chart
    if len(text_cols) == 1 and len(numeric_cols) == 0 and n_rows <= 30:
        counts = df[text_cols[0]].value_counts().reset_index()
        counts.columns = [text_cols[0], "count"]
        fig = px.bar(counts, x=text_cols[0], y="count", title=f"Count by {text_cols[0]}")
        return fig

    # Fallback: no confident chart type — let the caller just show the table
    return None


def chart_type_used(df: pd.DataFrame, sort_column: str = None) -> str:
    """Human-readable label of which chart type auto_chart would pick,
    useful for showing the user what happened without re-deriving it."""
    if df is None or df.empty:
        return "none"
    numeric_cols, datetime_cols, text_cols = _col_types(df)
    n_rows, n_cols = df.shape

    if n_rows == 1 and n_cols == 1:
        return "single value"
    if sort_column and sort_column in numeric_cols and n_rows <= 50:
        if any(_looks_like_label_column(df[c]) for c in text_cols):
            return "bar chart"
    if datetime_cols and numeric_cols:
        return "line chart"
    if len(text_cols) == 1 and len(numeric_cols) == 1 and n_rows <= 50:
        return "bar chart"
    if len(text_cols) == 2 and len(numeric_cols) == 1 and n_rows <= 60:
        return "grouped bar chart"
    if len(_plottable_numeric(numeric_cols)) >= 2 and n_rows > 3:
        return "scatter plot"
    if len(numeric_cols) == 1 and len(text_cols) == 0 and n_rows > 10:
        return "histogram"
    if len(text_cols) == 1 and len(numeric_cols) == 0 and n_rows <= 30:
        return "bar chart (counts)"
    return "table only"


def insight_chart(insight):
    """Small supporting chart for an Insight, or None if it has no sensible one.

    Correlation  -> scatter of the two measures (with a fitted line)
    Segmentation / Cohort / Seasonality -> bar of group means
    Temporal trend -> scatter of the measure against time (with a fitted line)
    """
    ev = getattr(insight, "evidence", None)
    if ev is None or len(ev) == 0:
        return None
    cols = insight.columns
    try:
        if insight.category == "Correlation" and len(cols) == 2 and set(cols) <= set(ev.columns):
            fig = px.scatter(ev, x=cols[0], y=cols[1], opacity=0.6,
                             title=f"{cols[1]} vs {cols[0]}")
            _add_fit_line(fig, ev[cols[0]], ev[cols[1]])
            return fig
        if insight.category in ("Segmentation", "Cohort", "Seasonality") and "mean" in ev.columns:
            label = ev.columns[0]
            order = sorted(ev[label].astype(str).tolist(),
                           key=lambda s: (0, int(s)) if s.lstrip("-").isdigit() else (1, s))
            fig = px.bar(ev.assign(**{label: ev[label].astype(str)}), x=label, y="mean",
                         category_orders={label: order}, title=f"Average {cols[-1]} by {label}")
            return fig
        if (insight.category == "Temporal" and len(cols) == 2
                and cols[1] in ev.columns and ev.columns[0] != cols[1]):
            time_col = ev.columns[0]
            fig = px.scatter(ev, x=time_col, y=cols[1], opacity=0.6,
                             title=f"{cols[1]} over time")
            _add_fit_line(fig, ev[time_col], ev[cols[1]])
            return fig
    except Exception:
        return None
    return None


def _add_fit_line(fig, x, y):
    x, y = pd.Series(x).dropna(), pd.Series(y).dropna()
    idx = x.index.intersection(y.index)
    x, y = x.loc[idx].astype(float), y.loc[idx].astype(float)
    if len(x) >= 2 and x.nunique() > 1:
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 50)
        fig.add_trace(go.Scatter(x=xs, y=slope * xs + intercept, mode="lines",
                                 name="trend", line=dict(dash="dash")))
