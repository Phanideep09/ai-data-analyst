"""
nlp_engine.py — Custom Natural Language to SQL engine.

This is a self-contained semantic parser: it does NOT call any external AI
API. Instead, it uses spaCy for linguistic analysis (tokenization, POS
tagging, lemmatization) combined with rule-based pattern matching and fuzzy
string matching to translate an English question into a SQL query, entirely
offline.

Design overview
----------------
1. Load the target table's schema (column names + sample values).
2. Tokenize and lemmatize the question with spaCy.
3. Detect an aggregation function (AVG/SUM/COUNT/MAX/MIN) from keywords.
4. Fuzzy-match words/phrases in the question against real column names to
   figure out which column(s) are being asked about (this is what lets a
   user ask about a column without knowing its exact name/casing).
5. Detect filter conditions ("where X is Y", "greater than N", named values
   that match actual data in a column).
6. Detect GROUP BY cues ("by X", "per X", "for each X").
7. Detect ORDER BY / LIMIT cues ("top N", "highest", "lowest", "best").
8. Assemble the final SQL string from everything detected.

If confidence is too low to build a sensible query, it returns a fallback
explaining what it understood and what it couldn't, rather than guessing
wildly.
"""

import re
import spacy
from rapidfuzz import fuzz, process

_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


AGGREGATION_KEYWORDS = {
    "average": "AVG", "avg": "AVG", "mean": "AVG",
    "total": "SUM", "sum": "SUM",
    "count": "COUNT", "number": "COUNT", "how many": "COUNT",
    "maximum": "MAX", "max": "MAX", "highest": "MAX", "largest": "MAX", "most": "MAX", "biggest": "MAX",
    "minimum": "MIN", "min": "MIN", "lowest": "MIN", "smallest": "MIN", "least": "MIN",
}

# Words that indicate "give me the best/worst N rows" rather than an aggregate
SUPERLATIVE_ROW_WORDS = {"top", "best", "highest", "largest", "most", "biggest",
                          "bottom", "worst", "lowest", "smallest", "least"}
DESCENDING_WORDS = {"top", "best", "highest", "largest", "most", "biggest"}
ASCENDING_WORDS = {"bottom", "worst", "lowest", "smallest", "least"}

_NUM = r"(-?\d+\.?\d*)"
COMPARISON_PATTERNS = [
    (re.compile(r"no more than " + _NUM), "<="),
    (re.compile(r"no less than " + _NUM), ">="),
    (re.compile(r"greater than or equal to " + _NUM), ">="),
    (re.compile(r"less than or equal to " + _NUM), "<="),
    (re.compile(r"at least " + _NUM), ">="),
    (re.compile(r"at most " + _NUM), "<="),
    (re.compile(r"(?:older|bigger|larger|higher|longer|heavier|taller|pricier|greater|more) than " + _NUM), ">"),
    (re.compile(r"(?:younger|smaller|lower|fewer|shorter|lighter|cheaper|less) than " + _NUM), "<"),
    (re.compile(r"(?:over|above|exceeding|exceeds|exceed) " + _NUM), ">"),
    (re.compile(r"(?:under|below) " + _NUM), "<"),
]
_COMPARATIVE_CUES = {"than", "over", "under", "above", "below", "least", "most", "exceeding", "exceeds",
                     "exceed", "between", "and", "to", "from", "after", "before", "since", "until",
                     "top", "bottom", "first", "last", "next", "previous"}

STOPWORDS_FOR_MATCHING = {
    "the", "a", "an", "of", "in", "on", "for", "by", "with", "is", "are",
    "was", "were", "show", "list", "find", "get", "give", "me", "all",
    "what", "which", "who", "how", "many", "much", "does", "do", "did",
    "each", "per", "and", "or", "to", "from", "top", "bottom", "best",
    "worst", "highest", "lowest",
}


class ParsedQuery:
    def __init__(self):
        self.aggregation = None       # AVG/SUM/COUNT/MAX/MIN or None
        self.agg_column = None        # column the aggregation applies to
        self.group_by_column = None   # column to GROUP BY
        self.group_by_extra = []      # additional GROUP BY columns ("by dept and city")
        self.filters = []             # list of (column, operator, value)
        self.order_by_column = None
        self.order_direction = "DESC"
        self.limit = None
        self.select_columns = None    # None means SELECT *
        self.confidence_notes = []    # human-readable notes on what was understood


def _match_column(word: str, columns: list, threshold: int = 75):
    """Fuzzy-match a word/phrase against known column names (and their
    underscore-split forms), so 'salary', 'Salary', or 'sal' can all find
    the 'salary' column."""
    if not columns:
        return None
    normalized_map = {}
    for col in columns:
        normalized = col.lower().replace("_", " ")
        normalized_map[normalized] = col
        normalized_map[col.lower()] = col

    choices = list(normalized_map.keys())
    result = process.extractOne(word.lower(), choices, scorer=fuzz.WRatio)
    if result and result[1] >= threshold:
        return normalized_map[result[0]]
    return None



_ID_LIKE_COL = re.compile(r"(^id$|_id$|^id_|zip|postal|phone|ssn|code)", re.IGNORECASE)

# Everyday words that point at a measure without naming the column:
# "who earns more than 90000" -> salary, "cost over 50" -> price, ...
SYNONYM_COLUMN_HINTS = [
    ({"earn", "earns", "earned", "earning", "earnings", "paid", "pay", "wage", "wages",
      "income", "compensation"}, r"salary|pay|wage|income|compensation|ctc|earning"),
    ({"cost", "costs", "price", "priced", "expensive", "cheap"}, r"price|cost|amount"),
    ({"age", "aged", "older", "younger"}, r"(^|_)age($|_)"),
    ({"heavier", "heavy", "lighter", "weigh", "weighs", "weighing"}, r"weight|mass"),
]


def _columns_without_ids(schema_columns: list, text: str) -> list:
    """Measure candidates: drop ID-like columns unless the question talks about ids."""
    id_cols = [c for c in schema_columns if _ID_LIKE_COL.search(c)]
    flat = text.replace("_", " ")
    if re.search(r"\bids?\b", flat) or any(c.lower().replace("_", " ") in flat for c in id_cols):
        return schema_columns
    return [c for c in schema_columns if c not in id_cols]


_FILLER_WORDS = {
    "have", "has", "had", "many", "much", "are", "is", "was", "were", "with", "that", "who", "whose",
    "which", "a", "an", "the", "of", "in", "on", "at", "for", "to", "and", "show", "list", "find", "get",
    "give", "how", "what", "do", "does", "did", "there", "than", "more", "less", "me", "all", "students",
}


def _match_column_scored(phrase: str, columns: list, threshold: int = 75):
    """Like _match_column, but also returns the match score."""
    if not columns or not phrase.strip():
        return None, 0
    normalized_map = {}
    for col in columns:
        normalized_map[col.lower().replace("_", " ")] = col
        normalized_map[col.lower()] = col
    result = process.extractOne(phrase.lower(), list(normalized_map), scorer=fuzz.WRatio)
    if result and result[1] >= threshold:
        return normalized_map[result[0]], result[1]
    return None, 0


def _resolve_comparison_column(pre_words: list, schema_columns: list, text: str, post_words: list = None,
                               hint_words: list = None):
    """Find the column a numeric condition ('... more than 90000') is about.

    Candidates come from the words just BEFORE the number and (optionally) just
    AFTER it ("more than 2 internships"). Synonyms win first; otherwise the
    BEST-scoring fuzzy match wins — not the first plausible one — so the exact
    column name next to the number beats a loose match on an entity noun
    ('orders have' ~ order_date vs 'revenue').
    ID-like columns (employee_id, zip) are skipped unless the question talks
    about an id, otherwise 'employees that earn more than X' hits employee_id."""
    post_words = post_words or []
    adjacent = list(pre_words)[-2:] + list(post_words)[:2] + list(hint_words or [])   # nearby words only
    for w in adjacent:
        for hints, pattern in SYNONYM_COLUMN_HINTS:
            if w in hints:
                for col in schema_columns:
                    if re.search(pattern, col, re.IGNORECASE):
                        return col
    usable = _columns_without_ids(schema_columns, text)
    pre = [w for w in pre_words if w not in _FILLER_WORDS]
    post = [w for w in post_words if w not in _FILLER_WORDS]
    best = (0, 0, None)                              # (score, prefer-pre, column)
    for n in (2, 1):
        for phrase, prefer in ((" ".join(pre[-n:]), 1), (" ".join(post[:n]), 0)):
            if phrase:
                col, score = _match_column_scored(phrase, usable)
                if col and (score, prefer) > best[:2]:
                    best = (score, prefer, col)
    return best[2]


_NUM_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.])")
_NUM_CONNECTORS = {"of", "is", "are", "was", "were", "equals", "equal", "to", "=", "at", "has",
                   "have", "had", "with", "in", "for", "a", "an", "the", "score", "rating"}
_NO_COL_RE = re.compile(r"\b(?:no|zero|without any)\s+([a-z_]+)(?:\s+([a-z_]+))?")


def _is_numeric_column(table_name, db_path, col) -> bool:
    from database import get_sample_values
    try:
        samples = get_sample_values(db_path, table_name, col, limit=5)
    except Exception:
        return False
    return bool(samples) and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in samples)


def _is_text_column(table_name, db_path, col) -> bool:
    """Text (non-date) column — used to avoid 'ranking' by a category."""
    from database import get_sample_values
    try:
        samples = get_sample_values(db_path, table_name, col, limit=5)
    except Exception:
        return False
    return bool(samples) and all(
        isinstance(v, str) and not re.match(r"^\d{4}-\d{2}-\d{2}", v) for v in samples)


def _numeric_equality_filters(text, parsed, table_name, db_path, schema_columns) -> list:
    """Equality on a numeric column: 'year 3', 'satisfaction of 5', 'no backlogs'.
    Only numbers not already consumed by a comparison / limit are considered, and
    never a number that directly follows a comparative ('older than 60')."""
    used = {m.group(1) for m in re.finditer(r"\b(?:top|bottom|best|worst)\s+(\d+)", text)}
    used |= {str(f[2]) for f in parsed.filters}
    taken = {f[0] for f in parsed.filters}
    found = []
    for m in _NUM_RE.finditer(text):
        num = m.group(1)
        if num in used:
            continue
        pre = text[:m.start()].split()
        if pre and pre[-1] in _COMPARATIVE_CUES:
            continue
        while pre and pre[-1] in _NUM_CONNECTORS:
            pre.pop()
        pre = pre[-2:]
        if not pre:
            continue
        col = _resolve_comparison_column(pre, schema_columns, text)
        if col and col not in taken and _is_numeric_column(table_name, db_path, col):
            found.append((col, "==", num))
            taken.add(col)
    m = _NO_COL_RE.search(text)
    if m and m.group(1) not in ("of", "one", "other", "more", "less"):
        words = [w for w in (m.group(1), m.group(2)) if w]
        col = _resolve_comparison_column(words[:1], schema_columns, text) or \
            (_resolve_comparison_column(words, schema_columns, text) if len(words) > 1 else None)
        if col and col not in taken and _is_numeric_column(table_name, db_path, col):
            found.append((col, "==", "0"))
    return found


def _find_value_column(value_phrase: str, table_name: str, db_path, columns: list):
    """Given a value phrase (e.g. 'new york'), search across text columns in
    the actual data to find which column contains a matching value, and
    return (column_name, actual_value) using fuzzy matching so 'new york'
    matches a stored 'New York'."""
    from database import get_sample_values

    best_col, best_val, best_score = None, None, 0
    for col in columns:
        try:
            samples = get_sample_values(db_path, table_name, col, limit=200)
        except Exception:
            continue
        # Values under 4 characters ('ER', 'HR', 'NY') are matched exactly elsewhere;
        # fuzzy-matching them lets unrelated phrases ("average age") hit by accident.
        text_samples = [str(s) for s in samples if isinstance(s, str) and len(s) >= 4]
        if not text_samples:
            continue
        # Compare lowercased forms so case differences (e.g. "new york" vs
        # "New York") don't get penalized as if they were real dissimilarity —
        # but keep a map back to the original casing to use in the SQL value.
        lower_to_original = {s.lower(): s for s in text_samples}
        result = process.extractOne(value_phrase.lower(), list(lower_to_original.keys()), scorer=fuzz.WRatio)
        if result and result[1] > best_score:
            best_col, best_val, best_score = col, lower_to_original[result[0]], result[1]

    if best_score >= 85:
        return best_col, best_val
    return None, None


# ---------------------------------------------------------------------------
# Structured-filter helpers: negation, exact value matching, BETWEEN, dates,
# and "above/below average" comparisons.
# ---------------------------------------------------------------------------

NEGATION_BEFORE_VALUE = re.compile(
    r"(?:\bnot\s+(?:in|from|at|on|of)?|\bexcept(?:\s+for)?|\bexcluding|"
    r"\bother than|\bapart from|\bbesides|\bwithout|\boutside(?:\s+of)?)\s*(?:(?:the|a|an|any)\s+)?$"
)
BETWEEN_RE = re.compile(r"\bbetween\s+(-?\d+\.?\d*)\s+and\s+(-?\d+\.?\d*)")
YEAR_BETWEEN_RE = re.compile(r"\bbetween\s+((?:19|20)\d{2})\s+and\s+((?:19|20)\d{2})\b")
YEAR_AFTER_RE = re.compile(r"\b(after|since)\s+((?:19|20)\d{2})\b")
ROW_SUPERLATIVE_RE = re.compile(
    r"\bwith\s+the\s+(highest|lowest|largest|smallest|biggest|maximum|minimum|most|least)\s+([a-z_]+(?:\s+[a-z_]+)?)")
YEAR_LIST_RE = re.compile(
    r"\b(?:in|during|of)\s+((?:19|20)\d{2}(?:\s*(?:,|or|and)\s*(?:19|20)\d{2})+)\b")
YEAR_BEFORE_RE = re.compile(r"\b(?:before|prior to)\s+((?:19|20)\d{2})\b")
YEAR_IN_RE = re.compile(r"\b(?:in|during|of)\s+((?:19|20)\d{2})\b")
REL_AVG_RE = re.compile(
    r"\b(above|over|higher than|greater than|more than|below|under|lower than|less than)"
    r"\s+(?:the\s+)?(?:average|avg|mean)(?:\s+(?:of\s+)?([a-z_]+(?:\s+[a-z_]+)?))?"
)
_ABOVE_WORDS = {"above", "over", "higher than", "greater than", "more than"}
RELATIVE_YEAR_RE = re.compile(r"\b(last|previous|prior|this|current|latest)\s+year\b")


def _sql_quote(value) -> str:
    """Quote a string literal for SQL, escaping embedded single quotes so a
    value like O'Fallon can't break (or inject into) the query."""
    return "'" + str(value).replace("'", "''") + "'"


def _is_negated(text: str, start: int) -> bool:
    """True if the text just before position `start` is a negation cue
    ('not in', 'except', 'excluding', ...)."""
    return bool(NEGATION_BEFORE_VALUE.search(text[:start]))


def _detect_date_columns(table_name, db_path, columns) -> list:
    """Columns whose stored values look like ISO dates (pandas writes
    datetimes to SQLite as 'YYYY-MM-DD HH:MM:SS' text)."""
    from database import get_sample_values
    date_cols = []
    for col in columns:
        try:
            samples = get_sample_values(db_path, table_name, col, limit=5)
        except Exception:
            continue
        if samples and all(isinstance(v, str) and re.match(r"^\d{4}-\d{2}-\d{2}", v) for v in samples):
            date_cols.append(col)
    return date_cols


def _latest_year(table_name, db_path, col):
    """Most recent year present in a (text-stored) date column, or None."""
    from database import run_query
    try:
        out = run_query(db_path, f'SELECT MAX("{col}") AS m FROM "{table_name}"')
        value = out["m"].iloc[0]
        return int(str(value)[:4]) if value else None
    except Exception:
        return None


def _pick_date_column(text: str, date_cols: list):
    if len(date_cols) == 1:
        return date_cols[0]
    for word in text.split():
        col = _match_column(word, date_cols, threshold=70)
        if col:
            return col
    return date_cols[0] if date_cols else None


def _year_filters(col, lo_year, hi_year_exclusive):
    """Date-range filters on a text-stored date column, as [lo, hi) years."""
    out = []
    if lo_year is not None:
        out.append((col, ">=", _sql_quote(f"{lo_year}-01-01")))
    if hi_year_exclusive is not None:
        out.append((col, "<", _sql_quote(f"{hi_year_exclusive}-01-01")))
    return out


def _strip_span(text: str, start: int, end: int) -> str:
    return (text[:start] + " " + text[end:]).replace("  ", " ")


def _resolve_column_from_words(words: list, schema_columns: list, threshold: int = 75):
    """Try the longest-to-shortest prefix of `words` as a column name.
    Returns (column, n_words_used) or (None, 0)."""
    for n in range(len(words), 0, -1):
        col = _match_column(" ".join(words[:n]), schema_columns, threshold=threshold)
        if col:
            return col, n
    return None, 0


def _extract_structured_filters(text, table_name, db_path, schema_columns):
    """Pull BETWEEN / date / 'above average' conditions out of the question.

    Returns (remaining_text, [(col, op, sql_value, note), ...]). The matched
    phrases are removed from the text so the generic parser below doesn't
    misread them (e.g. treat '2019' as a value to look up)."""
    filters = []
    date_cols = _detect_date_columns(table_name, db_path, schema_columns)
    rel_note = ""

    # --- "last year" / "this year": relative to the LATEST date in the data,
    # not today's calendar (a static dataset has its own "now") ---
    if date_cols and RELATIVE_YEAR_RE.search(text):
        latest = _latest_year(table_name, db_path, _pick_date_column(text, date_cols))
        if latest is not None:
            def _sub(m):
                return f"in {latest - 1}" if m.group(1) in ("last", "previous", "prior") else f"in {latest}"
            text = RELATIVE_YEAR_RE.sub(_sub, text)
            rel_note = f" ('last/this year' is measured from the latest year in your data, {latest})"

    # --- "above / below average <column>" or "<column> above average" -> subquery ---
    m = REL_AVG_RE.search(text)
    if m:
        col, end = None, m.end()
        if m.group(2):
            words = m.group(2).split()
            col, n_used = _resolve_column_from_words(words, schema_columns)
            if col:
                end = m.start(2) + len(" ".join(words[:n_used]))
        if not col:                                       # "revenue above average"
            pre = text[:m.start()].split()
            while pre and pre[-1] in {"is", "are", "was", "were", "has", "have", "had", "a", "an", "the"}:
                pre.pop()
            col = _resolve_comparison_column(pre[-2:], schema_columns, text) if pre else None
        if col:
            op = ">" if m.group(1) in _ABOVE_WORDS else "<"
            subquery = f'(SELECT AVG("{col}") FROM "{table_name}")'
            filters.append((col, op, subquery, f"Detected filter: {col} {op} average {col}"))
            text = _strip_span(text, m.start(), end)

    # --- date ranges (only when the table actually has a date column) ---
    if date_cols:
        m = YEAR_BETWEEN_RE.search(text)
        if m:
            col = _pick_date_column(text, date_cols)
            lo, hi = int(m.group(1)), int(m.group(2))
            for f in _year_filters(col, min(lo, hi), max(lo, hi) + 1):
                filters.append((*f, f"Detected date filter: {f[0]} {f[1]} {f[2]}{rel_note}"))
            text = _strip_span(text, m.start(), m.end())
        m = YEAR_LIST_RE.search(text)
        if m:                                       # "in 2021 or 2022"
            col = _pick_date_column(text, date_cols)
            years = sorted(set(re.findall(r"(?:19|20)\d{2}", m.group(1))))
            filters.append((col, "YEAR_IN", years,
                            f"Detected date filter: {col} in years {', '.join(years)}{rel_note}"))
            text = _strip_span(text, m.start(), m.end())
        for regex, kind in ((YEAR_AFTER_RE, "after"), (YEAR_BEFORE_RE, "before"), (YEAR_IN_RE, "in")):
            m = regex.search(text)
            if not m:
                continue
            col = _pick_date_column(text, date_cols)
            if kind == "after":
                year = int(m.group(2))
                # "since 2020" includes 2020; "after 2020" starts at 2021
                flt = _year_filters(col, year if m.group(1) == "since" else year + 1, None)
            elif kind == "before":
                flt = _year_filters(col, None, int(m.group(1)))
            else:
                year = int(m.group(1))
                flt = _year_filters(col, year, year + 1)
            for f in flt:
                filters.append((*f, f"Detected date filter: {f[0]} {f[1]} {f[2]}{rel_note}"))
            text = _strip_span(text, m.start(), m.end())

    # --- numeric BETWEEN ---
    m = BETWEEN_RE.search(text)
    if m:
        pre_words = text[:m.start()].split()[-3:]
        col = _resolve_comparison_column(pre_words, schema_columns, text)
        if col:
            lo, hi = sorted((float(m.group(1)), float(m.group(2))))
            fmt = lambda x: str(int(x)) if x == int(x) else str(x)
            filters.append((col, ">=", fmt(lo), f"Detected filter: {col} >= {fmt(lo)}"))
            filters.append((col, "<=", fmt(hi), f"Detected filter: {col} <= {fmt(hi)}"))
            text = _strip_span(text, m.start(), m.end())

    return text, filters


def _find_exact_value_filters(text, table_name, db_path, columns, taken_columns):
    """Scan the question for stored values of low-cardinality text columns
    (e.g. 'HR', 'Engineering', 'New York') using whole-word, case-insensitive
    matching. Exact matching is what makes short values like 'HR' work —
    fuzzy matching on 2-letter strings is far too noisy to trust."""
    from database import get_sample_values
    found = []
    for col in columns:
        if col in taken_columns:
            continue
        try:
            samples = get_sample_values(db_path, table_name, col, limit=51)
        except Exception:
            continue
        if len(samples) > 50:      # high-cardinality column (names, ids): skip
            continue
        values = [v for v in samples if isinstance(v, str) and v.strip()]
        hits, taken_spans = [], []                      # (start, end, value)
        for v in sorted(values, key=len, reverse=True):   # longest first: 'new york' beats 'york'
            m = re.search(r"(?<![a-z0-9])" + re.escape(v.lower()) + r"(?![a-z0-9])", text)
            if m and not any(m.start() < e and s < m.end() for s, e in taken_spans):
                taken_spans.append((m.start(), m.end()))
                hits.append((m.start(), m.end(), v))
        hits.sort()
        positives, negatives, prev_negated, prev_end = [], [], False, None
        for start, end, v in hits:
            negated = _is_negated(text, start)
            # "not in sales or hr": the list inherits the negation
            if (not negated and prev_negated and prev_end is not None
                    and re.fullmatch(r"\s*(?:,|,?\s*(?:or|and|nor))\s*", text[prev_end:start])):
                negated = True
            (negatives if negated else positives).append(v)
            prev_negated, prev_end = negated, end
        if len(positives) == 1:
            found.append((col, "=", positives[0]))
        elif len(positives) > 1:                        # "chicago or boston" -> IN (a row has one city)
            found.append((col, "IN", positives))
        for v in negatives:
            found.append((col, "!=", v))
    return found


TOP_N_GROUP_PATTERN = re.compile(
    r"\b(top|bottom|best|worst)\s+(\d+)\s+([a-z][a-z0-9_ ]*?)\s+by\s+"
    r"(average|avg|mean|total|sum|count(?:\s+of)?)\s*([a-z][a-z0-9_ ]*)?"
)


def _try_top_n_group(text: str, schema_columns: list):
    """'top 3 departments by average salary' -> GROUP BY department,
    AVG(salary), ORDER BY avg DESC, LIMIT 3. Requires an explicit stat word
    (average/total/count), which is what distinguishes it from the row-level
    'top 5 employees by salary'."""
    m = TOP_N_GROUP_PATTERN.search(text)
    if not m:
        return None
    direction_word, n, group_phrase, stat_word, metric_phrase = m.groups()
    group_col = _match_column(group_phrase.strip(), schema_columns)
    if not group_col:
        return None
    agg = _STAT_WORD_TO_AGG.get(re.sub(r"\s+", " ", stat_word.strip()))
    if not agg:
        return None
    metric_col = None
    if agg != "COUNT":
        if not metric_phrase:
            return None
        metric_col, _ = _resolve_column_from_words(metric_phrase.split()[:2], schema_columns)
        if not metric_col or metric_col == group_col:
            return None

    parsed = ParsedQuery()
    parsed.group_by_column = group_col
    parsed.aggregation = agg
    parsed.agg_column = metric_col
    parsed.order_by_column = metric_col or group_col
    parsed.order_direction = "DESC" if direction_word in DESCENDING_WORDS else "ASC"
    parsed.limit = int(n)
    parsed.confidence_notes.append(
        f"Detected ranked groups: {direction_word} {n} '{group_col}' by {agg}"
        + (f"('{metric_col}')" if metric_col else "")
    )
    return parsed


WHICH_SUPERLATIVE_GROUP_PATTERN = re.compile(
    r"(?:which|what)\s+([a-z][a-z0-9_ ]*?)\s+(?:has|have)\s+the\s+"
    r"(highest|lowest|most|least|maximum|minimum|best|worst)\s+"
    r"(average|avg|mean|total|sum|count(?:\s+of)?)?\s*"
    r"([a-z][a-z0-9_ ]*)"
)

_SUPERLATIVE_TO_AGG = {
    "highest": "MAX", "most": "MAX", "maximum": "MAX", "best": "MAX",
    "lowest": "MIN", "least": "MIN", "minimum": "MIN", "worst": "MIN",
}
_STAT_WORD_TO_AGG = {
    "average": "AVG", "avg": "AVG", "mean": "AVG",
    "total": "SUM", "sum": "SUM", "count": "COUNT", "count of": "COUNT",
}
_SUPERLATIVE_TO_DIRECTION = {
    "highest": "DESC", "most": "DESC", "maximum": "DESC", "best": "DESC",
    "lowest": "ASC", "least": "ASC", "minimum": "ASC", "worst": "ASC",
}


def _try_which_superlative_group(text: str, schema_columns: list, table_name=None, db_path=None) -> "ParsedQuery | None":
    """Handle the specific but common pattern: 'which/what <group> has the
    <highest/lowest> <stat> <metric>', e.g. 'which department has the
    highest average salary'. This needs special handling because it combines
    a GROUP BY, an aggregation, an ORDER BY, and an implicit LIMIT 1 — more
    structure than the generic word-by-word heuristics below can reliably
    reconstruct on their own."""
    m = WHICH_SUPERLATIVE_GROUP_PATTERN.search(text)
    if not m:
        return None

    group_phrase, superlative, stat_word, metric_phrase = m.groups()
    group_col = _match_column(group_phrase.strip(), schema_columns)
    metric_col = _match_column(metric_phrase.strip(), _columns_without_ids(schema_columns, text))
    if (metric_col and superlative in ("most", "least") and not stat_word and db_path
            and not _is_numeric_column(table_name, db_path, metric_col)):
        metric_col = None          # "most orders" matched a date/text column: the noun is the rows
    if group_col and not metric_col and superlative in ("most", "least") and not stat_word:
        # "which year has the most students": the noun is the rows themselves
        # (it only 'matches' an ID column), so this is a COUNT per group.
        parsed = ParsedQuery()
        parsed.group_by_column = group_col
        parsed.aggregation = "COUNT"
        parsed.order_by_column = group_col
        parsed.order_direction = _SUPERLATIVE_TO_DIRECTION[superlative]
        parsed.limit = 1
        parsed.confidence_notes.append(
            f"Detected superlative-group pattern: COUNT rows per '{group_col}', "
            f"{parsed.order_direction}, LIMIT 1")
        return parsed
    if not group_col or not metric_col:
        return None  # couldn't confidently resolve both columns; fall back to generic parsing

    parsed = ParsedQuery()
    parsed.group_by_column = group_col
    parsed.agg_column = metric_col
    parsed.aggregation = _STAT_WORD_TO_AGG.get(stat_word.strip()) if stat_word else _SUPERLATIVE_TO_AGG[superlative]
    parsed.order_direction = _SUPERLATIVE_TO_DIRECTION[superlative]
    parsed.order_by_column = metric_col
    parsed.limit = 1
    parsed.confidence_notes.append(
        f"Detected superlative-group pattern: GROUP BY '{group_col}', "
        f"{parsed.aggregation}('{metric_col}'), {parsed.order_direction}, LIMIT 1"
    )
    return parsed


WHO_SUPERLATIVE_PATTERN = re.compile(
    r"who\s+(?:has|have|is|was)\s+the\s+"
    r"(highest|lowest|most|least|maximum|minimum|best|worst)\s+"
    r"([a-z][a-z0-9_ ]*)"
)


def _try_who_superlative(text: str, schema_columns: list):
    """Handle 'who has the highest/lowest X' — this should return the actual
    row (e.g. the employee) rather than just the bare aggregate number,
    since the question asks WHO, not WHAT VALUE."""
    m = WHO_SUPERLATIVE_PATTERN.search(text)
    if not m:
        return None
    superlative, metric_phrase = m.groups()
    metric_col = _match_column(metric_phrase.strip(), schema_columns)
    if not metric_col:
        return None

    parsed = ParsedQuery()
    parsed.order_by_column = metric_col
    parsed.order_direction = _SUPERLATIVE_TO_DIRECTION[superlative]
    parsed.limit = 1
    parsed.confidence_notes.append(
        f"Detected 'who has the {superlative} {metric_col}' — returning the matching row"
    )
    return parsed


def parse_question(question: str, table_name: str, db_path: str, schema_columns: list) -> ParsedQuery:
    """Parse a natural language question into a ParsedQuery structure."""
    nlp = _get_nlp()
    doc = nlp(question.lower())
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", question.lower())

    # Special-case: "which X has the highest/lowest Y" style questions need
    # dedicated handling — try this first and short-circuit if it matches.
    special = _try_which_superlative_group(text, schema_columns, table_name, db_path)
    if special is not None:
        return special

    # Special-case: "who has the highest/lowest X" should return the row,
    # not a bare aggregate value.
    who_special = _try_who_superlative(text, schema_columns)
    if who_special is not None:
        return who_special

    top_group = _try_top_n_group(text, schema_columns)
    if top_group is not None:
        return top_group

    parsed = ParsedQuery()

    # 0. Pull out BETWEEN / date-range / "above average" conditions first and
    # strip them from the text so the generic heuristics below don't misread them.
    text, structured = _extract_structured_filters(text, table_name, db_path, schema_columns)
    for col, op, val, note in structured:
        parsed.filters.append((col, op, val))
        parsed.confidence_notes.append(note)
    doc = nlp(text)

    # 0b. "<thing> with the highest X" asks for the ROW, not for MAX(X)
    row_sup = ROW_SUPERLATIVE_RE.search(text)
    row_sup_col = None
    if row_sup:
        row_sup_col = _resolve_comparison_column(row_sup.group(2).split()[:2], schema_columns, text)
        if row_sup_col:
            parsed.order_by_column = row_sup_col
            parsed.confidence_notes.append(
                f"Detected row with the {row_sup.group(1)} '{row_sup_col}'")

    # 1. Detect aggregation function
    for keyword, agg in sorted(AGGREGATION_KEYWORDS.items(), key=lambda x: -len(x[0])):
        if row_sup_col and AGGREGATION_KEYWORDS[keyword] in ("MAX", "MIN") and keyword in row_sup.group(1):
            continue
        if keyword in text:
            parsed.aggregation = agg
            parsed.confidence_notes.append(f"Detected aggregation: {agg} (from '{keyword}')")
            break

    # 2. Detect "top N" / "bottom N" style limit + order direction
    limit_match = re.search(r"\b(top|bottom|best|worst)\s+(\d+)", text)
    if limit_match:
        direction_word, n = limit_match.group(1), int(limit_match.group(2))
        parsed.limit = n
        parsed.order_direction = "DESC" if direction_word in DESCENDING_WORDS else "ASC"
        parsed.confidence_notes.append(f"Detected limit: {n} rows, {parsed.order_direction}")
    elif any(w in text.split() for w in SUPERLATIVE_ROW_WORDS) and not parsed.aggregation:
        parsed.limit = 1
        for w in text.split():
            if w in DESCENDING_WORDS:
                parsed.order_direction = "DESC"
                break
            if w in ASCENDING_WORDS:
                parsed.order_direction = "ASC"
                break
        parsed.confidence_notes.append(f"Detected single superlative row, {parsed.order_direction}")

    # 3. Detect GROUP BY vs ORDER BY from a "by X" style phrase.
    # "per X" / "for each X" / "each X" are unambiguous grouping cues.
    # A bare "by X" is ambiguous: "average salary BY department" means GROUP BY,
    # but "top 5 employees BY salary" means ORDER BY (sort key), not GROUP BY —
    # the presence of a row-limit ("top N") is what disambiguates it, since a
    # per-row sort makes far more sense than grouping in that context.
    strong_group_match = re.search(r"(?:per|for each|each)\s+([a-z_][a-z0-9_ ]*)", text)
    bare_by_match = re.search(r"\bby\s+([a-z_][a-z0-9_ ]*)", text)

    chosen_match = strong_group_match or bare_by_match
    if chosen_match:
        # "by department and city" -> several grouping columns
        parts = re.split(r"\s+and\s+|\s*,\s*|\s*&\s*", chosen_match.group(1).strip())
        candidate = parts[0].split()[0:3]
        matched_col = None
        for n_words in range(len(candidate), 0, -1):
            phrase = " ".join(candidate[:n_words])
            col = _match_column(phrase, schema_columns)
            if col:
                matched_col = col
                break

        extra_cols = []
        if matched_col:
            for part in parts[1:3]:
                extra, _ = _resolve_column_from_words(part.split()[:2], schema_columns, threshold=85)
                if extra and extra != matched_col and extra not in extra_cols:
                    extra_cols.append(extra)

        if matched_col:
            if strong_group_match or parsed.limit is None:
                parsed.group_by_column = matched_col
                parsed.group_by_extra = extra_cols
                parsed.confidence_notes.append(
                    "Detected GROUP BY: " + ", ".join(f"'{c}'" for c in [matched_col] + extra_cols)
                )
            else:
                # A limit ("top N") is already set — treat this as a sort key instead.
                parsed.order_by_column = matched_col
                parsed.confidence_notes.append(f"Detected ORDER BY (sort key): '{matched_col}'")

    # 4. Detect numeric comparison filters
    cmp_text = text                       # each match is blanked out so later patterns can't re-read it
    for pattern, operator in COMPARISON_PATTERNS:
        m = pattern.search(cmp_text)
        if m:
            cmp_text = cmp_text[:m.start()] + " " * (m.end() - m.start()) + cmp_text[m.end():]
            value = m.group(1)
            pre_text = text[:m.start()].strip().split()
            candidate_words = pre_text[-3:] if len(pre_text) >= 3 else pre_text
            post_words = text[m.end():].split()[:3]
            cue_words = m.group(0).split()[:-1]            # "older than" -> ["older", "than"]
            col = _resolve_comparison_column(candidate_words, schema_columns, text, post_words, cue_words)
            if col:
                parsed.filters.append((col, operator, value))
                parsed.confidence_notes.append(f"Detected filter: {col} {operator} {value}")

    # 4b. Numeric equality ("year 3", "satisfaction of 5", "no backlogs")
    for col, op, val in _numeric_equality_filters(text, parsed, table_name, db_path, schema_columns):
        parsed.filters.append((col, op, val))
        parsed.confidence_notes.append(f"Detected filter: {col} = {val}")

    # 5a. Exact whole-word match of stored category values ('HR', 'New York', ...),
    # including negation ("not in sales" -> !=).
    taken = {f[0] for f in parsed.filters}
    for col, op, val in _find_exact_value_filters(text, table_name, db_path, schema_columns, taken):
        parsed.filters.append((col, op, val))
        shown = ", ".join(f"'{x}'" for x in val) if isinstance(val, list) else f"'{val}'"
        sym = {"!=": "!=", "IN": "in"}.get(op, "=")
        parsed.confidence_notes.append(f"Detected value filter: {col} {sym} {shown}")

    # 5b. Fuzzy fallback: noun phrases matched against real data (typos, plurals)
    for chunk in doc.noun_chunks:
        phrase = chunk.text.strip()
        words = [w for w in phrase.split() if w not in STOPWORDS_FOR_MATCHING]
        if not words:
            continue
        cleaned_phrase = " ".join(words)
        if len(cleaned_phrase) < 3:
            continue
        col, val = _find_value_column(cleaned_phrase, table_name, db_path, schema_columns)
        if col and val:
            if not any(f[0] == col for f in parsed.filters):
                idx = text.find(cleaned_phrase)
                op = "!=" if idx >= 0 and _is_negated(text, idx) else "="
                parsed.filters.append((col, op, val))
                parsed.confidence_notes.append(f"Detected value filter: {col} {op} '{val}' (from '{cleaned_phrase}')")

    # 6. Detect the target column for aggregation (or plain selection).
    # Skipped for COUNT: COUNT(*) never needs a target column, and trying to
    # find one risks matching an unrelated noun (e.g. "employees" -> "employee_id").
    if parsed.aggregation != "COUNT":
        candidate_nouns = [token.lemma_ for token in doc if token.pos_ in ("NOUN", "PROPN")]
        for noun in candidate_nouns:
            if noun in STOPWORDS_FOR_MATCHING:
                continue
            col = _match_column(noun, _columns_without_ids(schema_columns, text))
            if col and col != parsed.group_by_column and not any(f[0] == col for f in parsed.filters):
                parsed.agg_column = col
                parsed.confidence_notes.append(f"Detected target column: '{col}' (from '{noun}')")
                break

    if parsed.limit and not parsed.order_by_column:
        if parsed.agg_column and not parsed.aggregation and _is_text_column(table_name, db_path, parsed.agg_column):
            # "which carrier is the best": 'carrier' is a category, not something to rank by
            parsed.agg_column = None
            parsed.confidence_notes = [n for n in parsed.confidence_notes
                                       if not n.startswith("Detected target column")]
        parsed.order_by_column = parsed.agg_column

    # "which doctor is the best": a superlative needs a measure to rank by.
    # With none found, decline instead of returning an arbitrary row.
    only_superlative = (
        parsed.limit == 1 and not parsed.order_by_column and not parsed.agg_column
        and not parsed.group_by_column and not parsed.aggregation and not parsed.filters
        and parsed.confidence_notes
        and all(n.startswith("Detected single superlative row") for n in parsed.confidence_notes))
    if only_superlative:
        parsed.confidence_notes = []

    return parsed


def build_sql(parsed: ParsedQuery, table_name: str) -> str:
    """Assemble a SQL query string from a ParsedQuery."""
    select_parts = []
    group_by_clause = ""
    order_by_clause = ""
    limit_clause = ""
    where_clause = ""

    group_cols = ([parsed.group_by_column] + list(parsed.group_by_extra)) if parsed.group_by_column else []
    for gc in group_cols:
        select_parts.append(f'"{gc}"')

    if parsed.aggregation and parsed.agg_column:
        if parsed.aggregation == "COUNT":
            select_parts.append("COUNT(*) AS count")
        else:
            select_parts.append(f'{parsed.aggregation}("{parsed.agg_column}") AS {parsed.aggregation.lower()}_{parsed.agg_column}')
    elif parsed.aggregation == "COUNT":
        select_parts.append("COUNT(*) AS count")

    if not select_parts:
        select_parts = ["*"]

    select_clause = ", ".join(select_parts)

    if parsed.filters:
        conditions = []
        for col, op, val in parsed.filters:
            if op == "IN":
                conditions.append(f'"{col}" IN (' + ", ".join(_sql_quote(x) for x in val) + ")")
            elif op == "YEAR_IN":
                conditions.append(f"strftime('%Y', \"{col}\") IN (" + ", ".join(_sql_quote(y) for y in val) + ")")
            elif op in ("=", "!="):
                conditions.append(f'"{col}" {op} {_sql_quote(val)}')
            else:
                conditions.append(f'"{col}" {op} {val}')
        where_clause = " WHERE " + " AND ".join(conditions)

    if group_cols:
        group_by_clause = " GROUP BY " + ", ".join(f'"{gc}"' for gc in group_cols)

    if parsed.order_by_column:
        order_col = parsed.order_by_column
        if parsed.aggregation and parsed.aggregation != "COUNT" and order_col == parsed.agg_column:
            order_col = f"{parsed.aggregation.lower()}_{parsed.agg_column}"
        elif parsed.aggregation == "COUNT":
            order_col = "count"
        else:
            order_col = f'"{order_col}"'
        order_by_clause = f' ORDER BY {order_col} {parsed.order_direction}'
    elif parsed.aggregation and parsed.group_by_column:
        if parsed.aggregation == "COUNT":
            agg_alias = "count"
        elif parsed.agg_column:
            agg_alias = f"{parsed.aggregation.lower()}_{parsed.agg_column}"
        else:
            agg_alias = "count"
        order_by_clause = f' ORDER BY {agg_alias} DESC'

    if parsed.limit:
        limit_clause = f' LIMIT {parsed.limit}'
    elif not parsed.aggregation and not parsed.group_by_column:
        limit_clause = ' LIMIT 100'

    sql = f'SELECT {select_clause} FROM "{table_name}"{where_clause}{group_by_clause}{order_by_clause}{limit_clause}'
    return sql


def question_to_sql(question: str, table_name: str, db_path: str, schema_columns: list) -> dict:
    """
    Full pipeline: question -> parsed intent -> SQL string.

    Returns {"sql": str, "notes": list[str], "parsed": ParsedQuery}
    """
    parsed = parse_question(question, table_name, db_path, schema_columns)
    sql = build_sql(parsed, table_name)
    return {"sql": sql, "notes": parsed.confidence_notes, "parsed": parsed}
