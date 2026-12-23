"""
followup.py — Conversational context for the NL-to-SQL engine.

Lets a user refine the previous question instead of retyping it:

    "average salary by department"
    "what about chicago"            -> same query, filtered to Chicago
    "and the total"                 -> same query, SUM instead of AVG
    "top 3"                         -> same query, ranked, limit 3
    "break that down by city"       -> same filters, grouped by city
    "what about last year"          -> swaps the date filter

How it works (no LLM, fully explainable): the previous question's parsed
structure (a ParsedQuery) is kept as context. A new message is first parsed
on its own; if it looks like a follow-up, the *fragment* is merged into the
previous structure by explicit rules (add/replace filters, swap aggregation,
change grouping, change ranking, remove filters) and the SQL is rebuilt.
The merged query is restated in plain English ("Interpreted as: ...") so the
user can always see exactly what the engine understood.

A message is treated as a follow-up when it
  - starts with a continuation cue ("and", "now", "what about", "only", ...), or
  - refers back explicitly ("of those", "filter that", "sort it by ..."), or
  - is a short bare filter with no verb of its own ("in chicago", "hr only").
Otherwise it's a fresh question and previous context is NOT applied — a
standalone question must never be silently polluted by an earlier one.
"""

import copy
import re

from nlp_engine import (ParsedQuery, parse_question, build_sql)

START_CUE = re.compile(
    r"^(?:and|also|now|then|ok|okay|so|but|what about|how about|what if|same|only|just|"
    r"instead|except|filter|restrict|narrow|keep|sort|order|rank|break|split|group|"
    r"remove|clear|drop|ignore|without|exclude|limit)\b")

REF_PHRASES = re.compile(
    r"\b(?:of|from|in|to|for|on|among|within) (?:that|those|them|these)\b"
    r"|\b(?:that|those|them|these) (?:by|to|into|only|down|per)\b"
    r"|\b(?:filter|sort|order|rank|break|group|split|narrow|restrict|limit|show|keep) "
    r"(?:that|those|them|these|it)\b")

STANDALONE_START = re.compile(
    r"^(?:show|list|find|get|give|display|tell|who|which|what is|what are|what's|"
    r"how many|how much|count|average|total|sum|top|bottom|best|worst)\b")

CLEAR_RE = re.compile(
    r"\b(?:remove|clear|drop|ignore|reset|undo|forget|without)\b.*"
    r"\b(?:filters?|conditions?|restrictions?)\b")

BARE_RANKING = re.compile(r"(?:the\s+)?(?:top|bottom|best|worst)\s+\d{1,3}(?:\s+(?:only|ones|of them))?")
SORT_RE = re.compile(r"\b(?:sort|order|rank|arrange)(?:ed)?\b")
ASC_RE = re.compile(r"\b(?:ascending|asc|lowest first|smallest first|low to high|least first)\b")
DESC_RE = re.compile(r"\b(?:descending|desc|highest first|largest first|biggest first|high to low)\b")
PER_RE = re.compile(r"\b(?:per|for each|each)\b")
LIMIT_RE = re.compile(r"\b(?:limit(?: it| that| them)? to|only|just|first|show)\s+(?:the\s+)?(?:top\s+|first\s+)?(\d{1,3})\b")
YEAR_SHORTHAND = re.compile(r"^(what about|how about|and|also|now|then|only|just)\s+((?:19|20)\d{2})\b")
EXPLICIT_MINMAX = re.compile(r"\b(?:max|maximum|min|minimum)\b")

UNION_CUE = re.compile(r"^(?:or|plus|and also|also include|include|as well as|along with)\b")

# Words that signal a prediction, an explanation or an action — things a
# descriptive analytics tool must decline instead of answering with an
# unrelated query. (A word that is also part of a column name is exempt.)
OUT_OF_SCOPE = re.compile(
    r"\b(predict\w*|forecast\w*|projection\w*|will|would|should|recommend\w*|suggest\w*|advice|advise|"
    r"why|reasons?|causes?|caused|because|e-?mails?|send|notify|schedule|remind\w*|alerts?)\b")
_NUMBER_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")

_OP_TEXT = {"=": "=", "==": "=", "IN": "in", "YEAR_IN": "in", "!=": "≠", ">": ">", "<": "<", ">=": "≥", "<=": "≤"}
_AGG_TEXT = {"AVG": "average", "SUM": "total", "MAX": "highest", "MIN": "lowest"}


# ---------------------------------------------------------------------------
# Plain-English restatement
# ---------------------------------------------------------------------------

def describe_query(p: ParsedQuery) -> str:
    """Restate a parsed query in plain English, e.g.
    'average salary by department where city = Chicago, top 3'."""
    if p.aggregation == "COUNT":
        what = "count of rows"
    elif p.aggregation and p.agg_column:
        what = f"{_AGG_TEXT.get(p.aggregation, p.aggregation.lower())} {p.agg_column}"
    else:
        what = "rows"
    parts = [what]

    groups = ([p.group_by_column] + list(p.group_by_extra)) if p.group_by_column else []
    if groups:
        parts.append("by " + ", ".join(groups))

    conds = []
    skip = set()
    for i, (col, op, val) in enumerate(p.filters):
        if i in skip:
            continue
        if _is_date_value(val) and op == ">=":
            # collapse [YYYY-01-01, YYYY+1-01-01) into "in YYYY"
            for j, (c2, o2, v2) in enumerate(p.filters):
                if (j != i and c2 == col and o2 == "<" and _is_date_value(v2)
                        and val.endswith("-01-01'") and v2.endswith("-01-01'")
                        and int(v2[1:5]) == int(val[1:5]) + 1):
                    conds.append(f"{col} in {val[1:5]}")
                    skip.add(j)
                    break
            else:
                conds.append(f"{col} from {_short_date(val)}")
            continue
        if _is_date_value(val) and op == "<":
            conds.append(f"{col} before {_short_date(val)}")
        elif isinstance(val, str) and val.startswith("(SELECT AVG"):
            conds.append(f"{col} {'above' if op == '>' else 'below'} average")
        else:
            conds.append(f"{col} {_OP_TEXT.get(op, op)} {_val_text(val)}")
    if conds:
        parts.append("where " + " and ".join(conds))

    text = " ".join(parts)
    if p.limit:
        direction = "top" if p.order_direction == "DESC" else "bottom"
        text += f", {direction} {p.limit}"
    elif p.order_by_column and not p.aggregation:
        text += f", sorted by {p.order_by_column} ({'high→low' if p.order_direction == 'DESC' else 'low→high'})"
    return text


# ---------------------------------------------------------------------------
# Merge rules
# ---------------------------------------------------------------------------

def _val_text(v) -> str:
    if isinstance(v, list):
        return ", ".join(str(x) for x in v)
    return str(v).strip(chr(39))


def _is_date_filter(flt) -> bool:
    return flt[1] == "YEAR_IN" or _is_date_value(flt[2])


def _is_date_value(v) -> bool:
    return isinstance(v, str) and bool(re.match(r"^'\d{4}-\d{2}-\d{2}'$", v))


def _short_date(v: str) -> str:
    inner = v.strip("'")
    return inner[:4] if inner.endswith("-01-01") else inner


def _merge_filters(old: list, new: list) -> list:
    """Add new filters to old ones. A new filter on a column REPLACES the old
    one(s) on that column where keeping both would be contradictory or
    pointless ('city = New York' then 'what about Chicago'); numeric bounds
    with a different operator are kept so ranges can be built up."""
    result = list(old)
    by_col = {}
    for col, op, val in new:
        by_col.setdefault(col, []).append((op, val))
    for col, items in by_col.items():
        new_ops = {op for op, _ in items}
        if any(o == "YEAR_IN" or _is_date_value(v) for o, v in items):
            # a new time window replaces any earlier one on that column
            result = [f for f in result if not (f[0] == col and _is_date_filter(f))]
            continue

        def clashes(f):
            if f[0] != col:
                return False
            if f[1] in ("=", "!=", "IN", "=="):
                # two exclusions ("not HR", then "not Sales") can both stand
                return not (f[1] == "!=" and new_ops == {"!="})
            return f[1] in new_ops

        result = [f for f in result if not clashes(f)]
    result.extend(new)
    return result


def _union_filters(old: list, new: list) -> tuple:
    """'or boston' after 'in chicago' -> city IN (Chicago, Boston).
    Returns (filters, merged_any)."""
    result, merged_any = list(old), False
    for col, op, val in new:
        incoming = val if isinstance(val, list) else [val]
        for i, (c2, o2, v2) in enumerate(result):
            if c2 == col and o2 in ("=", "IN") and op in ("=", "IN"):
                existing = v2 if isinstance(v2, list) else [v2]
                combined = existing + [x for x in incoming if x not in existing]
                result[i] = (col, "IN" if len(combined) > 1 else "=",
                             combined if len(combined) > 1 else combined[0])
                merged_any = True
                break
        else:
            result.append((col, op, val))
            merged_any = True
    return result, merged_any


def _remove_filters(filters: list, text: str, columns: list) -> tuple:
    """Handle 'remove the city filter' / 'clear filters' / 'without the chicago filter'.
    Returns (remaining_filters, n_removed)."""
    named = [f for f in filters
             if str(f[0]).lower().replace("_", " ") in text.replace("_", " ")
             or any(v.strip("'").lower() in text
                    for v in (f[2] if isinstance(f[2], list) else [str(f[2])]))]
    if named:
        remaining = [f for f in filters if f not in named]
    else:
        remaining = []                      # no specific target -> clear all
    return remaining, len(filters) - len(remaining)


def _merge(prev: ParsedQuery, frag: ParsedQuery, text: str) -> tuple:
    """Apply a parsed follow-up fragment onto the previous query.

    Returns (merged_query, changes: list[str], unresolved: str|None)."""
    m = copy.deepcopy(prev)
    m.confidence_notes = []
    changes = []

    sort_cue = bool(SORT_RE.search(text))
    wants_asc, wants_desc = bool(ASC_RE.search(text)), bool(DESC_RE.search(text))

    # "sort that by salary": the engine's generic parser reads "by X" as GROUP BY;
    # with a sort cue (and no 'per/each') it means ORDER BY instead.
    if sort_cue and frag.group_by_column and not PER_RE.search(text):
        frag.order_by_column = frag.order_by_column or frag.group_by_column
        frag.group_by_column, frag.group_by_extra = None, []

    # --- filters ---
    if frag.filters and UNION_CUE.match(text):
        m.filters, merged_any = _union_filters(m.filters, frag.filters)
        if not merged_any:
            m.filters = _merge_filters(m.filters, frag.filters)
        changes.append("also include " + ", ".join(f"{c} {_val_text(v)}" for c, _, v in frag.filters))
    elif frag.filters:
        m.filters = _merge_filters(m.filters, frag.filters)
        changes.append("filter " + ", ".join(
            f"{c} {_OP_TEXT.get(o, o)} {_val_text(v)}" for c, o, v in frag.filters))

    # --- aggregation / metric ---
    if frag.aggregation:
        only_superlative = (frag.aggregation in ("MIN", "MAX")
                            and not EXPLICIT_MINMAX.search(text))
        ranking = bool(m.limit and m.order_by_column)
        if only_superlative and ranking:
            # "and the lowest?" after "which department has the highest average salary"
            m.order_direction = "ASC" if frag.aggregation == "MIN" else "DESC"
            changes.append("ranking direction → " + ("lowest first" if m.order_direction == "ASC" else "highest first"))
        else:
            metric = frag.agg_column or m.agg_column or m.order_by_column
            if frag.aggregation != "COUNT" and not metric:
                return m, changes, (f"I'm not sure which column to take the {_AGG_TEXT.get(frag.aggregation, 'value')} of — "
                                    f"try naming it, e.g. “what about the {_AGG_TEXT.get(frag.aggregation, 'average')} salary”.")
            old_metric = m.agg_column
            m.aggregation = frag.aggregation
            m.agg_column = None if frag.aggregation == "COUNT" else metric
            if m.order_by_column == old_metric and m.agg_column:
                m.order_by_column = m.agg_column
            changes.append(f"measure → {_AGG_TEXT.get(frag.aggregation, 'count')}"
                           + (f" {m.agg_column}" if m.agg_column else ""))
    elif frag.agg_column and not frag.filters and frag.agg_column != m.agg_column:
        # "what about performance score": swap the measure being summarised
        old_metric = m.agg_column
        if m.aggregation and m.aggregation != "COUNT":
            m.agg_column = frag.agg_column
            if m.order_by_column == old_metric:
                m.order_by_column = frag.agg_column
            changes.append(f"measure → {frag.agg_column}")
        elif m.order_by_column:
            m.order_by_column = frag.agg_column
            changes.append(f"sort column → {frag.agg_column}")

    # --- grouping ---
    if frag.group_by_column:
        if m.aggregation is None:
            m.aggregation = "COUNT"        # "break that down by city" on a row list
            m.limit, m.order_by_column = None, None
            changes.append("rows → counts (ranking dropped)")
        m.group_by_column = frag.group_by_column
        m.group_by_extra = list(frag.group_by_extra)
        changes.append("group by " + ", ".join([frag.group_by_column] + list(frag.group_by_extra)))

    # --- ranking / limit / order ---
    limit = frag.limit
    if limit is None:
        lm = LIMIT_RE.search(text)
        if lm and not frag.filters:
            limit = int(lm.group(1))
    if limit:
        m.limit = limit
        if frag.limit:
            m.order_direction = frag.order_direction
        if m.aggregation and m.group_by_column:
            m.order_by_column = m.agg_column or m.group_by_column
        elif frag.order_by_column:
            m.order_by_column = frag.order_by_column
        elif not m.order_by_column:
            m.order_by_column = m.agg_column
        changes.append(f"limit {limit}")
    if frag.order_by_column and not limit:
        m.order_by_column = frag.order_by_column
        changes.append(f"sort by {frag.order_by_column}")
    if wants_asc or wants_desc:
        m.order_direction = "ASC" if wants_asc else "DESC"
        if not m.order_by_column and m.aggregation and m.group_by_column:
            m.order_by_column = m.agg_column or m.group_by_column
        changes.append("order " + ("ascending" if wants_asc else "descending"))
    elif frag.order_by_column and not frag.limit and sort_cue:
        m.order_direction = "DESC"

    if not changes:
        return m, changes, ("I couldn't tell what to change about the previous question. "
                            "Try something like “only in Chicago”, “top 5”, or “break that down by city”.")
    return m, changes, None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def _out_of_scope_message(text: str, columns: list):
    col_words = {w for c in columns for w in re.split(r"[_\s]+", c.lower())}
    hits = [m.group(0) for m in OUT_OF_SCOPE.finditer(text) if m.group(0) not in col_words]
    if not hits:
        return None
    return (f"That looks like a prediction, an explanation or an action (“{hits[0]}”). I can only "
            "describe what's in your data — counts, averages, rankings, filters, trends and insights. "
            "For example: “average revenue by region”, or ask “any insights?”.")


def _unused_number_message(text: str, sql: str):
    """A number in the question that never reached the SQL means part of the
    question was silently ignored — decline instead of answering the wrong thing."""
    for n in _NUMBER_RE.findall(text):
        # "after 2022" is stored as >= '2023-01-01', so a year also counts if year+1 is present
        is_year = re.fullmatch(r"(?:19|20)\d{2}", n) is not None
        if n not in sql and not (is_year and str(int(n) + 1) in sql):
            return (f"I noticed the number {n} in your question but couldn't tell what it refers to, "
                    f"so I didn't guess. Try naming the column, e.g. “salary above {n}” or “year {n}”.")
    return None


def _is_bare_filter(text: str, frag: ParsedQuery) -> bool:
    """Short fragment that is nothing but a filter: 'in chicago', 'hr only'."""
    return (bool(frag.filters)
            and len(text.split()) <= 6
            and not STANDALONE_START.match(text)
            and not frag.aggregation and not frag.group_by_column
            and not frag.limit and not frag.order_by_column and not frag.agg_column)


def ask(question: str, table_name: str, db_path: str, columns: list, context: "ParsedQuery | None" = None) -> dict:
    """Question -> SQL, with optional conversational context.

    Returns {
      "sql", "notes", "parsed",
      "understood": bool           # engine recognised some intent
      "followup": {"used": bool,   # was previous context applied?
                   "interpreted_as": str | None,
                   "changes": list[str],
                   "unresolved": str | None}   # message if a follow-up couldn't be resolved
    }
    """
    text = re.sub(r"[?.!]+\s*$", "", question.strip().lower())
    text = YEAR_SHORTHAND.sub(r"\1 in \2", text)          # "what about 2020" -> "what about in 2020"
    info = {"used": False, "interpreted_as": None, "changes": [], "unresolved": None}

    def standalone(frag: ParsedQuery) -> dict:
        sql = build_sql(frag, table_name)
        warn = _unused_number_message(text, sql) if frag.confidence_notes else None
        if warn:
            info["unresolved"] = warn
            return {"sql": sql, "notes": [], "parsed": frag, "understood": False, "followup": info}
        return {"sql": sql, "notes": frag.confidence_notes,
                "parsed": frag, "understood": bool(frag.confidence_notes), "followup": info}

    scope_msg = _out_of_scope_message(text, columns)
    if scope_msg:
        info["unresolved"] = scope_msg
        empty = ParsedQuery()
        return {"sql": build_sql(empty, table_name), "notes": [], "parsed": empty,
                "understood": False, "followup": info}

    if context is None:
        return standalone(parse_question(text, table_name, db_path, columns))

    cue = bool(START_CUE.match(text) or UNION_CUE.match(text) or REF_PHRASES.search(text)
               or BARE_RANKING.fullmatch(text))

    # "remove the city filter" — pure instruction, nothing to parse
    if cue and CLEAR_RE.search(text):
        merged = copy.deepcopy(context)
        merged.filters, n = _remove_filters(context.filters, text, columns)
        merged.confidence_notes = []
        if n == 0:
            info["unresolved"] = "There are no filters on the previous question to remove."
            return {"sql": build_sql(context, table_name), "notes": [], "parsed": context,
                    "understood": False, "followup": info}
        merged.confidence_notes = [f"Follow-up: removed {n} filter(s)"]
        info.update(used=True, interpreted_as=describe_query(merged), changes=[f"removed {n} filter(s)"])
        return {"sql": build_sql(merged, table_name), "notes": merged.confidence_notes,
                "parsed": merged, "understood": True, "followup": info}

    frag = parse_question(text, table_name, db_path, columns)

    if not cue and not _is_bare_filter(text, frag):
        return standalone(frag)                            # a fresh question: don't pollute it

    merged, changes, unresolved = _merge(context, frag, text)
    if unresolved:
        info["unresolved"] = unresolved
        return {"sql": build_sql(context, table_name), "notes": [], "parsed": context,
                "understood": False, "followup": info}

    warn = _unused_number_message(text, build_sql(merged, table_name))
    if warn:
        info["unresolved"] = warn
        return {"sql": build_sql(context, table_name), "notes": [], "parsed": context,
                "understood": False, "followup": info}

    note = "Follow-up applied to previous question: " + "; ".join(changes)
    merged.confidence_notes = [note] + [n for n in frag.confidence_notes if n not in note]
    info.update(used=True, interpreted_as=describe_query(merged), changes=changes)
    return {"sql": build_sql(merged, table_name), "notes": merged.confidence_notes,
            "parsed": merged, "understood": True, "followup": info}
