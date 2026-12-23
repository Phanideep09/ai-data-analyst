# AI Data Analyst — offline, explainable, tested

Upload a messy CSV / Excel / JSON file. The app **cleans it and reports what it changed**, loads it
into SQLite, lets you **ask questions in plain English** (and refine them: *"what about Chicago?"*),
shows the **SQL it generated**, a table and a chart, and **finds insights on its own**.
No LLM, no API, no internet after setup — every answer can be traced line by line.

| | |
|---|---|
| **Accuracy, measured** | 97.8% on a fresh held-out dataset (45/46), 90.2% on the first held-out set (37/41) — [method and every failure](evaluation/RESULTS.md) |
| **Knows what it doesn't know** | Declines predictions / "why" / actions; abstains when part of your question went unused. Out-of-scope questions declined: 3 of 5 on the held-out sets (10 of 10 after the fixes they drove — not independent evidence) |
| **Doesn't cry wolf** | Significance-tested insights with multiple-comparison correction: 5.5% false-positive rate on 200 random-noise datasets (target 5%) |
| **Safe by construction** | Queries run on a **read-only** connection and must be a single `SELECT` ([tests](test_security.py)) |
| **Tested** | 228 automated tests (~1,200 lines): unit, integration, UI (Streamlit AppTest), benchmark gate in CI |
| **Fast** | Insights on 100K rows in 1–4 s |

## What it does

```mermaid
flowchart LR
  A[Upload<br/>CSV · Excel · JSON] --> B[Ingestion<br/>encoding + delimiter detection]
  B --> C[Cleaning<br/>types · nulls · dupes · outliers<br/>quality score before/after]
  C --> D[(SQLite<br/>read-only queries)]
  C --> I[Insights engine<br/>Fisher-z · permutation tests · Bonferroni]
  Q[Question] --> G{Out of scope?}
  G -- yes --> X[Decline + explain]
  G -- no --> P[Parse<br/>spaCy · rules · rapidfuzz]
  P --> F[Follow-up merge<br/>context from last question]
  F --> S[SQL builder] --> D --> R[Table + auto chart]
  I --> H[Insights view · HTML report]
```

1. **Ingestion** — CSV/TSV/Excel (multi-sheet)/JSON with encoding and delimiter detection.
2. **Cleaning** — whitespace, null-likes, type inference (ZIP codes keep leading zeros), column-level
   casing (`ER`/`er` → one category), imputation, de-duplication, IQR outlier clipping; a 0–100
   quality score before/after and a log of every operation.
3. **Ask** — aggregations, grouping (one or many columns), filters, ranges, `between`, years
   (`in 2021 or 2022`, `after 2020`, *last year* relative to your data), negation, several values
   (`chicago or boston`), above/below average, rankings, superlatives.
4. **Follow-ups** — the previous question is kept as structure and refined by explicit rules
   (add/replace/remove filters, change measure or grouping, top-N, sort). Every follow-up shows
   *"interpreted as: …"*. A fresh question never inherits old context.
5. **Insights** — ~a dozen insight types ranked Critical → Info (data quality incl. *what imputation
   distorted*, skew, imbalance, correlations, group differences, cohorts/seasonality, trends,
   concentration). Ask *"any insights?"* in the chat or open the Insights view.
6. **Report** — one click builds a self-contained offline HTML report (cleaning + findings + charts).

## Honest benchmark

178 questions over four synthetic datasets with *different* schemas (sales, students, hospital,
logistics), gold answers computed by pandas. Protocol: write questions first → tune on dev sets
only → run a held-out set **once** → fix → get a **fresh** held-out set.

| Round | Data | Accuracy | Confidently wrong |
|---|---|---:|---:|
| 0 · dev baseline | sales + students | 88.9% | 9 |
| 1 · held-out | hospital | **90.2%** | 4 |
| 2 · fresh held-out | logistics | **97.8%** | 1 |

The first run showed the engine **never said "I don't know"** — it answered even *"predict next year's
revenue"*. That drove the scope guard and the unused-number check. The held-out run also exposed a bug
in the **cleaner** (acronym `ER` split into `ER`/`Er`). Limitations (single author, synthetic data,
small samples) are in [`evaluation/RESULTS.md`](evaluation/RESULTS.md) — read them before quoting a number.

## Run it

```bash
pip install -r requirements.txt && python -m spacy download en_core_web_sm
streamlit run app.py            # upload sample_data/messy_employees.csv to try it
```

`make setup | test | eval | run`, or `make docker` (the Dockerfile and CI workflow were written but
**not executed** in my build environment, which had no Docker or GitHub runner — the same commands run
locally via `make`).

Try: `average salary by department` → `what about chicago` → `and the total` → `top 3` →
`employees not in sales or hr` → `any insights?`

## Tests

```bash
python -m pytest -q                                   # 228 tests, ~25 s
python -m evaluation.run_eval --all --min-accuracy 0.95   # benchmark (exits 1 on regression)
```

| File | Covers |
|---|---|
| `test_engine.py` | ingestion, cleaning, database, NL-to-SQL patterns, charts |
| `test_nlp_rules.py` | rules found through the benchmark, each checked against pandas |
| `test_followup.py` | multi-turn conversations checked against pandas (+ mutation-tested) |
| `test_insights.py` | planted patterns must be found; pure noise must not produce findings |
| `test_security.py` | read-only enforcement, injection attempts |
| `test_report.py` | HTML report: sections, offline, HTML-escaped |
| `test_evaluation.py` | benchmark regression gate |
| `test_app.py` | end-to-end UI flows |

## Structure

```
app.py            Streamlit UI            ingestion.py   file loading
cleaning.py       cleaning + quality      database.py    SQLite + read-only query layer
nlp_engine.py     question -> SQL         followup.py    conversational context
insights.py       pattern detection       report.py      HTML report
visualization.py  auto charts             evaluation/    benchmark datasets, questions, harness
INTERVIEW_GUIDE.md  resume bullets, demo script, Q&A, exercises
```

## Known limitations

- Pattern-based language understanding, not general NLU; unusual phrasings fall back to "I didn't
  understand" (by design) or, rarely, a wrong answer — the benchmark measures how often.
- Context is one step deep; filters across *different* columns are AND-only; no joins; whole-year dates.
- Cleaning imputes automatically (median/mode). That is a default, not truth — the insights engine
  flags which columns it distorted.
- Insights report association, not causation; group tests run on a 5,000-row sample.
- Benchmarks are synthetic, author-written, and small — see `evaluation/RESULTS.md`.

## Bugs found by testing against reality (a sample)

Dropped filters (`hr` returned the global max), ignored negation, `AVG(department)`, `chicago or
boston` returning only Chicago, `earn more than X` filtering on `employee_id`, `older than 60` read as
`= 60`, `ER`→`Er` category split in the cleaner, apostrophes breaking SQL, a chart that could never
render. Most returned *confident wrong answers* rather than errors — the reason the benchmark
measures confident-wrong separately from accuracy.

**Stack:** Python · pandas · SQLite · spaCy · rapidfuzz · Plotly · Streamlit · pytest
