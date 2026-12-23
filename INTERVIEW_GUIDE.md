# AI Data Analyst — Interview & Resume Guide

Everything below is checkable against the code. **Only put on your resume
what you can explain out loud** — the second half of this file is there to
get you to that point.

---

## 1. The 30-second pitch

> "I built an offline data-analyst tool. You upload a messy CSV, Excel or
> JSON file; it cleans it and shows a before-and-after quality report; then
> you can ask questions in plain English, and it answers with the SQL it
> generated, a table and a chart. It also scans the data for insights and
> remembers the previous question so you can say things like 'what about
> Chicago?'. There's no LLM or API — the language understanding is my own
> rule-based engine, so every answer is explainable line by line."

---

## 2. Resume bullets (pick 3–4; every number is verified)

**Project: AI Data Analyst** — Python, pandas, SQLite, spaCy, rapidfuzz, Plotly, Streamlit

- Built an offline NL-to-SQL analyst (cleaning with a before/after quality report, rule-based
  question parsing, multi-turn follow-ups, auto-charts) with no LLM or external API; every answer is
  traceable to the SQL it generated.
- Designed an evaluation harness — 178 questions across 4 datasets with different schemas, gold
  answers computed in pandas — and ran it with a strict protocol (tune on dev sets, run held-out
  data once). Measured **90.2%** on the first held-out set and **97.8%** on a fresh one; confidently-wrong
  answers went 9 of 81 (first dev run) → 4 of 41 → 1 of 46 (held-out sets); published the failures and limitations.
- Found, through that benchmark, that the engine never abstained and answered even out-of-scope
  questions; added scope and unused-input guards so it now declines instead of guessing.
- Built an insights engine using Fisher-z and permutation tests with Bonferroni correction;
  measured a 5.5% false-positive rate on 200 random-noise datasets (target 5%).
- Hardened the query layer: read-only SQLite connection plus single-SELECT validation, with tests
  for injection attempts. 228 automated tests, CI benchmark gate that fails the build on regression.

**Do not claim:** users, deployment, "99% accuracy", or that the held-out numbers generalise to real
company data — they are synthetic, author-written, and small. Say that yourself; it reads as rigour.

---

## 3. A 3-minute demo script

1. Upload `sample_data/messy_employees.csv` → show the **cleaning report**
   (what was fixed, quality 91.5 → 96.1).
2. Build the database → ask `average salary by department`; point at the
   generated SQL and the auto-chosen bar chart.
3. Ask `what about chicago` → show **"interpreted as"** and the 🧠 context line.
   Then `and the total`, then `top 3`.
4. Ask `employees not in sales or hr` → "this used to silently include Sales;
   finding that bug is why I test with adversarial questions."
5. Ask `any insights?` → show the data-quality findings and the honest
   "No significant differences between groups".
6. Show `evaluation/RESULTS.md`: "here is where it failed, and what I changed."
7. Close with limits: "it's pattern-based, one-step context, no joins."

---

## 4. Questions you should expect — and the honest answers

**Why not just call an LLM?**
Offline (no data leaves the machine), free, deterministic, and explainable —
I can show exactly why a question became a given query. The trade-off is
coverage: it handles defined patterns, not arbitrary language.

**Walk me through how a question becomes SQL.**
`nlp_engine.parse_question`: spaCy tokenizes; regex patterns detect intent
(aggregation word, "by X" grouping, "top N", comparisons, `between`, years,
negation); `rapidfuzz` fuzzy-matches words to column names; stored category
values are matched by exact whole-word lookup against the data (so "HR"
works — fuzzy matching on 2 letters is too noisy). That produces a
`ParsedQuery` object; `build_sql` turns it into SQL.

**How do follow-ups work?**
`followup.py` keeps the last `ParsedQuery`. A new message is parsed alone;
if it starts with a cue ("and", "what about"), refers back ("filter that"),
or is a short bare filter, the fragment is merged by rules — a new value on the
same column replaces the old one, different columns add, "or boston" unions.
Fresh questions never inherit context. The merged query is restated in English
so the user can verify it.

**Why median imputation? What's wrong with it?**
Robust to outliers, but it flattens variance and creates a spike at the median;
mode-filling a category inflates the most common value. The insights engine
measures exactly that (e.g. New York's share rose from 54.6% to 60.5% after
filling missing cities) so the user knows which columns to distrust.

**What is a permutation test? Why use it?**
To ask "do these group means really differ?", shuffle the group labels many
times and see how often chance alone produces a gap as big as the real one.
That fraction is the p-value. It makes no normality assumption, which matters
for skewed data like salaries.

**What is Bonferroni and why does it matter here?**
If you run 20 tests at 5%, you expect one false alarm by luck. Dividing the
threshold by the number of tests keeps the *overall* false-alarm rate near 5%.
I verified it: across 200 random datasets, 5.5% had a spurious group
difference, and none had a spurious correlation or trend.

**What's eta-squared?** Share of the variation in a measure explained by the
grouping. I label it small below 0.06, medium from 0.06, and large from 0.14.

**How do you avoid SQL injection?**
Layers: string values are escaped; `run_query` accepts only a single SELECT; and
the connection is opened read-only (`mode=ro`, `query_only`), so even a query that
slipped past validation cannot modify data. Parameterised queries would still be
cleaner than escaping, and I'd move to them next.

**What are the limits?**
Pattern-based (no general language understanding), one-step context, no joins,
group tests run on a 5,000-row sample for speed, whole-year dates only.
Volunteering these is a strength, not a weakness.

**How do you know it works?**
I built a benchmark: 178 questions over four datasets with different schemas,
gold answers from pandas. I tuned on two, ran a third once (90.2%), fixed what it
exposed, then ran a fourth fresh set (97.8%). The 100% I now get on all four is
*not* evidence — I fixed those failures — so I quote the held-out numbers and the
caveats: one author, synthetic data, ~45 questions per set.

**What was the most interesting thing the benchmark showed?**
The engine never said "I don't know". Accuracy was 89%, but the real problem was
that wrong answers looked exactly like right ones. So I measured confident-wrong
separately, and added guards: decline predictions/"why", and abstain when a number in
the question never reached the SQL.

**What would you do next?**
Parameterised queries; month/quarter dates; multi-table joins; a second question
author to reduce author bias; real-world messy schemas (cryptic column names).

**"Did you use AI to build this?"**
Say it plainly if it's true — most engineers use AI tools now. Then show you
own it: explain the design decisions above, and *change something live*
(see exercises below). Interviewers probe understanding, not tool use.

---

## 5. Make it yours — do these before interviews

You'll defend this far better after touching the code yourself. Each exercise
is small and has a test you can run.

1. **Add a synonym.** In `nlp_engine.SYNONYM_COLUMN_HINTS`, add a new entry
   such as `({"revenue", "turnover"}, r"sales|revenue")`. Write a test in
   `test_engine.py` for "employees with turnover over 5000". *(Teaches: column resolution.)*
2. **Add an aggregation word.** Make "median" work (SQLite has no `MEDIAN`, so
   think about how). *(Teaches: where intent detection lives.)*
3. **Break a rule and watch a test fail.** Comment out the replace logic in
   `followup._merge_filters`; run `pytest test_followup.py`; read which tests
   fail and why. *(Teaches: what the tests protect.)*
4. **Plant a pattern.** In `test_insights.py`'s `planted` fixture, add a new
   relationship and assert the engine finds it.
5. **Trace one question by hand.** Put a `print(parsed.__dict__)` in
   `question_to_sql`, ask `top 3 departments by average salary`, and explain
   every field out loud.
6. **Re-measure a number.** Re-run the noise check (seeds, 200 datasets) and
   reproduce the 5.5% yourself.

If you can do 1, 3 and 5 live, you can defend the project.
