"""
app.py — Streamlit front-end for the offline AI Data Analyst.

Pipeline: upload a messy CSV/Excel/JSON file -> auto-clean it with a
before/after quality report -> load into a local SQLite database -> ask
questions in plain English -> a custom spaCy + pattern-matching engine
(no external API, fully offline) translates the question to SQL -> results
are shown as a table and an auto-selected chart.

Run with: streamlit run app.py
"""

import os
import tempfile
import uuid

import pandas as pd
import streamlit as st

from ingestion import load_file, get_sheet_names, preview
from cleaning import clean_data
from database import create_table, get_schema, run_query, get_sample_values
from followup import ask, describe_query
from visualization import auto_chart, chart_type_used, insight_chart
from report import build_html_report
from insights import generate_insights, summarize, insights_to_markdown, is_insight_request, SEVERITIES

st.set_page_config(page_title="AI Data Analyst", page_icon="📊", layout="wide")


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

def _init_state():
    defaults = {
        "stage": "upload",          # upload -> cleaned -> ready
        "raw_df": None,
        "cleaned_df": None,
        "cleaning_report": None,
        "table_name": None,
        "table_meta": None,
        "chat_history": [],         # list of dicts: question, sql, notes, result_df, chart, error
        "insights": None,           # list[Insight], computed lazily on first visit to the Insights view
        "context": None,            # ParsedQuery of the last understood question (for follow-ups)
        "report_html": None,        # cached full HTML report (built on demand)
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val
    # The database path must be created ONCE per session and stored in
    # session_state — Streamlit reruns this whole script on every
    # interaction, so anything computed at module scope (like a fresh
    # uuid) would regenerate on every rerun and silently point at a
    # different, empty database file.
    if "db_path" not in st.session_state:
        st.session_state.db_path = os.path.join(
            tempfile.gettempdir(), f"ai_analyst_{uuid.uuid4().hex[:8]}.db"
        )


_init_state()
DB_PATH = st.session_state.db_path


def reset_all():
    old_db_path = st.session_state.get("db_path")
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    if old_db_path and os.path.exists(old_db_path):
        os.remove(old_db_path)
    _init_state()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("📊 AI Data Analyst")
    st.caption("Fully offline — no external API, no cloud calls.")
    st.divider()
    st.markdown(
        "**Pipeline:**\n"
        "1. Upload a messy file\n"
        "2. Auto-clean with a quality report\n"
        "3. Ask questions in plain English\n"
        "4. Get SQL + table + chart back"
    )
    st.divider()
    if st.session_state.stage != "upload":
        if st.button("🔄 Start over with a new file", width="stretch"):
            reset_all()
            st.rerun()
    st.divider()
    st.caption(
        "Built with pandas, SQLite, spaCy, and rapidfuzz — the "
        "question-to-SQL engine is custom pattern matching, not an LLM."
    )


# ---------------------------------------------------------------------------
# Stage 1: Upload
# ---------------------------------------------------------------------------

st.title("AI Data Analyst")
st.caption("Upload messy data. Get a clean database and a chat interface to query it — no internet required.")

if st.session_state.stage == "upload":
    uploaded = st.file_uploader(
        "Upload a CSV, Excel, or JSON file",
        type=["csv", "tsv", "txt", "xlsx", "xls", "json"],
    )

    if uploaded is not None:
        # load_file needs a real path on disk, so persist the upload first.
        suffix = os.path.splitext(uploaded.name)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getbuffer())
            tmp_path = tmp.name

        try:
            sheet_names = get_sheet_names(tmp_path)
            chosen_sheet = None
            if len(sheet_names) > 1:
                chosen_sheet = st.selectbox("Multiple sheets found — pick one", sheet_names)

            tables = load_file(tmp_path, sheet_name=chosen_sheet)
            table_key = list(tables.keys())[0]
            df = tables[table_key]

            st.success(f"Loaded **{uploaded.name}** — {df.shape[0]:,} rows × {df.shape[1]} columns")

            info = preview(df)
            c1, c2, c3 = st.columns(3)
            c1.metric("Rows", f"{info['shape'][0]:,}")
            c2.metric("Columns", info["shape"][1])
            c3.metric("Missing cells", sum(info["missing_per_column"].values()))

            st.dataframe(info["head"], width="stretch")

            # Derive the table name from the ORIGINAL uploaded filename, not
            # from load_file's returned key — for CSV/JSON that key comes
            # from the temp file's random name (since load_file reads it
            # from disk), which would otherwise produce a meaningless table
            # name like "tmp9n3vuq0w". Excel multi-sheet uploads still use
            # the real sheet name, which IS meaningful.
            if len(tables) > 1 or (uploaded.name.lower().endswith((".xlsx", ".xls", ".xlsm")) and chosen_sheet):
                name_source = table_key
            else:
                name_source = os.path.splitext(uploaded.name)[0]
            table_name = "".join(c if c.isalnum() else "_" for c in name_source).strip("_") or "data"

            if st.button("🧹 Clean this data", type="primary"):
                st.session_state.raw_df = df
                st.session_state.table_name = table_name
                st.session_state.stage = "cleaned"
                st.rerun()

        except Exception as e:
            st.error(f"Couldn't load this file: {e}")
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Stage 2: Cleaning report
# ---------------------------------------------------------------------------

elif st.session_state.stage == "cleaned":
    df = st.session_state.raw_df

    if st.session_state.cleaned_df is None:
        with st.spinner("Cleaning data..."):
            cleaned_df, report = clean_data(df)
            st.session_state.cleaned_df = cleaned_df
            st.session_state.cleaning_report = report

    cleaned_df = st.session_state.cleaned_df
    report = st.session_state.cleaning_report.to_dict()

    st.header("Cleaning report")

    c1, c2, c3, c4 = st.columns(4)
    delta_quality = report["quality_after"] - report["quality_before"]
    c1.metric("Quality score", f"{report['quality_after']:.1f}/100", delta=f"{delta_quality:+.1f}")
    c2.metric("Rows", f"{report['rows_after']:,}", delta=report["rows_after"] - report["rows_before"])
    c3.metric("Missing cells", report["missing_after"], delta=report["missing_after"] - report["missing_before"])
    c4.metric("Duplicates removed", report["duplicates_removed"])

    st.progress(report["quality_after"] / 100, text=f"Data quality: {report['quality_after']:.1f}/100")

    with st.expander(f"What was fixed ({len(report['operations'])} operations)", expanded=True):
        severity_icon = {"HIGH": "🔴", "MED": "🟡", "LOW": "🔵", "INFO": "⚪"}
        for op in report["operations"]:
            st.markdown(f"{severity_icon.get(op['severity'], '•')} **{op['severity']}** — {op['description']}")

    st.subheader("Cleaned data preview")
    st.dataframe(cleaned_df.head(20), width="stretch")

    col_a, col_b = st.columns([1, 1])
    with col_a:
        if st.button("⬅️ Upload a different file"):
            reset_all()
            st.rerun()
    with col_b:
        if st.button("✅ Build database & start asking questions", type="primary"):
            with st.spinner("Creating database..."):
                meta = create_table(cleaned_df, st.session_state.table_name, DB_PATH)
                st.session_state.table_meta = meta
                st.session_state.stage = "ready"
            st.rerun()


# ---------------------------------------------------------------------------
# Stage 3: Chat / query interface
# ---------------------------------------------------------------------------

elif st.session_state.stage == "ready":
    meta = st.session_state.table_meta
    table_name = st.session_state.table_name

    with st.expander("📋 Table schema", expanded=False):
        schema = get_schema(DB_PATH)
        st.json(schema.get(table_name, {}))
        st.caption(f"{meta['row_count']:,} rows · primary key: `{meta['primary_key'] or 'none detected'}`")

    view = st.radio("View", ["💬 Ask questions", "💡 Insights"], horizontal=True,
                    label_visibility="collapsed", key="view")

    if view == "💬 Ask questions":
        st.header("Ask a question")
        st.caption("Try: \"average salary by department\", \"top 5 by revenue\", \"how many rows are in Chicago\" "
                   "— then keep going: \"what about boston\", \"and the total\", \"top 3\". "
                   "Or ask: \"any insights?\"")

        question = st.chat_input("Ask something about your data...")

        if question and is_insight_request(question):
            # "any insights?" -> answer from the insights engine, leave query context untouched
            if st.session_state.insights is None:
                with st.spinner("Scanning for patterns..."):
                    st.session_state.insights = generate_insights(
                        st.session_state.cleaned_df, st.session_state.raw_df)
            all_ins = st.session_state.insights
            top = [i for i in all_ins if i.severity != "INFO"][:5] or all_ins[:3]
            st.session_state.chat_history.append({
                "question": question, "sql": None, "notes": [], "result_df": None,
                "chart": None, "chart_label": None, "error": None, "clarify": None,
                "followup": None, "insights_answer": top, "insights_total": len(all_ins),
            })
        elif question:
            try:
                result = ask(question, table_name, DB_PATH, meta["columns"],
                             context=st.session_state.context)
                followup = result["followup"]
                if followup["unresolved"]:
                    # An ambiguous follow-up: say so instead of guessing.
                    st.session_state.chat_history.append({
                        "question": question, "sql": None, "notes": [], "result_df": None,
                        "chart": None, "chart_label": None, "error": None,
                        "clarify": followup["unresolved"], "followup": followup,
                    })
                else:
                    sql = result["sql"]
                    result_df = run_query(DB_PATH, sql)
                    sort_col = result["parsed"].order_by_column
                    chart = auto_chart(result_df, sort_column=sort_col)
                    chart_label = chart_type_used(result_df, sort_column=sort_col)
                    if result["understood"]:
                        st.session_state.context = result["parsed"]

                    st.session_state.chat_history.append({
                        "question": question,
                        "sql": sql,
                        "notes": result["notes"],
                        "result_df": result_df,
                        "chart": chart,
                        "chart_label": chart_label,
                        "error": None,
                        "clarify": None,
                        "followup": followup,
                    })
            except Exception as e:
                st.session_state.chat_history.append({
                    "question": question,
                    "sql": None,
                    "notes": [],
                    "result_df": None,
                    "chart": None,
                    "chart_label": None,
                    "error": str(e),
                    "clarify": None,
                    "followup": None,
                })

        # Conversation context: what the next message will be applied to.
        if st.session_state.context is not None:
            ctx_col, clear_col = st.columns([6, 1])
            ctx_col.caption(
                f"🧠 **Context:** {describe_query(st.session_state.context)} — "
                "refine it with e.g. “what about chicago”, “top 5”, “and the total”, "
                "“break that down by city”, “remove the filter”. A fresh question starts over.")
            if clear_col.button("Clear", key="clear_context", help="Forget the previous question"):
                st.session_state.context = None
                st.rerun()

        # Render conversation, most recent first
        for entry in reversed(st.session_state.chat_history):
            with st.chat_message("user"):
                st.write(entry["question"])

            with st.chat_message("assistant"):
                if entry.get("clarify"):
                    st.warning(entry["clarify"])
                    continue
                if entry["error"]:
                    st.error(f"Couldn't answer that: {entry['error']}")
                    continue

                if entry.get("insights_answer") is not None:
                    icons = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "🟢", "INFO": "🔵"}
                    for ins in entry["insights_answer"]:
                        st.markdown(f"{icons[ins.severity]} **{ins.title}**")
                        st.write(ins.message)
                        if ins.recommendation:
                            st.caption(f"💡 {ins.recommendation}")
                    st.caption(f"Top {len(entry['insights_answer'])} of {entry['insights_total']} findings.")
                    st.button("Open the full Insights view", key=f"open_insights_{id(entry)}",
                              on_click=lambda: st.session_state.update(view="💡 Insights"))
                    continue

                fu = entry.get("followup")
                if fu and fu["used"]:
                    st.caption(f"↪️ Follow-up — interpreted as: **{fu['interpreted_as']}**")

                st.code(entry["sql"], language="sql")

                if entry["notes"]:
                    st.caption(" · ".join(entry["notes"]))
                else:
                    st.caption(
                        "⚠️ Couldn't detect a specific intent in that question — "
                        "showing raw data instead. Try mentioning a column name, "
                        "an aggregation (average/total/count), or a filter."
                    )

                result_df = entry["result_df"]

                if result_df is not None and result_df.shape == (1, 1):
                    value = result_df.iloc[0, 0]
                    col_name = result_df.columns[0]
                    st.metric(col_name, f"{value:,.2f}" if isinstance(value, float) else value)
                elif result_df is not None and not result_df.empty:
                    tab1, tab2 = st.tabs(["📈 Chart", "📋 Table"])
                    with tab1:
                        if entry["chart"] is not None:
                            st.plotly_chart(entry["chart"], width="stretch")
                        else:
                            st.info(f"No chart for this shape of result ({entry['chart_label']}) — see the table.")
                    with tab2:
                        st.dataframe(result_df, width="stretch")
                        st.download_button(
                            "⬇️ Download as CSV",
                            result_df.to_csv(index=False),
                            file_name="query_result.csv",
                            mime="text/csv",
                            key=f"dl_{id(entry)}",
                        )
                else:
                    st.info("Query returned no rows.")


    else:
        st.header("Insights")
        st.caption("Patterns found automatically. Every relationship and group difference is "
                   "significance-tested and corrected for multiple comparisons, so what you see "
                   "here is unlikely to be noise.")

        if st.session_state.insights is None:
            with st.spinner("Scanning for patterns..."):
                st.session_state.insights = generate_insights(
                    st.session_state.cleaned_df, st.session_state.raw_df)
        insights = st.session_state.insights

        icons = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "🟢", "INFO": "🔵"}
        counts = summarize(insights)
        for col, sev in zip(st.columns(len(SEVERITIES)), SEVERITIES):
            col.metric(f"{icons[sev]} {sev.title()}", counts[sev])

        has_findings = any(counts[s] for s in SEVERITIES if s != "INFO")
        selected = st.multiselect(
            "Show severities", SEVERITIES,
            default=[s for s in SEVERITIES if s != "INFO"] if has_findings else SEVERITIES)

        dl1, dl2 = st.columns(2)
        dl1.download_button("⬇️ Insights (Markdown)",
                            insights_to_markdown(insights, f"Insights — {table_name}"),
                            file_name="insights_report.md", mime="text/markdown",
                            width="stretch")
        if st.session_state.report_html is None:
            if dl2.button("📄 Build full report (HTML)", width="stretch",
                          help="Cleaning report + findings + charts in one offline file"):
                with st.spinner("Building report..."):
                    st.session_state.report_html = build_html_report(
                        st.session_state.cleaned_df, insights, st.session_state.cleaning_report,
                        st.session_state.raw_df, title=f"Analysis report — {table_name}")
                st.rerun()
        else:
            dl2.download_button("⬇️ Full report (HTML)", st.session_state.report_html,
                                file_name=f"{table_name}_report.html", mime="text/html",
                                width="stretch")

        shown = [i for i in insights if i.severity in selected]
        if not shown:
            st.info("Nothing to show for the selected severities.")
        for n, ins in enumerate(shown):
            with st.container(border=True):
                st.markdown(f"{icons[ins.severity]} **{ins.title}**  \n:gray[{ins.category}]")
                st.write(ins.message)
                if ins.recommendation:
                    st.info(f"💡 {ins.recommendation}")
                fig = insight_chart(ins)
                if fig is not None:
                    st.plotly_chart(fig, width="stretch", key=f"insight_chart_{n}")
                if ins.evidence is not None and len(ins.evidence):
                    with st.expander("Supporting data"):
                        st.dataframe(ins.evidence, width="stretch")
