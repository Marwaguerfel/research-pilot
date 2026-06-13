import threading
import time
import os

import streamlit as st
import plotly.graph_objects as go
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="ResearchPilot",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Cached heavy resources ────────────────────────────────────────────────────

@st.cache_resource
def get_memory():
    from memory.store import ResearchMemory
    return ResearchMemory()


@st.cache_resource
def get_planner():
    from agent.planner import QuestionPlanner
    return QuestionPlanner()


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_research_pipeline(question: str, max_sub_questions: int, use_memory: bool):
    from agent.planner import QuestionPlanner
    from agent.parallel import ParallelResearcher
    from agent.reporter import ReportBuilder
    from evaluation.scorer import ReportScorer

    planner = QuestionPlanner()
    sub_questions = planner.decompose(question)[:max_sub_questions]

    researcher = ParallelResearcher()
    sub_results = researcher.research_all_sync(sub_questions, question)

    builder = ReportBuilder()
    report = builder.build(question, sub_results)
    report_md = builder.to_markdown(report)
    builder.save(report, question)

    scorer = ReportScorer()
    eval_result = scorer.score(question, report_md)

    return sub_questions, sub_results, report, report_md, eval_result


def run_in_thread(fn, *args):
    """Run fn(*args) in a thread, returning result dict when done."""
    container = {}
    exc_container = {}

    def worker():
        try:
            container["result"] = fn(*args)
        except Exception as e:
            exc_container["error"] = e

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    while t.is_alive():
        time.sleep(0.1)
    t.join()

    if "error" in exc_container:
        raise exc_container["error"]
    return container.get("result")


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🔬 ResearchPilot")
    st.caption("Autonomous AI Research Agent")
    st.divider()

    st.subheader("⚙️ Settings")
    max_sub_questions = st.slider("Sub-questions", 2, 6, 4)
    quality_threshold = st.slider("Quality gate (min score)", 1.0, 5.0, 3.5, 0.5)
    use_memory = st.toggle("Use research memory", value=True)

    st.divider()

    st.subheader("📚 Memory Stats")
    try:
        mem = get_memory()
        stats = mem.get_stats()
        st.info(f"🗄️ {stats['total_documents']} past researches stored")

        with st.popover("🗑️ Clear Memory"):
            st.warning("This will delete all stored research sessions.")
            if st.button("Confirm clear", type="primary"):
                mem._collection.delete(where={"source_url": {"$ne": ""}})
                st.cache_resource.clear()
                st.success("Memory cleared.")
                st.rerun()
    except Exception as e:
        st.error(f"Memory unavailable: {e}")

    st.divider()
    st.caption("Built with Claude API · LangGraph · MCP · ChromaDB")


# ── Main tabs ─────────────────────────────────────────────────────────────────

tab_research, tab_report, tab_eval, tab_memory = st.tabs([
    "🔍 Research", "📄 Report", "📊 Evaluation", "🗄️ Memory"
])


# ── Tab 1: Research ───────────────────────────────────────────────────────────

with tab_research:
    st.header("Start a Research Session")

    question = st.text_area(
        "Enter your research question",
        height=100,
        placeholder="e.g. What are the latest breakthroughs in diffusion language models?",
    )

    start = st.button("🚀 Start Research", type="primary", use_container_width=True)

    if start and question.strip():
        st.session_state.pop("sub_questions", None)
        st.session_state.pop("report", None)
        st.session_state.pop("report_md", None)
        st.session_state.pop("eval_result", None)

        # Phase 1 — Planning
        with st.status("📋 Planning research...") as status:
            planner = get_planner()
            sub_questions = planner.decompose(question)[:max_sub_questions]
            st.session_state["sub_questions"] = sub_questions
            status.update(label=f"Plan ready: {len(sub_questions)} sub-questions", state="complete")

        cols = st.columns(2)
        for i, q in enumerate(sub_questions):
            cols[i % 2].info(f"**{i+1}.** {q}")

        # Phase 2 — Research
        progress_bar = st.progress(0, text="Starting parallel research...")
        status_box = st.empty()

        with st.spinner("🔍 Researching in parallel..."):
            try:
                result = run_in_thread(
                    run_research_pipeline,
                    question, max_sub_questions, use_memory
                )
                sub_questions, sub_results, report, report_md, eval_result = result

                st.session_state["sub_questions"] = sub_questions
                st.session_state["sub_results"] = sub_results
                st.session_state["report"] = report
                st.session_state["report_md"] = report_md
                st.session_state["eval_result"] = eval_result
                st.session_state["question"] = question

                progress_bar.progress(1.0, text="Research complete!")
                status_box.empty()
                st.success(
                    f"Done! {len(sub_questions)} sub-questions researched · "
                    f"Overall quality: {eval_result.overall:.1f}/5.0"
                )
                st.info("See the **Report**, **Evaluation**, and **Memory** tabs for results.")

            except Exception as e:
                progress_bar.empty()
                st.error(f"Research failed: {e}")

    elif start:
        st.warning("Please enter a research question.")


# ── Tab 2: Report ─────────────────────────────────────────────────────────────

with tab_report:
    if "report" not in st.session_state:
        st.info("Run a research query first.")
    else:
        report = st.session_state["report"]
        report_md = st.session_state["report_md"]
        question = st.session_state.get("question", "")

        st.header(report.title)
        st.markdown(f"**Question:** {report.main_question}")
        st.markdown(f"**Generated:** {report.generated_at}")
        st.divider()
        st.markdown(report_md)

        slug = question.lower().replace(" ", "_")[:40]
        st.download_button(
            "⬇️ Download Report (.md)",
            data=report_md,
            file_name=f"{slug}.md",
            mime="text/markdown",
            use_container_width=True,
        )


# ── Tab 3: Evaluation ─────────────────────────────────────────────────────────

with tab_eval:
    if "eval_result" not in st.session_state:
        st.info("Run a research query first.")
    else:
        ev = st.session_state["eval_result"]
        question = st.session_state.get("question", "")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Relevance",      f"{ev.relevance}/5")
        col2.metric("Completeness",   f"{ev.completeness}/5")
        col3.metric("Source Quality", f"{ev.source_quality}/5")
        col4.metric("Clarity",        f"{ev.clarity}/5")

        st.metric("Overall Score", f"{ev.overall:.1f} / 5.0")

        if ev.overall >= quality_threshold:
            st.success("PASSED — report meets quality threshold")
        else:
            st.warning("NEEDS IMPROVEMENT — score below your quality gate")

        # Radar chart
        categories = ["Relevance", "Completeness", "Source Quality", "Clarity"]
        values = [ev.relevance, ev.completeness, ev.source_quality, ev.clarity]
        values_closed = values + [values[0]]
        categories_closed = categories + [categories[0]]

        fig = go.Figure(go.Scatterpolar(
            r=values_closed,
            theta=categories_closed,
            fill="toself",
            line_color="royalblue",
            fillcolor="rgba(65, 105, 225, 0.2)",
        ))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 5])),
            title="Quality Dimensions",
            showlegend=False,
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)
        st.info(ev.feedback)


# ── Tab 4: Memory ─────────────────────────────────────────────────────────────

with tab_memory:
    try:
        import pandas as pd
        mem = get_memory()
        col = mem._collection

        count = col.count()
        if count == 0:
            st.info("No research sessions stored yet. Run a query to populate memory.")
        else:
            results = col.get(include=["documents", "metadatas"])
            rows = []
            for doc, meta in zip(results["documents"], results["metadatas"]):
                rows.append({
                    "Question": meta.get("question", ""),
                    "Summary Preview": doc[:120] + "..." if len(doc) > 120 else doc,
                    "Source": meta.get("source_url", ""),
                    "Timestamp": meta.get("timestamp", ""),
                })
            df = pd.DataFrame(rows)

            search = st.text_input("Search memory...", placeholder="Filter by keyword")
            if search:
                mask = df.apply(lambda row: search.lower() in row.to_string().lower(), axis=1)
                df = df[mask]

            st.dataframe(df, use_container_width=True, hide_index=True)
            st.caption(f"Total: {count} research sessions stored")

    except Exception as e:
        st.error(f"Could not load memory: {e}")
