import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LLM Eval Framework",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Minimal custom style ──────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #1e1e2e;
        border: 1px solid #313244;
        border-radius: 8px;
        padding: 16px 20px;
        margin: 4px 0;
    }
    .winner-badge {
        background: #a6e3a1;
        color: #1e1e2e;
        border-radius: 4px;
        padding: 2px 8px;
        font-size: 12px;
        font-weight: 700;
    }
    .score-high { color: #a6e3a1; font-weight: 700; }
    .score-mid  { color: #f9e2af; font-weight: 700; }
    .score-low  { color: #f38ba8; font-weight: 700; }
    div[data-testid="stSidebarNav"] { display: none; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def score_color(val):
    if val is None:
        return "—"
    if val >= 0.75:
        return f'<span class="score-high">{val:.2f}</span>'
    elif val >= 0.45:
        return f'<span class="score-mid">{val:.2f}</span>'
    return f'<span class="score-low">{val:.2f}</span>'


def load_results_file(path) -> pd.DataFrame:
    with open(path) as f:
        data = json.load(f)
    return pd.DataFrame(data)


def get_saved_runs():
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    return sorted(results_dir.glob("eval*.json"), reverse=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚡ LLM Eval")
    st.caption("Benchmark Groq vs Mistral — 100% free")
    st.divider()

    tab_choice = st.radio(
        "View",
        ["🚀 Run Eval", "📊 Results Dashboard", "🔍 Prompt Inspector"],
        label_visibility="collapsed",
    )

    st.divider()
    st.caption("Models")

    groq_model = st.selectbox(
        "Groq",
        ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768", "gemma2-9b-it"],
    )
    mistral_model = st.selectbox(
        "Mistral",
        ["mistral-small-latest", "open-mistral-nemo", "mistral-medium-latest", "open-codestral-mamba"],
    )

    st.divider()
    st.caption("API Keys (or set in .env) — both are free")
    groq_key = st.text_input("GROQ_API_KEY", type="password",
                               value=os.getenv("GROQ_API_KEY", ""),
                               help="Get free key at console.groq.com")
    mistral_key = st.text_input("MISTRAL_API_KEY", type="password",
                                value=os.getenv("MISTRAL_API_KEY", ""),
                                help="Get free key at console.mistral.ai")

    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key
    if mistral_key:
        os.environ["MISTRAL_API_KEY"] = mistral_key


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — RUN EVAL
# ══════════════════════════════════════════════════════════════════════════════
if tab_choice == "🚀 Run Eval":
    st.title("Run Evaluation")
    st.caption("Load a prompt dataset and benchmark both models in parallel.")

    col1, col2 = st.columns([2, 1])
    with col1:
        prompt_source = st.radio(
            "Prompt source",
            ["Built-in sample dataset", "Upload JSON file", "Paste custom prompts"],
            horizontal=True,
        )

    prompts = []

    if prompt_source == "Built-in sample dataset":
        try:
            with open("data/sample_prompts.json") as f:
                prompts = json.load(f)
            st.success(f"Loaded {len(prompts)} prompts across {len(set(p['category'] for p in prompts))} categories.")
            
            cats = list(set(p["category"] for p in prompts))
            selected_cats = st.multiselect("Filter categories", cats, default=cats)
            prompts = [p for p in prompts if p["category"] in selected_cats]
        except FileNotFoundError:
            st.error("data/sample_prompts.json not found.")

    elif prompt_source == "Upload JSON file":
        uploaded = st.file_uploader("Upload prompt JSON", type="json")
        if uploaded:
            prompts = json.load(uploaded)
            st.success(f"Loaded {len(prompts)} prompts.")

    elif prompt_source == "Paste custom prompts":
        st.caption("One prompt per line. No scoring against reference — quality metrics only.")
        raw = st.text_area("Prompts", height=200, placeholder="What is the capital of France?\nExplain recursion in one sentence.")
        if raw.strip():
            prompts = [
                {"id": f"custom_{i}", "category": "custom", "prompt": p.strip(), "reference": None}
                for i, p in enumerate(raw.strip().split("\n"))
                if p.strip()
            ]

    st.divider()

    max_tokens = st.slider("Max output tokens per response", 64, 1024, 512, step=64)

    if st.button("⚡ Run Eval", type="primary", disabled=not prompts):
        if not os.getenv("GROQ_API_KEY") or not os.getenv("MISTRAL_API_KEY"):
            st.error("Add both API keys in the sidebar first.")
        else:
            from evaluator import Evaluator
            from models.groq_model import GroqModel
            from models.mistral_model import MistralModel

            models = [GroqModel(groq_model), MistralModel(mistral_model)]
            evaluator = Evaluator(models)

            progress_bar = st.progress(0)
            status = st.empty()
            total_tasks = len(prompts) * len(models)

            def update_progress(done, total):
                progress_bar.progress(done / total)
                status.caption(f"Running... {done}/{total} tasks complete")

            with st.spinner("Evaluating..."):
                results = evaluator.run_eval(prompts, parallel=True, progress_callback=update_progress)
                json_path, csv_path = evaluator.save_results(results)

            progress_bar.progress(1.0)
            status.success(f"Done! {len(results)} results saved.")

            st.session_state["last_results"] = results
            st.session_state["last_json_path"] = json_path

            # Quick summary
            df = pd.DataFrame(results)
            st.divider()
            st.subheader("Quick Summary")

            summary = df.groupby("model").agg(
                avg_latency=("latency_ms", "mean"),
                avg_composite=("score_composite", "mean"),
                total_cost=("cost_usd", "sum"),
                total_tokens=("total_tokens", "sum"),
            ).round(3)

            st.dataframe(summary, use_container_width=True)

            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                with open(json_path, "rb") as f:
                    st.download_button("⬇ Download JSON", f, file_name=Path(json_path).name)
            with col_dl2:
                with open(csv_path, "rb") as f:
                    st.download_button("⬇ Download CSV", f, file_name=Path(csv_path).name)

            st.info("Switch to **📊 Results Dashboard** to explore the full breakdown.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — RESULTS DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
elif tab_choice == "📊 Results Dashboard":
    st.title("Results Dashboard")

    saved_runs = get_saved_runs()
    if not saved_runs and "last_results" not in st.session_state:
        st.info("No results yet. Run an eval first.")
        st.stop()

    # File picker
    options = ["Latest (from current session)"] + [str(p) for p in saved_runs]
    selected = st.selectbox("Load results", options)

    if selected == "Latest (from current session)" and "last_results" in st.session_state:
        df = pd.DataFrame(st.session_state["last_results"])
    elif selected != "Latest (from current session)":
        df = load_results_file(selected)
    else:
        st.warning("No session results — select a saved file.")
        st.stop()

    # Drop errored rows for chart purposes
    df_ok = df[df["error"].isna()].copy() if "error" in df.columns else df.copy()

    if df_ok.empty:
        st.error("All results had errors. Check your API keys.")
        st.stop()

    # ── Top KPI row ──────────────────────────────────────────────────────────
    models_in_data = df_ok["model"].unique().tolist()
    kpi_cols = st.columns(len(models_in_data) * 3)

    for i, model_name in enumerate(models_in_data):
        mdf = df_ok[df_ok["model"] == model_name]
        base = i * 3
        kpi_cols[base].metric(f"{model_name}", "")
        kpi_cols[base].metric("Avg Latency", f"{mdf['latency_ms'].mean():.0f} ms")
        kpi_cols[base + 1].metric("Avg Composite", f"{mdf['score_composite'].mean():.3f}")
        kpi_cols[base + 2].metric("Total Cost", f"${mdf['cost_usd'].sum():.5f}")

    st.divider()

    # ── Charts row ───────────────────────────────────────────────────────────
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        st.subheader("Latency (ms)")
        fig = px.box(df_ok, x="model", y="latency_ms", color="model",
                     color_discrete_sequence=px.colors.qualitative.Pastel)
        fig.update_layout(showlegend=False, margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.subheader("Composite Score by Category")
        cat_df = df_ok.groupby(["category", "model"])["score_composite"].mean().reset_index()
        fig2 = px.bar(cat_df, x="category", y="score_composite", color="model",
                      barmode="group",
                      color_discrete_sequence=px.colors.qualitative.Pastel)
        fig2.update_layout(margin=dict(t=20, b=20), yaxis_range=[0, 1])
        st.plotly_chart(fig2, use_container_width=True)

    with col_c:
        st.subheader("Cost vs Latency")
        fig3 = px.scatter(df_ok, x="latency_ms", y="cost_usd", color="model",
                          hover_data=["prompt_id", "score_composite"],
                          color_discrete_sequence=px.colors.qualitative.Pastel)
        fig3.update_layout(margin=dict(t=20, b=20))
        st.plotly_chart(fig3, use_container_width=True)

    st.divider()

    # ── Per-metric comparison table ──────────────────────────────────────────
    st.subheader("Model Comparison — All Metrics")

    metrics = ["latency_ms", "cost_usd", "total_tokens",
               "score_composite", "score_word_overlap",
               "score_instruction_follow", "score_length_score"]

    summary_rows = []
    for metric in metrics:
        if metric not in df_ok.columns:
            continue
        row = {"Metric": metric}
        for model_name in models_in_data:
            val = df_ok[df_ok["model"] == model_name][metric].mean()
            row[model_name] = round(val, 4) if pd.notna(val) else "—"
        summary_rows.append(row)

    st.dataframe(pd.DataFrame(summary_rows).set_index("Metric"), use_container_width=True)

    st.divider()

    # ── Token usage breakdown ─────────────────────────────────────────────────
    st.subheader("Token Usage")
    tok_df = df_ok.groupby("model")[["input_tokens", "output_tokens"]].sum().reset_index()
    fig4 = px.bar(tok_df.melt(id_vars="model", value_vars=["input_tokens", "output_tokens"]),
                  x="model", y="value", color="variable", barmode="stack",
                  color_discrete_sequence=["#89b4fa", "#cba6f7"])
    fig4.update_layout(margin=dict(t=20, b=20))
    st.plotly_chart(fig4, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — PROMPT INSPECTOR
# ══════════════════════════════════════════════════════════════════════════════
elif tab_choice == "🔍 Prompt Inspector":
    st.title("Prompt Inspector")
    st.caption("Compare outputs side-by-side for any individual prompt.")

    saved_runs = get_saved_runs()
    if not saved_runs and "last_results" not in st.session_state:
        st.info("No results yet. Run an eval first.")
        st.stop()

    options = ["Latest (from current session)"] + [str(p) for p in saved_runs]
    selected = st.selectbox("Load results", options)

    if selected == "Latest (from current session)" and "last_results" in st.session_state:
        df = pd.DataFrame(st.session_state["last_results"])
    elif selected != "Latest (from current session)":
        df = load_results_file(selected)
    else:
        st.stop()

    prompt_ids = df["prompt_id"].unique().tolist()
    selected_prompt_id = st.selectbox("Select prompt", prompt_ids)

    rows = df[df["prompt_id"] == selected_prompt_id]

    if not rows.empty:
        first = rows.iloc[0]
        st.markdown(f"**Category:** `{first.get('category', '—')}`")
        st.markdown(f"**Prompt:**\n> {first['prompt']}")
        if pd.notna(first.get("reference")):
            with st.expander("Reference answer"):
                st.write(first["reference"])

        st.divider()

        model_cols = st.columns(len(rows))
        for col, (_, row) in zip(model_cols, rows.iterrows()):
            with col:
                st.markdown(f"### {row['model']}")
                if pd.notna(row.get("error")):
                    st.error(f"Error: {row['error']}")
                else:
                    st.text_area("Output", value=row["output"] or "", height=250, key=str(row["run_id"]))

                    st.markdown("**Metrics**")
                    metric_data = {
                        "Latency": f"{row.get('latency_ms', '—')} ms",
                        "Cost": f"${row.get('cost_usd', 0):.6f}",
                        "Tokens": f"{row.get('total_tokens', '—')}",
                        "Composite": f"{row.get('score_composite', '—')}",
                        "Word Overlap": f"{row.get('score_word_overlap', '—')}",
                        "Instruction Follow": f"{row.get('score_instruction_follow', '—')}",
                    }
                    for k, v in metric_data.items():
                        st.markdown(f"- **{k}:** {v}")
