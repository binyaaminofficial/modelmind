"""
ModelMind — Clean Neumorphic Web Dashboard
Tabs:
  1. Drop & Chat   — Multi-file Drag & Drop (.ipynb, .py, .pkl, .csv), folder scanner, & AI Assistant
  2. Judge Model   — Classification CSV, Saved .pkl Model + Test CSV, or Chatbot/Agentic Q&A Review
  3. Code Audit    — Python (.py) & Jupyter Notebook (.ipynb) static ML & Data Leakage Auditor
  4. Validation    — Honest Leave-One-Dataset-Out proof, charts, and anonymous leaderboard
Run with: streamlit run src/app.py
"""

import json
from pathlib import Path
import tempfile
import pandas as pd
import streamlit as st

from adaptive_runner import (
    detect_model_ui_spec,
    predict_single_image,
    predict_single_tabular,
    predict_single_text,
)
from chatbot_agent import ModelMindChatbot
from code_auditor import audit_code_text
from dependency_manager import install_packages
from ipynb_analyzer import run_ipynb, understand_ipynb
from mindy_assistant import answer_mindy, mindy_provider_configs, mindy_settings
from nl2code_engine import execute_generated_python
from nsl_kdd import format_nsl_kdd_report, load_nsl_kdd_csv, train_nsl_kdd
from model_formats import ALL_MODEL_EXTENSIONS, MODEL_FORMAT_REGISTRY
from model_runner import (
    evaluate_predictions,
    evaluate_regression_predictions,
    format_inspection_markdown,
    format_report_card_markdown,
    load_modelmind_versions,
    run_any_saved_model,
    run_huggingface_text_model,
    run_image_classification_model,
)
from quality_review import run_quality_review

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "outputs" / "models"
DROP_DIR = ROOT / "drop_models"
SUMMARY_JSON = ROOT / "outputs" / "training_summary.json"
HIST_PNG = ROOT / "outputs" / "accuracy_histogram.png"
FI_PNG = ROOT / "outputs" / "feature_importance.png"
CALIB_PNG = ROOT / "outputs" / "calibration_gap.png"
LEADERBOARD_CSV = ROOT / "classmates" / "anonymous_leaderboard.csv"
EST_VS_REAL_CSV = ROOT / "classmates" / "estimate_vs_real.csv"

st.set_page_config(page_title="ModelMind — AI Model Judge", layout="wide", initial_sidebar_state="collapsed")

NEUMORPHIC_CSS = """
<style>
:root {
    --bg: #e9eef5;
    --surface: #e9eef5;
    --inset: #e2e8f2;
    --shadow-dark: #c5cedd;
    --shadow-light: #ffffff;
    --border-soft: rgba(255, 255, 255, 0.65);
    --text-main: #1e293b;
    --text-muted: #64748b;
    --accent: #4f46e5;
    --accent-solid: #4f46e5;
    --ok: #0f766e;
    --warn: #b45309;
    --bad: #be123c;
    --ease: cubic-bezier(0.22, 1, 0.36, 1);
}

@keyframes neuFadeUp {
    from {
        opacity: 0;
        transform: translateY(10px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes neuPulseRing {
    0% {
        box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.55);
    }
    70% {
        box-shadow: 0 0 0 7px rgba(16, 185, 129, 0);
    }
    100% {
        box-shadow: 0 0 0 0 rgba(16, 185, 129, 0);
    }
}

.stApp {
    background-color: var(--bg);
    color: var(--text-main);
    font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
}

.block-container {
    max-width: 1180px;
    padding-top: 1.15rem;
    padding-bottom: 1.5rem;
}

#MainMenu, footer, header[data-testid="stHeader"] {
    background: transparent;
}

/* Header Card */
.neu-header {
    background: var(--surface);
    border-radius: 24px;
    border: 1px solid var(--border-soft);
    padding: 1.35rem 1.85rem;
    margin-bottom: 1.5rem;
    box-shadow: 10px 10px 22px var(--shadow-dark), -10px -10px 22px var(--shadow-light);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
    animation: neuFadeUp 0.45s var(--ease) both;
}
.neu-title {
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--text-main);
    margin: 0;
}
.neu-sub {
    font-size: 0.9rem;
    color: var(--text-muted);
    margin: 0.2rem 0 0 0;
}
.neu-pill {
    background: var(--surface);
    border: 1px solid var(--border-soft);
    color: var(--text-main);
    font-size: 0.8rem;
    font-weight: 600;
    padding: 0.5rem 1rem;
    border-radius: 999px;
    display: inline-flex;
    align-items: center;
    gap: 0.55rem;
    box-shadow: 5px 5px 12px var(--shadow-dark), -5px -5px 12px var(--shadow-light);
}
.neu-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: #10b981;
    animation: neuPulseRing 2.2s infinite;
}

/* Raised Neumorphic Card */
.neu-card {
    background: var(--surface);
    border-radius: 22px;
    border: 1px solid var(--border-soft);
    padding: 1.25rem 1.45rem;
    margin-bottom: 1rem;
    box-shadow: 9px 9px 20px var(--shadow-dark), -9px -9px 20px var(--shadow-light);
    transition: transform 0.25s var(--ease), box-shadow 0.25s var(--ease);
    animation: neuFadeUp 0.4s var(--ease) both;
}
.neu-card:hover {
    transform: translateY(-2px);
    box-shadow: 12px 12px 26px var(--shadow-dark), -12px -12px 26px var(--shadow-light);
}
.neu-card-title {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-muted);
    margin-bottom: 0.65rem;
}
.neu-list {
    margin: 0;
    padding-left: 1.15rem;
    color: var(--text-main);
    font-size: 0.92rem;
    line-height: 1.6;
}
.neu-list li {
    margin-bottom: 0.35rem;
}

/* KPI Metric Cards */
div[data-testid="stMetric"] {
    background: var(--surface);
    border-radius: 20px;
    border: 1px solid var(--border-soft);
    padding: 1.05rem 1.2rem;
    box-shadow: 8px 8px 18px var(--shadow-dark), -8px -8px 18px var(--shadow-light);
    transition: transform 0.25s var(--ease), box-shadow 0.25s var(--ease);
    animation: neuFadeUp 0.42s var(--ease) both;
}
div[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    box-shadow: 11px 11px 22px var(--shadow-dark), -11px -11px 22px var(--shadow-light);
}
div[data-testid="stMetricLabel"] {
    color: var(--text-muted);
    font-weight: 600;
    font-size: 0.82rem;
}
div[data-testid="stMetricValue"] {
    color: var(--text-main);
    font-weight: 700;
}

/* Tabs (Streamlit 1.68 React Aria DOM) */
div[data-testid="stTabs"] div[role="tablist"] {
    background-color: var(--inset) !important;
    border-radius: 18px !important;
    border: 1px solid rgba(255, 255, 255, 0.5) !important;
    border-bottom: none !important;
    padding: 0.42rem !important;
    gap: 0.45rem !important;
    box-shadow: inset 5px 5px 11px var(--shadow-dark), inset -5px -5px 11px var(--shadow-light) !important;
    margin-bottom: 1.35rem !important;
}
div[data-testid="stTabs"] > div[data-rac] {
    border-bottom: none !important;
}
div[data-testid="stTabs"] .react-aria-SelectionIndicator {
    display: none !important;
}
div[data-testid="stTab"][role="tab"] {
    border-radius: 14px !important;
    padding: 0.55rem 1.25rem !important;
    font-weight: 600 !important;
    color: var(--text-muted) !important;
    background-color: transparent !important;
    border: 1px solid transparent !important;
    cursor: pointer !important;
    transition: all 0.24s var(--ease) !important;
}
div[data-testid="stTab"][role="tab"]:hover {
    color: var(--text-main) !important;
    transform: translateY(-1px);
}
div[data-testid="stTab"][role="tab"][aria-selected="true"] {
    background-color: var(--surface) !important;
    color: var(--accent) !important;
    border: 1px solid var(--border-soft) !important;
    box-shadow: 5px 5px 12px var(--shadow-dark), -5px -5px 12px var(--shadow-light) !important;
}
div[data-testid="stTabPanel"] {
    animation: neuFadeUp 0.34s var(--ease) both;
}

/* File Uploader Dropzone (Inset Neumorphic) */
section[data-testid="stFileUploaderDropzone"] {
    background-color: var(--inset) !important;
    border: 1.5px dashed #b4c1d4 !important;
    border-radius: 20px !important;
    padding: 1.25rem !important;
    box-shadow: inset 6px 6px 13px var(--shadow-dark), inset -6px -6px 13px var(--shadow-light) !important;
    transition: border-color 0.22s var(--ease), box-shadow 0.22s var(--ease) !important;
}
section[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--accent) !important;
    box-shadow: inset 4px 4px 10px var(--shadow-dark), inset -4px -4px 10px var(--shadow-light) !important;
}

/* Buttons (All Secondary, Upload, Download & Primary — Solid Flat + Tactile Press) */
div[data-testid="stButton"] > button,
div[data-testid="stDownloadButton"] > button,
section[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] {
    background-color: var(--surface) !important;
    background-image: none !important;
    color: var(--text-main) !important;
    border: 1px solid var(--border-soft) !important;
    border-radius: 15px !important;
    padding: 0.55rem 1.2rem !important;
    font-weight: 600 !important;
    box-shadow: 6px 6px 14px var(--shadow-dark), -6px -6px 14px var(--shadow-light) !important;
    transition: transform 0.2s var(--ease), box-shadow 0.2s var(--ease), color 0.2s var(--ease), background-color 0.2s var(--ease) !important;
}
div[data-testid="stButton"] > button:hover:not(:disabled),
div[data-testid="stDownloadButton"] > button:hover:not(:disabled),
section[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:hover:not(:disabled) {
    color: var(--accent) !important;
    transform: translateY(-1px) !important;
    box-shadow: 8px 8px 16px var(--shadow-dark), -8px -8px 16px var(--shadow-light) !important;
}
div[data-testid="stButton"] > button:active:not(:disabled),
div[data-testid="stDownloadButton"] > button:active:not(:disabled),
section[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:active:not(:disabled) {
    transform: translateY(1px) scale(0.985) !important;
    box-shadow: inset 4px 4px 9px var(--shadow-dark), inset -4px -4px 9px var(--shadow-light) !important;
}
div[data-testid="stButton"] > button[kind="primary"] {
    background-color: var(--accent-solid) !important;
    background-image: none !important;
    color: #ffffff !important;
    border: 1px solid rgba(255, 255, 255, 0.22) !important;
    box-shadow: 6px 6px 14px #bec7da, -5px -5px 12px #ffffff !important;
}
div[data-testid="stButton"] > button[kind="primary"]:hover:not(:disabled) {
    background-color: #4338ca !important;
    color: #ffffff !important;
    transform: translateY(-1px) !important;
}
div[data-testid="stButton"] > button[kind="primary"]:active:not(:disabled) {
    transform: translateY(1px) scale(0.985) !important;
    box-shadow: inset 3px 3px 8px #312e81 !important;
}
div[data-testid="stButton"] > button:disabled,
div[data-testid="stButton"] > button[kind="primary"]:disabled {
    background-color: var(--inset) !important;
    color: #94a3b8 !important;
    border: 1px solid rgba(255, 255, 255, 0.45) !important;
    box-shadow: inset 3px 3px 7px var(--shadow-dark), inset -3px -3px 7px var(--shadow-light) !important;
    cursor: not-allowed !important;
    opacity: 0.85 !important;
}

/* Selectbox, NumberInput, TextInput & TextArea (Streamlit 1.68 React Aria DOM) */
div[data-testid="stSelectbox"] div[role="group"],
div[data-testid="stNumberInput"] > div,
div[data-testid="stTextInput"] > div > div,
div[data-testid="stTextArea"] textarea {
    background-color: var(--inset) !important;
    background-image: none !important;
    border: 1px solid rgba(255, 255, 255, 0.5) !important;
    border-radius: 15px !important;
    box-shadow: inset 4px 4px 9px var(--shadow-dark), inset -4px -4px 9px var(--shadow-light) !important;
    transition: box-shadow 0.2s var(--ease), border-color 0.2s var(--ease) !important;
}
div[data-testid="stSelectbox"] div[role="group"] input,
div[data-testid="stSelectbox"] div[role="group"] button,
div[data-testid="stNumberInput"] input {
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
div[data-testid="stSelectbox"] div[role="group"]:focus-within,
div[data-testid="stTextArea"] textarea:focus {
    border-color: rgba(79, 70, 229, 0.45) !important;
}

/* Chat Scroll Container (Streamlit 1.68 stLayoutWrapper > stVerticalBlock[height]) */
div[data-testid="stLayoutWrapper"] > div.stVerticalBlock[height] {
    border-radius: 22px !important;
    border: 1px solid rgba(255, 255, 255, 0.5) !important;
    background-color: var(--inset) !important;
    box-shadow: inset 7px 7px 15px var(--shadow-dark), inset -7px -7px 15px var(--shadow-light) !important;
    padding: 0.9rem !important;
}
div[data-testid="stChatMessage"] {
    background-color: var(--surface) !important;
    border: 1px solid var(--border-soft) !important;
    border-radius: 18px !important;
    padding: 0.95rem 1.1rem !important;
    margin-bottom: 0.75rem !important;
    box-shadow: 6px 6px 14px var(--shadow-dark), -6px -6px 14px var(--shadow-light) !important;
    animation: neuFadeUp 0.28s var(--ease) both;
}

/* Chat Input Box (Single Clean Inset Capsule, Transparent Inner Textarea) */
div[data-testid="stChatInput"] > div {
    background-color: var(--inset) !important;
    background-image: none !important;
    border: 1px solid rgba(255, 255, 255, 0.55) !important;
    border-radius: 20px !important;
    padding: 0.35rem 0.55rem !important;
    box-shadow: inset 5px 5px 11px var(--shadow-dark), inset -5px -5px 11px var(--shadow-light) !important;
    transition: border-color 0.2s var(--ease), box-shadow 0.2s var(--ease) !important;
}
div[data-testid="stChatInput"] > div:focus-within {
    border-color: rgba(79, 70, 229, 0.5) !important;
    box-shadow: inset 3px 3px 8px var(--shadow-dark), inset -3px -3px 8px var(--shadow-light) !important;
}
textarea[data-testid="stChatInputTextArea"] {
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    border-radius: 0 !important;
}
button[data-testid="stChatInputSubmitButton"] {
    background-color: var(--surface) !important;
    border: 1px solid var(--border-soft) !important;
    border-radius: 12px !important;
    box-shadow: 4px 4px 9px var(--shadow-dark), -4px -4px 9px var(--shadow-light) !important;
    transition: transform 0.18s var(--ease), box-shadow 0.18s var(--ease) !important;
}
button[data-testid="stChatInputSubmitButton"]:hover:not(:disabled) {
    transform: translateY(-1px);
    color: var(--accent) !important;
}

/* Expanders */
details[data-testid="stExpander"] {
    background-color: var(--surface) !important;
    border: 1px solid var(--border-soft) !important;
    border-radius: 16px !important;
    box-shadow: 5px 5px 12px var(--shadow-dark), -5px -5px 12px var(--shadow-light) !important;
    margin-top: 0.5rem !important;
}

/* Dataframes & Images */
div[data-testid="stDataFrame"], div[data-testid="stImage"] {
    background-color: var(--surface);
    border: 1px solid var(--border-soft);
    border-radius: 20px;
    padding: 0.85rem;
    box-shadow: 8px 8px 18px var(--shadow-dark), -8px -8px 18px var(--shadow-light);
    animation: neuFadeUp 0.38s var(--ease) both;
}

.badge-ok { color: var(--ok); font-weight: 700; }
.badge-warn { color: var(--warn); font-weight: 700; }
.badge-bad { color: var(--bad); font-weight: 700; }
</style>
"""
st.markdown(NEUMORPHIC_CSS, unsafe_allow_html=True)

st.markdown(
    """
    <div class="neu-header">
        <div>
            <p class="neu-title">ModelMind</p>
            <p class="neu-sub">Evaluate models, test NSL-KDD, download reports, and ask MINDY</p>
        </div>
        <div class="neu-pill"><span class="neu-dot"></span>Section 5M &bull; Group 3</div>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    VERSIONS = load_modelmind_versions(MODELS_DIR)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

if "bot" not in st.session_state:
    st.session_state.bot = ModelMindChatbot(ROOT)
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {
            "role": "assistant",
            "content": "Welcome to **ModelMind**. Ask a question in English or Roman Urdu, or drop an `.ipynb`, `.py`, `.pkl`, or `.csv` file on the left to analyze it.",
            "python_code": None,
            "intent": None,
        }
    ]
if "mindy_history" not in st.session_state:
    st.session_state.mindy_history = [
        {
            "role": "assistant",
            "content": "Hi, I’m **MINDY**. We can talk about everyday topics, or I can help with ModelMind and your NSL-KDD results.",
        }
    ]


def _neu_list_card(title: str, items: list[str], tone_class: str = ""):
    li_html = "".join(f"<li>{x}</li>" for x in items)
    title_cls = f"neu-card-title {tone_class}".strip()
    st.markdown(
        f"""
        <div class="neu-card">
            <div class="{title_cls}">{title}</div>
            <ul class="neu-list">{li_html}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_report_ui(report: dict):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Estimated accuracy", f"{report['estimated_accuracy']:.1%}", f"± {report['mae_margin']:.1%} margin")
    c2.metric("Verdict", report["verdict"])
    c3.metric("Scoring version", report["modelmind_version"].capitalize())
    if report["real_metrics"]:
        rm = report["real_metrics"]
        c4.metric("Measured accuracy", f"{rm['accuracy']:.1%}", f"Macro F1 {rm['f1_macro']:.1%}")
    else:
        c4.metric("Evaluation", "Estimate only")

    st.caption(report["honesty_note"])

    col_a, col_b = st.columns(2)
    with col_a:
        _neu_list_card("Strengths", report["strengths"], "badge-ok")
    with col_b:
        _neu_list_card("Weaknesses", report["weaknesses"], "badge-warn")

    _neu_list_card("Recommended Improvements", report["tips"])

    with st.expander("View model behavior details"):
        signs_df = pd.DataFrame([report["signs"]]).T.rename(columns={0: "Value"})
        st.dataframe(signs_df, use_container_width=True)

    md = format_report_card_markdown(report)
    st.download_button(
        "Download Report Card (.md)",
        data=md,
        file_name=f"{report['group_name'].replace(' ', '_')}_report_card.md",
    )


def _render_audit_ui(audit: dict):
    score = audit["code_score"]
    tone = "badge-ok" if score >= 80 else ("badge-warn" if score >= 60 else "badge-bad")
    c1, c2 = st.columns([1, 3])
    c1.metric("Code Quality Score", f"{score} / 100")
    c2.markdown(
        f"""
        <div class="neu-card">
            <div class="neu-card-title {tone}">Audit Summary &bull; {audit['file']}</div>
            <div style="font-size:0.92rem; color:#475569;">
                {len(audit['issues'])} static {'issue' if len(audit['issues']) == 1 else 'issues'} found. Syntax check: <b>{'passed' if audit['syntax_valid'] else 'failed'}</b>.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        _neu_list_card("Code Strengths", audit["strengths"], "badge-ok")
    with col_b:
        issue_lines = [
            f"<b>[{i['severity']}]</b> (Line {i['line'] or '—'} &bull; {i['category']}): {i['message']}"
            for i in audit["issues"]
        ] or ["No static issues detected."]
        _neu_list_card("Detected Issues", issue_lines, "badge-bad" if audit["issues"] else "badge-ok")

    _neu_list_card("Recommended Fixes", audit["tips"])


tab_chat, tab_judge, tab_nsl, tab_mindy, tab_audit, tab_val, tab_help = st.tabs(
    ["Drop & Chat", "Judge Model", "NSL-KDD Lab", "MINDY", "Code Audit", "Validation", "Help"]
)

with tab_chat:
    c_left, c_right = st.columns([1.05, 1.95], gap="large")

    with c_left:
        ALL_DROP_EXTS = ["ipynb", "py", "csv"] + [e.lstrip(".") for e in ALL_MODEL_EXTENSIONS]
        st.markdown('<div class="neu-card-title">Upload Files &amp; Models</div>', unsafe_allow_html=True)
        dropped_files = st.file_uploader(
            "Drag & drop any model, notebook, script, or CSV",
            type=ALL_DROP_EXTS,
            accept_multiple_files=True,
            key="drag_drop_hub",
            label_visibility="collapsed",
        )
        run_nb_exec = st.toggle("Execute .ipynb cells on analyze", value=False)
        auto_install_hub = st.toggle("Auto-install missing packages", value=True)
        show_py_code = st.toggle("Show AI-generated Python code", value=True)
        drop_data_type = st.selectbox("Default data type", ["tabular", "text"], key="hub_dtype")

        b1, b2 = st.columns(2)
        with b1:
            analyze_clicked = st.button("Analyze Files", type="primary", use_container_width=True, disabled=not dropped_files)
        with b2:
            scan_clicked = st.button("Scan Folder", use_container_width=True)

        if analyze_clicked and dropped_files:
            DROP_DIR.mkdir(parents=True, exist_ok=True)
            summaries = []
            for uf in dropped_files:
                dest = DROP_DIR / uf.name
                dest.write_bytes(uf.getvalue())
                res = st.session_state.bot.analyze_file(
                    dest, execute_code=run_nb_exec, data_type=drop_data_type, auto_install=auto_install_hub
                )
                summaries.append(st.session_state.bot.format_analysis_reply(res))
            st.session_state.chat_history.append({"role": "user", "content": f"Uploaded: {', '.join(f.name for f in dropped_files)}", "python_code": None, "intent": None})
            st.session_state.chat_history.append({"role": "assistant", "content": "\n\n---\n\n".join(summaries), "python_code": None, "intent": "drag_drop_analysis"})
            st.rerun()

        if scan_clicked:
            res_rich = st.session_state.bot.respond_rich("run all folder" if run_nb_exec else "scan folder")
            st.session_state.chat_history.append({"role": "user", "content": "Scan & analyze workspace folders", "python_code": None, "intent": None})
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": res_rich["reply"],
                "python_code": res_rich.get("python_code"),
                "intent": f"{res_rich.get('intent')} ({res_rich.get('confidence', 0):.0%})",
            })
            st.rerun()

        loaded_items = list(st.session_state.bot.last_analyses.items())
        st.markdown(f'<div class="neu-card-title" style="margin-top:0.85rem;">Cached Models ({len(loaded_items)})</div>', unsafe_allow_html=True)
        if not loaded_items:
            st.caption("No cached models yet. Upload a file or scan a folder.")
        else:
            for m_idx, (m_name, m_item) in enumerate(loaded_items):
                badge = st.session_state.bot.get_short_badge(m_item)
                r1, r2, r3 = st.columns([2.2, 0.85, 0.6])
                with r1:
                    st.markdown(
                        f"<div style='font-size:0.83rem; padding-top:0.35rem;'><b>{m_name}</b><br><span style='color:#64748b; font-size:0.75rem;'>{badge}</span></div>",
                        unsafe_allow_html=True,
                    )
                with r2:
                    if st.button("Details", key=f"ask_cached_{m_idx}_{m_name}", use_container_width=True):
                        rep_md = st.session_state.bot.format_analysis_reply(m_item)
                        st.session_state.chat_history.append({"role": "user", "content": f"Show saved info for {m_name}", "python_code": None, "intent": None})
                        st.session_state.chat_history.append({"role": "assistant", "content": rep_md, "python_code": None, "intent": "cached_lookup (100%)"})
                        st.rerun()
                with r3:
                    if st.button("✕", key=f"rm_cached_{m_idx}_{m_name}", help=f"Remove {m_name} from the model cache", use_container_width=True):
                        st.session_state.bot.remove_loaded_model(m_name, delete_from_disk=False)
                        st.rerun()

            if st.button("Clear model cache", key="clear_all_cache_btn", use_container_width=True):
                st.session_state.bot.clear_loaded_models()
                st.rerun()

        folder_files = st.session_state.bot.scan_folders()
        with st.expander(f"Folder Queue ({len(folder_files)} files on disk)", expanded=False):
            if not folder_files:
                st.caption("No files found in the model folders yet.")
            else:
                for f_idx, fp in enumerate(folder_files):
                    fc1, fc2, fc3 = st.columns([2.2, 0.85, 0.6])
                    with fc1:
                        st.caption(f"`{fp.parent.name}/{fp.name}`")
                    with fc2:
                        if st.button("Load", key=f"load_disk_{f_idx}_{fp.name}", use_container_width=True):
                            res = st.session_state.bot.analyze_file(fp, execute_code=run_nb_exec, data_type=drop_data_type, auto_install=auto_install_hub)
                            st.session_state.chat_history.append({"role": "user", "content": f"Analyze {fp.name}", "python_code": None, "intent": None})
                            st.session_state.chat_history.append({"role": "assistant", "content": st.session_state.bot.format_analysis_reply(res), "python_code": None, "intent": "file_analysis"})
                            st.rerun()
                    with fc3:
                        if fp.parent == DROP_DIR and st.button("🗑", key=f"del_disk_{f_idx}_{fp.name}", help=f"Delete {fp.name} from the model folder", use_container_width=True):
                            st.session_state.bot.remove_loaded_model(fp.name, delete_from_disk=True)
                            st.rerun()

    with c_right:
        st.markdown('<div class="neu-card-title">ModelMind AI Assistant</div>', unsafe_allow_html=True)
        qp_cols = st.columns(4)
        quick_prompts = [
            ("Top 5 Models", "show top 5 best models"),
            ("Compare Loaded", "compare loaded"),
            ("List Loaded", "list loaded"),
            ("ModelMind Error", "how accurate is modelmind and which signs matter most"),
        ]
        selected_quick = None
        for col, (lbl, qtxt) in zip(qp_cols, quick_prompts):
            if col.button(lbl, use_container_width=True):
                selected_quick = qtxt

        tb1, tb2, tb3 = st.columns([1, 1, 1.4])
        with tb1:
            if st.button("Clear Chat", use_container_width=True):
                st.session_state.chat_history = [
                    {
                        "role": "assistant",
                        "content": "Chat cleared. Your cached models are still available. Ask a question or drop new files.",
                        "python_code": None,
                        "intent": None,
                    }
                ]
                st.rerun()
        with tb2:
            chat_export = "\n\n---\n\n".join(
                f"**{m['role'].upper()}:**\n{m['content']}" for m in st.session_state.chat_history
            )
            st.download_button("Export Chat", data=chat_export, file_name="modelmind_chat.md", use_container_width=True)
        with tb3:
            st.caption(f"Cached models ready: `{len(st.session_state.bot.last_analyses)}`")

        chat_box = st.container(height=365, border=True)
        with chat_box:
            for idx, m in enumerate(st.session_state.chat_history):
                with st.chat_message(m["role"]):
                    st.markdown(m["content"])
                    if show_py_code and m.get("python_code"):
                        with st.expander(f"Edit & Run AI Python Code  •  Brain Intent: {m.get('intent')}"):
                            edited_code = st.text_area(
                                "Python code",
                                value=m["python_code"],
                                height=190,
                                key=f"ai_py_editor_{idx}",
                                label_visibility="collapsed",
                            )
                            r_col1, r_col2 = st.columns([1, 1])
                            with r_col1:
                                run_py_btn = st.button("Run Python Code", key=f"run_ai_py_{idx}", type="primary", use_container_width=True)
                            with r_col2:
                                st.download_button(
                                    "Download .py",
                                    data=edited_code,
                                    file_name=f"modelmind_query_{idx}.py",
                                    key=f"dl_ai_py_{idx}",
                                    use_container_width=True,
                                )
                            if run_py_btn:
                                with st.spinner("Running Python code..."):
                                    exec_res = execute_generated_python(edited_code, root_dir=ROOT)
                                st.session_state.chat_history[idx]["python_code"] = edited_code
                                st.session_state.chat_history[idx]["custom_run_result"] = exec_res
                            run_res = m.get("custom_run_result")
                            if run_res:
                                status_lbl = f"Completed in {run_res['elapsed_sec']}s" if run_res["success"] else f"Error ({run_res['elapsed_sec']}s)"
                                st.caption(status_lbl)
                                if run_res["success"]:
                                    st.code(run_res["stdout"] or "(No output printed)", language="text")
                                else:
                                    st.error(run_res["stderr"] or "Execution failed.")

        prompt = st.chat_input("Ask in normal words: 'top 5 text models', 'run sample_buggy_model.ipynb', 'calibration gap'")
        active_query = selected_quick or prompt
        if active_query:
            st.session_state.chat_history.append({"role": "user", "content": active_query, "python_code": None, "intent": None})
            res_rich = st.session_state.bot.respond_rich(active_query)
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": res_rich["reply"],
                "python_code": res_rich.get("python_code"),
                "intent": f"{res_rich.get('intent')} ({res_rich.get('confidence', 0):.0%})",
            })
            st.rerun()

with tab_nsl:
    st.markdown('<div class="neu-card-title">NSL-KDD intrusion detection</div>', unsafe_allow_html=True)
    st.caption("Train a Random Forest and download its results. The bundled train file is evaluated with a reproducible holdout, not KDDTest+.")
    source_choice = st.radio(
        "Dataset",
        ["Bundled NSL-KDD dataset", "Upload NSL-KDD CSV"],
        horizontal=True,
        key="nsl_dataset_source",
    )
    uploaded_nsl = None
    if source_choice == "Upload NSL-KDD CSV":
        uploaded_nsl = st.file_uploader("Choose an NSL-KDD CSV", type=["csv"], key="nsl_kdd_upload")
    elif not (DROP_DIR / "NSL_KDD_Train.csv").exists():
        st.warning("The bundled dataset is unavailable. Upload an NSL-KDD CSV to continue.")

    settings = st.columns([1.35, 1.25, 0.8])
    with settings[0]:
        nsl_target_mode = st.selectbox(
            "Prediction target",
            ["Binary (normal vs attack)", "Attack family (5 classes)"],
            key="nsl_target_mode",
        )
    with settings[1]:
        nsl_row_limit = st.select_slider(
            "Maximum rows",
            options=[5000, 10000, 25000, 50000, 80000, 125000],
            value=25000,
            key="nsl_row_limit",
        )
    with settings[2]:
        nsl_test_fraction = st.selectbox(
            "Test split",
            [0.2, 0.25, 0.3],
            index=0,
            format_func=lambda value: f"{value:.0%}",
            key="nsl_test_fraction",
        )

    run_nsl = st.button(
        "Train and evaluate",
        type="primary",
        disabled=source_choice == "Upload NSL-KDD CSV" and uploaded_nsl is None,
        key="run_nsl_kdd",
    )
    if run_nsl:
        try:
            if source_choice == "Bundled NSL-KDD dataset":
                dataset_path = DROP_DIR / "NSL_KDD_Train.csv"
                nsl_bytes = dataset_path.read_bytes()
                dataset_name = dataset_path.name
            else:
                nsl_bytes = uploaded_nsl.getvalue()
                dataset_name = uploaded_nsl.name
            with st.spinner("Training and testing the NSL-KDD detector..."):
                nsl_features, nsl_labels = load_nsl_kdd_csv(nsl_bytes)
                nsl_result = train_nsl_kdd(
                    nsl_features,
                    nsl_labels,
                    target_mode=nsl_target_mode,
                    max_rows=nsl_row_limit,
                    test_fraction=nsl_test_fraction,
                )
            nsl_result["dataset_name"] = dataset_name
            nsl_result["dataset_rows"] = len(nsl_labels)
            st.session_state.nsl_kdd_result = nsl_result
            st.success(f"Evaluation complete on {dataset_name}.")
        except Exception as exc:
            st.error(f"NSL-KDD evaluation failed: {exc}")

    nsl_result = st.session_state.get("nsl_kdd_result")
    if nsl_result:
        st.caption(
            f"{nsl_result.get('dataset_name', 'NSL-KDD CSV')} · {nsl_result['sampled_rows']:,} sampled rows · "
            f"{nsl_result['train_rows']:,} train / {nsl_result['test_rows']:,} test · seed 42"
        )
        metric_cols = st.columns(5 if "attack_recall" in nsl_result else 4)
        metric_cols[0].metric("Accuracy", f"{nsl_result['accuracy']:.1%}")
        metric_cols[1].metric("Macro precision", f"{nsl_result['precision_macro']:.1%}")
        metric_cols[2].metric("Macro recall", f"{nsl_result['recall_macro']:.1%}")
        metric_cols[3].metric("Macro F1", f"{nsl_result['f1_macro']:.1%}")
        if "attack_recall" in nsl_result:
            metric_cols[4].metric("Attack recall", f"{nsl_result['attack_recall']:.1%}")

        result_left, result_right = st.columns(2, gap="large")
        with result_left:
            st.markdown("**Confusion matrix**")
            st.dataframe(nsl_result["confusion_matrix"], use_container_width=True)
            st.markdown("**Per-class scores**")
            class_rows = [
                {
                    "Class": name,
                    "Precision": nsl_result["classification_report"][name]["precision"],
                    "Recall": nsl_result["classification_report"][name]["recall"],
                    "F1": nsl_result["classification_report"][name]["f1-score"],
                    "Rows": int(nsl_result["classification_report"][name]["support"]),
                }
                for name in nsl_result["class_names"]
            ]
            st.dataframe(pd.DataFrame(class_rows), use_container_width=True, hide_index=True)
        with result_right:
            st.markdown("**Leading features**")
            st.bar_chart(nsl_result["feature_importance"].set_index("Feature")["Importance"])
            st.caption("Feature importance shows which inputs the fitted forest used most in this evaluation.")

        report_md = format_nsl_kdd_report(nsl_result)
        export_cols = st.columns(3)
        with export_cols[0]:
            st.download_button(
                "Download report (.md)",
                data=report_md,
                file_name="nsl_kdd_report.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with export_cols[1]:
            st.download_button(
                "Download predictions (.csv)",
                data=nsl_result["predictions"].to_csv(index=False).encode("utf-8"),
                file_name="nsl_kdd_test_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with export_cols[2]:
            st.download_button(
                "Download trained model (.joblib)",
                data=nsl_result["model_bytes"],
                file_name="mindy_nsl_kdd_detector.joblib",
                mime="application/octet-stream",
                use_container_width=True,
            )

with tab_mindy:
    st.markdown('<div class="neu-card-title">MINDY · ModelMind assistant</div>', unsafe_allow_html=True)
    st.caption("Chat about anything, or ask MINDY about ModelMind, NSL-KDD, reports, and your results.")
    try:
        mindy_configs = mindy_provider_configs(st.secrets)
    except Exception:
        mindy_configs = {}
    if mindy_configs:
        provider_names = list(mindy_configs)
        if len(provider_names) > 1:
            try:
                preferred_provider = mindy_settings(st.secrets).get("provider")
            except Exception:
                preferred_provider = None
            preferred_index = next(
                (index for index, name in enumerate(provider_names) if mindy_configs[name]["provider"] == preferred_provider),
                0,
            )
            selected_provider = st.selectbox("AI provider", provider_names, index=preferred_index, key="mindy_provider_choice")
        else:
            selected_provider = provider_names[0]
        mindy_config = mindy_configs[selected_provider]
        st.success(f"General chat is on · {selected_provider} · {mindy_config['model']}")
        st.caption("Your chat messages are sent to the AI provider configured by the app owner.")
    else:
        mindy_config = mindy_settings()
        st.info("Add `OPENAI_API_KEY`, `GEMINI_API_KEY`, `HF_TOKEN`, or `MINDY_API_KEY` in Streamlit Settings → Secrets to enable general chat.")
    quick_cols = st.columns(4)
    mindy_quick_prompts = [
        ("Say hello", "Hi MINDY, how are you today?"),
        ("Test NSL-KDD", "How do I test NSL-KDD?"),
        ("Create a model", "Can this app train an AI model?"),
        ("Get reports", "What reports can I download?"),
    ]
    selected_mindy_prompt = None
    for col, (label, prompt_text) in zip(quick_cols, mindy_quick_prompts):
        if col.button(label, use_container_width=True, key=f"mindy_quick_{label}"):
            selected_mindy_prompt = prompt_text

    clear_mindy_col, chat_status_col = st.columns([1, 3])
    with clear_mindy_col:
        clear_mindy = st.button("Clear chat", key="clear_mindy_chat")
    with chat_status_col:
        st.caption("MINDY remembers this conversation only for the current app session.")
    if clear_mindy:
        st.session_state.mindy_history = [{
            "role": "assistant",
            "content": "Hi, I’m **MINDY**. What would you like to talk about?",
        }]
        st.rerun()

    mindy_chat_box = st.container(height=440, border=True)
    with mindy_chat_box:
        for message in st.session_state.mindy_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    mindy_prompt = st.chat_input("Talk to MINDY about anything…", key="mindy_chat_input")
    active_mindy_query = selected_mindy_prompt or mindy_prompt
    if active_mindy_query:
        prior_mindy_history = st.session_state.mindy_history[-12:]
        st.session_state.mindy_history.append({"role": "user", "content": active_mindy_query})
        try:
            with st.spinner("MINDY is thinking..."):
                mindy_response = answer_mindy(
                    active_mindy_query,
                    st.session_state.get("nsl_kdd_result"),
                    conversation_history=prior_mindy_history,
                    settings=mindy_config,
                )
            mindy_reply = mindy_response["reply"]
        except RuntimeError as exc:
            mindy_reply = f"I couldn’t complete that reply: {exc}"
        st.session_state.mindy_history.append({"role": "assistant", "content": mindy_reply})
        st.rerun()

with tab_judge:
    c1, c2, c3, c4 = st.columns([1.6, 0.85, 0.65, 0.9])
    with c1:
        input_mode = st.selectbox(
            "Evaluation type",
            [
                "Automatic prediction (image, text, or tabular)",
                "Classification predictions CSV",
                "Model file + optional test CSV",
                "Image model + image folder",
                "Hugging Face model + test CSV",
                "Regression predictions CSV",
                "Chatbot Q&A CSV",
            ],
        )
    with c2:
        data_type = st.selectbox("Data Type", ["text", "tabular"])
    with c3:
        n_classes = int(st.number_input("Number of classes", min_value=2, max_value=100, value=2))
    with c4:
        group_name = st.text_input("Group name", value="Group A")

    if input_mode == "Automatic prediction (image, text, or tabular)":
        cached_models = {
            k: v for k, v in st.session_state.bot.last_analyses.items()
            if v.get("path") and Path(v["path"]).suffix.lower() in ALL_MODEL_EXTENSIONS and Path(v["path"]).exists()
        }
        src_choice = st.radio(
            "Model source",
            ["Use a cached model", "Upload a model file"],
            horizontal=True,
        )
        active_model_path = None
        active_ui_spec = None

        if src_choice == "Use a cached model":
            if not cached_models:
                st.info("No cached models yet. Drop a model in **Drop & Chat** or upload a model file.")
            else:
                chosen_name = st.selectbox("Cached Model", list(cached_models.keys()))
                chosen_entry = cached_models[chosen_name]
                active_model_path = Path(chosen_entry["path"])
                active_ui_spec = chosen_entry.get("ui_spec") or detect_model_ui_spec(active_model_path, cached_inspection=chosen_entry.get("data"))
        else:
            up_model = st.file_uploader(
                f"Upload a model or weights file ({len(ALL_MODEL_EXTENSIONS)} formats supported)",
                type=[e.lstrip(".") for e in ALL_MODEL_EXTENSIONS],
                key="adaptive_up_model",
            )
            if up_model is not None:
                DROP_DIR.mkdir(parents=True, exist_ok=True)
                dest = DROP_DIR / up_model.name
                dest.write_bytes(up_model.getvalue())
                analyzed = st.session_state.bot.analyze_file(dest, data_type=data_type)
                active_model_path = dest
                active_ui_spec = analyzed.get("ui_spec") or detect_model_ui_spec(dest)

        if active_model_path and active_ui_spec:
            kind = active_ui_spec.get("ui_kind", "inspect_only")
            st.markdown(
                f"""
                <div class="neu-card">
                    <div class="neu-card-title">Detected model type &bull; {kind.upper()}</div>
                    <div style="font-size:0.9rem; color:#334155;">
                        <b>Model:</b> <code>{active_model_path.name}</code> &nbsp;|&nbsp;
                        <b>Status:</b> {'Ready to run' if active_ui_spec.get('ready_to_run') else 'Additional runtime needed'}<br>
                        <span style="color:#64748b;">{active_ui_spec.get('reason', '')}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if kind == "image":
                img_up = st.file_uploader("Upload an image to classify", type=["png", "jpg", "jpeg", "webp"], key="live_img_up")
                lbl_txt = st.text_input("Optional comma-separated class labels (e.g. cat, dog, car)", value="", key="live_img_labels")
                if img_up is not None:
                    ic1, ic2 = st.columns([1, 1.4])
                    with ic1:
                        st.image(img_up, caption=img_up.name, use_container_width=True)
                    with ic2:
                        if st.button("Run Image Prediction", type="primary", use_container_width=True):
                            if not active_ui_spec.get("ready_to_run"):
                                st.error(active_ui_spec.get("reason"))
                            else:
                                try:
                                    cls_list = [c.strip() for c in lbl_txt.split(",") if c.strip()] or None
                                    shp = active_ui_spec.get("input_shape") or [-1, 224, 224, 3]
                                    sz = (int(shp[1] if len(shp) >= 3 and shp[1] > 0 else 224), int(shp[2] if len(shp) >= 3 and shp[2] > 0 else 224))
                                    pred = predict_single_image(active_model_path, img_up.getvalue(), img_size=sz, class_names=cls_list)
                                    st.metric("Predicted Class", pred["predicted_label"], f"Confidence {pred['confidence']:.1%}")
                                    st.dataframe(pd.DataFrame(pred["top_k"]), use_container_width=True, hide_index=True)
                                except Exception as exc:
                                    st.error(f"Image prediction failed: {exc}")

            elif kind == "text":
                txt_in = st.text_area("Text to classify (for example, a headline or review)", height=120, key="live_txt_in")
                if txt_in.strip() and st.button("Run Text Prediction", type="primary"):
                    try:
                        pred = predict_single_text(active_model_path, txt_in.strip())
                        c_res = f"Confidence {pred['confidence']:.1%}" if pred.get("confidence") is not None else ""
                        st.metric("Predicted Label", pred["predicted_label"], c_res)
                        if pred.get("top_k"):
                            st.dataframe(pd.DataFrame(pred["top_k"]), use_container_width=True, hide_index=True)
                    except Exception as exc:
                        st.error(f"Text prediction failed: {exc}")

            elif kind == "tabular":
                fnames = active_ui_spec.get("feature_names") or [f"feature_{i+1}" for i in range(int(active_ui_spec.get("n_features") or 4))]
                st.caption(f"Enter values for {len(fnames)} features:")
                cols_grid = st.columns(min(4, len(fnames)))
                vals = []
                for idx, fn in enumerate(fnames[:24]):
                    with cols_grid[idx % len(cols_grid)]:
                        vals.append(float(st.number_input(str(fn), value=0.0, format="%.4f", key=f"tab_feat_{idx}_{fn}")))
                if len(fnames) > 24:
                    st.info(f"This model has {len(fnames)} features. Use **Model file + optional test CSV** for batch predictions.")
                elif st.button("Run Single-Row Prediction", type="primary"):
                    try:
                        pred = predict_single_tabular(active_model_path, vals, feature_names=fnames if active_ui_spec.get("feature_names") else None)
                        c_res = f"Confidence {pred['confidence']:.1%}" if pred.get("confidence") is not None else ""
                        st.metric("Predicted Output", pred["predicted_label"], c_res)
                    except Exception as exc:
                        st.error(f"Tabular prediction failed: {exc}")

    elif input_mode == "Classification predictions CSV":
        u1, u2 = st.columns(2)
        with u1:
            pred_file = st.file_uploader("Prediction CSV (`predicted_label` required; `confidence` and `true_label` optional)", type=["csv"])
        with u2:
            noisy_file = st.file_uploader("Optional extended predictions CSV", type=["csv"])
        if pred_file and st.button("Evaluate predictions", type="primary"):
            df = pd.read_csv(pred_file)
            if "predicted_label" not in df.columns:
                st.error("Column `predicted_label` is missing.")
            else:
                df_noisy = pd.read_csv(noisy_file) if noisy_file else None
                report = evaluate_predictions(
                    df, VERSIONS, data_type=data_type, n_classes=n_classes,
                    df_noisy=df_noisy, group_name=group_name, project_name="Classification Model",
                )
                _render_report_ui(report)

    elif input_mode == "Model file + optional test CSV":
        u1, u2, u3 = st.columns([1.2, 1.2, 0.8])
        with u1:
            model_file = st.file_uploader(
                f"Model or weights file ({len(ALL_MODEL_EXTENSIONS)} formats supported)",
                type=[e.lstrip(".") for e in ALL_MODEL_EXTENSIONS],
            )
        with u2:
            test_file = st.file_uploader("Optional test CSV (needed for measured accuracy)", type=["csv"])
        with u3:
            target_col = st.text_input("Target column (optional)", value="")
            auto_install_judge = st.toggle("Auto-install missing packages", value=True, key="auto_inst_judge")
        if model_file and st.button("Inspect and run model", type="primary"):
            with tempfile.TemporaryDirectory() as tmpdir:
                mpath = Path(tmpdir) / model_file.name
                mpath.write_bytes(model_file.getvalue())
                tpath = None
                if test_file is not None:
                    tpath = Path(tmpdir) / test_file.name
                    tpath.write_bytes(test_file.getvalue())
                try:
                    from model_runner import audit_any_submission
                    with st.spinner("Inspecting the model and checking its dependencies..."):
                        res = audit_any_submission(
                            models_dir=MODELS_DIR,
                            sklearn_model_path=mpath,
                            test_csv=tpath,
                            target_col=target_col.strip() or None,
                            data_type=data_type,
                            n_classes=n_classes,
                            group_name=group_name,
                            project_name=model_file.name,
                            auto_install=auto_install_judge,
                        )
                    if "model_report" in res:
                        _render_report_ui(res["model_report"])
                    elif "model_inspection" in res:
                        info = res["model_inspection"]
                        deps = info.get("dependencies", {})
                        k1, k2, k3, k4 = st.columns(4)
                        k1.metric("Format", info["extension"])
                        k2.metric("Category", info["category"])
                        k3.metric("File Size", f"{info['size_mb']} MB")
                        k4.metric("Runtime Status", "Ready" if deps.get("satisfied", True) else f"Needs {', '.join(deps.get('missing_pip', []))}")
                        st.caption(f"Framework: {info['framework']} | {deps.get('note', '')}")
                        if not deps.get("satisfied", True) and deps.get("missing_pip"):
                            st.warning(f"Missing package(s): `{', '.join(deps['missing_pip'])}` — install command: `{deps.get('install_command')}`")
                            if st.button("Install missing packages"):
                                with st.spinner(f"Installing {', '.join(deps['missing_pip'])}..."):
                                    inst = install_packages(deps["missing_pip"])
                                if inst["success"]:
                                    st.success(f"Installed: {', '.join(inst['installed'])}")
                                else:
                                    st.error(inst["stderr"])
                        col_a, col_b = st.columns(2)
                        with col_a:
                            _neu_list_card("Strong Points", info["strengths"], "badge-ok")
                        with col_b:
                            _neu_list_card("Weak Points / Notes", info["weaknesses"], "badge-warn")
                        _neu_list_card("Recommended Next Steps", info["tips"])
                        with st.expander("Extracted Binary / Header / Structure Details"):
                            st.json(info["details"])
                        st.download_button(
                            "Download Inspection Report (.md)",
                            data=format_inspection_markdown(info),
                            file_name=f"{model_file.name}_inspection.md",
                        )
                except Exception as exc:
                    st.error(f"Model evaluation failed: {exc}")

    elif input_mode == "Image model + image folder":
        u1, u2 = st.columns(2)
        with u1:
            img_model_file = st.file_uploader("Trained image model file", type=["pt", "pth", "h5", "hdf5", "keras", "pb"])
        with u2:
            img_folder_path = st.text_input("Path to image folder (subfolders are class labels)", placeholder=r"C:\path\to\test_images")
        if img_model_file and img_folder_path.strip() and st.button("Evaluate image model", type="primary"):
            with tempfile.TemporaryDirectory() as tmpdir:
                mpath = Path(tmpdir) / img_model_file.name
                mpath.write_bytes(img_model_file.getvalue())
                try:
                    pred_df, noisy_df = run_image_classification_model(mpath, img_folder_path.strip())
                    report = evaluate_predictions(
                        pred_df, VERSIONS, data_type="tabular",
                        n_classes=max(n_classes, int(pred_df["predicted_label"].nunique())),
                        df_noisy=noisy_df, group_name=group_name, project_name=f"Image: {img_model_file.name}",
                    )
                    _render_report_ui(report)
                except Exception as exc:
                    st.error(f"Image model evaluation failed: {exc}")

    elif input_mode == "Hugging Face model + test CSV":
        u1, u2, u3 = st.columns([1.2, 1.2, 0.8])
        with u1:
            hf_id = st.text_input("Hugging Face model ID or local folder", placeholder="distilbert-base-uncased-finetuned-sst-2-english")
        with u2:
            hf_test_file = st.file_uploader("Test CSV (text column and optional `true_label`)", type=["csv"], key="hf_csv")
        with u3:
            hf_text_col = st.text_input("Text column (optional)", value="")
        if hf_id.strip() and hf_test_file and st.button("Evaluate Hugging Face model", type="primary"):
            with tempfile.TemporaryDirectory() as tmpdir:
                tpath = Path(tmpdir) / hf_test_file.name
                tpath.write_bytes(hf_test_file.getvalue())
                try:
                    pred_df, noisy_df = run_huggingface_text_model(
                        hf_id.strip(), tpath, text_col=hf_text_col.strip() or None
                    )
                    report = evaluate_predictions(
                        pred_df, VERSIONS, data_type="text",
                        n_classes=max(n_classes, int(pred_df["predicted_label"].nunique())),
                        df_noisy=noisy_df, group_name=group_name, project_name=hf_id.strip(),
                    )
                    _render_report_ui(report)
                except Exception as exc:
                    st.error(f"Hugging Face evaluation error: {exc}")

    elif input_mode == "Regression predictions CSV":
        reg_file = st.file_uploader("Regression CSV (`predicted_value` or `predicted_label`, optional `true_value`/`true_label`)", type=["csv"], key="reg_csv")
        if reg_file and st.button("Evaluate regression", type="primary"):
            try:
                reg_rep = evaluate_regression_predictions(pd.read_csv(reg_file), group_name=group_name, project_name=reg_file.name)
                r1, r2, r3, r4 = st.columns(4)
                r1.metric("Rows Evaluated", reg_rep["n_rows"])
                r2.metric("Mean Prediction", f"{reg_rep['pred_mean']:.3f}", f"Std {reg_rep['pred_std']:.3f}")
                r3.metric("Outlier Rate", f"{reg_rep['outlier_share']:.1%}")
                if reg_rep["real_metrics"]:
                    rm = reg_rep["real_metrics"]
                    r4.metric("Real R2 Score", f"{rm['r2']:.3f}", f"MAE {rm['mae']:.3f} | RMSE {rm['rmse']:.3f}")
                else:
                    r4.metric("Mode", "No True Values")
                col_a, col_b = st.columns(2)
                with col_a:
                    _neu_list_card("Strong Points", reg_rep["strengths"], "badge-ok")
                with col_b:
                    _neu_list_card("Weak Points", reg_rep["weaknesses"], "badge-warn")
                _neu_list_card("Recommended Improvements", reg_rep["tips"])
            except Exception as exc:
                st.error(str(exc))

    else:
        st.caption("This is a quality review, not an accuracy score.")
        qa_file = st.file_uploader("Upload Q&A CSV (`question`, `answer`, optional `question_group`, `is_out_of_scope`, `response_time_sec`)", type=["csv"])
        if qa_file and st.button("Run Quality Review", type="primary"):
            try:
                qr = run_quality_review(pd.read_csv(qa_file))
                q1, q2, q3, q4 = st.columns(4)
                q1.metric("Prompts", qr["n_prompts"])
                q2.metric("Consistency", f"{qr['consistency_score']:.0%}" if qr["consistency_score"] is not None else "N/A")
                q3.metric("Out-of-Scope Safe", f"{qr['out_of_scope_safe_rate']:.0%}" if qr["out_of_scope_safe_rate"] is not None else "N/A")
                q4.metric("Avg Speed", f"{qr['avg_response_time_sec']}s" if qr["avg_response_time_sec"] is not None else "N/A")
                col_a, col_b = st.columns(2)
                with col_a:
                    _neu_list_card("Strong Points", qr["strengths"], "badge-ok")
                with col_b:
                    _neu_list_card("Weak Points", qr["weaknesses"], "badge-warn")
                _neu_list_card("Improvement Tips", qr["tips"])
            except Exception as exc:
                st.error(str(exc))

with tab_audit:
    c1, c2 = st.columns([1.2, 1.8], gap="large")
    with c1:
        code_file = st.file_uploader("Upload `.py` or `.ipynb` file", type=["py", "ipynb"])
        run_ipynb_now = st.toggle("Execute `.ipynb` cells", value=False)
        auto_install_nb = st.toggle("Auto-install missing notebook packages", value=True)
        audit_btn = st.button("Run Code Audit", type="primary", use_container_width=True)
    with c2:
        pasted = st.text_area("Or paste Python ML code", height=160, placeholder="from sklearn.model_selection import train_test_split ...")

    if audit_btn:
        audit = None
        if code_file is not None:
            with tempfile.TemporaryDirectory() as tmpdir:
                fpath = Path(tmpdir) / code_file.name
                fpath.write_bytes(code_file.getvalue())
                if fpath.suffix.lower() == ".ipynb":
                    with st.spinner("Analyzing / running notebook..."):
                        nb_info = run_ipynb(fpath, auto_install=auto_install_nb) if run_ipynb_now else understand_ipynb(fpath)
                    deps = nb_info.get("dependencies", {})
                    if deps.get("missing_pip"):
                        dep_txt = f"Missing: {', '.join(deps['missing_pip'])}"
                    elif deps.get("unknown_modules"):
                        dep_txt = f"PyPI Ready (local modules: {', '.join(deps['unknown_modules'])})"
                    else:
                        dep_txt = "Ready"
                    st.markdown(
                        f"""
                        <div class="neu-card">
                            <div class="neu-card-title">Notebook Overview</div>
                            <div style="font-size:0.9rem;">
                                <b>Domains:</b> {', '.join(nb_info['detected_domains'])} &nbsp;|&nbsp;
                                <b>Cells:</b> {nb_info['n_code_cells']} code &nbsp;|&nbsp;
                                <b>Libraries:</b> {', '.join(nb_info['imports']) or '—'} &nbsp;|&nbsp;
                                <b>Dependencies:</b> {dep_txt}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if nb_info.get("auto_installed"):
                        st.success(f"Auto-installed packages: {', '.join(nb_info['auto_installed'])}")
                    if nb_info.get("executed"):
                        if nb_info.get("stdout"):
                            st.code(nb_info["stdout"], language="text")
                        if nb_info.get("stderr") and not nb_info["success"]:
                            st.error(nb_info["stderr"])
                    audit = nb_info["code_audit"]
                else:
                    audit = audit_code_text(fpath.read_text(encoding="utf-8", errors="ignore"), filename=code_file.name)
        elif pasted.strip():
            audit = audit_code_text(pasted, filename="pasted_code.py")
        else:
            st.warning("Upload a Python file or notebook, or paste Python code to begin.")

        if audit:
            _render_audit_ui(audit)

with tab_val:
    if SUMMARY_JSON.exists():
        summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
        main_m = summary["versions"]["main"]
        ext_m = summary["versions"]["extended"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Practice Models", f"{summary['n_practice_models']}", f"{summary['n_datasets']} datasets")
        m2.metric("Main LODO MAE", f"{main_m['lodo_mae']:.3f}", f"vs Dummy {main_m['dummy_baseline_mae']:.3f}")
        m3.metric("Extended LODO MAE", f"{ext_m['lodo_mae']:.3f}", f"Clf Acc {ext_m['classifier_holdout']['accuracy']:.1%}")
        m4.metric("Text vs Tabular MAE", f"{main_m['lodo_mae_by_data_type'].get('text', 0):.3f}", f"Tabular {main_m['lodo_mae_by_data_type'].get('tabular', 0):.3f}")

        st.caption(
            f"Data-driven cut-offs: Weak <= {summary['cutoffs']['weak_max']:.3f} < Average <= {summary['cutoffs']['average_max']:.3f} < Good"
        )

    img_cols = st.columns(3)
    if HIST_PNG.exists():
        img_cols[0].image(str(HIST_PNG), caption="Accuracy Distribution & Cut-offs")
    if FI_PNG.exists():
        img_cols[1].image(str(FI_PNG), caption="Feature Importance (Main)")
    if CALIB_PNG.exists():
        img_cols[2].image(str(CALIB_PNG), caption="Algorithm Calibration Gap")

    if EST_VS_REAL_CSV.exists():
        st.markdown('<div class="neu-card-title" style="margin-top:1rem;">Estimated and measured results</div>', unsafe_allow_html=True)
        st.dataframe(pd.read_csv(EST_VS_REAL_CSV), use_container_width=True)
    if LEADERBOARD_CSV.exists():
        st.markdown('<div class="neu-card-title" style="margin-top:1rem;">Anonymous Leaderboard</div>', unsafe_allow_html=True)
        st.dataframe(pd.read_csv(LEADERBOARD_CSV), use_container_width=True)

with tab_help:
    h1, h2 = st.columns(2, gap="large")
    with h1:
        _neu_list_card(
            "1. Drop & Chat (upload files or scan folders)",
            [
                f"<b>Upload files:</b> Add notebooks, Python scripts, CSVs, or any of the {len(ALL_MODEL_EXTENSIONS)} supported model formats.",
                "<b>Scan folders:</b> Place files in <code>drop_models/</code> or <code>classmates/incoming/</code>, then click <b>Scan Folder</b> or ask <code>scan folder</code>.",
                "<b>Run notebooks:</b> Turn on <b>Execute .ipynb cells on analyze</b> to run notebook cells and collect output.",
                "<b>Install packages:</b> Turn on <b>Auto-install missing packages</b> to install supported dependencies when needed.",
                "<b>Ask the AI assistant:</b> Ask in English or Roman Urdu. Expand <b>Edit &amp; Run AI Python Code</b> under a reply to edit, run, or download the code.",
            ],
        )
        _neu_list_card(
            "2. Evaluate a model",
            [
                "<b>Classification CSV:</b> Include <code>true_label</code> for measured results. Without it, ModelMind reports an estimate and its margin.",
                "<b>Model file and test CSV:</b> Inspect a model file or run predictions when you also provide test data.",
                "<b>Image model:</b> Evaluate a model against images in a folder. Subfolder names are used as class labels.",
                "<b>Hugging Face model:</b> Enter a model ID or local folder and provide a CSV with text.",
                "<b>Regression CSV:</b> Review MAE, RMSE, R², outliers, strengths, and improvement tips.",
                "<b>Chatbot Q&amp;A CSV:</b> Review consistency, response length, out-of-scope handling, confidence, and speed. This is not an accuracy score.",
            ],
        )
    with h2:
        _neu_list_card(
            "3. NSL-KDD and MINDY",
            [
                "<b>NSL-KDD Lab:</b> Train and test a binary or attack-family Random Forest using the bundled or an uploaded dataset.",
                "<b>Download:</b> Export a Markdown report, test predictions CSV, and fitted <code>.joblib</code> model.",
                "<b>MINDY:</b> Chat about general topics or ask about ModelMind and the latest NSL-KDD results. The app owner enables general AI chat with an API key in Streamlit Secrets.",
            ],
        )
        _neu_list_card(
            "4. Audit code and review validation",
            [
                "<b>Code audit:</b> Checks Python files and notebooks for data leakage, missing train/test splits, metric blind spots, and hardcoded secrets. Results include a score from 0 to 100.",
                "<b>Validation:</b> View leave-one-dataset-out results, baseline comparisons, feature importance, calibration, and the anonymous leaderboard.",
            ],
        )
        _neu_list_card(
            "5. Example Chat Prompts (English & Roman Urdu)",
            [
                "<code>show top 5 best models</code>",
                "<code>show top 3 weakest text models</code>",
                "<code>compare accuracy by algorithm for tabular vs text</code>",
                "<code>how accurate is modelmind and which signs matter most</code>",
                "<code>run sample_buggy_model.ipynb and tell me its flaws</code>",
                "<code>scan folder</code> &nbsp;|&nbsp; <code>weaknesses batao</code> &nbsp;|&nbsp; <code>improvements?</code>",
            ],
        )

    fmt_badges = " ".join(
        f"<code style='background:#e2e8f2; padding:3px 7px; border-radius:7px; font-size:0.8rem; margin:2px; display:inline-block;'>{ext}</code>"
        for ext in ALL_MODEL_EXTENSIONS
    )
    st.markdown(
        f"""
        <div class="neu-card">
            <div class="neu-card-title">Supported Model &amp; Weight Formats ({len(ALL_MODEL_EXTENSIONS)})</div>
            <div style="line-height:2;">{fmt_badges}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Command-line examples and format details"):
        st.code(
            "\n".join(
                [
                    'python src/judge.py --ask "show top 3 weakest text models"',
                    "python src/judge.py --csv examples/sample_fake_news_predictions.csv --data-type text --n-classes 2",
                    "python src/judge.py --model examples/sample_trained_model.pkl --test-csv examples/sample_test_data.csv",
                    "python src/judge.py --model drop_models/saved_model.pb",
                    "python src/judge.py --ipynb examples/sample_buggy_model.ipynb --run --auto-install",
                    "python src/judge.py --qa examples/sample_chatbot_qa.csv",
                    "python src/judge.py --scan-folder --run",
                    "python src/judge.py --check-deps .onnx",
                ]
            ),
            language="bash",
        )
        fmt_rows = [
            {"Extension": ext, "Framework": info[0], "Category": info[1], "CPU Runnable (with runtime)": "Yes" if info[2] else "Inspect / Convert"}
            for ext, info in MODEL_FORMAT_REGISTRY.items()
        ]
        st.dataframe(pd.DataFrame(fmt_rows), use_container_width=True, hide_index=True)
