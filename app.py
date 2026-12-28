"""Local Streamlit interface for the research-to-implementation pipeline."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

import config
from pipeline.contracts import StageError
from pipeline.orchestrator import ResearchToCodeOrchestrator
from pipeline.source_contract import parse_image_pages


st.set_page_config(page_title="Research-to-Implementation", layout="wide")
st.markdown(
    """
    <style>
    .block-container {
        max-width: 1240px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF;
        border-color: #D9E3EB;
        border-radius: 12px;
    }
    div[data-testid="stCodeBlock"] pre {
        max-height: 460px;
        overflow: auto;
    }
    @media (max-width: 700px) {
        .block-container {
            padding-top: 1.5rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Research-to-Implementation")
st.write("Turn research papers into source-grounded PyTorch implementation candidates.")
st.divider()

if "result" not in st.session_state:
    st.session_state.result = None
    st.session_state.logs = []
    st.session_state.error = None

inputs, activity = st.columns([5, 7], gap="large")
with inputs:
    with st.container(border=True):
        st.subheader("Research paper")
        uploaded = st.file_uploader("Upload PDF", type=["pdf"], label_visibility="collapsed")
        st.caption(f"Model: {config.get_model_name()} · Provider: {config.MODEL_PROVIDER}")
        with st.expander("Image pages and recovery"):
            image_pages = st.text_input(
                "PDF image pages", placeholder="3, 7",
                help="Select up to three pages for visual evidence. Leave blank for text-only extraction.",
            )
            resume_dir = st.text_input(
                "Resume run directory", placeholder="output/RUN_ID",
                help="Use your own saved run with the same PDF, model and image pages.",
            )
        run = st.button(
            "Generate candidate", type="primary", disabled=uploaded is None,
            use_container_width=True,
        )
        st.caption("PDF text and selected images are sent to your configured model provider. "
                   "Change settings in .env or your shell and restart the app.")

with activity:
    with st.container(border=True):
        st.subheader("Run progress")
        status_panel = st.empty()
        log_panel = st.empty()


def display_logs():
    if st.session_state.logs:
        log_panel.code("\n".join(st.session_state.logs), language="text")
    else:
        with log_panel.container():
            st.markdown("**Extract & review**  \nGround specifications in the paper and review the evidence.")
            st.markdown("**Design & generate**  \nMap the reviewed facts to a PyTorch blueprint and implementation.")
            st.markdown("**Static checks**  \nInspect the candidate without executing generated code.")


def log_callback(stage, message):
    st.session_state.logs.append(f"[{stage}] {message}")
    status_panel.info(f"{stage}: {message}")
    display_logs()


if run:
    st.session_state.result = None
    st.session_state.logs = []
    st.session_state.error = None
    status_panel.info("Preparing the research paper...")
    log_panel.empty()
    try:
        pages = parse_image_pages(image_pages)
    except ValueError as exc:
        st.session_state.error = str(exc)
    else:
        try:
            with TemporaryDirectory() as directory:
                source = Path(directory) / Path(uploaded.name).name
                source.write_bytes(uploaded.getvalue())
                orchestrator = ResearchToCodeOrchestrator(log_callback=log_callback)
                st.session_state.result = orchestrator.run(
                    source, image_pages=pages,
                    resume_from=Path(resume_dir.strip()) if resume_dir.strip() else None,
                )
        except StageError as exc:
            st.session_state.error = str(exc)
        except Exception as exc:
            st.session_state.error = f"{type(exc).__name__}: check local configuration and the run log."

result = st.session_state.result
if st.session_state.error:
    status_panel.error(st.session_state.error)
elif result is not None:
    status_panel.success("Candidate generated. Independent validation is pending.")
else:
    status_panel.info("Upload a research PDF to begin.")
display_logs()

if result is not None:
    st.divider()
    st.subheader(result.specs.get("model_name", "Generated candidate"))
    st.warning("Generated candidate is unverified. No generated code was executed.")

    report_text = None
    report = {}
    if result.report_path:
        try:
            report_text = result.report_path.read_text(encoding="utf-8")
            report = json.loads(report_text)
        except (OSError, ValueError):
            report_text = None
            st.caption("The local run report is unavailable.")

    metrics = st.columns(3)
    metrics[0].metric("PDF pages", report.get("paper_pages", "—"))
    metrics[1].metric("Grounded facts", len(result.specs.get("facts", [])))
    metrics[2].metric("Source segments", report.get("source_segments", "—"))

    downloads = st.columns(2)
    with downloads[0]:
        st.download_button(
            "Download candidate", result.final_code,
            file_name="implementation.py.txt", mime="text/plain", use_container_width=True,
        )
    with downloads[1]:
        if report_text is not None:
            st.download_button(
                "Download run report", report_text,
                file_name="report.json", mime="application/json", use_container_width=True,
            )

    code_tab, specs_tab, blueprint_tab, report_tab = st.tabs(
        ["Implementation", "Specifications & review", "Blueprint", "Report"]
    )
    with code_tab:
        st.code(result.final_code, language="python")
    with specs_tab:
        st.markdown("**Research specifications**")
        st.json(result.specs)
        st.markdown("**Model-based source review**")
        st.json(result.spec_review)
    with blueprint_tab:
        st.json(result.blueprint)
    with report_tab:
        st.write(f"Status: {result.status}")
        if result.report_path:
            st.caption(str(result.report_path))
        if report:
            st.json(report)
        else:
            st.json(result.validation_history)
