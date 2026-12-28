"""Local Streamlit interface for the research-to-implementation pipeline."""

from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

import config
from pipeline.contracts import StageError
from pipeline.orchestrator import ResearchToCodeOrchestrator
from pipeline.source_contract import parse_image_pages


st.set_page_config(page_title="Research-to-Implementation", layout="wide")
st.title("Research-to-Implementation")
st.caption("Generate a PyTorch candidate from a research paper. Review and test it independently before use.")

with st.sidebar:
    st.subheader("Model")
    st.write(f"Provider: {config.MODEL_PROVIDER}")
    st.write(f"Model: {config.get_model_name()}")
    st.caption("Configure the provider in .env or your shell, then restart this local app. Uploaded PDF text and selected page images are sent to that provider.")

uploaded = st.file_uploader("Research paper", type=["pdf"])
image_pages = st.text_input("PDF image pages (optional)", placeholder="3, 7",
                            help="Select up to three pages for visual evidence. Leave blank for text-only extraction.")
resume_dir = st.text_input("Resume from a failed run (optional)", placeholder="output/RUN_ID",
                           help="Use your own saved run directory with the same PDF, model and image pages.")

if "result" not in st.session_state:
    st.session_state.result = None
    st.session_state.logs = []
    st.session_state.error = None

run = st.button("Generate candidate", type="primary", disabled=uploaded is None)
log_panel = st.empty()


def display_logs():
    if st.session_state.logs:
        log_panel.code("\n".join(st.session_state.logs), language="text")


def log_callback(stage, message):
    st.session_state.logs.append(f"[{stage}] {message}")
    display_logs()


if run:
    st.session_state.result = None
    st.session_state.logs = []
    st.session_state.error = None
    try:
        pages = parse_image_pages(image_pages)
    except ValueError as exc:
        st.session_state.error = str(exc)
    else:
        try:
            with st.spinner("Generating candidate..."), TemporaryDirectory() as directory:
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

display_logs()
if st.session_state.error:
    st.error(st.session_state.error)

result = st.session_state.result
if result is not None:
    st.subheader(result.specs.get("model_name", "Generated candidate"))
    st.warning("Generated candidate is unverified. No generated code was executed.")
    code_tab, specs_tab, blueprint_tab, report_tab = st.tabs(
        ["Implementation", "Specifications and review", "Blueprint", "Report"]
    )
    with code_tab:
        st.code(result.final_code, language="python")
        st.download_button("Download candidate", result.final_code,
                           file_name="implementation.py.txt", mime="text/plain")
    with specs_tab:
        st.json(result.specs)
        st.json(result.spec_review)
    with blueprint_tab:
        st.json(result.blueprint)
    with report_tab:
        st.write(f"Status: {result.status}")
        st.json(result.validation_history)
        if result.report_path:
            report = result.report_path.read_text(encoding="utf-8")
            st.caption(str(result.report_path))
            st.download_button("Download run report", report,
                               file_name="report.json", mime="application/json")
