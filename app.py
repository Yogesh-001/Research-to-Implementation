"""
Research-to-Code Orchestrator — Streamlit Web Interface.
A polished demo UI for the Microsoft Build AI Hackathon.
Run:
    streamlit run app.py
"""

import time
import os
from html import escape
from uuid import uuid4
import json
import streamlit as st
from pathlib import Path
from dotenv import load_dotenv

# Page config MUST be the first streamlit command
st.set_page_config(
    page_title="Research-to-Code Orchestrator",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Re-import after setting page config
from pipeline.orchestrator import ResearchToCodeOrchestrator
from pipeline.source_contract import parse_image_pages
import config

# Inject Custom CSS for dark-mode glassmorphism and modern font styling
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        padding: 2.5rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 2rem;
        border: 1px solid rgba(99, 102, 241, 0.2);
        box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.5);
    }
    
    .main-title {
        font-size: 2.8rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        background: linear-gradient(90deg, #818cf8 0%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .main-subtitle {
        font-size: 1.1rem;
        color: #94a3b8;
        font-weight: 300;
    }
    
    .agent-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    
    .agent-header {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin-bottom: 0.5rem;
    }
    
    .agent-avatar {
        width: 32px;
        height: 32px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: bold;
    }
    
    .console-box {
        background-color: #020617;
        border: 1px solid #1e293b;
        border-radius: 8px;
        padding: 1rem;
        font-family: 'Courier New', Courier, monospace;
        color: #38bdf8;
        max-height: 350px;
        overflow-y: auto;
        margin-top: 1rem;
    }
    
    .stage-active {
        border-left: 4px solid #818cf8 !important;
        background: rgba(99, 102, 241, 0.1) !important;
    }
    
    .stage-success {
        border-left: 4px solid #34d399 !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Load environment
load_dotenv()

# Initialize session state for pipeline execution
if "logs" not in st.session_state:
    st.session_state.logs = []
if "pipeline_active" not in st.session_state:
    st.session_state.pipeline_active = False
if "pipeline_result" not in st.session_state:
    st.session_state.pipeline_result = None
if "current_stage" not in st.session_state:
    st.session_state.current_stage = "Idle"

# Callback function for orchestrator to stream logs
def ui_log_callback(agent: str, message: str):
    st.session_state.logs.append({"agent": agent, "message": message, "time": time.strftime("%H:%M:%S")})
    st.session_state.current_stage = agent
    # Force state update in Streamlit
    log_placeholder.markdown(render_logs_html(), unsafe_allow_html=True)

def render_logs_html() -> str:
    html = '<div class="console-box">'
    for log in st.session_state.logs:
        color = "#f43f5e" if "error" in log["message"].lower() or "failed" in log["message"].lower() else (
            "#10b981" if "success" in log["message"].lower() or "passed" in log["message"].lower() else "#38bdf8"
        )
        html += f'<div style="margin-bottom: 0.4rem;"><span style="color: #64748b;">[{log["time"]}]</span> <strong style="color: {color};">[{escape(log["agent"])}]</strong> <span style="color: #e2e8f0;">{escape(log["message"])}</span></div>'
    html += '</div>'
    return html

# ------------------------------------------------------------------
# Sidebar Configuration
# ------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/nolan/96/artificial-intelligence.png", width=80)
    st.title("🧬 Control Room")
    st.markdown("---")
    
    # LLM Settings
    st.subheader("⚙️ LLM Provider Settings")
    provider = st.selectbox(
        "Model Provider",
        options=["openai", "azure"],
        index=0 if config.MODEL_PROVIDER == "openai" else 1,
        help="Select between standard OpenAI or enterprise Azure OpenAI service."
    )
    
    # Set env vars on modification
    os.environ["MODEL_PROVIDER"] = provider
    config.MODEL_PROVIDER = provider

    if provider == "azure":
        azure_endpoint = st.text_input("Azure Endpoint", value=os.getenv("AZURE_OPENAI_ENDPOINT", ""))
        azure_key = st.text_input("Azure API Key", value=os.getenv("AZURE_OPENAI_API_KEY", ""), type="password")
        azure_deployment = st.text_input("Azure Deployment", value=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o"))
        
        if azure_endpoint: os.environ["AZURE_OPENAI_ENDPOINT"] = azure_endpoint
        if azure_key: os.environ["AZURE_OPENAI_API_KEY"] = azure_key
        if azure_deployment: os.environ["AZURE_OPENAI_DEPLOYMENT"] = azure_deployment
    else:
        openai_key = st.text_input("OpenAI API Key", value=os.getenv("OPENAI_API_KEY", ""), type="password")
        openai_model = st.text_input("OpenAI Model", value=os.getenv("OPENAI_MODEL", "gpt-4o"))
        
        if openai_key: os.environ["OPENAI_API_KEY"] = openai_key
        if openai_model: os.environ["OPENAI_MODEL"] = openai_model

    st.markdown("---")
    st.info("V2: static checks only. Generated code is not independently verified or executed.")

# ------------------------------------------------------------------
# Main UI Layout
# ------------------------------------------------------------------

# Modern Premium Header Card
st.markdown(
    """
    <div class="main-header">
        <div class="main-title">🧬 Research-to-Code Orchestrator</div>
        <div class="main-subtitle">Microsoft Build AI Hackathon 2026 • Autonomous Sequential Multi-Agent System</div>
    </div>
    """,
    unsafe_allow_html=True
)

col_left, col_right = st.columns([1, 2])

# Left column: Operations, Agent stages, Console
with col_left:
    st.subheader("🚀 Operations Panel")
    
    # File Uploader
    uploaded_file = st.file_uploader("Upload Scientific Paper (PDF)", type=["pdf"])
    visual_pages = st.text_input("Optional PDF image pages", placeholder="e.g. 3, 7", help="Leave blank for text-only extraction. Render up to three explicit PDF pages when diagrams or formulas need visual inspection.")
    
    # Default blueprint button
    use_default = st.checkbox("Or use default blueprint PDF for testing", value=False)
    
    # Run Button
    run_btn = st.button("Translate Paper to Code ⚡", type="primary", disabled=st.session_state.pipeline_active)

    st.markdown("### 🤖 Active Agent Topology")
    
    stages = [
        ("PDF Ingestion", "📄 Extracts and indexes text; optional page images"),
        ("Research Analyst", "🔍 Extracts source-grounded specifications"),
        ("Specification Reviewer", "🔎 Reviews facts against paper evidence"),
        ("Software Architect", "📐 Creates structure using RAG"),
        ("Code Engineer", "💻 Generates complete PyTorch code"),
        ("Validation Critic", "🛡️ Check structure without execution")
    ]
    
    for name, desc in stages:
        active_class = "stage-active" if st.session_state.current_stage == name else ""
        success_class = "stage-success" if st.session_state.pipeline_result and st.session_state.pipeline_result.success else ""
        
        st.markdown(
            f"""
            <div class="agent-card {active_class} {success_class}">
                <div class="agent-header">
                    <span style="font-weight: 600; color: #f8fafc;">{name}</span>
                </div>
                <div style="font-size: 0.85rem; color: #94a3b8;">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

# Right column: Output tabs and running log
with col_right:
    st.subheader("📺 Execution Console")
    log_placeholder = st.empty()
    log_placeholder.markdown(render_logs_html(), unsafe_allow_html=True)
    
    if run_btn:
        st.session_state.logs = []
        st.session_state.pipeline_active = True
        st.session_state.pipeline_result = None
        st.session_state.current_stage = "PDF Ingestion"
        
        target_path = None
        if uploaded_file:
            temp_path = config.OUTPUT_DIR / f"upload-{uuid4().hex}.pdf"
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            target_path = temp_path
        elif use_default:
            target_path = Path("microsoft_build_ai_blueprint.pdf")
            
        if not target_path or not target_path.exists():
            st.error("Please upload a PDF file or check the default blueprint path.")
            st.session_state.pipeline_active = False
        else:
            with st.spinner("Executing autonomous agent pipeline..."):
                try:
                    # Initialize orchestrator with callback
                    orch = ResearchToCodeOrchestrator(log_callback=ui_log_callback)
                    # Run end-to-end
                    result = orch.run(target_path, image_pages=parse_image_pages(visual_pages))
                    st.session_state.pipeline_result = result
                    st.session_state.current_stage = "Done"
                    st.warning("Candidate generated. Runtime and mathematical correctness are unverified.")
                except Exception as e:
                    st.error(f"Pipeline crashed: {e}")
                    st.session_state.current_stage = "Failed"
            st.session_state.pipeline_active = False
            
    # Output Panels (Visible after run complete)
    if st.session_state.pipeline_result:
        res = st.session_state.pipeline_result
        st.markdown("### 📦 Output Deliverables")
        
        tab_code, tab_blueprint, tab_specs, tab_validation = st.tabs([
            "💻 Generated PyTorch Code",
            "📐 Architectural Blueprint",
            "🔍 Research Analyst Specs",
            "🛡️ Verification Status"
        ])
        
        with tab_code:
            st.code(res.final_code, language="python")
            
            # Download button
            filename = res.output_path.name if res.output_path else "implementation.py.txt"
            st.download_button(
                label="Download Unverified Candidate (.py.txt) 📥",
                data=res.final_code,
                file_name=filename,
                mime="text/x-python"
            )
            
        with tab_blueprint:
            st.json(res.blueprint)
            
        with tab_specs:
            st.json(res.specs)
            st.markdown("**Specification review (model-based, not independent proof)**")
            st.json(res.spec_review)
            
        with tab_validation:
            st.markdown(f"**Overall Status**: {res.status}")
            st.warning("No generated code was executed. Independent numerical and runtime checks are pending.")
            st.json(res.validation_history)
            if res.report_path:
                st.download_button("Download verification report", res.report_path.read_text(encoding="utf-8"), file_name="report.json", mime="application/json")
