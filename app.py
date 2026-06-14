"""
Research-to-Code Orchestrator — Streamlit Web Interface.
A polished demo UI for the Microsoft Build AI Hackathon.
Run:
    streamlit run app.py
"""

import time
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
    unsafe_allow_stdio=True,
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
        html += f'<div style="margin-bottom: 0.4rem;"><span style="color: #64748b;">[{log["time"]}]</span> <strong style="color: {color};">[{log["agent"]}]</strong> <span style="color: #e2e8f0;">{log["message"]}</span></div>'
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
    st.subheader("🔄 Healing Configuration")
    max_retries = st.slider("Max Healing Retries", min_value=1, max_value=5, value=3)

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
    
    # Default blueprint button
    use_default = st.checkbox("Or use default blueprint PDF for testing", value=True)
    
    # Run Button
    run_btn = st.button("Translate Paper to Code ⚡", type="primary", disabled=st.session_state.pipeline_active)

    st.markdown("### 🤖 Active Agent Topology")
    
    stages = [
        ("PDF Ingestion", "📄 Ingests and renders math/layout"),
        ("Research Analyst", "🔍 Vision-analyzes specs into JSON"),
        ("Software Architect", "📐 Creates structure using RAG"),
        ("Code Engineer", "💻 Generates complete PyTorch code"),
        ("Validation Critic", "🛡️ Run sandbox validation & repair")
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
            temp_path = Path("output") / uploaded_file.name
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
                    result = orch.run(target_path, max_healing_retries=max_retries)
                    st.session_state.pipeline_result = result
                    st.session_state.current_stage = "Done"
                    st.success("Pipeline executed successfully!")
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
            "🛡️ Sandbox Validation History"
        ])
        
        with tab_code:
            st.code(res.final_code, language="python")
            
            # Download button
            filename = res.output_path.name if res.output_path else "model.py"
            st.download_button(
                label="Download Generated PyTorch Module (.py) 📥",
                data=res.final_code,
                file_name=filename,
                mime="text/x-python"
            )
            
        with tab_blueprint:
            st.json(res.blueprint)
            
        with tab_specs:
            st.json(res.specs)
            
        with tab_validation:
            st.markdown(f"**Overall Status**: {'✅ PASSED' if res.success else '❌ FAILED'}")
            st.markdown(f"**Retries Used**: {res.retries_used}")
            for idx, hist in enumerate(res.validation_history):
                with st.expander(f"Attempt {idx + 1} - Exit Code: {hist['exit_code']}"):
                    st.markdown(f"**Execution duration**: {hist['duration']:.2f} seconds")
                    st.markdown("**Error Analysis Summary:**")
                    st.write(hist["error_analysis"])
                    if hist["stdout"]:
                        st.markdown("**Stdout output:**")
                        st.code(hist["stdout"])
                    if hist["stderr"]:
                        st.markdown("**Stderr output:**")
                        st.code(hist["stderr"])