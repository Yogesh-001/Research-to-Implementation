# 🧬 Research-to-Code Orchestrator

**Autonomous Multi-Agent Pipeline for Translating Deep Learning Research Papers into Validated PyTorch Code**

> 🏆 Entry for the Microsoft Build AI Hackathon 2026

---

## 🎯 Project Overview

Scientific publications present breakthrough neural network architectures (like SSMs/Mamba or Vision Transformers) using mathematical notation, structural layer explanations, and dimension maps. However, they regularly omit concrete training details, weight initialization methods, and tensor transformations needed to implement them in production.

The **Research-to-Code Orchestrator** bridges this gap using a deterministic sequential multi-agent pipeline:
1. **PDF Ingestion (PyMuPDF)**: Parses research paper text and visual page layouts.
2. **Research Analyst (Node 1)**: Extracts core equations, components, dimension changes, and hyperparameters.
3. **Software Architect (Node 2 - RAG)**: Queries a local ChromaDB containing optimal PyTorch templates to design a blueprint.
4. **Code Engineer (Node 3)**: Converts the blueprint into runnable PyTorch code with an integrated test execution block.
5. **Validation Critic (Node 4 - Sandbox)**: Executes the code in a secure, isolated sandbox and feeds any traceback error back into a self-healing loop (re-running Node 3 to correct and re-test up to 3 times).

---

## 🛠️ Technology Stack

- **Core Framework**: Python 3.10+, PyTorch
- **Orchestration**: Direct OpenAI/Azure OpenAI API Integration
- **RAG & Search**: ChromaDB (local persistence)
- **Document Processing**: PyMuPDF (`fitz`)
- **Web Interface**: Streamlit (with rich dark-mode custom styling)

---

## 🚀 Getting Started

### 1. Installation
Ensure Python 3.10+ is installed, then install the dependencies:
```bash
pip install -r requirements.txt
```

### 2. Configure Environment
Copy the example environment file and edit the credentials:
```bash
copy .env.example .env
```
Open `.env` and fill in your settings:
- Set `MODEL_PROVIDER=azure` or `MODEL_PROVIDER=openai`.
- Enter your respective OpenAI / Azure OpenAI keys and endpoints.

### 3. Verify System
Run the validation script to verify components:
```bash
python verify.py
```

### 4. Running the Web Interface
Launch the polished Streamlit dashboard:
```bash
streamlit run app.py
```

### 5. Running the CLI
Run the pipeline directly from your terminal:
```bash
python main.py microsoft_build_ai_blueprint.pdf
```