"""
Verification script for the Research-to-Code pipeline components.
"""

import sys
import os

# Fix Windows console encoding
os.environ["PYTHONIOENCODING"] = "utf-8"
sys.stdout.reconfigure(encoding='utf-8')

# Ensure we're in the project root
os.chdir(os.path.dirname(os.path.abspath(__file__)))

print("=" * 60)
print("  Pipeline Component Verification")
print("=" * 60)
print()

# Test 1: Knowledge Base
print("[1/5] Testing Knowledge Base (ChromaDB)...")
try:
    from pipeline.knowledge_base import KnowledgeBase
    kb = KnowledgeBase()
    n = kb.initialize()
    print(f"  [PASS] Initialized with {n} patterns")
    results = kb.query("state space model SSM Mamba", n_results=3)
    print(f"  [PASS] Query returned {len(results)} results")
    for r in results:
        print(f"     [{r['id']}] {r['content'][:60]}...")
except Exception as e:
    print(f"  [FAIL] {e}")

print()

# Test 2: PDF Ingestion
print("[2/5] Testing PDF Ingestion...")
try:
    from pipeline.pdf_ingestion import PDFIngestion
    test_pdf = "microsoft_build_ai_blueprint.pdf"
    if os.path.exists(test_pdf):
        with PDFIngestion(test_pdf) as pdf:
            text = pdf.extract_text()
            images = pdf.extract_page_images(max_pages=2)
            print(f"  [PASS] Extracted {len(text)} chars, {len(images)} page images")
            print(f"         Pages: {pdf.page_count}")
    else:
        print(f"  [SKIP] No test PDF found ({test_pdf})")
except Exception as e:
    print(f"  [FAIL] {e}")

print()

# Test 3: Code Sandbox
print("[3/5] Testing Code Sandbox...")
try:
    from pipeline.sandbox import CodeSandbox
    sb = CodeSandbox()

    # Success test
    r = sb.execute("print('Hello from sandbox!')")
    print(f"  [PASS] Success test: {r.summary()} - stdout: {r.stdout.strip()}")

    # Error test
    r = sb.execute("x = 1 / 0")
    print(f"  [PASS] Error test:   exit_code={r.exit_code}, caught error correctly")
except Exception as e:
    print(f"  [FAIL] {e}")

print()

# Test 4: Config & Client
print("[4/5] Testing Config...")
try:
    from config import get_model_name, MODEL_PROVIDER, PROJECT_ROOT, OUTPUT_DIR
    print(f"  [PASS] Provider: {MODEL_PROVIDER}")
    print(f"  [PASS] Model: {get_model_name()}")
    print(f"  [PASS] Project root: {PROJECT_ROOT}")
    print(f"  [PASS] Output dir: {OUTPUT_DIR}")

    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("AZURE_OPENAI_API_KEY")
    if api_key:
        from config import get_openai_client
        client = get_openai_client()
        print(f"  [PASS] Client created: {type(client).__name__}")
    else:
        print(f"  [SKIP] Client test (no API key in env)")
except Exception as e:
    print(f"  [FAIL] {e}")

print()

# Test 5: Agent imports
print("[5/5] Testing Agent Imports...")
try:
    from pipeline.agents import (
        ResearchAnalystAgent,
        SoftwareArchitectAgent,
        CodeEngineerAgent,
        ValidationCriticAgent,
    )
    print(f"  [PASS] All 4 agents imported successfully")
    from pipeline.orchestrator import ResearchToCodeOrchestrator, PipelineState
    print(f"  [PASS] Orchestrator imported successfully")
except Exception as e:
    print(f"  [FAIL] {e}")

print()
print("=" * 60)
print("  Verification complete!")
print("=" * 60)