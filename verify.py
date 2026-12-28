"""Check installed components without requesting model generation."""

import os
import tempfile
from pathlib import Path


def check_knowledge_base():
    from pipeline.knowledge_base import KnowledgeBase

    kb = KnowledgeBase()
    count = kb.initialize()
    assert count > 0, "No knowledge patterns"
    results = kb.query("neural network normalization", n_results=3)
    assert results, "Empty retrieval results"
    print(f"  {count} patterns; {len(results)} retrieved")


def check_pdf():
    import pymupdf
    from pipeline.pdf_ingestion import PDFIngestion

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "smoke.pdf"
        with pymupdf.open() as doc:
            for number in (1, 2):
                page = doc.new_page()
                page.insert_text((40, 40), f"Component test page {number}")
            doc.save(path)
        with PDFIngestion(path) as pdf:
            payload = pdf.get_ingestion_payload(image_pages=[2])
            assert payload["page_count"] == 2
            assert "Component test page 1" in payload["pages"][0]
            assert payload["image_pages"] == [2] and len(payload["page_images"]) == 1
    print("  Extracted two pages and rendered the selected page")


def check_config():
    from config import MODEL_PROVIDER, get_model_name, get_openai_client

    print(f"  Provider: {MODEL_PROVIDER}; model: {get_model_name()}")
    key_name = "AZURE_OPENAI_API_KEY" if MODEL_PROVIDER == "azure" else "OPENAI_API_KEY"
    key = os.getenv(key_name)
    if key and key not in ("your_openai_api_key_here", "your_azure_api_key_here"):
        client = get_openai_client()
        print(f"  Client created: {type(client).__name__}")
        client.close()
    else:
        print("  Client creation skipped: no API key configured")


def check_pipeline():
    from pipeline.agents import (
        ResearchAnalystAgent, SpecificationReviewerAgent, SoftwareArchitectAgent,
        CodeEngineerAgent, ValidationCriticAgent,
    )
    from pipeline.orchestrator import ResearchToCodeOrchestrator

    result = ValidationCriticAgent().validate_code("class Example:\n    pass")
    assert result["status"] == "generated_unverified" and not result["success"]
    print("  Pipeline imports and static validation passed")


def main():
    checks = [
        ("Knowledge base", check_knowledge_base),
        ("PDF ingestion", check_pdf),
        ("Configuration", check_config),
        ("Pipeline imports and static validation", check_pipeline),
    ]
    failures = 0
    for number, (name, check) in enumerate(checks, 1):
        print(f"[{number}/{len(checks)}] {name}")
        try:
            check()
            print("  [PASS]")
        except Exception as exc:
            failures += 1
            print(f"  [FAIL] {type(exc).__name__}")
    print(f"Failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
