"""Offline, synthetic fixtures: exercise the source gate, not a live paper benchmark."""

import copy
import unittest

from pipeline.contracts import StageError
from pipeline.source_contract import (
    MAX_TEXT_CHARS, format_pages, paper_content, quote_exists, validate_grounded_specs,
    validate_review, bind_research_contract,
)
from test_contracts import BLUEPRINT

PAGES = [
    "Synthetic benchmark document. The primary component is a partial normalization module.",
    "The subset contains the first floor(p * n) features.\nThe remaining features are scaled using the subset statistic.",
]
SPECS = {
    "model_name": "Demo", "summary": "Synthetic fixture only",
    "facts": [
        {"id": "F1", "kind": "math", "statement": "k = floor(p * n)",
         "source": {"page": 2, "quote": "The subset contains the first floor(p * n) features."}},
        {"id": "F2", "kind": "architecture", "statement": "partial normalization module",
         "source": {"page": 1, "quote": "The primary component is a partial normalization module."}},
    ],
    "mathematical_formulations": [{"fact_id": "F1", "description": "Subset cardinality", "math_notation": "k = floor(p * n)"}],
    "architectural_components": [{"fact_id": "F2", "name": "Demo", "description": "Partial normalization"}],
    "assumptions": ["A numerical stability epsilon is a numerical design choice."],
}
REVIEW = {"fact_checks": [
    {"id": "F1", "status": "supported", "reason": "The source defines floor."},
    {"id": "F2", "status": "supported", "reason": "The component is named in the source."},
], "issues": []}
GROUNDED_BLUEPRINT = {**BLUEPRINT, "fact_coverage": {
    "F1": {"classes": ["Demo"], "implementation": "Select the floor-based subset."},
    "F2": {"classes": ["Demo"], "implementation": "Apply partial normalization."},
}}


class SourceContractTests(unittest.TestCase):
    def test_full_text_not_10000_character_truncation(self):
        pages = ["x" * 12000, "Important late equation."]
        self.assertIn("Important late equation.", format_pages(pages))
        self.assertIn("PDF Page 2", format_pages(pages))
        self.assertIn("Important late equation.", paper_content(pages)[0]["text"])

    def test_oversize_document_fails_explicitly(self):
        with self.assertRaises(StageError):
            format_pages(["x" * MAX_TEXT_CHARS])

    def test_empty_text_requires_ocr(self):
        with self.assertRaises(StageError):
            format_pages([" ", ""])

    def test_quote_whitespace_normalization(self):
        self.assertTrue(quote_exists({"page": 2, "quote": "features. The remaining features"}, PAGES))

    def test_quote_wrong_page_rejected(self):
        bad = copy.deepcopy(SPECS)
        bad["facts"][0]["source"]["page"] = 1
        with self.assertRaises(StageError):
            validate_grounded_specs(bad, PAGES)

    def test_fabricated_quote_rejected(self):
        bad = copy.deepcopy(SPECS)
        bad["facts"][0]["source"]["quote"] = "The subset contains the first ceil(p * n) features."
        with self.assertRaises(StageError):
            validate_grounded_specs(bad, PAGES)

    def test_missing_equation_fact_rejected(self):
        bad = copy.deepcopy(SPECS)
        bad["mathematical_formulations"][0]["fact_id"] = "F2"
        with self.assertRaises(StageError):
            validate_grounded_specs(bad, PAGES)

    def test_duplicate_fact_rejected(self):
        bad = copy.deepcopy(SPECS)
        bad["facts"].append(bad["facts"][0])
        with self.assertRaises(StageError):
            validate_grounded_specs(bad, PAGES)

    def test_valid_facts_and_review(self):
        self.assertEqual(validate_grounded_specs(SPECS, PAGES), SPECS)
        result = validate_review(REVIEW, SPECS, PAGES)
        self.assertEqual(result["status"], "model_review_accepted")
        self.assertFalse(result["external_verification"])

    def test_review_cannot_skip_a_fact(self):
        with self.assertRaises(StageError):
            validate_review({"fact_checks": REVIEW["fact_checks"][:1], "issues": []}, SPECS, PAGES)

    def test_contradiction_with_matching_quote_blocks(self):
        bad = copy.deepcopy(REVIEW)
        bad["fact_checks"][0].update(status="contradicted", source=SPECS["facts"][0]["source"])
        self.assertEqual(validate_review(bad, SPECS, PAGES)["status"], "revision_required")

    def test_contradiction_with_fake_quote_rejected(self):
        bad = copy.deepcopy(REVIEW)
        bad["fact_checks"][0].update(status="contradicted", source={"page": 2, "quote": "Made up counterevidence"})
        with self.assertRaises(StageError):
            validate_review(bad, SPECS, PAGES)

    def test_coverage_issue_blocks_even_when_facts_supported(self):
        bad = {**REVIEW, "issues": [{"description": "Missing denominator convention", "source": None}]}
        self.assertEqual(validate_review(bad, SPECS, PAGES)["status"], "revision_required")

    def test_untrusted_self_declared_verdict_cannot_override(self):
        bad = {**REVIEW, "status": "model_review_accepted", "issues": [{"description": "Omitted requirement"}]}
        self.assertEqual(validate_review(bad, SPECS, PAGES)["status"], "revision_required")

    def test_blueprint_preserves_exact_source_contract(self):
        bound = bind_research_contract(copy.deepcopy(GROUNDED_BLUEPRINT), SPECS)
        self.assertEqual(bound["research_contract"]["facts"], SPECS["facts"])
        bound["research_contract"]["facts"][0]["statement"] = "changed"
        self.assertNotEqual(bound["research_contract"]["facts"], SPECS["facts"])

    def test_blueprint_missing_coverage_rejected(self):
        bad = copy.deepcopy(GROUNDED_BLUEPRINT)
        del bad["fact_coverage"]["F1"]
        with self.assertRaises(StageError):
            bind_research_contract(bad, SPECS)
