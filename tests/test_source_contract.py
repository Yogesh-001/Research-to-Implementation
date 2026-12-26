"""Offline, synthetic fixtures: exercise the source gate, not a live paper benchmark."""

import copy
import unittest

from pipeline.contracts import StageError
from pipeline.source_contract import (
    MAX_TEXT_CHARS, format_pages, paper_content, quote_exists, validate_grounded_specs,
    validate_review, bind_research_contract, source_index, parse_image_pages, SEGMENT_CHARS,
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
ANCHORED_SPECS = copy.deepcopy(SPECS)
for fact, source_id in zip(ANCHORED_SPECS["facts"], ("P002-S001", "P001-S001")):
    del fact["source"]
    fact["source_ids"] = [source_id]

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


class SourceIDTests(unittest.TestCase):
    def test_exact_local_excerpts_resolved_without_model_quoting(self):
        grounded = validate_grounded_specs(ANCHORED_SPECS, PAGES, require_source_ids=True)
        self.assertEqual(grounded["facts"][0]["source"], {"page": 2, "quote": PAGES[1]})
        self.assertNotIn("source", ANCHORED_SPECS["facts"][0])
        self.assertEqual(validate_grounded_specs(grounded, PAGES, require_source_ids=True), grounded)

    def test_unknown_id_rejected(self):
        bad = copy.deepcopy(ANCHORED_SPECS)
        bad["facts"][0]["source_ids"] = ["P999-S001"]
        with self.assertRaises(StageError):
            validate_grounded_specs(bad, PAGES, require_source_ids=True)

    def test_legacy_quote_does_not_bypass_new_contract(self):
        with self.assertRaises(StageError):
            validate_grounded_specs(SPECS, PAGES, require_source_ids=True)

    def test_fabricated_evidence_cannot_override_local_index(self):
        bad = copy.deepcopy(ANCHORED_SPECS)
        bad["facts"][0]["source"] = {"page": 2, "quote": "Use ceil rather than floor."}
        with self.assertRaises(StageError):
            validate_grounded_specs(bad, PAGES, require_source_ids=True)

    def test_multiple_source_anchors_resolve(self):
        specs = copy.deepcopy(ANCHORED_SPECS)
        specs["facts"][0]["source_ids"] = ["P002-S001", "P001-S001"]
        grounded = validate_grounded_specs(specs, PAGES, require_source_ids=True)
        self.assertEqual(grounded["facts"][0]["sources"], [
            {"page": 2, "quote": PAGES[1]}, {"page": 1, "quote": PAGES[0]}
        ])

    def test_duplicate_source_anchor_rejected(self):
        bad = copy.deepcopy(ANCHORED_SPECS)
        bad["facts"][0]["source_ids"] *= 2
        with self.assertRaises(StageError):
            validate_grounded_specs(bad, PAGES, require_source_ids=True)

    def test_segments_preserve_verbatim_text_and_symbols(self):
        page = ("Equation: hₜ = A hₜ₋₁ + Bxₜ.\n" * 50) + "Final statement."
        index = source_index([page])
        self.assertGreater(len(index), 1)
        self.assertEqual("".join(v["quote"] for v in index.values()), page)
        self.assertTrue(all(len(v["quote"]) <= SEGMENT_CHARS for v in index.values()))

    def test_contradicted_fact_requires_real_source_ids(self):
        bad = copy.deepcopy(REVIEW)
        bad["fact_checks"][0].update(status="contradicted", source_ids=["P002-S001"])
        result = validate_review(bad, ANCHORED_SPECS, PAGES, require_source_ids=True)
        self.assertEqual(result["status"], "revision_required")
        self.assertEqual(result["fact_checks"][0]["source"]["quote"], PAGES[1])

    def test_review_invalid_anchor_rejected(self):
        bad = copy.deepcopy(REVIEW)
        bad["fact_checks"][0].update(status="contradicted", source_ids=["P999-S001"])
        with self.assertRaises(StageError):
            validate_review(bad, ANCHORED_SPECS, PAGES, require_source_ids=True)

    def test_text_only_payload_has_no_image(self):
        contents = paper_content(PAGES, [], [])
        self.assertEqual(len(contents), 1)
        self.assertIn("P002-S001", contents[0]["text"])

    def test_selected_page_image_correctly_labelled(self):
        contents = paper_content(PAGES, ["dummy"], [2])
        self.assertIn("PDF Page 2", contents[1]["text"])
        self.assertNotIn("Rendered PDF Page 1", contents[1]["text"])

    def test_image_budget_and_invalid_list(self):
        self.assertEqual(parse_image_pages(""), [])
        self.assertEqual(parse_image_pages("3, 7"), [3, 7])
        for value in ("1,1", "0", "abc", "1,2,3,4"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_image_pages(value)
        with self.assertRaises(StageError):
            paper_content(PAGES, ["dummy"], [3])

    def test_reviewer_single_quoted_id_is_normalized(self):
        report = copy.deepcopy(REVIEW)
        report["fact_checks"][0].update(status="contradicted", source_ids="P002-S001")
        result = validate_review(report, ANCHORED_SPECS, PAGES, require_source_ids=True)
        self.assertEqual(result["status"], "revision_required")
        self.assertEqual(result["fact_checks"][0]["source_ids"], ["P002-S001"])

    def test_reviewer_comma_separated_ids_are_normalized(self):
        report = copy.deepcopy(REVIEW)
        report["fact_checks"][0].update(status="contradicted", source_ids="P002-S001, P001-S001")
        result = validate_review(report, ANCHORED_SPECS, PAGES, require_source_ids=True)
        self.assertEqual(len(result["fact_checks"][0]["sources"]), 2)

    def test_reviewer_can_cite_more_than_three_valid_segments(self):
        pages = PAGES + ["A relevant further explanation."] * 3
        report = copy.deepcopy(REVIEW)
        report["fact_checks"][0].update(status="contradicted", source_ids=[
            "P002-S001", "P003-S001", "P004-S001", "P005-S001",
        ])
        result = validate_review(report, ANCHORED_SPECS, pages, require_source_ids=True)
        self.assertEqual(result["status"], "revision_required")
        self.assertEqual(len(result["fact_checks"][0]["sources"]), 4)

    def test_invalid_reviewer_list_identifies_fact(self):
        report = copy.deepcopy(REVIEW)
        report["fact_checks"][0]["source_ids"] = {"unexpected": "shape"}
        with self.assertRaisesRegex(StageError, "F1: invalid source ID list"):
            validate_review(report, ANCHORED_SPECS, PAGES, require_source_ids=True)

    def test_contradiction_cannot_use_empty_anchors(self):
        report = copy.deepcopy(REVIEW)
        report["fact_checks"][0].update(status="contradicted", source_ids="")
        with self.assertRaises(StageError):
            validate_review(report, ANCHORED_SPECS, PAGES, require_source_ids=True)
