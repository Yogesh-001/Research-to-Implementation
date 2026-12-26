import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from pipeline.contracts import StageError
from pipeline.repair_candidate import apply_repair, run_repair, validated_evidence

ORIGINAL = """class Demo:
    def __init__(self, eps=0.0):
        self.eps = eps
    def forward(self, x):
        return x
"""
BLUEPRINT = {"model_name": "Demo", "classes": [
    {"name": "Demo", "constructor_signature": "__init__(self, eps=0)",
     "forward_signature": "forward(self,x)", "forward_logic": "return x"}],
    "research_contract": {"facts": [{"id": "F1", "statement": "return x", "source_ids": ["P001-S001"]}],
                          "assumptions": []}}
DIGEST = hashlib.sha256(ORIGINAL.encode()).hexdigest()
CHECKS = [{"name": "math", "passed": True, "detail": "ok"},
          {"name": "stability", "passed": False, "detail": "nonfinite"}]
REPORT = {"candidate": "implementation.py.txt", "candidate_sha256": DIGEST,
          "execution": "manual_trusted_local_not_isolated", "status": "targeted_checks_failed",
          "checks": CHECKS, "passed": 1, "total": 2}


def proposal(old="eps=0.0", new="eps=1e-6"):
    return {"edits": [{"old": old, "new": new, "reason": "stabilize default"}],
            "engineering_assumptions": ["positive epsilon is an engineering choice"]}


class RepairTests(unittest.TestCase):
    def test_valid_report_and_edit(self):
        self.assertEqual(validated_evidence(REPORT, "implementation.py.txt", DIGEST), CHECKS)
        self.assertIn("eps=1e-6", apply_repair(ORIGINAL, proposal(), BLUEPRINT))

    def test_evidence_rejects_mismatch_and_bad_counts(self):
        for modified in ({**REPORT, "candidate_sha256": "wrong"},
                         {**REPORT, "passed": 2},
                         {**REPORT, "checks": [CHECKS[0], CHECKS[0]]},
                         {**REPORT, "status": "targeted_checks_passed"}):
            with self.subTest(modified=modified), self.assertRaises(StageError):
                validated_evidence(modified, "implementation.py.txt", DIGEST)

    def test_rejects_missing_ambiguous_and_invalid_edits(self):
        for edit in (proposal("not present", "other"), proposal("self", "other"),
                     proposal("return x", "return ("),
                     proposal("eps=0.0", "other=1e-6"),
                     proposal("class Demo", "class Removed")):
            with self.subTest(edit=edit), self.assertRaises(StageError):
                apply_repair(ORIGINAL, edit, BLUEPRINT)

    def test_reject_overlapping_edits(self):
        edit = proposal()
        edit["edits"].append({"old": "def __init__(self, eps=0.0):",
                              "new": "def __init__(self, eps=2.):", "reason": "overlap"})
        with self.assertRaises(StageError):
            apply_repair(ORIGINAL, edit, BLUEPRINT)

    def make_run(self, path):
        (path / "implementation.py.txt").write_bytes(ORIGINAL.encode())
        (path / "report.json").write_text(json.dumps({"status": "generated_unverified",
            "specification_review": "model_review_accepted"}))
        (path / "blueprint.json").write_text(json.dumps(BLUEPRINT))
        validation = path / "targeted-validation.json"
        validation.write_text(json.dumps(REPORT))
        return validation

    def test_one_request_preserves_original_and_never_executes(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            validation = self.make_run(path)
            client = Mock()
            # Valid syntax with a top-level raise proves compile-only behavior.
            # No call to exec/import/runpy can be correct here.
            edit = proposal("class Demo:", "raise RuntimeError('not executed')\nclass Demo:")
            client.chat.completions.create.return_value = SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(edit)))])
            target = run_repair(path, validation, "repair-01", lambda: client, "mock")
            client.chat.completions.create.assert_called_once()
            self.assertEqual((path / "implementation.py.txt").read_bytes(), ORIGINAL.encode())
            manifest = json.loads((target / "repair-report.json").read_text())
            self.assertEqual(manifest["status"], "repaired_unverified")
            self.assertFalse(manifest["executed"])
            self.assertFalse(manifest["mathematically_verified"])
            self.assertTrue((target / "repair.diff").is_file())
            with self.assertRaises(StageError):
                run_repair(path, validation, "repair-01", lambda: client, "mock")
            client.chat.completions.create.assert_called_once()

    def test_malformed_provider_response_preserved_no_retry(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            validation = self.make_run(path)
            client = Mock()
            client.chat.completions.create.return_value = SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="not JSON"))])
            with self.assertRaises(StageError):
                run_repair(path, validation, "repair-01", lambda: client, "mock")
            client.chat.completions.create.assert_called_once()
            target = path / "repair-01"
            self.assertFalse((target / "implementation.py.txt").exists())
            self.assertEqual((target / "repair-response.txt").read_text(), "not JSON")
            self.assertEqual(json.loads((target / "repair-report.json").read_text())["status"], "repair_failed")

    def test_provider_error_redacted(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            validation = self.make_run(path)
            client = Mock()
            client.chat.completions.create.side_effect = RuntimeError("secret-key")
            with self.assertRaises(StageError) as ctx:
                run_repair(path, validation, "repair-01", lambda: client, "mock")
            self.assertNotIn("secret-key", str(ctx.exception))
            client.chat.completions.create.assert_called_once()


if __name__ == "__main__":
    unittest.main()
