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

    def test_private_helper_extension_requires_exact_approval(self):
        original = ORIGINAL + "    def _cache(self, size, device=None):\n        return size\n"
        edit = proposal("def _cache(self, size, device=None):",
                        "def _cache(self, size, device=None, dtype=None):")
        with self.assertRaisesRegex(StageError, "changed existing method interface"):
            apply_repair(original, edit, BLUEPRINT)
        repaired = apply_repair(original, edit, BLUEPRINT,
                                allow_private_helper_extensions=["Demo._cache"])
        self.assertIn("device=None, dtype=None", repaired)
        with self.assertRaises(StageError):
            apply_repair(original, edit, BLUEPRINT,
                         allow_private_helper_extensions=["Demo._other"])

    def test_private_approval_does_not_allow_required_or_renamed_parameters(self):
        original = ORIGINAL + "    def _cache(self, size, device=None):\n        return size\n"
        for new in ("def _cache(self, size, dtype, device=None):",
                    "def _cache(self, shape, device=None, dtype=None):",
                    "def _cache(self, size, device=None, *, dtype):",
                    "def _other(self, size, device=None, dtype=None):"):
            with self.subTest(new=new), self.assertRaises(StageError):
                apply_repair(original, proposal("def _cache(self, size, device=None):", new),
                             BLUEPRINT, allow_private_helper_extensions=["Demo._cache"])
        varargs = ORIGINAL + "    def _cache(self, *args):\n        return args\n"
        with self.assertRaises(StageError):
            apply_repair(varargs, proposal("def _cache(self, *args):", "def _cache(self, dtype=None, *args):"),
                         BLUEPRINT, allow_private_helper_extensions=["Demo._cache"])

    def test_public_and_dunder_approvals_rejected(self):
        for method in ("forward", "__init__", "__any", "wrong.name"):
            with self.subTest(method=method), self.assertRaises(StageError):
                apply_repair(ORIGINAL, proposal(), BLUEPRINT,
                             allow_private_helper_extensions=["Demo." + method])
        with self.assertRaises(StageError):
            apply_repair(ORIGINAL, proposal("def forward(self, x):", "def forward(self, x, dtype=None):"),
                         BLUEPRINT, allow_private_helper_extensions=["Demo._cache"])

    def test_unused_helper_approval_rejected(self):
        with self.assertRaisesRegex(StageError, "unused private helper approval"):
            apply_repair(ORIGINAL, proposal(), BLUEPRINT,
                         allow_private_helper_extensions=["Demo._cache"])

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

    def make_failed_private_attempt(self, path):
        validation = self.make_run(path)
        original = ORIGINAL + "    def _cache(self, size, device=None):\n        return size\n"
        (path / "implementation.py.txt").write_bytes(original.encode())
        validation.write_text(json.dumps({**REPORT,
            "candidate_sha256": hashlib.sha256(original.encode()).hexdigest()}))
        edit = proposal("def _cache(self, size, device=None):",
                        "def _cache(self, size, device=None, dtype=None):")
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(edit)))])
        with self.assertRaisesRegex(StageError, "changed existing method interface"):
            run_repair(path, validation, "repair-01", lambda: client, "mock")
        client.chat.completions.create.assert_called_once()
        return validation, original

    def test_reuse_saved_response_without_model_calls(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            validation, original = self.make_failed_private_attempt(path)
            previous = path / "repair-01"
            previous_report = (previous / "repair-report.json").read_bytes()
            no_client = Mock(side_effect=AssertionError("must not request provider"))
            target = run_repair(path, validation, "repair-02", no_client, None,
                                reuse_attempt="repair-01",
                                allow_private_helper_extensions=["Demo._cache"])
            no_client.assert_not_called()
            self.assertEqual((previous / "repair-report.json").read_bytes(), previous_report)
            self.assertEqual((path / "implementation.py.txt").read_bytes(), original.encode())
            self.assertEqual((target / "repair-response.txt").read_bytes(),
                             (previous / "repair-response.txt").read_bytes())
            result = json.loads((target / "repair-report.json").read_text())
            self.assertEqual(result["model"], "mock")
            self.assertEqual(result["status"], "repaired_unverified")
            self.assertEqual(result["proposal_origin"], "saved_attempt")
            self.assertEqual(result["reused_attempt"], "repair-01")
            self.assertEqual(result["allowed_private_helper_extensions"], ["Demo._cache"])
            self.assertFalse(result["executed"])
            self.assertFalse(result["mathematically_verified"])

    def test_reuse_rejects_changed_evidence(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            validation, _ = self.make_failed_private_attempt(path)
            report = json.loads(validation.read_text())
            report["checks"][1]["detail"] = "changed"
            validation.write_text(json.dumps(report))
            with self.assertRaisesRegex(StageError, "does not match"):
                run_repair(path, validation, "repair-02", None, None,
                           reuse_attempt="repair-01",
                           allow_private_helper_extensions=["Demo._cache"])
            self.assertFalse((path / "repair-02").exists())

    def test_reuse_rejects_changed_response_when_digest_recorded(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            validation, _ = self.make_failed_private_attempt(path)
            response = path / "repair-01" / "repair-response.txt"
            response.write_text(response.read_text() + " ")
            with self.assertRaisesRegex(StageError, "saved proposal digest mismatch"):
                run_repair(path, validation, "repair-02", None, None,
                           reuse_attempt="repair-01",
                           allow_private_helper_extensions=["Demo._cache"])

    def test_approval_cannot_be_used_on_unreviewed_provider_response(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            validation = self.make_run(path)
            no_client = Mock()
            with self.assertRaisesRegex(StageError, "requires replay"):
                run_repair(path, validation, "repair-01", no_client, "mock",
                           allow_private_helper_extensions=["Demo._cache"])
            no_client.assert_not_called()


if __name__ == "__main__":
    unittest.main()

