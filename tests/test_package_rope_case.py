import difflib
import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.package_rope_case import APPROVAL, collect
from benchmarks.package_rmsnorm_case import digest


class PackageRoPECaseTests(unittest.TestCase):
    def fixture(self, root):
        original, repaired = b"class Demo:\r\n    x = 0\r\n", b"class Demo:\n    x = 1\n"
        raw = b'{"edits": []}'
        before, after = digest(original), digest(repaired)
        paper = root / "paper.pdf"
        paper.write_bytes(b"fixture paper")
        paper_hash = digest(paper.read_bytes())
        prior, repair = root / "repair-01", root / "repair-02"
        prior.mkdir()
        repair.mkdir()
        (root / "implementation.py.txt").write_bytes(original)
        (repair / "implementation.py.txt").write_bytes(repaired)
        env = {"execution": "manual_trusted_local_not_isolated", "torch_version": "test"}
        expected = {"paper": {"url": "https://arxiv.org/abs/2104.09864v1"}, "environment": env,
                    "original": {"candidate_sha256": before, "profile": "rope-core", "passed": 0, "total": 1},
                    "repaired": {"candidate_sha256": after, "profile": "rope-core", "passed": 1, "total": 1},
                    "checks": [{"name": "math", "before": False, "after": True}]}
        for phase, path, key in ((False, root, "original"), (True, repair, "repaired")):
            report = {**expected[key], **env, "candidate": "implementation.py.txt",
                      "checks": [{"name": "math", "passed": phase}],
                      "status": "targeted_checks_passed" if phase else "targeted_checks_failed"}
            (path / "rope-validation.json").write_text(json.dumps(report))
        (root / "report.json").write_text(json.dumps({"status": "generated_unverified",
            "specification_review": "model_review_accepted", "source_sha256": paper_hash}))
        for directory in (prior, repair):
            (directory / "validation-evidence.json").write_bytes((root / "rope-validation.json").read_bytes())
            (directory / "repair-response.txt").write_bytes(raw)
        common = {"original_candidate_sha256": before, "source_pdf_sha256": paper_hash, "model": "mock"}
        (prior / "repair-report.json").write_text(json.dumps({**common, "status": "repair_failed",
            "error": f"Candidate Repair: repair changed existing method interface: {APPROVAL}"}))
        (repair / "repair-report.json").write_text(json.dumps({**common, "status": "repaired_unverified",
            "executed": False, "mathematically_verified": False, "repaired_candidate_sha256": after,
            "original_checks": {"passed": 0, "total": 1}, "failed_checks": ["math"],
            "proposal_origin": "saved_attempt", "reused_attempt": "repair-01",
            "allowed_private_helper_extensions": [APPROVAL], "proposal_sha256": digest(raw)}))
        diff = "".join(difflib.unified_diff(original.decode().replace("\r\n", "\n").splitlines(keepends=True),
                         repaired.decode().splitlines(keepends=True), fromfile="original", tofile="proposed_repair"))
        (repair / "repair.diff").write_text(diff)
        (root / ".env").write_text("NOT_COPIED=1")
        return paper, expected, original, repaired

    def test_exact_bytes_and_whitelisted_artifacts(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            paper, expected, original, repaired = self.fixture(root)
            files = collect(root, "repair-02", paper, expected)
            self.assertEqual(files["before/implementation.py.txt"], original)
            self.assertEqual(files["after/implementation.py.txt"], repaired)
            self.assertEqual(len(files), 9)
            self.assertNotIn(".env", files)
            self.assertNotIn("paper.pdf", files)
            self.assertNotIn("repair-response.txt", files)
            manifest = json.loads(files["manifest.json"])
            self.assertEqual(manifest["paper"]["pdf_sha256"], digest(paper.read_bytes()))
            for name, sha in manifest["files_sha256"].items():
                self.assertEqual(sha, digest(files[name]))

    def test_tampered_candidate_and_paper_rejected(self):
        for name, message in (("repair-02/implementation.py.txt", "candidate hash mismatch"),
                              ("paper.pdf", "Source paper digest mismatch")):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                paper, expected, _, _ = self.fixture(root)
                (root / name).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, message):
                    collect(root, "repair-02", paper, expected)

    def test_changed_diff_replay_or_evidence_rejected(self):
        for name, message in (("repair-02/repair.diff", "Saved diff"),
                              ("repair-01/repair-response.txt", "Saved proposal digest"),
                              ("repair-01/validation-evidence.json", "Saved validation evidence")):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                paper, expected, _, _ = self.fixture(root)
                (root / name).write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, message):
                    collect(root, "repair-02", paper, expected)

    def test_incorrect_verdicts_or_approval_rejected(self):
        for name, key, value, message in (
            ("rope-validation.json", "checks", [{"name":"math","passed":True}], "Benchmark verdicts"),
            ("repair-02/repair-report.json", "allowed_private_helper_extensions", [], "explicitly approved")):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                paper, expected, _, _ = self.fixture(root)
                target = root / name
                data = json.loads(target.read_text())
                data[key] = value
                target.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, message):
                    collect(root, "repair-02", paper, expected)


if __name__ == "__main__":
    unittest.main()
