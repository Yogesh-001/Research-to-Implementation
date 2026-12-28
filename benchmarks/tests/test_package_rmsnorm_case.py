import difflib
import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.package_rmsnorm_case import collect, digest


class PackageCaseTests(unittest.TestCase):
    def create_run(self, root):
        original = b"class Demo:\r\n    eps = 0.0\r\n"
        repaired = b"class Demo:\n    eps = 1e-6\n"
        repair = root / "repair-02"
        repair.mkdir()
        (root / "implementation.py.txt").write_bytes(original)
        (repair / "implementation.py.txt").write_bytes(repaired)
        before, after = digest(original), digest(repaired)
        env = {"torch_version": "test", "execution": "manual_trusted_local_not_isolated", "model": "mock"}
        expected = {"paper": {"pdf_sha256": "test-paper"}, "environment": env,
                    "original": {"candidate_sha256": before, "profile": "extended", "passed": 0, "total": 1},
                    "repaired": {"candidate_sha256": after, "profile": "extended", "passed": 1, "total": 1},
                    "checks": [{"name": "finite", "before": False, "after": True}]}
        for phase, path, key in ((False, root, "original"), (True, repair, "repaired")):
            report = {**expected[key], "candidate": "implementation.py.txt",
                      "torch_version": env["torch_version"], "execution": env["execution"],
                      "checks": [{"name": "finite", "passed": phase}],
                      "status": "targeted_checks_passed" if phase else "targeted_checks_failed"}
            (path / "extended-validation.json").write_text(json.dumps(report))
        (repair / "repair-report.json").write_text(json.dumps({
            "status": "repaired_unverified", "original_candidate_sha256": before,
            "repaired_candidate_sha256": after, "source_pdf_sha256": "test-paper", "model": "mock"}))
        diff = "".join(difflib.unified_diff(original.decode().replace("\r\n", "\n").splitlines(keepends=True),
                         repaired.decode().splitlines(keepends=True), fromfile="original", tofile="proposed_repair"))
        (repair / "repair.diff").write_text(diff)
        (root / ".env").write_text("SECRET=not-copyable")
        return expected, original, repaired

    def test_exact_bytes_and_whitelist(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected, before, after = self.create_run(root)
            files = collect(root, "repair-02", expected)
            self.assertEqual(files["before/implementation.py.txt"], before)
            self.assertEqual(files["after/implementation.py.txt"], after)
            self.assertEqual(len(files), 8)
            self.assertNotIn(".env", files)

    def test_candidate_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected, _, _ = self.create_run(root)
            (root / "repair-02/implementation.py.txt").write_text("different")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                collect(root, "repair-02", expected)

    def test_diff_and_invalid_verdict_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected, _, _ = self.create_run(root)
            (root / "repair-02/repair.diff").write_text("wrong")
            with self.assertRaisesRegex(ValueError, "diff"):
                collect(root, "repair-02", expected)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected, _, _ = self.create_run(root)
            path = root / "extended-validation.json"
            data = json.loads(path.read_text())
            data["checks"][0]["passed"] = True
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "verdicts"):
                collect(root, "repair-02", expected)


if __name__ == "__main__":
    unittest.main()
