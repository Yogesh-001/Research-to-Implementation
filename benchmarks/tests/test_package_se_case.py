"""Evidence packaging uses saved artifacts and never executes candidates."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.package_se_case import SUMMARY, collect
from benchmarks.package_rmsnorm_case import digest, read_json


class SEPackagingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.expected = read_json(SUMMARY.read_bytes())
        self.paper = self.root / "paper.pdf"
        self.paper.write_bytes(b"fixture paper")
        self.code = b"class Demo: pass\n"
        (self.root / "implementation.py.txt").write_bytes(self.code)
        self.expected["paper"]["pdf_sha256"] = digest(self.paper.read_bytes())
        self.expected["candidate"]["candidate_sha256"] = digest(self.code)
        self.generation = {**self.expected["generation"], "source_sha256": digest(self.paper.read_bytes()),
                           "private_path": "do-not-copy"}
        self.validation = {
            "candidate": "implementation.py.txt",
            **{k: self.expected["candidate"][k] for k in ("candidate_sha256", "profile", "passed", "total")},
            **self.expected["environment"], "status": "targeted_checks_passed",
            "adapter": self.expected["adapter"],
            "checks": [{"name": c["name"], "passed": c["initial"], "detail": c["detail"]}
                       for c in self.expected["checks"]],
        }
        self.write()
        (self.root / ".env").write_text("private-key=not-for-publication")
        (self.root / "review-response-1-1.txt").write_text("raw response")

    def write(self):
        (self.root / "report.json").write_text(json.dumps(self.generation))
        (self.root / "se-validation.json").write_text(json.dumps(self.validation))

    def package(self):
        return collect(self.root, self.paper, self.expected)

    def test_only_selected_files_are_copied_with_hashes(self):
        files = self.package()
        self.assertEqual(set(files), {"implementation.py.txt", "se-validation.json",
                                    "run-summary.json", "manifest.json", "README.md"})
        self.assertEqual(files["implementation.py.txt"], self.code)
        summary = read_json(files["run-summary.json"])
        self.assertNotIn("private_path", summary)
        manifest = read_json(files["manifest.json"])
        for name, sha in manifest["files_sha256"].items():
            self.assertEqual(digest(files[name]), sha)

    def test_modified_candidate_rejected(self):
        (self.root / "implementation.py.txt").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "Candidate hash"):
            self.package()

    def test_wrong_paper_rejected(self):
        self.paper.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "Source PDF hash"):
            self.package()

    def test_forged_pass_count_rejected(self):
        self.validation["passed"] = 6
        self.write()
        with self.assertRaisesRegex(ValueError, "Pass count"):
            self.package()

    def test_changed_numerical_result_rejected(self):
        self.validation["checks"] = copy.deepcopy(self.validation["checks"])
        self.validation["checks"][1]["detail"]["max_absolute_error"] = 1.0
        self.write()
        with self.assertRaisesRegex(ValueError, "numerical details"):
            self.package()

    def test_wrong_model_rejected(self):
        self.generation["model"] = "other"
        self.write()
        with self.assertRaisesRegex(ValueError, "Generation report mismatch: model"):
            self.package()

    def test_wrong_adapter_rejected(self):
        self.validation["adapter"] = {**self.validation["adapter"], "w1": "other"}
        self.write()
        with self.assertRaisesRegex(ValueError, "adapter mismatch"):
            self.package()
