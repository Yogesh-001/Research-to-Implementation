"""Release evidence checks use synthetic data, never execute generated code."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from scripts import package_host_case as collector, package_skill
import test_host_workflow


class HostCasePackagingTests(unittest.TestCase):
    def test_collect_and_reject_mismatched_evidence(self):
        fixture = test_host_workflow.HostWorkflowTests()
        fixture.setUp()
        try:
            fixture.generate()
            candidate = fixture.root / "candidate.py"
            candidate.write_bytes((fixture.run / "implementation.py.txt").read_bytes())
            report = fixture.root / "report.json"
            data = {"candidate": candidate.name, "candidate_sha256": collector.sha(candidate.read_bytes()),
                    "profile": "se-core", "adapter": collector.ADAPTER,
                    "execution": "manual_trusted_local_not_isolated", "status": "targeted_checks_passed",
                    "passed": 7, "total": 7, "torch_version": "test-fixture",
                    "checks": [{"name": n, "passed": True, "detail": "fixture"} for n in sorted(collector.CHECKS)]}
            report.write_text(json.dumps(data))
            paper = fixture.root / "paper.pdf"
            reference = fixture.root / "examples/senet"
            reference.mkdir(parents=True)
            (reference / "manifest.json").write_text(json.dumps({"paper": {"pdf_sha256": collector.sha(paper.read_bytes())}}))
            destination = fixture.root / "evidence.zip"
            with patch.object(collector, "ROOT", fixture.root):
                collector.collect(fixture.run, paper, candidate, report, destination)
                with ZipFile(destination) as archive:
                    self.assertEqual(set(archive.namelist()), {"README.md", "manifest.json", "implementation.py.txt", "validation.json"})
                    self.assertEqual(archive.read("implementation.py.txt"), candidate.read_bytes())
                    manifest = json.loads(archive.read("manifest.json"))
                    self.assertEqual(manifest["workflow"]["grounded_facts"], 2)
                    for name, expected in manifest["files_sha256"].items():
                        self.assertEqual(collector.sha(archive.read(name)), expected)
                data["candidate_sha256"] = "bad"
                report.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    collector.collect(fixture.run, paper, candidate, report, fixture.root / "bad.zip")
                self.assertFalse((fixture.root / "bad.zip").exists())
        finally:
            fixture.doCleanups()

    def test_release_requires_host_evidence(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(package_skill, "ROOT", Path(tmp)):
            with self.assertRaisesRegex(ValueError, "Host-native evidence"):
                package_skill.package(Path(tmp) / "release.zip", require_host_evidence=True)
