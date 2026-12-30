"""Offline host-native regression suite: no model SDK, network or candidate execution."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import pymupdf

from pipeline.contracts import StageError
from pipeline.host_workflow import advance, digest, ingest, load_state, repair


class HostWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = self.root / "run"
        pdf = self.root / "paper.pdf"
        with pymupdf.open() as doc:
            page = doc.new_page()
            page.insert_text((50, 50), "Weighted average layer. Let y = sum(w*x)/sum(w).\n"
                             "Use one torch module taking values and positive weights.")
            doc.save(pdf)
        ingest(pdf, self.run, [1])
        self.specs = {
            "model_name": "Weighted average", "summary": "Weighted pooling",
            "facts": [
                {"id":"F1","kind":"math","statement":"y = sum(w*x)/sum(w)","source_ids":["P001-S001"]},
                {"id":"F2","kind":"architecture","statement":"One module takes values and positive weights.","source_ids":["P001-S001"]}],
            "mathematical_formulations":[{"fact_id":"F1","description":"Weighted mean","math_notation":"y = sum(w*x)/sum(w)"}],
            "architectural_components":[{"fact_id":"F2","name":"WeightedMean","description":"One module"}],
            "assumptions":["Reduce the last axis. Positive weights."],
        }
        self.review = {"fact_checks":[{"id": f["id"], "status":"supported",
                         "reason":"Stated in paper.", "source_ids":f["source_ids"]} for f in self.specs["facts"]],
                        "issues":[]}
        self.blueprint = {"model_name":"Weighted average","classes":[{"name":"WeightedMean",
                            "constructor_signature":"__init__(self)","forward_signature":"forward(self, x, w)",
                            "forward_logic":"Multiply and sum, then divide by sum of weights."}],
                          "fact_coverage":{f["id"]:{"classes":["WeightedMean"],"implementation": f["statement"]}
                                           for f in self.specs["facts"]}}
        self.code = "import torch\nclass WeightedMean(torch.nn.Module):\n    def forward(self, x, w):\n        return (x*w).sum(-1)/w.sum(-1)\n"

    def proposal(self, value):
        p = self.root / "proposal.txt"
        p.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")
        return p

    def submit(self, action, value):
        return advance(self.run, action, self.proposal(value))

    def generate(self):
        for action, value in (("specification",self.specs),("review",self.review),("blueprint",self.blueprint)):
            self.submit(action, value)
        return self.submit("candidate", self.code)

    def test_workflow_and_resume(self):
        self.assertTrue((self.run / "page-001.png").is_file())
        state = self.generate()
        self.assertEqual(state["stage"], "generated_unverified")
        self.assertEqual(state, load_state(self.run))
        self.assertFalse(state["runtime_executed"])
        self.assertFalse(state["mathematically_verified"])

    def test_invalid_anchor_does_not_advance(self):
        self.specs["facts"][0]["source_ids"] = ["P099-S999"]
        with self.assertRaises(StageError):
            self.submit("specification", self.specs)
        self.assertEqual(load_state(self.run)["stage"], "specification")

    def test_cannot_skip_review(self):
        with self.assertRaises(StageError):
            self.submit("blueprint", self.blueprint)

    def test_negative_review_and_revision(self):
        self.submit("specification", self.specs)
        bad = copy.deepcopy(self.review)
        bad["fact_checks"][0]["status"] = "insufficient_evidence"
        self.assertEqual(self.submit("review", bad)["stage"], "specification")
        self.submit("specification", self.specs)
        self.assertEqual(self.submit("review", self.review)["stage"], "blueprint")
        self.assertTrue((self.run / "review-1.json").is_file())

    def test_second_negative_review_blocks(self):
        bad = copy.deepcopy(self.review)
        bad["issues"] = [{"description":"Missing detail","source_ids":[]}]
        for _ in range(2):
            self.submit("specification", self.specs)
            state = self.submit("review", bad)
        self.assertEqual(state["stage"], "blocked_specification")
        self.assertFalse((self.run / "implementation.py.txt").exists())

    def test_checkpoint_detects_changes(self):
        self.submit("specification", self.specs)
        (self.run / "specs-1.json").write_text("{}")
        with self.assertRaises(StageError):
            load_state(self.run)

    def test_bad_blueprint_mapping_rejected(self):
        self.submit("specification", self.specs)
        self.submit("review", self.review)
        del self.blueprint["fact_coverage"]["F1"]
        with self.assertRaises(StageError):
            self.submit("blueprint", self.blueprint)

    def test_candidate_never_executed(self):
        marker = self.root / "executed"
        self.code = f"from pathlib import Path\nPath({str(marker)!r}).touch()\n" + self.code
        self.generate()
        self.assertFalse(marker.exists())

    def test_repair_requires_exact_evidence(self):
        self.generate()
        report = {"candidate":"implementation.py.txt","candidate_sha256":"wrong",
                  "execution":"manual_trusted_local_not_isolated","status":"targeted_checks_failed",
                  "passed":0,"total":1,"checks":[{"name":"fixture","passed":False,"detail":"Synthetic failed check"}]}
        validation = self.root / "validation.json"
        validation.write_text(json.dumps(report))
        proposal = self.proposal({"edits":[{"old":"w.sum(-1)","new":"w.sum(-1).clamp_min(1e-8)",
                                             "reason":"Synthetic fixture: protect zero denominator."}],
                                  "engineering_assumptions":["Clamp the denominator."]})
        with self.assertRaises(StageError):
            repair(self.run, proposal, validation, [])
        report["candidate_sha256"] = digest((self.run / "implementation.py.txt").read_bytes())
        validation.write_text(json.dumps(report))
        state = repair(self.run, proposal, validation, [])
        self.assertEqual(state["stage"], "repaired_unverified")
        self.assertFalse(state["mathematically_verified"])
        self.assertTrue((self.run / "repair-01.diff").exists())
        self.assertEqual((self.run / "implementation.py.txt").read_text(), self.code)
        with self.assertRaises(StageError):
            repair(self.run, proposal, validation, [])


if __name__ == "__main__":
    unittest.main()
