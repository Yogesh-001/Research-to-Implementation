import math
import unittest
from unittest.mock import patch

from benchmarks.rmsnorm_regression import VALUES, P, EPS, partial_rms_reference, assert_matches
from pipeline.contracts import StageError, json_object, require_specs, require_blueprint, require_code, request_error
from pipeline.agents.validation_critic import ValidationCriticAgent
from pipeline.sandbox import CodeSandbox

SPECS = {"model_name": "Demo", "summary": "Demo research module", "mathematical_formulations": [],
         "architectural_components": [{"name": "Demo", "description": "Scale tensor"}]}
BLUEPRINT = {"model_name": "Demo", "classes": [{"name": "Demo", "constructor_signature": "__init__(self)",
             "forward_signature": "forward(self, x)", "forward_logic": "return x"}]}
CODE = "class Demo:\n    def forward(self, x):\n        return x"


class StageContractTests(unittest.TestCase):
    def test_json_requires_object(self):
        for value in ("[]", "not json", "null", None):
            with self.subTest(value=value), self.assertRaises(StageError):
                json_object(value, "Research Analyst")

    def test_valid_specs(self):
        self.assertEqual(require_specs(SPECS), SPECS)

    def test_empty_specs_rejected(self):
        with self.assertRaises(StageError):
            require_specs({**SPECS, "architectural_components": []})

    def test_empty_blueprint_rejected(self):
        with self.assertRaises(StageError):
            require_blueprint({"model_name": "Demo", "classes": []})

    def test_duplicate_classes_rejected(self):
        with self.assertRaises(StageError):
            require_blueprint({**BLUEPRINT, "classes": BLUEPRINT["classes"] * 2})

    def test_missing_blueprint_class_rejected(self):
        with self.assertRaises(StageError):
            require_code("class Wrong:\n    pass", BLUEPRINT)

    def test_invalid_python_rejected(self):
        with self.assertRaises(StageError):
            require_code("class Demo:")

    def test_comment_only_generation_rejected(self):
        self.assertEqual(ValidationCriticAgent().validate_code("# Error generating code")["status"], "invalid")

    def test_zero_exit_not_proof_of_correctness(self):
        result = ValidationCriticAgent().validate_code("print(2 + 2 == 5)")
        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "invalid")

    def test_valid_candidate_not_verified(self):
        result = ValidationCriticAgent().validate_code(CODE, BLUEPRINT)
        self.assertEqual(result["status"], "generated_unverified")
        self.assertFalse(result["success"])
        self.assertIsNone(result["exit_code"])

    def test_candidate_never_executed(self):
        source = CODE + "\nraise RuntimeError('must never execute')"
        with patch("subprocess.run", side_effect=AssertionError("execution attempted")):
            self.assertEqual(ValidationCriticAgent().validate_code(source, BLUEPRINT)["status"], "generated_unverified")

    def test_subprocess_requires_explicit_trust(self):
        with patch("subprocess.run", side_effect=AssertionError("execution attempted")):
            with self.assertRaises(PermissionError):
                CodeSandbox().execute("print('not run')")

    def test_provider_errors_redact_raw_message(self):
        err = request_error("Research Analyst", RuntimeError("secret-key"))
        self.assertNotIn("secret-key", str(err))


class RMSNormRegressionTests(unittest.TestCase):
    def test_reference_fixture(self):
        k, expected = partial_rms_reference(VALUES, P)
        self.assertEqual(k, 4)
        assert_matches(k, expected)

    def test_ceil_rounding_defect_detected(self):
        # Reproduce the mathematical defect seen in the V1 generated module,
        # not a new end-to-end replay of the original model invocation.
        k = math.ceil(len(VALUES) * P)
        factor = math.sqrt(sum(x*x for x in VALUES[:k]) / k + EPS)
        wrong = tuple(x / factor for x in VALUES)
        self.assertEqual(k, 5)
        with self.assertRaises(AssertionError):
            assert_matches(k, wrong)
        self.assertGreater(max(abs(a-b) for a,b in zip(wrong, partial_rms_reference(VALUES,P)[1])), 97)

    def test_correct_count_but_wrong_values_rejected(self):
        with self.assertRaises(AssertionError):
            assert_matches(4, [0.] * len(VALUES))

    def test_nonfinite_values_rejected(self):
        with self.assertRaises(AssertionError):
            assert_matches(4, [float("nan")] * len(VALUES))


if __name__ == "__main__":
    unittest.main()
