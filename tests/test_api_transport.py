"""Offline tests for provider error handling; no credentials or network."""
import io
import os
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pipeline.api_transport import api_policy, request_chat_completion


class HTTPError(Exception):
    def __init__(self, status, retry_after=None):
        super().__init__("sensitive raw message")
        self.status_code = status
        self.response = SimpleNamespace(headers={} if retry_after is None else {"Retry-After": retry_after})


class APITimeoutError(Exception):
    pass


class TransportTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "LLM_REQUEST_TIMEOUT_SECONDS": "180", "LLM_TRANSIENT_RETRIES": "1",
            "LLM_RETRY_DELAY_SECONDS": "5"
        })
        env.start()
        self.addCleanup(env.stop)
        self.client = Mock()
        self.create = self.client.chat.completions.create
        self.logs = io.StringIO()
        log = redirect_stderr(self.logs)
        log.__enter__()
        self.addCleanup(log.__exit__, None, None, None)
        sleep = patch("pipeline.api_transport.time.sleep")
        self.sleep = sleep.start()
        self.addCleanup(sleep.stop)

    def request(self):
        return request_chat_completion(self.client, "Test", model="test", messages=[])

    def test_normal_response_has_explicit_timeout(self):
        self.create.return_value = "ok"
        self.assertEqual(self.request(), "ok")
        self.create.assert_called_once_with(timeout=180, model="test", messages=[])
        self.sleep.assert_not_called()

    def test_transient_503_retries_once(self):
        self.create.side_effect = [HTTPError(503), "ok"]
        self.assertEqual(self.request(), "ok")
        self.assertEqual(self.create.call_count, 2)
        self.sleep.assert_called_once_with(5)
        self.assertIn("HTTP 503", self.logs.getvalue())
        self.assertNotIn("sensitive", self.logs.getvalue())

    def test_exhausted_503_propagates(self):
        self.create.side_effect = HTTPError(503)
        with self.assertRaises(HTTPError):
            self.request()
        self.assertEqual(self.create.call_count, 2)
        self.sleep.assert_called_once()

    def test_429_does_not_retry(self):
        self.create.side_effect = HTTPError(429, "1")
        with self.assertRaises(HTTPError):
            self.request()
        self.create.assert_called_once()
        self.sleep.assert_not_called()

    def test_timeout_does_not_resend_uncertain_request(self):
        self.create.side_effect = APITimeoutError("secret payload")
        with self.assertRaises(APITimeoutError):
            self.request()
        self.create.assert_called_once()
        self.sleep.assert_not_called()
        self.assertNotIn("secret payload", self.logs.getvalue())

    def test_nontransient_errors_not_retried(self):
        for status in (400, 401, 403, 404):
            with self.subTest(status=status):
                self.create.reset_mock()
                self.create.side_effect = HTTPError(status)
                with self.assertRaises(HTTPError):
                    self.request()
                self.create.assert_called_once()
        self.sleep.assert_not_called()

    def test_short_retry_after_respected(self):
        self.create.side_effect = [HTTPError(503, "12"), "ok"]
        self.assertEqual(self.request(), "ok")
        self.sleep.assert_called_once_with(12)

    def test_long_or_invalid_retry_after_stops(self):
        for value in ("60", "tomorrow", "nan", "-2"):
            with self.subTest(value=value):
                self.create.reset_mock()
                self.create.side_effect = HTTPError(503, value)
                with self.assertRaises(HTTPError):
                    self.request()
                self.create.assert_called_once()
        self.sleep.assert_not_called()

    def test_zero_retries(self):
        with patch.dict(os.environ, {"LLM_TRANSIENT_RETRIES": "0"}):
            self.create.side_effect = HTTPError(503)
            with self.assertRaises(HTTPError):
                self.request()
        self.create.assert_called_once()

    def test_rejects_out_of_range_policy(self):
        for key, value in (("LLM_REQUEST_TIMEOUT_SECONDS", "nan"),
                           ("LLM_TRANSIENT_RETRIES", "100"),
                           ("LLM_RETRY_DELAY_SECONDS", "-1")):
            with patch.dict(os.environ, {key: value}), self.assertRaises(ValueError):
                api_policy()
