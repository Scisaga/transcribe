import json
import os
import unittest
from base64 import b64encode
from unittest.mock import AsyncMock, patch

os.environ.setdefault("PRELOAD_MODEL", "0")
os.environ.setdefault("MANAGE_BACKEND_PROCESS", "0")

from transcription_service import (
    InputTooLargeError,
    InputValidationError,
    decode_audio_base64,
    get_health_payload,
    guess_audio_suffix,
)


class TestTranscriptionHelpers(unittest.TestCase):
    def test_decode_audio_base64_success(self):
        payload = b64encode(b"demo-bytes").decode("ascii")
        self.assertEqual(decode_audio_base64(payload), b"demo-bytes")

    def test_decode_audio_base64_accepts_data_url(self):
        payload = "data:audio/wav;base64," + b64encode(b"wav").decode("ascii")
        self.assertEqual(decode_audio_base64(payload), b"wav")

    def test_decode_audio_base64_invalid(self):
        with self.assertRaises(InputValidationError):
            decode_audio_base64("%%%not-base64%%%")

    def test_decode_audio_base64_too_large(self):
        payload = b64encode(b"12345").decode("ascii")
        with self.assertRaises(InputTooLargeError):
            decode_audio_base64(payload, max_bytes=4)

    def test_guess_audio_suffix_prefers_filename_then_mime(self):
        self.assertEqual(guess_audio_suffix(filename="meeting.mp3"), ".mp3")
        self.assertEqual(guess_audio_suffix(mime_type="audio/wav"), ".wav")
        self.assertEqual(guess_audio_suffix(mime_type="video/mp4"), ".mp4")
        self.assertEqual(guess_audio_suffix(filename="bad.EXT!"), ".bin")


class TestMcpModule(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _without_volatile_health_fields(payload: dict) -> dict:
        normalized = dict(payload)
        normalized.pop("server_time", None)
        return normalized

    async def test_transcribe_audio_impl_success(self):
        from mcp_server import transcribe_audio_impl

        payload = b64encode(b"fake-audio").decode("ascii")
        with patch(
            "mcp_server.transcribe_input_bytes",
            new=AsyncMock(return_value={"text": "ok", "language": "Chinese"}),
        ) as mocked:
            result = await transcribe_audio_impl(
                audio_base64=payload,
                filename="clip.mp3",
                language="zh",
                prompt="术语表",
                response_format="verbose_json",
                timestamp_granularities=["sentence"],
            )

        self.assertEqual(result["text"], "ok")
        self.assertEqual(result["language"], "Chinese")
        mocked.assert_awaited_once()
        self.assertEqual(mocked.await_args.kwargs["suffix"], ".mp3")
        self.assertEqual(mocked.await_args.kwargs["response_format"], "verbose_json")
        self.assertEqual(mocked.await_args.kwargs["timestamp_granularities"], ["sentence"])

    async def test_transcribe_audio_impl_validation_error(self):
        from mcp_server import transcribe_audio_impl

        payload = b64encode(b"fake-audio").decode("ascii")
        with patch(
            "mcp_server.transcribe_input_bytes",
            new=AsyncMock(side_effect=InputValidationError("bad mode")),
        ):
            with self.assertRaisesRegex(RuntimeError, "invalid_request: bad mode"):
                await transcribe_audio_impl(
                    audio_base64=payload,
                    mime_type="audio/wav",
                    response_format="verbose_json",
                    timestamp_granularities=["word"],
                )

    async def test_transcribe_audio_impl_backend_error(self):
        from mcp_server import transcribe_audio_impl
        from transcription_service import BackendTranscriptionError

        payload = b64encode(b"fake-audio").decode("ascii")
        with patch(
            "mcp_server.transcribe_input_bytes",
            new=AsyncMock(side_effect=BackendTranscriptionError("boom")),
        ):
            with self.assertRaisesRegex(RuntimeError, "transcribe_failed: boom"):
                await transcribe_audio_impl(audio_base64=payload, mime_type="audio/wav")

    def test_health_resource_matches_service_health(self):
        from mcp_server import build_health_resource_content

        self.assertEqual(
            self._without_volatile_health_fields(json.loads(build_health_resource_content())),
            self._without_volatile_health_fields(get_health_payload()),
        )


class TestHttpApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient

        from app import app

        cls._client_cm = TestClient(app, base_url="http://localhost:12301", client=("127.0.0.1", 50000))
        cls.client = cls._client_cm.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._client_cm.__exit__(None, None, None)

    def test_fastapi_routes_and_mcp_mount(self):
        root_resp = self.client.get("/")
        self.assertEqual(root_resp.status_code, 200)
        self.assertIn("Scisaga Transcribe", root_resp.text)
        self.assertIn("Cohere Transcribe 2", root_resp.text)

        health_resp = self.client.get("/health")
        self.assertEqual(health_resp.status_code, 200)
        self.assertIn("model_loaded", health_resp.json())

        mcp_resp = self.client.get("/mcp", follow_redirects=False)
        self.assertIn(mcp_resp.status_code, (405, 406))

    def test_guides_and_schema(self):
        for path, term in [("/docs/api", "timestamp_granularities[]"), ("/docs/mcp", "transcribe_audio")]:
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200)
            self.assertIn(term, response.text)
            self.assertIn('href="/docs/mcp"', response.text)
            self.assertNotIn("{{", response.text)
        schema = self.client.get("/openapi.json").json()
        self.assertIn("/v1/audio/alignments", schema["paths"])
        self.assertIn("/v1/audio/transcriptions/batch", schema["paths"])

    def test_mcp_access_rules(self):
        from mcp_server import mcp_source_allowed, transport_security

        for ip in ["127.0.0.1", "::1", "10.0.0.1", "10.255.255.254", "::ffff:10.9.8.7"]:
            self.assertTrue(mcp_source_allowed(ip))
        for ip in [
            "9.255.255.255",
            "11.0.0.0",
            "172.16.0.1",
            "192.168.0.1",
            "::ffff:192.0.2.1",
            "fc00::1",
            "::",
            "testclient",
            "10.0.0.1, 203.0.113.1",
            None,
        ]:
            self.assertFalse(mcp_source_allowed(ip))
        settings = transport_security("http://10.1.2.3:12301")
        self.assertTrue(settings.enable_dns_rebinding_protection)
        self.assertIn("10.1.2.3:12301", settings.allowed_hosts)
        self.assertIn("http://10.1.2.3:12301", settings.allowed_origins)
        for value in ["https://*", "https://user@example.org", "http://10.1.2.3/mcp/", "*"]:
            with self.assertRaises(ValueError):
                transport_security(value)

    def test_mcp_access_at_http_boundary(self):
        from fastapi.testclient import TestClient

        from app import app

        headers = {"accept": "application/json, text/event-stream"}
        request = {"jsonrpc": "2.0", "method": "tools/list", "id": 1}
        for path in ["/mcp", "/mcp/"]:
            good = self.client.post(path, headers=headers, json=request, follow_redirects=False)
            self.assertEqual(good.status_code, 200)
            self.assertEqual(good.json()["result"]["tools"][0]["name"], "transcribe_audio")
            for field, value, status in [
                ("Host", "external.invalid:12301", 421),
                ("Origin", "https://external.invalid", 403),
            ]:
                resp = self.client.post(path, headers={**headers, field: value}, json=request)
                self.assertEqual(resp.status_code, status)
            outsider = TestClient(app, client=("192.0.2.100", 50000), base_url="http://localhost:12301")
            resp = outsider.post(path, headers={**headers, "X-Forwarded-For": "10.0.0.5"}, json=request)
            self.assertEqual(resp.status_code, 403)
            self.assertEqual(outsider.get("/health").status_code, 200)

    def test_docker_loopback_only_for_the_exact_gateway_and_local_destination(self):
        from fastapi.testclient import TestClient

        from app import app

        headers = {"accept": "application/json, text/event-stream"}
        request = {"jsonrpc": "2.0", "method": "tools/list", "id": 1}
        gateway = TestClient(app, client=("172.30.0.1", 50000), base_url="http://localhost:12301")
        with patch("mcp_server._MCP_LOOPBACK_GATEWAY", ""):
            self.assertEqual(gateway.post("/mcp", headers=headers, json=request).status_code, 403)
        with patch("mcp_server._MCP_LOOPBACK_GATEWAY", "172.30.0.1"):
            self.assertEqual(gateway.post("/mcp", headers=headers, json=request).status_code, 200)
            for extra in [
                {"Host": "10.1.2.3:12301"},
                {"Host": "localhost:8888"},
                {"Origin": "http://example.org"},
            ]:
                response = gateway.post("/mcp/", headers={**headers, **extra}, json=request)
                self.assertEqual(response.status_code, 403)
            other = TestClient(app, client=("172.30.0.2", 50000), base_url="http://localhost:12301")
            self.assertEqual(other.post("/mcp", headers=headers, json=request).status_code, 403)

    def test_mcp_tool_provides_text_and_structured_content(self):
        result = {"text": "hello", "language": "English"}
        with patch("mcp_server.transcribe_input_bytes", new=AsyncMock(return_value=result)):
            response = self.client.post(
                "/mcp/",
                headers={"Accept": "application/json, text/event-stream"},
                json={
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "transcribe_audio", "arguments": {"audio_base64": "YWJj"}},
                },
            )
        data = response.json()["result"]
        self.assertFalse(data["isError"])
        self.assertEqual(data["structuredContent"], result)
        self.assertEqual(json.loads(data["content"][0]["text"]), result)

    def test_batch_retains_partial_errors_in_input_order(self):
        values = [{"text": "ok"}, InputValidationError("bad file"), {"text": "ok again"}]
        with patch("app.transcribe_input_bytes", new=AsyncMock(side_effect=values)) as process:
            response = self.client.post(
                "/v1/audio/transcriptions/batch",
                files=[("files", (name, b"audio")) for name in ("a.wav", "bad.mp3", "b.m4a")],
                data={
                    "transcript_mode": "clean",
                    "response_format": "verbose_json",
                    "timestamp_granularities[]": ["sentence", "word"],
                },
            )
        self.assertEqual(response.status_code, 200)
        results = response.json()["results"]
        self.assertEqual([row["index"] for row in results], [0, 1, 2])
        self.assertEqual(results[1], {"index": 1, "filename": "bad.mp3", "status": 400, "error": "bad file"})
        self.assertEqual(results[2]["result"]["text"], "ok again")
        self.assertEqual(process.await_args.kwargs["timestamp_granularities"], ["sentence", "word"])
        self.assertEqual(process.await_args.kwargs["transcript_mode"], "clean")

    def test_alignment_and_subtitles(self):
        sample = {"text": "出发。", "sentences": [{"text": "出发。", "start": 0.04, "end": 2}]}
        with patch("app.transcribe_input_bytes", new=AsyncMock(return_value=sample)) as process:
            response = self.client.post(
                "/v1/audio/alignments",
                files={"file": ("a.wav", b"audio")},
                data={"transcript": "出发。", "response_format": "vtt"},
            )
            self.assertEqual(process.await_args.kwargs["transcript"], "出发。")
            self.assertIn("00:00:00.040 --> 00:00:02.000", response.text)
            sample["alignment_warnings"] = ["partial"]
            response = self.client.post(
                "/v1/audio/transcriptions",
                files={"file": ("a.wav", b"audio")},
                data={"response_format": "srt"},
            )
            self.assertEqual(response.status_code, 422)

    def test_invalid_input_does_not_run_inference(self):
        with patch("transcription_service._transcribe_input_bytes_local", new=AsyncMock()) as inference:
            for data in (
                {"transcript_mode": "bad"},
                {"prompt": "=>"},
                {"language": "xxx"},
                {"transcript": "ok", "response_format": "verbose_json", "prompt": "bad"},
            ):
                response = self.client.post(
                    "/v1/audio/transcriptions", files={"file": ("a.wav", b"audio")}, data=data
                )
                self.assertEqual(response.status_code, 400)
            inference.assert_not_awaited()

    def test_transcriptions_route_uses_shared_service(self):
        with patch(
            "app.transcribe_input_bytes",
            new=AsyncMock(return_value={"text": "hello", "language": "Chinese"}),
        ) as mocked:
            response = self.client.post(
                "/v1/audio/transcriptions",
                files={"file": ("meeting.wav", b"RIFF....", "audio/wav")},
                data={"language": "zh", "prompt": "季度复盘"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"text": "hello", "language": "Chinese"})
        mocked.assert_awaited_once()
        self.assertEqual(mocked.await_args.kwargs["suffix"], ".wav")
        self.assertIsNone(mocked.await_args.kwargs["response_format"])
        self.assertEqual(mocked.await_args.kwargs["timestamp_granularities"], [])

    def test_transcriptions_route_passes_sentence_timestamp_options(self):
        payload = {
            "text": "hello",
            "language": "English",
            "duration": 1.0,
            "sentences": [{"id": 0, "text": "hello", "start": 0.0, "end": 1.0}],
        }
        with patch(
            "app.transcribe_input_bytes",
            new=AsyncMock(return_value=payload),
        ) as mocked:
            response = self.client.post(
                "/v1/audio/transcriptions",
                files={"file": ("meeting.wav", b"RIFF....", "audio/wav")},
                data={
                    "language": "en",
                    "response_format": "verbose_json",
                    "timestamp_granularities[]": "sentence",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), payload)
        self.assertEqual(mocked.await_args.kwargs["response_format"], "verbose_json")
        self.assertEqual(mocked.await_args.kwargs["timestamp_granularities"], ["sentence"])

    def test_transcriptions_route_returns_400_for_validation_error(self):
        with patch(
            "app.transcribe_input_bytes",
            new=AsyncMock(side_effect=InputValidationError("bad request")),
        ):
            response = self.client.post(
                "/v1/audio/transcriptions",
                files={"file": ("meeting.wav", b"RIFF....", "audio/wav")},
                data={"response_format": "srt"},
            )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json(), {"detail": "bad request"})


if __name__ == "__main__":
    unittest.main()
