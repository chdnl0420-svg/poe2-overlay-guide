from __future__ import annotations

import base64
from email.message import Message
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

import gemini_dubbing
from korean_dubbing import (
    KoreanDubbingEngine,
    build_cache_path,
    pcm_to_wav_bytes,
    select_voice_for_speaker,
)

MODEL_NAME = "gemini-3.8-flash-lite-tts"
ENDPOINT_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"


def _make_valid_wav(frames: int = 240) -> bytes:
    return pcm_to_wav_bytes(b"\x10\x20" * frames, sample_rate=24000, channels=1, sample_width=2)


def _make_interactions_json(wav_bytes: bytes, shape: str = "outputs") -> bytes:
    encoded = base64.b64encode(wav_bytes).decode("ascii")
    if shape == "output_audio":
        payload = {"output_audio": {"mime_type": "audio/wav", "data": encoded}}
    elif shape == "steps":
        payload = {"steps": [{"content": [{"type": "audio", "mime_type": "audio/wav", "data": encoded}]}]}
    else:
        payload = {"outputs": [{"type": "audio", "mime_type": "audio/wav", "data": encoded}]}
    return json.dumps(payload).encode("utf-8")


class _FakeHttpResponse:
    def __init__(
        self,
        body: bytes,
        status: int = 200,
        content_type: str = "application/json",
        headers: dict[str, str] | None = None,
    ) -> None:
        self._body = body
        self.status = status
        msg = Message()
        msg["Content-Type"] = content_type
        for key, value in (headers or {}).items():
            msg[key] = value
        self.headers = msg

    def getcode(self) -> int:
        return self.status

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            return self._body
        return self._body[:size]

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class _FakeOpener:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.requests: list[urllib.request.Request] = []

    def open(self, req: urllib.request.Request, timeout: float = 10.0):
        self.requests.append(req)
        return self._handler(req, timeout)


class _FakeClock:
    def __init__(self, initial: float = 1000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _make_free_tier_module(fn) -> types.ModuleType:
    mod = types.ModuleType("gemini_free_tier")
    mod.verified_free_tts_key = fn
    return mod


def _sapi_writer(text: str, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(_make_valid_wav(120))
    return out_path


class TestFreeGeminiDubbing(unittest.TestCase):
    def test_contract_requires_verified_free_key_and_rejects_legacy_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            opener = _FakeOpener(lambda req, timeout: _FakeHttpResponse(_make_interactions_json(_make_valid_wav())))
            engine = KoreanDubbingEngine(
                enabled=True,
                api_key="AIzaLegacySecretShouldBeIgnored12345",
                cache_dir=Path(tmp),
                play_audio=False,
                http_opener_factory=lambda: opener,
            )
            engine.set_config(True, "AIzaAnotherLegacyKey67890")
            try:
                with (
                    patch.dict(sys.modules, {"gemini_free_tier": None}),
                    patch.dict("os.environ", {"GEMINI_API_KEY": "AIzaEnvKey", "GOOGLE_API_KEY": "AIzaGoogleKey"}),
                    patch("korean_dubbing.synthesize_windows_sapi_wav", side_effect=_sapi_writer) as sapi_mock,
                ):
                    result = engine.synthesize_to_cache(
                        "어둠이 짙어지고 있으니 서둘러야 하오.",
                        speaker="렌프리",
                        source="log",
                    )
                    self.assertIsNotNone(result)
                    sapi_mock.assert_called_once()
                    self.assertEqual(len(opener.requests), 0)
                    status = engine.dubbing_status()
                    self.assertEqual(status["provider"], "windows")
                    self.assertEqual(status["reason"], "unverified_free")
                    self.assertFalse(status["verified_free"])
                    self.assertEqual(status["cooldown_seconds"], 0)
                    self.assertEqual(status["model"], MODEL_NAME)
            finally:
                engine.stop()

    def test_unverified_key_variants_fall_back_to_sapi_immediately(self) -> None:
        bad_getters = [
            lambda model: None,
            lambda model: "",
            lambda model: "   ",
            lambda model: 12345,
            lambda model: (_ for _ in ()).throw(RuntimeError("key lookup failed")),
        ]
        for idx, getter in enumerate(bad_getters):
            with self.subTest(case=idx), tempfile.TemporaryDirectory() as tmp:
                opener = _FakeOpener(lambda req, timeout: _FakeHttpResponse(_make_interactions_json(_make_valid_wav())))
                engine = KoreanDubbingEngine(
                    enabled=True,
                    cache_dir=Path(tmp),
                    play_audio=False,
                    http_opener_factory=lambda: opener,
                )
                try:
                    with (
                        patch.dict(sys.modules, {"gemini_free_tier": _make_free_tier_module(getter)}),
                        patch("korean_dubbing.synthesize_windows_sapi_wav", side_effect=_sapi_writer) as sapi_mock,
                    ):
                        path = engine.synthesize_to_cache(
                            "숲 너머에 검은 안개가 내려앉고 있소.",
                            speaker="렌프리",
                            source="npc_popup",
                        )
                        self.assertIsNotNone(path)
                        sapi_mock.assert_called_once()
                        self.assertEqual(len(opener.requests), 0)
                        self.assertEqual(engine.dubbing_status()["provider"], "windows")
                        self.assertEqual(engine.dubbing_status()["reason"], "unverified_free")
                        self.assertFalse(engine.dubbing_status()["verified_free"])
                finally:
                    engine.stop()

    def test_synthesis_apis_never_accept_api_key_parameter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = KoreanDubbingEngine(enabled=True, cache_dir=Path(tmp), play_audio=False)
            try:
                with self.assertRaises(TypeError):
                    engine.synthesize_to_cache("어둠이 짙어지고 있으니 서둘러야 하오.", api_key="secret")
                with self.assertRaises(TypeError):
                    gemini_dubbing.request_gemini_free_tts_wav(
                        "어둠이 짙어지고 있으니 서둘러야 하오.",
                        "Kore",
                        api_key="secret",
                    )
            finally:
                engine.stop()

    def test_interactions_api_dialect_headers_voice_and_atomic_separate_cache(self) -> None:
        wav_bytes = _make_valid_wav(320)
        requested_models: list[str] = []
        statuses: list[str] = []
        secret_key = "FREE_TIER_VERIFIED_TOKEN_XYZ"

        def _get_key(model: str) -> str:
            requested_models.append(model)
            return secret_key

        for shape in ("outputs", "output_audio", "steps"):
            with self.subTest(shape=shape), tempfile.TemporaryDirectory() as tmp:
                opener = _FakeOpener(lambda req, timeout: _FakeHttpResponse(_make_interactions_json(wav_bytes, shape)))
                engine = KoreanDubbingEngine(
                    enabled=True,
                    cache_dir=Path(tmp),
                    play_audio=False,
                    on_status=statuses.append,
                    http_opener_factory=lambda: opener,
                )
                try:
                    dialogue = "어둠이 짙어지고 있으니 서둘러야 해."
                    with (
                        patch.dict(sys.modules, {"gemini_free_tier": _make_free_tier_module(_get_key)}),
                        patch("korean_dubbing.synthesize_windows_sapi_wav") as sapi_mock,
                    ):
                        out_path = engine.synthesize_to_cache(dialogue, speaker="렌프리", source="log")
                        self.assertIsNotNone(out_path)
                        sapi_mock.assert_not_called()
                        self.assertEqual(out_path.read_bytes(), wav_bytes)

                        legacy_path = build_cache_path(Path(tmp), "windows-ko", dialogue)
                        self.assertNotEqual(out_path, legacy_path)
                        self.assertFalse(legacy_path.exists())
                        expected_gemini_path = gemini_dubbing.build_gemini_cache_path(
                            Path(tmp), MODEL_NAME, select_voice_for_speaker("렌프리"), dialogue
                        )
                        self.assertEqual(out_path, expected_gemini_path)
                        self.assertEqual(list(expected_gemini_path.parent.glob("*.tmp")), [])

                        self.assertEqual(len(opener.requests), 1)
                        req = opener.requests[0]
                        self.assertEqual(req.full_url, ENDPOINT_URL)
                        self.assertNotIn("key=", req.full_url)
                        self.assertEqual(req.get_method(), "POST")
                        self.assertEqual(req.get_header("X-goog-api-key"), secret_key)
                        body = json.loads(req.data.decode("utf-8"))
                        self.assertEqual(body["model"], MODEL_NAME)
                        self.assertEqual(
                            body["input"],
                            [{"type": "user_input", "content": [{"type": "text", "text": dialogue}]}],
                        )
                        self.assertEqual(body["generation_config"], {"speech_config": [{"voice": "Kore"}]})
                        self.assertEqual(body["response_format"], {"type": "audio", "mime_type": "audio/wav"})
                        self.assertIs(body["stream"], False)

                        status = engine.dubbing_status()
                        self.assertEqual(status["provider"], "gemini_free")
                        self.assertEqual(status["reason"], "ok")
                        self.assertFalse(status["cached"])
                        self.assertTrue(status["verified_free"])
                        self.assertEqual(status["cooldown_seconds"], 0)
                        self.assertEqual(status["model"], MODEL_NAME)
                finally:
                    engine.stop()

        self.assertEqual(requested_models, [MODEL_NAME, MODEL_NAME, MODEL_NAME])
        self.assertTrue(any("Gemini" in msg for msg in statuses))
        for msg in statuses:
            self.assertNotIn(secret_key, msg)

    def test_raw_audio_wav_response_supported_and_cache_varies_by_model_voice_text(self) -> None:
        wav_bytes = _make_valid_wav(200)
        with tempfile.TemporaryDirectory() as tmp:
            opener = _FakeOpener(
                lambda req, timeout: _FakeHttpResponse(wav_bytes, status=200, content_type="audio/wav")
            )
            engine = KoreanDubbingEngine(
                enabled=True,
                cache_dir=Path(tmp),
                play_audio=False,
                http_opener_factory=lambda: opener,
            )
            try:
                dialogue = "네놈의 피로 대지를 물들이겠다!"
                with patch.dict(sys.modules, {"gemini_free_tier": _make_free_tier_module(lambda m: "VERIFIED_KEY")}):
                    path_boss = engine.synthesize_to_cache(dialogue, speaker="백작 게오노르", source="log")
                    path_female = engine.synthesize_to_cache(dialogue, speaker="렌프리", source="log")
                    self.assertIsNotNone(path_boss)
                    self.assertIsNotNone(path_female)
                    self.assertNotEqual(path_boss, path_female)
                    self.assertEqual(len(opener.requests), 2)
                    p_other_model = gemini_dubbing.build_gemini_cache_path(
                        Path(tmp), "other-model", "Charon", dialogue
                    )
                    self.assertNotEqual(path_boss, p_other_model)
            finally:
                engine.stop()

    def test_only_clean_korean_game_dialogue_sources_permitted(self) -> None:
        blocked_cases = [
            ("렌프리", "어둠이 짙어지고 있으니 서둘러야 해.", "test"),
            ("렌프리", "어둠이 짙어지고 있으니 서둘러야 해.", "custom"),
            ("렌프리", "어둠이 짙어지고 있으니 서둘러야 해.", ""),
            ("안내", "유배자여, 클리어펠 야영지에 온 것을 환영하오.", "log"),
            ("시스템", "어둠이 짙어지고 있으니 서둘러야 해.", "log"),
            ("user_1234", "어둠이 짙어지고 있으니 서둘러야 해.", "npc_popup"),
            ("#전체유저", "어둠이 짙어지고 있으니 서둘러야 해.", "npc_popup"),
            ("렌프리", "이것은 테스트 대사입니다 확인해 주세요.", "log"),
            ("렌프리", "이것은 sample 문장입니다 확인해 주세요.", "log"),
            ("렌프리", "The darkness gathers in the woods ahead.", "log"),
            ("렌프리", "자세한 내용은 https://example.com 참고해 주세요.", "log"),
            ("렌프리", "문의는 player@example.com 으로 보내 주세요.", "log"),
            ("렌프리", "@유저님 지금 바로 마을로 와 주세요.", "log"),
            ("렌프리", "사용자 user_98765 계정을 확인해 주세요.", "log"),
            ("렌프리", "토큰 AIzaSyDummyToken1234567890 확인해 주세요.", "log"),
            ("렌프리", "경로 C:\\Users\\player\\file.txt 확인해 주세요.", "log"),
            ("렌프리", "식별자 550e8400-e29b-41d4-a716-446655440000 확인해 주세요.", "log"),
            ("렌프리", "서버 주소 192.168.0.10 으로 이동해 주세요.", "log"),
            ("렌프리", "클리어펠 야영지에 입장했습니다.", "log"),
        ]
        for speaker, text, source in blocked_cases:
            with self.subTest(speaker=speaker, text=text, source=source), tempfile.TemporaryDirectory() as tmp:
                key_calls: list[str] = []
                opener = _FakeOpener(lambda req, timeout: _FakeHttpResponse(_make_interactions_json(_make_valid_wav())))
                engine = KoreanDubbingEngine(
                    enabled=True,
                    cache_dir=Path(tmp),
                    play_audio=False,
                    http_opener_factory=lambda: opener,
                )
                try:
                    with (
                        patch.dict(
                            sys.modules,
                            {"gemini_free_tier": _make_free_tier_module(lambda m: key_calls.append(m) or "KEY")},
                        ),
                        patch("korean_dubbing.synthesize_windows_sapi_wav", side_effect=_sapi_writer) as sapi_mock,
                    ):
                        result = engine.synthesize_to_cache(text, speaker=speaker, source=source)
                        self.assertIsNotNone(result)
                        self.assertEqual(key_calls, [])
                        self.assertEqual(len(opener.requests), 0)
                        sapi_mock.assert_called_once()
                        status = engine.dubbing_status()
                        self.assertEqual(status["provider"], "windows")
                        self.assertIn(status["reason"], ("test_speak", "source_not_permitted", "dialogue_not_clean"))
                finally:
                    engine.stop()

    def test_test_speak_never_calls_gemini_and_uses_sapi(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            key_calls: list[str] = []
            opener = _FakeOpener(lambda req, timeout: _FakeHttpResponse(_make_interactions_json(_make_valid_wav())))
            engine = KoreanDubbingEngine(
                enabled=True,
                cache_dir=Path(tmp),
                play_audio=False,
                http_opener_factory=lambda: opener,
            )
            try:
                with (
                    patch.dict(
                        sys.modules,
                        {"gemini_free_tier": _make_free_tier_module(lambda m: key_calls.append(m) or "KEY")},
                    ),
                    patch("korean_dubbing.synthesize_windows_sapi_wav", side_effect=_sapi_writer) as sapi_mock,
                ):
                    self.assertTrue(engine.test_speak("유배자여, 클리어펠 야영지에 온 것을 환영하오.", speaker="렌프리"))
                    self.assertTrue(engine.wait_until_idle(timeout_sec=3.0))
                    self.assertEqual(key_calls, [])
                    self.assertEqual(len(opener.requests), 0)
                    sapi_mock.assert_called_once()
                    self.assertEqual(engine.dubbing_status()["provider"], "windows")
                    self.assertEqual(engine.dubbing_status()["reason"], "test_speak")
            finally:
                engine.stop()

    def test_offline_valid_gemini_cache_reads_without_key_network_or_cooldown(self) -> None:
        wav_bytes = _make_valid_wav(240)
        dialogue = "숲 너머의 종소리가 들리지 않느냐, 유배자여."
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            cached_path = gemini_dubbing.build_gemini_cache_path(cache_dir, MODEL_NAME, "Kore", dialogue)
            self.assertTrue(gemini_dubbing.write_wav_atomically(cached_path, wav_bytes))

            clock = _FakeClock()
            opener = _FakeOpener(lambda req, timeout: (_ for _ in ()).throw(AssertionError("network forbidden")))
            engine = KoreanDubbingEngine(
                enabled=True,
                cache_dir=cache_dir,
                play_audio=False,
                http_opener_factory=lambda: opener,
                clock=clock,
            )
            try:
                with (
                    patch.dict(sys.modules, {"gemini_free_tier": None}),
                    patch("korean_dubbing.synthesize_windows_sapi_wav") as sapi_mock,
                ):
                    result = engine.synthesize_to_cache(dialogue, speaker="우나", source="log")
                    self.assertEqual(result, cached_path)
                    sapi_mock.assert_not_called()
                    self.assertEqual(len(opener.requests), 0)
                    status = engine.dubbing_status()
                    self.assertEqual(status["provider"], "gemini_free")
                    self.assertEqual(status["reason"], "cache_hit")
                    self.assertTrue(status["cached"])
                    self.assertFalse(status["verified_free"])
                    self.assertEqual(status["model"], MODEL_NAME)
            finally:
                engine.stop()

    def test_invalid_wav_and_corrupt_cache_rejected_with_immediate_sapi_fallback(self) -> None:
        dialogue = "검은 안개가 성벽을 넘기 전에 떠나야 해."
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            corrupt_path = gemini_dubbing.build_gemini_cache_path(cache_dir, MODEL_NAME, "Kore", dialogue)
            corrupt_path.parent.mkdir(parents=True, exist_ok=True)
            corrupt_path.write_bytes(b"RIFF\x00\x00\x00\x00WAVEcorrupt-truncated")

            opener = _FakeOpener(
                lambda req, timeout: _FakeHttpResponse(_make_interactions_json(b"NOT_A_VALID_WAV_FILE"))
            )
            engine = KoreanDubbingEngine(
                enabled=True,
                cache_dir=cache_dir,
                play_audio=False,
                http_opener_factory=lambda: opener,
            )
            try:
                with (
                    patch.dict(sys.modules, {"gemini_free_tier": _make_free_tier_module(lambda m: "KEY")}),
                    patch("korean_dubbing.synthesize_windows_sapi_wav", side_effect=_sapi_writer) as sapi_mock,
                ):
                    result = engine.synthesize_to_cache(dialogue, speaker="렌프리", source="log")
                    self.assertIsNotNone(result)
                    self.assertNotEqual(result, corrupt_path)
                    self.assertEqual(len(opener.requests), 1)
                    sapi_mock.assert_called_once()
                    status = engine.dubbing_status()
                    self.assertEqual(status["provider"], "windows")
                    self.assertEqual(status["reason"], "invalid_wav")
                    self.assertTrue(status["verified_free"])
                    self.assertFalse(gemini_dubbing.is_valid_wav_file(corrupt_path))
            finally:
                engine.stop()

    def test_deduplicates_simultaneous_in_flight_requests(self) -> None:
        wav_bytes = _make_valid_wav(260)
        dialogue = "오래된 비석의 글귀가 다시 빛나고 있소."
        entered = threading.Event()
        release = threading.Event()

        def _slow_handler(req, timeout):
            entered.set()
            release.wait(timeout=3.0)
            return _FakeHttpResponse(_make_interactions_json(wav_bytes))

        with tempfile.TemporaryDirectory() as tmp:
            opener = _FakeOpener(_slow_handler)
            engine = KoreanDubbingEngine(
                enabled=True,
                cache_dir=Path(tmp),
                play_audio=False,
                http_opener_factory=lambda: opener,
            )
            results: list[Path | None] = [None, None]

            def _call(idx: int) -> None:
                results[idx] = engine.synthesize_to_cache(dialogue, speaker="우나", source="log")

            try:
                with (
                    patch.dict(sys.modules, {"gemini_free_tier": _make_free_tier_module(lambda m: "KEY")}),
                    patch("korean_dubbing.synthesize_windows_sapi_wav") as sapi_mock,
                ):
                    t1 = threading.Thread(target=_call, args=(0,))
                    t2 = threading.Thread(target=_call, args=(1,))
                    t1.start()
                    self.assertTrue(entered.wait(timeout=2.0))
                    t2.start()
                    time.sleep(0.05)
                    release.set()
                    t1.join(timeout=3.0)
                    t2.join(timeout=3.0)

                    self.assertEqual(len(opener.requests), 1)
                    sapi_mock.assert_not_called()
                    self.assertIsNotNone(results[0])
                    self.assertEqual(results[0], results[1])
                    self.assertTrue(gemini_dubbing.is_valid_wav_file(results[0]))
            finally:
                release.set()
                engine.stop()

    def test_429_retry_after_cooldown_skips_remote_until_expiry_and_falls_back_to_sapi(self) -> None:
        wav_bytes = _make_valid_wav(240)
        clock = _FakeClock(500.0)
        call_count = 0

        def _handler(req, timeout):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                hdrs = Message()
                hdrs["Retry-After"] = "45"
                raise urllib.error.HTTPError(ENDPOINT_URL, 429, "Too Many Requests", hdrs, io.BytesIO(b"rate limit"))
            return _FakeHttpResponse(_make_interactions_json(wav_bytes))

        with tempfile.TemporaryDirectory() as tmp:
            opener = _FakeOpener(_handler)
            engine = KoreanDubbingEngine(
                enabled=True,
                cache_dir=Path(tmp),
                play_audio=False,
                http_opener_factory=lambda: opener,
                clock=clock,
            )
            try:
                with (
                    patch.dict(sys.modules, {"gemini_free_tier": _make_free_tier_module(lambda m: "KEY")}),
                    patch("korean_dubbing.synthesize_windows_sapi_wav", side_effect=_sapi_writer) as sapi_mock,
                ):
                    first = engine.synthesize_to_cache("첫 번째 대사가 어둠 속에 울려 퍼지오.", speaker="렌프리", source="log")
                    self.assertIsNotNone(first)
                    self.assertEqual(call_count, 1)
                    st1 = engine.dubbing_status()
                    self.assertEqual(st1["provider"], "windows")
                    self.assertEqual(st1["reason"], "rate_limited")
                    self.assertEqual(st1["cooldown_seconds"], 45)
                    self.assertTrue(st1["verified_free"])

                    clock.advance(20.0)
                    second = engine.synthesize_to_cache("두 번째 대사는 쿨다운 중이므로 로컬로 재생하오.", speaker="렌프리", source="log")
                    self.assertIsNotNone(second)
                    self.assertEqual(call_count, 1)
                    st2 = engine.dubbing_status()
                    self.assertEqual(st2["provider"], "windows")
                    self.assertEqual(st2["reason"], "cooldown_active")
                    self.assertEqual(st2["cooldown_seconds"], 25)
                    self.assertEqual(sapi_mock.call_count, 2)

                    clock.advance(25.0)
                    self.assertEqual(engine.dubbing_status()["cooldown_seconds"], 0)
                    third = engine.synthesize_to_cache("세 번째 대사는 쿨다운 종료 후 무료 음성으로 재생하오.", speaker="렌프리", source="log")
                    self.assertIsNotNone(third)
                    self.assertEqual(call_count, 2)
                    st3 = engine.dubbing_status()
                    self.assertEqual(st3["provider"], "gemini_free")
                    self.assertEqual(st3["reason"], "ok")
                    self.assertEqual(st3["cooldown_seconds"], 0)
            finally:
                engine.stop()

    def test_redirects_and_http_errors_do_not_retry_and_never_leak_secrets(self) -> None:
        secret = "SUPER_SECRET_FREE_KEY_999"
        statuses: list[str] = []

        def _redirect_handler(req, timeout):
            return _FakeHttpResponse(b"", status=302, headers={"Location": "https://evil.example/steal"})

        def _server_err_handler(req, timeout):
            raise urllib.error.HTTPError(
                ENDPOINT_URL,
                503,
                f"Service Unavailable {secret}",
                Message(),
                io.BytesIO(f"secret={secret}".encode("utf-8")),
            )

        for name, handler, expected_reason in (
            ("redirect", _redirect_handler, "redirect_blocked"),
            ("server_error", _server_err_handler, "http_error"),
        ):
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                opener = _FakeOpener(handler)
                engine = KoreanDubbingEngine(
                    enabled=True,
                    cache_dir=Path(tmp),
                    play_audio=False,
                    on_status=statuses.append,
                    http_opener_factory=lambda: opener,
                )
                try:
                    with (
                        patch.dict(sys.modules, {"gemini_free_tier": _make_free_tier_module(lambda m: secret)}),
                        patch("korean_dubbing.synthesize_windows_sapi_wav", side_effect=_sapi_writer) as sapi_mock,
                    ):
                        path = engine.synthesize_to_cache("안개가 걷히기 전에 마을로 돌아가야 하오.", speaker="렌프리", source="log")
                        self.assertIsNotNone(path)
                        self.assertEqual(len(opener.requests), 1)
                        sapi_mock.assert_called_once()
                        st = engine.dubbing_status()
                        self.assertEqual(st["provider"], "windows")
                        self.assertEqual(st["reason"], expected_reason)
                        for value in st.values():
                            self.assertNotIn(secret, str(value))
                finally:
                    engine.stop()

        for msg in statuses:
            self.assertNotIn(secret, msg)

    def test_no_redirect_handler_blocks_urllib_redirect_request(self) -> None:
        opener = gemini_dubbing.build_no_redirect_opener()
        redirect_handlers = [
            h for h in opener.handlers if isinstance(h, urllib.request.HTTPRedirectHandler)
        ]
        self.assertEqual(len(redirect_handlers), 1)
        self.assertIsInstance(redirect_handlers[0], gemini_dubbing._NoRedirectHandler)
        req = urllib.request.Request(ENDPOINT_URL, method="POST")
        with self.assertRaises(gemini_dubbing._RedirectBlockedError):
            redirect_handlers[0].redirect_request(
                req, None, 302, "Found", Message(), "https://evil.example/next"
            )

    def test_retry_after_http_date_and_default_parsing(self) -> None:
        from datetime import datetime, timezone

        now = datetime(2026, 12, 23, 12, 0, 0, tzinfo=timezone.utc)
        self.assertEqual(
            gemini_dubbing.parse_retry_after_seconds(
                {"Retry-After": "Wed, 23 Dec 2026 12:01:30 GMT"},
                now_utc=now,
            ),
            90,
        )
        self.assertEqual(
            gemini_dubbing.parse_retry_after_seconds({"Retry-After": "not-a-date"}, now_utc=now),
            gemini_dubbing.DEFAULT_RATE_LIMIT_COOLDOWN_SEC,
        )
        self.assertEqual(
            gemini_dubbing.parse_retry_after_seconds({}, now_utc=now),
            gemini_dubbing.DEFAULT_RATE_LIMIT_COOLDOWN_SEC,
        )

    def test_offline_cache_still_reads_during_active_429_cooldown(self) -> None:
        wav_bytes = _make_valid_wav(200)
        cached_line = "이미 외워 둔 옛 노래는 어둠 속에서도 바로 부를 수 있소."
        clock = _FakeClock(200.0)

        def _rate_limit_handler(req, timeout):
            hdrs = Message()
            hdrs["Retry-After"] = "60"
            raise urllib.error.HTTPError(ENDPOINT_URL, 429, "Too Many Requests", hdrs, io.BytesIO(b""))

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            cached_path = gemini_dubbing.build_gemini_cache_path(cache_dir, MODEL_NAME, "Kore", cached_line)
            self.assertTrue(gemini_dubbing.write_wav_atomically(cached_path, wav_bytes))

            opener = _FakeOpener(_rate_limit_handler)
            engine = KoreanDubbingEngine(
                enabled=True,
                cache_dir=cache_dir,
                play_audio=False,
                http_opener_factory=lambda: opener,
                clock=clock,
            )
            try:
                with (
                    patch.dict(sys.modules, {"gemini_free_tier": _make_free_tier_module(lambda m: "KEY")}),
                    patch("korean_dubbing.synthesize_windows_sapi_wav", side_effect=_sapi_writer),
                ):
                    engine.synthesize_to_cache("새로운 대사로 쿨다운을 유발하오.", speaker="렌프리", source="log")
                    self.assertEqual(engine.dubbing_status()["cooldown_seconds"], 60)

                    hit = engine.synthesize_to_cache(cached_line, speaker="렌프리", source="log")
                    self.assertEqual(hit, cached_path)
                    self.assertEqual(len(opener.requests), 1)
                    st = engine.dubbing_status()
                    self.assertEqual(st["provider"], "gemini_free")
                    self.assertEqual(st["reason"], "cache_hit")
                    self.assertTrue(st["cached"])
                    self.assertEqual(st["cooldown_seconds"], 60)
            finally:
                engine.stop()

    def test_simultaneous_in_flight_failure_deduplicates_and_falls_back_to_sapi(self) -> None:
        dialogue = "동시에 실패한 요청도 한 번만 시도하고 바로 폴백하오."
        entered = threading.Event()
        release = threading.Event()

        def _failing_slow_handler(req, timeout):
            entered.set()
            release.wait(timeout=3.0)
            raise urllib.error.URLError("offline")

        with tempfile.TemporaryDirectory() as tmp:
            opener = _FakeOpener(_failing_slow_handler)
            engine = KoreanDubbingEngine(
                enabled=True,
                cache_dir=Path(tmp),
                play_audio=False,
                http_opener_factory=lambda: opener,
            )
            results: list[Path | None] = [None, None]

            def _call(idx: int) -> None:
                results[idx] = engine.synthesize_to_cache(dialogue, speaker="렌프리", source="log")

            try:
                with (
                    patch.dict(sys.modules, {"gemini_free_tier": _make_free_tier_module(lambda m: "KEY")}),
                    patch("korean_dubbing.synthesize_windows_sapi_wav", side_effect=_sapi_writer),
                ):
                    t1 = threading.Thread(target=_call, args=(0,))
                    t2 = threading.Thread(target=_call, args=(1,))
                    t1.start()
                    self.assertTrue(entered.wait(timeout=2.0))
                    t2.start()
                    time.sleep(0.05)
                    release.set()
                    t1.join(timeout=3.0)
                    t2.join(timeout=3.0)

                    self.assertEqual(len(opener.requests), 1)
                    self.assertIsNotNone(results[0])
                    self.assertIsNotNone(results[1])
                    self.assertEqual(engine.dubbing_status()["provider"], "windows")
                    self.assertEqual(engine.dubbing_status()["reason"], "network_error")
            finally:
                release.set()
                engine.stop()

    def test_atomic_cache_write_failure_cleans_temp_file_and_falls_back(self) -> None:
        wav_bytes = _make_valid_wav(200)
        dialogue = "임시 파일 치환이 실패하면 깨진 캐시를 남기지 않소."
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            opener = _FakeOpener(lambda req, timeout: _FakeHttpResponse(_make_interactions_json(wav_bytes)))
            engine = KoreanDubbingEngine(
                enabled=True,
                cache_dir=cache_dir,
                play_audio=False,
                http_opener_factory=lambda: opener,
            )
            try:
                with (
                    patch.dict(sys.modules, {"gemini_free_tier": _make_free_tier_module(lambda m: "KEY")}),
                    patch("gemini_dubbing.os.replace", side_effect=OSError("disk full")),
                    patch("korean_dubbing.synthesize_windows_sapi_wav", side_effect=_sapi_writer) as sapi_mock,
                ):
                    result = engine.synthesize_to_cache(dialogue, speaker="렌프리", source="log")
                    self.assertIsNotNone(result)
                    sapi_mock.assert_called_once()
                    gemini_target = gemini_dubbing.build_gemini_cache_path(cache_dir, MODEL_NAME, "Kore", dialogue)
                    self.assertFalse(gemini_target.exists())
                    self.assertEqual(list(gemini_target.parent.glob("*.tmp")), [])
                    self.assertEqual(engine.dubbing_status()["provider"], "windows")
                    self.assertEqual(engine.dubbing_status()["reason"], "cache_write_error")
            finally:
                engine.stop()

    def test_stop_purges_mocked_winsound(self) -> None:
        fake_winsound = types.SimpleNamespace(
            SND_FILENAME=1,
            SND_NODEFAULT=2,
            SND_PURGE=4,
            calls=[],
        )
        fake_winsound.PlaySound = lambda sound, flags: fake_winsound.calls.append((sound, flags))
        with tempfile.TemporaryDirectory() as tmp:
            with patch("korean_dubbing.winsound", fake_winsound):
                engine = KoreanDubbingEngine(enabled=True, cache_dir=Path(tmp), play_audio=True)
                engine.stop()
                self.assertIn((None, 4), fake_winsound.calls)

    def test_nonblocking_status_sequential_playback_and_stop(self) -> None:
        wav_bytes = _make_valid_wav(200)
        entered = threading.Event()
        release = threading.Event()
        played_order: list[str] = []

        def _gated_handler(req, timeout):
            body = json.loads(req.data.decode("utf-8"))
            text = body["input"][0]["content"][0]["text"]
            if "첫째" in text:
                entered.set()
                release.wait(timeout=3.0)
            return _FakeHttpResponse(_make_interactions_json(wav_bytes))

        with tempfile.TemporaryDirectory() as tmp:
            opener = _FakeOpener(_gated_handler)
            engine = KoreanDubbingEngine(
                enabled=True,
                cache_dir=Path(tmp),
                play_audio=False,
                http_opener_factory=lambda: opener,
            )
            initial = engine.dubbing_status()
            self.assertEqual(
                initial,
                {
                    "provider": "idle",
                    "reason": "idle",
                    "cached": False,
                    "verified_free": False,
                    "cooldown_seconds": 0,
                    "model": MODEL_NAME,
                },
            )
            try:
                with (
                    patch.dict(sys.modules, {"gemini_free_tier": _make_free_tier_module(lambda m: "KEY")}),
                    patch.object(engine, "_play_wav_file", side_effect=lambda p: played_order.append(p.name)),
                ):
                    self.assertTrue(
                        engine.on_log_line(
                            "2026/12/23 19:00:00 100 [INFO Client 1234] 렌프리: 첫째 문장이 숲에 울려 퍼지고 있소."
                        )
                    )
                    self.assertTrue(
                        engine.speak_dialogue(
                            "백작 게오노르",
                            "둘째 문장이 어둠 속에서 들려오고 있노라.",
                            source="npc_popup",
                        )
                    )
                    self.assertTrue(entered.wait(timeout=2.0))
                    t0 = time.monotonic()
                    mid_status = engine.dubbing_status()
                    elapsed = time.monotonic() - t0
                    self.assertLess(elapsed, 0.2)
                    self.assertIn(mid_status["provider"], ("idle", "windows", "gemini_free"))
                    release.set()
                    self.assertTrue(engine.wait_until_idle(timeout_sec=3.0))
                    self.assertEqual(len(played_order), 2)
                    expected_first = gemini_dubbing.build_gemini_cache_path(
                        Path(tmp), MODEL_NAME, "Kore", "첫째 문장이 숲에 울려 퍼지고 있소."
                    ).name
                    expected_second = gemini_dubbing.build_gemini_cache_path(
                        Path(tmp), MODEL_NAME, "Charon", "둘째 문장이 어둠 속에서 들려오고 있노라."
                    ).name
                    self.assertEqual(played_order, [expected_first, expected_second])
            finally:
                release.set()
                engine.stop()

    def test_disabled_or_stopped_engine_never_starts_remote_call(self) -> None:
        dialogue = "어둠이 짙어지고 있으니 서둘러야 하오."
        with tempfile.TemporaryDirectory() as tmp:
            key_calls: list[str] = []
            opener = _FakeOpener(lambda req, timeout: _FakeHttpResponse(_make_interactions_json(_make_valid_wav())))
            disabled_engine = KoreanDubbingEngine(
                enabled=False,
                cache_dir=Path(tmp),
                play_audio=False,
                http_opener_factory=lambda: opener,
            )
            try:
                with (
                    patch.dict(
                        sys.modules,
                        {"gemini_free_tier": _make_free_tier_module(lambda m: key_calls.append(m) or "KEY")},
                    ),
                    patch("korean_dubbing.synthesize_windows_sapi_wav", side_effect=_sapi_writer) as sapi_mock,
                ):
                    self.assertIsNone(disabled_engine.synthesize_to_cache(dialogue, speaker="렌프리", source="log"))
                    self.assertEqual(key_calls, [])
                    self.assertEqual(len(opener.requests), 0)
                    sapi_mock.assert_not_called()
                    self.assertEqual(disabled_engine.dubbing_status()["provider"], "idle")
                    self.assertEqual(disabled_engine.dubbing_status()["reason"], "disabled")
            finally:
                disabled_engine.stop()

        with tempfile.TemporaryDirectory() as tmp:
            key_calls = []
            opener = _FakeOpener(lambda req, timeout: _FakeHttpResponse(_make_interactions_json(_make_valid_wav())))
            stopped_engine = KoreanDubbingEngine(
                enabled=True,
                cache_dir=Path(tmp),
                play_audio=False,
                http_opener_factory=lambda: opener,
            )
            stopped_engine.stop()
            with (
                patch.dict(
                    sys.modules,
                    {"gemini_free_tier": _make_free_tier_module(lambda m: key_calls.append(m) or "KEY")},
                ),
                patch("korean_dubbing.synthesize_windows_sapi_wav", side_effect=_sapi_writer) as sapi_mock,
            ):
                self.assertIsNone(stopped_engine.synthesize_to_cache(dialogue, speaker="렌프리", source="npc_popup"))
                self.assertEqual(key_calls, [])
                self.assertEqual(len(opener.requests), 0)
                sapi_mock.assert_not_called()
                self.assertEqual(stopped_engine.dubbing_status()["provider"], "idle")
                self.assertEqual(stopped_engine.dubbing_status()["reason"], "stopped")

    def test_config_toggled_off_while_verifying_free_tier_aborts_before_http_dispatch(self) -> None:
        dialogue = "무료 등급 확인 중 꺼지면 원격 요청을 보내지 않소."
        verify_entered = threading.Event()
        verify_release = threading.Event()

        def _slow_verifier(model: str) -> str:
            verify_entered.set()
            verify_release.wait(timeout=3.0)
            return "VERIFIED_KEY"

        with tempfile.TemporaryDirectory() as tmp:
            opener = _FakeOpener(lambda req, timeout: _FakeHttpResponse(_make_interactions_json(_make_valid_wav())))
            engine = KoreanDubbingEngine(
                enabled=True,
                cache_dir=Path(tmp),
                play_audio=False,
                http_opener_factory=lambda: opener,
            )
            result_box: list[Path | None] = [Path("sentinel")]

            def _run_synth() -> None:
                result_box[0] = engine.synthesize_to_cache(dialogue, speaker="렌프리", source="log")

            try:
                with (
                    patch.dict(sys.modules, {"gemini_free_tier": _make_free_tier_module(_slow_verifier)}),
                    patch("korean_dubbing.synthesize_windows_sapi_wav", side_effect=_sapi_writer) as sapi_mock,
                ):
                    t = threading.Thread(target=_run_synth)
                    t.start()
                    self.assertTrue(verify_entered.wait(timeout=2.0))
                    engine.set_config(False)
                    verify_release.set()
                    t.join(timeout=3.0)

                    self.assertIsNone(result_box[0])
                    self.assertEqual(len(opener.requests), 0)
                    sapi_mock.assert_not_called()
                    self.assertEqual(engine.dubbing_status()["provider"], "idle")
                    self.assertEqual(engine.dubbing_status()["reason"], "disabled")
            finally:
                verify_release.set()
                engine.stop()

        cancelled_flag = [False]

        def _cancelling_verifier(model: str) -> str:
            cancelled_flag[0] = True
            return "VERIFIED_KEY"

        opener2 = _FakeOpener(lambda req, timeout: _FakeHttpResponse(_make_interactions_json(_make_valid_wav())))
        with patch.dict(sys.modules, {"gemini_free_tier": _make_free_tier_module(_cancelling_verifier)}):
            res = gemini_dubbing.request_gemini_free_tts_wav(
                dialogue,
                "Kore",
                opener_factory=lambda: opener2,
                should_cancel=lambda: cancelled_flag[0],
            )
        self.assertFalse(res.ok)
        self.assertEqual(res.reason, "cancelled")
        self.assertEqual(len(opener2.requests), 0)

    def test_disable_discards_stale_queued_npc_never_plays_after_disable_and_keeps_test_speak(self) -> None:
        wav_bytes = _make_valid_wav(200)
        in_http = threading.Event()
        release_http = threading.Event()
        played_paths: list[Path] = []
        sapi_texts: list[str] = []

        def _gated_handler(req, timeout):
            in_http.set()
            release_http.wait(timeout=3.0)
            return _FakeHttpResponse(_make_interactions_json(wav_bytes))

        def _record_sapi(text: str, out_path: Path) -> Path:
            sapi_texts.append(text)
            return _sapi_writer(text, out_path)

        with tempfile.TemporaryDirectory() as tmp:
            opener = _FakeOpener(_gated_handler)
            engine = KoreanDubbingEngine(
                enabled=True,
                cache_dir=Path(tmp),
                play_audio=False,
                http_opener_factory=lambda: opener,
            )
            try:
                with (
                    patch.dict(sys.modules, {"gemini_free_tier": _make_free_tier_module(lambda m: "KEY")}),
                    patch("korean_dubbing.synthesize_windows_sapi_wav", side_effect=_record_sapi),
                    patch.object(engine, "_play_wav_file", side_effect=played_paths.append),
                ):
                    self.assertTrue(
                        engine.on_log_line(
                            "2026/12/23 19:00:00 100 [INFO Client 1234] 렌프리: 첫 번째 대사가 진행 중일 때 꺼지오."
                        )
                    )
                    self.assertTrue(in_http.wait(timeout=2.0))
                    self.assertTrue(
                        engine.speak_dialogue(
                            "백작 게오노르",
                            "두 번째 대기 중 대사는 버려져야 하오.",
                            source="npc_popup",
                        )
                    )
                    self.assertTrue(engine.test_speak("윈도우 테스트 음성 확인 문장입니다.", speaker="렌프리"))

                    engine.set_config(False)
                    release_http.set()
                    self.assertTrue(engine.wait_until_idle(timeout_sec=3.0))

                    self.assertEqual(len(opener.requests), 1)
                    self.assertEqual(sapi_texts, ["윈도우 테스트 음성 확인 문장입니다."])
                    expected_test_path = build_cache_path(
                        Path(tmp), "windows-ko", "윈도우 테스트 음성 확인 문장입니다."
                    )
                    self.assertEqual(played_paths, [expected_test_path])
                    self.assertEqual(engine.dubbing_status()["provider"], "windows")
                    self.assertEqual(engine.dubbing_status()["reason"], "test_speak")
            finally:
                release_http.set()
                engine.stop()

    def test_corrupt_windows_cache_regenerates_instead_of_trusting_size(self) -> None:
        text = "깨진 윈도우 캐시는 크기만 보고 재사용하지 않고 다시 생성하오."
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            legacy_path = build_cache_path(cache_dir, "windows-ko", text)
            legacy_path.parent.mkdir(parents=True, exist_ok=True)
            legacy_path.write_bytes(b"RIFF\x00\x00\x00\x00WAVEcorrupt-payload" + b"\xaa" * 128)
            self.assertGreater(legacy_path.stat().st_size, 44)
            self.assertFalse(gemini_dubbing.is_valid_wav_file(legacy_path))

            engine = KoreanDubbingEngine(enabled=False, cache_dir=cache_dir, play_audio=False)
            try:
                with patch("korean_dubbing.synthesize_windows_sapi_wav", side_effect=_sapi_writer) as sapi_mock:
                    first = engine.synthesize_to_cache(text, speaker="안내", source="test")
                    self.assertEqual(first, legacy_path)
                    sapi_mock.assert_called_once()
                    self.assertTrue(gemini_dubbing.is_valid_wav_file(legacy_path))
                    self.assertFalse(engine.dubbing_status()["cached"])

                    second = engine.synthesize_to_cache(text, speaker="안내", source="test")
                    self.assertEqual(second, legacy_path)
                    sapi_mock.assert_called_once()
                    self.assertTrue(engine.dubbing_status()["cached"])
            finally:
                engine.stop()

    def test_real_sapi_generation_writes_atomic_temp_wav_and_replaces_only_when_valid(self) -> None:
        import korean_dubbing

        valid_wav = _make_valid_wav(160)
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "legacy_win.wav"
            seen_out_paths: list[Path] = []

            def _fake_ps_valid(cmd, env=None, **kwargs):
                tmp_target = Path(env["POE2_SAPI_OUT"])
                seen_out_paths.append(tmp_target)
                tmp_target.write_bytes(valid_wav)
                return types.SimpleNamespace(returncode=0)

            with (
                patch.object(korean_dubbing.sys, "platform", "win32"),
                patch("korean_dubbing.subprocess.run", side_effect=_fake_ps_valid),
            ):
                res = korean_dubbing.synthesize_windows_sapi_wav("정상 음성 테스트", out_path)
                self.assertEqual(res, out_path)
                self.assertEqual(len(seen_out_paths), 1)
                self.assertNotEqual(seen_out_paths[0].resolve(), out_path.resolve())
                self.assertEqual(seen_out_paths[0].parent.resolve(), out_path.parent.resolve())
                self.assertEqual(out_path.read_bytes(), valid_wav)
                self.assertEqual(list(out_path.parent.glob("*.tmp*")), [])

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "legacy_win.wav"
            existing_valid = _make_valid_wav(100)
            out_path.write_bytes(existing_valid)

            def _fake_ps_corrupt(cmd, env=None, **kwargs):
                tmp_target = Path(env["POE2_SAPI_OUT"])
                tmp_target.write_bytes(b"NOT_A_WAV" * 20)
                return types.SimpleNamespace(returncode=0)

            with (
                patch.object(korean_dubbing.sys, "platform", "win32"),
                patch("korean_dubbing.subprocess.run", side_effect=_fake_ps_corrupt),
            ):
                res = korean_dubbing.synthesize_windows_sapi_wav("깨진 음성 테스트", out_path)
                self.assertIsNone(res)
                self.assertEqual(out_path.read_bytes(), existing_valid)
                self.assertEqual(list(out_path.parent.glob("*.tmp*")), [])

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "legacy_win_fail.wav"

            def _fake_ps_fail(cmd, env=None, **kwargs):
                tmp_target = Path(env["POE2_SAPI_OUT"])
                tmp_target.write_bytes(valid_wav)
                return types.SimpleNamespace(returncode=1)

            with (
                patch.object(korean_dubbing.sys, "platform", "win32"),
                patch("korean_dubbing.subprocess.run", side_effect=_fake_ps_fail),
            ):
                res = korean_dubbing.synthesize_windows_sapi_wav("실패 음성 테스트", out_path)
                self.assertIsNone(res)
                self.assertFalse(out_path.exists())
                self.assertEqual(list(out_path.parent.glob("*.tmp*")), [])


if __name__ == "__main__":
    unittest.main()
