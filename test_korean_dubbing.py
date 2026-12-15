"""Google AI Studio 실시간 한국어 AI 더빙 모듈(korean_dubbing.py) 단위 테스트."""
from __future__ import annotations

import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import wave

from korean_dubbing import (
    KoreanDubbingEngine,
    build_cache_path,
    extract_npc_dialogue,
    pcm_to_wav_bytes,
    select_voice_for_speaker,
)


class _FakeHttpResponse:
    """urllib.request.urlopen 목 응답 객체."""

    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class TestKoreanDubbing(unittest.TestCase):
    def test_extract_npc_dialogue_accepts_npc_and_boss_lines(self) -> None:
        cases = [
            (
                "2026/12/14 13:10:02 123456 8a1b2c [INFO Client 1234] 렌프리: 어둠이 짙어지고 있으니 서둘러야 해.",
                ("렌프리", "어둠이 짙어지고 있으니 서둘러야 해."),
            ),
            (
                "2026/12/14 13:11:10 123999 [INFO Client 1234] 백작 게오노르: 네놈의 피로 대지를 물들이겠다!",
                ("백작 게오노르", "네놈의 피로 대지를 물들이겠다!"),
            ),
            (
                "백작 게오노르: 여기가 바로 너의 무덤이다.",
                ("백작 게오노르", "여기가 바로 너의 무덤이다."),
            ),
        ]
        for line, expected in cases:
            with self.subTest(line=line):
                self.assertEqual(extract_npc_dialogue(line), expected)

    def test_extract_npc_dialogue_blocks_user_chat_system_and_short_lines(self) -> None:
        blocked_lines = [
            # 유저 채팅 (#전체, $거래, @귓속말, %파티, &길드)
            "2026/12/14 13:12:00 100 [INFO Client 1234] #전체유저: 보스 좀 잡아주세요",
            "2026/12/14 13:12:01 101 [INFO Client 1234] $거래왕: 신성한 오브 팝니다",
            "2026/12/14 13:12:02 102 [INFO Client 1234] @수신 귓속말유저: 10엑잘에 살게요",
            "2026/12/14 13:12:03 103 [INFO Client 1234] %파티원: 포탈 열어놨어요",
            "2026/12/14 13:12:04 104 [INFO Client 1234] &길드장: 오늘 저녁 레이드 갑시다",
            # 시스템 메시지 및 URL
            "2026/12/14 13:13:00 105 [INFO Client 1234] : 클리어펠 야영지에 입장했습니다.",
            "2026/12/14 13:13:01 106 [INFO Client 1234] 시스템: 얼음궁수가 31 레벨이 되었습니다.",
            "2026/12/14 13:13:02 107 [INFO Client 1234] 알림: 백작 게오노르를 처치했습니다.",
            "2026/12/14 13:13:03 108 [INFO Client 1234] 안내: 친구가 접속했습니다.",
            "2026/12/14 13:13:04 109 [INFO Client 1234] 안내: 설정이 저장되었습니다.",
            "2026/12/14 13:13:05 110 [INFO Client 1234] 안내: 서버 오류가 발생했습니다.",
            "2026/12/14 13:13:06 111 [INFO Client 1234] 렌프리: 자세한 내용은 https://example.com 참고하세요",
            "2026/12/14 13:13:07 112 [WARN Client 1234] 렌프리: 경고 로그 테스트 대사입니다.",
            "2026/12/14 13:13:08 113 [INFO Client 1234] Connect time to instance server was: 12ms",
            # 4자 미만 및 숫자/기호만 있는 줄 + 짧은 몬스터 전투 기합 (12자 미만 / 실질 10자 미만 / 2어절 이하)
            "2026/12/14 13:14:00 114 [INFO Client 1234] 렌프리: 응.",
            "2026/12/14 13:14:01 115 [INFO Client 1234] 렌프리: 조심해",
            "2026/12/14 13:14:02 116 [INFO Client 1234] 렌프리: 123456!!!",
            "2026/12/14 13:14:03 117 [INFO Client 1234] 렌프리: ......",
            "2026/12/14 21:29:47 535709250 3ef23181 [INFO Client 165716] 썩은 무리의 베이라: 먹이가 되어라!",
            "2026/12/14 21:29:51 535713437 3ef23181 [INFO Client 165716] 썩은 무리의 베이라: 가만히 있어!",
            "2026/12/14 21:30:01 535723218 3ef23181 [INFO Client 165716] 썩은 무리의 베이라: 굉장하구나!",
            "2026/12/14 21:30:05 535723299 3ef23181 [INFO Client 165716] 썩은 무리의 베이라: 죽어라!",
            "",
        ]
        for line in blocked_lines:
            with self.subTest(line=line):
                self.assertIsNone(extract_npc_dialogue(line))

    def test_select_voice_for_speaker(self) -> None:
        self.assertEqual(select_voice_for_speaker("렌프리"), "Kore")
        self.assertEqual(select_voice_for_speaker("우나"), "Kore")
        self.assertEqual(select_voice_for_speaker("피의 여왕"), "Kore")
        self.assertEqual(select_voice_for_speaker("백작 게오노르"), "Charon")
        self.assertEqual(select_voice_for_speaker("도리아니"), "Charon")
        self.assertEqual(select_voice_for_speaker("공허의 포식자"), "Charon")
        self.assertEqual(select_voice_for_speaker("수수께끼의 목소리"), "Puck")
        self.assertEqual(select_voice_for_speaker(""), "Puck")

    def test_pcm_to_wav_bytes_produces_valid_riff_wave(self) -> None:
        # 24kHz 16-bit mono 0.01초(240프레임 = 480바이트) 무음 PCM
        raw_pcm = b"\x00\x00" * 240
        wav_bytes = pcm_to_wav_bytes(raw_pcm, sample_rate=24000, channels=1, sample_width=2)

        self.assertEqual(wav_bytes[:4], b"RIFF")
        self.assertEqual(wav_bytes[8:12], b"WAVE")

        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), 24000)
            self.assertEqual(wf.getnframes(), 240)
            self.assertEqual(wf.readframes(240), raw_pcm)

        # 이미 WAV인 데이터를 다시 넣어도 헤더가 중복 생성되지 않아야 함
        self.assertEqual(pcm_to_wav_bytes(wav_bytes), wav_bytes)

    def test_engine_caches_wav_and_skips_http_on_second_call(self) -> None:
        raw_pcm = b"\x01\x02" * 480  # 24kHz 16-bit mono PCM
        fake_response_payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "audio/L16;rate=24000",
                                    "data": base64.b64encode(raw_pcm).decode("ascii"),
                                }
                            }
                        ]
                    }
                }
            ]
        }

        captured_requests = []

        def _fake_urlopen(req, timeout=20.0):
            captured_requests.append(
                {
                    "url": req.full_url,
                    "body": json.loads(req.data.decode("utf-8")),
                    "timeout": timeout,
                }
            )
            return _FakeHttpResponse(fake_response_payload)

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "dub_cache"
            engine = KoreanDubbingEngine(
                enabled=True,
                api_key="test-api-key-123",
                cache_dir=cache_dir,
                play_audio=False,
                dedup_window_sec=0.0,
                same_speaker_window_sec=0.0,
            )
            try:
                log_line = (
                    "2026/12/14 13:20:00 123456 [INFO Client 1234] "
                    "백작 게오노르: 네놈의 피로 대지를 물들이겠다!"
                )
                with patch("korean_dubbing.urllib.request.urlopen", side_effect=_fake_urlopen) as mock_open:
                    # 1차 호출: HTTP 1회 호출 후 영구 캐시 .wav 파일 생성
                    self.assertTrue(engine.on_log_line(log_line))
                    self.assertTrue(engine.wait_until_idle(timeout_sec=3.0))
                    self.assertEqual(mock_open.call_count, 1)

                    expected_cache = build_cache_path(
                        cache_dir,
                        "Charon",
                        "네놈의 피로 대지를 물들이겠다!",
                    )
                    self.assertTrue(expected_cache.exists())
                    cached_bytes = expected_cache.read_bytes()
                    self.assertEqual(cached_bytes[:4], b"RIFF")
                    self.assertEqual(cached_bytes[8:12], b"WAVE")

                    # 요청 페이로드 검증
                    self.assertEqual(len(captured_requests), 1)
                    req_body = captured_requests[0]["body"]
                    self.assertEqual(req_body["generationConfig"]["responseModalities"], ["AUDIO"])
                    self.assertEqual(
                        req_body["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"],
                        "Charon",
                    )

                    # 2차 동일 대사 호출: 캐시 히트로 추가 HTTP 호출 0회!
                    self.assertTrue(engine.on_log_line(log_line))
                    self.assertTrue(engine.wait_until_idle(timeout_sec=3.0))
                    self.assertEqual(mock_open.call_count, 1)
            finally:
                engine.stop()

    def test_engine_silently_ignores_when_api_key_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = KoreanDubbingEngine(
                enabled=True,
                api_key="",
                cache_dir=Path(tmp) / "dub_cache",
                play_audio=False,
            )
            try:
                with patch("korean_dubbing.urllib.request.urlopen") as mock_open:
                    self.assertFalse(
                        engine.on_log_line(
                            "2026/12/14 13:21:00 123456 [INFO Client 1234] 렌프리: 조심해서 나아가라."
                        )
                    )
                    self.assertFalse(engine.test_speak("테스트 음성입니다."))
                    self.assertTrue(engine.wait_until_idle(timeout_sec=2.0))
                    self.assertEqual(mock_open.call_count, 0)
            finally:
                engine.stop()

    def test_engine_model_fallback_and_realtime_status_callbacks(self) -> None:
        """1순위 TTS 모델 실패(Timeout/404) 시 2순위 모델로 자동 폴백하고 상태 콜백을 전달해야 함."""
        raw_pcm = b"\x02\x03" * 240
        fake_ok_payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "audio/l16; rate=24000; channels=1",
                                    "data": base64.b64encode(raw_pcm).decode("ascii"),
                                }
                            }
                        ]
                    }
                }
            ]
        }
        seen_urls = []

        def _flaky_urlopen(req, timeout=30.0):
            seen_urls.append(req.full_url)
            if len(seen_urls) == 1:
                raise TimeoutError("The read operation timed out")
            return _FakeHttpResponse(fake_ok_payload)

        statuses = []
        with tempfile.TemporaryDirectory() as tmp:
            engine = KoreanDubbingEngine(
                enabled=False,  # 비활성 상태여도 test_speak는 동작해야 함
                api_key="test-key-xyz",
                cache_dir=Path(tmp) / "dub_cache",
                play_audio=False,
                on_status=statuses.append,
            )
            try:
                with patch("korean_dubbing.urllib.request.urlopen", side_effect=_flaky_urlopen):
                    self.assertTrue(engine.test_speak("유배자여, 환영하오."))
                    self.assertTrue(engine.wait_until_idle(timeout_sec=3.0))
                self.assertEqual(len(seen_urls), 2)
                self.assertNotEqual(seen_urls[0], seen_urls[1])
                self.assertTrue(any("생성 중" in s for s in statuses), msg=f"statuses={statuses}")
                self.assertTrue(any("Gemini TTS" in s for s in statuses), msg=f"statuses={statuses}")
            finally:
                engine.stop()

    def test_engine_sapi_fallback_on_quota_error_does_not_pollute_gemini_cache(self) -> None:
        """Gemini 전체 실패(HTTP 429) 시 Windows SAPI 폴백으로 재생하고 구체적 오류 사유를 알림."""
        import urllib.error

        def _err_429(req, timeout=30.0):
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, None)

        statuses = []
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "dub_cache"
            engine = KoreanDubbingEngine(
                enabled=True,
                api_key="test-key-xyz",
                cache_dir=cache_dir,
                play_audio=False,
                on_status=statuses.append,
            )
            try:
                fake_sapi_wav = cache_dir / "_sapi_fallback.wav"
                with (
                    patch("korean_dubbing.urllib.request.urlopen", side_effect=_err_429),
                    patch("korean_dubbing.synthesize_windows_sapi_wav", return_value=fake_sapi_wav) as mock_sapi,
                ):
                    self.assertTrue(engine.test_speak("할당량 테스트 대사입니다."))
                    self.assertTrue(engine.wait_until_idle(timeout_sec=3.0))
                self.assertEqual(mock_sapi.call_count, 1)
                self.assertTrue(any("429" in s and "Windows" in s for s in statuses), msg=f"statuses={statuses}")
                # Gemini 영구 캐시에는 폴백 파일이 저장되지 않아야 함
                expected_gemini_cache = build_cache_path(cache_dir, "Puck", "할당량 테스트 대사입니다.")
                self.assertFalse(expected_gemini_cache.exists())
            finally:
                engine.stop()

    def test_duplicate_same_text_within_window_plays_once(self) -> None:
        """1) 동일 대사가 5초 내 2번 들어오면 1번만 재생되어야 함."""
        raw_pcm = b"\x01\x02" * 240
        fake_payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "audio/L16;rate=24000",
                                    "data": base64.b64encode(raw_pcm).decode("ascii"),
                                }
                            }
                        ]
                    }
                }
            ]
        }
        played_paths = []
        with tempfile.TemporaryDirectory() as tmp:
            engine = KoreanDubbingEngine(
                enabled=True,
                api_key="test-key-dedup",
                cache_dir=Path(tmp) / "dub_cache",
                play_audio=False,
            )
            try:
                log_line = (
                    "2026/12/15 10:00:00 12345 [INFO Client 1234] "
                    "우나: 어둠이 숲 전체를 덮고 있으니 부디 조심하세요."
                )
                with (
                    patch("korean_dubbing.urllib.request.urlopen", return_value=_FakeHttpResponse(fake_payload)),
                    patch.object(engine, "_play_wav_file", side_effect=played_paths.append),
                ):
                    self.assertTrue(engine.on_log_line(log_line))
                    self.assertTrue(engine.wait_until_idle(timeout_sec=3.0))
                    # 5초 이내 동일 대사(문장부호만 살짝 달라도) 재입수 -> 즉시 차단(False)
                    self.assertFalse(engine.on_log_line(log_line))
                    self.assertFalse(
                        engine.on_log_line(
                            "2026/12/15 10:00:03 12346 [INFO Client 1234] "
                            "우나: 어둠이 숲 전체를 덮고 있으니 부디 조심하세요!"
                        )
                    )
                    self.assertTrue(engine.wait_until_idle(timeout_sec=3.0))
                self.assertEqual(len(played_paths), 1, "동일 대사는 최근 25초 내 1회만 재생되어야 합니다")
            finally:
                engine.stop()

    def test_same_speaker_log_and_popup_within_short_window_plays_once(self) -> None:
        """2) 같은 NPC가 영어 원문(log) + 한글 번역(npc_popup)을 3초 차이로 말하면 1번만 재생되어야 함."""
        raw_pcm = b"\x01\x02" * 240
        fake_payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "audio/L16;rate=24000",
                                    "data": base64.b64encode(raw_pcm).decode("ascii"),
                                }
                            }
                        ]
                    }
                }
            ]
        }
        played_paths = []
        with tempfile.TemporaryDirectory() as tmp:
            engine = KoreanDubbingEngine(
                enabled=True,
                api_key="test-key-cross",
                cache_dir=Path(tmp) / "dub_cache",
                play_audio=False,
            )
            try:
                with (
                    patch("korean_dubbing.urllib.request.urlopen", return_value=_FakeHttpResponse(fake_payload)),
                    patch.object(engine, "_play_wav_file", side_effect=played_paths.append),
                ):
                    # 1) 로그(영어 원문) 1차 재생
                    self.assertTrue(
                        engine.speak_dialogue(
                            "바릭",
                            "The Vanguard is made of tribesmen who gladly fight for the Count.",
                            source="log",
                        )
                    )
                    self.assertTrue(engine.wait_until_idle(timeout_sec=3.0))
                    # 2) 3초 뒤 화면 OCR 한글 번역본이 들어오면 같은 대사의 이중 발화로 차단!
                    self.assertFalse(
                        engine.speak_dialogue(
                            "바릭",
                            "선봉대는 백작을 위해 기꺼이 무기를 드는 부족민들로 이루어져 있소.",
                            source="npc_popup",
                        )
                    )
                    self.assertTrue(engine.wait_until_idle(timeout_sec=3.0))
                self.assertEqual(len(played_paths), 1, "같은 NPC의 영문 로그+한글 팝업 이중 발화는 1회만 재생되어야 합니다")
            finally:
                engine.stop()

    def test_same_speaker_consecutive_different_korean_lines_both_play(self) -> None:
        """3) 같은 NPC(잃어버린 자 라클란)가 서로 다른 한글 대사를 연속으로 말하면(log->popup, popup->popup) 모두 재생."""
        raw_pcm = b"\x01\x02" * 240
        fake_payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "audio/L16;rate=24000",
                                    "data": base64.b64encode(raw_pcm).decode("ascii"),
                                }
                            }
                        ]
                    }
                }
            ]
        }
        played_paths = []
        with tempfile.TemporaryDirectory() as tmp:
            engine = KoreanDubbingEngine(
                enabled=True,
                api_key="test-key-seq",
                cache_dir=Path(tmp) / "dub_cache",
                play_audio=False,
            )
            try:
                log_line = (
                    "2026/12/15 10:02:00 12345 [INFO Client 1234] "
                    "잃어버린 자 라클란: 뭐...? 뭐죠? 대체 무슨 일이 벌어진 겁니까?"
                )
                with (
                    patch("korean_dubbing.urllib.request.urlopen", return_value=_FakeHttpResponse(fake_payload)),
                    patch.object(engine, "_play_wav_file", side_effect=played_paths.append),
                ):
                    # 1) 로그 1번 대사 -> 팝업에 완전히 다른 2번 대사 -> 둘 다 정상 재생!
                    self.assertTrue(engine.on_log_line(log_line))
                    self.assertTrue(
                        engine.speak_dialogue(
                            "잃어버린 자 라클란",
                            "그 망할 폭군, 집정관 드레이븐이 우리 가족을 모두 빼앗아 갔소!",
                            source="npc_popup",
                        )
                    )
                    # 2) '계속' 눌러 팝업에서 또 다른 3번 대사 -> 역시 정상 재생!
                    self.assertTrue(
                        engine.speak_dialogue(
                            "잃어버린 자 라클란",
                            "부디 묘지 깊은 곳의 열쇠를 찾아 저주를 끝내 주시오.",
                            source="npc_popup",
                        )
                    )
                    self.assertTrue(engine.wait_until_idle(timeout_sec=3.0))
                self.assertEqual(len(played_paths), 3, "같은 NPC의 서로 다른 연속 한글 대사는 모두 재생되어야 합니다")
            finally:
                engine.stop()


if __name__ == "__main__":
    unittest.main()
