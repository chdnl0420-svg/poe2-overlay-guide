"""Jev(TypeSafe) + Gemini 비전 겸용 8방향 AI 방향 판단 모듈(ai_direction_guide.py) 단위·GUI 스모크 테스트."""
from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtWidgets

from ai_direction_guide import (
    DEFAULT_INTERVAL_SEC,
    MAX_INTERVAL_SEC,
    MIN_INTERVAL_SEC,
    MINIMAP_MOTION_THRESHOLD,
    VALID_DIRECTIONS,
    AiDirectionEngine,
    AiDirectionOverlay,
    DirectionResult,
    clamp_interval_sec,
    compute_minimap_motion,
    extract_minimap_thumb,
    prepare_nav_images,
    query_gemini_vision_direction,
    query_jev_direction,
    resolve_typesafe_api_key,
)


class _FakeHttpResponse:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class TestAiDirectionGuide(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def _make_dummy_bgr(self, w: int = 1280, h: int = 720) -> np.ndarray:
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:, :] = (25, 30, 40)
        return img

    def test_prepare_nav_images_encodes_screen_and_minimap_jpegs(self) -> None:
        bgr = self._make_dummy_bgr(1280, 720)
        screen_b64, minimap_b64 = prepare_nav_images(bgr)
        self.assertTrue(len(screen_b64) > 100)
        self.assertTrue(len(minimap_b64) > 100)

    def test_jev_request_structure_and_choice_response_parsing(self) -> None:
        captured = {}

        def _fake_urlopen(req, timeout=15.0):
            captured["url"] = req.full_url
            captured["headers"] = {k.lower(): v for k, v in req.header_items()}
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeHttpResponse(
                {
                    "model": "jev-1.13.0",
                    "answers": {
                        "best_direction": {
                            "type": "choice",
                            "choice": "NE",
                            "confidence": 0.84,
                            "probabilities": {"NE": 0.88, "N": 0.06, "E": 0.06},
                        },
                        "reason_category": {
                            "type": "choice",
                            "choice": "quest_marker",
                            "confidence": 0.81,
                            "probabilities": {"quest_marker": 0.85},
                        },
                    },
                }
            )

        with patch("ai_direction_guide.urllib.request.urlopen", side_effect=_fake_urlopen):
            res = query_jev_direction("AAAA", "BBBB", "클리어펠", api_key="ts-secret-key")

        self.assertEqual(captured["url"], "https://api.typesafe.ai/v1/systemone")
        self.assertEqual(captured["headers"].get("typesafe-danger-zone-images"), "true")
        self.assertEqual(captured["headers"].get("authorization"), "Bearer ts-secret-key")
        body = captured["body"]
        self.assertIn("assets", body)
        self.assertIn("poe2-screen", body["assets"])
        self.assertIn("poe2-minimap", body["assets"])
        self.assertEqual(body["assets"]["poe2-screen"].get("format"), "jpeg")
        self.assertEqual(body["assets"]["poe2-minimap"].get("format"), "jpeg")
        self.assertEqual(body["questions"]["best_direction"]["type"], "choice")
        criteria_keys = set(body["questions"]["best_direction"]["criteria"].keys())
        self.assertEqual(criteria_keys, set(VALID_DIRECTIONS))

        self.assertEqual(res.direction, "NE")
        self.assertAlmostEqual(res.confidence, 0.84, places=2)
        self.assertEqual(res.provider, "jev")
        self.assertTrue(len(res.reason) > 0)

    def test_resolve_typesafe_api_key_from_env_and_ui(self) -> None:
        with patch.dict(os.environ, {"TYPESAFE_API_KEY": "env-ts-1", "JEV_API_KEY": "env-jev-2"}, clear=False):
            key_ui, src_ui = resolve_typesafe_api_key("ui-explicit-key")
            self.assertEqual((key_ui, src_ui), ("ui-explicit-key", "ui"))

            key_env, src_env = resolve_typesafe_api_key("")
            self.assertEqual((key_env, src_env), ("env-ts-1", "env"))

        clean_env = {k: v for k, v in os.environ.items() if k not in ("TYPESAFE_API_KEY", "JEV_API_KEY", "TYPESAFE_KEY")}
        with patch.dict(os.environ, clean_env, clear=True):
            self.assertEqual(resolve_typesafe_api_key(""), ("", ""))

    def test_gemini_vision_fallback_when_typesafe_key_empty(self) -> None:
        captured_urls = []

        def _fake_urlopen(req, timeout=20.0):
            captured_urls.append(req.full_url)
            return _FakeHttpResponse(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {
                                                "direction": "NW",
                                                "confidence": 0.78,
                                                "reason": "북서쪽 미탐험 통로",
                                            },
                                            ensure_ascii=False,
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                }
            )

        results = []
        statuses = []
        engine = AiDirectionEngine(
            enabled=True,
            interval_sec=30,
            typesafe_api_key="",
            gemini_api_key="gem-secret-key",
            on_result=results.append,
            on_status=statuses.append,
        )
        bgr = self._make_dummy_bgr(640, 360)
        clean_env = {k: v for k, v in os.environ.items() if k not in ("TYPESAFE_API_KEY", "JEV_API_KEY", "TYPESAFE_KEY")}
        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch("ai_direction_guide.urllib.request.urlopen", side_effect=_fake_urlopen),
        ):
            self.assertTrue(engine.request_judge(bgr, "붉은 계곡"))
            self.assertTrue(engine.wait_until_idle(timeout_sec=3.0))

        self.assertEqual(len(captured_urls), 1)
        self.assertIn("gemini-2.5-flash:generateContent", captured_urls[0])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].direction, "NW")
        self.assertAlmostEqual(results[0].confidence, 0.78, places=2)
        self.assertEqual(results[0].provider, "gemini")
        self.assertEqual(results[0].reason, "북서쪽 미탐험 통로")

    def test_interval_sec_default_and_clamping(self) -> None:
        self.assertEqual(DEFAULT_INTERVAL_SEC, 30)
        self.assertEqual(MIN_INTERVAL_SEC, 5)
        self.assertEqual(MAX_INTERVAL_SEC, 120)
        self.assertEqual(clamp_interval_sec(30), 30)
        self.assertEqual(clamp_interval_sec(1), 5)
        self.assertEqual(clamp_interval_sec(-10), 5)
        self.assertEqual(clamp_interval_sec(999), 120)

        engine = AiDirectionEngine()
        self.assertEqual(engine.interval_sec, 30)
        engine.set_config(True, 2, "", "")
        self.assertEqual(engine.interval_sec, 5)
        engine.set_config(True, 300, "", "")
        self.assertEqual(engine.interval_sec, 120)

    def test_overlay_shows_valid_direction_and_hides_low_confidence_or_none(self) -> None:
        ov = AiDirectionOverlay()
        try:
            # 고신뢰 8방향 -> 표시됨
            ov.apply_result(
                DirectionResult(direction="NE", confidence=0.84, reason="퀘스트 마커", provider="jev"),
                client_rect=(0, 0, 1280, 720),
            )
            self.assertTrue(ov.isVisible())
            self.assertEqual(ov.current_direction, "NE")
            ov.repaint()

            # 저신뢰(< 0.45) -> 자동 숨김
            ov.apply_result(
                DirectionResult(direction="NE", confidence=0.32, reason="불확실", provider="jev"),
                client_rect=(0, 0, 1280, 720),
            )
            self.assertFalse(ov.isVisible())

            # 다시 표시 후 NONE -> 자동 숨김
            ov.apply_result(
                DirectionResult(direction="SW", confidence=0.75, reason="출구 방향", provider="gemini"),
                client_rect=(0, 0, 1280, 720),
            )
            self.assertTrue(ov.isVisible())
            ov.apply_result(
                DirectionResult(direction="NONE", confidence=0.95, reason="마을", provider="gemini"),
                client_rect=(0, 0, 1280, 720),
            )
            self.assertFalse(ov.isVisible())
        finally:
            ov.close()

    def test_stitched_map_bgr_sent_to_jev_with_full_map_legend_prompt(self) -> None:
        """누적 전체 지도(stitched_map_bgr)가 전달되면 512x512 JPEG + 범례 프롬프트로 Jev에 전송되어야 함."""
        import base64
        import cv2

        bgr = self._make_dummy_bgr(1280, 720)
        stitched = np.zeros((512, 512, 3), dtype=np.uint8)
        stitched[100:200, 100:200] = (248, 189, 56)  # cyan wall

        _, map_b64 = prepare_nav_images(bgr, stitched_map_bgr=stitched)
        raw_bytes = base64.b64decode(map_b64)
        dec = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(dec)
        self.assertEqual(dec.shape[:2], (512, 512))

        captured_bodies = []

        def _fake_urlopen(req, timeout=15.0):
            captured_bodies.append(json.loads(req.data.decode("utf-8")))
            return _FakeHttpResponse(
                {
                    "model": "jev-1.14.0",
                    "answers": {
                        "best_direction": {"type": "choice", "choice": "E", "confidence": 0.88},
                        "reason_category": {"type": "choice", "choice": "unexplored", "confidence": 0.82},
                    },
                }
            )

        results = []
        engine = AiDirectionEngine(
            enabled=True,
            interval_sec=30,
            typesafe_api_key="ts-key-stitched",
            gemini_api_key="",
            on_result=results.append,
        )
        with patch("ai_direction_guide.urllib.request.urlopen", side_effect=_fake_urlopen):
            self.assertTrue(engine.request_judge(bgr, "그렐우드", stitched_map_bgr=stitched))
            self.assertTrue(engine.wait_until_idle(timeout_sec=3.0))

        self.assertEqual(len(captured_bodies), 1)
        instr = captured_bodies[0]["questions"]["best_direction"]["instructions"]
        self.assertIn("cyan lines", instr)
        self.assertIn("green line", instr)
        self.assertIn("crosshair", instr)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].direction, "E")

    def _make_textured_minimap_bgr(self, shift_x: int = 0, shift_y: int = 0) -> np.ndarray:
        """우상단 미니맵(x: 72~100%, y: 0~32%)에 뚜렷한 지형 패턴이 그려진 테스트 프레임을 생성합니다."""
        img = np.full((720, 1280, 3), 20, dtype=np.uint8)
        mx0, my1 = int(1280 * 0.72), int(720 * 0.32)
        # 미니맵 영역에 밝은 지형 벽/통로 패턴 배치 (shift_x, shift_y만큼 이동)
        for dy in range(24, my1 - 24, 36):
            y0 = max(0, min(my1 - 1, dy + shift_y))
            y1 = max(0, min(my1, y0 + 10))
            x0 = max(mx0, min(1279, mx0 + 30 + shift_x))
            x1 = max(mx0, min(1280, x0 + 140))
            img[y0:y1, x0:x1] = (210, 220, 235)
        for dx in range(40, 320, 48):
            x0 = max(mx0, min(1279, mx0 + dx + shift_x))
            x1 = max(mx0, min(1280, x0 + 10))
            y0 = max(0, min(my1 - 1, 20 + shift_y))
            y1 = max(0, min(my1, y0 + 150))
            img[y0:y1, x0:x1] = (190, 205, 220)
        return img

    def test_stationary_minimap_skips_api_moves_resumes_and_force_overrides(self) -> None:
        api_calls = []

        def _fake_urlopen(req, timeout=15.0):
            api_calls.append(req.full_url)
            return _FakeHttpResponse(
                {
                    "model": "jev-1.13.0",
                    "answers": {
                        "best_direction": {"type": "choice", "choice": "NE", "confidence": 0.86},
                        "reason_category": {"type": "choice", "choice": "quest_marker", "confidence": 0.80},
                    },
                }
            )

        base_bgr = self._make_textured_minimap_bgr(0, 0)
        noisy_bgr = np.clip(base_bgr.astype(np.int16) + 1, 0, 255).astype(np.uint8)
        moved_bgr = self._make_textured_minimap_bgr(15, 10)

        t_base = extract_minimap_thumb(base_bgr)
        t_noisy = extract_minimap_thumb(noisy_bgr)
        t_moved = extract_minimap_thumb(moved_bgr)
        self.assertEqual(t_base.shape, (64, 64))
        self.assertLess(compute_minimap_motion(t_base, t_noisy), MINIMAP_MOTION_THRESHOLD)
        self.assertGreaterEqual(compute_minimap_motion(t_base, t_moved), MINIMAP_MOTION_THRESHOLD)

        results = []
        statuses = []
        engine = AiDirectionEngine(
            enabled=True,
            interval_sec=30,
            typesafe_api_key="ts-secret-key",
            gemini_api_key="",
            on_result=results.append,
            on_status=statuses.append,
        )

        with patch("ai_direction_guide.urllib.request.urlopen", side_effect=_fake_urlopen):
            # 1) 최초 판단 -> API 1회 호출, 화살표 NE 표시
            self.assertTrue(engine.request_judge(base_bgr, "클리어펠", force=False))
            self.assertTrue(engine.wait_until_idle(timeout_sec=3.0))
            self.assertEqual(len(api_calls), 1)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].direction, "NE")

            # 2) 동일/미세 노이즈(±1) 미니맵으로 자동 호출(force=False) -> API 호출 0회 + 기존 화살표 유지 + 대기 상태 알림
            self.assertFalse(engine.request_judge(base_bgr, "클리어펠", force=False))
            self.assertFalse(engine.request_judge(noisy_bgr, "클리어펠", force=False))
            self.assertEqual(len(api_calls), 1)
            self.assertEqual(len(results), 1)
            self.assertIn("위치 변동 없음", statuses[-1])

            # 3) 정지 상태라도 수동 버튼(force=True)이면 즉시 강제 실행!
            self.assertTrue(engine.request_judge(base_bgr, "클리어펠", force=True))
            self.assertTrue(engine.wait_until_idle(timeout_sec=3.0))
            self.assertEqual(len(api_calls), 2)

            # 4) 캐릭터 이동(미니맵 15px 이동) 후 자동 호출(force=False) -> API 재호출 정상 실행!
            self.assertTrue(engine.request_judge(moved_bgr, "클리어펠", force=False))
            self.assertTrue(engine.wait_until_idle(timeout_sec=3.0))
            self.assertEqual(len(api_calls), 3)

            # 5) 구역이 바뀌면 동일 미니맵이어도 자동 재호출!
            self.assertTrue(engine.request_judge(moved_bgr, "그렐우드", force=False))
            self.assertTrue(engine.wait_until_idle(timeout_sec=3.0))
            self.assertEqual(len(api_calls), 4)


if __name__ == "__main__":
    unittest.main()
