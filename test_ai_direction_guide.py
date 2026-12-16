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
    JEV_DEFAULT_BUDGET_USD,
    JEV_EST_TOKENS_DUAL,
    JEV_EST_TOKENS_STITCHED,
    JEV_INPUT_USD_PER_1M_TOKENS,
    MAX_INTERVAL_SEC,
    MIN_INTERVAL_SEC,
    MINIMAP_MOTION_THRESHOLD,
    VALID_DIRECTIONS,
    AiDirectionEngine,
    AiDirectionOverlay,
    DirectionResult,
    clamp_interval_sec,
    compute_minimap_motion,
    estimate_jev_remaining_hours,
    extract_minimap_thumb,
    format_jev_budget_summary,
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
        self.assertIn("gemini-flash-latest:generateContent", captured_urls[0])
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

            # 10% 이상(>= 0.10) -> 표시됨!
            ov.apply_result(
                DirectionResult(direction="NE", confidence=0.15, reason="열린 통로", provider="jev"),
                client_rect=(0, 0, 1280, 720),
            )
            self.assertTrue(ov.isVisible())
            self.assertEqual(ov.current_direction, "NE")

            # 초저신뢰(< 0.10) -> 자동 숨김
            ov.apply_result(
                DirectionResult(direction="NE", confidence=0.05, reason="불확실", provider="jev"),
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

            # 실시간 360도 각도 갱신(set_live_angle) 검증
            ov.apply_result(
                DirectionResult(direction="E", confidence=0.80, reason="출구", provider="jev"),
                client_rect=(0, 0, 1280, 720),
            )
            ov.set_live_angle(-32.5, "NE", 0.80)
            self.assertAlmostEqual(ov._live_angle_deg, -32.5, places=2)
            self.assertEqual(ov.current_direction, "NE")
            ov.repaint()
        finally:
            ov.close()

    def test_stitched_map_bgr_sent_to_jev_with_full_map_legend_prompt(self) -> None:
        """누적 전체 지도(stitched_map_bgr)가 전달되면 512x512 JPEG + 범례 프롬프트로 Jev에 전송되어야 함."""
        import base64
        import cv2

        bgr = self._make_dummy_bgr(1280, 720)
        stitched = np.zeros((512, 512, 3), dtype=np.uint8)
        stitched[100:200, 100:200] = (248, 189, 56)  # cyan wall

        screen_b64, map_b64 = prepare_nav_images(bgr, stitched_map_bgr=stitched)
        self.assertEqual(screen_b64, "", "누적 지도가 있으면 전체 화면 JPEG 인코딩을 생략해야 합니다")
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
        body = captured_bodies[0]
        self.assertEqual(set(body["assets"].keys()), {"poe2-minimap"}, "누적 지도 사용 시 poe2-screen 없이 poe2-minimap 1장만 전송해야 합니다")
        self.assertNotIn("screen_image", body["state"])
        instr = body["questions"]["best_direction"]["instructions"]
        self.assertNotIn("screen_image", instr)
        self.assertIn("cyan lines", instr)
        self.assertNotIn("green line", instr)
        self.assertIn("crosshair", instr)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].direction, "E")

    def test_stitched_map_bgr_sent_to_gemini_excludes_screen_image(self) -> None:
        """누적 전체 지도(has_stitched_map=True) 사용 시 Gemini 요청 parts에는 지도 이미지 1장만 포함되어야 함."""
        captured_bodies = []

        def _fake_urlopen(req, timeout=20.0):
            captured_bodies.append(json.loads(req.data.decode("utf-8")))
            return _FakeHttpResponse(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {
                                                "direction": "SE",
                                                "confidence": 0.91,
                                                "reason": "남동쪽 열린 통로",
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

        with patch("ai_direction_guide.urllib.request.urlopen", side_effect=_fake_urlopen):
            res = query_gemini_vision_direction(
                "",
                "MAP_ONLY_B64",
                "그렐우드",
                api_key="gem-secret-key",
                has_stitched_map=True,
            )

        self.assertEqual(len(captured_bodies), 1)
        parts = captured_bodies[0]["contents"][0]["parts"]
        img_parts = [p for p in parts if "inline_data" in p]
        self.assertEqual(len(img_parts), 1, "누적 지도 단독 모드에서는 이미지가 1장만 전송되어야 합니다")
        self.assertEqual(img_parts[0]["inline_data"]["data"], "MAP_ONLY_B64")
        prompt_text = parts[0]["text"]
        self.assertIn("하늘색", prompt_text)
        self.assertNotIn("전체 화면", prompt_text)
        self.assertEqual(res.direction, "SE")
        self.assertEqual(res.provider, "gemini")

    def test_jev_cost_calculation_and_budget_summary(self) -> None:
        """Jev 호출의 실제 usage/추정 토큰 비용 계산 및 남은 금액·잔여 시간 포맷이 정확해야 함."""
        self.assertAlmostEqual(JEV_INPUT_USD_PER_1M_TOKENS, 0.042, places=6)
        self.assertAlmostEqual(JEV_DEFAULT_BUDGET_USD, 18.0, places=4)
        self.assertEqual(JEV_EST_TOKENS_STITCHED, 1000)
        self.assertEqual(JEV_EST_TOKENS_DUAL, 1800)

        # 1) 응답에 usage.input_tokens가 있는 경우 실제 토큰 기반 비용 계산
        def _fake_with_usage(req, timeout=15.0):
            return _FakeHttpResponse(
                {
                    "model": "jev-1.14.0",
                    "usage": {"input_tokens": 2500},
                    "answers": {
                        "best_direction": {"type": "choice", "choice": "N", "confidence": 0.9},
                    },
                }
            )

        with patch("ai_direction_guide.urllib.request.urlopen", side_effect=_fake_with_usage):
            r_usage = query_jev_direction("", "MAP_B64", "그렐우드", api_key="ts-key", has_stitched_map=True)
        self.assertEqual(r_usage.input_tokens, 2500)
        self.assertAlmostEqual(r_usage.cost_usd, 2500 * 0.042 / 1_000_000.0, places=9)

        # 2) 응답에 usage가 없는 경우: stitched=True -> 1000 토큰, False -> 1800 토큰 추정
        def _fake_no_usage(req, timeout=15.0):
            return _FakeHttpResponse(
                {
                    "model": "jev-1.14.0",
                    "answers": {
                        "best_direction": {"type": "choice", "choice": "NE", "confidence": 0.85},
                    },
                }
            )

        with patch("ai_direction_guide.urllib.request.urlopen", side_effect=_fake_no_usage):
            r_stitched = query_jev_direction("", "MAP_B64", "그렐우드", api_key="ts-key", has_stitched_map=True)
            r_dual = query_jev_direction("SCR_B64", "MAP_B64", "그렐우드", api_key="ts-key", has_stitched_map=False)

        self.assertEqual(r_stitched.input_tokens, 1000)
        self.assertAlmostEqual(r_stitched.cost_usd, 0.000042, places=9)
        self.assertEqual(r_dual.input_tokens, 1800)
        self.assertAlmostEqual(r_dual.cost_usd, 1800 * 0.042 / 1_000_000.0, places=9)

        # 3) 잔여 시간 및 요약 문구 검증 ($18, 30초 간격, $0.000042/회 -> 약 3,571시간)
        hrs = estimate_jev_remaining_hours(budget_usd=18.0, spent_usd=0.0, interval_sec=30, call_count=0)
        self.assertAlmostEqual(hrs, 18.0 / (0.000042 * 120.0), places=2)
        self.assertGreater(hrs, 3570.0)
        self.assertLess(hrs, 3573.0)

        summary_big = format_jev_budget_summary(
            budget_usd=18.0,
            total_spent_usd=0.0012,
            interval_sec=30,
            call_count=28,
            last_call_usd=0.000042,
            session_spent_usd=0.0012,
        )
        self.assertIn("방금 $0.00004", summary_big)
        self.assertIn("이번 실행 $0.0012", summary_big)
        self.assertIn("남은 $17.9988", summary_big)
        self.assertIn("약 3,500시간", summary_big)

        # 4) 100시간 미만일 때는 소수 1자리 표시 (예: 남은 $0.0504, 30초 간격 -> 10.0시간)
        summary_small = format_jev_budget_summary(
            budget_usd=0.0504,
            total_spent_usd=0.0,
            interval_sec=30,
            call_count=0,
            last_call_usd=0.0,
            session_spent_usd=0.0,
        )
        self.assertIn("방금 $0.00000", summary_small)
        self.assertIn("이번 실행 $0.0000", summary_small)
        self.assertIn("남은 $0.0504", summary_small)
        self.assertIn("약 10.0시간", summary_small)

    def test_overlay_jev_cost_label_updates_on_result_and_interval_change(self) -> None:
        """Jev 방향 결과 수신 및 주기 변경 시 대시보드 lbl_ai_nav_cost가 4항목으로 즉시 갱신되어야 함."""
        from overlay_ui import Poe2OverlayWindow

        with patch("overlay_ui.save_user_state"):
            win = Poe2OverlayWindow()
            try:
                self.assertTrue(hasattr(win, "lbl_ai_nav_cost"))
                win.jev_budget_usd = 18.0
                win.jev_spent_usd = 0.0
                win.jev_call_count = 0
                win._jev_session_spent_usd = 0.0
                win._jev_last_call_usd = 0.0
                win.spin_ai_nav_interval.setValue(30)

                win._on_ai_direction_result(
                    DirectionResult(
                        direction="NE",
                        confidence=0.86,
                        reason="미탐험 통로",
                        provider="jev",
                        input_tokens=1000,
                        cost_usd=0.000042,
                    )
                )
                txt = win.lbl_ai_nav_cost.text()
                self.assertIn("방금 $0.00004", txt)
                self.assertIn("이번 실행 $0.0000", txt)
                self.assertIn("남은 $18.0000", txt)
                self.assertIn("약 3,571시간", txt)
                self.assertTrue(win.lbl_ai_nav_cost.wordWrap())

                # 주기 60초로 변경 시 예상 사용 가능 시간이 약 2배로 즉시 재계산
                win.spin_ai_nav_interval.setValue(60)
                txt2 = win.lbl_ai_nav_cost.text()
                self.assertIn("약 7,143시간", txt2)
            finally:
                win._quitting = True
                win.close()
                self._app.processEvents()

    def test_jev_and_gemini_include_goal_portals_and_layout_hint_context(self) -> None:
        """Jev/Gemini 요청에 goal_type, goal_target, discovered_portals, layout_hint가 정확히 전달되어야 함."""
        bgr = self._make_dummy_bgr(1280, 720)
        stitched = np.zeros((512, 512, 3), dtype=np.uint8)
        stitched[100:200, 100:200] = (248, 189, 56)

        captured_jev = []

        def _fake_jev(req, timeout=15.0):
            captured_jev.append(json.loads(req.data.decode("utf-8")))
            return _FakeHttpResponse(
                {
                    "model": "jev-1.14.0",
                    "answers": {
                        "best_direction": {"type": "choice", "choice": "NW", "confidence": 0.92},
                        "reason_category": {"type": "choice", "choice": "zone_exit", "confidence": 0.90},
                    },
                }
            )

        results = []
        engine = AiDirectionEngine(
            enabled=True,
            interval_sec=30,
            typesafe_api_key="ts-key-goal",
            gemini_api_key="",
            on_result=results.append,
        )
        with patch("ai_direction_guide.urllib.request.urlopen", side_effect=_fake_jev):
            self.assertTrue(
                engine.request_judge(
                    bgr,
                    "붉은 계곡",
                    stitched_map_bgr=stitched,
                    goal_type="맵 입구",
                    goal_target="그렐우드 입구 (되돌아가기)",
                    discovered_portals="NW(약 82px)",
                    layout_hint="북서쪽 외곽에 그렐우드 연결 입구 위치",
                )
            )
            self.assertTrue(engine.wait_until_idle(timeout_sec=3.0))

        self.assertEqual(len(captured_jev), 1)
        state = captured_jev[0]["state"]
        self.assertEqual(state.get("goal_type"), "맵 입구")
        self.assertEqual(state.get("goal_target"), "그렐우드 입구 (되돌아가기)")
        self.assertEqual(state.get("discovered_portals"), "NW(약 82px)")
        self.assertEqual(state.get("layout_hint"), "북서쪽 외곽에 그렐우드 연결 입구 위치")
        instr = captured_jev[0]["questions"]["best_direction"]["instructions"]
        self.assertIn("orange square", instr.lower())
        self.assertEqual(results[0].direction, "NW")

        # Gemini 폴백 프롬프트에도 4개 컨텍스트가 모두 포함되는지 확인
        captured_gem = []

        def _fake_gem(req, timeout=20.0):
            captured_gem.append(json.loads(req.data.decode("utf-8")))
            return _FakeHttpResponse(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {"direction": "NW", "confidence": 0.88, "reason": "그렐우드 입구"},
                                            ensure_ascii=False,
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                }
            )

        with patch("ai_direction_guide.urllib.request.urlopen", side_effect=_fake_gem):
            res_g = query_gemini_vision_direction(
                "",
                "MAP_ONLY_B64",
                "붉은 계곡",
                api_key="gem-key-goal",
                has_stitched_map=True,
                goal_type="몬스터·보스",
                goal_target="가시나무 마녀",
                discovered_portals="NW(약 82px)",
                layout_hint="중앙~북동쪽 넓은 공터에 보스 위치",
            )
        prompt_g = captured_gem[0]["contents"][0]["parts"][0]["text"]
        self.assertIn("몬스터·보스", prompt_g)
        self.assertIn("가시나무 마녀", prompt_g)
        self.assertIn("NW(약 82px)", prompt_g)
        self.assertIn("중앙~북동쪽 넓은 공터", prompt_g)
        self.assertEqual(res_g.direction, "NW")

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
            url = getattr(req, "full_url", str(req))
            if "typesafe.ai" in url:
                api_calls.append(url)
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

    def test_jev_picks_best_non_none_direction_when_prob_at_least_10_percent(self) -> None:
        """Jev가 NONE을 1위로 뽑더라도 8방향 중 최고 확률이 10% 이상이면 그 방향을 채택해야 함."""
        fake_resp = _FakeHttpResponse(
            {
                "answers": {
                    "best_direction": {
                        "type": "choice",
                        "choice": "NONE",
                        "confidence": 0.62,
                        "probabilities": {
                            "NONE": 0.62,
                            "NE": 0.19,
                            "E": 0.08,
                            "N": 0.05,
                        },
                    },
                    "reason_category": {"type": "choice", "choice": "unexplored_edge", "confidence": 0.55},
                }
            }
        )
        with patch("ai_direction_guide.urllib.request.urlopen", return_value=fake_resp):
            res = query_jev_direction("AAAA", "BBBB", "그렐우드", api_key="ts-key")
        self.assertEqual(res.direction, "NE")
        self.assertAlmostEqual(res.confidence, 0.19, places=2)

    def test_anti_oscillation_blocks_180_ping_pong_unless_overwhelming_or_backtrack_allowed(self) -> None:
        """직전 방향 E에서 비압도적 정반대 W(0.25) vs 미탐색 N(0.22)이면 핑퐁을 차단하고 N을 선택해야 함."""
        from ai_direction_guide import apply_anti_oscillation

        probs = {"W": 0.25, "N": 0.22, "NE": 0.15, "NONE": 0.38}
        best_d, best_p = apply_anti_oscillation(probs, prev_direction="E", allow_backtrack=False)
        self.assertEqual(best_d, "N")
        self.assertAlmostEqual(best_p, 0.22, places=2)

        # allow_backtrack=True(되돌아가기 목표)이면 정반대 W 정상 허용
        bt_d, bt_p = apply_anti_oscillation(probs, prev_direction="E", allow_backtrack=True)
        self.assertEqual(bt_d, "W")
        self.assertAlmostEqual(bt_p, 0.25, places=2)

        # 정반대 W가 압도적(0.65 >= 0.50)이면 정상 허용
        dom_d, dom_p = apply_anti_oscillation({"W": 0.65, "N": 0.15}, prev_direction="E", allow_backtrack=False)
        self.assertEqual(dom_d, "W")
        self.assertAlmostEqual(dom_p, 0.65, places=2)

    def test_blocked_direction_filter_overrides_blocked_top1_to_open_direction(self) -> None:
        """Jev가 막힌 방향 W(0.42)를 1위로 뽑더라도 열린 방향 E(0.28)로 자동 교정해야 함."""
        from ai_direction_guide import apply_blocked_direction_filter

        d, p = apply_blocked_direction_filter(
            {"W": 0.42, "E": 0.28, "N": 0.15, "NONE": 0.15},
            open_directions=["E", "NE"],
            blocked_directions=["W", "NW", "N"],
            allow_backtrack=False,
        )
        self.assertEqual(d, "E")
        self.assertAlmostEqual(p, 0.28, places=2)

        # query_jev_direction 통합 검증: state에 open_directions/blocked_directions 포함 + 막힌 W -> 열린 E 교정
        captured = {}

        def _fake_urlopen(req, timeout=15.0):
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeHttpResponse(
                {
                    "answers": {
                        "best_direction": {
                            "type": "choice",
                            "choice": "W",
                            "confidence": 0.42,
                            "probabilities": {"W": 0.42, "E": 0.28, "N": 0.15, "NONE": 0.15},
                        },
                        "reason_category": {"type": "choice", "choice": "unexplored_edge", "confidence": 0.60},
                    }
                }
            )

        with patch("ai_direction_guide.urllib.request.urlopen", side_effect=_fake_urlopen):
            res = query_jev_direction(
                "AAAA",
                "BBBB",
                "그렐우드",
                api_key="ts-key",
                has_stitched_map=True,
                open_directions=["E", "NE"],
                blocked_directions=["W", "NW"],
            )
        self.assertEqual(res.direction, "E")
        self.assertAlmostEqual(res.confidence, 0.28, places=2)
        self.assertEqual(captured["body"]["state"].get("open_directions"), ["E", "NE"])
        self.assertEqual(captured["body"]["state"].get("blocked_directions"), ["W", "NW"])

    def test_engine_next_call_status_countdown_busy_disabled_and_stationary(self) -> None:
        """AiDirectionEngine.get_next_call_status()가 비활성/분석 중/쿨다운 카운트다운/이동 대기 상태를 정확히 반환해야 함."""
        engine = AiDirectionEngine(enabled=False, interval_sec=30)
        txt, rem = engine.get_next_call_status(now=100.0)
        self.assertIn("꺼짐", txt)
        self.assertIsNone(rem)

        engine.set_config(enabled=True, interval_sec=30, typesafe_api_key="ts-key", gemini_api_key="")
        engine._last_req_ts = 100.0
        txt, rem = engine.get_next_call_status(now=112.4)
        self.assertEqual(rem, 18)
        self.assertIn("18초", txt)
        self.assertIn("다음 탐색", txt)

        # 분석 중
        engine._in_flight = True
        txt_busy, rem_busy = engine.get_next_call_status(now=115.0)
        self.assertIn("분석 중", txt_busy)
        self.assertEqual(rem_busy, 0)
        engine._in_flight = False

        # 쿨다운 완료 + 정지 대기 중
        engine._stationary_paused = True
        txt_wait, rem_wait = engine.get_next_call_status(now=140.0)
        self.assertIn("이동 대기", txt_wait)
        self.assertEqual(rem_wait, 0)

    def test_quest_label_top_priority_in_prompt_and_high_confidence_bypass_blocked_filter(self) -> None:
        """지도 위 한글 퀘스트 지명·아이콘 최우선 규칙이 프롬프트에 포함되고, prob>=0.55 고신뢰 시 blocked 페널티 예외가 동작해야 함."""
        from ai_direction_guide import apply_blocked_direction_filter

        # 1) 고신뢰(0.68 >= 0.55) 방향 W는 blocked_directions에 있어도 강제 차단되지 않고 유지
        d, p = apply_blocked_direction_filter(
            {"W": 0.68, "E": 0.20, "N": 0.12},
            open_directions=["E"],
            blocked_directions=["W", "N"],
            allow_backtrack=False,
        )
        self.assertEqual(d, "W", "prob>=0.55 고신뢰 퀘스트 지명 방향은 blocked 페널티에서 예외 처리되어야 함")
        self.assertAlmostEqual(p, 0.68, places=2)

        # 2) Jev 프롬프트에 지도 위 한글 지명·퀘스트 아이콘 최우선 판독 규칙 포함 확인
        captured = {}

        def _fake_urlopen(req, timeout=15.0):
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeHttpResponse(
                {
                    "answers": {
                        "best_direction": {
                            "type": "choice",
                            "choice": "W",
                            "confidence": 0.72,
                            "probabilities": {"W": 0.72, "E": 0.18},
                        },
                        "reason_category": {"type": "choice", "choice": "quest_marker", "confidence": 0.85},
                    }
                }
            )

        with patch("ai_direction_guide.urllib.request.urlopen", side_effect=_fake_urlopen):
            res = query_jev_direction(
                "",
                "MAP_B64",
                "그렐우드",
                api_key="ts-key",
                active_quest="우나의 집 찾기",
                has_stitched_map=True,
                open_directions=["E"],
                blocked_directions=["W"],
            )
        instr = captured["body"]["questions"]["best_direction"]["instructions"]
        self.assertIn("우나의 집", instr)
        self.assertEqual(res.direction, "W")

    def test_format_jev_search_target_and_engine_tracking(self) -> None:
        """format_jev_search_target() 포맷 규칙과 AiDirectionEngine.last_search_target / get_search_target_text() 추적 검증."""
        from ai_direction_guide import format_jev_search_target

        # 1) goal_type + goal_target 모두 있을 때
        t1 = format_jev_search_target(goal_type="오브젝트", goal_target="우나의 류트")
        self.assertEqual(t1, "🎯 찾는 대상: [오브젝트] 우나의 류트")

        # 2) 중복되지 않는 추가 quest_hint가 있으면 괄호로 짧게 병기
        t2 = format_jev_search_target(
            goal_type="오브젝트",
            goal_target="우나의 류트",
            quest_hint="슬픔의 현악기: 오두막 내부 수색",
        )
        self.assertIn("[오브젝트] 우나의 류트", t2)
        self.assertIn("(", t2)
        self.assertIn("오두막", t2)

        # 3) goal_target 없이 quest_hint만 있을 때 (48자 초과 시 깔끔하게 자르기)
        long_q = "으스스한 덩굴 깊숙한 곳에 숨겨진 아주 길고 복잡한 퀘스트 목표 설명 문자열 테스트용 패딩 텍스트"
        t3 = format_jev_search_target(quest_hint=long_q)
        self.assertTrue(t3.startswith("🎯 찾는 대상: "))
        body3 = t3[len("🎯 찾는 대상: ") :]
        self.assertLessEqual(len(body3), 48)
        self.assertTrue(body3.endswith("…"))

        # 4) goal_target·quest_hint 모두 비어 있고 zone_name만 있을 때
        t4 = format_jev_search_target(zone_name="사냥터")
        self.assertEqual(t4, "🎯 찾는 대상: 사냥터 미탐색 구역 / 출구")

        # 5) 모두 비어 있을 때 기본 문구
        t5 = format_jev_search_target()
        self.assertEqual(t5, "🎯 찾는 대상: 현재 구역 퀘스트·출구 탐색 중")

        # 6) AiDirectionEngine.last_search_target 및 get_search_target_text()
        engine = AiDirectionEngine(enabled=True, interval_sec=30, typesafe_api_key="ts-key")
        self.assertEqual(engine.last_search_target, "")
        # Jev 첫 호출 전에도 인자로 현재 구역/목표를 넘기면 즉시 포맷 반환
        self.assertEqual(
            engine.get_search_target_text(goal_type="맵 입구", goal_target="사냥터", zone_name="그렐우드"),
            "🎯 찾는 대상: [맵 입구] 사냥터",
        )

        # request_judge() 호출 시 last_search_target이 자동 갱신됨
        bgr = self._make_dummy_bgr(1280, 720)
        with patch(
            "ai_direction_guide.urllib.request.urlopen",
            return_value=_FakeHttpResponse(
                {
                    "answers": {
                        "best_direction": {"type": "choice", "choice": "E", "confidence": 0.8},
                        "reason_category": {"type": "choice", "choice": "unexplored", "confidence": 0.7},
                    }
                }
            ),
        ):
            ok = engine.request_judge(
                bgr,
                "오감 농지",
                force=True,
                active_quest="우나의 류트 찾기",
                goal_type="오브젝트",
                goal_target="우나의 류트",
            )
            self.assertTrue(ok)
            self.assertTrue(engine.wait_until_idle(timeout_sec=3.0))

        self.assertIn("[오브젝트] 우나의 류트", engine.last_search_target)
        self.assertEqual(engine.get_search_target_text(), engine.last_search_target)

    def test_overlay_dashboard_and_viewer_dialog_show_jev_search_target(self) -> None:
        """대시보드 AI 가이드 카드(lbl_ai_nav_target)와 큰 지도 팝업(StitchedMapViewerDialog)에 Jev 탐색 대상이 즉시 표시되어야 함."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from overlay_ui import Poe2OverlayWindow

        app = QApplication.instance() or QApplication([])
        win = Poe2OverlayWindow()
        try:
            self.assertTrue(hasattr(win, "lbl_ai_nav_target"))
            win.current_zone_name = "오감 농지"
            win._active_quests = [{"title": "슬픔의 현악기", "objective": "우나의 류트 찾기"}]
            win._refresh_ai_nav_target()
            txt = win.lbl_ai_nav_target.text()
            self.assertTrue(txt.startswith("🎯 찾는 대상:"), f"대시보드 목표 라벨 형식 오류: {txt}")
            self.assertIn("우나의 류트", txt)

            win._open_stitched_map_viewer()
            self.assertIsNotNone(win._stitched_map_dialog)
            self.assertTrue(hasattr(win._stitched_map_dialog, "lbl_target"))
            self.assertIn("우나의 류트", win._stitched_map_dialog.lbl_target.text())
        finally:
            if win._stitched_map_dialog is not None:
                win._stitched_map_dialog.close()
            win._quitting = True
            win.close()
            app.processEvents()

    def test_min_confidence_pct_clamping_and_should_display_direction(self) -> None:
        """clamp_min_confidence_pct() 보정 및 should_display_direction() 판정 검증."""
        from ai_direction_guide import (
            DEFAULT_MIN_CONFIDENCE_PCT,
            clamp_min_confidence_pct,
            should_display_direction,
        )

        self.assertEqual(DEFAULT_MIN_CONFIDENCE_PCT, 10)
        self.assertEqual(clamp_min_confidence_pct(-5), 0)
        self.assertEqual(clamp_min_confidence_pct(0), 0)
        self.assertEqual(clamp_min_confidence_pct(35), 35)
        self.assertEqual(clamp_min_confidence_pct(150), 100)
        self.assertEqual(clamp_min_confidence_pct("bad"), DEFAULT_MIN_CONFIDENCE_PCT)
        self.assertEqual(clamp_min_confidence_pct(None), DEFAULT_MIN_CONFIDENCE_PCT)

        res_18 = DirectionResult(direction="NE", confidence=0.18, reason="미탐색", provider="jev")
        res_30 = DirectionResult(direction="NE", confidence=0.30, reason="미탐색", provider="jev")
        res_none = DirectionResult(direction="NONE", confidence=0.95, reason="", provider="jev")

        self.assertFalse(should_display_direction(None, 10))
        self.assertFalse(should_display_direction(res_none, 0))
        self.assertTrue(should_display_direction(res_18, 10))
        self.assertFalse(should_display_direction(res_18, 30))
        self.assertTrue(should_display_direction(res_30, 30))

        engine = AiDirectionEngine(enabled=True, interval_sec=30, typesafe_api_key="ts-key")
        engine.set_config(True, 30, "ts-key", "", min_confidence_pct=45)
        self.assertEqual(engine.min_confidence_pct, 45)
        self.assertAlmostEqual(engine.min_confidence, 0.45, places=4)

    def test_overlay_spin_min_conf_hides_below_shows_above_and_saves_user_state(self) -> None:
        """대시보드 최소 확률 SpinBox 변경 시 user_state 저장 + 직전 Jev 결과 즉시 재적용(기준 미만 숨김 / 기준 이상 표시)."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from overlay_ui import Poe2OverlayWindow
        from win_utils import WindowRectInfo

        app = QApplication.instance() or QApplication([])
        with patch("overlay_ui.save_user_state") as mock_save:
            win = Poe2OverlayWindow()
            try:
                self.assertTrue(hasattr(win, "spin_ai_nav_min_conf"))
                self.assertEqual(win.spin_ai_nav_min_conf.minimum(), 0)
                self.assertEqual(win.spin_ai_nav_min_conf.maximum(), 100)
                self.assertEqual(win.spin_ai_nav_min_conf.suffix(), "%")

                win.guide_active = True
                win.current_zone_name = "그렐우드"
                win.minimap_stitcher.reset("그렐우드")
                win._last_poe_rect = WindowRectInfo(
                    hwnd=12345,
                    title="Path of Exile 2",
                    class_name="POEWindowClass",
                    left=0,
                    top=0,
                    right=1920,
                    bottom=1080,
                    width=1920,
                    height=1080,
                    is_foreground=True,
                    is_minimized=False,
                )

                res_25 = DirectionResult(direction="NE", confidence=0.25, reason="미탐색 통로", provider="jev")
                with (
                    patch.object(win, "_is_poe2_active_foreground", return_value=True),
                    patch("overlay_ui.get_client_rect_physical", return_value=(0, 0, 1920, 1080)),
                ):
                    # 1) 기준 10%일 때 25% 결과 -> 오버레이 표시 + 지도 TARGET 설정
                    win.spin_ai_nav_min_conf.setValue(10)
                    win._on_ai_direction_result(res_25)
                    self.assertTrue(win.ai_direction_overlay.isVisible())
                    self.assertEqual(win.minimap_stitcher._target_dir, "NE")

                    # 2) 사용자가 기준을 40%로 올림 -> user_state 저장 + 즉시 화살표 숨김 + 지도 TARGET 해제 + 상태 안내
                    win.spin_ai_nav_min_conf.setValue(40)
                    self.assertEqual(win.user_state.get("ai_nav_min_confidence_pct"), 40)
                    self.assertTrue(mock_save.called)
                    self.assertFalse(win.ai_direction_overlay.isVisible())
                    self.assertEqual(win.minimap_stitcher._target_dir, "NONE")
                    self.assertIn("40%", win.lbl_ai_nav_status.text())
                    self.assertIn("미만", win.lbl_ai_nav_status.text())

                    # 3) 사용자가 기준을 다시 20%로 낮춤 -> 직전 25% 결과 즉시 재표시!
                    win.spin_ai_nav_min_conf.setValue(20)
                    self.assertEqual(win.user_state.get("ai_nav_min_confidence_pct"), 20)
                    self.assertTrue(win.ai_direction_overlay.isVisible())
                    self.assertEqual(win.minimap_stitcher._target_dir, "NE")
            finally:
                win._quitting = True
                win.close()
                app.processEvents()

    def test_exploration_context_injected_into_jev_and_gemini_prompts(self) -> None:
        """exploration_context(START/주황 출구/미탐색 안개량 요약)가 Jev state와 프롬프트 규칙에 주입되어야 함."""
        captured = {}

        def _fake_urlopen(req, timeout=15.0):
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeHttpResponse(
                {
                    "answers": {
                        "best_direction": {
                            "type": "choice",
                            "choice": "NE",
                            "confidence": 0.78,
                            "probabilities": {"NE": 0.78, "W": 0.10},
                        },
                        "reason_category": {"type": "choice", "choice": "zone_exit", "confidence": 0.82},
                    }
                }
            )

        ctx_text = "시작 입구(START): W(210px) | 새 구역 입구(주황 문): NE(180px) | 미탐색 안개량 상위: NE 55%, N 30%"
        with patch("ai_direction_guide.urllib.request.urlopen", side_effect=_fake_urlopen):
            res = query_jev_direction(
                "",
                "MAP_B64",
                "그렐우드",
                api_key="ts-key",
                has_stitched_map=True,
                exploration_context=ctx_text,
            )
        self.assertEqual(res.direction, "NE")
        self.assertEqual(captured["body"]["state"].get("exploration_context"), ctx_text)
        instr = captured["body"]["questions"]["best_direction"]["instructions"]
        self.assertIn("START", instr)

    def test_direction_label_rect_never_overlaps_arrow_at_all_angles(self) -> None:
        """0°~345°(15° 간격 전 24개 각도)에서 화살표 사각형(ax±12, ay±12)과 확률 라벨 사각형이 단 1px도 겹치지 않아야 함."""
        import math
        from ai_direction_guide import AiDirectionOverlay, compute_direction_label_rect

        self.assertGreaterEqual(AiDirectionOverlay.OVERLAY_SIZE, 320)
        size = float(AiDirectionOverlay.OVERLAY_SIZE)
        cx, cy = size * 0.5, size * 0.5
        radius = 77.5
        text_w, text_h = 56.0, 18.0

        for deg in range(0, 360, 15):
            rad = math.radians(deg)
            ax = cx + math.cos(rad) * radius
            ay = cy + math.sin(rad) * radius
            a_left, a_top, a_right, a_bottom = ax - 12.0, ay - 12.0, ax + 12.0, ay + 12.0

            l_left, l_top, l_right, l_bottom = compute_direction_label_rect(
                cx, cy, radius, float(deg), text_w, text_h, size, size
            )
            self.assertGreaterEqual(l_left, 0.0)
            self.assertGreaterEqual(l_top, 0.0)
            self.assertLessEqual(l_right, size)
            self.assertLessEqual(l_bottom, size)
            overlaps = not (
                l_right <= a_left or l_left >= a_right or l_bottom <= a_top or l_top >= a_bottom
            )
            self.assertFalse(
                overlaps,
                f"각도 {deg}°에서 화살표({a_left:.1f},{a_top:.1f},{a_right:.1f},{a_bottom:.1f})와 "
                f"라벨({l_left:.1f},{l_top:.1f},{l_right:.1f},{l_bottom:.1f})이 겹침",
            )

    def test_gemini_endpoint_routing_thinking_budget_cost_and_provider_priority(self) -> None:
        """AQ. Vertex AI Express vs AIza AI Studio 엔드포인트 분기, thinkingBudget=0, 미니맵 단독, 비용 계산, provider_mode 우선순위 검증."""
        from ai_direction_guide import (
            AI_NAV_PROVIDERS,
            build_gemini_vision_endpoint,
            normalize_ai_nav_provider,
        )

        # 1) AQ. 키와 AIza 키 모두 실측 200 OK인 generativelanguage.googleapis.com 엔드포인트 사용
        ep_aq = build_gemini_vision_endpoint("gemini-flash-latest", "AQ.Ab8RN6TestKey")
        self.assertTrue(
            ep_aq.startswith("https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent?key=")
        )
        ep_aiza = build_gemini_vision_endpoint("gemini-flash-lite-latest", "AIzaSyTestKey123")
        self.assertTrue(
            ep_aiza.startswith("https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-lite-latest:generateContent?key=")
        )

        # 2) provider 정규화
        self.assertEqual(len(AI_NAV_PROVIDERS), 3)
        self.assertEqual(normalize_ai_nav_provider("gemini_flash"), "gemini_flash")
        self.assertEqual(normalize_ai_nav_provider("gemini_flash_lite"), "gemini_flash_lite")
        self.assertEqual(normalize_ai_nav_provider("jev"), "jev")
        self.assertEqual(normalize_ai_nav_provider("unknown", default="gemini_flash"), "gemini_flash")

        # 3) query_gemini_vision_direction: thinkingBudget=0 + 미니맵 단독(screen_jpg_b64="") + usageMetadata 비용 계산
        captured_urls = []
        captured_bodies = []

        def _fake_gemini(req, timeout=20.0):
            captured_urls.append(getattr(req, "full_url", str(req)))
            captured_bodies.append(json.loads(req.data.decode("utf-8")))
            return _FakeHttpResponse(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {"direction": "SE", "confidence": 0.88, "reason": "남동쪽 안개 출구"}
                                        )
                                    }
                                ]
                            }
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 1000,
                        "candidatesTokenCount": 40,
                    },
                }
            )

        with patch("ai_direction_guide.urllib.request.urlopen", side_effect=_fake_gemini):
            res = query_gemini_vision_direction(
                "",
                "MINIMAP_ONLY_B64",
                "오검 농지",
                api_key="AQ.Ab8TestVertex",
                has_stitched_map=False,
                model="gemini-flash-latest",
            )
            # Flash-Lite 호출 시에는 thinkingConfig를 생략해야 HTTP 400이 안 남!
            query_gemini_vision_direction(
                "",
                "MINIMAP_ONLY_B64",
                "오검 농지",
                api_key="AQ.Ab8TestVertex",
                has_stitched_map=False,
                model="gemini-flash-lite-latest",
            )
        self.assertIn("generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent", captured_urls[0])
        self.assertEqual(captured_bodies[0]["contents"][0].get("role"), "user")
        gen_cfg = captured_bodies[0]["generationConfig"]
        self.assertEqual(gen_cfg.get("thinkingConfig"), {"thinkingBudget": 0})
        self.assertIn("generativelanguage.googleapis.com/v1beta/models/gemini-flash-lite-latest:generateContent", captured_urls[1])
        self.assertNotIn("thinkingConfig", captured_bodies[1]["generationConfig"], "lite 모델에는 thinkingConfig를 생략해야 함")
        parts = captured_bodies[0]["contents"][0]["parts"]
        # screen_jpg_b64가 비어 있으면 텍스트 1개 + 미니맵 이미지 1개만 전송
        self.assertEqual(len(parts), 2)
        self.assertEqual(res.direction, "SE")
        self.assertEqual(res.provider, "gemini")
        self.assertEqual(res.input_tokens, 1000)
        # Flash: (1000 * 0.30 + 40 * 2.50) / 1_000_000 = 0.0004
        self.assertAlmostEqual(res.cost_usd, 0.0004, places=6)

        # 4) AiDirectionEngine provider_mode="gemini_flash" -> Jev 키가 같이 있어도 Gemini 1순위 호출!
        called_endpoints = []

        def _fake_both(req, timeout=20.0):
            url = getattr(req, "full_url", str(req))
            called_endpoints.append(url)
            return _fake_gemini(req, timeout=timeout)

        results = []
        engine = AiDirectionEngine(
            enabled=True,
            interval_sec=30,
            typesafe_api_key="ts-key-ignored-when-gemini-first",
            gemini_api_key="AQ.Ab8PrimaryKey",
            provider_mode="gemini_flash",
            on_result=results.append,
        )
        bgr = self._make_dummy_bgr(1280, 720)
        with patch("ai_direction_guide.urllib.request.urlopen", side_effect=_fake_both):
            self.assertTrue(engine.request_judge(bgr, "오검 농지", force=True))
            self.assertTrue(engine.wait_until_idle(timeout_sec=3.0))
        self.assertEqual(len(called_endpoints), 1)
        self.assertIn("generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent", called_endpoints[0])
        self.assertEqual(results[0].provider, "gemini")

        # 5) quest_panel_jpg_b64 첨부 시 이미지 2장(미니맵 + 우측 퀘스트 목록 크롭) 전송 + JSON target -> resolved_target 파싱
        captured_q_bodies = []

        def _fake_gemini_with_quest_img(req, timeout=20.0):
            captured_q_bodies.append(json.loads(req.data.decode("utf-8")))
            return _FakeHttpResponse(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {
                                                "direction": "N",
                                                "confidence": 0.91,
                                                "reason": "북쪽 의식 제단",
                                                "target": "의식 제단",
                                            }
                                        )
                                    }
                                ]
                            }
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 1400, "candidatesTokenCount": 50},
                }
            )

        with patch("ai_direction_guide.urllib.request.urlopen", side_effect=_fake_gemini_with_quest_img):
            res_q = query_gemini_vision_direction(
                "",
                "MINIMAP_B64",
                "프레이쏜",
                api_key="AQ.Ab8QuestImg",
                has_stitched_map=True,
                quest_panel_jpg_b64="QUEST_PANEL_B64",
            )
        q_parts = captured_q_bodies[0]["contents"][0]["parts"]
        img_parts = [p for p in q_parts if "inline_data" in p]
        self.assertEqual(len(img_parts), 2, "미니맵 + 우측 퀘스트 목록 크롭 이미지 2장이 함께 전송되어야 함")
        self.assertEqual(img_parts[0]["inline_data"]["data"], "MINIMAP_B64")
        self.assertEqual(img_parts[1]["inline_data"]["data"], "QUEST_PANEL_B64")
        self.assertEqual(res_q.resolved_target, "의식 제단")

    def test_overlay_combo_ai_nav_provider_defaults_saves_and_switches(self) -> None:
        """대시보드 combo_ai_nav_provider가 dubbing_api_key 유무에 따라 기본 선택되고 변경 시 user_state 및 엔진에 즉시 반영되어야 함."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from overlay_ui import Poe2OverlayWindow

        app = QApplication.instance() or QApplication([])
        # dubbing_api_key가 이미 있고 ai_nav_provider 미설정 시 자동으로 gemini_flash 선택
        fake_state = {"dubbing_api_key": "AQ.Ab8ExistingKey"}
        with (
            patch("overlay_ui.load_user_state", return_value=fake_state),
            patch("overlay_ui.save_user_state") as mock_save,
        ):
            win = Poe2OverlayWindow()
            try:
                self.assertTrue(hasattr(win, "combo_ai_nav_provider"))
                self.assertEqual(win.combo_ai_nav_provider.currentData(), "gemini_flash")
                self.assertEqual(win.ai_direction_engine.provider_mode, "gemini_flash")

                # Flash-Lite로 전환 -> user_state 저장 + 엔진 즉시 반영
                idx_lite = win.combo_ai_nav_provider.findData("gemini_flash_lite")
                self.assertGreaterEqual(idx_lite, 0)
                win.combo_ai_nav_provider.setCurrentIndex(idx_lite)
                self.assertEqual(win.user_state.get("ai_nav_provider"), "gemini_flash_lite")
                self.assertEqual(win.ai_direction_engine.provider_mode, "gemini_flash_lite")
                self.assertTrue(mock_save.called)

                # Jev로 전환 -> user_state 저장 + 엔진 즉시 반영
                idx_jev = win.combo_ai_nav_provider.findData("jev")
                self.assertGreaterEqual(idx_jev, 0)
                win.combo_ai_nav_provider.setCurrentIndex(idx_jev)
                self.assertEqual(win.user_state.get("ai_nav_provider"), "jev")
                self.assertEqual(win.ai_direction_engine.provider_mode, "jev")
            finally:
                win._quitting = True
                win.close()
                app.processEvents()

    def test_is_town_zone_whitelist_matches_all_poe2_towns_and_hideouts_only(self) -> None:
        """is_town_zone()은 POE2 실제 마을·은신처 화이트리스트만 True를 반환하고 '오검 마을' 등 사냥터는 False여야 함."""
        from ai_direction_guide import is_town_zone

        for town in (
            "클리어펠 야영지",
            "Clearfell Encampment",
            "아르두라 카라반",
            "아르두라 대상",
            "The Ardura Caravan",
            "지구라트 야영지",
            "Ziggurat Encampment",
            "킹스마치",
            "Kingsmarch",
            "지구라트 피난처",
            "The Ziggurat Refuge",
            "해안 은신처",
            "Shoreline Hideout",
        ):
            self.assertTrue(is_town_zone(town), f"마을/은신처로 판정되어야 함: {town}")

        for field in (
            "오검 마을",
            "Ogham Village",
            "사냥터",
            "오검 농지",
            "그렐우드",
            "붉은 계곡",
            "프레이쏜",
        ):
            self.assertFalse(is_town_zone(field), f"사냥터를 마을로 오인함: {field}")

    def test_arrival_hides_overlay_and_recalls_after_arrival_delay_sec_and_spinbox_widths(self) -> None:
        """목적지 근처 도달 시 화살표 자동 숨김 + arrival_recall_sec(기본 5초) 경과 시 재호출 + 3초 경과 시 차단 + 스핀박스 폭/저장 검증."""
        from ai_direction_guide import DEFAULT_ARRIVAL_RECALL_SEC, clamp_arrival_recall_sec
        from minimap_stitcher import MinimapStitcher

        self.assertEqual(DEFAULT_ARRIVAL_RECALL_SEC, 5)
        self.assertEqual(clamp_arrival_recall_sec(0), 1)
        self.assertEqual(clamp_arrival_recall_sec(99), 60)

        # 1) MinimapStitcher.is_near_target 거리 판정
        st = MinimapStitcher()
        st._target_dir = "E"
        st._target_conf = 0.85
        st._target_world_pos = (st.pos_x + 50.0, st.pos_y)
        self.assertAlmostEqual(st.get_target_distance_px(), 50.0, places=1)
        self.assertTrue(st.is_near_target(70.0))
        st._target_world_pos = (st.pos_x + 120.0, st.pos_y)
        self.assertFalse(st.is_near_target(70.0))

        # 2) near_target=True일 때 3초 경과 -> 차단, 5초 경과 -> interval=30초여도 즉시 재호출!
        calls = []

        def _fake_call(req, timeout=20.0):
            calls.append(getattr(req, "full_url", str(req)))
            return _FakeHttpResponse(
                {
                    "answers": {
                        "best_direction": {"type": "choice", "choice": "E", "confidence": 0.85},
                        "reason_category": {"type": "choice", "choice": "unexplored", "confidence": 0.8},
                    }
                }
            )

        eng = AiDirectionEngine(
            enabled=True,
            interval_sec=30,
            typesafe_api_key="ts-key",
            arrival_recall_sec=5,
        )
        bgr = self._make_dummy_bgr(1280, 720)
        with patch("ai_direction_guide.urllib.request.urlopen", side_effect=_fake_call):
            eng._last_req_ts = 100.0
            # 3초 경과 -> 차단
            self.assertFalse(eng.request_judge(bgr, "오검 농지", near_target=True, now=103.0))
            self.assertEqual(len(calls), 0)
            # 5초 경과 -> 즉시 재호출 허용
            self.assertTrue(eng.request_judge(bgr, "오검 농지", near_target=True, now=105.0))
            self.assertTrue(eng.wait_until_idle(timeout_sec=3.0))
            self.assertEqual(len(calls), 1)

        # 3) overlay_ui: 목적지 도달 시 화살표 자동 숨김 + spin_ai_nav_arrival_delay 저장 + 3개 스핀박스 폭 >= 96px
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from overlay_ui import Poe2OverlayWindow

        app = QApplication.instance() or QApplication([])
        win = Poe2OverlayWindow()
        try:
            self.assertGreaterEqual(win.spin_ai_nav_interval.minimumWidth(), 96)
            self.assertGreaterEqual(win.spin_ai_nav_min_conf.minimumWidth(), 96)
            self.assertGreaterEqual(win.spin_ai_nav_arrival_delay.minimumWidth(), 96)

            with patch("overlay_ui.save_user_state") as mock_save:
                win.spin_ai_nav_arrival_delay.setValue(8)
                self.assertEqual(win.user_state.get("ai_nav_arrival_delay_sec"), 8)
                self.assertEqual(win.ai_direction_engine.arrival_recall_sec, 8)
                self.assertTrue(mock_save.called)

            # 목적지 근처 도달 시 화살표 즉시 자동 숨김
            win.ai_nav_enabled = True
            win.ai_direction_overlay.show()
            win.minimap_stitcher._target_dir = "E"
            win.minimap_stitcher._target_conf = 0.85
            win.minimap_stitcher._target_world_pos = (win.minimap_stitcher.pos_x + 30.0, win.minimap_stitcher.pos_y)
            with patch.object(win, "_poll_ai_direction") as mock_poll:
                win._sync_live_target_arrow()
                self.assertFalse(win.ai_direction_overlay.isVisible(), "목적지 근처 도달 시 화살표가 자동 숨김되어야 함")
                mock_poll.assert_called_once()
        finally:
            win._quitting = True
            win.close()
            app.processEvents()

    def test_overlay_no_wheel_change_filter_blocks_wheel_on_combo_spin_slider(self) -> None:
        """앱 전체 QComboBox·QSpinBox·QSlider에 마우스 휠 이벤트를 보내도 값이 전혀 바뀌지 않아야 함."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtCore, QtGui, QtWidgets
        from overlay_ui import Poe2OverlayWindow

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        with (
            patch("overlay_ui.load_user_state", return_value={}),
            patch("overlay_ui.save_user_state"),
        ):
            win = Poe2OverlayWindow()
            try:
                self.assertTrue(hasattr(win, "_no_wheel_filter"))

                def _send_wheel(w: QtWidgets.QWidget) -> None:
                    ev = QtGui.QWheelEvent(
                        QtCore.QPointF(10.0, 10.0),
                        QtCore.QPointF(10.0, 10.0),
                        QtCore.QPoint(0, 0),
                        QtCore.QPoint(0, 120),
                        QtCore.Qt.MouseButton.NoButton,
                        QtCore.Qt.KeyboardModifier.NoModifier,
                        QtCore.Qt.ScrollPhase.NoScrollPhase,
                        False,
                    )
                    app.sendEvent(w, ev)

                before_combo = win.combo_ai_nav_provider.currentIndex()
                _send_wheel(win.combo_ai_nav_provider)
                self.assertEqual(win.combo_ai_nav_provider.currentIndex(), before_combo)

                before_spin = win.spin_ai_nav_interval.value()
                _send_wheel(win.spin_ai_nav_interval)
                self.assertEqual(win.spin_ai_nav_interval.value(), before_spin)

                before_conf = win.spin_ai_nav_min_conf.value()
                _send_wheel(win.spin_ai_nav_min_conf)
                self.assertEqual(win.spin_ai_nav_min_conf.value(), before_conf)

                for sl in win.findChildren(QtWidgets.QSlider):
                    before_sl = sl.value()
                    _send_wheel(sl)
                    self.assertEqual(sl.value(), before_sl)
            finally:
                win._quitting = True
                win.close()
                app.processEvents()

    def test_ardura_caravan_korean_spelling_variants_recognized_as_town(self) -> None:
        """액트2 마을 표기 '아르듀라 카라반'·'아르듀라 대상' 및 기존 '아르두라' 변형 모두 마을로 판정되어야 함."""
        from ai_direction_guide import is_town_zone

        for name in ("아르듀라 카라반", "아르듀라 대상", "아르두라 카라반", "아르두라 대상"):
            self.assertTrue(is_town_zone(name), f"{name}이 마을(is_town_zone=True)로 판정되지 않음")

    def test_min_confidence_change_immediately_clears_low_conf_target_and_arrow(self) -> None:
        """최소 확률(%)을 현재 TARGET 신뢰도보다 높이면 기존 TARGET·화살표가 즉시 제거되고 _sync_live_target_arrow도 숨겨야 함."""
        import data_loader
        from pathlib import Path
        from PySide6 import QtWidgets
        from overlay_ui import Poe2OverlayWindow

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        # 1) conftest.py APPDATA 격리 확인: 실제 사용자 AppData\Roaming\Poe2Guide를 건드리지 않아야 함
        real_user_state = Path.home() / "AppData" / "Roaming" / "Poe2Guide" / "user_state.json"
        self.assertNotEqual(
            Path(data_loader.STATE_FILE).resolve(),
            real_user_state.resolve(),
            "pytest 실행 중 data_loader.STATE_FILE이 실제 사용자 user_state.json을 가리키면 안 됨",
        )

        win = Poe2OverlayWindow()
        try:
            win.spin_ai_nav_min_conf.setValue(20)
            win.minimap_stitcher.set_predicted_direction("NE", 0.35)
            win.ai_direction_overlay.show()
            app.processEvents()
            self.assertTrue(win.ai_direction_overlay.isVisible())

            # 최소 확률을 50%로 올리면 35% TARGET 및 화살표 즉시 제거!
            win.spin_ai_nav_min_conf.setValue(50)
            app.processEvents()
            self.assertEqual(win.minimap_stitcher._target_dir, "NONE")
            self.assertEqual(win.minimap_stitcher._target_conf, 0.0)
            self.assertFalse(win.ai_direction_overlay.isVisible())

            # _sync_live_target_arrow() 가드 검증: 낮은 신뢰도 TARGET이 남아있어도 화살표 숨김
            win.minimap_stitcher.set_predicted_direction("E", 0.30)
            win.ai_direction_overlay.show()
            app.processEvents()
            win._sync_live_target_arrow(allow_arrival_poll=False)
            self.assertFalse(win.ai_direction_overlay.isVisible())
        finally:
            win._quitting = True
            win.close()
            app.processEvents()

    def test_ai_nav_provider_display_name_in_status_and_result(self) -> None:
        """엔진별 표시명(Gemini Flash / Gemini Flash-Lite / Jev)이 분석 중 상태와 결과 상태바에 정확히 반영되어야 함."""
        from ai_direction_guide import AiDirectionEngine, get_ai_nav_provider_display_name
        from PySide6 import QtWidgets
        from overlay_ui import Poe2OverlayWindow

        self.assertEqual(get_ai_nav_provider_display_name("gemini_flash"), "Gemini Flash")
        self.assertEqual(get_ai_nav_provider_display_name("gemini_flash_lite"), "Gemini Flash-Lite")
        self.assertEqual(get_ai_nav_provider_display_name("jev"), "Jev")
        self.assertEqual(get_ai_nav_provider_display_name("unknown"), "Jev")

        eng = AiDirectionEngine()
        eng.set_config(True, 15, "", "dummy_key", provider_mode="gemini_flash")
        eng._in_flight = True
        txt_gf, rem_gf = eng.get_next_call_status()
        self.assertEqual(txt_gf, "🔄 Gemini Flash 분석 중...")
        self.assertEqual(rem_gf, 0)

        eng.set_config(True, 15, "", "dummy_key", provider_mode="gemini_flash_lite")
        txt_gfl, _ = eng.get_next_call_status()
        self.assertEqual(txt_gfl, "🔄 Gemini Flash-Lite 분석 중...")

        eng.set_config(True, 15, "dummy_ts", "", provider_mode="jev")
        txt_jev, _ = eng.get_next_call_status()
        self.assertEqual(txt_jev, "🔄 Jev 분석 중...")

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        with patch("overlay_ui.save_user_state"):
            win = Poe2OverlayWindow()
            try:
                win.ai_nav_provider = "gemini_flash"
                win.ai_nav_min_confidence_pct = 20
                win._on_ai_direction_result(
                    DirectionResult(
                        direction="NE",
                        confidence=0.82,
                        reason="열린 길",
                        provider="gemini_flash",
                    )
                )
                self.assertIn("🧭 Gemini Flash 결과:", win.lbl_ai_nav_status.text())
            finally:
                win._quitting = True
                win.close()
                app.processEvents()


if __name__ == "__main__":
    unittest.main()
