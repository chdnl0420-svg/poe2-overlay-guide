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

    def test_legacy_keys_do_not_activate_a_provider(self):
        with patch.dict(os.environ,{"GEMINI_API_KEY":"unused","TYPESAFE_API_KEY":"unused"}):
            engine=AiDirectionEngine()
            self.assertEqual(engine.provider_mode,"local")
            self.assertFalse(engine.request_judge(self._make_dummy_bgr()))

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
        engine.set_config(True, 2)
        self.assertEqual(engine.interval_sec, 5)
        engine.set_config(True, 300)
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

    def test_local_direction_no_external_provider(self):
        import ai_direction_guide as guide
        self.assertFalse(hasattr(guide,"query_jev_direction"))
        self.assertFalse(hasattr(guide,"query_gemini_vision_direction"))
        self.assertEqual(guide.get_ai_nav_provider_display_name("gemini_flash"),"로컬 BFS")

    def test_local_direction_rejects_blocked_and_missing_map(self):
        for used,blocked in ((True,["E"]),(False,[])):
            results=[]
            engine=AiDirectionEngine(enabled=True,on_result=results.append)
            with patch("play_runtime.poe2_local_reflex_bot.choose_bfs_frontier_direction_from_map_bgr",return_value=(2,"E",1,0,{"renderInfo":{"usedTabRidge":used}})):
                self.assertTrue(engine.request_judge(self._make_dummy_bgr(),blocked_directions=blocked))
                self.assertTrue(engine.wait_until_idle())
                self.assertEqual(results[0].direction,"NONE")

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

        def _local(*args,**kwargs):
            api_calls.append(kwargs["zone_name"])
            return 1,"NE",1,-1,{"renderInfo":{"usedTabRidge":True}}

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
            on_result=results.append,
            on_status=statuses.append,
        )

        with patch("play_runtime.poe2_local_reflex_bot.choose_bfs_frontier_direction_from_map_bgr",side_effect=_local):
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

    def test_engine_next_call_status_countdown_busy_disabled_and_stationary(self) -> None:
        """AiDirectionEngine.get_next_call_status()가 비활성/분석 중/쿨다운 카운트다운/이동 대기 상태를 정확히 반환해야 함."""
        engine = AiDirectionEngine(enabled=False, interval_sec=30)
        txt, rem = engine.get_next_call_status(now=100.0)
        self.assertIn("꺼짐", txt)
        self.assertIsNone(rem)

        engine.set_config(enabled=True, interval_sec=30)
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
        engine = AiDirectionEngine(enabled=True, interval_sec=30)
        self.assertEqual(engine.last_search_target, "")
        # Jev 첫 호출 전에도 인자로 현재 구역/목표를 넘기면 즉시 포맷 반환
        self.assertEqual(
            engine.get_search_target_text(goal_type="맵 입구", goal_target="사냥터", zone_name="그렐우드"),
            "🎯 찾는 대상: [맵 입구] 사냥터",
        )

        # request_judge() 호출 시 last_search_target이 자동 갱신됨
        bgr = self._make_dummy_bgr(1280, 720)
        with patch("play_runtime.poe2_local_reflex_bot.choose_bfs_frontier_direction_from_map_bgr",return_value=None):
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

        engine = AiDirectionEngine(enabled=True, interval_sec=30)
        engine.set_config(True, 30, min_confidence_pct=45)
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

    def test_no_api_fields_in_dashboard(self):
        from overlay_ui import Poe2OverlayWindow
        win=Poe2OverlayWindow()
        try:
            self.assertFalse(hasattr(win,"combo_ai_nav_provider"))
            self.assertFalse(hasattr(win,"txt_dub_api_key"))
            self.assertFalse(hasattr(win,"txt_typesafe_api_key"))
            self.assertEqual(win.ai_direction_engine.provider_mode,"local")
        finally:
            win._quitting=True
            win.close()
            self._app.processEvents()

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

        def _fake_call(*args,**kwargs):
            calls.append(kwargs)
            return None

        eng = AiDirectionEngine(
            enabled=True,
            interval_sec=30,
            arrival_recall_sec=5,
        )
        bgr = self._make_dummy_bgr(1280, 720)
        with patch("play_runtime.poe2_local_reflex_bot.choose_bfs_frontier_direction_from_map_bgr", side_effect=_fake_call):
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
            for tname in ("poe_timer", "ai_nav_timer", "log_timer"):
                if hasattr(win, tname):
                    getattr(win, tname).stop()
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

    def test_local_status_during_detection(self):
        engine=AiDirectionEngine(enabled=True)
        engine._in_flight=True
        self.assertIn("로컬 BFS",engine.get_next_call_status()[0])


if __name__ == "__main__":
    unittest.main()
