"""13종 POE2 인게임 UI 배너 템플릿 자동 감시(`ui_header_detector.py`) 및 `overlay_ui.py` 연동 단위 테스트."""
from __future__ import annotations

import os
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEMPLATE_DIR = ROOT / "data" / "ui_templates"


def test_template_batch_uses_contents_and_ratio_not_reused_dictionary_id():
    import ui_header_detector as h
    templates={"label":np.zeros((100,140),np.uint8)}
    first=h._scaled_templates(templates,[.8],.5)
    assert first is h._scaled_templates(templates,[.8],.5)
    assert first[0][2][0][1].shape==(40,56)
    templates["label"][:]=230
    second=h._scaled_templates(templates,[.8],.5)
    assert int(second[0][2][0][0].mean())==230
    assert not np.any(first[0][2][0][0])
    third=h._scaled_templates(templates,[.8],.25)
    assert third[0][2][0][1].shape==(20,28)
    assert not third[0][2][0][1].flags.writeable


def test_template_batches_are_stable_across_parallel_resolutions():
    import ui_header_detector as h
    from concurrent.futures import ThreadPoolExecutor
    def run(i):
        template=np.full((32,60),i%7,np.uint8)
        _,source,levels=h._scaled_templates({"label":template},[.5,1.],.5)[0]
        return (int(source[0,0]),int(levels[0][0].max()),int(levels[1][1].min()))
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(run,range(96)))==[(i%7,)*3 for i in range(96)]


def test_distributed_color_noise_skips_full_template_matching(monkeypatch):
    import ui_header_detector as headers
    frame = _make_dark_frame(960, 576)
    frame[:120:8, ::8] = (35, 154, 210)
    calls = []
    match = cv2.matchTemplate
    def counted(*args):
        calls.append(True)
        return match(*args)
    monkeypatch.setattr(cv2, "matchTemplate", counted)
    assert not headers.detect_ui_headers(frame).visible_panels
    assert not calls


def test_color_shortcut_retains_exact_quarter_at_all_alignments():
    import ui_header_detector as headers
    for width, height in ((60, 8), (120, 24), (192, 46)):
        for x in range(4):
            for y in range(4):
                pixels = np.zeros((y + height, x + width), np.uint8)
                pixels[y:, x::4] = 255
                assert headers._possible_banner(headers._banner_integral(pixels), width, height)
                pixels[y, x] = 0
                assert not headers._possible_banner(headers._banner_integral(pixels), width, height)


def test_multiple_safety_checks_share_only_the_unchanged_current_frame(monkeypatch):
    import ui_header_detector as headers
    frame=_make_dark_frame(960,576)
    calls=[]
    def templates():
        calls.append(True)
        return {}
    monkeypatch.setattr(headers,"load_ui_templates",templates)
    with headers.frame_headers(frame):
        assert not calls
        headers.detect_ui_headers(frame).visible_panels.add("changed")
        assert not headers.detect_ui_headers(frame).visible_panels
        assert len(calls)==1
        headers.detect_ui_headers(frame.copy())
        headers.detect_ui_headers(frame,threshold=.8)
        frame[60,100]=220
        headers.detect_ui_headers(frame)
        assert len(calls)==4
    headers.detect_ui_headers(frame)
    assert len(calls)==5


def _make_dark_frame(w: int = 1920, h: int = 1080) -> np.ndarray:
    rng = np.random.default_rng(42)
    frame = rng.integers(8, 26, size=(h, w, 3), dtype=np.uint8)
    return frame


def _paste_template(frame: np.ndarray, tpl_path: Path, x: int, y: int, scale: float = 1.0) -> None:
    tpl = cv2.imread(str(tpl_path), cv2.IMREAD_COLOR)
    assert tpl is not None, f"템플릿 로드 실패: {tpl_path}"
    if abs(scale - 1.0) > 1e-3:
        nw = max(4, int(round(tpl.shape[1] * scale)))
        nh = max(4, int(round(tpl.shape[0] * scale)))
        tpl = cv2.resize(tpl, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    th, tw = tpl.shape[:2]
    frame[y : y + th, x : x + tw] = tpl


class TestUiHeaderDetector(unittest.TestCase):
    def test_load_all_13_templates_and_empty_dark_frame(self) -> None:
        from ui_header_detector import detect_ui_headers, load_ui_templates

        templates = load_ui_templates()
        self.assertEqual(len(templates), 14, f"14종 템플릿 로드 실패: {sorted(templates.keys())}")

        blank = _make_dark_frame(1920, 1080)
        t0 = time.perf_counter()
        state = detect_ui_headers(blank, templates=templates)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(state.visible_panels, set())
        self.assertEqual(state.gem_cutting_mode, "")
        self.assertFalse(state.pause_minimap)
        self.assertLess(elapsed_ms, 80.0, f"빈 프레임 감지 지연 과다: {elapsed_ms:.1f}ms")

    def test_single_panels_zero_cross_confusion(self) -> None:
        from ui_header_detector import detect_ui_headers, load_ui_templates

        templates = load_ui_templates()
        cases = [
            ("skills", "header_skills.png", 180, 32, False),
            ("inventory", "header_inventory.png", 1250, 32, True),
            ("stash", "header_stash.png", 180, 36, False),
            ("passive", "header_passive.png", 760, 28, True),
            ("waypoint", "header_waypoint.png", 770, 30, True),
            ("world", "header_world.png", 810, 26, True),
            ("options", "header_options.png", 720, 32, True),
            ("social", "header_social.png", 750, 32, True),
            ("challenges", "header_challenges.png", 750, 32, True),
        ]
        for expected_key, fname, x, y, expected_pause in cases:
            frame = _make_dark_frame(1920, 1080)
            _paste_template(frame, TEMPLATE_DIR / fname, x, y)
            state = detect_ui_headers(frame, templates=templates)
            self.assertEqual(
                state.visible_panels,
                {expected_key},
                f"{expected_key} 단독 프레임 오탐/누락: got={state.visible_panels}, scores={state.scores}",
            )
            self.assertEqual(state.pause_minimap, expected_pause, f"{expected_key} pause_minimap 불일치")

    def test_dual_left_right_panels_detected_simultaneously(self) -> None:
        from ui_header_detector import detect_ui_headers, load_ui_templates

        templates = load_ui_templates()

        # 1) 스킬(좌) + 소지품창(우) 동시 오픈
        f1 = _make_dark_frame(1920, 1080)
        _paste_template(f1, TEMPLATE_DIR / "header_skills.png", 180, 30)
        _paste_template(f1, TEMPLATE_DIR / "header_inventory.png", 1260, 30)
        s1 = detect_ui_headers(f1, templates=templates)
        self.assertEqual(s1.visible_panels, {"skills", "inventory"})
        self.assertTrue(s1.pause_minimap)

        # 2) 보관함(좌) + 소지품창(우) 동시 오픈
        f2 = _make_dark_frame(1920, 1080)
        _paste_template(f2, TEMPLATE_DIR / "header_stash.png", 180, 36)
        _paste_template(f2, TEMPLATE_DIR / "header_inventory.png", 1260, 30)
        s2 = detect_ui_headers(f2, templates=templates)
        self.assertEqual(s2.visible_panels, {"stash", "inventory"})
        self.assertTrue(s2.pause_minimap)

    def test_gem_cutting_3_modes_distinguished_accurately(self) -> None:
        from ui_header_detector import detect_ui_headers, load_ui_templates

        templates = load_ui_templates()
        mode_cases = [
            ("gem_cutting_skill", "header_gem_cutting_skill.png", "skill"),
            ("gem_cutting_support", "header_gem_cutting_support.png", "support"),
            ("gem_cutting_spirit", "header_gem_cutting_spirit.png", "spirit"),
        ]
        for key, fname, expected_mode in mode_cases:
            frame = _make_dark_frame(1920, 1080)
            _paste_template(frame, TEMPLATE_DIR / fname, 780, 26)
            state = detect_ui_headers(frame, templates=templates)
            self.assertIn("gem_cutting", state.visible_panels, f"{key}에서 gem_cutting 누락: {state}")
            self.assertIn(key, state.visible_panels, f"{key} 누락: {state}")
            self.assertEqual(state.gem_cutting_mode, expected_mode, f"{key} 모드 불일치: {state}")
            self.assertTrue(state.pause_minimap)

    def test_multiscale_1440p_detection(self) -> None:
        from ui_header_detector import detect_ui_headers, load_ui_templates

        templates = load_ui_templates()
        scale = 1440.0 / 1080.0
        frame = _make_dark_frame(2560, 1440)
        _paste_template(frame, TEMPLATE_DIR / "header_skills.png", 240, 40, scale=scale)
        state = detect_ui_headers(frame, templates=templates)
        self.assertIn("skills", state.visible_panels, f"1440p 멀티스케일 skills 감지 실패: {state}")

    def test_overlay_ui_syncs_with_screen_headers_without_blind_g_toggle(self) -> None:
        """G 키가 블라인드 토글하지 않고 실제 화면 배너 감지에 따라 SkillLinksOverlay·미니맵 일시정지가 동기화되어야 함."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from overlay_ui import Poe2OverlayWindow
        from win_utils import WindowRectInfo

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        win = Poe2OverlayWindow()
        try:
            win.guide_active = True
            win.show_ingame_ui_overlays = True
            win.current_zone_name = "그렐우드"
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

            # 1) G 키 입력 시 블라인드 토글로 즉시 표시되지 않음 (화면 감지 예약만 수행)
            with patch("overlay_ui.QtCore.QTimer.singleShot") as mock_shot:
                win._handle_hotkey("G", poe_fg=True)
                self.assertFalse(
                    win.skill_links_overlay.isVisible(),
                    "G 키가 블라인드 토글로 SkillLinksOverlay를 즉시 켜면 안 됨",
                )
                self.assertTrue(mock_shot.called, "G 키 입력 시 화면 감시 singleShot이 예약되어야 함")

            # 2) 실제 화면에 '스킬' 배너가 보이면 즉시 SkillLinksOverlay 자동 표시
            skills_frame = _make_dark_frame(1920, 1080)
            _paste_template(skills_frame, TEMPLATE_DIR / "header_skills.png", 180, 30)
            with (
                patch("overlay_ui.get_client_rect_physical", return_value=(0, 0, 1920, 1080)),
                patch("overlay_ui.capture_rect_physical_bgr", return_value=skills_frame),
                patch.object(win, "_is_poe2_active_foreground", return_value=True),
            ):
                win._poll_ui_headers()
            self.assertTrue(win.skill_links_overlay.isVisible(), "skills 배너 감지 시 SkillLinksOverlay가 자동 표시되어야 함")

            # 3) '스킬' 배너가 사라진 빈 화면 -> 자동 숨김
            blank_frame = _make_dark_frame(1920, 1080)
            with (
                patch("overlay_ui.get_client_rect_physical", return_value=(0, 0, 1920, 1080)),
                patch("overlay_ui.capture_rect_physical_bgr", return_value=blank_frame),
                patch.object(win, "_is_poe2_active_foreground", return_value=True),
            ):
                win._poll_ui_headers()
                win._poll_ui_headers()
            self.assertFalse(win.skill_links_overlay.isVisible(), "skills 배너가 사라지면 SkillLinksOverlay가 자동 숨겨져야 함")

            # 4) '세계(world)' 배너가 보이면 pause_minimap=True -> minimap_stitcher.update 차단 + ai_direction_overlay 숨김
            world_frame = _make_dark_frame(1920, 1080)
            _paste_template(world_frame, TEMPLATE_DIR / "header_world.png", 810, 26)
            win.ai_direction_overlay.show()
            with (
                patch("overlay_ui.get_client_rect_physical", return_value=(0, 0, 1920, 1080)),
                patch("overlay_ui.capture_rect_physical_bgr", return_value=world_frame),
                patch.object(win, "_is_poe2_active_foreground", return_value=True),
                patch.object(win.minimap_stitcher, "update") as mock_stitch,
            ):
                win._poll_ui_headers()
            self.assertFalse(mock_stitch.called, "world UI 열림 시 미니맵 스티칭이 일시정지되어야 함")
            self.assertFalse(win.ai_direction_overlay.isVisible(), "pause_minimap 시 AiDirectionOverlay가 자동 숨겨져야 함")
        finally:
            win._quitting = True
            win.close()
            app.processEvents()

    def test_white_windows_titlebar_zero_false_positives_and_world_never_triggers_passive(self) -> None:
        """상단 흰색 Windows 타이틀바에서 gem_cutting 오탐 0건 + 세계(U)에서 passive 오탐 0건 + 스킬/소지품창에서 gem_cutting 오탐 0건."""
        from ui_header_detector import detect_ui_headers, has_ui_header_templates, load_ui_templates

        self.assertTrue(has_ui_header_templates())
        templates = load_ui_templates()

        # (a) 상단 흰색 Windows 타이틀바(y=0..24) + 어두운 게임 배경 -> 오탐 0건!
        titlebar_frame = _make_dark_frame(1280, 800)
        titlebar_frame[0:24, :] = (245, 245, 245)
        st_blank = detect_ui_headers(titlebar_frame, templates=templates)
        self.assertEqual(
            st_blank.visible_panels,
            set(),
            f"흰색 타이틀바에서 오탐 발생: {st_blank}",
        )

        # (b) 흰색 타이틀바 + 세계(world) 배너 -> 오직 {'world'}만 감지, passive/gem_cutting 오탐 0건!
        world_frame = titlebar_frame.copy()
        _paste_template(world_frame, TEMPLATE_DIR / "header_world.png", 520, 30, scale=0.775)
        st_world = detect_ui_headers(world_frame, templates=templates)
        self.assertEqual(st_world.visible_panels, {"world"}, f"world 화면 오탐: {st_world}")
        self.assertNotIn("passive", st_world.visible_panels)
        self.assertNotIn("gem_cutting", st_world.visible_panels)

        # (c) 흰색 타이틀바 + 스킬(G) 배너 -> 오직 {'skills'}만 감지, gem_cutting 오탐 0건!
        skills_frame = _make_dark_frame(1920, 1080)
        skills_frame[0:28, :] = (245, 245, 245)
        _paste_template(skills_frame, TEMPLATE_DIR / "header_skills.png", 180, 36)
        st_skills = detect_ui_headers(skills_frame, templates=templates)
        self.assertEqual(st_skills.visible_panels, {"skills"}, f"skills 화면 오탐: {st_skills}")
        self.assertNotIn("gem_cutting", st_skills.visible_panels)

        # (d) 흰색 타이틀바 + 소지품창(I) 배너 -> 오직 {'inventory'}만 감지, gem_cutting 오탐 0건!
        inv_frame = _make_dark_frame(1920, 1080)
        inv_frame[0:28, :] = (245, 245, 245)
        _paste_template(inv_frame, TEMPLATE_DIR / "header_inventory.png", 1260, 36)
        st_inv = detect_ui_headers(inv_frame, templates=templates)
        self.assertEqual(st_inv.visible_panels, {"inventory"}, f"inventory 화면 오탐: {st_inv}")
        self.assertNotIn("gem_cutting", st_inv.visible_panels)

        # (e) 실제 라이브 QA 스크린샷이 존재하면 직접 검증 (세계/패시브/빈 마을)
        qa_dir = Path(r"C:\Users\NX3GAMES\.gemini\antigravity\computer-use\screenshots")
        qa_cases = [
            ("screen_1797328641177.jpg", set()),         # 빈 마을 화면
            ("screen_1797328650951.jpg", {"world"}),     # 세계(U) 지도
            ("screen_1797328484449.jpg", {"passive"}),   # 패시브 스킬(P)
        ]
        for fname, expected in qa_cases:
            fp = qa_dir / fname
            if fp.is_file():
                img = cv2.imread(str(fp))
                self.assertIsNotNone(img)
                st = detect_ui_headers(img, templates=templates)
                self.assertEqual(
                    st.visible_panels,
                    expected,
                    f"실제 QA 스샷({fname}) 오탐/누락: got={st.visible_panels}, scores={st.scores}",
                )

    def test_native_2560x1494_scale_1_0_detection_and_live_passive_capture(self) -> None:
        """2560x1494 네이티브 1440p 화면에서 원본 1.0 크기 템플릿 4종(passive/skills/inventory/world) 및 실제 라이브 캡처 정확 검출."""
        from ui_header_detector import detect_ui_headers, load_ui_templates

        templates = load_ui_templates()
        cases = [
            ("passive", "header_passive.png", 1080, 42),
            ("skills", "header_skills.png", 260, 42),
            ("inventory", "header_inventory.png", 1780, 42),
            ("world", "header_world.png", 1120, 42),
        ]
        for expected_key, fname, x, y in cases:
            frame = _make_dark_frame(2560, 1494)
            _paste_template(frame, TEMPLATE_DIR / fname, x, y, scale=1.0)
            st = detect_ui_headers(frame, templates=templates)
            self.assertEqual(
                st.visible_panels,
                {expected_key},
                f"2560x1494 네이티브 1.0 {expected_key} 감지 실패: got={st.visible_panels}, scores={st.scores}",
            )
            self.assertGreaterEqual(st.scores.get(expected_key, 0.0), 0.95)

        live_strip = Path(
            r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\scratch\live_passive_2560.jpg"
        )
        if live_strip.is_file():
            strip = cv2.imread(str(live_strip))
            self.assertIsNotNone(strip)
            full_2560 = np.zeros((1494, strip.shape[1], 3), dtype=np.uint8)
            full_2560[: strip.shape[0], : strip.shape[1]] = strip
            st_live = detect_ui_headers(full_2560, templates=templates)
            self.assertEqual(
                st_live.visible_panels,
                {"passive"},
                f"실제 2560x1494 라이브 패시브 캡처 감지 실패: {st_live}",
            )
            self.assertGreaterEqual(st_live.scores.get("passive", 0.0), 0.95)

    def test_passive_refund_banner_activates_passive_and_pauses_minimap(self) -> None:
        """2560x1494 프레임에 '패시브 스킬 반환'(header_passive_refund.png) 배치 시 passive와 passive_refund 모두 검출."""
        from ui_header_detector import detect_ui_headers, load_ui_templates

        templates = load_ui_templates()
        frame = _make_dark_frame(2560, 1494)
        _paste_template(frame, TEMPLATE_DIR / "header_passive_refund.png", 1040, 42, scale=1.0)
        st = detect_ui_headers(frame, templates=templates)
        self.assertIn("passive_refund", st.visible_panels, f"passive_refund 누락: {st}")
        self.assertIn("passive", st.visible_panels, f"passive_refund 시 passive도 함께 활성화되어야 함: {st}")
        self.assertTrue(st.pause_minimap)

    def test_poll_gem_cutting_panel_opens_passive_overlay_via_open_overlay(self) -> None:
        """_poll_gem_cutting_panel에서 passive 배너 감지 시 open_for_poe_window AttributeError 없이 open_overlay를 호출해야 함."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from overlay_ui import Poe2OverlayWindow
        from win_utils import WindowRectInfo

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        win = Poe2OverlayWindow()
        try:
            win.guide_active = True
            win.show_passive_overlay = True
            win._last_poe_rect = WindowRectInfo(
                hwnd=12345,
                title="Path of Exile 2",
                class_name="POEWindowClass",
                left=0,
                top=0,
                right=2560,
                bottom=1494,
                width=2560,
                height=1494,
                is_foreground=True,
                is_minimized=False,
            )
            passive_frame = _make_dark_frame(2560, 1494)
            _paste_template(passive_frame, TEMPLATE_DIR / "header_passive.png", 1080, 42, scale=1.0)
            with (
                patch("overlay_ui.get_client_rect_physical", return_value=(0, 0, 2560, 1494)),
                patch("overlay_ui.capture_rect_physical_bgr", return_value=passive_frame),
                patch.object(win, "_is_poe2_active_foreground", return_value=True),
                patch.object(win.passive_canvas, "open_overlay") as mock_open,
            ):
                win._poll_gem_cutting_panel()
                mock_open.assert_called_once()
        finally:
            win._quitting = True
            win.close()
            app.processEvents()


if __name__ == "__main__":
    unittest.main(verbosity=2)
