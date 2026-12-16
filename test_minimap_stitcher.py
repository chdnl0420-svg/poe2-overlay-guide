"""minimap_stitcher.py 단위 · 실제 스샷 2D SLAM 이어붙이기 · 좌표 부호 · 구역 리셋 테스트."""
from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from minimap_stitcher import (
    CANVAS_SIZE,
    MinimapStitcher,
    default_stitched_map_path,
    extract_map_outline_mask,
    extract_map_portals,
)

PORTAL_SHOT_ZOOM = Path(
    r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797301922360_19119ace.jpg"
)
PORTAL_SHOT_FULL = Path(
    r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797302476926_ac17fbf0.jpg"
)

TAB_MAP_SHOT = Path(
    r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797298735788_89a21647.jpg"
)


def _shift_image(bgr: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """지도가 화면에서 (+dx, +dy)만큼 밀린 프레임을 생성합니다(캐릭터가 (-dx, -dy)로 이동한 효과)."""
    h, w = bgr.shape[:2]
    mat = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(bgr, mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(12, 12, 12))


class TestMinimapStitcher(unittest.TestCase):
    def test_extract_map_outline_mask_detects_tab_map_and_corner_minimap(self) -> None:
        if not TAB_MAP_SHOT.is_file():
            self.skipTest("실제 Tab 지도 스샷 없음")
        bgr = cv2.imread(str(TAB_MAP_SHOT))
        t0 = time.perf_counter()
        mask, is_tab = extract_map_outline_mask(bgr)
        ms = (time.perf_counter() - t0) * 1000.0
        self.assertTrue(is_tab, "실제 Tab 오버레이 지도를 is_tab_map=True로 판별해야 합니다")
        self.assertGreater(int((mask > 0).sum()), 120)
        self.assertLess(ms, 25.0)

        # 중앙은 비어 있고 우측 상단 작은 미니맵에만 하늘색 윤곽선이 있는 경우 -> is_tab_map=False
        corner_only = np.full((720, 1280, 3), 18, dtype=np.uint8)
        cv2.rectangle(corner_only, (1010, 45), (1210, 175), (210, 165, 65), 3)
        cv2.line(corner_only, (1020, 110), (1200, 110), (210, 165, 65), 3)
        mask_c, is_tab_c = extract_map_outline_mask(corner_only)
        self.assertFalse(is_tab_c)
        self.assertGreater(int((mask_c > 0).sum()), 20)

    def test_stitcher_accumulates_3_shifted_frames_with_correct_sign_and_renders_512(self) -> None:
        if not TAB_MAP_SHOT.is_file():
            self.skipTest("실제 Tab 지도 스샷 없음")
        f0 = cv2.imread(str(TAB_MAP_SHOT))
        # 지도가 매 프레임 (+25, +15) 밀림 => 캐릭터는 (-25, -15) 좌상단(북서) 방향으로 이동!
        f1 = _shift_image(f0, 25, 15)
        f2 = _shift_image(f0, 50, 30)

        stitcher = MinimapStitcher(allow_tab_assist=True)
        d0 = stitcher.update(f0, zone_name="그렐우드")
        self.assertEqual(d0, (0.0, 0.0))
        px_after_0 = int((stitcher.canvas > 0).sum())
        self.assertGreater(px_after_0, 100)

        t0 = time.perf_counter()
        dx1, dy1 = stitcher.update(f1, zone_name="그렐우드")
        update_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(update_ms, 50.0)
        # 지도가 +X, +Y로 밀렸으므로 캐릭터 이동량은 음수(-X, -Y)여야 함!
        self.assertLess(dx1, -2.0)
        self.assertLess(dy1, -1.0)

        dx2, dy2 = stitcher.update(f2, zone_name="그렐우드")
        self.assertLess(dx2, -2.0)
        self.assertLess(dy2, -1.0)

        center = CANVAS_SIZE * 0.5
        self.assertLess(stitcher.pos_x, center - 4.0)
        self.assertLess(stitcher.pos_y, center - 2.0)
        self.assertEqual(len(stitcher.trail), 3)
        px_after_2 = int((stitcher.canvas > 0).sum())
        self.assertGreater(px_after_2, px_after_0, "연속 이동 프레임 누적 후 도화지 윤곽선이 확장되어야 합니다")

        rendered = stitcher.render_stitched_map_bgr(size=512)
        self.assertIsNotNone(rendered)
        self.assertEqual(rendered.shape, (512, 512, 3))
        self.assertEqual(rendered.dtype, np.uint8)
        # 하늘색 벽(B>180), 초록 발자취(G>180), 빨강/노랑 캐릭터 마커(R>200) 모두 렌더링 확인
        self.assertGreater(int((rendered[:, :, 0] > 180).sum()), 100)
        self.assertGreater(int((rendered[:, :, 2] > 200).sum()), 10)

    def test_stationary_returns_zero_and_zone_change_auto_resets(self) -> None:
        if not TAB_MAP_SHOT.is_file():
            self.skipTest("실제 Tab 지도 스샷 없음")
        f0 = cv2.imread(str(TAB_MAP_SHOT))
        f1 = _shift_image(f0, 25, 15)

        stitcher = MinimapStitcher(allow_tab_assist=True)
        stitcher.update(f0, zone_name="그렐우드")
        # 정지 상태 (동일 프레임) -> 이동량 (0, 0), 발자취 중복 추가 없음
        self.assertEqual(stitcher.update(f0, zone_name="그렐우드"), (0.0, 0.0))
        self.assertEqual(len(stitcher.trail), 1)

        # 이동 후 구역명 변경 -> 자동 reset(), 중앙 (512, 512) 복귀
        stitcher.update(f1, zone_name="그렐우드")
        self.assertEqual(len(stitcher.trail), 2)
        stitcher.update(f0, zone_name="으스스한 덩굴")
        self.assertEqual(stitcher.zone_name, "으스스한 덩굴")
        self.assertAlmostEqual(stitcher.pos_x, CANVAS_SIZE * 0.5, places=1)
        self.assertAlmostEqual(stitcher.pos_y, CANVAS_SIZE * 0.5, places=1)
        self.assertEqual(len(stitcher.trail), 1)

    def test_mode_switch_tab_to_corner_minimap_aligns_without_jump(self) -> None:
        if not TAB_MAP_SHOT.is_file():
            self.skipTest("실제 Tab 지도 스샷 없음")
        f0 = cv2.imread(str(TAB_MAP_SHOT))
        stitcher = MinimapStitcher(allow_tab_assist=True)
        stitcher.update(f0, zone_name="그렐우드")
        before_x, before_y = stitcher.pos_x, stitcher.pos_y
        before_px = int((stitcher.canvas > 0).sum())

        # Tab 지도 -> 코너 미니맵 전용 화면으로 전환 (중앙 비어 있고 우상단 미니맵만 존재)
        corner_frame = np.full((720, 1280, 3), 16, dtype=np.uint8)
        # 기존 도화지 중앙 주변을 축소/확대해 우상단 정사각형 코너 미니맵 영역(x=1107..1274, y=10..177)에 배치
        cx, cy = int(round(before_x)), int(round(before_y))
        patch = stitcher.canvas[cy - 240 : cy + 240, cx - 240 : cx + 240]
        mini_rgb = np.full((160, 160, 3), 16, dtype=np.uint8)
        resized_p = cv2.resize(patch, (140, 140), interpolation=cv2.INTER_AREA)
        mini_rgb[10:150, 10:150, 0] = np.where(resized_p > 0, 220, 16)
        mini_rgb[10:150, 10:150, 1] = np.where(resized_p > 0, 175, 16)
        mini_rgb[10:150, 10:150, 2] = np.where(resized_p > 0, 65, 16)
        corner_frame[14:174, 1110:1270] = mini_rgb

        dx, dy = stitcher.update(corner_frame, zone_name="그렐우드")
        # 전환 시 좌표가 폭주하지 않고(<= 45px) 코너 미니맵 모드로 매끄럽게 전환되어야 함
        self.assertLessEqual(abs(stitcher.pos_x - before_x), 45.0)
        self.assertLessEqual(abs(stitcher.pos_y - before_y), 45.0)
        self.assertGreaterEqual(int((stitcher.canvas > 0).sum()), before_px)
        stats = stitcher.get_stats()
        self.assertEqual(stats["mode_label"], "코너 미니맵")
        self.assertEqual(stats["zone_name"], "그렐우드")

    def test_predicted_target_frontier_and_render_show_target_toggle(self) -> None:
        if not TAB_MAP_SHOT.is_file():
            self.skipTest("실제 Tab 지도 스샷 없음")
        f0 = cv2.imread(str(TAB_MAP_SHOT))
        f1 = _shift_image(f0, 25, 15)
        f2 = _shift_image(f0, 50, 30)

        stitcher = MinimapStitcher(allow_tab_assist=True)
        stitcher.update(f0, zone_name="그렐우드")
        stitcher.update(f1, zone_name="그렐우드")
        stitcher.update(f2, zone_name="그렐우드")

        # 신뢰도 미만(< 0.10) -> 목적지 없음, 10% 이상(>= 0.10) -> 목적지 표시
        stitcher.set_predicted_direction("NE", 0.05)
        self.assertIsNone(stitcher.compute_predicted_target())
        stitcher.set_predicted_direction("NE", 0.15)
        self.assertIsNotNone(stitcher.compute_predicted_target())

        # 고신뢰 NE -> 현재 위치 기준 북동쪽(tx > pos_x, ty < pos_y) 프론티어 반환
        stitcher.set_predicted_direction("NE", 0.85)
        tgt = stitcher.compute_predicted_target()
        self.assertIsNotNone(tgt)
        tx, ty = tgt
        self.assertGreater(tx, stitcher.pos_x)
        self.assertLess(ty, stitcher.pos_y)
        dist = float(np.hypot(tx - stitcher.pos_x, ty - stitcher.pos_y))
        self.assertTrue(40.0 <= dist <= 190.0, f"예측 목적지 거리 비정상: {dist:.1f}")

        img_with = stitcher.render_stitched_map_bgr(512, show_target=True)
        img_without = stitcher.render_stitched_map_bgr(512, show_target=False)
        self.assertIsNotNone(img_with)
        self.assertIsNotNone(img_without)
        # Jev 입력용(show_target=False)에는 타깃 마커가 없고, 대시보드용(show_target=True)에는 그려져야 함
        self.assertGreater(int(np.abs(img_with.astype(np.int16) - img_without.astype(np.int16)).sum()), 5000)

        stats = stitcher.get_stats()
        self.assertEqual(stats["target_dir"], "NE")
        self.assertAlmostEqual(stats["target_conf"], 0.85, places=2)
        self.assertGreater(stats["outline_pixels"], 100)

    def test_overlay_dashboard_stitched_map_preview_and_reset_button_gui_smoke(self) -> None:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from ai_direction_guide import DirectionResult
        from overlay_ui import Poe2OverlayWindow

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        win = Poe2OverlayWindow()
        try:
            self.assertTrue(hasattr(win, "lbl_stitched_map_preview"))
            self.assertTrue(hasattr(win, "lbl_stitched_map_stats"))
            self.assertTrue(hasattr(win, "btn_reset_stitched_map"))

            if TAB_MAP_SHOT.is_file():
                f0 = cv2.imread(str(TAB_MAP_SHOT))
                win.minimap_stitcher.allow_tab_assist = True
                win.minimap_stitcher.update(f0, zone_name="그렐우드")
            win.minimap_stitcher.set_predicted_direction("NE", 0.84)
            win._refresh_stitched_map_preview()
            pm = win.lbl_stitched_map_preview.pixmap()
            self.assertIsNotNone(pm)
            self.assertFalse(pm.isNull())
            self.assertIn("그렐우드", win.lbl_stitched_map_stats.text())
            self.assertIn("북동", win.lbl_stitched_map_stats.text())

            # 클릭 시 720x720 큰 화면 뷰어 다이얼로그 정상 열림/렌더링 확인
            win._open_stitched_map_viewer()
            self.assertIsNotNone(win._stitched_map_dialog)
            self.assertTrue(win._stitched_map_dialog.isVisible())
            pm_big = win._stitched_map_dialog.lbl_map.pixmap()
            self.assertIsNotNone(pm_big)
            self.assertEqual(pm_big.width(), 720)
            win._stitched_map_dialog.close()

            # _on_ai_direction_result가 stitched_map의 예측 목적지를 갱신하는지 확인
            win._on_ai_direction_result(
                DirectionResult(direction="SE", confidence=0.91, reason="출구", provider="jev")
            )
            self.assertEqual(win.minimap_stitcher.get_stats()["target_dir"], "SE")

            # [🔄 지도 초기화] 버튼 클릭 시 도화지 초기화
            win.btn_reset_stitched_map.click()
            self.assertEqual(int((win.minimap_stitcher.canvas > 0).sum()), 0)
        finally:
            win._quitting = True
            win.close()
            app.processEvents()

    def test_extract_map_outline_rejects_large_blue_blobs_and_keeps_thin_walls(self) -> None:
        """넓은 푸른 안개/번개 이펙트 덩어리는 제거하고 얇은 하늘색 지도 벽선만 추출해야 함."""
        frame = np.full((720, 1280, 3), 16, dtype=np.uint8)
        # 1) 우상단 코너 미니맵 영역(x=1107..1274, y=10..177) 좌측에 넓은 푸른 번개/안개 덩어리(60x60) 배치
        cv2.rectangle(frame, (1122, 35), (1182, 95), (225, 180, 60), -1)
        # 2) 우상단 코너 미니맵 영역 우측에 얇은(3px) 진짜 하늘색 벽선 배치
        cv2.line(frame, (1205, 35), (1260, 35), (225, 180, 60), 3)
        cv2.line(frame, (1260, 35), (1260, 155), (225, 180, 60), 3)

        mask, is_tab = extract_map_outline_mask(frame)
        self.assertFalse(is_tab)
        # 덩어리 중앙부(좌상단 15..55, 15..55 부근)는 비어 있어야 함
        mh, mw = mask.shape[:2]
        blob_interior = mask[int(mh * 0.22) : int(mh * 0.50), int(mw * 0.22) : int(mw * 0.42)]
        self.assertLess(int((blob_interior > 0).sum()), 12, "넓은 푸른 덩어리 내부가 윤곽선으로 남았습니다")
        # 얇은 벽선(우측 영역)은 선명히 남아야 함
        wall_region = mask[:, int(mw * 0.55) :]
        self.assertGreater(int((wall_region > 0).sum()), 25, "얇은 하늘색 지도 벽선이 추출되지 않았습니다")

    def test_confidence_map_erases_transient_noise_and_keeps_real_walls(self) -> None:
        """1프레임 가짜 노이즈/이전 잔상은 다음 2~3프레임에서 현재 시야에서 자동 소거되고, 진짜 벽선은 유지."""
        if not TAB_MAP_SHOT.is_file():
            self.skipTest("실제 Tab 지도 스샷 없음")
        clean_f = cv2.imread(str(TAB_MAP_SHOT))
        noisy_f = clean_f.copy()
        # 우측 빈 검은 영역(x: 64~78%, y: 48%)에 일시적 가짜 하늘색 얇은 선(2px) 추가
        h, w = noisy_f.shape[:2]
        x0, y0 = int(w * 0.64), int(h * 0.48)
        x1, y1 = int(w * 0.78), int(h * 0.48)
        cv2.line(noisy_f, (x0, y0), (x1, y1), (255, 225, 70), 2)

        # 깨끗한 프레임 마스크에서 해당 위치가 비어 있는지 기준 확인
        clean_mask, _ = extract_map_outline_mask(clean_f)
        noisy_mask, _ = extract_map_outline_mask(noisy_f)
        diff_mask = (noisy_mask > 0) & (clean_mask == 0)
        self.assertGreater(int(diff_mask.sum()), 5, "테스트용 가짜 선이 마스크에 잡혀야 합니다")

        stitcher = MinimapStitcher(allow_tab_assist=True)
        stitcher.update(noisy_f, zone_name="그렐우드")

        # 도화지에서 가짜 선이 찍힌 좌표 영역 계산
        mh, mw = noisy_mask.shape[:2]
        cx0 = int(round(stitcher.pos_x - mw * 0.5))
        cy0 = int(round(stitcher.pos_y - mh * 0.5))
        ys, xs = np.where(diff_mask)
        fake_after_0 = int((stitcher.canvas[cy0 + ys, cx0 + xs] > 0).sum())
        self.assertGreater(fake_after_0, 0)

        # 다음 3프레임 동안 깨끗한 프레임 입력 -> 가짜 잔상은 0으로 완전 소거, 진짜 벽선은 유지!
        for _ in range(3):
            stitcher.update(clean_f, zone_name="그렐우드")

        fake_after_3 = int((stitcher.canvas[cy0 + ys, cx0 + xs] > 0).sum())
        self.assertEqual(fake_after_3, 0, f"일시적 잔상이 소거되지 않았습니다: {fake_after_3}px 남음")
        self.assertGreater(int((stitcher.canvas > 0).sum()), 120, "진짜 고정 벽선은 유지되어야 합니다")

    def test_persistence_save_restore_and_reset_clears_disk_state(self) -> None:
        """패치·재시작 후에도 누적 지도·위치·발자취·구역·예측 목적지가 복원되고, reset 시 초기화 저장되어야 함."""
        if not TAB_MAP_SHOT.is_file():
            self.skipTest("실제 Tab 지도 스샷 없음")

        # 1) 기본 저장 경로는 앱 설치 폴더 바깥의 사용자 영구 데이터 폴더(.npz)여야 함
        def_path = default_stitched_map_path()
        self.assertIsInstance(def_path, Path)
        self.assertEqual(def_path.suffix.lower(), ".npz")
        self.assertNotIn(Path(__file__).resolve().parent, def_path.parents)

        f0 = cv2.imread(str(TAB_MAP_SHOT))
        f1 = _shift_image(f0, 25, 15)

        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "stitched_map_state.npz"

            # 2) 지도 누적 + 예측 목적지 설정 후 저장
            s1 = MinimapStitcher(persist_path=state_path, allow_tab_assist=True)
            s1.update(f0, zone_name="그렐우드")
            s1.update(f1, zone_name="그렐우드")
            s1.set_predicted_direction("NE", 0.87)
            s1._mode_scale[False] = 1.15
            self.assertTrue(s1.save_state())
            self.assertTrue(state_path.is_file())

            # 3) 새 인스턴스 생성 시 디스크에서 자동 복원되는지 확인
            s2 = MinimapStitcher(persist_path=state_path)
            self.assertEqual(s2.zone_name, "그렐우드")
            self.assertAlmostEqual(s2.pos_x, s1.pos_x, places=3)
            self.assertAlmostEqual(s2.pos_y, s1.pos_y, places=3)
            self.assertEqual(len(s2.trail), len(s1.trail))
            self.assertTrue(np.array_equal(s2.canvas, s1.canvas))
            self.assertAlmostEqual(s2._mode_scale[False], 1.15, places=3)
            self.assertEqual(s2._target_dir, "NE")
            self.assertAlmostEqual(s2._target_conf, 0.87, places=3)

            # 4) reset() 호출 시 디스크에도 즉시 초기화 상태가 저장되어 재시작 시 빈 도화지로 시작해야 함
            s2.reset("으스스한 덩굴")
            s3 = MinimapStitcher(persist_path=state_path)
            self.assertEqual(s3.zone_name, "으스스한 덩굴")
            self.assertEqual(int((s3.canvas > 0).sum()), 0)
            self.assertEqual(len(s3.trail), 0)
            self.assertEqual(s3._target_dir, "NONE")

            # 5) 파일이 손상되어 있어도 크래시 없이 빈 캔버스로 안전하게 시작해야 함
            corrupt_path = Path(tmpdir) / "corrupt.npz"
            corrupt_path.write_bytes(b"not-a-valid-npz-file")
            s4 = MinimapStitcher(persist_path=corrupt_path)
            self.assertEqual(int((s4.canvas > 0).sum()), 0)
            self.assertEqual(s4.zone_name, "")

    def test_instance_seed_switch_restore_reset_and_restart(self) -> None:
        """맵 이동 초기화 -> 같은 시드 복귀 100% 복원 -> 새 시드(초기화) 빈 맵 -> 재시작 복원 검증."""
        from minimap_stitcher import default_stitched_map_dir

        def_dir = default_stitched_map_dir()
        self.assertIsInstance(def_dir, Path)
        self.assertNotIn(Path(__file__).resolve().parent, def_dir.parents)

        # 합성 미니맵 프레임(외부 스샷 파일 없어도 100% 결정적으로 동작, 우상단 정사각형 x=1107..1274, y=10..177)
        frame_a = np.full((720, 1280, 3), 16, dtype=np.uint8)
        cv2.line(frame_a, (1125, 35), (1255, 35), (225, 185, 55), 3)
        cv2.line(frame_a, (1255, 35), (1255, 155), (225, 185, 55), 3)
        cv2.line(frame_a, (1125, 35), (1125, 145), (225, 185, 55), 3)

        frame_b = np.full((720, 1280, 3), 16, dtype=np.uint8)
        cv2.line(frame_b, (1135, 60), (1250, 150), (225, 185, 55), 3)

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir) / "stitched_maps"
            st = MinimapStitcher(cache_dir=cache_dir)

            # 1) G1_4__111 입장 후 지도 그리기
            self.assertFalse(st.switch_instance("그렐우드", "G1_4__111"))
            st.update(frame_a, zone_name="그렐우드")
            st.set_predicted_direction("NE", 0.85)
            canvas_g14 = st.canvas.copy()
            px_g14 = int((canvas_g14 > 0).sum())
            self.assertGreater(px_g14, 30)

            # 2) G1_5__222 다른 맵 이동 -> 빈 맵으로 초기화 + 이전 맵 디스크 자동 저장
            self.assertFalse(st.switch_instance("붉은 계곡", "G1_5__222"))
            self.assertEqual(st.instance_key, "G1_5__222")
            self.assertEqual(int((st.canvas > 0).sum()), 0)
            self.assertTrue((cache_dir / "G1_4__111.npz").is_file())
            st.update(frame_b, zone_name="붉은 계곡")
            self.assertGreater(int((st.canvas > 0).sum()), 10)

            # 3) 다시 G1_4__111 (같은 시드!) 복귀 -> 이전 지도 100% 복원
            self.assertTrue(st.switch_instance("그렐우드", "G1_4__111"))
            self.assertEqual(st.instance_key, "G1_4__111")
            self.assertTrue(np.array_equal(st.canvas, canvas_g14))
            self.assertEqual(st._target_dir, "NE")

            # 4) G1_4__999 (같은 맵이지만 인스턴스 초기화되어 새 시드!) -> 빈 맵으로 새로 시작
            self.assertFalse(st.switch_instance("그렐우드", "G1_4__999"))
            self.assertEqual(st.instance_key, "G1_4__999")
            self.assertEqual(int((st.canvas > 0).sum()), 0)
            st.update(frame_b, zone_name="그렐우드")
            canvas_999 = st.canvas.copy()
            st.save_state()

            # 5) 앱 재시작(새 MinimapStitcher) -> 마지막 활성 맵(G1_4__999) 자동 복원
            st_restarted = MinimapStitcher(cache_dir=cache_dir)
            self.assertEqual(st_restarted.instance_key, "G1_4__999")
            self.assertTrue(np.array_equal(st_restarted.canvas, canvas_999))

            # 6) 수동 [지도 초기화] 시 현재 인스턴스 캐시 파일도 함께 삭제
            st_restarted.reset("그렐우드", clear_instance_cache=True)
            self.assertEqual(int((st_restarted.canvas > 0).sum()), 0)
            self.assertFalse((cache_dir / "G1_4__999.npz").is_file())

    def test_extract_map_outline_filters_3d_waypoint_checkpoint_and_keeps_lavender_and_cyan_walls(self) -> None:
        """구멍 뚫린 3D 파란 거점·체크포인트 덩어리는 제거하고 얇은 하늘색+연보라 지도 윤곽선만 추출해야 함."""
        frame = np.full((800, 1024, 3), 24, dtype=np.uint8)

        # 1) 우측 3D 거점(Waypoint) 파란 포털 덩어리 (짙은 파랑 H~109, B-G~65, 룬 구멍 포함)
        cv2.circle(frame, (820, 400), 65, (215, 148, 82), -1)
        cv2.circle(frame, (820, 400), 30, (24, 24, 24), 4)
        cv2.line(frame, (770, 400), (870, 400), (24, 24, 24), 3)

        # 2) 상단 중앙 3D 체크포인트(Checkpoint) 기둥 (H~113, B-G~55, 룬 무늬)
        cv2.rectangle(frame, (485, 140), (535, 260), (205, 130, 75), -1)
        for yy in range(155, 255, 16):
            cv2.line(frame, (492, yy), (528, yy), (24, 24, 24), 3)

        # 3) 중앙 아래쪽 진짜 지도 외곽 하늘색 선 (H~102, B-G~20, 두께 3px)
        cv2.line(frame, (520, 520), (680, 520), (165, 145, 105), 3)
        cv2.line(frame, (680, 520), (680, 430), (165, 145, 105), 3)

        # 4) 중앙 왼쪽 진짜 지도 얇은 연보라/청회 선 (H~124, S~52, V~150, 두께 2px)
        cv2.line(frame, (330, 410), (500, 480), (155, 125, 132), 2)

        mask, is_tab = extract_map_outline_mask(frame)
        self.assertTrue(is_tab)
        mh, mw = mask.shape[:2]

        # 거점 영역 (원본 x=755..885 -> center_crop x 15..85% 내 우측 끝)
        wp_region = mask[int(mh * 0.35) : int(mh * 0.65), int(mw * 0.85) :]
        self.assertLess(int((wp_region > 0).sum()), 8, f"거점 3D 덩어리가 오탐됨: {int((wp_region > 0).sum())}px")

        # 체크포인트 기둥 영역 (원본 x=485..535, y=140..260 -> center_crop 상단 중앙)
        cp_region = mask[: int(mh * 0.30), int(mw * 0.42) : int(mw * 0.58)]
        self.assertLess(int((cp_region > 0).sum()), 8, f"체크포인트 3D 기둥이 오탐됨: {int((cp_region > 0).sum())}px")

        # 진짜 하늘색 + 연보라 지도 윤곽선 영역 (하단 중앙~좌측)은 선명하게 남아야 함
        cyan_region = mask[int(mh * 0.55) : int(mh * 0.82), int(mw * 0.50) : int(mw * 0.80)]
        lav_region = mask[int(mh * 0.45) : int(mh * 0.72), int(mw * 0.22) : int(mw * 0.52)]
        self.assertGreater(int((cyan_region > 0).sum()), 25, "하늘색 지도 외곽선이 누락되었습니다")
        self.assertGreater(int((lav_region > 0).sum()), 15, "연보라/청회 얇은 지도 윤곽선이 누락되었습니다")

    def test_confirmed_walls_permanently_locked_against_jitter_and_empty_frames(self) -> None:
        """2프레임 이상 확인된 진짜 벽선은 이후 10프레임의 1px 어긋남·빈 프레임에도 절대 지워지지 않아야 함."""
        stitcher = MinimapStitcher()
        mh, mw = 160, 256
        base_mask = np.zeros((mh, mw), dtype=np.uint8)
        cv2.line(base_mask, (40, 80), (200, 80), 255, 2)
        cv2.line(base_mask, (200, 80), (200, 140), 255, 2)

        # 2프레임 연속 동일 벽선 입력 -> conf >= 0.85 영구 잠금
        stitcher._paste_mask_at(base_mask, stitcher.pos_x, stitcher.pos_y)
        stitcher._paste_mask_at(base_mask, stitcher.pos_x, stitcher.pos_y)
        locked_canvas = stitcher.canvas.copy()
        locked_px = int((locked_canvas > 0).sum())
        self.assertGreater(locked_px, 100)

        # 1프레임 일시 노이즈(멀리 떨어진 위치) 추가 -> 다음 2프레임에 깨끗이 소거되어야 함
        noisy_mask = base_mask.copy()
        cv2.line(noisy_mask, (30, 20), (60, 20), 255, 2)
        stitcher._paste_mask_at(noisy_mask, stitcher.pos_x, stitcher.pos_y)
        noise_only = (stitcher.canvas > 0) & (locked_canvas == 0)
        self.assertGreater(int(noise_only.sum()), 10)

        # 이후 10프레임: 1px 어긋난 벽선 + 빈 프레임 혼합 입력
        jitter_mask = np.roll(base_mask, shift=1, axis=0)
        empty_mask = np.zeros((mh, mw), dtype=np.uint8)
        for i in range(10):
            m = empty_mask if (i % 3 == 2) else jitter_mask
            stitcher._paste_mask_at(m, stitcher.pos_x, stitcher.pos_y)

        # 1) 2프레임 확정 벽선은 단 1픽셀도 지워지지 않고 100% 보존!
        preserved_ratio = int(((stitcher.canvas > 0) & (locked_canvas > 0)).sum()) / locked_px
        self.assertEqual(preserved_ratio, 1.0, f"확정 벽선이 지워졌습니다: 보존율 {preserved_ratio:.2%}")
        # 2) 1프레임 일시 노이즈는 완전히 소거!
        remaining_noise = int(((stitcher.canvas > 0) & noise_only).sum())
        self.assertEqual(remaining_noise, 0, f"1프레임 일시 노이즈가 남았습니다: {remaining_noise}px")

    def test_extract_map_portals_records_merges_persists_renders_and_summarizes(self) -> None:
        """주황색 맵 입구 아이콘 감지 -> 중복 병합 기록 -> .npz 저장/복원 -> 렌더링 -> 방향 요약 검증."""
        if not PORTAL_SHOT_FULL.is_file() or not PORTAL_SHOT_ZOOM.is_file():
            self.skipTest("실제 맵 입구 참조 스샷 없음")

        bgr_zoom = cv2.imread(str(PORTAL_SHOT_ZOOM))
        bgr_full = cv2.imread(str(PORTAL_SHOT_FULL))

        # 1) 실제 스샷 2장에서 주황색 맵 입구 아이콘 감지 (중앙 플레이어 주황 X 제외!)
        portals_zoom = extract_map_portals(bgr_zoom, is_tab_map=True)
        portals_full = extract_map_portals(bgr_full, is_tab_map=True)
        self.assertEqual(len(portals_zoom), 1, f"줌 스샷에서 입구 1개만 감지되어야 함(중앙 X 제외): {portals_zoom}")
        self.assertEqual(len(portals_full), 1, f"전체 스샷에서 입구 1개만 감지되어야 함: {portals_full}")

        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "portal_state.npz"
            s1 = MinimapStitcher(persist_path=state_path, allow_tab_assist=True)
            # 1~3프레임: 후보 축적(일시 이펙트·이동 오탐 차단 위해 아직 확정 portals=0)
            for _ in range(3):
                s1.update(bgr_full, zone_name="붉은 계곡")
            self.assertEqual(len(s1.portals), 0)

            # 4프레임: 같은 월드 좌표(<= 6px)에 4프레임 연속 고정 확인 -> 확정 portals 1개 승격!
            s1.update(bgr_full, zone_name="붉은 계곡")
            self.assertEqual(len(s1.portals), 1)
            p0 = s1.portals[0]

            # 5프레임: 동일 프레임 재입력 시 중복 병합되어 1개 유지
            s1.update(bgr_full, zone_name="붉은 계곡")
            self.assertEqual(len(s1.portals), 1)

            # 3) 방향 요약 문자열 검증 (좌상단 그렐우드 입구 -> NW 방향 + 거리 px)
            summary = s1.get_portal_directions_summary()
            self.assertIn("NW", summary)
            self.assertIn("px", summary)

            # 4) 저장 후 새 인스턴스에서 portals 복원 검증
            self.assertTrue(s1.save_state())
            s2 = MinimapStitcher(persist_path=state_path)
            self.assertEqual(len(s2.portals), 1)
            self.assertAlmostEqual(s2.portals[0][0], p0[0], places=2)
            self.assertAlmostEqual(s2.portals[0][1], p0[1], places=2)

            # 5) 기본 렌더링(show_portals=False)에서는 주황 사각형을 숨기고, show_portals=True일 때만 표시 검증
            rendered_default = s2.render_stitched_map_bgr(512, show_target=False)
            self.assertIsNotNone(rendered_default)
            orange_default = (rendered_default[:, :, 2] >= 220) & (rendered_default[:, :, 1] >= 120) & (rendered_default[:, :, 1] <= 185) & (rendered_default[:, :, 0] <= 40)
            self.assertEqual(int(orange_default.sum()), 0, "기본 렌더링(show_portals=False)에 주황 사각형이 그려지면 안 됩니다")

            rendered = s2.render_stitched_map_bgr(512, show_target=False, show_portals=True)
            self.assertIsNotNone(rendered)
            orange_mask = (rendered[:, :, 2] >= 220) & (rendered[:, :, 1] >= 120) & (rendered[:, :, 1] <= 185) & (rendered[:, :, 0] <= 40)
            self.assertGreater(int(orange_mask.sum()), 15, "show_portals=True 렌더링에 주황색 맵 입구 마커가 없습니다")

            # 6) reset() 시 portals 초기화
            s2.reset("클리어펠")
            self.assertEqual(s2.portals, [])
            self.assertEqual(s2.get_portal_directions_summary(), "")

    def test_hd_canvas_global_alignment_zero_drift_and_portal_false_positive_filter(self) -> None:
        """고해상도(1536/512x320) · 도화지 직접 정합(0px 드리프트) · 포털 오탐 차단(중앙/허공/1프레임) 검증."""
        from minimap_stitcher import CANVAS_SIZE, CORNER_MASK_SIZE, TAB_MASK_SIZE

        self.assertEqual(CANVAS_SIZE, 2048)
        self.assertEqual(TAB_MASK_SIZE, (896, 560))
        self.assertEqual(CORNER_MASK_SIZE, (384, 384))

        # 1) 도화지 직접 정합(_align_to_canvas): 의도적으로 5px 드리프트 주입 시 1px 이내로 자동 스냅 보정
        st = MinimapStitcher()
        mask = np.zeros((320, 512), dtype=np.uint8)
        cv2.line(mask, (80, 90), (420, 90), 255, 2)
        cv2.line(mask, (420, 90), (420, 240), 255, 2)
        cv2.circle(mask, (200, 180), 35, 255, 2)
        st._paste_mask_at(mask, st.pos_x, st.pos_y)
        st._paste_mask_at(mask, st.pos_x, st.pos_y)

        corr_dx, corr_dy, resp = st._align_to_canvas(mask, st.pos_x + 5.0, st.pos_y - 4.0)
        self.assertGreaterEqual(resp, 0.08)
        self.assertAlmostEqual(corr_dx, -5.0, delta=1.5)
        self.assertAlmostEqual(corr_dy, 4.0, delta=1.5)

        # 2) 포털 오탐 차단: 허공의 주황 불꽃(벽선 없음) & 캐릭터 중앙 주황 날개는 0건, 벽선 인접 2프레임 고정 문만 1건!
        frame = np.full((720, 1280, 3), 18, dtype=np.uint8)
        # 지도 벽선(좌하단 영역)
        cv2.line(frame, (260, 480), (460, 480), (165, 145, 105), 3)
        cv2.line(frame, (460, 480), (460, 340), (165, 145, 105), 3)
        # (a) 캐릭터 중앙 황금 날개/불꽃 (중앙 제외 영역) -> 차단되어야 함
        cv2.rectangle(frame, (630, 360), (650, 380), (10, 140, 245), -1)
        # (b) 허공(우상단 벽 없는 곳) 횃불 -> 벽선 인접 필터로 차단되어야 함
        cv2.rectangle(frame, (950, 160), (968, 178), (10, 140, 245), -1)
        # (c) 진짜 주황 문 아이콘 (벽선 바로 옆) -> 2프레임 고정 시에만 1개 승격
        cv2.rectangle(frame, (446, 462), (462, 480), (10, 140, 245), -1)

        wall_mask, is_tab = extract_map_outline_mask(frame)
        self.assertTrue(is_tab)
        found_portals = extract_map_portals(frame, is_tab_map=True, wall_mask=wall_mask)
        self.assertEqual(len(found_portals), 1, f"벽 인접 진짜 입구 1개만 남아야 함: {found_portals}")

    def test_target_world_pos_anchored_and_live_bearing_rotates_on_player_move(self) -> None:
        """Jev가 동쪽(E) 목적지를 찍은 뒤 캐릭터가 남쪽으로 이동하면 실시간 방위가 북동(NE, ~-45°)으로 자동 회전해야 함."""
        st = MinimapStitcher()
        st.set_predicted_direction("E", 0.80)
        anchored = st.compute_predicted_target()
        self.assertIsNotNone(anchored)
        tx, ty = anchored
        self.assertGreater(tx, st.pos_x)
        self.assertAlmostEqual(ty, st.pos_y, delta=10.0)

        # 캐릭터가 남쪽(+y)으로 이동해도 예상 목적지 좌표는 맵에 고정되어 있어야 함
        dx_init = tx - st.pos_x
        st.pos_y += dx_init
        self.assertEqual(st.compute_predicted_target(), anchored)

        bearing = st.get_live_target_bearing()
        self.assertIsNotNone(bearing)
        angle_deg, dir8, dist_px = bearing
        self.assertEqual(dir8, "NE")
        self.assertAlmostEqual(angle_deg, -45.0, delta=8.0)
        self.assertGreater(dist_px, 50.0)

    def test_analyze_open_directions_c_shaped_map_and_4color_semantic_render(self) -> None:
        """서·북·남이 ㄷ자 벽으로 막히고 동쪽(E)만 열린 지도 -> 열린 길 E / 막힌 길 W 판별 + 4색 영역 렌더링 검증."""
        st = MinimapStitcher()
        cx, cy = int(round(st.pos_x)), int(round(st.pos_y))
        # ㄷ자 외벽: 서쪽(x=cx-160), 북쪽(y=cy-140), 남쪽(y=cy+140)만 막고 동쪽(x=cx+160)은 활짝 열림!
        cv2.line(st.canvas, (cx - 160, cy - 140), (cx - 160, cy + 140), 255, 6)
        cv2.line(st.canvas, (cx - 160, cy - 140), (cx + 160, cy - 140), 255, 6)
        cv2.line(st.canvas, (cx - 160, cy + 140), (cx + 160, cy + 140), 255, 6)
        # 내부에 갈 수 없는 장애물 링 1개 배치 (어두운 붉은색 채움 검증용)
        cv2.circle(st.canvas, (cx + 50, cy - 50), 28, 255, 5)
        st._conf = (st.canvas > 0).astype(np.float32)

        info = st.analyze_open_directions()
        self.assertIn("E", info["open_directions"], f"동쪽(E)이 열린 길이어야 함: {info}")
        self.assertIn("W", info["blocked_directions"], f"서쪽(W)이 막힌 길이어야 함: {info}")
        self.assertIn("E", info["frontier_points"])
        self.assertGreater(info["frontier_points"]["E"][0], st.pos_x)
        self.assertIn("열린 길", info["summary_ko"])

        # 안개 걷어내기 4색 시맨틱 렌더링 검증 (청회 미탐색 안개 / 어두운 바닥 통로 / 어두운 붉은 막힌 영역 / 연두 열린 경계)
        rendered = st.render_stitched_map_bgr(512, show_target=False)
        self.assertIsNotNone(rendered)
        b, g, r = rendered[:, :, 0], rendered[:, :, 1], rendered[:, :, 2]
        fog_bg_px = int(((b >= 38) & (b <= 50) & (g >= 32) & (g <= 44) & (r >= 24) & (r <= 36)).sum())
        walkable_px = int(((b >= 10) & (b <= 20) & (g >= 10) & (g <= 20) & (r >= 14) & (r <= 24)).sum())
        blocked_px = int(((r >= 44) & (r <= 62) & (b >= 20) & (b <= 36) & (g >= 14) & (g <= 28)).sum())
        frontier_px = int(((g >= 230) & (r >= 110) & (r <= 155) & (b >= 90) & (b <= 135)).sum())
        self.assertGreater(fog_bg_px, 500, "미탐색 청회 안개 배경이 렌더링되지 않았습니다")
        self.assertGreater(walkable_px, 500, "안개가 걷힌 어두운 통로 바닥이 렌더링되지 않았습니다")
        self.assertGreater(blocked_px, 50, "막힌 장애물 어두운 붉은 영역이 렌더링되지 않았습니다")
        self.assertGreater(frontier_px, 30, "미탐색 안개로 열린 연두색 경계선이 렌더링되지 않았습니다")

    def test_cave_glare_rejected_and_stray_noise_never_creates_giant_convex_hull(self) -> None:
        """멀리 떨어진 노이즈 파편이 있어도 거대한 검은 볼록 껍질이 안개를 뚫지 않고, 동굴 푸른 반사광을 차단해야 함."""
        from minimap_stitcher import extract_map_wall_and_fog_masks

        # 1) 멀리 떨어진 노이즈 파편 3개가 삼각형을 이루어도 볼록 껍질로 거대한 검은 영역이 생기면 안 됨
        st = MinimapStitcher()
        cx, cy = int(round(st.pos_x)), int(round(st.pos_y))
        cv2.line(st.wall_canvas, (cx - 40, cy - 30), (cx + 40, cy - 30), 255, 3)
        cv2.line(st.wall_canvas, (cx - 350, cy - 300), (cx - 310, cy - 300), 255, 3)
        cv2.line(st.wall_canvas, (cx + 350, cy - 300), (cx + 310, cy - 300), 255, 3)
        cv2.line(st.wall_canvas, (cx, cy + 350), (cx + 40, cy + 350), 255, 3)
        st.canvas = st.wall_canvas.copy()
        st._conf = (st.wall_canvas > 0).astype(np.float32)

        rendered = st.render_stitched_map_bgr(512, show_target=False)
        self.assertIsNotNone(rendered)
        b, g, r = rendered[:, :, 0], rendered[:, :, 1], rendered[:, :, 2]
        fog_ratio = float(((b >= 38) & (b <= 50) & (g >= 32) & (g <= 44) & (r >= 24) & (r <= 36)).mean())
        self.assertGreater(fog_ratio, 0.55, f"볼록 껍질 과잉 안개 걷힘 발생: 미탐색 안개 비율 {fog_ratio:.2%}")

        # 2) 실제 동굴 첫 입장 스샷(으스스한 덩굴)에서 동굴 푸른 반사광 파편 차단 + 과잉 안개 걷힘 없음 검증
        cave_shot = Path(
            r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797306219060_3bcaebfc.jpg"
        )
        if cave_shot.is_file():
            img = cv2.imread(str(cave_shot))
            wm, fm, _is_tab = extract_map_wall_and_fog_masks(img)
            self.assertLess(int((fm > 0).sum()), 180, f"동굴 푸른 반사광이 fog_mask에 과다 유입됨: {int((fm > 0).sum())}px")
            st_cave = MinimapStitcher()
            st_cave.update(img, zone_name="으스스한 덩굴")
            ren_cave = st_cave.render_stitched_map_bgr(512, show_target=False)
            if ren_cave is not None:
                bc, gc, rc = ren_cave[:, :, 0], ren_cave[:, :, 1], ren_cave[:, :, 2]
                # 원본 모자이크 배경(BGR 10,10,12) 또는 안개 배경(BGR 44,38,30) 비율이 60% 이상 유지되어야 함
                is_mosaic_bg = (bc <= 18) & (gc <= 18) & (rc <= 20)
                is_slate_fog = (bc >= 38) & (bc <= 50) & (gc >= 32) & (gc <= 44) & (rc >= 24) & (rc <= 36)
                cave_fog_ratio = float((is_mosaic_bg | is_slate_fog).mean())
                self.assertGreater(cave_fog_ratio, 0.60, f"첫 입장 동굴에서 미탐색 배경이 과잉 오염됨: {cave_fog_ratio:.2%}")

        # 3) 실제 거점(Waypoint) 원형 파란 룬 스샷에서 3D 파란 광원 후광(거점·체크포인트)은 0px 차단, 우하단 진짜 지도는 보존 검증
        wp_shot = Path(
            r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797306469252_a7b021f1.jpg"
        )
        if wp_shot.is_file():
            wp_img = cv2.imread(str(wp_shot))
            wm_wp, fm_wp, is_tab_wp = extract_map_wall_and_fog_masks(wp_img)
            self.assertTrue(is_tab_wp)
            mh_w, mw_w = wm_wp.shape[:2]
            # 중앙 좌측 거점 원형 룬 영역(x: 28~58%, y: 20~56%)에 오탐 픽셀 0개!
            wp_roi = (wm_wp | fm_wp)[int(mh_w * 0.20) : int(mh_w * 0.56), int(mw_w * 0.28) : int(mw_w * 0.58)]
            self.assertEqual(int((wp_roi > 0).sum()), 0, f"거점 파란 룬이 지도로 오탐됨: {int((wp_roi > 0).sum())}px")
            # 우하단 진짜 연보라 벽선 + 밝은 하늘색 안개선 보존
            self.assertGreaterEqual(int((wm_wp > 0).sum()), 1200)
            self.assertGreaterEqual(int((fm_wp > 0).sum()), 300)

    def test_corner_minimap_mosaic_latest_overwrites_and_tab_assist_never_overwrites_corner(self) -> None:
        """1순위 코너 미니맵 원본 컬러 최신순 덮어쓰기(priority=2) + 2순위 Tab 어시스트는 빈 곳(priority=0)만 채움(priority=1)."""
        st = MinimapStitcher()
        self.assertTrue(hasattr(st, "mosaic_bgr"))
        self.assertTrue(hasattr(st, "mosaic_priority"))
        self.assertEqual(st.mosaic_bgr.shape, (st.canvas_size, st.canvas_size, 3))
        self.assertEqual(st.mosaic_priority.shape, (st.canvas_size, st.canvas_size))

        # 1) 첫 번째 코너 미니맵 프레임: 회색 통로 + 연보라 벽 + 오른쪽 하늘색 안개 호
        f1 = np.full((720, 1280, 3), 6, dtype=np.uint8)
        mx0, my0 = int(1280 * 0.74), int(720 * 0.02)
        mw_c, mh_c = int(1280 * 0.25), int(720 * 0.28)
        mini1 = np.full((mh_c, mw_c, 3), 6, dtype=np.uint8)
        cv2.rectangle(mini1, (40, 40), (mw_c - 40, mh_c - 40), (28, 24, 19), -1)  # 탐색된 회색 바닥
        cv2.rectangle(mini1, (40, 40), (mw_c - 40, mh_c - 40), (210, 170, 185), 3)  # 연보라 벽
        cv2.line(mini1, (mw_c - 40, 50), (mw_c - 40, mh_c - 50), (240, 200, 60), 4)  # 오른쪽 하늘색 안개선
        f1[my0 : my0 + mh_c, mx0 : mx0 + mw_c] = mini1

        st.update(f1, zone_name="으스스한 덩굴")
        self.assertGreater(int((st.mosaic_priority == 2).sum()), 1000)

        # 2) 두 번째 코너 미니맵 프레임: 같은 위치의 하늘색 안개선이 걷히고 회색 바닥(BGR 28,24,19)으로 최신 덮어쓰기!
        f2 = f1.copy()
        mini2 = mini1.copy()
        cv2.line(mini2, (mw_c - 40, 50), (mw_c - 40, mh_c - 50), (28, 24, 19), 6)
        f2[my0 : my0 + mh_c, mx0 : mx0 + mw_c] = mini2
        st.update(f2, zone_name="으스스한 덩굴")

        # 코너 영역 스냅샷 저장 (Tab 어시스트가 절대 덮어쓰지 않아야 함!)
        p2_mask = st.mosaic_priority == 2
        p2_before = st.mosaic_bgr[p2_mask].copy()

        # 3) Tab 어시스트 프레임: 기존 코너 영역과 겹치면서 바깥 미탐색 영역까지 뻗은 연보라 벽선
        f_tab = np.full((720, 1280, 3), 6, dtype=np.uint8)
        cv2.rectangle(f_tab, (160, 120), (1100, 560), (210, 170, 185), 3)
        cv2.line(f_tab, (220, 180), (980, 180), (240, 200, 60), 3)
        st.update(f_tab, zone_name="으스스한 덩굴")

        # priority == 2 영역은 1픽셀도 변조되지 않고 그대로 유지!
        self.assertTrue(np.array_equal(st.mosaic_bgr[p2_mask], p2_before))
        self.assertTrue(np.all(st.mosaic_priority[p2_mask] == 2))

        # 영구 저장 / 복원 시에도 mosaic_bgr / mosaic_priority 유지 확인
        with tempfile.TemporaryDirectory() as tmpdir:
            save_p = Path(tmpdir) / "mosaic_test.npz"
            st.persist_path = save_p
            st.save_state()
            st2 = MinimapStitcher(persist_path=save_p)
            self.assertEqual(int((st2.mosaic_priority == 2).sum()), int((st.mosaic_priority == 2).sum()))

    def test_predicted_target_projects_beyond_fog_edge_into_unexplored_area(self) -> None:
        """◎ TARGET이 이미 밝혀진 바닥(priority>0) 안이 아니라 하늘색 안개선 너머 미탐색 영역(priority==0)에 투사됨을 검증."""
        st = MinimapStitcher()
        cx, cy = int(round(st.pos_x)), int(round(st.pos_y))
        # 반경 80px 밝혀진 바닥(priority=2) + 동쪽(cx+75, cy)에 하늘색 안개 호
        cv2.circle(st.mosaic_priority, (cx, cy), 80, 2, -1)
        cv2.circle(st.mosaic_bgr, (cx, cy), 80, (28, 24, 19), -1)
        cv2.line(st.fog_canvas, (cx + 75, cy - 30), (cx + 75, cy + 30), 255, 4)
        st._fog_conf = (st.fog_canvas > 0).astype(np.float32)
        st.canvas = st.fog_canvas.copy()
        st._conf = st._fog_conf.copy()

        st.set_predicted_direction("E", 0.75)
        tgt = st.compute_predicted_target()
        self.assertIsNotNone(tgt)
        tx, ty = tgt
        # 안개선(cx+75) 자체 또는 바깥 최대 +12px 이내(priority==0)에 정확히 고정되어야 함!
        self.assertGreaterEqual(tx, cx + 75.0, f"TARGET이 안개선 안쪽으로 후퇴함: tx={tx}, cx={cx}")
        self.assertLessEqual(tx, cx + 92.0, f"TARGET이 안개선 경계(+12px)에서 너무 멀리 튕김: tx={tx}, cx={cx}")
        self.assertEqual(
            int(st.mosaic_priority[int(round(ty)), int(round(tx))]),
            0,
            "TARGET이 이미 밝혀진 바닥 안쪽에 찍힘 (미탐색 안개 영역 priority==0 이어야 함)",
        )

    def test_render_hides_green_trail_by_default_and_shows_only_when_requested(self) -> None:
        """기본 렌더링(show_trail=False)에서는 초록 발자취 선을 그리지 않고, show_trail=True일 때만 그려야 함."""
        st = MinimapStitcher()
        cx, cy = int(round(st.pos_x)), int(round(st.pos_y))
        cv2.line(st.wall_canvas, (cx - 120, cy - 80), (cx + 120, cy - 80), 255, 3)
        st.canvas = st.wall_canvas.copy()
        st._conf = (st.wall_canvas > 0).astype(np.float32)
        st.trail = [(cx - 90.0, cy), (cx - 45.0, cy), (float(cx), float(cy))]

        def _count_green_trail_px(img: np.ndarray) -> int:
            b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
            # 초록 발자취 BGR(94, 197, 34) 전용 검출
            return int(((g >= 175) & (g <= 215) & (b >= 70) & (b <= 115) & (r >= 15) & (r <= 55)).sum())

        img_default = st.render_stitched_map_bgr(512, show_target=False)
        self.assertIsNotNone(img_default)
        self.assertEqual(
            _count_green_trail_px(img_default),
            0,
            "기본 렌더링(show_trail=False)에 초록 발자취 선이 그려졌습니다",
        )

        img_with_trail = st.render_stitched_map_bgr(512, show_target=False, show_trail=True)
        self.assertIsNotNone(img_with_trail)
        self.assertGreater(
            _count_green_trail_px(img_with_trail),
            40,
            "show_trail=True 명시 시 초록 발자취 선이 그려져야 합니다",
        )

    def test_corner_minimap_rect_is_height_based_square_excluding_forest_and_quest_text(self) -> None:
        """와이드 1920x1080에서 우상단 코너 미니맵 크롭은 왼쪽 3D 숲과 하단 퀘스트 글자를 제외한 정사각형이어야 함."""
        from minimap_stitcher import _corner_minimap_rect

        mx0, my0, mx1, my1 = _corner_minimap_rect(1920, 1080)
        self.assertGreaterEqual(mx0, 1620, f"왼쪽 3D 숲이 포함됨: mx0={mx0}")
        self.assertLessEqual(my1, 275, f"하단 퀘스트 텍스트가 포함됨: my1={my1}")
        self.assertLessEqual(abs((mx1 - mx0) - (my1 - my0)), 2, f"정사각형이 아님: {(mx1 - mx0)}x{(my1 - my0)}")

    def test_corner_minimap_masks_outer_16px_border_pinned_icons_from_mosaic(self) -> None:
        """코너 미니맵 사방 테두리(0~12px)의 고정 핀 아이콘은 mosaic_bgr에 복사되지 않고 내부만 복사되어야 함."""
        from minimap_stitcher import _corner_minimap_rect, extract_corner_minimap_patch

        frame = np.full((1080, 1920, 3), 8, dtype=np.uint8)
        mx0, my0, mx1, my1 = _corner_minimap_rect(1920, 1080)
        # 내부 통로 바닥 (중앙 영역)
        frame[my0 + 40 : my1 - 40, mx0 + 40 : mx1 - 40] = (42, 36, 32)
        # 사방 테두리(0~6px 안쪽)에 밝은 주황색 고정 핀 아이콘 배치
        cv2.rectangle(frame, (mx0 + 2, my0 + 2), (mx0 + 7, my0 + 7), (0, 145, 255), -1)
        cv2.rectangle(frame, (mx1 - 7, my1 - 7), (mx1 - 2, my1 - 2), (0, 145, 255), -1)

        patch, content = extract_corner_minimap_patch(frame)
        self.assertIsNotNone(patch)
        self.assertIsNotNone(content)
        # 384x384 패치의 사방 0~15px 테두리는 content 마스크가 0이어야 함
        self.assertEqual(int((content[:16, :] > 0).sum()), 0, "상단 16px 테두리 아이콘이 마스킹되지 않음")
        self.assertEqual(int((content[-16:, :] > 0).sum()), 0, "하단 16px 테두리 아이콘이 마스킹되지 않음")
        self.assertEqual(int((content[:, :16] > 0).sum()), 0, "좌측 16px 테두리 아이콘이 마스킹되지 않음")
        self.assertEqual(int((content[:, -16:] > 0).sum()), 0, "우측 16px 테두리 아이콘이 마스킹되지 않음")
        # 중앙 내부 통로는 정상 보존
        ph, pw = content.shape[:2]
        self.assertGreater(int((content[ph // 3 : 2 * ph // 3, pw // 3 : 2 * pw // 3] > 0).sum()), 5000)

    def test_analyze_open_directions_rejects_small_checkpoint_icon_and_keeps_long_fog_arc(self) -> None:
        """서쪽(W)에 긴 하늘색 안개 호(120px), 북동쪽(NE)에 작은 체크포인트 크기 파란 아이콘(12x12) -> open_directions는 W만."""
        st = MinimapStitcher()
        cx, cy = int(round(st.pos_x)), int(round(st.pos_y))
        # 서쪽(W)에 길게 이어진 진짜 안개 호 (120px)
        cv2.line(st.fog_canvas, (cx - 110, cy - 60), (cx - 110, cy + 60), 255, 4)
        # 북동쪽(NE)에 작은 체크포인트 크기 파란 아이콘 (12x12)
        cv2.rectangle(st.fog_canvas, (cx + 75, cy - 85), (cx + 86, cy - 74), 255, -1)
        st._fog_conf = (st.fog_canvas > 0).astype(np.float32)
        st.canvas = st.fog_canvas.copy()
        st._conf = st._fog_conf.copy()

        info = st.analyze_open_directions()
        self.assertIn("W", info["open_directions"], f"서쪽 긴 안개 호가 열린 길로 잡혀야 함: {info}")
        self.assertNotIn("NE", info["open_directions"], f"북동쪽 작은 체크포인트 아이콘이 열린 길로 오인됨: {info}")
        self.assertIn("NE", info["blocked_directions"])

    def test_passive_tree_screenshot_and_sparse_corner_ui_never_pollute_mosaic(self) -> None:
        """실제 패시브 트리 스샷 및 윤곽선 <40px 비미니맵 UI는 mosaic_bgr에 0px도 오염시키지 않아야 함."""
        st = MinimapStitcher()
        real_passive_path = Path(
            r"C:/Users/NX3GAMES/.gemini/antigravity/brain/4f659f31-bff0-49e8-86b0-a14104f083e6/.user_uploaded/media_1797310542047_1bda02ec.jpg"
        )
        if real_passive_path.exists():
            passive_bgr = cv2.imread(str(real_passive_path))
            self.assertIsNotNone(passive_bgr)
            st.update(passive_bgr, "그렐우드")
            self.assertEqual(
                int((st.mosaic_priority > 0).sum()),
                0,
                "패시브 트리 우상단 UI가 mosaic_bgr에 오염되었습니다",
            )

        # 합성 테스트: 코너 우상단에 비미니맵 UI 패널 + 작은 파란 잡음(15~39px)이 섞여 있어도 모자이크 오염 0px
        from unittest.mock import patch

        fake_ui = np.full((1080, 1920, 3), 40, dtype=np.uint8)
        sparse_wall = np.zeros((384, 384), dtype=np.uint8)
        sparse_wall[100:105, 100:105] = 255  # 25px (< 40px)
        sparse_fog = np.zeros((384, 384), dtype=np.uint8)
        st2 = MinimapStitcher()
        with patch(
            "minimap_stitcher.extract_map_wall_and_fog_masks",
            return_value=(sparse_wall, sparse_fog, False),
        ):
            st2.update(fake_ui, "그렐우드")
        self.assertEqual(
            int((st2.mosaic_priority > 0).sum()),
            0,
            "윤곽선 합 40px 미만 코너 UI 프레임이 mosaic_bgr에 오염되었습니다",
        )

    def test_default_stitcher_skips_tab_frames_and_preserves_clean_corner_mosaic(self) -> None:
        """allow_tab_assist=False 모드에서는 Tab 프레임이 들어와도 mosaic/canvas에 0px도 그리지 않아야 함."""
        from unittest.mock import patch

        st = MinimapStitcher(allow_tab_assist=False)
        tab_wall = np.zeros((560, 896), dtype=np.uint8)
        cv2.line(tab_wall, (100, 100), (700, 100), 255, 4)
        tab_fog = np.zeros((560, 896), dtype=np.uint8)
        cv2.line(tab_fog, (100, 400), (700, 400), 255, 4)
        dummy_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)

        with patch(
            "minimap_stitcher.extract_map_wall_and_fog_masks",
            return_value=(tab_wall, tab_fog, True),
        ):
            dx, dy = st.update(dummy_bgr, "그렐우드")

        self.assertEqual((dx, dy), (0.0, 0.0))
        self.assertEqual(int((st.mosaic_priority > 0).sum()), 0, "기본 모드에서 Tab 어시스트가 모자이크에 그려짐")
        self.assertEqual(int((st.canvas > 0).sum()), 0, "기본 모드에서 Tab 외곽선이 캔버스에 그려짐")

    def test_corner_minimap_masks_outer_22px_border_orange_door_icon(self) -> None:
        """코너 미니맵 사방 22px 테두리 안쪽에 핀 고정된 주황 문 아이콘은 content_mask에서 0으로 차단되어야 함."""
        from minimap_stitcher import _corner_minimap_rect, extract_corner_minimap_patch

        frame = np.full((1080, 1920, 3), 8, dtype=np.uint8)
        mx0, my0, mx1, my1 = _corner_minimap_rect(1920, 1080)
        frame[my0 + 40 : my1 - 40, mx0 + 40 : mx1 - 40] = (45, 38, 34)
        # 패치(384x384) 기준 ~19px 위치에 해당하는 주황 문 아이콘 배치
        frame[my0 + 10 : my0 + 15, mx0 + 80 : mx0 + 95] = (0, 145, 255)

        patch, content = extract_corner_minimap_patch(frame)
        self.assertIsNotNone(patch)
        self.assertIsNotNone(content)
        self.assertEqual(int((content[:22, :] > 0).sum()), 0, "상단 22px 테두리 주황 문 잔상이 차단되지 않음")
        self.assertEqual(int((content[-22:, :] > 0).sum()), 0, "하단 22px 테두리 잔상이 차단되지 않음")
        self.assertEqual(int((content[:, :22] > 0).sum()), 0, "좌측 22px 테두리 잔상이 차단되지 않음")
        self.assertEqual(int((content[:, -22:] > 0).sum()), 0, "우측 22px 테두리 잔상이 차단되지 않음")

    def test_compute_predicted_target_prefers_near_fog_arc_over_distant_400px_fog_and_clamps_distance(self) -> None:
        """400px 먼 안개와 90px 가까운 열린 안개가 같은 방향(E)에 있을 때, 90px 가까운 안개를 우선 선택하고 최대 거리 <=260px 유지."""
        import math

        st = MinimapStitcher()
        cx, cy = int(round(st.pos_x)), int(round(st.pos_y))
        # E 방향 90px에 가까운 유효 안개 호 (길이 60px)
        cv2.line(st.fog_canvas, (cx + 90, cy - 30), (cx + 90, cy + 30), 255, 4)
        # 같은 E 방향 400px에 훨씬 큰 먼 안개 호 (길이 220px)
        cv2.line(st.fog_canvas, (cx + 400, cy - 110), (cx + 400, cy + 110), 255, 5)
        st._fog_conf = (st.fog_canvas > 0).astype(np.float32)
        st.canvas = st.fog_canvas.copy()
        st._conf = st._fog_conf.copy()

        open_info = st.analyze_open_directions()
        self.assertIn("E", open_info["frontier_points"])
        fx, fy = open_info["frontier_points"]["E"]
        f_dist = math.hypot(fx - st.pos_x, fy - st.pos_y)
        self.assertLessEqual(f_dist, 160.0, f"400px 먼 안개 대신 90px 가까운 안개를 골라야 함: dist={f_dist:.1f}")

        st.set_predicted_direction("E", 0.85)
        tgt = st.compute_predicted_target()
        self.assertIsNotNone(tgt)
        t_dist = math.hypot(tgt[0] - st.pos_x, tgt[1] - st.pos_y)
        self.assertLessEqual(t_dist, 260.0, f"◎ TARGET이 260px 너머로 튕겨 나감: dist={t_dist:.1f}")
        self.assertGreaterEqual(t_dist, 48.0)

    def test_checkpoint_warp_relocalizes_player_position_on_canvas(self) -> None:
        """맵의 A(좌하단)와 B(우상단)가 그려진 상태에서 A -> B 체크포인트 워프 시 pos_x, pos_y가 B로 즉시 재동기화되어야 함."""
        import math
        from unittest.mock import patch

        st = MinimapStitcher()
        cx, cy = int(round(st.pos_x)), int(round(st.pos_y))
        # A 지점(좌하단: cx-280, cy+260)에 고유한 L자 방 패턴
        ax, ay = cx - 280, cy + 260
        cv2.line(st.canvas, (ax - 90, ay - 70), (ax - 90, ay + 80), 255, 4)
        cv2.line(st.canvas, (ax - 90, ay + 80), (ax + 90, ay + 80), 255, 4)
        cv2.circle(st.canvas, (ax - 30, ay - 10), 26, 255, 3)

        # B 지점(우상단: cx+310, cy-270)에 전혀 다른 T자+삼각형 교차로 패턴
        bx, by = cx + 310, cy - 270
        cv2.line(st.canvas, (bx - 100, by - 50), (bx + 100, by - 50), 255, 4)
        cv2.line(st.canvas, (bx, by - 50), (bx, by + 95), 255, 4)
        cv2.line(st.canvas, (bx + 30, by + 10), (bx + 110, by + 70), 255, 4)
        cv2.line(st.canvas, (bx + 110, by + 70), (bx + 30, by + 70), 255, 4)
        st.wall_canvas = st.canvas.copy()
        st._conf = (st.canvas > 0).astype(np.float32) * 3.0

        # A 지점과 B 지점의 384x384 코너 미니맵 마스크 추출
        h_half = 192
        mask_a = st.canvas[ay - h_half : ay + h_half, ax - h_half : ax + h_half].copy()
        mask_b = st.canvas[by - h_half : by + h_half, bx - h_half : bx + h_half].copy()
        empty_fog = np.zeros_like(mask_a)
        dummy_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)

        # 1) 현재 캐릭터는 A 지점에 서 있음
        st.pos_x, st.pos_y = float(ax), float(ay)
        with patch(
            "minimap_stitcher.extract_map_wall_and_fog_masks",
            return_value=(mask_a, empty_fog, False),
        ):
            st.update(dummy_bgr, "그렐우드")

        # 2) 다음 프레임에 갑자기 B 지점으로 체크포인트 순간이동(워프, ~790px 점프!)
        with patch(
            "minimap_stitcher.extract_map_wall_and_fog_masks",
            return_value=(mask_b, empty_fog, False),
        ):
            st.update(dummy_bgr, "그렐우드")

        err = math.hypot(st.pos_x - bx, st.pos_y - by)
        self.assertLessEqual(
            err,
            14.0,
            f"체크포인트 워프 후 B({bx},{by})로 재동기화되지 않음: pos=({st.pos_x:.1f},{st.pos_y:.1f}), err={err:.1f}",
        )

    def test_detect_orange_doors_distinguishes_start_entrance_vs_new_exit(self) -> None:
        """모자이크 위 주황색 구역 문 아이콘을 감지하고 START 110px 이내 시작 입구와 새 출구를 구분해야 함."""
        st = MinimapStitcher()
        cx, cy = int(round(st.pos_x)), int(round(st.pos_y))
        st.start_x, st.start_y = float(cx - 200), float(cy)
        st._start_recorded = True
        st.mosaic_priority[cy - 260 : cy + 260, cx - 260 : cx + 260] = 2
        st.mosaic_bgr[cy - 260 : cy + 260, cx - 260 : cx + 260] = (32, 28, 26)
        # 1) 시작점 근처(30px) 주황색 문 아이콘 (10x12 = 120px) -> is_near_start=True
        cv2.rectangle(st.mosaic_bgr, (cx - 175, cy - 6), (cx - 165, cy + 6), (0, 140, 255), -1)
        # 2) 동쪽 멀리(200px, 시작점에서 400px) 새 출구 주황색 문 아이콘 -> is_near_start=False
        cv2.rectangle(st.mosaic_bgr, (cx + 195, cy - 6), (cx + 205, cy + 6), (0, 140, 255), -1)

        doors = st.detect_orange_doors_on_mosaic()
        self.assertEqual(len(doors), 2, f"주황색 문 2개가 감지되어야 함: {doors}")
        new_doors = [d for d in doors if not d[4]]
        start_doors = [d for d in doors if d[4]]
        self.assertEqual(len(new_doors), 1)
        self.assertEqual(len(start_doors), 1)
        self.assertEqual(new_doors[0][2], "E")
        self.assertEqual(start_doors[0][2], "W")

        ctx = st.get_exploration_context_text()
        self.assertIn("START", ctx)
        self.assertIn("E", ctx)

    def test_walkable_path_bfs_routes_around_wall_and_live_bearing_uses_it(self) -> None:
        """직선 동쪽(E)이 세로 벽으로 막혀 있고 남쪽(S) 우회 통로가 열려 있을 때 BFS가 남쪽(S/SE) 우회 각도를 반환해야 함."""
        import math

        st = MinimapStitcher()
        cx, cy = int(round(st.pos_x)), int(round(st.pos_y))
        # 탐색된 보행 가능 영역 (400x400)
        st.mosaic_priority[cy - 200 : cy + 200, cx - 200 : cx + 200] = 2
        st.mosaic_bgr[cy - 200 : cy + 200, cx - 200 : cx + 200] = (35, 32, 30)
        # 동쪽 40px 앞에 세로 벽(y: cy-180 .. cy+90) 설치 -> 남쪽(y > cy+90)으로만 돌아갈 수 있음!
        cv2.line(st.wall_canvas, (cx + 40, cy - 180), (cx + 40, cy + 90), 255, 8)
        st.canvas = st.wall_canvas.copy()
        st._conf = (st.wall_canvas > 0).astype(np.float32) * 3.0

        # 목표는 벽 너머 동쪽(cx+140, cy)
        bearing = st.compute_walkable_path_bearing(float(cx + 140), float(cy))
        self.assertIsNotNone(bearing)
        # 남쪽(90°) ~ 남동쪽(45~135°) 방향이어야 하며 직선 동쪽(0°)이 아님
        self.assertGreaterEqual(bearing, 30.0, f"벽을 뚫고 동쪽(0°)으로 가면 안 됨: bearing={bearing:.1f}")
        self.assertLessEqual(bearing, 150.0, f"남쪽 우회 방향이어야 함: bearing={bearing:.1f}")

        # get_live_target_bearing도 벽이 막고 있을 때 BFS 우회 각도를 사용해야 함
        st._target_dir = "E"
        st._target_conf = 0.85
        st._target_world_pos = (float(cx + 140), float(cy))
        live = st.get_live_target_bearing()
        self.assertIsNotNone(live)
        live_ang = live[0] % 360.0
        self.assertGreaterEqual(live_ang, 30.0, f"get_live_target_bearing이 벽 우회 BFS 각도를 쓰지 않음: {live_ang:.1f}")
        self.assertLessEqual(live_ang, 150.0)

    def test_align_to_canvas_integer_1px_lock_zero_drift_with_heavy_new_terrain(self) -> None:
        """앞쪽에 새로운 벽이 대량 추가된 프레임에서 (+4.3, -3.7) 어긋난 추정 좌표로 _align_to_canvas 호출 시 정확히 0.0px 정수 잠금."""
        st = MinimapStitcher()
        true_x, true_y = 1024, 1024
        # 도화지에 기존 ㄱ자 + 십자 벽 패턴 그리기
        cv2.line(st.canvas, (true_x - 80, true_y - 60), (true_x + 40, true_y - 60), 255, 2)
        cv2.line(st.canvas, (true_x - 80, true_y - 60), (true_x - 80, true_y + 70), 255, 2)
        cv2.line(st.canvas, (true_x - 20, true_y - 20), (true_x + 30, true_y - 20), 255, 2)
        cv2.line(st.canvas, (true_x + 5, true_y - 45), (true_x + 5, true_y + 15), 255, 2)
        st.wall_canvas = st.canvas.copy()
        st._conf = (st.canvas > 0).astype(np.float32) * 3.0

        # 현재 프레임 마스크: 기존 벽 + 우측/하단에 대량의 새 지형 벽 추가 (phaseCorrelate라면 새 지형 쪽으로 끌림!)
        h_half = 192
        mask = st.canvas[true_y - h_half : true_y + h_half, true_x - h_half : true_x + h_half].copy()
        cv2.line(mask, (h_half + 70, h_half - 120), (h_half + 160, h_half - 120), 255, 3)
        cv2.line(mask, (h_half + 160, h_half - 120), (h_half + 160, h_half + 130), 255, 3)
        cv2.line(mask, (h_half + 50, h_half + 130), (h_half + 160, h_half + 130), 255, 3)

        est_x = float(true_x) + 4.3
        est_y = float(true_y) - 3.7
        corr_dx, corr_dy, score = st._align_to_canvas(mask, est_x, est_y)
        locked_x = est_x + corr_dx
        locked_y = est_y + corr_dy

        self.assertGreater(score, 0.25)
        self.assertAlmostEqual(locked_x, float(true_x), places=4, msg=f"X 정수 잠금 실패: {locked_x} != {true_x}")
        self.assertAlmostEqual(locked_y, float(true_y), places=4, msg=f"Y 정수 잠금 실패: {locked_y} != {true_y}")

    def test_warp_to_unexplored_area_recovers_after_3_lost_frames_and_resumes_updating(self) -> None:
        """순간이동 후 미탐색 영역 프레임이 3회 연속 미정합돼도 영구 동결되지 않고 기준 프레임을 재동기화해 다음 이동을 정상 추적해야 함."""
        from unittest.mock import patch

        st = MinimapStitcher()
        dummy_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
        empty_fog = np.zeros((384, 384), dtype=np.uint8)

        # 1) 초기 위치 패턴 A (좌상단 직사각형 + 대각선)
        mask_a = np.zeros((384, 384), dtype=np.uint8)
        cv2.rectangle(mask_a, (60, 60), (150, 140), 255, 3)
        cv2.line(mask_a, (60, 140), (180, 220), 255, 3)

        # 2) 순간이동 후 전혀 다른 미탐색 영역 패턴 B (우하단 원 + 십자)
        mask_b = np.zeros((384, 384), dtype=np.uint8)
        cv2.circle(mask_b, (250, 240), 42, 255, 3)
        cv2.line(mask_b, (210, 240), (290, 240), 255, 3)
        cv2.line(mask_b, (250, 200), (250, 280), 255, 3)

        # 3) 패턴 B에서 캐릭터가 동쪽(+20, +10)으로 이동 -> 미니맵 패턴은 (-20, -10) 이동
        mask_b_moved = np.zeros((384, 384), dtype=np.uint8)
        cv2.circle(mask_b_moved, (230, 230), 42, 255, 3)
        cv2.line(mask_b_moved, (190, 230), (270, 230), 255, 3)
        cv2.line(mask_b_moved, (230, 190), (230, 270), 255, 3)

        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(mask_a, empty_fog, False)):
            st.update(dummy_bgr, "그렐우드")

        # 미탐색 영역 패턴 B가 3회 연속 유입 (순간이동 직후)
        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(mask_b, empty_fog, False)):
            st.update(dummy_bgr, "그렐우드")
            st.update(dummy_bgr, "그렐우드")
            st.update(dummy_bgr, "그렐우드")

        # 4번째 프레임: 이동 발생 -> 영구 멈춤 없이 정상 갱신되어야 함!
        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(mask_b_moved, empty_fog, False)):
            dx, dy = st.update(dummy_bgr, "그렐우드")

        self.assertGreater(
            abs(dx) + abs(dy),
            8.0,
            f"순간이동 후 3회 미정합 뒤에도 미니맵이 영구 동결됨: dx={dx:.2f}, dy={dy:.2f}",
        )

    def test_localize_near_pos_handles_escape_shot_jump_with_zero_error_despite_corrupted_prev_frame(self) -> None:
        """직전 프레임(_prev_f32)이 노이즈로 오염돼 있어도 (+48, -32) 탈출 사격 점프 시 ±64px 도화지 직접 잠금으로 0.0px 오차 정합해야 함."""
        from unittest.mock import patch

        st = MinimapStitcher()
        cx, cy = int(round(st.pos_x)), int(round(st.pos_y))
        # 비대칭 미로 패턴을 도화지에 배치
        cv2.line(st.canvas, (cx - 110, cy - 80), (cx + 120, cy - 80), 255, 3)
        cv2.line(st.canvas, (cx - 110, cy - 80), (cx - 110, cy + 95), 255, 3)
        cv2.line(st.canvas, (cx + 30, cy - 80), (cx + 30, cy + 50), 255, 3)
        cv2.circle(st.canvas, (cx - 45, cy + 25), 28, 255, 3)
        cv2.line(st.canvas, (cx + 30, cy + 50), (cx + 135, cy + 10), 255, 3)
        st.wall_canvas = st.canvas.copy()
        st._conf = (st.canvas > 0).astype(np.float32) * 3.0

        h_half = 192
        mask_0 = st.canvas[cy - h_half : cy + h_half, cx - h_half : cx + h_half].copy()
        # 캐릭터가 (+48, -32)로 순간 점프 -> 새 중심 (cx+48, cy-32)
        target_x, target_y = cx + 48, cy - 32
        mask_jump = st.canvas[
            target_y - h_half : target_y + h_half,
            target_x - h_half : target_x + h_half,
        ].copy()
        empty_fog = np.zeros_like(mask_0)
        dummy_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)

        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(mask_0, empty_fog, False)):
            st.update(dummy_bgr, "오검 마을")

        # 1) _localize_near_pos 직접 호출 검증 (0.0px 오차 정수 좌표 반환)
        loc = st._localize_near_pos(mask_jump, float(cx), float(cy), search_r=64)
        self.assertIsNotNone(loc)
        self.assertEqual(loc[0], float(target_x))
        self.assertEqual(loc[1], float(target_y))
        self.assertGreaterEqual(loc[2], 0.25)

        # 2) 직전 프레임(_prev_f32)이 무작위 노이즈로 오염되어 있어도 전역 재탐색(_relocalize_on_canvas) 없이
        #    1순위 _localize_near_pos만으로 (+48, -32) 점프를 0.0px 오차로 잠금해야 함!
        rng = np.random.default_rng(42)
        st._prev_f32 = rng.uniform(0.0, 255.0, size=st._prev_f32.shape).astype(np.float32)

        with (
            patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(mask_jump, empty_fog, False)),
            patch.object(st, "_relocalize_on_canvas", side_effect=AssertionError("1순위 _localize_near_pos가 먼저 잡아야 함")),
        ):
            dx, dy = st.update(dummy_bgr, "오검 마을")

        self.assertEqual(st.pos_x, float(target_x), f"X 좌표 0px 잠금 실패: got={st.pos_x}, expected={target_x}")
        self.assertEqual(st.pos_y, float(target_y), f"Y 좌표 0px 잠금 실패: got={st.pos_y}, expected={target_y}")
        self.assertEqual((dx, dy), (48.0, -32.0))
        self.assertEqual(st._lost_streak, 0)

    def test_long_straight_corridor_with_corner_does_not_slide_25px(self) -> None:
        """긴 직선 복도 + ㄱ자 코너에서 일반 이동(+6, 0) 시 25px 미끄러짐 없이 0.0px 정밀 잠금되어야 함."""
        from unittest.mock import patch

        st = MinimapStitcher()
        cx, cy = int(round(st.pos_x)), int(round(st.pos_y))
        # 긴 수평 직선 복도(320px) + 오른쪽 끝 ㄱ자 코너
        cv2.line(st.canvas, (cx - 160, cy - 26), (cx + 160, cy - 26), 255, 3)
        cv2.line(st.canvas, (cx - 160, cy + 26), (cx + 120, cy + 26), 255, 3)
        cv2.line(st.canvas, (cx + 160, cy - 26), (cx + 160, cy + 90), 255, 3)
        cv2.line(st.canvas, (cx + 120, cy + 26), (cx + 120, cy + 90), 255, 3)
        st.wall_canvas = st.canvas.copy()
        st._conf = (st.canvas > 0).astype(np.float32) * 3.0

        h_half = 192
        mask_0 = st.canvas[cy - h_half : cy + h_half, cx - h_half : cx + h_half].copy()
        target_x, target_y = cx + 6, cy
        mask_1 = st.canvas[
            target_y - h_half : target_y + h_half,
            target_x - h_half : target_x + h_half,
        ].copy()
        empty_fog = np.zeros_like(mask_0)
        dummy_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)

        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(mask_0, empty_fog, False)):
            st.update(dummy_bgr, "오검 마을")
        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(mask_1, empty_fog, False)):
            dx, dy = st.update(dummy_bgr, "오검 마을")

        self.assertEqual((dx, dy), (6.0, 0.0), f"긴 직선 복도에서 미끄러짐 발생: dx={dx}, dy={dy}")
        self.assertEqual((st.pos_x, st.pos_y), (float(target_x), float(target_y)))

    def test_detect_player_cross_offset_tracks_offcenter_player_marker(self) -> None:
        """코너 미니맵 내 주황색 플레이어 X 아이콘이 중심에서 (+40, +35) 벗어났을 때 정확히 검출하고 get_player_world_pos에 반영해야 함."""
        from minimap_stitcher import detect_player_cross_offset

        corner = np.full((384, 384, 3), (24, 22, 22), dtype=np.uint8)
        cx, cy = 192 + 40, 192 + 35
        # 밝은 주황/금색 X 아이콘 그리기 (크기 약 10x10px, 면적 ~40px)
        cv2.line(corner, (cx - 4, cy - 4), (cx + 4, cy + 4), (0, 145, 255), 2)
        cv2.line(corner, (cx - 4, cy + 4), (cx + 4, cy - 4), (0, 145, 255), 2)

        off = detect_player_cross_offset(corner)
        self.assertIsNotNone(off, "주황색 플레이어 X 아이콘 오프셋을 검출하지 못함")
        self.assertAlmostEqual(off[0], 40.0, delta=2.0)
        self.assertAlmostEqual(off[1], 35.0, delta=2.0)

        # 빈 이미지에서는 None 반환
        empty = np.full((384, 384, 3), (24, 22, 22), dtype=np.uint8)
        self.assertIsNone(detect_player_cross_offset(empty))

        # MinimapStitcher.get_player_world_pos() 검증
        st = MinimapStitcher()
        st.pos_x, st.pos_y = 1024.0, 1024.0
        st.player_offset_x, st.player_offset_y = off[0], off[1]
        px, py = st.get_player_world_pos()
        self.assertAlmostEqual(px, 1064.0, delta=2.0)
        self.assertAlmostEqual(py, 1059.0, delta=2.0)

    def test_detect_player_cross_offset_relaxed_hsv_and_real_screenshot(self) -> None:
        """얇고 약간 어두운 주황색 X(S=145, V=165, 8x6px)와 실제 사용자 코너 스샷에서 플레이어 X 오프셋을 정상 검출."""
        from minimap_stitcher import detect_player_cross_offset

        corner = np.full((384, 384, 3), (24, 22, 22), dtype=np.uint8)
        # HSV (16, 145, 165) -> BGR 변환
        orange_bgr = tuple(
            int(v)
            for v in cv2.cvtColor(np.array([[[16, 145, 165]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
        )
        cx, cy = 192 - 28, 192 + 18
        cv2.line(corner, (cx - 3, cy - 2), (cx + 3, cy + 2), orange_bgr, 1)
        cv2.line(corner, (cx - 3, cy + 2), (cx + 3, cy - 2), orange_bgr, 1)

        off = detect_player_cross_offset(corner)
        self.assertIsNotNone(off, "완화된 HSV(S=145, V=165, 8x6px) 주황색 X 아이콘 검출 실패")
        self.assertAlmostEqual(off[0], -28.0, delta=3.0)
        self.assertAlmostEqual(off[1], 18.0, delta=3.0)

        real_shot = Path(
            r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797331435229_60dc59ee.jpg"
        )
        if real_shot.is_file():
            img = cv2.imread(str(real_shot))
            self.assertIsNotNone(img)
            corner_crop = img[38:, 105:]
            real_off = detect_player_cross_offset(corner_crop)
            self.assertIsNotNone(real_off, "실제 사용자 스샷 코너 영역에서 플레이어 X 아이콘 검출 실패")

    def test_4_consecutive_lost_frames_auto_reanchors_new_room_instead_of_freezing(self) -> None:
        """겹치는 벽이 전혀 없는 새 방 프레임(wall_px >= 400)이 4회 연속 입력되면 먹통되지 않고 새 방으로 자동 재앵커되어야 함."""
        from unittest.mock import patch

        st = MinimapStitcher()
        dummy_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
        empty_fog = np.zeros((384, 384), dtype=np.uint8)

        # 방 1: 좌상단 작은 L자 벽 (원래 방)
        room1 = np.zeros((384, 384), dtype=np.uint8)
        cv2.line(room1, (40, 40), (140, 40), 255, 4)
        cv2.line(room1, (40, 40), (40, 150), 255, 4)

        # 방 2: 우하단 전혀 다른 3중 원형/호 벽 (wall_px >= 400, 방 1의 직선 L자와 상관 0에 가까움)
        room2 = np.zeros((384, 384), dtype=np.uint8)
        cv2.circle(room2, (265, 255), 58, 255, 4)
        cv2.circle(room2, (265, 255), 34, 255, 3)
        cv2.circle(room2, (265, 255), 14, 255, 3)

        # 방 2에서 캐릭터가 (+16, -12) 이동 -> 미니맵 벽은 (-16, +12) 이동
        room2_moved = np.zeros((384, 384), dtype=np.uint8)
        cv2.circle(room2_moved, (249, 267), 58, 255, 4)
        cv2.circle(room2_moved, (249, 267), 34, 255, 3)
        cv2.circle(room2_moved, (249, 267), 14, 255, 3)

        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(room1, empty_fog, False)):
            st.update(dummy_bgr, "오검 마을")

        # 새 방 프레임 3회 연속 입력 -> 먼저 Tab 재동기화 안내 플래그가 켜지고 기존 도화지 보존!
        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(room2, empty_fog, False)):
            for _ in range(3):
                st.update(dummy_bgr, "오검 마을")
        self.assertTrue(st.needs_tab_recalibration, "3회 연속 위치 상실 시 needs_tab_recalibration=True여야 함")

        # 총 20회 연속 상실 -> Tab을 안 눌렀을 때 최후 안전망으로 자동 리셋·재앵커!
        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(room2, empty_fog, False)):
            for _ in range(17):
                st.update(dummy_bgr, "오검 마을")

        # 재앵커 후 방 1의 옛 벽(좌상단)은 지워지고, 새 방 벽(우하단)만 깨끗하게 그려져 있어야 함
        cx, cy = int(round(st.pos_x)), int(round(st.pos_y))
        old_room_roi = st.canvas[cy - 170 : cy - 50, cx - 170 : cx - 50]
        self.assertEqual(int((old_room_roi > 0).sum()), 0, "4회 연속 위치 상실 후 옛 방 벽이 남아 있음")
        new_room_roi = st.canvas[cy + 20 : cy + 140, cx + 20 : cx + 140]
        self.assertGreater(int((new_room_roi > 0).sum()), 200, "4회 연속 위치 상실 후 새 방 벽이 도화지에 재앵커되지 않음")

        # 5회째 이동 시 1순위 _localize_near_pos가 즉시 (+16, -12) 추적!
        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(room2_moved, empty_fog, False)):
            dx, dy = st.update(dummy_bgr, "오검 마을")
        self.assertAlmostEqual(dx, 16.0, delta=1.5)
        self.assertAlmostEqual(dy, -12.0, delta=1.5)

    def test_tab_map_calibrates_position_only_without_modifying_canvas_or_mosaic(self) -> None:
        """allow_tab_assist=False 모드에서 Tab 전체 지도는 도화지/모자이크를 0px도 수정하지 않고 pos_x, pos_y만 보정해야 함."""
        from unittest.mock import patch

        st = MinimapStitcher(allow_tab_assist=False)
        self.assertFalse(st.allow_tab_assist)
        cx, cy = int(round(st.pos_x)), int(round(st.pos_y))

        # 코너 미니맵으로 이미 그려진 도화지 벽 + 모자이크
        cv2.line(st.canvas, (cx - 120, cy - 80), (cx + 100, cy - 80), 255, 4)
        cv2.line(st.canvas, (cx - 120, cy - 80), (cx - 120, cy + 90), 255, 4)
        cv2.circle(st.canvas, (cx + 20, cy + 25), 32, 255, 3)
        st.wall_canvas = st.canvas.copy()
        st._conf = (st.canvas > 0).astype(np.float32) * 3.0
        st.mosaic_bgr[cy - 50 : cy + 50, cx - 50 : cx + 50] = (40, 50, 60)
        st.mosaic_priority[cy - 50 : cy + 50, cx - 50 : cx + 50] = 2

        wall_before = st.wall_canvas.copy()
        canvas_before = st.canvas.copy()
        mosaic_before = st.mosaic_bgr.copy()

        # 캐릭터가 실제 (+30, -24) 위치로 이동한 상태의 Tab 전체 지도 벽 마스크
        target_x, target_y = cx + 30, cy - 24
        tab_h, tab_w = 384, 384
        tab_wall = st.canvas[
            target_y - tab_h // 2 : target_y + tab_h // 2,
            target_x - tab_w // 2 : target_x + tab_w // 2,
        ].copy()
        # Tab 지도에 새 벽도 함께 포함돼 있어도 도화지에는 절대 그려지면 안 됨!
        cv2.rectangle(tab_wall, (310, 310), (360, 360), 255, 3)
        empty_fog = np.zeros_like(tab_wall)
        dummy_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)

        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(tab_wall, empty_fog, True)):
            dx, dy = st.update(dummy_bgr, "오검 마을")

        # 1) 도화지·모자이크는 단 1픽셀도 변하지 않아야 함!
        self.assertTrue(np.array_equal(st.wall_canvas, wall_before), "Tab 모드에서 wall_canvas가 오염됨")
        self.assertTrue(np.array_equal(st.canvas, canvas_before), "Tab 모드에서 canvas가 오염됨")
        self.assertTrue(np.array_equal(st.mosaic_bgr, mosaic_before), "Tab 모드에서 mosaic_bgr가 오염됨")
        # 2) 플레이어 좌표는 (+30, -24) 근처로 정확히 보정되어야 함!
        self.assertAlmostEqual(st.pos_x, float(target_x), delta=4.0, msg=f"Tab X 좌표 보정 실패: {st.pos_x} != {target_x}")
        self.assertAlmostEqual(st.pos_y, float(target_y), delta=4.0, msg=f"Tab Y 좌표 보정 실패: {st.pos_y} != {target_y}")
        self.assertAlmostEqual(dx, 30.0, delta=4.0)
        self.assertAlmostEqual(dy, -24.0, delta=4.0)

    def test_corner_minimap_takes_priority_over_blue_moonlit_floor_noise_and_live_shot(self) -> None:
        """중앙에 달빛 돌바닥 푸른 노이즈가 가득해도 우측 상단 코너 미니맵이 있으면 is_tab=False로 코너 미니맵을 최우선 추출해야 함."""
        from minimap_stitcher import _corner_minimap_rect, extract_map_wall_and_fog_masks

        frame = np.full((1080, 1920, 3), (26, 22, 20), dtype=np.uint8)
        # 중앙에 달빛 비친 푸른 젖은 돌바닥 노이즈 선 대량 배치 (기존 코드에선 is_tab=True로 오탐!)
        for y in range(240, 760, 24):
            cv2.line(frame, (300, y), (1100, y + 10), (225, 170, 95), 2)

        # 우측 상단 코너 미니맵 (어두운 미니맵 배경 + 선명한 코너 미니맵 윤곽선)
        mx0, my0, mx1, my1 = _corner_minimap_rect(1920, 1080)
        frame[my0:my1, mx0:mx1] = (18, 16, 16)
        cv2.rectangle(frame, (mx0 + 40, my0 + 40), (mx1 - 40, my1 - 40), (210, 165, 65), 3)
        cv2.line(frame, (mx0 + 40, my0 + 120), (mx1 - 40, my0 + 120), (210, 165, 65), 3)
        cv2.line(frame, (mx0 + 120, my0 + 40), (mx0 + 120, my1 - 40), (210, 165, 65), 3)

        w_mask, f_mask, is_tab = extract_map_wall_and_fog_masks(frame)
        self.assertFalse(is_tab, "우측 상단 코너 미니맵이 있는데 중앙 달빛 노이즈 때문에 is_tab=True로 오탐됨")
        self.assertGreater(int((w_mask > 0).sum()) + int((f_mask > 0).sum()), 200)

        live_shot = Path(
            r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\scratch\live_minimap_check.jpg"
        )
        if live_shot.is_file():
            img = cv2.imread(str(live_shot))
            self.assertIsNotNone(img)
            lw, lf, l_tab = extract_map_wall_and_fog_masks(img)
            self.assertFalse(l_tab, "실제 저택 성벽 스샷에서 is_tab=True로 오탐됨")
            self.assertGreater(int((lw > 0).sum()), 200, f"저택 성벽 코너 벽 픽셀 부족: {int((lw > 0).sum())}")

    def test_lost_3_frames_sets_needs_tab_recalibration_and_banner_sync(self) -> None:
        """3회 연속 위치 상실 시 needs_tab_recalibration=True -> Tab 보정/reset 시 False, overlay_ui MapSyncAlertBanner 조건별 표시·숨김 검증."""
        import os
        import time
        from unittest.mock import patch

        st = MinimapStitcher()
        self.assertFalse(st.needs_tab_recalibration)
        self.assertFalse(st.get_stats()["needs_tab_recalibration"])

        dummy_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
        empty_fog = np.zeros((384, 384), dtype=np.uint8)

        # 초기 방 벽
        room1 = np.zeros((384, 384), dtype=np.uint8)
        cv2.line(room1, (60, 60), (260, 60), 255, 4)
        cv2.line(room1, (60, 60), (60, 260), 255, 4)
        cv2.circle(room1, (160, 160), 34, 255, 3)

        # 전혀 다른 방 벽 (3회 연속 미정합 유도 — 3중 원형 패턴으로 room1과 상관 없음)
        room2 = np.zeros((384, 384), dtype=np.uint8)
        cv2.circle(room2, (270, 270), 56, 255, 4)
        cv2.circle(room2, (270, 270), 32, 255, 3)
        cv2.circle(room2, (270, 270), 12, 255, 3)

        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(room1, empty_fog, False)):
            st.update(dummy_bgr, "오검 마을")
        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(room2, empty_fog, False)):
            for _ in range(3):
                st.update(dummy_bgr, "오검 마을")

        self.assertTrue(st.needs_tab_recalibration)
        self.assertTrue(st.get_stats()["needs_tab_recalibration"])

        # Tab 전체 지도로 재동기화 성공 시 needs_tab_recalibration=False + last_tab_recalibrated_ts 갱신
        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(room1, empty_fog, True)):
            st.update(dummy_bgr, "오검 마을")
        self.assertFalse(st.needs_tab_recalibration)
        self.assertGreater(st.last_tab_recalibrated_ts, 0.0)

        # 다시 3회 상실 후 reset() 시 즉시 False
        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(room2, empty_fog, False)):
            for _ in range(3):
                st.update(dummy_bgr, "오검 마을")
        self.assertTrue(st.needs_tab_recalibration)
        st.reset("오검 마을")
        self.assertFalse(st.needs_tab_recalibration)

        # overlay_ui MapSyncAlertBanner 표시/숨김 조건 검증
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from overlay_ui import MapSyncAlertBanner, Poe2OverlayWindow
        from win_utils import WindowRectInfo

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        with patch("overlay_ui.load_user_state", return_value={}):
            win = Poe2OverlayWindow()
        try:
            self.assertIsInstance(win.map_sync_banner, MapSyncAlertBanner)
            self.assertFalse(win.show_map_sync_banner)
            win.guide_active = True
            win.current_zone_name = "오검 마을"
            win._ui_pause_minimap = False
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

            # 0) 기본값(show_map_sync_banner=False): needs_tab_recalibration / 재동기화 완료 직후 모두 절대 표시되지 않음
            win.minimap_stitcher.needs_tab_recalibration = True
            with patch.object(win, "_is_poe2_active_foreground", return_value=True):
                win._sync_map_recalibration_banner()
            self.assertFalse(win.map_sync_banner.isVisible())

            win.minimap_stitcher.needs_tab_recalibration = False
            win.minimap_stitcher.last_tab_recalibrated_ts = time.monotonic()
            with patch.object(win, "_is_poe2_active_foreground", return_value=True):
                win._sync_map_recalibration_banner()
            self.assertFalse(win.map_sync_banner.isVisible())

            # 1) 명시 활성화(show_map_sync_banner=True) + 사냥터 + POE2 활성 + needs_tab_recalibration=True -> [Tab] 알림 표시!
            win.show_map_sync_banner = True
            win.minimap_stitcher.needs_tab_recalibration = True
            win.minimap_stitcher.last_tab_recalibrated_ts = 0.0
            with patch.object(win, "_is_poe2_active_foreground", return_value=True):
                win._sync_map_recalibration_banner()
            self.assertTrue(win.map_sync_banner.isVisible())
            self.assertIn("[Tab]", win.map_sync_banner.lbl_text.text())

            # 2) 마을 진입 시 즉시 숨김
            win.current_zone_name = "클리어펠 야영지"
            with patch.object(win, "_is_poe2_active_foreground", return_value=True):
                win._sync_map_recalibration_banner()
            self.assertFalse(win.map_sync_banner.isVisible())

            # 3) 사냥터 복귀 + POE2 비활성 -> 숨김
            win.current_zone_name = "오검 마을"
            with patch.object(win, "_is_poe2_active_foreground", return_value=False):
                win._sync_map_recalibration_banner()
            self.assertFalse(win.map_sync_banner.isVisible())

            # 4) Tab 재동기화 완료 직후 (1.5초 이내) -> 초록 완료 문구 표시
            win.minimap_stitcher.needs_tab_recalibration = False
            win.minimap_stitcher.last_tab_recalibrated_ts = time.monotonic()
            with patch.object(win, "_is_poe2_active_foreground", return_value=True):
                win._sync_map_recalibration_banner()
            self.assertTrue(win.map_sync_banner.isVisible())
            self.assertIn("재동기화 완료", win.map_sync_banner.lbl_text.text())
        finally:
            win._quitting = True
            win.close()
            app.processEvents()

    def test_subfloor_auto_split_on_stairs_and_auto_return_preserves_floor1(self) -> None:
        """1층 매핑 -> 완전히 다른 2층 6회 입력 -> 1층 백업 & subfloor_index==1 전환 -> 1층 4회 재입력 -> 0층 자동 복귀 및 벽 보존."""
        from unittest.mock import patch

        st = MinimapStitcher()
        self.assertEqual(st.subfloor_index, 0)
        dummy_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
        empty_fog = np.zeros((384, 384), dtype=np.uint8)

        # 1층: 좌상단 L자 + 십자 방
        floor1 = np.zeros((384, 384), dtype=np.uint8)
        cv2.line(floor1, (50, 50), (190, 50), 255, 4)
        cv2.line(floor1, (50, 50), (50, 210), 255, 4)
        cv2.line(floor1, (100, 100), (180, 100), 255, 3)
        cv2.line(floor1, (140, 70), (140, 150), 255, 3)

        # 2층: 우하단 3중 동심원 방 (1층과 겹침 0%)
        floor2 = np.zeros((384, 384), dtype=np.uint8)
        cv2.circle(floor2, (265, 265), 60, 255, 4)
        cv2.circle(floor2, (265, 265), 36, 255, 3)
        cv2.circle(floor2, (265, 265), 14, 255, 3)

        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(floor1, empty_fog, False)):
            st.update(dummy_bgr, "오검 저택")
        f1_canvas_px = int((st.canvas > 0).sum())
        self.assertGreater(f1_canvas_px, 250)

        # 계단 타고 2층 이동 -> 6회 연속 입력 시 1층 백업 + 2층(subfloor_index==1) 자동 전환!
        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(floor2, empty_fog, False)):
            for _ in range(6):
                st.update(dummy_bgr, "오검 저택")

        self.assertEqual(st.subfloor_index, 1, f"2층 자동 분리 실패: subfloor_index={st.subfloor_index}")
        self.assertEqual(st.get_stats()["subfloor_index"], 1)
        self.assertGreaterEqual(st.get_stats()["subfloor_count"], 2)
        self.assertFalse(st.needs_tab_recalibration)

        # 다시 계단 타고 1층 복귀 -> 4회 연속 입력 시 백업된 1층(subfloor_index==0)으로 자동 복귀!
        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(floor1, empty_fog, False)):
            for _ in range(4):
                st.update(dummy_bgr, "오검 저택")

        self.assertEqual(st.subfloor_index, 0, f"1층 자동 복귀 실패: subfloor_index={st.subfloor_index}")
        self.assertGreaterEqual(int((st.canvas > 0).sum()), f1_canvas_px)

    def test_real_screenshots_tab_vs_corner_and_hybrid_tab_to_corner_zero_smear(self) -> None:
        """실제 스샷 A(Tab ON) vs B(코너 미니맵 ON) 100% 구분 + 하이브리드 기본 활성화 + 촛불 오프셋에서도 0px 무겹침 추적 검증."""
        from pathlib import Path
        from unittest.mock import patch
        from minimap_stitcher import extract_map_wall_and_fog_masks

        # 1) 하이브리드 모드(allow_tab_assist=True) 기본 활성화 확인
        st = MinimapStitcher()
        self.assertTrue(st.allow_tab_assist, "v1.0.80부터 Tab+코너 하이브리드 매핑(allow_tab_assist=True)이 기본값이어야 함")

        # 2) 실제 스샷 A(Tab 전체 지도 ON) & 스샷 B(코너 미니맵 ON + 달빛 돌바닥) 판별 검증
        shot_a = Path(
            r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797389521531_03ef2676.jpg"
        )
        if shot_a.exists():
            img_a = cv2.imread(str(shot_a))
            wa, fa, is_tab_a = extract_map_wall_and_fog_masks(img_a)
            self.assertTrue(is_tab_a, "실제 Tab 전체 지도 스샷 A가 is_tab=True로 판별되어야 함")
            self.assertGreater(int((wa > 0).sum()), 500, "스샷 A 벽 픽셀은 500px 초과여야 함")
            mh_a, mw_a = wa.shape[:2]
            tr_wall = int((wa[: int(mh_a * 0.22), int(mw_a * 0.80) :] > 0).sum())
            self.assertEqual(tr_wall, 0, "Tab 지도 우상단 구역명 텍스트 영역(x>80%, y<22%)은 0px 마스킹되어야 함")

        shot_b = Path(
            r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\scratch\live_minimap_check.jpg"
        )
        if shot_b.exists():
            img_b = cv2.imread(str(shot_b))
            wb, fb, is_tab_b = extract_map_wall_and_fog_masks(img_b)
            self.assertFalse(is_tab_b, "실제 코너 미니맵 스샷 B(달빛 돌바닥)는 is_tab=False로 판별되어야 함")
            self.assertGreater(int((wb > 0).sum()), 1000, "스샷 B 벽 픽셀은 1000px 초과여야 함")

        # 3) 촛불 주황색 오탐으로 player_offset > 4.0이 잡혀도 제자리 0px 강제 잠금(스미어) 없이 (+12, -8) 정확히 추적!
        cx, cy = int(round(st.pos_x)), int(round(st.pos_y))
        dummy_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
        empty_fog_c = np.zeros((384, 384), dtype=np.uint8)
        world = np.zeros((900, 900), dtype=np.uint8)
        cv2.line(world, (240, 260), (620, 260), 255, 4)
        cv2.line(world, (240, 260), (240, 620), 255, 4)
        cv2.circle(world, (430, 440), 42, 255, 3)
        cv2.line(world, (480, 360), (610, 520), 255, 4)

        def crop_at(wx: int, wy: int, half: int = 192) -> np.ndarray:
            return world[wy - half : wy + half, wx - half : wx + half].copy()

        f0 = crop_at(450, 450)
        f1 = crop_at(462, 442)  # (+12, -8) 이동
        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(f0, empty_fog_c, False)):
            st.update(dummy_bgr, "오검 저택")
        st.player_offset_x = 26.0
        st.player_offset_y = -14.0
        with (
            patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(f1, empty_fog_c, False)),
            patch.object(st, "_update_player_cross_offset"),
        ):
            dx, dy = st.update(dummy_bgr, "오검 저택")
        self.assertEqual((dx, dy), (12.0, -8.0), f"촛불 오프셋 상태에서 강제 0px 잠금 스미어 발생: got={(dx, dy)}")
        self.assertEqual((st.pos_x, st.pos_y), (float(cx + 12), float(cy - 8)))

        # 4) Tab 전체 지도로 시작 -> Tab 이동 -> 코너 미니맵 전환 하이브리드 매핑 무겹침 검증
        st_hyb = MinimapStitcher()
        empty_fog_t = np.zeros((560, 896), dtype=np.uint8)
        tab_world = np.zeros((1100, 1400), dtype=np.uint8)
        cv2.line(tab_world, (320, 320), (980, 320), 255, 4)
        cv2.line(tab_world, (320, 320), (320, 780), 255, 4)
        cv2.circle(tab_world, (640, 540), 54, 255, 3)
        cv2.line(tab_world, (720, 420), (940, 680), 255, 4)

        t0 = tab_world[550 - 280 : 550 + 280, 700 - 448 : 700 + 448].copy()
        t1 = tab_world[540 - 280 : 540 + 280, 716 - 448 : 716 + 448].copy()  # (+16, -10)
        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(t0, empty_fog_t, True)):
            st_hyb.update(dummy_bgr, "오검 저택")
        self.assertGreater(int((st_hyb.wall_canvas > 0).sum()), 500, "하이브리드 기본 모드에서 Tab 시작 시 즉시 벽이 그려져야 함")
        self.assertGreater(int((st_hyb.mosaic_priority == 1).sum()), 500, "Tab 어시스트 모자이크(priority=1)가 깔끔히 그려져야 함")

        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(t1, empty_fog_t, True)):
            tdx, tdy = st_hyb.update(dummy_bgr, "오검 저택")
        self.assertEqual((tdx, tdy), (16.0, -10.0), f"Tab 연속 이동 0px 정수 잠금 실패: got={(tdx, tdy)}")

        # Tab -> 코너 전환 시 같은 위치에서 끊김 없이 이어서 그림
        c_switch = tab_world[540 - 192 : 540 + 192, 716 - 192 : 716 + 192].copy()
        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(c_switch, empty_fog_c, False)):
            st_hyb.update(dummy_bgr, "오검 저택")
        self.assertGreater(int((st_hyb.wall_canvas > 0).sum()), 500)

    def test_tab_scale_learning_persists_and_reuses_on_switch(self) -> None:
        """Tab 전체 지도 비율 학습 및 디스크 영구 저장·재사용이 정상 유지되는지 검증."""
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from minimap_stitcher import extract_map_wall_and_fog_masks

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            st = MinimapStitcher(cache_dir=cache_dir, allow_tab_assist=False)
            dummy_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
            empty_fog = np.zeros((384, 384), dtype=np.uint8)
            room = np.zeros((384, 384), dtype=np.uint8)
            cv2.line(room, (70, 70), (260, 70), 255, 4)
            cv2.line(room, (70, 70), (70, 260), 255, 4)
            cv2.circle(room, (180, 180), 34, 255, 3)

            with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(room, empty_fog, False)):
                st.update(dummy_bgr, "오검 저택")
            tab_scaled = st._scale_mask_centered(room, 1.0 / 1.15)
            with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(tab_scaled, empty_fog, True)):
                st.update(dummy_bgr, "오검 저택")
            self.assertTrue(st._tab_scale_learned)
            self.assertAlmostEqual(st._mode_scale[True], 1.15, delta=0.06)

            st2 = MinimapStitcher(cache_dir=cache_dir)
            self.assertTrue(st2._tab_scale_learned)
            self.assertAlmostEqual(st2._mode_scale[True], st._mode_scale[True], delta=0.01)

    def test_bastiri_red_desert_and_yellow_zone_text_forces_tab_and_zero_desert_mosaic_pollution(self) -> None:
        """바스티리 외곽(붉은 사막 + 우상단 노란 구역 정보 텍스트)에서 Tab 100% 확정 + 우측 x>=78% 마스킹 + 사막 배경 0px 오염 차단 검증."""
        from minimap_stitcher import extract_map_wall_and_fog_masks

        h, w = 1080, 1920
        frame = np.full((h, w, 3), (25, 35, 65), dtype=np.uint8)  # 붉은/갈색 사막 톤 어두운 배경
        # 우측 상단 코너 영역에 간헐적 오탐 유발용 연보라/하늘 파편(~160px) + 노란 구역 정보 텍스트 4줄 배치
        cv2.line(frame, (int(w * 0.86), int(h * 0.06)), (int(w * 0.94), int(h * 0.06)), (215, 165, 185), 2)
        cv2.line(frame, (int(w * 0.86), int(h * 0.14)), (int(w * 0.94), int(h * 0.14)), (215, 165, 185), 2)
        for row_i in range(4):
            y_txt = int(h * (0.045 + row_i * 0.032))
            cv2.line(frame, (int(w * 0.84), y_txt), (int(w * 0.97), y_txt), (45, 200, 235), 2)
            cv2.line(frame, (int(w * 0.85), y_txt + 4), (int(w * 0.96), y_txt + 4), (45, 200, 235), 2)

        # 우측 퀘스트 목록(x>=78%, y=28~45%) 텍스트 잡음
        cv2.line(frame, (int(w * 0.81), int(h * 0.30)), (int(w * 0.95), int(h * 0.30)), (230, 180, 195), 3)
        cv2.line(frame, (int(w * 0.81), int(h * 0.36)), (int(w * 0.94), int(h * 0.36)), (240, 210, 70), 3)

        # 중앙 Tab 전체 지도 벽선 + 하늘색 안개선
        cv2.line(frame, (340, 240), (1120, 240), (225, 175, 195), 4)
        cv2.line(frame, (340, 240), (340, 740), (225, 175, 195), 4)
        cv2.circle(frame, (720, 480), 95, (225, 175, 195), 3)
        cv2.line(frame, (1120, 240), (1120, 620), (245, 210, 65), 4)

        w_mask, f_mask, is_tab = extract_map_wall_and_fog_masks(frame)
        self.assertTrue(is_tab, "우상단 노란 구역 텍스트가 있는 바스티리 외곽 화면이 코너 미니맵으로 오탐됨")
        self.assertGreater(int((w_mask > 0).sum()), 300)

        # Tab 지도 우측 구역명·퀘스트 목록 영역(x>=78%, y<52%) 완전 마스킹 확인
        mh, mw = w_mask.shape[:2]
        right_start = int(mw * 0.78)
        right_end_y = int(mh * 0.52)
        self.assertEqual(int((w_mask[:right_end_y, right_start:] > 0).sum()), 0, "Tab 우측(x>=78%, y<52%) 벽 노이즈가 남아있음")
        self.assertEqual(int((f_mask[:right_end_y, right_start:] > 0).sum()), 0, "Tab 우측(x>=78%, y<52%) 안개 노이즈가 남아있음")

        # MinimapStitcher 업데이트 시 사막 3D 배경(priority==2)이 단 1픽셀도 오염되지 않아야 함
        st = MinimapStitcher()
        st.update(frame, "바스티리 외곽")
        self.assertEqual(int((st.mosaic_priority == 2).sum()), 0, "Tab 화면에서 코너 모자이크(사막 배경)가 덮어씌워짐")
        self.assertGreater(int((st.mosaic_priority == 1).sum()), 300)

    def test_tab_full_map_3frame_continuous_move_zero_px_sync_paste(self) -> None:
        """Tab 전체맵 3프레임 연속 이동 입력 시 0px 정수 싱크로 누적 붙여넣기 및 선명한 렌더링 검증."""
        from unittest.mock import patch

        st = MinimapStitcher()
        dummy_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
        world_w = np.zeros((1100, 1500), dtype=np.uint8)
        world_f = np.zeros((1100, 1500), dtype=np.uint8)
        cv2.line(world_w, (320, 300), (1100, 300), 255, 4)
        cv2.line(world_w, (320, 300), (320, 800), 255, 4)
        cv2.circle(world_w, (680, 540), 60, 255, 3)
        cv2.line(world_w, (780, 420), (1020, 680), 255, 4)
        cv2.line(world_f, (1100, 300), (1100, 740), 255, 4)

        def crop_tab(wx: int, wy: int) -> Tuple[np.ndarray, np.ndarray]:
            return (
                world_w[wy - 280 : wy + 280, wx - 448 : wx + 448].copy(),
                world_f[wy - 280 : wy + 280, wx - 448 : wx + 448].copy(),
            )

        w0, f0 = crop_tab(700, 550)
        w1, f1 = crop_tab(714, 542)  # (+14, -8)
        w2, f2 = crop_tab(732, 554)  # (+18, +12)

        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(w0, f0, True)):
            st.update(dummy_bgr, "바스티리 외곽")
        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(w1, f1, True)):
            d1 = st.update(dummy_bgr, "바스티리 외곽")
        with patch("minimap_stitcher.extract_map_wall_and_fog_masks", return_value=(w2, f2, True)):
            d2 = st.update(dummy_bgr, "바스티리 외곽")

        self.assertEqual(d1, (14.0, -8.0), f"Tab 2프레임 0px 싱크 실패: got={d1}")
        self.assertEqual(d2, (18.0, 12.0), f"Tab 3프레임 0px 싱크 실패: got={d2}")
        self.assertGreater(int((st.mosaic_priority == 1).sum()), 600)
        rendered = st.render_stitched_map_bgr(size=512, show_target=False)
        self.assertIsNotNone(rendered)
        assert rendered is not None
        # 선명한 연보라 벽선 픽셀이 렌더링 결과에 충분히 존재해야 함
        lavender = (rendered[:, :, 0] >= 180) & (rendered[:, :, 2] >= 160) & (rendered[:, :, 1] >= 140)
        self.assertGreater(int(lavender.sum()), 200)

    def test_tab_zone_text_never_falls_back_to_corner_even_with_low_center_px_and_blocks_corner_patch(self) -> None:
        """Tab 우상단 노란 구역 정보 텍스트가 있으면 중앙 벽이 0px이어도 절대 is_tab=False로 폴백하지 않고 코너 패치도 차단해야 함."""
        from pathlib import Path
        from minimap_stitcher import TAB_MASK_SIZE, extract_corner_minimap_patch, extract_map_wall_and_fog_masks

        h, w = 1080, 1920
        frame = np.full((h, w, 3), (20, 20, 25), dtype=np.uint8)
        for row_i in range(4):
            y_txt = int(h * (0.045 + row_i * 0.032))
            cv2.line(frame, (int(w * 0.84), y_txt), (int(w * 0.97), y_txt), (45, 200, 235), 2)
            cv2.line(frame, (int(w * 0.85), y_txt + 4), (int(w * 0.96), y_txt + 4), (45, 200, 235), 2)

        wm, fm, is_tab = extract_map_wall_and_fog_masks(frame)
        self.assertTrue(is_tab, "has_tab_zone_text=True인데 center_px 부족 시 is_tab=False로 폴백됨")
        self.assertEqual(wm.shape, (TAB_MASK_SIZE[1], TAB_MASK_SIZE[0]))
        self.assertEqual(fm.shape, (TAB_MASK_SIZE[1], TAB_MASK_SIZE[0]))

        patch_bgr, content = extract_corner_minimap_patch(frame)
        self.assertIsNone(patch_bgr, "Tab 구역 텍스트 화면에서 extract_corner_minimap_patch가 (None, None)을 반환해야 함")
        self.assertIsNone(content)

        # 실제 전체화면 Tab 스샷(media_1797389521531_03ef2676.jpg)에서도 코너 패치 차단 확인
        shot_tab_full = Path(
            r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797389521531_03ef2676.jpg"
        )
        if shot_tab_full.is_file():
            img_tf = cv2.imread(str(shot_tab_full))
            if img_tf is not None:
                _wt, _ft, is_tab_tf = extract_map_wall_and_fog_masks(img_tf)
                self.assertTrue(is_tab_tf)
                p_tf, c_tf = extract_corner_minimap_patch(img_tf)
                self.assertIsNone(p_tf)
                self.assertIsNone(c_tf)

    def test_act2_red_sand_tab_wall_extraction_and_live_tab_decay(self) -> None:
        """액트2 붉은/분홍 사막 위 Tab 벽선(sand_wall) 추출 + 걷힌 Tab 안개선 자동 정리(allow_decay=True) 검증."""
        from pathlib import Path
        from minimap_stitcher import extract_corner_minimap_patch, extract_map_wall_and_fog_masks

        # 1) 실제 액트2 사막 Tab 스샷 검증
        shot_sand = Path(
            r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797396149112_2a8e299b.jpg"
        )
        if shot_sand.is_file():
            img_s = cv2.imread(str(shot_sand))
            if img_s is not None:
                ws, _fs, is_tab_s = extract_map_wall_and_fog_masks(img_s)
                self.assertTrue(is_tab_s, "액트2 사막 Tab 스샷이 is_tab=True로 판별되어야 함")
                self.assertGreaterEqual(int((ws > 0).sum()), 300, f"붉은 사막 위 Tab 벽선 추출 부족: {int((ws > 0).sum())}px")

        # 2) 합성 분홍/붉은 사막 배경 위 반투명 분홍-보라 벽선(H~145, B < R) 추출 검증
        h, w = 720, 1280
        sand = np.full((h, w, 3), (115, 118, 168), dtype=np.uint8)
        for row_i in range(4):
            y_txt = int(h * (0.045 + row_i * 0.032))
            cv2.line(sand, (int(w * 0.84), y_txt), (int(w * 0.97), y_txt), (45, 200, 235), 2)
            cv2.line(sand, (int(w * 0.85), y_txt + 4), (int(w * 0.96), y_txt + 4), (45, 200, 235), 2)
        # 분홍-보라 반투명 벽선: BGR=(148, 126, 166) -> H≈144, B<R이지만 db=+33, dr=-2, dg=+8 -> db-dr=+35
        cv2.line(sand, (260, 200), (760, 200), (148, 126, 166), 3)
        cv2.line(sand, (260, 200), (260, 500), (148, 126, 166), 3)
        wm_s, _fm_s, is_tab_syn = extract_map_wall_and_fog_masks(sand)
        self.assertTrue(is_tab_syn)
        self.assertGreater(int((wm_s > 0).sum()), 120, "붉은 사막 위 분홍-보라 벽선(sand_wall)이 추출되어야 함")

        # 3) _paste_tab_assist_mosaic_at(allow_decay=True): 코너 원본(priority==2)은 보존하고 걷힌 Tab 안개(priority==1)는 소거
        st = MinimapStitcher()
        cx, cy = int(round(st.pos_x)), int(round(st.pos_y))
        w_m = np.zeros((384, 384), dtype=np.uint8)
        f_m = np.zeros((384, 384), dtype=np.uint8)
        cv2.line(f_m, (80, 120), (240, 120), 255, 4)
        st._paste_tab_assist_mosaic_at(w_m, f_m, float(cx), float(cy), allow_decay=True)
        # 코너 원본 보호 픽셀 설정
        st.mosaic_bgr[cy - 10 : cy + 10, cx - 10 : cx + 10] = (99, 88, 77)
        st.mosaic_priority[cy - 10 : cy + 10, cx - 10 : cx + 10] = 2
        self.assertGreater(int((st.mosaic_priority == 1).sum()), 100)

        # 다음 프레임에서 안개가 걷힘(f_m=0) + 벽 추가 -> 이전 priority==1 안개는 0으로 정리, priority==2는 불변
        w_m2 = np.zeros((384, 384), dtype=np.uint8)
        f_m2 = np.zeros((384, 384), dtype=np.uint8)
        cv2.line(w_m2, (80, 220), (240, 220), 255, 4)
        st._paste_tab_assist_mosaic_at(w_m2, f_m2, float(cx), float(cy), allow_decay=True)
        # 옛 안개 라인(y=cy-72)이 정리되었는지 확인
        old_fog_row = st.mosaic_priority[cy - 74 : cy - 70, cx - 100 : cx + 40]
        self.assertEqual(int((old_fog_row == 1).sum()), 0, "걷힌 Tab 안개선이 allow_decay=True로 정리되지 않음")
        self.assertTrue(np.all(st.mosaic_priority[cy - 10 : cy + 10, cx - 10 : cx + 10] == 2))

    def test_frontier_target_stays_pinned_near_fog_edge_without_jumping_beyond_wall(self) -> None:
        """열린 하늘색 안개 경계(fp)가 있을 때 벽 너머 90~150px 먼 검은 공백으로 튕기지 않고 fp 자체(최대 +12px)에 고정되어야 함."""
        import math

        st = MinimapStitcher()
        cx, cy = int(round(st.pos_x)), int(round(st.pos_y))
        # 반경 120px 밝혀진 바닥(priority=2) + 동쪽(cx+80, cy)에 열린 하늘색 안개 경계선
        cv2.circle(st.mosaic_priority, (cx, cy), 120, 2, -1)
        cv2.circle(st.mosaic_bgr, (cx, cy), 120, (28, 24, 19), -1)
        cv2.line(st.fog_canvas, (cx + 80, cy - 30), (cx + 80, cy + 30), 255, 4)
        st._fog_conf = (st.fog_canvas > 0).astype(np.float32)
        st.canvas = st.fog_canvas.copy()
        st._conf = st._fog_conf.copy()

        open_info = st.analyze_open_directions()
        self.assertIn("E", open_info["frontier_points"])
        fx, fy = open_info["frontier_points"]["E"]

        st.set_predicted_direction("E", 0.85)
        tgt = st.compute_predicted_target()
        self.assertIsNotNone(tgt)
        tx, ty = tgt
        dist_from_fp = math.hypot(tx - fx, ty - fy)
        self.assertLessEqual(
            dist_from_fp,
            12.5,
            f"◎ TARGET이 열린 안개 경계 fp({fx:.1f},{fy:.1f})에서 +12px 이상 멀리 튕김: ({tx:.1f},{ty:.1f}), dist={dist_from_fp:.1f}",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
