"""minimap_stitcher.py 단위 · 실제 스샷 2D SLAM 이어붙이기 · 좌표 부호 · 구역 리셋 테스트."""
from __future__ import annotations

import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from minimap_stitcher import (
    CANVAS_SIZE,
    MinimapStitcher,
    extract_map_outline_mask,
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

        stitcher = MinimapStitcher()
        d0 = stitcher.update(f0, zone_name="그렐우드")
        self.assertEqual(d0, (0.0, 0.0))
        px_after_0 = int((stitcher.canvas > 0).sum())
        self.assertGreater(px_after_0, 100)

        t0 = time.perf_counter()
        dx1, dy1 = stitcher.update(f1, zone_name="그렐우드")
        update_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(update_ms, 25.0)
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

        stitcher = MinimapStitcher()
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
