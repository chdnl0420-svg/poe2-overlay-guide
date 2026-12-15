"""npc_dialog_dubber.py 단위 · 실제 스샷 감지 · 오탐 방지 · 번역 파싱 · 중복 차단 테스트."""
from __future__ import annotations

import json
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from npc_dialog_dubber import (
    NpcDialogWatcher,
    detect_npc_dialog_box,
    dialog_signature,
    extract_and_translate_dialog,
)

NPC_DIALOG_SHOT = Path(
    r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797253020944_b0ae4c61.jpg"
)
PASSIVE_SHOT = Path(
    r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797232734977_0d00e198.jpg"
)
GEM_SKILL_SHOT = Path(
    r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797250072421_3bf43edf.jpg"
)
SKILLS_PANEL_SHOT = Path(
    r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797251666605_6d73336b.jpg"
)
SOCIAL_SHOT = Path(
    r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797250039664_752e16d0.jpg"
)


class TestNpcDialogDubber(unittest.TestCase):
    def test_detect_npc_dialog_box_standalone_and_16_9(self) -> None:
        if not NPC_DIALOG_SHOT.is_file():
            self.skipTest("NPC 대화 스샷 없음")
        bgr = cv2.imread(str(NPC_DIALOG_SHOT))
        t0 = time.perf_counter()
        rect = detect_npc_dialog_box(bgr)
        ms = (time.perf_counter() - t0) * 1000.0
        self.assertIsNotNone(rect, "실제 NPC 대화 팝업 단독 감지 실패")
        x, y, w, h = rect
        self.assertTrue(w >= 400 and h >= 180, f"비정상 크롭 크기: {rect}")
        self.assertLess(ms, 40.0)

        # 16:9 전체 화면(1920x1080) 중앙 배치 + 768w 축소 시나리오
        canvas = np.full((1080, 1920, 3), 24, dtype=np.uint8)
        sh, sw = bgr.shape[:2]
        cy = int(1080 * 0.42)
        cx = (1920 - sw) // 2
        canvas[cy : cy + sh, cx : cx + sw] = bgr
        rect_full = detect_npc_dialog_box(canvas)
        self.assertIsNotNone(rect_full, "16:9 전체 화면 NPC 대화 팝업 감지 실패")
        ds768 = cv2.resize(canvas, (768, 432), interpolation=cv2.INTER_AREA)
        rect_ds = detect_npc_dialog_box(ds768)
        self.assertIsNotNone(rect_ds, "16:9 768w 축소 NPC 대화 팝업 감지 실패")

    def test_reject_non_dialog_screens_zero_false_positive(self) -> None:
        for name, path in (
            ("passive", PASSIVE_SHOT),
            ("gem_skill", GEM_SKILL_SHOT),
            ("skills_g", SKILLS_PANEL_SHOT),
            ("social", SOCIAL_SHOT),
        ):
            if path.is_file():
                bgr = cv2.imread(str(path))
                self.assertIsNone(detect_npc_dialog_box(bgr), f"{name} 화면이 NPC 대화창으로 오탐됨")

        # 빈 어두운 화면 / 밝은 단색 화면 모두 100% None
        self.assertIsNone(detect_npc_dialog_box(np.full((720, 1280, 3), 16, dtype=np.uint8)))
        self.assertIsNone(detect_npc_dialog_box(np.full((720, 1280, 3), 210, dtype=np.uint8)))

    def test_extract_and_translate_dialog_mock_http_and_empty_guard(self) -> None:
        dummy_crop = np.full((240, 640, 3), 20, dtype=np.uint8)

        def fake_post_ok(_url: str, _payload: bytes, _timeout: float) -> bytes:
            body = {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "speaker": "바릭",
                                            "korean_text": "선봉대는 백작을 위해 기꺼이 무기를 드는 온갖 부족민들로 이루어져 있소.",
                                        },
                                        ensure_ascii=False,
                                    )
                                }
                            ]
                        }
                    }
                ]
            }
            return json.dumps(body).encode("utf-8")

        res = extract_and_translate_dialog(dummy_crop, "fake-key-for-test", http_post=fake_post_ok)
        self.assertIsNotNone(res)
        self.assertEqual(res[0], "바릭")
        self.assertIn("선봉대", res[1])

        # 대화창이 아닐 때 빈 JSON -> None
        def fake_post_empty(_url: str, _payload: bytes, _timeout: float) -> bytes:
            body = {
                "candidates": [
                    {"content": {"parts": [{"text": '{"speaker": "", "korean_text": ""}'}]}}
                ]
            }
            return json.dumps(body).encode("utf-8")

        self.assertIsNone(extract_and_translate_dialog(dummy_crop, "fake-key-for-test", http_post=fake_post_empty))
        # API 키 미입력 시 즉시 None
        self.assertIsNone(extract_and_translate_dialog(dummy_crop, "", http_post=fake_post_ok))

    def test_watcher_deduplicates_same_dialog_and_triggers_on_next_line(self) -> None:
        if not NPC_DIALOG_SHOT.is_file():
            self.skipTest("NPC 대화 스샷 없음")
        bgr = cv2.imread(str(NPC_DIALOG_SHOT))

        # 동일 이미지 / 미세 노이즈 이미지는 동일 해시, 대사 영역이 바뀌면 다른 해시
        sig1 = dialog_signature(bgr)
        noisy = np.clip(bgr.astype(np.int16) + 1, 0, 255).astype(np.uint8)
        sig2 = dialog_signature(noisy)
        self.assertEqual(sig1, sig2)

        changed = bgr.copy()
        changed[155:250, 155:750] = 16
        cv2.putText(changed, "Next dialogue line!", (180, 210), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (235, 220, 190), 3)
        sig3 = dialog_signature(changed)
        self.assertNotEqual(sig1, sig3)

        # NpcDialogWatcher 중복 호출 차단 검증 (동일 프레임 2회 -> 번역 1회만 호출!)
        calls = []
        delivered = []

        def fake_translate(_crop: np.ndarray, _key: str):
            calls.append(1)
            return ("바릭", f"번역 대사 #{len(calls)}")

        watcher = NpcDialogWatcher(translator=fake_translate)
        watcher.process_frame(bgr, "fake-key", lambda spk, txt: delivered.append((spk, txt)), blocking=True)
        watcher.process_frame(bgr, "fake-key", lambda spk, txt: delivered.append((spk, txt)), blocking=True)
        self.assertEqual(len(calls), 1)
        self.assertEqual(delivered, [("바릭", "번역 대사 #1")])

        # '계속' 눌러 대사가 바뀌면 새로 1회 번역 + 콜백 전달
        watcher.process_frame(changed, "fake-key", lambda spk, txt: delivered.append((spk, txt)), blocking=True)
        self.assertEqual(len(calls), 2)
        self.assertEqual(delivered[-1], ("바릭", "번역 대사 #2"))

    def test_watcher_ignores_subtle_background_flicker_on_same_dialog(self) -> None:
        """3) 대화창 배경/가장자리가 미세하게 변해 재캡처되어도 같은 대화창이면 중복 번역/재생하지 않아야 함."""
        if not NPC_DIALOG_SHOT.is_file():
            self.skipTest("NPC 대화 스샷 없음")
        bgr = cv2.imread(str(NPC_DIALOG_SHOT))

        # 배경 애니메이션·커서 깜빡임처럼 대화창 내부 일부 픽셀이 미세 변동해 exact SHA-1이 바뀌는 프레임 생성
        rect = detect_npc_dialog_box(bgr)
        self.assertIsNotNone(rect)
        rx, ry, rw, rh = rect
        flickered = bgr.copy()
        cv2.circle(flickered, (rx + int(rw * 0.15), ry + int(rh * 0.50)), 14, (235, 225, 200), -1)
        crop1 = bgr[ry : ry + rh, rx : rx + rw]
        crop2 = flickered[ry : ry + rh, rx : rx + rw]
        self.assertNotEqual(dialog_signature(crop1), dialog_signature(crop2))

        calls = []
        delivered = []

        def fake_translate(_crop: np.ndarray, _key: str):
            calls.append(1)
            return ("바릭", "선봉대는 백작을 위해 기꺼이 무기를 드는 부족민들이오.")

        watcher = NpcDialogWatcher(translator=fake_translate)
        self.assertTrue(
            watcher.process_frame(bgr, "fake-key", lambda spk, txt: delivered.append((spk, txt)), blocking=True)
        )
        # 미세 깜빡임 프레임은 같은 대화창으로 간주해 번역기 재호출 없이 차단!
        self.assertFalse(
            watcher.process_frame(flickered, "fake-key", lambda spk, txt: delivered.append((spk, txt)), blocking=True)
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(delivered), 1)

    def test_watcher_blocks_same_translated_text_within_30s_ttl(self) -> None:
        """4) 대화창이 깜빡여 재호출되더라도 번역 텍스트가 최근 30초 내 이미 재생된 내용이면 콜백 차단."""
        if not NPC_DIALOG_SHOT.is_file():
            self.skipTest("NPC 대화 스샷 없음")
        bgr = cv2.imread(str(NPC_DIALOG_SHOT))
        blank = np.full((720, 1280, 3), 16, dtype=np.uint8)

        delivered = []

        def fake_translate(_crop: np.ndarray, _key: str):
            return ("바릭", "선봉대는 백작을 위해 기꺼이 무기를 드는 부족민들이오.")

        watcher = NpcDialogWatcher(translator=fake_translate)
        watcher.process_frame(bgr, "fake-key", lambda spk, txt: delivered.append((spk, txt)), blocking=True)
        # 1프레임 대화창 감지 유실(깜빡임) 후 다시 같은 대화창 등장
        watcher.process_frame(blank, "fake-key", lambda spk, txt: delivered.append((spk, txt)), blocking=True)
        watcher.process_frame(bgr, "fake-key", lambda spk, txt: delivered.append((spk, txt)), blocking=True)

        self.assertEqual(len(delivered), 1, "최근 30초 내 이미 발화한 번역 대사는 재전달되면 안 됩니다")


if __name__ == "__main__":
    unittest.main(verbosity=2)
