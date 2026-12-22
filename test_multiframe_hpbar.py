"""다중 프레임(Multi-Frame) 저속·미동 몬스터 탐지 및 체력게이지(hp_bar) 누락 보강 회귀 테스트."""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from play_runtime.poe2_local_reflex_bot import (
    MonsterTracker,
    detect_monsters_with_boxes_bgr,
    detect_moving_monsters_with_boxes_bgr,
)
from play_runtime.poe2_monster_detector import (
    MultiFrameMotionDetector,
    detect_monster_hp_bars_bgr,
    detect_monsters_residual_flow_bgr,
)


def _make_textured_world(w: int = 1200, h: int = 760, seed: int = 42) -> np.ndarray:
    """고주파 배경 텍스처(돌바닥·습지 풀·모래 패치)가 있는 가상 월드 캔버스 생성."""
    rng = np.random.default_rng(seed)
    base = rng.integers(32, 74, size=(h, w, 3), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (5, 5), 0)
    # 타일 격자 + 바위/모래 무늬로 풍부한 광학 흐름 코너 제공
    for y in range(20, h - 20, 38):
        for x in range(20, w - 20, 44):
            c = int(rng.integers(45, 92))
            cv2.rectangle(base, (x, y), (x + 26, y + 20), (c - 6, c, c + 4), 1)
            cv2.circle(base, (x + 13, y + 10), 4, (c + 12, c + 10, c + 8), -1)
    return base


def _draw_monster_sprite(img: np.ndarray, cx: float, cy: float) -> None:
    """체력바 없는 어두운 풀피 몬스터 스프라이트(내부 디테일 포함) 렌더링."""
    ix, iy = int(round(cx)), int(round(cy))
    # 서브픽셀 보간 효과를 위해 2x 해상도 패치 후 블렌딩
    cv2.ellipse(img, (ix, iy), (18, 26), 0, 0, 360, (24, 30, 38), -1, lineType=cv2.LINE_AA)
    cv2.ellipse(img, (ix, iy - 4), (13, 17), 0, 0, 360, (92, 108, 126), -1, lineType=cv2.LINE_AA)
    cv2.circle(img, (ix - 5, iy - 9), 4, (148, 156, 168), -1, lineType=cv2.LINE_AA)
    cv2.circle(img, (ix + 6, iy + 5), 5, (132, 140, 152), -1, lineType=cv2.LINE_AA)


def test_multiframe_detects_slow_monster_missed_by_single_frame() -> None:
    """1프레임 이동량이 ~2.4px(256px 축소 기준 ~0.64px < 1.60px 임계값)인 저속 몬스터를 다중 프레임(t-3/t-5)으로 탐지."""
    world = _make_textured_world(1280, 800, seed=101)
    view_w, view_h = 960, 576
    cam_x0, cam_y0 = 120, 100

    mf = MultiFrameMotionDetector()
    single_frame_hits = 0
    multiframe_hits = 0
    detected_boxes: List[dict] = []

    # 몬스터가 매 프레임 원본 960x576 기준 (2.4px, 0.8px)씩 아주 천천히 이동
    # 축소(256x154) 기준 프레임당 ~0.66px 이동 -> t-1 단독으로는 1.60px 미달, t-3/t-5에서는 2.0~3.3px 누적!
    mob_start_x, mob_start_y = 330.0, 250.0
    prev_frame = None
    for t in range(7):
        canvas = world.copy()
        mx = cam_x0 + mob_start_x + t * 2.4
        my = cam_y0 + mob_start_y + t * 0.8
        _draw_monster_sprite(canvas, mx, my)
        frame = canvas[cam_y0:cam_y0 + view_h, cam_x0:cam_x0 + view_w].copy()

        if prev_frame is not None:
            t1_boxes = detect_monsters_residual_flow_bgr(prev_frame, frame, base_mag_threshold=1.60)
            single_frame_hits += len(t1_boxes)
            _, merged_boxes = detect_moving_monsters_with_boxes_bgr(
                prev_frame, frame, bg_shift=0.0, multi_detector=mf
            )
            if merged_boxes:
                multiframe_hits += len(merged_boxes)
                detected_boxes.extend(merged_boxes)
        else:
            mf.update_and_detect(frame, primary_boxes=[])
        prev_frame = frame

    assert single_frame_hits == 0, f"단일 프레임(1.60 임계값)에서는 저속 이동이 걸러져야 함: {single_frame_hits}"
    assert multiframe_hits >= 2, f"다중 프레임 누적 비교에서 저속 몬스터가 탐지되어야 함: {multiframe_hits}"
    assert any(
        abs(b["aimX"] - (mob_start_x + 5 * 2.4)) < 36 and abs(b["aimY"] - (mob_start_y + 5 * 0.8)) < 36
        for b in detected_boxes
    )


def test_multiframe_detects_slow_monster_under_camera_pan_and_zero_fp_when_empty() -> None:
    """카메라가 이동 중일 때 빈 배경에서는 오탐 0건이고, 저속 몬스터가 있을 때만 정확히 검출."""
    world = _make_textured_world(1400, 900, seed=202)
    view_w, view_h = 960, 576

    # 1) 몬스터 없는 카메라 패닝 시퀀스 -> 다중 프레임 오탐 0건 검증
    mf_empty = MultiFrameMotionDetector()
    tracker = MonsterTracker()
    prev_frame = None
    confirmed_fp = 0
    raw_fp = 0
    for t in range(8):
        cx0 = 140 + t * 12  # 매 프레임 카메라 12px 패닝 (축소 기준 ~3.2px)
        cy0 = 120 + t * 4
        frame = world[cy0:cy0 + view_h, cx0:cx0 + view_w].copy()
        # 중앙 반투명 파란 Tab 지도 외곽선(카메라와 함께 고정/이동) 추가
        cv2.polylines(
            frame,
            [np.array([[410, 220], [470, 250], [540, 235], [585, 290]], dtype=np.int32)],
            False,
            (185, 145, 105),
            2,
        )
        if prev_frame is not None:
            _, boxes = detect_moving_monsters_with_boxes_bgr(prev_frame, frame, multi_detector=mf_empty)
            raw_fp += len(boxes)
            tr = tracker.update(boxes, bg_dx=-12.0, bg_dy=-4.0, img_w=view_w, img_h=view_h, now=100.0 + t * 0.2)
            confirmed_fp += sum(1 for item in tr if item.get("confirmed") and item.get("misses", 0) == 0)
        else:
            mf_empty.update_and_detect(frame, primary_boxes=[])
        prev_frame = frame

    assert confirmed_fp == 0
    assert raw_fp == 0

    # 2) 동일 카메라 패닝 중 월드 내에서 천천히 움직이는 몬스터 -> 다중 프레임 검출 성공
    mf_mob = MultiFrameMotionDetector()
    prev_frame = None
    pan_hits = 0
    for t in range(7):
        cx0 = 140 + t * 10
        cy0 = 120 + t * 4
        canvas = world.copy()
        # 월드 좌표에서 매 프레임 (-2.8px, +1.0px) 천천히 걸어오는 몬스터
        _draw_monster_sprite(canvas, 140 + 620 - t * 2.8, 120 + 270 + t * 1.0)
        frame = canvas[cy0:cy0 + view_h, cx0:cx0 + view_w].copy()
        if prev_frame is not None:
            _, boxes = detect_moving_monsters_with_boxes_bgr(prev_frame, frame, multi_detector=mf_mob)
            if any(b.get("multiFrameLag") for b in boxes):
                pan_hits += 1
        else:
            mf_mob.update_and_detect(frame, primary_boxes=[])
        prev_frame = frame

    assert pan_hits >= 1


def _make_playfield_frame(bg_bgr: Tuple[int, int, int] = (34, 38, 34)) -> np.ndarray:
    img = np.full((576, 960, 3), bg_bgr, dtype=np.uint8)
    # 몬스터 본체 암부 텍스처가 body_extent를 통과하도록 약간의 노이즈 추가
    rng = np.random.default_rng(7)
    noise = rng.integers(-6, 7, size=img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _paint_monster_with_bar(
    img: np.ndarray,
    x: int,
    y: int,
    red_w: int = 30,
    total_w: int = 30,
    bh: int = 4,
    bar_bgr: Tuple[int, int, int] = (28, 30, 178),
    track_bgr: Tuple[int, int, int] = (18, 20, 32),
) -> None:
    """체력바와 그 아래 몬스터 본체 실루엣을 함께 그립니다."""
    if total_w > red_w:
        img[y:y + bh, x + red_w:x + total_w] = track_bgr
    img[y:y + bh, x:x + red_w] = bar_bgr
    # 바 아래 몬스터 어두운 몸통
    bx0 = max(0, x + total_w // 2 - 18)
    bx1 = min(img.shape[1], x + total_w // 2 + 18)
    by0 = min(img.shape[0] - 2, y + bh + 6)
    by1 = min(img.shape[0] - 1, y + bh + 68)
    if by1 > by0 and bx1 > bx0:
        cv2.rectangle(img, (bx0, by0), (bx1, by1), (22, 26, 28), -1)


def test_hp_bar_detects_southern_field_tab_blue_line_bright_sand_northern_and_wide_bars() -> None:
    """체력바 5대 누락 케이스(하단 필드, 탭 파란 지도 선 교차, 밝은 모래 배경, 북쪽 필드, 넓은 마법/희귀·반피·ES 바) 검출 검증."""
    # 1) 하단 스킬바 위쪽 남쪽 플레이필드 (y=432, 0.75*h > 구 0.73*h 컷)
    south_img = _make_playfield_frame((36, 40, 36))
    _paint_monster_with_bar(south_img, x=465, y=428, red_w=30, total_w=30, bh=4)
    _, boxes_south = detect_monsters_with_boxes_bgr(south_img)
    assert len(boxes_south) == 1
    assert abs(boxes_south[0]["aimX"] - 480) <= 6

    # 2) 중앙 Tab 반투명 파란 지도 선(3px)이 빨간 체력바 한가운데를 가로질러 끊는 경우
    tab_img = _make_playfield_frame((38, 42, 38))
    _paint_monster_with_bar(tab_img, x=450, y=240, red_w=30, total_w=30, bh=4)
    # 체력바 중앙 3px에 탭 지도의 파란색 외곽선 알파 블렌딩/교차 주입
    tab_img[234:252, 463:466] = (158, 122, 92)
    _, boxes_tab = detect_monsters_with_boxes_bgr(tab_img)
    assert len(boxes_tab) == 1
    assert abs(boxes_tab[0]["aimX"] - 465) <= 6

    # 3) 밝은 모래/얼음 배경 위 풀피 체력바 (위쪽은 밝은 모래 R=165, 아래쪽은 어두운 몬스터 그림자 G=38)
    sand_img = _make_playfield_frame((132, 148, 162))
    _paint_monster_with_bar(sand_img, x=380, y=212, red_w=28, total_w=28, bh=5, bar_bgr=(30, 34, 168))
    _, boxes_sand = detect_monsters_with_boxes_bgr(sand_img)
    assert len(boxes_sand) == 1
    assert abs(boxes_sand[0]["aimX"] - 394) <= 6

    # 4) 상단 보스바 아래 북쪽 플레이필드 몬스터 바(y=54, ny=0.094)는 잡고, 실제 상단 보스 HUD 바(y=34, ny=0.059)는 제외
    north_img = _make_playfield_frame((36, 40, 36))
    # 실제 상단 보스 HUD 바 (절대 월드 몬스터 체력바로 잡히면 안 됨)
    north_img[30:40, 330:630] = (25, 28, 175)
    # 북쪽 플레이필드의 일반 몬스터 체력바
    _paint_monster_with_bar(north_img, x=490, y=54, red_w=30, total_w=30, bh=5)
    _, boxes_north = detect_monsters_with_boxes_bgr(north_img)
    assert len(boxes_north) == 1
    assert abs(boxes_north[0]["aimX"] - 505) <= 6
    assert boxes_north[0]["aimY"] > 80

    # 5) 넓은 마법/희귀 체력바(bw=68, 0.071*w > 구 0.06*w 상한) + 어두운 습지 바닥 위 반피 바 + ES 복합 바
    combo_img = _make_playfield_frame((24, 28, 24))
    # 넓은 희귀 체력바
    _paint_monster_with_bar(combo_img, x=210, y=200, red_w=68, total_w=68, bh=5)
    # 어두운 습지 바닥(G~28) 위 반피(red_w=12, 우측 암적색 빈 슬롯 트랙) 체력바
    _paint_monster_with_bar(
        combo_img, x=460, y=230, red_w=12, total_w=30, bh=4, bar_bgr=(24, 26, 165), track_bgr=(18, 22, 34)
    )
    # 좌측 적색 체력(10px) + 우측 청백색 에너지 쉴드(20px) 복합 바
    _paint_monster_with_bar(
        combo_img, x=680, y=230, red_w=10, total_w=30, bh=3, bar_bgr=(85, 88, 138), track_bgr=(126, 122, 112)
    )
    _, boxes_combo = detect_monster_hp_bars_bgr(combo_img)
    aim_xs = sorted(b["aimX"] for b in boxes_combo)
    assert len(aim_xs) == 3, f"넓은 바 / 어두운 습지 반피 바 / ES 복합 바 3개 모두 검출되어야 함: {boxes_combo}"
    assert any(abs(ax - 244) <= 8 for ax in aim_xs)
    assert any(abs(ax - 475) <= 8 for ax in aim_xs)
    assert any(abs(ax - 695) <= 8 for ax in aim_xs)


def test_hp_bar_zero_false_positives_on_synthetic_ui_and_hud() -> None:
    """하단 HP/MP 오브, 스킬바, 패시브/인벤토리 황금 프레임 등 UI 요소에서 체력바 오탐 0건 보장."""
    ui_img = _make_playfield_frame((20, 22, 26))
    # 좌하단 빨간 생명력 오브 (HUD 영역)
    cv2.circle(ui_img, (68, 505), 55, (25, 25, 190), -1)
    # 우하단 파란 마나 오브
    cv2.circle(ui_img, (892, 505), 55, (195, 85, 25), -1)
    # 상단 보스 HUD 바 위치 (y=32)
    ui_img[30:39, 360:600] = (24, 26, 175)
    # 상단 보스바 우하단 원형 화염 상태이상 아이콘 (14x9, ny=0.11)
    cv2.rectangle(ui_img, (626, 61), (640, 70), (22, 30, 178), -1)

    targets, boxes = detect_monsters_with_boxes_bgr(ui_img)
    assert targets == []
    assert boxes == []
