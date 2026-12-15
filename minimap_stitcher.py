"""POE2 실시간 미니맵 자동 이어붙이기(2D SLAM 전체 지도 스티칭) 모듈.

- 외부 AI/메모리 접근 없이 순수 cv2 + numpy로 ~2~3ms 만에 하늘색 지도 윤곽선을 추출하고
  cv2.phaseCorrelate()로 캐릭터 이동 변위를 추적해 1024x1024 도화지에 전체 지도를 누적 합성합니다.
- 누적된 전체 지도(하늘색 벽 + 초록 탐색 발자취 + 빨강/노랑 현재 위치 + N/E/S/W 방위)를
  512x512 선명한 이미지로 렌더링해 Jev/Gemini 방향 판단의 정확도를 극대화합니다.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

CANVAS_SIZE = 2048
TAB_MASK_SIZE = (896, 560)  # (w, h)
CORNER_MASK_SIZE = (384, 384)  # (w, h)
MIN_TARGET_CONFIDENCE = 0.10
_STATE_VERSION = 1


def default_stitched_map_path() -> Path:
    """앱 설치 폴더(패치 시 덮어쓰기 대상) 바깥의 사용자 영구 데이터 경로를 반환합니다."""
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        return Path(appdata) / "Poe2Guide" / "stitched_map_state.npz"
    return Path.home() / ".poe2_guide" / "stitched_map_state.npz"


def default_stitched_map_dir() -> Path:
    """인스턴스 시드별 누적 전체 지도(.npz) 영구 캐시 디렉토리를 반환합니다."""
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        return Path(appdata) / "Poe2Guide" / "stitched_maps"
    return Path.home() / ".poe2_guide" / "stitched_maps"


def _sanitize_instance_key(key: str) -> str:
    """인스턴스 키(예: 'G1_4__2927898530')를 안전한 파일명 스템으로 정규화합니다."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", (key or "").strip())
    return cleaned.strip("._")[:80]

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_DIR_VECTORS: Dict[str, Tuple[float, float]] = {
    "N": (0.0, -1.0),
    "NE": (_INV_SQRT2, -_INV_SQRT2),
    "E": (1.0, 0.0),
    "SE": (_INV_SQRT2, _INV_SQRT2),
    "S": (0.0, 1.0),
    "SW": (-_INV_SQRT2, _INV_SQRT2),
    "W": (-1.0, 0.0),
    "NW": (-_INV_SQRT2, -_INV_SQRT2),
}

# 3D 파란 오브젝트(거점 포털·체크포인트 기둥)의 짙은 파랑(H 107~115, B-G > 40)을 차단하고
# 실제 POE2 지도 외곽 하늘색(H 92~106, B-G <= 38) + 얇은 연보라/청회 선(H 116~135)을 분리 추출하기 위한 커널
_BLOB_OPEN_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
_DENSE_DILATE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
_GUARD_DILATE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_TIGHT_GUARD_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_HALO_DILATE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))


def _filter_thin_map_lines(raw_mask: np.ndarray) -> np.ndarray:
    """형태·밀도 기반 필터로 구멍 뚫린 3D 파란 덩어리(거점·체크포인트)를 제거하고 얇은 지도선만 남깁니다."""
    # 1) 9x9 타원 오프닝(Top-Hat)으로 굵은 단색 내부 제거
    blobs = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, _BLOB_OPEN_KERNEL)
    thin = cv2.bitwise_and(raw_mask, cv2.bitwise_not(blobs))

    # 2) 로컬 17x17 밀도 > 0.36인 밀집 덩어리(룬 구멍이 있는 거점 포털·체크포인트 기둥) 차단
    density = cv2.boxFilter((raw_mask > 0).astype(np.float32), -1, (17, 17), normalize=True)
    dense_mask = cv2.dilate((density > 0.36).astype(np.uint8) * 255, _DENSE_DILATE_KERNEL)
    thin = cv2.bitwise_and(thin, cv2.bitwise_not(dense_mask))

    # 3) 연결 요소 단위 평균 두께(area / perimeter > 2.8) 덩어리 및 6px 미만 점 노이즈 제거
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(thin, connectivity=8)
    if num_labels <= 1:
        return thin
    out = np.zeros_like(thin)
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < 6:
            continue
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        x0 = int(stats[idx, cv2.CC_STAT_LEFT])
        y0 = int(stats[idx, cv2.CC_STAT_TOP])
        comp = labels[y0 : y0 + bh, x0 : x0 + bw] == idx
        # 폭 또는 높이가 5px 이하인 얇은 선분은 수학적으로 두께(area/perim) <= 2.5이므로 findContours 생략(속도 2x)
        if bw > 5 and bh > 5:
            cnts, _ = cv2.findContours(comp.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            perim = sum(cv2.arcLength(c, True) for c in cnts)
            if (area / max(perim, 1.0)) > 2.8:
                continue
        out[y0 : y0 + bh, x0 : x0 + bw][comp] = 255
    return out


def _extract_thin_cyan_mask(crop_bgr: np.ndarray) -> np.ndarray:
    """실제 POE2 스샷 실측 기반으로 3D 파란 오브젝트를 배제하고 하늘색·연보라 지도 윤곽선만 추출합니다."""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    b = crop_bgr[:, :, 0].astype(np.int16)
    g = crop_bgr[:, :, 1].astype(np.int16)
    r = crop_bgr[:, :, 2].astype(np.int16)

    # 1) 외곽 하늘색 지도선: H 92~106, 채도 40~220, B-G <= 50 (짙은 3D 파란 빛 H 107~115 차단)
    cyan_ok = (
        (h >= 92)
        & (h <= 106)
        & (s >= 40)
        & (s <= 220)
        & (v >= 95)
        & ((b - r) >= 20)
        & ((g - r) >= 10)
        & ((b - g) <= 50)
    )

    # 2) 내부·좌측 얇은 연보라/청회 지도선(갈 수 없는 땅·나무 장애물 링 포함):
    #    H 116~135, 낮은~중간 채도(26~100) + 밝은 나무 기둥 위에서도 끊기지 않도록 릿지 임계 10.0 적용
    gray = v.astype(np.float32)
    bg_blur = cv2.GaussianBlur(gray, (15, 15), 0)
    ridge = (gray - bg_blur) > 10.0
    lavender_ok = (
        (h >= 116)
        & (h <= 135)
        & (s >= 26)
        & (s <= 100)
        & (v >= 85)
        & ((b - r) >= 10)
        & ((b - g) >= 12)
        & ridge
    )

    raw_mask = np.where(cyan_ok | lavender_ok, np.uint8(255), np.uint8(0))
    return _filter_thin_map_lines(raw_mask)


def _resize_and_denoise_mask(raw_mask: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """윤곽선 마스크를 정규화 크기로 축소하고 얇은 연보라선까지 보존하면서 1~2px 고립 점 노이즈를 제거합니다."""
    resized = cv2.resize(raw_mask, target_size, interpolation=cv2.INTER_AREA)
    _, binary = cv2.threshold(resized, 55, 255, cv2.THRESH_BINARY)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return binary
    # 면적 3px 미만 고립 점 노이즈만 제거 (1px 얇은 대각선 벽은 100% 보존)
    keep = stats[:, cv2.CC_STAT_AREA] >= 3
    keep[0] = False
    return np.where(keep[labels], np.uint8(255), np.uint8(0))


def extract_map_outline_mask(bgr: Optional[np.ndarray]) -> Tuple[np.ndarray, bool]:
    """POE2 화면에서 하늘색 지도 윤곽선 이진 마스크와 Tab 전체 지도 여부를 반환합니다.

    1) 중앙 영역(x: 15~85%, y: 12~82%)에 얇은 하늘색 윤곽선 픽셀이 충분하면 Tab 전체 지도(is_tab_map=True)
    2) 아니면 우측 상단 작은 미니맵(x: 74~99%, y: 2~30%)에서 추출(is_tab_map=False)
    """
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return np.zeros((CORNER_MASK_SIZE[1], CORNER_MASK_SIZE[0]), dtype=np.uint8), False

    h, w = bgr.shape[:2]
    if w < 100 or h < 100:
        return np.zeros((CORNER_MASK_SIZE[1], CORNER_MASK_SIZE[0]), dtype=np.uint8), False

    # 1) 중앙 Tab 전체 오버레이 지도 확인 (우측 상단 작은 미니맵 영역 x>=72%, y<=32%를 제외한 순수 중앙부로 판별)
    cx0, cx1 = int(w * 0.15), int(w * 0.85)
    cy0, cy1 = int(h * 0.12), int(h * 0.82)
    center_crop = bgr[cy0:cy1, cx0:cx1]
    center_mask = _extract_thin_cyan_mask(center_crop)

    # 우상단 미니맵과 겹치는 우상 귀퉁이를 제외한 영역에서 Tab 지도 픽셀 수를 계산
    excl_x = max(0, int(w * 0.72) - cx0)
    excl_y = max(0, int(h * 0.32) - cy0)
    tab_check = center_mask.copy()
    if excl_x < tab_check.shape[1] and excl_y > 0:
        tab_check[:excl_y, excl_x:] = 0
    center_px = int((tab_check > 0).sum())
    min_tab_px = max(120, int(center_mask.size * 0.0010))

    if center_px >= min_tab_px:
        return _resize_and_denoise_mask(center_mask, TAB_MASK_SIZE), True

    # 2) 우측 상단 작은 미니맵 추출
    mx0, mx1 = int(w * 0.74), int(w * 0.99)
    my0, my1 = int(h * 0.02), max(int(h * 0.02) + 32, int(h * 0.30))
    corner_crop = bgr[my0:my1, mx0:mx1]
    corner_mask = _extract_thin_cyan_mask(corner_crop)
    return _resize_and_denoise_mask(corner_mask, CORNER_MASK_SIZE), False


def extract_map_portals(
    bgr: Optional[np.ndarray],
    is_tab_map: bool = True,
    wall_mask: Optional[np.ndarray] = None,
) -> List[Tuple[float, float]]:
    """지도 위 주황색 구역 입구(포털 문) 아이콘 중심 좌표를 정규화 마스크 좌표계로 추출합니다.

    - 화면 중앙(캐릭터 황금 날개·이펙트·주황 X 마커) 가로 ±8% · 세로 ±10% 영역 제외
    - wall_mask가 주어지면 반경 18px 이내에 실제 지도 벽선이 있는 후보만 인정(허공 횃불·스킬 불꽃 차단)
    """
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return []
    h, w = bgr.shape[:2]
    if w < 100 or h < 100:
        return []

    if is_tab_map:
        cx0, cx1 = int(w * 0.15), int(w * 0.85)
        cy0, cy1 = int(h * 0.12), int(h * 0.82)
        crop = bgr[cy0:cy1, cx0:cx1]
        mw, mh = TAB_MASK_SIZE
        player_rel_x, player_rel_y = 0.50, 0.54
        excl_rx, excl_ry, player_excl_r = 0.08, 0.10, 0.11
    else:
        mx0, mx1 = int(w * 0.74), int(w * 0.99)
        my0, my1 = int(h * 0.02), max(int(h * 0.02) + 32, int(h * 0.30))
        crop = bgr[my0:my1, mx0:mx1]
        mw, mh = CORNER_MASK_SIZE
        player_rel_x, player_rel_y = 0.50, 0.50
        excl_rx, excl_ry, player_excl_r = 0.08, 0.10, 0.09

    ch, cw = crop.shape[:2]
    if ch < 20 or cw < 20:
        return []

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    orange_hsv = cv2.inRange(
        hsv,
        np.array([5, 150, 170], dtype=np.uint8),
        np.array([20, 255, 255], dtype=np.uint8),
    )
    b = crop[:, :, 0].astype(np.int16)
    g = crop[:, :, 1].astype(np.int16)
    r = crop[:, :, 2].astype(np.int16)
    orange_bgr = (r >= 175) & ((r - b) >= 95) & (g >= 55) & (g <= 180)
    mask = np.where((orange_hsv > 0) & orange_bgr, np.uint8(255), np.uint8(0))

    has_wall_check = (
        wall_mask is not None
        and isinstance(wall_mask, np.ndarray)
        and wall_mask.ndim == 2
        and int((wall_mask > 0).sum()) >= 15
    )

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    portals: List[Tuple[float, float]] = []
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 8 or area > 900 or bw <= 0 or bh <= 0:
            continue
        aspect = float(bw) / float(bh)
        if not (0.45 <= aspect <= 1.85):
            continue
        fill_ratio = float(area) / float(bw * bh)
        if fill_ratio < 0.50:
            continue

        cx, cy = float(centroids[i][0]), float(centroids[i][1])
        rel_x = cx / float(cw)
        rel_y = cy / float(ch)
        # 화면 중앙(캐릭터 날개·불꽃·주황 X 마커) 제외
        if (abs(rel_x - player_rel_x) <= excl_rx and abs(rel_y - player_rel_y) <= excl_ry) or (
            math.hypot(rel_x - player_rel_x, rel_y - player_rel_y) <= player_excl_r
        ):
            continue

        px_m = rel_x * float(mw)
        py_m = rel_y * float(mh)

        # 지도 벽선(wall_mask)과 반경 24px 이내로 인접한 주황 문 아이콘만 후보 인정
        if has_wall_check and wall_mask is not None:
            wm_h, wm_w = wall_mask.shape[:2]
            wx_i = int(round(rel_x * float(wm_w)))
            wy_i = int(round(rel_y * float(wm_h)))
            # 896x560 HD 마스크 기준 ~62px(기존 256x160 기준 ~18px 환산) 이내에 벽선이 있는 후보만 인정
            rad = max(24, int(round(min(wm_w, wm_h) * 0.11)))
            x_lo, x_hi = max(0, wx_i - rad), min(wm_w, wx_i + rad + 1)
            y_lo, y_hi = max(0, wy_i - rad), min(wm_h, wy_i + rad + 1)
            if int((wall_mask[y_lo:y_hi, x_lo:x_hi] > 0).sum()) == 0:
                continue

        portals.append((px_m, py_m))

    return portals


def _vector_to_8dir(dx: float, dy: float) -> str:
    """도화지 벡터 (dx, dy)를 8방위 문자열(N, NE, E, SE, S, SW, W, NW)로 변환합니다."""
    angle_deg = math.degrees(math.atan2(dy, dx))
    # 0=E, 45=SE, 90=S, 135=SW, ±180=W, -135=NW, -90=N, -45=NE
    dirs = ("E", "SE", "S", "SW", "W", "NW", "N", "NE")
    idx = int(round(angle_deg / 45.0)) % 8
    return dirs[idx]


class MinimapStitcher:
    """연속 프레임의 미니맵/Tab 지도 윤곽선을 phaseCorrelate로 이어붙여 전체 지도를 구축합니다."""

    def __init__(
        self,
        canvas_size: int = CANVAS_SIZE,
        persist_path: Optional[Path] = None,
        cache_dir: Optional[Path] = None,
        max_cached_instances: int = 12,
    ) -> None:
        self.canvas_size = int(canvas_size)
        self.persist_path: Optional[Path] = Path(persist_path) if persist_path is not None else None
        self.cache_dir: Optional[Path] = Path(cache_dir) if cache_dir is not None else None
        self.max_cached_instances: int = max(1, int(max_cached_instances))
        self._save_interval_sec: float = 3.0
        self._last_save_ts: float = 0.0
        self._conf: np.ndarray = np.zeros((self.canvas_size, self.canvas_size), dtype=np.float32)
        self.canvas: np.ndarray = np.zeros((self.canvas_size, self.canvas_size), dtype=np.uint8)
        self.pos_x: float = self.canvas_size * 0.5
        self.pos_y: float = self.canvas_size * 0.5
        self.trail: List[Tuple[float, float]] = []
        self.portals: List[Tuple[float, float]] = []
        self._portal_candidates: List[Tuple[float, float, int]] = []
        self.zone_name: str = ""
        self.instance_key: str = ""
        self._prev_f32: Optional[np.ndarray] = None
        self._prev_is_tab: Optional[bool] = None
        self._hann_cache: dict[Tuple[int, int], np.ndarray] = {}
        self._mode_scale: Dict[bool, float] = {True: 1.0, False: 1.0}
        self._target_dir: str = "NONE"
        self._target_conf: float = 0.0
        self._target_world_pos: Optional[Tuple[float, float]] = None

        # 시작 시 마지막 활성 인스턴스 지도 자동 복원 (cache_dir 우선, 없으면 persist_path)
        restored = False
        if self.cache_dir is not None:
            restored = self._restore_last_active_instance()
        if not restored and self.persist_path is not None and self.persist_path.is_file():
            self.load_state()

    def _instance_file(self, instance_key: str) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        safe_key = _sanitize_instance_key(instance_key)
        if not safe_key:
            return None
        return self.cache_dir / f"{safe_key}.npz"

    def _last_active_meta_path(self) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        return self.cache_dir / "_last_active.json"

    def _write_last_active_meta(self) -> None:
        meta_path = self._last_active_meta_path()
        if meta_path is None:
            return
        try:
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = meta_path.with_suffix(".json.tmp")
            payload = {
                "instance_key": self.instance_key,
                "zone_name": self.zone_name,
                "updated_at": time.time(),
            }
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, meta_path)
        except Exception:
            pass

    def _restore_last_active_instance(self) -> bool:
        meta_path = self._last_active_meta_path()
        if meta_path is None or not meta_path.is_file():
            return False
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            last_key = _sanitize_instance_key(str(data.get("instance_key") or ""))
            if not last_key:
                return False
            inst_file = self._instance_file(last_key)
            if inst_file is not None and inst_file.is_file() and self.load_state(inst_file):
                self.instance_key = last_key
                return True
        except Exception:
            return False
        return False

    def _prune_old_instance_caches(self) -> None:
        """인스턴스 캐시 디렉토리에 최근 max_cached_instances개만 남기고 오래된 .npz를 정리합니다."""
        if self.cache_dir is None or not self.cache_dir.is_dir():
            return
        try:
            active_name = f"{_sanitize_instance_key(self.instance_key)}.npz" if self.instance_key else ""
            files = sorted(
                (p for p in self.cache_dir.glob("*.npz") if p.is_file()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for old in files[self.max_cached_instances :]:
                if active_name and old.name == active_name:
                    continue
                try:
                    old.unlink()
                except OSError:
                    pass
        except OSError:
            pass

    def _save_to_file(self, target: Path) -> bool:
        tmp_path = target.with_suffix(target.suffix + ".tmp")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            trail_arr = (
                np.asarray(self.trail, dtype=np.float64).reshape(-1, 2)
                if self.trail
                else np.zeros((0, 2), dtype=np.float64)
            )
            portals_arr = (
                np.asarray(self.portals, dtype=np.float64).reshape(-1, 2)
                if self.portals
                else np.zeros((0, 2), dtype=np.float64)
            )
            with tmp_path.open("wb") as f:
                np.savez_compressed(
                    f,
                    version=np.int32(_STATE_VERSION),
                    conf=self._conf.astype(np.float32, copy=False),
                    pos=np.array([self.pos_x, self.pos_y], dtype=np.float64),
                    trail=trail_arr,
                    portals=portals_arr,
                    zone_name=np.array(self.zone_name),
                    instance_key=np.array(self.instance_key),
                    mode_scale=np.array(
                        [self._mode_scale.get(True, 1.0), self._mode_scale.get(False, 1.0)],
                        dtype=np.float64,
                    ),
                    target_dir=np.array(self._target_dir),
                    target_conf=np.float64(self._target_conf),
                    target_world_pos=(
                        np.array([self._target_world_pos[0], self._target_world_pos[1]], dtype=np.float64)
                        if self._target_world_pos is not None
                        else np.zeros((0,), dtype=np.float64)
                    ),
                )
            os.replace(tmp_path, target)
            return True
        except Exception:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            return False

    def save_state(self, path: Optional[Path] = None) -> bool:
        """누적 전체 지도·신뢰도·위치·발자취·구역·예측 목적지를 원자적으로 디스크에 저장합니다."""
        if path is not None:
            ok = self._save_to_file(Path(path))
            if ok:
                self._last_save_ts = time.monotonic()
            return ok

        saved_any = False
        if self.cache_dir is not None and self.instance_key:
            inst_file = self._instance_file(self.instance_key)
            if inst_file is not None and self._save_to_file(inst_file):
                saved_any = True
                self._write_last_active_meta()
                self._prune_old_instance_caches()

        if self.persist_path is not None:
            if self._save_to_file(self.persist_path):
                saved_any = True

        if saved_any:
            self._last_save_ts = time.monotonic()
        return saved_any

    def load_state(self, path: Optional[Path] = None) -> bool:
        """디스크에 저장된 누적 전체 지도 상태를 복원합니다(손상·버전 불일치 시 안전 무시)."""
        target = Path(path) if path is not None else self.persist_path
        if target is None or not target.is_file():
            return False
        try:
            with np.load(target, allow_pickle=False) as data:
                ver = int(data["version"])
                if ver != _STATE_VERSION:
                    return False
                conf = np.asarray(data["conf"], dtype=np.float32)
                if conf.shape != (self.canvas_size, self.canvas_size):
                    return False
                pos = np.asarray(data["pos"], dtype=np.float64).reshape(-1)
                if pos.size < 2:
                    return False
                trail_arr = np.asarray(data["trail"], dtype=np.float64).reshape(-1, 2)
                portals_arr = (
                    np.asarray(data["portals"], dtype=np.float64).reshape(-1, 2)
                    if "portals" in data.files
                    else np.zeros((0, 2), dtype=np.float64)
                )
                zone_name = str(data["zone_name"].item())
                inst_key = str(data["instance_key"].item()) if "instance_key" in data.files else ""
                ms_arr = np.asarray(data["mode_scale"], dtype=np.float64).reshape(-1)
                target_dir = str(data["target_dir"].item())
                target_conf = float(data["target_conf"])
                twp_arr = (
                    np.asarray(data["target_world_pos"], dtype=np.float64).reshape(-1)
                    if "target_world_pos" in data.files
                    else np.zeros((0,), dtype=np.float64)
                )

            self._conf = np.clip(conf, 0.0, 1.0).astype(np.float32)
            self.canvas = (self._conf >= 0.45).astype(np.uint8) * 255
            self.pos_x = float(max(0.0, min(self.canvas_size - 1.0, pos[0])))
            self.pos_y = float(max(0.0, min(self.canvas_size - 1.0, pos[1])))
            self.trail = [(float(x), float(y)) for x, y in trail_arr]
            self.portals = [(float(x), float(y)) for x, y in portals_arr][:20]
            self.zone_name = zone_name.strip()
            if inst_key.strip():
                self.instance_key = _sanitize_instance_key(inst_key)
            self._mode_scale = {
                True: float(ms_arr[0]) if ms_arr.size >= 1 else 1.0,
                False: float(ms_arr[1]) if ms_arr.size >= 2 else 1.0,
            }
            self.set_predicted_direction(target_dir, target_conf)
            if twp_arr.size >= 2 and self._target_dir in _DIR_VECTORS and self._target_conf >= MIN_TARGET_CONFIDENCE:
                self._target_world_pos = (
                    float(max(0.0, min(self.canvas_size - 1.0, twp_arr[0]))),
                    float(max(0.0, min(self.canvas_size - 1.0, twp_arr[1]))),
                )
            self._prev_f32 = None
            self._prev_is_tab = None
            return True
        except Exception:
            return False

    def _maybe_auto_save(self, force: bool = False) -> None:
        if self.persist_path is None and self.cache_dir is None:
            return
        now = time.monotonic()
        if force or (now - self._last_save_ts) >= self._save_interval_sec:
            self.save_state()

    def _clear_canvas_in_memory(self, zone_name: str = "") -> None:
        self._conf.fill(0.0)
        self.canvas.fill(0)
        self.pos_x = self.canvas_size * 0.5
        self.pos_y = self.canvas_size * 0.5
        self.trail.clear()
        self.portals.clear()
        self._portal_candidates.clear()
        self.zone_name = (zone_name or "").strip()
        self._prev_f32 = None
        self._prev_is_tab = None
        self._mode_scale = {True: 1.0, False: 1.0}
        self._target_dir = "NONE"
        self._target_conf = 0.0
        self._target_world_pos = None

    def switch_instance(self, zone_name: str, instance_key: str) -> bool:
        """인스턴스(area + seed) 전환 시 이전 지도를 저장하고, 재입장이면 복원·새 시드면 초기화합니다.

        Returns:
            True: 기존 캐시에서 이전 지도를 복원한 경우
            False: 동일 인스턴스 유지 또는 새 빈 지도로 초기화한 경우
        """
        new_key = _sanitize_instance_key(instance_key)
        clean_zone = (zone_name or "").strip()

        if not new_key:
            if clean_zone and clean_zone != self.zone_name:
                self.reset(clean_zone)
            return False

        # 같은 인스턴스(area + seed 일치)면 기존 도화지를 그대로 유지
        if new_key == self.instance_key:
            if clean_zone:
                self.zone_name = clean_zone
            return False

        # 다른 인스턴스로 떠나기 전에 현재 그려진 벽이 있으면 디스크에 저장
        if self.instance_key and int((self.canvas > 0).sum()) > 0:
            self.save_state()

        # 새 인스턴스 키의 캐시가 있으면 복원, 없으면(새 맵 또는 인스턴스 리셋으로 시드 변경) 빈 맵 시작
        inst_file = self._instance_file(new_key)
        if inst_file is not None and inst_file.is_file() and self.load_state(inst_file):
            self.instance_key = new_key
            if clean_zone:
                self.zone_name = clean_zone
            self._write_last_active_meta()
            if self.persist_path is not None:
                self._save_to_file(self.persist_path)
            return True

        self._clear_canvas_in_memory(clean_zone)
        self.instance_key = new_key
        self._write_last_active_meta()
        if self.persist_path is not None:
            self._save_to_file(self.persist_path)
        return False

    def reset(self, zone_name: str = "", clear_instance_cache: bool = False) -> None:
        """새 구역 입장 또는 수동 초기화 시 도화지·신뢰도 맵·발자취·기준 프레임·예측 목적지를 초기화합니다."""
        self._clear_canvas_in_memory(zone_name)
        if clear_instance_cache and self.cache_dir is not None and self.instance_key:
            inst_file = self._instance_file(self.instance_key)
            if inst_file is not None and inst_file.is_file():
                try:
                    inst_file.unlink()
                except OSError:
                    pass
            if self.persist_path is not None:
                self._save_to_file(self.persist_path)
            return
        self._maybe_auto_save(force=True)

    def set_predicted_direction(self, direction: str, confidence: float) -> None:
        """Jev/Gemini가 판단한 8방향과 신뢰도를 저장하고, 맵 위 예상 목적지 월드 좌표를 고정(anchor)합니다."""
        d = str(direction or "NONE").strip().upper()
        c = max(0.0, min(1.0, float(confidence or 0.0)))
        self._target_world_pos = None
        if d in _DIR_VECTORS and c >= MIN_TARGET_CONFIDENCE:
            self._target_dir = d
            self._target_conf = c
            self._target_world_pos = self._compute_frontier_target()
        else:
            self._target_dir = "NONE"
            self._target_conf = 0.0

    def _compute_frontier_target(self) -> Optional[Tuple[float, float]]:
        """현재 캐릭터 도화지 위치에서 예측 8방향의 미탐색 프론티어 목적지 좌표 (tx, ty)를 계산합니다."""
        vec = _DIR_VECTORS.get(self._target_dir)
        if vec is None or self._target_conf < MIN_TARGET_CONFIDENCE:
            return None
        vx, vy = vec

        # 누적 윤곽선 경계(미탐색 프론티어)에서 발자취와 겹치지 않는 열린 지점을 45~180px 범위에서 탐색
        ys, xs = np.where(self.canvas > 0)
        if len(xs) >= 10:
            min_x, max_x = float(xs.min()), float(xs.max())
            min_y, max_y = float(ys.min()), float(ys.max())
        else:
            min_x, max_x = self.pos_x - 80.0, self.pos_x + 80.0
            min_y, max_y = self.pos_y - 80.0, self.pos_y + 80.0

        best_dist = 105.0
        best_score = -1e9
        recent_trail = self.trail[-80:] if self.trail else []

        for d in range(48, 181, 6):
            cand_x = self.pos_x + vx * float(d)
            cand_y = self.pos_y + vy * float(d)
            if not (24.0 <= cand_x <= self.canvas_size - 24.0 and 24.0 <= cand_y <= self.canvas_size - 24.0):
                continue
            # 이미 지나온 발자취와 멀수록(미탐색 방향일수록) 가산점
            min_trail_d = 999.0
            for tx_p, ty_p in recent_trail:
                td = math.hypot(cand_x - tx_p, cand_y - ty_p)
                if td < min_trail_d:
                    min_trail_d = td
            # 현재까지 알려진 지도 외곽(프론티어) 부근에 안착하도록 보너스 부여
            near_frontier = (
                (min_x - 36.0 <= cand_x <= max_x + 36.0) and (min_y - 36.0 <= cand_y <= max_y + 36.0)
            )
            frontier_bonus = 25.0 if near_frontier else -0.35 * abs(float(d) - 110.0)
            # 벽 픽셀 바로 위는 살짝 감점 (열린 통로 끝지점 선호)
            ix, iy = int(round(cand_x)), int(round(cand_y))
            wall_pen = -18.0 if self.canvas[iy, ix] > 0 else 0.0
            score = min(min_trail_d, 110.0) * 0.6 + frontier_bonus + wall_pen - abs(float(d) - 110.0) * 0.15
            if score > best_score:
                best_score = score
                best_dist = float(d)

        tx = max(24.0, min(self.canvas_size - 24.0, self.pos_x + vx * best_dist))
        ty = max(24.0, min(self.canvas_size - 24.0, self.pos_y + vy * best_dist))
        return (tx, ty)

    def compute_predicted_target(self) -> Optional[Tuple[float, float]]:
        """고정된 예상 목적지 월드 좌표(tx, ty)를 반환합니다(없으면 현재 위치 기준으로 산출)."""
        if self._target_dir not in _DIR_VECTORS or self._target_conf < MIN_TARGET_CONFIDENCE:
            return None
        if self._target_world_pos is not None:
            return self._target_world_pos
        return self._compute_frontier_target()

    def get_live_target_bearing(self) -> Optional[Tuple[float, str, float]]:
        """현재 캐릭터 위치 -> 고정된 예상 목적지(◎ TARGET)의 실시간 (angle_deg, dir8, dist_px)를 반환합니다."""
        tgt = self.compute_predicted_target()
        if tgt is None:
            return None
        dx = float(tgt[0] - self.pos_x)
        dy = float(tgt[1] - self.pos_y)
        dist_px = math.hypot(dx, dy)
        if dist_px < 1.0:
            vec = _DIR_VECTORS[self._target_dir]
            return (math.degrees(math.atan2(vec[1], vec[0])), self._target_dir, dist_px)
        return (math.degrees(math.atan2(dy, dx)), _vector_to_8dir(dx, dy), dist_px)

    def get_stats(self) -> Dict[str, Any]:
        """대시보드 미리보기 상태 바에 표시할 누적 지도 통계 딕셔너리를 반환합니다."""
        if self._prev_is_tab is True:
            mode_label = "Tab 전체 지도"
        elif self._prev_is_tab is False:
            mode_label = "코너 미니맵"
        else:
            mode_label = "대기 중"
        return {
            "zone_name": self.zone_name or "미감지",
            "instance_key": self.instance_key,
            "mode_label": mode_label,
            "outline_pixels": int((self.canvas > 0).sum()),
            "trail_points": len(self.trail),
            "portal_count": len(self.portals),
            "target_dir": self._target_dir,
            "target_conf": self._target_conf,
        }

    def _record_portals_from_frame(
        self,
        bgr: Optional[np.ndarray],
        is_tab: bool,
        mode_scale: float = 1.0,
        wall_mask: Optional[np.ndarray] = None,
    ) -> None:
        """현재 프레임에서 벽선 인접 주황 입구 후보를 수집하고, 2프레임 이상 같은 위치(14px 이내)에 고정된 후보만 확정합니다."""
        raw_portals = extract_map_portals(bgr, is_tab_map=is_tab, wall_mask=wall_mask)
        if not raw_portals:
            return
        mw, mh = TAB_MASK_SIZE if is_tab else CORNER_MASK_SIZE
        sc = float(mode_scale or 1.0)
        for mx, my in raw_portals:
            wx = max(8.0, min(self.canvas_size - 8.0, self.pos_x + (mx - mw * 0.5) * sc))
            wy = max(8.0, min(self.canvas_size - 8.0, self.pos_y + (my - mh * 0.5) * sc))

            # 1) 이미 확정된 포털과 22px 이내면 위치 EMA 보정
            merged = False
            for idx, (ox, oy) in enumerate(self.portals):
                if math.hypot(wx - ox, wy - oy) < 22.0:
                    self.portals[idx] = (ox * 0.7 + wx * 0.3, oy * 0.7 + wy * 0.3)
                    merged = True
                    break
            if merged:
                continue

            # 2) 후보 목록에서 14px 이내 재확인 시 2프레임 확정 승격 (일시적 스킬 불꽃·드롭 이펙트 100% 차단)
            cand_matched = False
            for c_idx, (cx_p, cy_p, hits) in enumerate(self._portal_candidates):
                if math.hypot(wx - cx_p, wy - cy_p) <= 14.0:
                    nx = cx_p * 0.5 + wx * 0.5
                    ny = cy_p * 0.5 + wy * 0.5
                    new_hits = hits + 1
                    if new_hits >= 2:
                        if len(self.portals) < 20:
                            self.portals.append((nx, ny))
                        self._portal_candidates.pop(c_idx)
                    else:
                        self._portal_candidates[c_idx] = (nx, ny, new_hits)
                    cand_matched = True
                    break
            if not cand_matched:
                self._portal_candidates.append((wx, wy, 1))
                if len(self._portal_candidates) > 40:
                    self._portal_candidates = self._portal_candidates[-40:]

    def get_portal_directions_summary(self) -> str:
        """현재 캐릭터 위치 기준으로 기록된 맵 입구들의 8방향·거리를 요약 문자열로 반환합니다."""
        if not self.portals:
            return ""
        items: List[Tuple[float, str]] = []
        for px, py in self.portals:
            dx = px - self.pos_x
            dy = py - self.pos_y
            dist = math.hypot(dx, dy)
            d_str = _vector_to_8dir(dx, dy)
            items.append((dist, f"{d_str}(약 {int(round(dist))}px)"))
        items.sort(key=lambda t: t[0])
        return ", ".join(text for _, text in items[:6])

    @staticmethod
    def _scale_mask_centered(mask: np.ndarray, scale: float) -> np.ndarray:
        """마스크를 중심 기준으로 scale배 확대/축소해 원래 크기 캔버스에 배치합니다."""
        if abs(scale - 1.0) < 0.02:
            return mask
        mh, mw = mask.shape[:2]
        nw = max(16, int(round(mw * scale)))
        nh = max(16, int(round(mh * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        scaled = cv2.resize(mask, (nw, nh), interpolation=interp)
        _, scaled = cv2.threshold(scaled, 32, 255, cv2.THRESH_BINARY)
        out = np.zeros((mh, mw), dtype=np.uint8)
        ox = (mw - nw) // 2
        oy = (mh - nh) // 2
        dx0, dy0 = max(0, ox), max(0, oy)
        dx1, dy1 = min(mw, ox + nw), min(mh, oy + nh)
        if dx1 > dx0 and dy1 > dy0:
            out[dy0:dy1, dx0:dx1] = scaled[dy0 - oy : dy1 - oy, dx0 - ox : dx1 - ox]
        return out

    def _align_mode_switch_mask(self, mask: np.ndarray, is_tab: bool) -> Tuple[np.ndarray, float, float]:
        """Tab↔코너 미니맵 전환 시 현재 도화지 패치와 5단계 다중 스케일(0.75~1.35x) 상관 정합을 수행합니다."""
        mh, mw = mask.shape[:2]
        cx, cy = int(round(self.pos_x)), int(round(self.pos_y))
        x0, y0 = cx - mw // 2, cy - mh // 2
        x1, y1 = x0 + mw, y0 + mh

        canvas_patch = np.zeros((mh, mw), dtype=np.uint8)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(self.canvas_size, x1), min(self.canvas_size, y1)
        if sx1 > sx0 and sy1 > sy0:
            canvas_patch[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = self.canvas[sy0:sy1, sx0:sx1]

        if int((canvas_patch > 0).sum()) < 25:
            return mask, 0.0, 0.0

        ref_f32 = cv2.GaussianBlur(canvas_patch.astype(np.float32), (3, 3), 0.8)
        hann = self._get_hann(ref_f32.shape)
        best_resp = -1.0
        best_scale = 1.0
        best_mask = mask
        best_dx = 0.0
        best_dy = 0.0

        for sc in (0.75, 0.90, 1.0, 1.15, 1.35):
            cand = self._scale_mask_centered(mask, sc)
            if int((cand > 0).sum()) < 15:
                continue
            cand_f32 = cv2.GaussianBlur(cand.astype(np.float32), (3, 3), 0.8)
            (dx, dy), resp = cv2.phaseCorrelate(ref_f32, cand_f32, hann)
            if resp > best_resp and math.hypot(dx, dy) <= 32.0:
                best_resp = float(resp)
                best_scale = sc
                best_mask = cand
                best_dx = -float(dx)
                best_dy = -float(dy)

        if best_resp >= 0.14:
            self._mode_scale[is_tab] = best_scale
            return best_mask, best_dx, best_dy
        return mask, 0.0, 0.0

    def _get_hann(self, shape: Tuple[int, int]) -> np.ndarray:
        win = self._hann_cache.get(shape)
        if win is None:
            # cv2.createHanningWindow expects (width, height)
            win = cv2.createHanningWindow((shape[1], shape[0]), cv2.CV_32F)
            self._hann_cache[shape] = win
        return win

    def _make_corr_f32(self, mask_u8: np.ndarray) -> Tuple[np.ndarray, float]:
        """phaseCorrelate용 float32 입력을 생성합니다. 고해상도(>400px)는 1/2 축소 후 블러해 4배 고속화합니다."""
        h, w = mask_u8.shape[:2]
        if max(h, w) > 400:
            small = cv2.resize(mask_u8, (max(32, w // 2), max(32, h // 2)), interpolation=cv2.INTER_AREA)
            return cv2.GaussianBlur(small.astype(np.float32), (3, 3), 0.8), 2.0
        return cv2.GaussianBlur(mask_u8.astype(np.float32), (3, 3), 0.8), 1.0

    def _align_to_canvas(
        self,
        mask: np.ndarray,
        est_x: float,
        est_y: float,
        cur_corr_f32: Optional[np.ndarray] = None,
        corr_scale: float = 1.0,
    ) -> Tuple[float, float, float]:
        """예상 위치(est_x, est_y) 주변의 실제 누적 도화지와 직접 phaseCorrelate해 누적 드리프트를 0px로 보정합니다."""
        mh, mw = mask.shape[:2]
        cx, cy = int(round(est_x)), int(round(est_y))
        x0, y0 = cx - mw // 2, cy - mh // 2
        x1, y1 = x0 + mw, y0 + mh

        canvas_patch = np.zeros((mh, mw), dtype=np.uint8)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(self.canvas_size, x1), min(self.canvas_size, y1)
        if sx1 > sx0 and sy1 > sy0:
            canvas_patch[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = self.canvas[sy0:sy1, sx0:sx1]

        if int((canvas_patch > 0).sum()) < 40:
            return 0.0, 0.0, 0.0

        ref_f32, sc_ref = self._make_corr_f32(canvas_patch)
        if cur_corr_f32 is not None and cur_corr_f32.shape == ref_f32.shape:
            cur_f32 = cur_corr_f32
            sc = corr_scale
        else:
            cur_f32, sc = self._make_corr_f32(mask)
        hann = self._get_hann(ref_f32.shape)
        (dx, dy), resp = cv2.phaseCorrelate(ref_f32, cur_f32, hann)
        dx *= sc
        dy *= sc
        if resp >= 0.08 and abs(dx) <= 18.0 and abs(dy) <= 18.0:
            return -float(dx), -float(dy), float(resp)
        return 0.0, 0.0, float(resp)

    def _paste_mask_at(
        self,
        mask: np.ndarray,
        cx: float,
        cy: float,
        clean_double_lines: bool = False,
        allow_decay: bool = True,
    ) -> None:
        """Confidence Map 기반으로 현재 시야 ROI 내부를 갱신합니다.

        - 현재 시야 내 검출 픽셀: 신뢰도 +0.50 (1프레임=0.50 표시, 2프레임 이상=1.0 영구 잠금)
        - 5x5 보호대 바깥 미확정 노이즈: 감쇠 소거
        - clean_double_lines=True(고신뢰 Tab 정합): 현재 선과 2~6px 떨어진 이중 잔선만 부드럽게 감쇠해 단일 선 유지
        """
        mh, mw = mask.shape[:2]
        x0 = int(round(cx - mw * 0.5))
        y0 = int(round(cy - mh * 0.5))
        x1 = x0 + mw
        y1 = y0 + mh

        # 도화지 경계 클램핑
        dst_x0 = max(0, x0)
        dst_y0 = max(0, y0)
        dst_x1 = min(self.canvas_size, x1)
        dst_y1 = min(self.canvas_size, y1)
        if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
            return

        src_x0 = dst_x0 - x0
        src_y0 = dst_y0 - y0
        src_x1 = src_x0 + (dst_x1 - dst_x0)
        src_y1 = src_y0 + (dst_y1 - dst_y0)

        patch = mask[src_y0:src_y1, src_x0:src_x1]
        present = patch > 0
        present_count = int(present.sum())
        conf_roi = self._conf[dst_y0:dst_y1, dst_x0:dst_x1]

        # 1) 현재 프레임 검출 픽셀: 신뢰도 +0.50 (1프레임=0.50 표시, 2프레임 이상=1.0 영구 잠금)
        conf_roi[present] = np.minimum(1.0, conf_roi[present] + 0.50)

        # 2) 저밀도/빈 프레임(< 25px, Tab 끄거나 UI 가림) 또는 모드 전환 직후에는 기존 벽선 감쇠 금지
        if allow_decay and present_count >= 25:
            present_u8 = present.astype(np.uint8) * 255
            # 3) 5x5 팽창 보호대(1~2px 서브픽셀 흔들림 보호) + 2프레임 확정 벽선(conf >= 0.85) 영구 잠금
            protected = cv2.dilate(present_u8, _GUARD_DILATE_KERNEL) > 0
            decay_mask = (~protected) & (conf_roi < 0.85)
            conf_roi[decay_mask] *= 0.55
            conf_roi[(conf_roi < 0.25) & decay_mask] = 0.0

            # 4) 고신뢰 Tab 정합 시 현재 선에서 2~6px 옆으로 어긋난 이중 잔선만 부드럽게 감쇠해 칼같은 단일선 유지
            if clean_double_lines:
                tight = cv2.dilate(present_u8, _TIGHT_GUARD_KERNEL) > 0
                halo = (cv2.dilate(present_u8, _HALO_DILATE_KERNEL) > 0) & (~tight)
                conf_roi[halo] *= 0.45
                conf_roi[(conf_roi < 0.25) & halo] = 0.0

        self.canvas[dst_y0:dst_y1, dst_x0:dst_x1] = (conf_roi >= 0.45).astype(np.uint8) * 255

    def update(self, bgr: Optional[np.ndarray], zone_name: str = "") -> Tuple[float, float]:
        """새 프레임을 받아 이동량을 추적하고 도화지 직접 정합으로 0px 드리프트 누적 지도를 구축합니다."""
        clean_zone = (zone_name or "").strip()
        if clean_zone and self.zone_name and clean_zone != self.zone_name:
            self.reset(clean_zone)
        elif clean_zone and not self.zone_name:
            self.zone_name = clean_zone

        mask, is_tab = extract_map_outline_mask(bgr)
        if int((mask > 0).sum()) < 15:
            return (0.0, 0.0)

        # Tab↔코너 미니맵 모드 전환 시 기존 도화지와 다중 스케일 정합으로 끊김 없이 축척 보정
        if self._prev_is_tab is not None and self._prev_is_tab != is_tab:
            aligned_mask, shift_x, shift_y = self._align_mode_switch_mask(mask, is_tab)
            margin = 64.0
            self.pos_x = max(margin, min(self.canvas_size - margin, self.pos_x + shift_x))
            self.pos_y = max(margin, min(self.canvas_size - margin, self.pos_y + shift_y))
            self._paste_mask_at(aligned_mask, self.pos_x, self.pos_y, allow_decay=False)
            self._record_portals_from_frame(bgr, is_tab, self._mode_scale.get(is_tab, 1.0), wall_mask=aligned_mask)
            self._prev_f32, _ = self._make_corr_f32(aligned_mask)
            self._prev_is_tab = is_tab
            self._maybe_auto_save()
            return (shift_x, shift_y)

        # 학습된 모드별 월드 축척이 있으면 일관 적용
        mode_sc = self._mode_scale.get(is_tab, 1.0)
        if abs(mode_sc - 1.0) >= 0.02:
            mask = self._scale_mask_centered(mask, mode_sc)

        # 고해상도(896x560)는 1/2 축소 후 블러해 FFT 위상 상관 속도를 4배 높입니다.
        curr_f32, corr_sc = self._make_corr_f32(mask)

        # 최초 프레임 시 기준 프레임만 설정
        if self._prev_f32 is None or self._prev_f32.shape != curr_f32.shape:
            self._prev_f32 = curr_f32
            self._prev_is_tab = is_tab
            self._paste_mask_at(mask, self.pos_x, self.pos_y)
            self._record_portals_from_frame(bgr, is_tab, mode_sc, wall_mask=mask)
            if not self.trail:
                self.trail.append((self.pos_x, self.pos_y))
            self._maybe_auto_save()
            return (0.0, 0.0)

        hann = self._get_hann(curr_f32.shape)
        (dx, dy), response = cv2.phaseCorrelate(self._prev_f32, curr_f32, hann)
        dx *= corr_sc
        dy *= corr_sc
        dist = math.hypot(dx, dy)

        # 원본 고해상도(896x560) 기준 최대 단일 프레임 이동 상한 180px
        if response < 0.15 or dist > 180.0:
            return (0.0, 0.0)
        if dist < 0.5:
            self._paste_mask_at(mask, self.pos_x, self.pos_y, clean_double_lines=(is_tab and response >= 0.25))
            self._record_portals_from_frame(bgr, is_tab, mode_sc, wall_mask=mask)
            self._prev_f32 = curr_f32
            self._maybe_auto_save()
            return (0.0, 0.0)

        # 1단계: 직전 프레임 대비 이동량 추정
        moved_dx = -float(dx)
        moved_dy = -float(dy)
        margin = 64.0
        est_x = max(margin, min(self.canvas_size - margin, self.pos_x + moved_dx))
        est_y = max(margin, min(self.canvas_size - margin, self.pos_y + moved_dy))

        # 2단계: 실제 누적 도화지(self.canvas)와 직접 정합해 누적 드리프트 0px 보정
        corr_dx, corr_dy, canvas_resp = self._align_to_canvas(
            mask, est_x, est_y, cur_corr_f32=curr_f32, corr_scale=corr_sc
        )
        new_x = max(margin, min(self.canvas_size - margin, est_x + corr_dx))
        new_y = max(margin, min(self.canvas_size - margin, est_y + corr_dy))
        actual_dx = new_x - self.pos_x
        actual_dy = new_y - self.pos_y
        self.pos_x = new_x
        self.pos_y = new_y

        # 3단계: 고신뢰 Tab 정합 시 이중 잔선 정리하며 단일 선 누적
        self._paste_mask_at(mask, self.pos_x, self.pos_y, clean_double_lines=(is_tab and canvas_resp >= 0.14))
        self._record_portals_from_frame(bgr, is_tab, mode_sc, wall_mask=mask)
        self.trail.append((self.pos_x, self.pos_y))
        if len(self.trail) > 2000:
            self.trail = self.trail[-2000:]
        self._prev_f32 = curr_f32
        self._maybe_auto_save()
        return (actual_dx, actual_dy)

    def render_stitched_map_bgr(self, size: int = 512, show_target: bool = True) -> Optional[np.ndarray]:
        """누적된 전체 지도(하늘색 벽 + 초록 발자취 + 빨강/노랑 현재 위치 + 선택적 예측 목적지 + 방위)를 렌더링합니다.

        주의: Jev API 입력용으로 호출할 때는 반드시 show_target=False를 전달해 이전 예측 마커가
        다음 방향 판단을 오염시키지 않도록 하세요.
        """
        ys, xs = np.where(self.canvas > 0)
        if len(xs) < 10:
            return None

        min_x = int(xs.min())
        max_x = int(xs.max())
        min_y = int(ys.min())
        max_y = int(ys.max())
        if self.trail:
            txs = [p[0] for p in self.trail]
            tys = [p[1] for p in self.trail]
            min_x = min(min_x, int(math.floor(min(txs))))
            max_x = max(max_x, int(math.ceil(max(txs))))
            min_y = min(min_y, int(math.floor(min(tys))))
            max_y = max(max_y, int(math.ceil(max(tys))))

        if self.portals:
            pxs = [p[0] for p in self.portals]
            pys = [p[1] for p in self.portals]
            min_x = min(min_x, int(math.floor(min(pxs))))
            max_x = max(max_x, int(math.ceil(max(pxs))))
            min_y = min(min_y, int(math.floor(min(pys))))
            max_y = max(max_y, int(math.ceil(max(pys))))

        target_pt = self.compute_predicted_target() if show_target else None
        if target_pt is not None:
            min_x = min(min_x, int(math.floor(target_pt[0])))
            max_x = max(max_x, int(math.ceil(target_pt[0])))
            min_y = min(min_y, int(math.floor(target_pt[1])))
            max_y = max(max_y, int(math.ceil(target_pt[1])))

        pad = 28
        span = max(64, max(max_x - min_x, max_y - min_y) + pad * 2)
        cx_box = (min_x + max_x) * 0.5
        cy_box = (min_y + max_y) * 0.5
        half = span * 0.5

        x0 = int(round(cx_box - half))
        y0 = int(round(cy_box - half))
        x1 = x0 + span
        y1 = y0 + span

        # 도화지 경계 밖 패딩을 포함한 정사각형 크롭
        square = np.zeros((span, span), dtype=np.uint8)
        sx0 = max(0, x0)
        sy0 = max(0, y0)
        sx1 = min(self.canvas_size, x1)
        sy1 = min(self.canvas_size, y1)
        if sx1 > sx0 and sy1 > sy0:
            square[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = self.canvas[sy0:sy1, sx0:sx1]

        out_size = max(128, int(size))
        # 확대 시 INTER_NEAREST로 1~2px 칼같은 선 유지, 축소 시 INTER_AREA로 깔끔하게 리샘플링
        interp = cv2.INTER_NEAREST if out_size > span else cv2.INTER_AREA
        scaled_mask = cv2.resize(square, (out_size, out_size), interpolation=interp)

        # 검은 배경 + 밝은 하늘색(#38BDF8 -> BGR 248, 189, 56) 누적 지도 벽 윤곽선
        img = np.zeros((out_size, out_size, 3), dtype=np.uint8)
        wall_alpha = np.clip(scaled_mask.astype(np.float32) / 140.0, 0.0, 1.0)
        img[:, :, 0] = np.clip(wall_alpha * 248.0, 0, 255).astype(np.uint8)
        img[:, :, 1] = np.clip(wall_alpha * 189.0, 0, 255).astype(np.uint8)
        img[:, :, 2] = np.clip(wall_alpha * 56.0, 0, 255).astype(np.uint8)

        scale_pt = float(out_size) / float(span)

        def _to_px(px: float, py: float) -> Tuple[int, int]:
            return (
                int(round((px - x0) * scale_pt)),
                int(round((py - y0) * scale_pt)),
            )

        # 지나온 발자취 (초록색 선 #22C55E -> BGR 94, 197, 34)
        if len(self.trail) >= 2:
            pts = np.array([_to_px(px, py) for px, py in self.trail], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [pts], isClosed=False, color=(94, 197, 34), thickness=2, lineType=cv2.LINE_AA)

        # 발견된 맵 입구(구역 문) 마커: 세련된 소형 주황색 문 아이콘(BGR 0, 145, 255) + 얇은 흰 테두리
        for px_w, py_w in self.portals:
            p_door = _to_px(px_w, py_w)
            half_w = max(3, int(round(out_size * 0.008)))
            half_h = max(4, int(round(out_size * 0.010)))
            pt1 = (p_door[0] - half_w, p_door[1] - half_h)
            pt2 = (p_door[0] + half_w, p_door[1] + half_h)
            cv2.rectangle(img, pt1, pt2, (0, 145, 255), -1)
            cv2.rectangle(img, pt1, pt2, (255, 255, 255), 1, lineType=cv2.LINE_AA)

        # 현재 캐릭터 위치 (빨강 외곽 + 노랑 중심 십자/원)
        p_cur = _to_px(self.pos_x, self.pos_y)

        # 예측 목적지 마커 (대시보드 미리보기 전용: 금빛 점선 화살표 + 이중 타깃 원 ◎ + TARGET 라벨)
        if target_pt is not None:
            p_tgt = _to_px(target_pt[0], target_pt[1])
            dx_l = float(p_tgt[0] - p_cur[0])
            dy_l = float(p_tgt[1] - p_cur[1])
            seg_len = math.hypot(dx_l, dy_l)
            if seg_len >= 12.0:
                steps = max(4, int(seg_len // 10.0))
                for s_i in range(0, steps, 2):
                    t0_s = float(s_i) / float(steps)
                    t1_s = min(1.0, float(s_i + 1) / float(steps))
                    q0 = (int(round(p_cur[0] + dx_l * t0_s)), int(round(p_cur[1] + dy_l * t0_s)))
                    q1 = (int(round(p_cur[0] + dx_l * t1_s)), int(round(p_cur[1] + dy_l * t1_s)))
                    cv2.line(img, q0, q1, (92, 176, 224), 2, lineType=cv2.LINE_AA)
            # 금빛 이중 타깃 원 + 십자
            cv2.circle(img, p_tgt, 12, (92, 176, 224), 2, lineType=cv2.LINE_AA)
            cv2.circle(img, p_tgt, 5, (70, 220, 255), 2, lineType=cv2.LINE_AA)
            cv2.line(img, (p_tgt[0] - 15, p_tgt[1]), (p_tgt[0] + 15, p_tgt[1]), (92, 176, 224), 1, lineType=cv2.LINE_AA)
            cv2.line(img, (p_tgt[0], p_tgt[1] - 15), (p_tgt[0], p_tgt[1] + 15), (92, 176, 224), 1, lineType=cv2.LINE_AA)
            lbl_x = max(6, min(out_size - 64, p_tgt[0] - 24))
            lbl_y = max(34, p_tgt[1] - 16)
            cv2.putText(img, "TARGET", (lbl_x, lbl_y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (92, 200, 255), 1, cv2.LINE_AA)

        cv2.circle(img, p_cur, 7, (40, 40, 245), -1, lineType=cv2.LINE_AA)
        cv2.circle(img, p_cur, 3, (40, 235, 255), -1, lineType=cv2.LINE_AA)
        cv2.line(img, (p_cur[0] - 11, p_cur[1]), (p_cur[0] + 11, p_cur[1]), (40, 235, 255), 1, lineType=cv2.LINE_AA)
        cv2.line(img, (p_cur[0], p_cur[1] - 11), (p_cur[0], p_cur[1] + 11), (40, 235, 255), 1, lineType=cv2.LINE_AA)

        # 4방위 표기 (N / E / S / W)
        font = cv2.FONT_HERSHEY_SIMPLEX
        col_txt = (210, 225, 240)
        cv2.putText(img, "N", (out_size // 2 - 7, 20), font, 0.6, col_txt, 2, cv2.LINE_AA)
        cv2.putText(img, "S", (out_size // 2 - 7, out_size - 10), font, 0.6, col_txt, 2, cv2.LINE_AA)
        cv2.putText(img, "W", (10, out_size // 2 + 6), font, 0.6, col_txt, 2, cv2.LINE_AA)
        cv2.putText(img, "E", (out_size - 24, out_size // 2 + 6), font, 0.6, col_txt, 2, cv2.LINE_AA)

        return img
