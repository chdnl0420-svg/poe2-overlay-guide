"""POE2 패시브 트리 화면 기반 비전 자동 정렬(Anchor-based Transform) 엔진.

절대 게임 메모리 읽기·DLL 인젝션 없이, 순수 화면 이미지(BGR numpy 배열)에서:
  1) 1차 기준점: 중앙 클래스 원형 테두리(세계 중심 (-1269.56, -737.44)) 검출 -> (scale, ox, oy) 역산
  2) 2차 기준점: 화면의 패시브 노드 원형 별자리를 5,422개 공식 좌표(all_passive_coords.json)와
     각도 해싱으로 매칭 -> 중앙 원이 화면 밖에 있어도 정확한 (scale, ox, oy) 역산
  3) 포토메트릭 노드 응답 맵(직접 밝기 정합) 검증 + 최소자승 미세 보정으로
     축소/확대/외곽 어느 화면에서도 밀도 편향 없이 1~2px 수준 정밀 잠금!
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# all_passive_coords.json 6개 클래스 시작 노드 육각형 중심 및 반지름(트리 좌표 단위)
# (레인저 50459가 rx=0, ry=0일 때 중앙 클래스 원형 중심은 (-1269.56, -737.44), 반지름 ≈ 1468)
HEX_CENTER_RX = -1269.56
HEX_CENTER_RY = -737.44
START_HEX_RADIUS_TREE = 1467.86


@dataclass
class VisionTransform:
    """트리 좌표 (rx, ry) -> 이미지 픽셀 (sx, sy) 변환: sx = origin_x + rx * px_per_tree."""

    origin_x: float
    origin_y: float
    px_per_tree: float
    confidence: float
    method: str  # "central_circle" | "constellation"
    inliers: int = 0
    mean_error_px: float = 0.0
    hit_ratio: float = 0.0
    circle_info: Optional[Tuple[float, float, float]] = None  # (cx, cy, r_px)

    def tree_to_img(self, rx: float, ry: float) -> Tuple[float, float]:
        return (
            self.origin_x + float(rx) * self.px_per_tree,
            self.origin_y + float(ry) * self.px_per_tree,
        )


def is_valid_central_circle_match(
    inliers: int,
    hit_ratio: float,
    is_clipped: bool = False,
) -> bool:
    """중앙 원형 후보의 노드 검증 통과 여부를 판정합니다 (가짜 원 / inliers<=1 원천 차단)."""
    min_inl = 6 if is_clipped else 4
    min_hr = 0.50 if is_clipped else 0.40
    return int(inliers) >= min_inl and float(hit_ratio) >= min_hr


def _load_main_tree(data_dir: Path) -> Tuple[np.ndarray, List[str], List[str], List[Tuple[int, int]]]:
    """all_passive_coords.json에서 메인 트리(전직 제외) 노드 좌표 배열과 엣지를 로드합니다."""
    p = data_dir / "all_passive_coords.json"
    raw = json.loads(p.read_text(encoding="utf-8-sig"))
    raw_nodes = raw.get("nodes", [])
    if isinstance(raw_nodes, dict):
        raw_nodes = list(raw_nodes.values())

    ids: List[str] = []
    kinds: List[str] = []
    coords: List[Tuple[float, float]] = []
    id_to_idx: Dict[str, int] = {}

    for n in raw_nodes:
        if not isinstance(n, dict):
            continue
        k = str(n.get("kind", "small"))
        if k == "ascendancy":
            continue
        nid = str(n["id"])
        idx = len(ids)
        id_to_idx[nid] = idx
        ids.append(nid)
        kinds.append(k)
        coords.append((float(n.get("rx", n.get("x", 0.0))), float(n.get("ry", n.get("y", 0.0)))))

    edges_idx: List[Tuple[int, int]] = []
    for e in raw.get("edges", []):
        if isinstance(e, (list, tuple)) and len(e) >= 2:
            a, b = str(e[0]), str(e[1])
        elif isinstance(e, dict) and "from" in e and "to" in e:
            a, b = str(e["from"]), str(e["to"])
        else:
            continue
        if a in id_to_idx and b in id_to_idx:
            edges_idx.append((id_to_idx[a], id_to_idx[b]))

    return np.asarray(coords, dtype=np.float64), ids, kinds, edges_idx


class PassiveVisionTracker:
    """중앙 원형 + 별자리 기하 매칭 + 포토메트릭 검증으로 패시브 트리 (ox, oy, scale)를 역산합니다."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.coords, self.node_ids, self.node_kinds, self.edges_idx = _load_main_tree(self.data_dir)
        self.id_to_idx: Dict[str, int] = {nid: i for i, nid in enumerate(self.node_ids)}

        self.feature_indices = np.array(
            [i for i, k in enumerate(self.node_kinds) if k in ("notable", "keystone", "jewel", "start")],
            dtype=np.int32,
        )
        self.angle_bins: Dict[int, List[Tuple[int, int, float]]] = {}
        self._build_constellation_index()

    def _build_constellation_index(self) -> None:
        """메인 트리 엣지 + 근접 노터블 쌍을 2도 단위 각도 버킷(NumPy 배열)에 인덱싱합니다."""
        raw_bins: Dict[int, List[Tuple[int, int, float]]] = {}
        seen: set[Tuple[int, int]] = set()
        for a, b in self.edges_idx:
            if a > b:
                a, b = b, a
            if (a, b) in seen:
                continue
            seen.add((a, b))
            dx = self.coords[b, 0] - self.coords[a, 0]
            dy = self.coords[b, 1] - self.coords[a, 1]
            dist = math.hypot(dx, dy)
            if 140.0 <= dist <= 900.0:
                ang_deg = math.degrees(math.atan2(dy, dx)) % 180.0
                b_idx = int(ang_deg // 2.0)
                raw_bins.setdefault(b_idx, []).append((a, b, dist))

        f_coords = self.coords[self.feature_indices]
        n_f = len(self.feature_indices)
        for ii in range(n_f):
            diffs = f_coords[ii + 1 :] - f_coords[ii]
            dists = np.hypot(diffs[:, 0], diffs[:, 1])
            mask = (dists >= 200.0) & (dists <= 1400.0)
            for rel_j in np.where(mask)[0]:
                jj = ii + 1 + int(rel_j)
                u = int(self.feature_indices[ii])
                v = int(self.feature_indices[jj])
                dx = self.coords[v, 0] - self.coords[u, 0]
                dy = self.coords[v, 1] - self.coords[u, 1]
                dist = float(dists[rel_j])
                ang_deg = math.degrees(math.atan2(dy, dx)) % 180.0
                b_idx = int(ang_deg // 2.0)
                raw_bins.setdefault(b_idx, []).append((u, v, dist))

        self.angle_bins = raw_bins
        self._f_coords = self.coords[self.feature_indices].astype(np.float32)
        self._coords_f32 = self.coords.astype(np.float32)
        # 5,422개 전체 노드를 트리 공간 2D 비트맵(1024x1024)에 1회 사전 래스터화 -> 역투영 초고속 채점!
        min_xy = np.min(self._coords_f32, axis=0) - 200.0
        max_xy = np.max(self._coords_f32, axis=0) + 200.0
        self._grid_min_x = float(min_xy[0])
        self._grid_min_y = float(min_xy[1])
        span = float(max(max_xy[0] - min_xy[0], max_xy[1] - min_xy[1]))
        self._grid_size = 1024
        self._grid_inv_cell = float(self._grid_size - 1) / max(1.0, span)
        tgrid = np.zeros((self._grid_size, self._grid_size), dtype=np.uint8)
        gx = np.clip(np.rint((self._coords_f32[:, 0] - self._grid_min_x) * self._grid_inv_cell).astype(np.int32), 0, self._grid_size - 1)
        gy = np.clip(np.rint((self._coords_f32[:, 1] - self._grid_min_y) * self._grid_inv_cell).astype(np.int32), 0, self._grid_size - 1)
        tgrid[gy, gx] = 1
        # 반경 2셀(~55 트리 단위) 팽창으로 검출 오차 흡수
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._tree_hit_grid = cv2.dilate(tgrid, k_dil)
        # 각도 버킷별 사전 패킹 NumPy 배열 (ux, uy, vx, vy, dist)
        self._bin_arrays: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for b_idx, items in raw_bins.items():
            u_idx = np.array([it[0] for it in items], dtype=np.int32)
            v_idx = np.array([it[1] for it in items], dtype=np.int32)
            d_arr = np.array([it[2] for it in items], dtype=np.float32)
            self._bin_arrays[b_idx] = (
                self._coords_f32[u_idx, 0],
                self._coords_f32[u_idx, 1],
                self._coords_f32[v_idx, 0],
                self._coords_f32[v_idx, 1],
                d_arr,
            )

        # 최대 줌아웃 전용 장거리 랜드마크 쌍(1400 ~ 4500 트리 단위, keystone/jewel/start + 대표 notable)
        zoomout_bins: Dict[int, List[Tuple[int, int, float]]] = {}
        major_idx = [
            i for i, k in enumerate(self.node_kinds) if k in ("keystone", "jewel", "start")
        ]
        notable_idx = [i for i, k in enumerate(self.node_kinds) if k == "notable"]
        step_n = max(1, len(notable_idx) // 90)
        lm_indices = np.array(major_idx + notable_idx[::step_n], dtype=np.int32)
        lm_coords = self.coords[lm_indices]
        n_lm = len(lm_indices)
        for ii in range(n_lm):
            diffs = lm_coords[ii + 1 :] - lm_coords[ii]
            dists = np.hypot(diffs[:, 0], diffs[:, 1])
            mask = (dists >= 1400.0) & (dists <= 4500.0)
            for rel_j in np.where(mask)[0]:
                jj = ii + 1 + int(rel_j)
                u = int(lm_indices[ii])
                v = int(lm_indices[jj])
                dx = self.coords[v, 0] - self.coords[u, 0]
                dy = self.coords[v, 1] - self.coords[u, 1]
                ang_deg = math.degrees(math.atan2(dy, dx)) % 180.0
                b_idx = int(ang_deg // 2.0)
                zoomout_bins.setdefault(b_idx, []).append((u, v, float(dists[rel_j])))

        self._zoomout_bin_arrays: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for b_idx, items in zoomout_bins.items():
            u_idx = np.array([it[0] for it in items], dtype=np.int32)
            v_idx = np.array([it[1] for it in items], dtype=np.int32)
            d_arr = np.array([it[2] for it in items], dtype=np.float32)
            self._zoomout_bin_arrays[b_idx] = (
                self._coords_f32[u_idx, 0],
                self._coords_f32[u_idx, 1],
                self._coords_f32[v_idx, 0],
                self._coords_f32[v_idx, 1],
                d_arr,
            )

    # ── 포토메트릭 노드 응답 맵 (로컬 하이패스 — 배경 일러스트 자동 제거!) ──
    @staticmethod
    def build_node_response_map(
        bgr: np.ndarray,
        exclude_circle: Optional[Tuple[float, float, float]] = None,
    ) -> np.ndarray:
        """로컬 배경 차감(Top-Hat/High-Pass)으로 대형 클래스 일러스트를 지우고 실제 패시브 노드만 추출합니다."""
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # 대형 블러로 국소 배경 밝기 추정 -> 밝은 숲 일러스트(넓은 영역)는 0으로 상쇄되고,
        # 어두운 배경 위 작은 패시브 노드 원형들만 강하게 남음!
        k_bg = max(31, int(h * 0.11) | 1)
        local_bg = cv2.GaussianBlur(gray, (k_bg, k_bg), 0)
        dark_env = (local_bg < 42.0).astype(np.float32)
        resp = np.clip((gray - local_bg) - 4.0, 0.0, 90.0) * dark_env

        # 상단 배너·하단 오브·우상단 검색창·좌하단 채팅창(가로 긴 채팅줄 포함) 마스킹
        resp[: int(h * 0.075), :] = 0.0
        resp[int(h * 0.89) :, :] = 0.0
        resp[int(h * 0.78) :, : int(w * 0.14)] = 0.0
        resp[int(h * 0.78) :, int(w * 0.86) :] = 0.0
        resp[: int(h * 0.14), int(w * 0.84) :] = 0.0
        resp[int(h * 0.58) :, : int(w * 0.26)] = 0.0
        resp[int(h * 0.70) :, : int(w * 0.45)] = 0.0
        if exclude_circle is not None:
            ecx, ecy, er = exclude_circle
            cv2.circle(resp, (int(round(ecx)), int(round(ecy))), int(round(er * 1.02)), 0.0, -1)

        k = max(5, int(h * 0.015) | 1)
        resp = cv2.GaussianBlur(resp, (k, k), 0)
        return resp

    def score_transform_photometric(
        self,
        origin_x: float,
        origin_y: float,
        px_per_tree: float,
        resp_map: np.ndarray,
        valid_env_mask: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, int]:
        """후보 변환 (ox, oy, s)에 대해 화면 내 공식 트리 노드들이 실제 밝은 노드에 몇 % 적중하는지 채점합니다."""
        h, w = resp_map.shape[:2]
        px = np.rint(origin_x + self.coords[:, 0] * px_per_tree).astype(np.int32)
        py = np.rint(origin_y + self.coords[:, 1] * px_per_tree).astype(np.int32)

        vm = (
            (px >= int(w * 0.03))
            & (px < int(w * 0.97))
            & (py >= int(h * 0.08))
            & (py < int(h * 0.88))
        )
        if valid_env_mask is not None:
            idx_v = np.where(vm)[0]
            if len(idx_v) == 0:
                return 0.0, 0.0, 0
            keep = valid_env_mask[py[idx_v], px[idx_v]] > 0
            idx_v = idx_v[keep]
            n_vis = len(idx_v)
            if n_vis < 5:
                return 0.0, 0.0, n_vis
            vals = resp_map[py[idx_v], px[idx_v]]
        else:
            n_vis = int(np.sum(vm))
            if n_vis < 5:
                return 0.0, 0.0, n_vis
            vals = resp_map[py[vm], px[vm]]

        hit_ratio = float(np.mean(vals >= 2.0))
        mean_val = float(np.mean(vals))
        score = hit_ratio * mean_val * min(1.0, n_vis / 12.0)
        return score, hit_ratio, n_vis

    # ── 1) 화면에서 패시브 노드 원형 검출 (HoughCircles + 로컬 어두운 배경 필터) ──
    def detect_node_circles(
        self,
        bgr: np.ndarray,
        exclude_circle: Optional[Tuple[float, float, float]] = None,
        resp_map: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """어두운 패시브 트리 배경에서 밝은 노드 원형 중심 (x, y, r) 목록을 검출합니다."""
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 1.2)
        k_bg = max(31, int(h * 0.11) | 1)
        local_bg = cv2.GaussianBlur(gray.astype(np.float32), (k_bg, k_bg), 0)

        min_r = max(4, int(h * 0.007))
        max_r = max(26, int(h * 0.044))
        min_dist = max(10, int(h * 0.020))

        circles = cv2.HoughCircles(
            blur,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=min_dist,
            param1=72,
            param2=23,
            minRadius=min_r,
            maxRadius=max_r,
        )
        # 극단적 축소 외곽 화면에서 노드가 작고 어두우면 완화된 민감도로 1회 재검출
        if circles is None or len(circles[0]) < 16:
            circles2 = cv2.HoughCircles(
                blur,
                cv2.HOUGH_GRADIENT,
                dp=1.2,
                minDist=max(8, int(h * 0.015)),
                param1=60,
                param2=18,
                minRadius=max(3, int(h * 0.005)),
                maxRadius=max_r,
            )
            if circles2 is not None and (circles is None or len(circles2[0]) > len(circles[0])):
                circles = circles2
        if circles is None:
            return np.zeros((0, 3), dtype=np.float64)

        pts = circles[0].astype(np.float64)
        valid: List[Tuple[float, float, float]] = []
        for x, y, r in pts:
            if y < h * 0.075 or y > h * 0.89:
                continue
            if y > h * 0.78 and (x < w * 0.14 or x > w * 0.86):
                continue
            if x > w * 0.84 and y < h * 0.14:
                continue
            if exclude_circle is not None:
                ecx, ecy, er = exclude_circle
                if math.hypot(x - ecx, y - ecy) < er * 1.05:
                    continue
            ix, iy = int(x), int(y)
            if 0 <= iy < h and 0 <= ix < w and local_bg[iy, ix] >= 44.0:
                continue
            ir = max(2, int(r * 0.7))
            patch = gray[max(0, iy - ir) : min(h, iy + ir + 1), max(0, ix - ir) : min(w, ix + ir + 1)]
            if patch.size == 0 or float(np.mean(patch)) < 24.0:
                continue
            valid.append((float(x), float(y), float(r)))

        if not valid:
            return np.zeros((0, 3), dtype=np.float64)
        return np.asarray(valid, dtype=np.float64)

    @staticmethod
    def detect_node_peaks(resp_map: np.ndarray, max_peaks: int = 45) -> np.ndarray:
        """포토메트릭 응답 맵의 국소 최댓값(NMS)으로 패시브 노드 중심을 ~1ms에 초고속 추출합니다."""
        dil = cv2.dilate(resp_map, np.ones((15, 15), np.uint8))
        ys, xs = np.where((resp_map == dil) & (resp_map >= 3.0))
        if len(xs) == 0:
            return np.zeros((0, 3), dtype=np.float64)
        vals = resp_map[ys, xs]
        order = np.argsort(-vals)[:max_peaks]
        return np.column_stack([xs[order], ys[order], vals[order]]).astype(np.float64)

    # ── 2) 1차 기준점: 중앙 클래스 원형(Class Emblem Circle) 검출 ───
    def detect_central_emblem_circle(self, bgr: np.ndarray) -> Optional[Tuple[float, float, float]]:
        """중앙 클래스 원형 일러스트 + 황금 원형 테두리의 (cx, cy, R_px)를 검출합니다."""
        h, w = bgr.shape[:2]
        scale_ds = min(1.0, 520.0 / max(1, h))
        sw, sh = max(64, int(round(w * scale_ds))), max(64, int(round(h * scale_ds)))
        small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        mask = (gray > 28).astype(np.uint8) * 255
        mask[: int(sh * 0.08), :] = 0
        mask[int(sh * 0.88) :, :] = 0
        mask[: int(sh * 0.15), int(sw * 0.84) :] = 0

        k_sz = max(9, int(sh * 0.045) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        best_blob = None
        best_area = 0
        min_blob_area = (sh * 0.14) ** 2 * 0.5

        for lab in range(1, num_labels):
            area = int(stats[lab, cv2.CC_STAT_AREA])
            bw = int(stats[lab, cv2.CC_STAT_WIDTH])
            bh = int(stats[lab, cv2.CC_STAT_HEIGHT])
            if area < min_blob_area or bw < sh * 0.12 or bh < sh * 0.12:
                continue
            if area > best_area:
                best_area = area
                best_blob = lab

        if best_blob is None:
            return None

        blob_mask = (labels == best_blob).astype(np.uint8) * 255
        contours, _ = cv2.findContours(blob_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None
        cnt = max(contours, key=cv2.contourArea)
        pts = cnt.reshape(-1, 2).astype(np.float64)

        margin = 6.0
        interior_arc = pts[
            (pts[:, 0] > margin)
            & (pts[:, 0] < sw - margin)
            & (pts[:, 1] > sh * 0.09)
            & (pts[:, 1] < sh * 0.87)
        ]
        if len(interior_arc) < 25:
            return None

        fit_pts = interior_arc
        cx_s = cy_s = r_s = 0.0
        for _ in range(3):
            if len(fit_pts) < 20:
                return None
            A = np.column_stack([2.0 * fit_pts[:, 0], 2.0 * fit_pts[:, 1], np.ones(len(fit_pts))])
            b = fit_pts[:, 0] ** 2 + fit_pts[:, 1] ** 2
            sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
            cx_s, cy_s, c_val = float(sol[0]), float(sol[1]), float(sol[2])
            r_sq = c_val + cx_s * cx_s + cy_s * cy_s
            if r_sq <= 0:
                return None
            r_s = math.sqrt(r_sq)
            dists = np.abs(np.hypot(fit_pts[:, 0] - cx_s, fit_pts[:, 1] - cy_s) - r_s)
            med = float(np.median(dists))
            keep = dists <= max(3.0, med * 2.2)
            if int(np.sum(keep)) < 20:
                break
            fit_pts = fit_pts[keep]

        final_err = float(np.median(np.abs(np.hypot(fit_pts[:, 0] - cx_s, fit_pts[:, 1] - cy_s) - r_s)))
        if r_s < sh * 0.09 or r_s > sh * 1.55 or final_err > max(9.0, r_s * 0.07):
            return None

        return cx_s / scale_ds, cy_s / scale_ds, r_s / scale_ds

    # ── 3) 후보 변환 정밀 검증 & 최소자승 미세 보정 ───────────────
    def _refine_transform_with_nodes(
        self,
        origin_x: float,
        origin_y: float,
        px_per_tree: float,
        det_pts: np.ndarray,
        img_w: int,
        img_h: int,
        tol_px: float,
    ) -> Tuple[float, float, float, int, float]:
        """검출된 노드 원형들과 공식 5,422노드 좌표를 매칭해 (ox, oy, s)를 서브픽셀 보정합니다."""
        if len(det_pts) < 4:
            return origin_x, origin_y, px_per_tree, 0, 999.0

        ox, oy, s = float(origin_x), float(origin_y), float(px_per_tree)
        inlier_count = 0
        mean_err = 999.0

        for step_tol in (tol_px, max(4.0, tol_px * 0.55)):
            proj_x = ox + self.coords[:, 0] * s
            proj_y = oy + self.coords[:, 1] * s
            vis_mask = (
                (proj_x >= -20)
                & (proj_x <= img_w + 20)
                & (proj_y >= -20)
                & (proj_y <= img_h + 20)
            )
            vis_idx = np.where(vis_mask)[0]
            if len(vis_idx) < 4:
                return ox, oy, s, 0, 999.0

            p_vis = np.column_stack([proj_x[vis_idx], proj_y[vis_idx]])
            det_xy = det_pts[:, :2]

            diff = det_xy[:, None, :] - p_vis[None, :, :]
            d2 = diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2
            best_j = np.argmin(d2, axis=1)
            best_d = np.sqrt(d2[np.arange(len(det_xy)), best_j])

            in_mask = best_d <= step_tol
            inlier_count = int(np.sum(in_mask))
            if inlier_count < 4:
                return ox, oy, s, inlier_count, float(np.mean(best_d)) if len(best_d) else 999.0

            matched_det = det_xy[in_mask]
            matched_tree = self.coords[vis_idx[best_j[in_mask]]]
            mean_err = float(np.mean(best_d[in_mask]))

            tx, ty = matched_tree[:, 0], matched_tree[:, 1]
            dx_m, dy_m = matched_det[:, 0], matched_det[:, 1]
            mx_t, my_t = float(np.mean(tx)), float(np.mean(ty))
            mx_d, my_d = float(np.mean(dx_m)), float(np.mean(dy_m))

            t_cx, t_cy = tx - mx_t, ty - my_t
            d_cx, d_cy = dx_m - mx_d, dy_m - my_d
            denom = float(np.sum(t_cx * t_cx + t_cy * t_cy))
            if denom > 1e-6:
                new_s = float(np.sum(t_cx * d_cx + t_cy * d_cy)) / denom
                if 0.02 <= new_s <= 1.5:
                    s = new_s
                    ox = mx_d - s * mx_t
                    oy = my_d - s * my_t

        return ox, oy, s, inlier_count, mean_err

    def _photometric_local_polish(
        self,
        origin_x: float,
        origin_y: float,
        px_per_tree: float,
        resp_map: np.ndarray,
    ) -> Tuple[float, float, float, float, float]:
        """포토메트릭 응답 맵을 최대화하는 초고속 좌표-스케일 축별 미세 보정 (~3ms)."""
        ox, oy, s = float(origin_x), float(origin_y), float(px_per_tree)
        best_sc, best_hr, _ = self.score_transform_photometric(ox, oy, s, resp_map)

        for step_xy, step_s in ((4.0, 0.015), (1.5, 0.005)):
            for _ in range(2):
                improved = False
                for dx, dy, ds in (
                    (-step_xy, 0.0, 0.0),
                    (step_xy, 0.0, 0.0),
                    (0.0, -step_xy, 0.0),
                    (0.0, step_xy, 0.0),
                    (0.0, 0.0, -step_s),
                    (0.0, 0.0, step_s),
                ):
                    cs = s * (1.0 + ds)
                    sc, hr, _ = self.score_transform_photometric(ox + dx, oy + dy, cs, resp_map)
                    if sc > best_sc:
                        best_sc, best_hr = sc, hr
                        ox, oy, s = ox + dx, oy + dy, cs
                        improved = True
                if not improved:
                    break
        return ox, oy, s, best_sc, best_hr

    # ── 4) 2차 기준점: 국소 별자리(Constellation) 매칭 ────────────
    def match_constellation(
        self,
        det_pts: np.ndarray,
        resp_map: np.ndarray,
        prior: Optional[VisionTransform] = None,
    ) -> Optional[VisionTransform]:
        """중앙 원이 안 보일 때 화면의 노드 원형 별자리를 5,422노드와 매칭 + 포토메트릭 검증합니다."""
        img_h, img_w = resp_map.shape[:2]
        if len(det_pts) < 6:
            return None

        # 0) 직전 잠금 위치가 있으면 먼저 빠른 국소 보정 시도
        if prior is not None:
            ox, oy, s, inl, err = self._refine_transform_with_nodes(
                prior.origin_x,
                prior.origin_y,
                prior.px_per_tree,
                det_pts,
                img_w,
                img_h,
                tol_px=max(14.0, img_h * 0.025),
            )
            sc, hr, _ = self.score_transform_photometric(ox, oy, s, resp_map)
            if inl >= 7 and hr >= 0.48 and err <= 5.5:
                return VisionTransform(
                    origin_x=ox,
                    origin_y=oy,
                    px_per_tree=s,
                    confidence=min(1.0, hr),
                    method="constellation",
                    inliers=inl,
                    mean_error_px=round(err, 2),
                    hit_ratio=round(hr, 3),
                )

        # 1) 전역 별자리 탐색: 근접(최대 줌아웃 12~100px) + 중거리 + 광폭(확대 화면) 다중 스케일 쌍 생성
        order = np.argsort(-det_pts[:, 2])
        top_pts = det_pts[order[: min(28, len(det_pts))]]

        close_pairs: List[Tuple[int, int, float, int]] = []
        med_pairs: List[Tuple[int, int, float, int]] = []
        wide_pairs: List[Tuple[int, int, float, int]] = []
        n_top = len(top_pts)
        close_min = max(12.0, img_h * 0.025)
        close_max = max(90.0, img_h * 0.22)
        for i in range(n_top):
            for j in range(i + 1, n_top):
                dx = top_pts[j, 0] - top_pts[i, 0]
                dy = top_pts[j, 1] - top_pts[i, 1]
                d = math.hypot(dx, dy)
                if close_min <= d <= close_max:
                    ang = math.degrees(math.atan2(dy, dx)) % 180.0
                    close_pairs.append((i, j, d, int(ang // 2.0)))
                elif close_max < d <= img_h * 0.34:
                    ang = math.degrees(math.atan2(dy, dx)) % 180.0
                    med_pairs.append((i, j, d, int(ang // 2.0)))
                elif img_h * 0.34 < d <= img_h * 0.65:
                    ang = math.degrees(math.atan2(dy, dx)) % 180.0
                    wide_pairs.append((i, j, d, int(ang // 2.0)))

        close_pairs.sort(key=lambda item: item[2])
        med_pairs.sort(key=lambda item: abs(item[2] - img_h * 0.16))
        wide_pairs.sort(key=lambda item: item[0] + item[1])
        pairs = close_pairs[:25] + med_pairs[:25] + wide_pairs[:20]

        min_s = np.float32(0.03 * (img_h / 1080.0))
        max_s = np.float32(1.60 * (img_h / 1080.0))

        # 상위 20개 검출 포인트를 트리 공간 비트맵(_tree_hit_grid)에 역투영해 40배 고속 채점!
        q_pts = top_pts[: min(20, len(top_pts)), :2].astype(np.float32)
        qx = q_pts[:, 0]  # (Q,)
        qy = q_pts[:, 1]  # (Q,)
        g_min_x = np.float32(self._grid_min_x)
        g_min_y = np.float32(self._grid_min_y)
        g_inv = np.float32(self._grid_inv_cell)
        g_sz = self._grid_size
        t_grid = self._tree_hit_grid

        def _search_hyps(pair_list: List[Tuple[int, int, float, int]], bin_map: Dict[int, Any]) -> List[Tuple[float, float, float, float]]:
            hyps: List[Tuple[float, float, float, float]] = []
            for i, j, d_scr, b_idx in pair_list:
                ax, ay = np.float32(top_pts[i, 0]), np.float32(top_pts[i, 1])
                bx, by = np.float32(top_pts[j, 0]), np.float32(top_pts[j, 1])
                ux_list, uy_list, vx_list, vy_list, dt_list = [], [], [], [], []
                for db in (-1, 0, 1):
                    arrs = bin_map.get((b_idx + db) % 90)
                    if arrs is not None:
                        ux_list.append(arrs[0])
                        uy_list.append(arrs[1])
                        vx_list.append(arrs[2])
                        vy_list.append(arrs[3])
                        dt_list.append(arrs[4])
                if not dt_list:
                    continue
                ux = np.concatenate(ux_list)
                uy = np.concatenate(uy_list)
                vx = np.concatenate(vx_list)
                vy = np.concatenate(vy_list)
                dt = np.concatenate(dt_list)

                s_arr = np.float32(d_scr) / dt
                valid_s = (s_arr >= min_s) & (s_arr <= max_s)
                if not np.any(valid_s):
                    continue
                ux, uy, vx, vy, s_arr = ux[valid_s], uy[valid_s], vx[valid_s], vy[valid_s], s_arr[valid_s]
                dot = (bx - ax) * (vx - ux) + (by - ay) * (vy - uy)
                ox_arr = np.where(dot >= 0, ax - ux * s_arr, ax - vx * s_arr)
                oy_arr = np.where(dot >= 0, ay - uy * s_arr, ay - vy * s_arr)

                inv_s = np.float32(1.0) / s_arr
                tx = (qx[None, :] - ox_arr[:, None]) * inv_s[:, None]
                ty = (qy[None, :] - oy_arr[:, None]) * inv_s[:, None]
                gx = ((tx - g_min_x) * g_inv).astype(np.int32)
                gy = ((ty - g_min_y) * g_inv).astype(np.int32)
                inb = (gx >= 0) & (gx < g_sz) & (gy >= 0) & (gy < g_sz)
                gx_c = np.clip(gx, 0, g_sz - 1)
                gy_c = np.clip(gy, 0, g_sz - 1)
                hits = (t_grid[gy_c, gx_c] & inb).sum(axis=1)
                best_local = int(np.argmax(hits))
                b_sc = float(hits[best_local])
                if b_sc >= 5.0 and (len(hyps) < 6 or b_sc > hyps[-1][0]):
                    hyps.append((b_sc, float(ox_arr[best_local]), float(oy_arr[best_local]), float(s_arr[best_local])))
                    hyps.sort(key=lambda x: -x[0])
                    if len(hyps) > 6:
                        hyps.pop()
            return hyps

        def _verify_hyps(hyps: List[Tuple[float, float, float, float]]) -> Optional[VisionTransform]:
            best_photo = 0.0
            best_tf: Optional[VisionTransform] = None
            for _, h_ox, h_oy, h_s in hyps:
                ox, oy, s, inl, err = self._refine_transform_with_nodes(
                    h_ox, h_oy, h_s, det_pts, img_w, img_h, tol_px=max(10.0, img_h * 0.018)
                )
                if inl < 7:
                    continue
                ox, oy, s, p_sc, hr = self._photometric_local_polish(ox, oy, s, resp_map)
                if hr >= 0.45 and p_sc > best_photo:
                    _, _, _, inl2, err2 = self._refine_transform_with_nodes(
                        ox, oy, s, det_pts, img_w, img_h, tol_px=max(8.0, img_h * 0.015)
                    )
                    if min(err, err2) > 6.5:
                        continue
                    best_photo = p_sc
                    best_tf = VisionTransform(
                        origin_x=ox,
                        origin_y=oy,
                        px_per_tree=s,
                        confidence=min(1.0, hr),
                        method="constellation",
                        inliers=max(inl, inl2),
                        mean_error_px=round(min(err, err2), 2),
                        hit_ratio=round(hr, 3),
                    )
            return best_tf

        top_hyps = _search_hyps(pairs, self._bin_arrays)
        best_tf = _verify_hyps(top_hyps) if top_hyps else None
        if best_tf is not None:
            return best_tf

        # 2) 최대 줌아웃 장거리 랜드마크 쌍(1400~4500) 추가 탐색!
        zoomout_pairs = (med_pairs[:20] + wide_pairs[:20] + close_pairs[:15])[:40]
        if zoomout_pairs and self._zoomout_bin_arrays:
            zo_hyps = _search_hyps(zoomout_pairs, self._zoomout_bin_arrays)
            if zo_hyps:
                return _verify_hyps(zo_hyps)
        return None

    # ── 5) 통합 추정기: 1차 중앙 원형 → 2차 별자리 매칭 (+ 최대 줌아웃 1152w 폴백) ──
    def estimate_transform(
        self,
        bgr: np.ndarray,
        prior: Optional[VisionTransform] = None,
    ) -> Optional[VisionTransform]:
        tf = self._estimate_at_max_width(bgr, max_w=768, prior=prior)
        if tf is not None:
            return tf
        # 최대 줌아웃에서 768w로 소노드가 뭉쳐 실패한 경우에만 1152w 해상도로 1회 재시도
        if bgr.shape[1] > 900:
            return self._estimate_at_max_width(bgr, max_w=1152, prior=prior)
        return None

    def _estimate_at_max_width(
        self,
        bgr: np.ndarray,
        max_w: int = 768,
        prior: Optional[VisionTransform] = None,
    ) -> Optional[VisionTransform]:
        orig_h, orig_w = bgr.shape[:2]
        ds = 1.0
        work = bgr
        if orig_w > max_w:
            ds = float(max_w) / float(orig_w)
            work = cv2.resize(bgr, (max_w, max(64, int(round(orig_h * ds)))), interpolation=cv2.INTER_AREA)
        h, w = work.shape[:2]
        inv_ds = 1.0 / ds

        def _rescale(tf: VisionTransform) -> VisionTransform:
            if ds == 1.0:
                return tf
            c_info = (
                (tf.circle_info[0] * inv_ds, tf.circle_info[1] * inv_ds, tf.circle_info[2] * inv_ds)
                if tf.circle_info is not None
                else None
            )
            return VisionTransform(
                origin_x=tf.origin_x * inv_ds,
                origin_y=tf.origin_y * inv_ds,
                px_per_tree=tf.px_per_tree * inv_ds,
                confidence=tf.confidence,
                method=tf.method,
                inliers=tf.inliers,
                mean_error_px=round(tf.mean_error_px * inv_ds, 2),
                hit_ratio=tf.hit_ratio,
                circle_info=c_info,
            )

        work_prior = None
        if prior is not None:
            work_prior = VisionTransform(
                origin_x=prior.origin_x * ds,
                origin_y=prior.origin_y * ds,
                px_per_tree=prior.px_per_tree * ds,
                confidence=prior.confidence,
                method=prior.method,
            )

        circle = self.detect_central_emblem_circle(work)
        resp_map = self.build_node_response_map(work, exclude_circle=circle)
        peak_pts = self.detect_node_peaks(resp_map, max_peaks=45)

        # 1차 기준점: 중앙 클래스 원형 검출 -> 반지름 비율 스윕 + 실제 주변 노드 엄격 검증 (가짜 원 통과 원천 차단!)
        if circle is not None:
            cx, cy, r_px = circle
            is_clipped = (cx - r_px < 0.0) or (cy - r_px < 0.0) or (cx + r_px > w) or (cy + r_px > h)
            best_sc = 0.0
            best_cand: Optional[Tuple[float, float, float, float]] = None

            for rg in np.linspace(0.45, 0.96, 25):
                s_init = (r_px / float(rg)) / START_HEX_RADIUS_TREE
                ox_init = cx - HEX_CENTER_RX * s_init
                oy_init = cy - HEX_CENTER_RY * s_init
                sc, hr, _ = self.score_transform_photometric(ox_init, oy_init, s_init, resp_map)
                if sc > best_sc:
                    best_sc = sc
                    best_cand = (ox_init, oy_init, s_init, hr)

            if best_cand is not None and best_cand[3] >= 0.25:
                ox, oy, s, p_sc, hr = self._photometric_local_polish(
                    best_cand[0], best_cand[1], best_cand[2], resp_map
                )
                ox2, oy2, s2, inl, err = self._refine_transform_with_nodes(
                    ox, oy, s, peak_pts, w, h, tol_px=max(10.0, h * 0.022)
                )
                sc2, hr2, _ = self.score_transform_photometric(ox2, oy2, s2, resp_map)
                if inl >= 4 and sc2 >= p_sc * 0.85:
                    ox, oy, s, hr = ox2, oy2, s2, hr2
                if is_valid_central_circle_match(inl, hr, is_clipped=is_clipped) and err <= 6.5:
                    return _rescale(
                        VisionTransform(
                            origin_x=ox,
                            origin_y=oy,
                            px_per_tree=s,
                            confidence=min(1.0, hr),
                            method="central_circle",
                            inliers=inl,
                            mean_error_px=round(err, 2),
                            hit_ratio=round(hr, 3),
                            circle_info=circle,
                        )
                    )

        # 2차 기준점: 중앙 원이 화면 밖·잘림·검증 미달이면 1ms 피크 기반 별자리 매칭 수행!
        const_tf = self.match_constellation(peak_pts, resp_map, prior=work_prior)
        if const_tf is not None:
            const_tf.circle_info = circle
            return _rescale(const_tf)

        # 보조 폴백: 피크 매칭 실패 시 HoughCircles 기반 별자리 매칭 1회 추가 시도
        det_pts = self.detect_node_circles(work, exclude_circle=circle, resp_map=resp_map)
        const_tf2 = self.match_constellation(det_pts, resp_map, prior=work_prior)
        if const_tf2 is not None:
            const_tf2.circle_info = circle
            return _rescale(const_tf2)

        # 무검증(inliers=0) 가짜 원 폴백 완전 제거 -> 확실히 검증되지 않으면 None 반환!
        return None
