"""Safe Atlas Map Device full-loop automation (node -> map -> hunt -> return -> cleanup -> repeat)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
import json
import math
import os
from pathlib import Path
import sys
from threading import Lock
import time
from typing import Any, Dict, Optional, Tuple

DEFAULT_EQUIPPED_DANGER_ZONE: Tuple[float, float, float, float] = (0.678, 0.125, 0.992, 0.545)


def load_atlas_ui_anchors(anchors_path: Optional[Path | str] = None) -> Dict[str, Any]:
    """Load calibrated normalized UI anchors from data/atlas_trade_ui_anchors.json safely."""
    candidates: list[Path] = []
    if anchors_path is not None:
        candidates.append(Path(anchors_path))
    if hasattr(sys, "_MEIPASS"):
        candidates.append(Path(sys._MEIPASS) / "data" / "atlas_trade_ui_anchors.json")
    candidates.append(Path(__file__).resolve().parent.parent / "data" / "atlas_trade_ui_anchors.json")
    for p in candidates:
        try:
            if p.is_file() and p.stat().st_size <= 262144:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except Exception:
            continue
    return {
        "atlas_ui": {
            "inventory_panel": {
                "equipped_danger_zone_norm": list(DEFAULT_EQUIPPED_DANGER_ZONE),
            }
        }
    }


def is_point_in_equipped_danger_zone(
    norm_x: float,
    norm_y: float,
    anchors: Optional[Dict[str, Any]] = None,
) -> bool:
    """Hard check: return True if normalized (x, y) falls inside equipped gear danger zone."""
    bounds = DEFAULT_EQUIPPED_DANGER_ZONE
    if isinstance(anchors, dict):
        raw = (
            anchors.get("atlas_ui", {})
            .get("inventory_panel", {})
            .get("equipped_danger_zone_norm")
        )
        if isinstance(raw, (list, tuple)) and len(raw) == 4:
            bounds = (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
    x0, y0, x1, y1 = bounds
    return x0 <= float(norm_x) <= x1 and y0 <= float(norm_y) <= y1


def validate_click_point_safety(
    norm_x: float,
    norm_y: float,
    anchors: Optional[Dict[str, Any]] = None,
    *,
    destroy_confirm_open: bool = False,
) -> Tuple[bool, str]:
    """Final pre-dispatch click safety gate: blocks equipped zone, out-of-bounds, and destroy dialog."""
    if destroy_confirm_open:
        return False, "destroy_confirm_open"
    if not (0.02 <= float(norm_x) <= 0.98 and 0.02 <= float(norm_y) <= 0.98):
        return False, "click_out_of_bounds"
    if is_point_in_equipped_danger_zone(norm_x, norm_y, anchors):
        return False, "equipped_danger_zone_blocked"
    return True, "ok"


def _to_client_y(y_win: float) -> float:
    """Convert window-normalized Y (1398px with ~29px titlebar) to client-normalized Y (1351px)."""
    return max(0.0, min(1.0, (float(y_win) * 1398.0 - 29.0) / 1351.0))


def _check_top_chrome_band(
    bgr: Any,
    h: int,
    w: int,
    *,
    tb_y: Tuple[float, float],
    cx_y: Tuple[float, float],
    et_y: Tuple[float, float],
) -> Tuple[bool, float]:
    tb = bgr[int(round(tb_y[0] * h)) : int(round(tb_y[1] * h)), int(round(0.43 * w)) : int(round(0.57 * w))]
    if tb.size == 0:
        return False, 0.0
    tb_b = float(tb[:, :, 0].mean())
    tb_g = float(tb[:, :, 1].mean())
    tb_r = float(tb[:, :, 2].mean())
    tb_std = float(tb.std())
    top_banner_ok = tb_r >= 90.0 and tb_g >= 75.0 and (tb_r - tb_b) >= 20.0 and tb_std >= 25.0
    if not top_banner_ok:
        return False, 0.0
    cx = bgr[int(round(cx_y[0] * h)) : int(round(cx_y[1] * h)), int(round(0.618 * w)) : int(round(0.635 * w))]
    et = bgr[int(round(et_y[0] * h)) : int(round(et_y[1] * h)), int(round(0.36 * w)) : int(round(0.64 * w))]
    close_x_ok = cx.size > 0 and float(cx[:, :, 2].max()) >= 140.0 and float(cx.std()) >= 18.0
    tabs_ok = et.size > 0 and float(et[:, :, 2].max()) >= 130.0 and float(et.std()) >= 15.0
    return (close_x_ok or tabs_ok), tb_r


def _detect_atlas_top_chrome_mode(bgr: Any, h: int, w: int) -> Optional[str]:
    """Detect fixed top '세계' banner + close X / endgame tabs in either window or client frame coordinates."""
    win_ok, win_r = _check_top_chrome_band(
        bgr, h, w, tb_y=(0.038, 0.068), cx_y=(0.042, 0.068), et_y=(0.075, 0.105)
    )
    cli_ok, cli_r = _check_top_chrome_band(
        bgr, h, w, tb_y=(0.012, 0.044), cx_y=(0.015, 0.038), et_y=(0.050, 0.082)
    )
    if cli_ok and not win_ok:
        return "client"
    if win_ok and not cli_ok:
        return "window"
    if cli_ok and win_ok:
        return "client" if cli_r >= win_r else "window"
    return None


def _detect_atlas_top_chrome(bgr: Any, h: int, w: int) -> bool:
    """Detect fixed top '세계' banner + close X / endgame tab bar independent of map panning."""
    return _detect_atlas_top_chrome_mode(bgr, h, w) is not None


def _connected_components_centroids(mask: Any, min_area: int, max_area: int) -> list[Tuple[float, float, int]]:
    """Find connected component centroids (x, y, area) in a binary uint8 mask using cv2 or numpy fallback."""
    try:
        import cv2  # type: ignore

        num, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        out: list[Tuple[float, float, int]] = []
        for idx in range(1, int(num)):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if min_area <= area <= max_area:
                out.append((float(centroids[idx][0]), float(centroids[idx][1]), area))
        return out
    except Exception:
        import numpy as np

        ys, xs = np.where(mask > 0)
        if xs.size < min_area:
            return []
        return [(float(xs.mean()), float(ys.mean()), int(xs.size))]


def _detect_dynamic_map_device(bgr: Any, h: int, w: int) -> Optional[Tuple[float, float]]:
    """Dynamically locate the Map Device emblem + nameplate in hideout world ROI."""
    import numpy as np

    x0, x1 = int(round(0.12 * w)), int(round(0.82 * w))
    y0, y1 = int(round(0.08 * h)), int(round(0.76 * h))
    roi = bgr[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    mask = ((r >= 205) & (g >= 185) & (b >= 120) & ((r - b) >= 10)).astype(np.uint8)
    try:
        import cv2  # type: ignore

        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    except Exception:
        pass
    comps = _connected_components_centroids(mask, min_area=12, max_area=2500)
    if not comps:
        return None
    best_pt: Optional[Tuple[float, float]] = None
    best_score = -1.0
    for cx_local, cy_local, area in comps:
        nx = (cx_local + x0) / float(w)
        ny = (cy_local + y0) / float(h)
        # Skip top-right minimap area if overlapping
        if nx >= 0.78 and ny <= 0.34:
            continue
        # Skip center character body / wings cosmetic glow mask
        if 0.44 <= nx <= 0.57 and 0.34 <= ny <= 0.64:
            continue
        # Target slightly below glowing emblem (nameplate / pedestal center)
        ty = min(0.76, ny + 0.028)
        # Prefer larger glowing emblem near central world area
        dist_center = ((nx - 0.45) ** 2 + (ny - 0.42) ** 2) ** 0.5
        score = float(area) - dist_center * 40.0
        if score > best_score:
            best_score = score
            best_pt = (round(nx, 4), round(ty, 4))
    return best_pt


def _detect_portal_point(bgr: Any, h: int, w: int) -> Optional[Tuple[float, float]]:
    """Detect a bright glowing cyan/blue/purple map portal in hideout world ROI."""
    import numpy as np

    x0, x1 = int(round(0.14 * w)), int(round(0.82 * w))
    y0, y1 = int(round(0.08 * h)), int(round(0.70 * h))
    roi = bgr[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    mask = ((b >= 155) & (g >= 120) & ((b - r) >= 30)).astype(np.uint8)
    try:
        import cv2  # type: ignore

        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    except Exception:
        pass
    comps = _connected_components_centroids(mask, min_area=250, max_area=40000)
    if not comps:
        return None
    comps.sort(key=lambda item: item[2], reverse=True)
    cx_local, cy_local, _area = comps[0]
    return (round((cx_local + x0) / float(w), 4), round((cy_local + y0) / float(h), 4))


def _detect_inventory_panel_header(bgr: Any, h: int, w: int, *, client_y: bool = False) -> bool:
    """Detect the '소지품창' top header banner and close X on the right side of the screen."""
    hy0, hy1 = (0.068, 0.100)
    xy0, xy1 = (0.070, 0.098)
    if client_y:
        hy0, hy1 = _to_client_y(hy0), _to_client_y(hy1)
        xy0, xy1 = _to_client_y(xy0), _to_client_y(xy1)
    hdr = bgr[
        max(0, int(round(hy0 * h))) : min(h, int(round(hy1 * h))),
        max(0, int(round(0.77 * w))) : min(w, int(round(0.90 * w))),
    ]
    if hdr.size == 0:
        return False
    hb = float(hdr[:, :, 0].mean())
    hg = float(hdr[:, :, 1].mean())
    hr = float(hdr[:, :, 2].mean())
    h_std = float(hdr.std())
    hdr_ok = hr >= 90.0 and hg >= 75.0 and (hr - hb) >= 20.0 and h_std >= 25.0
    if not hdr_ok:
        return False
    cx = bgr[
        max(0, int(round(xy0 * h))) : min(h, int(round(xy1 * h))),
        max(0, int(round(0.972 * w))) : min(w, int(round(0.990 * w))),
    ]
    return cx.size > 0 and float(cx[:, :, 2].max()) >= 140.0 and float(cx.std()) >= 18.0


def scan_inventory_slots_summary(
    frame: Any,
    anchors: Optional[Dict[str, Any]] = None,
    *,
    client_y: bool = False,
) -> Dict[str, Any]:
    """Scan 12x5 inventory grid and return inventory_open, empty_count, and safe_loot_points (equipped zone excluded)."""
    if frame is None or not hasattr(frame, "shape") or len(frame.shape) != 3:
        return {"inventory_open": False, "empty_count": 60, "occupied_count": 0, "safe_loot_points": ()}
    bgr = frame[:, :, :3] if frame.shape[2] == 4 else frame
    if bgr.shape[2] != 3:
        return {"inventory_open": False, "empty_count": 60, "occupied_count": 0, "safe_loot_points": ()}
    h, w = int(bgr.shape[0]), int(bgr.shape[1])
    anc = anchors if isinstance(anchors, dict) else load_atlas_ui_anchors()
    if not _detect_inventory_panel_header(bgr, h, w, client_y=client_y):
        return {"inventory_open": False, "empty_count": 60, "occupied_count": 0, "safe_loot_points": ()}
    inv_cfg = (anc.get("atlas_ui", {}) if isinstance(anc, dict) else {}).get("inventory_panel", {})
    bounds = inv_cfg.get("inventory_12x5_grid_bounds_norm")
    if not (isinstance(bounds, (list, tuple)) and len(bounds) == 4):
        bounds = (0.684, 0.561, 0.987, 0.793)
    gx0, gy0, gx1, gy1 = [float(v) for v in bounds]
    if client_y:
        gy0, gy1 = _to_client_y(gy0), _to_client_y(gy1)
    cw = (gx1 - gx0) / 12.0
    ch = (gy1 - gy0) / 5.0
    empty_count = 0
    occupied: list[Tuple[float, float]] = []
    for row in range(5):
        for col in range(12):
            cx0 = gx0 + (col + 0.18) * cw
            cy0 = gy0 + (row + 0.18) * ch
            cx1 = gx0 + (col + 0.82) * cw
            cy1 = gy0 + (row + 0.82) * ch
            cell = bgr[
                max(0, int(round(cy0 * h))) : min(h, int(round(cy1 * h))),
                max(0, int(round(cx0 * w))) : min(w, int(round(cx1 * w))),
            ]
            if cell.size == 0:
                continue
            m = float(cell.mean())
            s = float(cell.std())
            if m < 15.0 and s < 8.0:
                empty_count += 1
            elif m >= 22.0 and s >= 18.0:
                cx = round(gx0 + (col + 0.5) * cw, 4)
                cy = round(gy0 + (row + 0.5) * ch, 4)
                if not is_point_in_equipped_danger_zone(cx, cy, anc) and not (0.678 <= cx <= 0.992 and 0.105 <= cy <= 0.555):
                    occupied.append((cx, cy))
    inv_open = (empty_count + len(occupied)) >= 20
    if not inv_open:
        return {"inventory_open": False, "empty_count": 60, "occupied_count": 0, "safe_loot_points": ()}
    return {
        "inventory_open": True,
        "empty_count": int(empty_count),
        "occupied_count": int(len(occupied)),
        "safe_loot_points": tuple(occupied),
    }


def _scan_inventory_waystone_candidates(
    bgr: Any,
    h: int,
    w: int,
    anc: Dict[str, Any],
    *,
    client_y: bool = False,
) -> Tuple[bool, list["WaystoneCandidate"]]:
    """Check if 12x5 inventory panel is open (verified by '소지품창' header) and collect safe slot candidates."""
    if not _detect_inventory_panel_header(bgr, h, w, client_y=client_y):
        return False, []
    inv_cfg = (anc.get("atlas_ui", {}) if isinstance(anc, dict) else {}).get("inventory_panel", {})
    bounds = inv_cfg.get("inventory_12x5_grid_bounds_norm")
    if not (isinstance(bounds, (list, tuple)) and len(bounds) == 4):
        bounds = (0.684, 0.561, 0.987, 0.793)
    gx0, gy0, gx1, gy1 = [float(v) for v in bounds]
    if client_y:
        gy0, gy1 = _to_client_y(gy0), _to_client_y(gy1)
    cw = (gx1 - gx0) / 12.0
    ch = (gy1 - gy0) / 5.0
    empty_count = 0
    occupied: list[Tuple[float, float]] = []
    for row in range(5):
        for col in range(12):
            cx0 = gx0 + (col + 0.18) * cw
            cy0 = gy0 + (row + 0.18) * ch
            cx1 = gx0 + (col + 0.82) * cw
            cy1 = gy0 + (row + 0.82) * ch
            cell = bgr[
                max(0, int(round(cy0 * h))) : min(h, int(round(cy1 * h))),
                max(0, int(round(cx0 * w))) : min(w, int(round(cx1 * w))),
            ]
            if cell.size == 0:
                continue
            m = float(cell.mean())
            s = float(cell.std())
            if m < 15.0 and s < 8.0:
                empty_count += 1
            elif m >= 22.0 and s >= 18.0:
                cx = round(gx0 + (col + 0.5) * cw, 4)
                cy = round(gy0 + (row + 0.5) * ch, 4)
                # Hard guard: never inside equipped danger zone (both window and client safety margins)
                if not is_point_in_equipped_danger_zone(cx, cy, anc) and not (0.678 <= cx <= 0.992 and 0.105 <= cy <= 0.555):
                    occupied.append((cx, cy))
    inventory_open = (empty_count + len(occupied)) >= 20
    if not inventory_open:
        return False, []
    cands = [
        WaystoneCandidate(
            source="inventory",
            x=cx,
            y=cy,
            item_text="경로석 웨이스트스톤",
            item_type="Waystone",
            in_equipped_region=False,
            tier=1,
        )
        for cx, cy in occupied
    ]
    return True, cands


def _scan_dynamic_blue_nodes(
    bgr: Any,
    h: int,
    w: int,
    anc: Dict[str, Any],
    *,
    inventory_open: bool,
    node_panel_open: bool,
    client_y: bool = False,
) -> list["AtlasNodeCandidate"]:
    """Scan the Atlas viewport for glowing cyan/blue reachable incomplete nodes."""
    import numpy as np

    x_max_norm = 0.67 if inventory_open else 0.90
    x0, x1 = int(round(0.08 * w)), int(round(x_max_norm * w))
    y0, y1 = int(round(0.10 * h)), int(round(0.86 * h))
    roi = bgr[y0:y1, x0:x1]
    if roi.size == 0:
        return []
    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    # Strict glowing blue pin filter: exclude white/pale snow terrain (r > 140 or b - r < 48)
    mask = ((b >= 155) & (g >= 110) & (r <= 140) & ((b - r) >= 48)).astype(np.uint8)
    try:
        import cv2  # type: ignore

        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    except Exception:
        pass
    comps = _connected_components_centroids(mask, min_area=14, max_area=2500)
    panel_bounds = (anc.get("atlas_ui", {}) if isinstance(anc, dict) else {}).get("selected_node_panel_bounds_norm")
    if not (isinstance(panel_bounds, (list, tuple)) and len(panel_bounds) == 4):
        panel_bounds = (0.320, 0.352, 0.545, 0.735)
    px0, py0, px1, py1 = [float(v) for v in panel_bounds]
    if client_y:
        py0, py1 = _to_client_y(py0), _to_client_y(py1)

    scored_pts: list[Tuple[float, float, float]] = []
    for cx_local, cy_local, _area in comps:
        gx = int(round(cx_local + x0))
        gy = int(round(cy_local + y0))
        nx = round(gx / float(w), 4)
        ny = round(gy / float(h), 4)
        if is_point_in_equipped_danger_zone(nx, ny, anc) or (0.678 <= nx <= 0.992 and 0.105 <= ny <= 0.555):
            continue
        if node_panel_open and (px0 <= nx <= px1 and py0 <= ny <= py1):
            continue
        patch = bgr[max(0, gy - 4) : min(h, gy + 5), max(0, gx - 4) : min(w, gx + 5)]
        if patch.size == 0:
            continue
        # Measure blue saturation (b - r) on the glowing core pixels of this cluster
        pb = patch[:, :, 0].astype(np.float32)
        pr = patch[:, :, 2].astype(np.float32)
        p_diff = pb - pr
        sat = float(np.percentile(p_diff, 85))
        r_med = float(np.percentile(pr, 50))
        if sat < 48.0 or r_med > 140.0:
            continue
        if any(((nx - ox) ** 2 + (ny - oy) ** 2) ** 0.5 < 0.025 for ox, oy, _ in scored_pts):
            continue
        scored_pts.append((nx, ny, sat))

    # Rank filtered true blue pins: prefer center-nearby reachable pins over far corners
    scored_pts.sort(
        key=lambda p: p[2] - (((p[0] - 0.50) ** 2 + (p[1] - 0.45) ** 2) ** 0.5) * 140.0,
        reverse=True,
    )
    return [
        AtlasNodeCandidate(
            node_id=f"node_{int(round(nx * 100)):02d}_{int(round(ny * 100)):02d}",
            x=nx,
            y=ny,
            reachable=True,
            completed=False,
        )
        for nx, ny, _sat in scored_pts
    ]


def _evaluate_node_panel_at_offset(
    bgr: Any,
    h: int,
    w: int,
    *,
    ax0: float,
    ay0: float,
    ax1: float,
    ay1: float,
    acx: float,
    acy: float,
    wx0: float,
    wy0: float,
    wx1: float,
    wy1: float,
    dy: float,
    require_card_backdrop: bool,
) -> Optional[Dict[str, Any]]:
    a_y0, a_y1, a_cy = ay0 + dy, ay1 + dy, acy + dy
    w_y0, w_y1 = wy0 + dy, wy1 + dy
    if a_y0 < 0.15 or a_y1 > 0.92 or w_y0 < 0.15 or w_y1 > 0.88:
        return None

    apatch = bgr[
        max(0, int(round(a_y0 * h))) : min(h, int(round(a_y1 * h))),
        max(0, int(round(ax0 * w))) : min(w, int(round(ax1 * w))),
    ]
    if apatch.size == 0:
        return None
    r_m = float(apatch[:, :, 2].mean())
    g_m = float(apatch[:, :, 1].mean())
    b_m = float(apatch[:, :, 0].mean())
    a_std = float(apatch.std())
    a_max = float(apatch[:, :, 2].max())

    act_enabled = False
    act_visible = False
    warm_gold_bright = (r_m >= 100.0 and g_m >= 75.0 and r_m > b_m + 18.0)
    ap_b = apatch[:, :, 0].astype("float32")
    ap_g = apatch[:, :, 1].astype("float32")
    ap_r = apatch[:, :, 2].astype("float32")
    gold_ratio = float(((ap_r >= 70.0) & (ap_g >= 55.0) & ((ap_r - ap_b) >= 18.0)).mean())
    bright_mask = ap_r >= 90.0
    bright_rb = float((ap_r[bright_mask] - ap_b[bright_mask]).mean()) if bool(bright_mask.any()) else 0.0
    dark_gold_enabled = (
        a_std >= 18.0
        and a_max >= 140.0
        and (r_m - b_m) >= 8.0
        and gold_ratio >= 0.05
        and bright_rb >= 14.0
    )
    if warm_gold_bright or dark_gold_enabled:
        act_enabled = True
        act_visible = True
    elif a_std >= 18.0 and a_max >= 120.0 and (r_m >= b_m - 12.0):
        act_visible = True
        act_enabled = False
    if not act_visible:
        return None

    # Primary (top-left) slot inside 2x2 grid, inner 60%
    psx0, psy0 = wx0, w_y0
    psx1, psy1 = wx0 + (wx1 - wx0) * 0.5, w_y0 + (w_y1 - w_y0) * 0.5
    ix0, iy0 = psx0 + 0.2 * (psx1 - psx0), psy0 + 0.2 * (psy1 - psy0)
    ix1, iy1 = psx1 - 0.2 * (psx1 - psx0), psy1 - 0.2 * (psy1 - psy0)
    ws_inner = bgr[
        max(0, int(round(iy0 * h))) : min(h, int(round(iy1 * h))),
        max(0, int(round(ix0 * w))) : min(w, int(round(ix1 * w))),
    ]
    if ws_inner.size == 0:
        return None
    wb = float(ws_inner[:, :, 0].mean())
    wr = float(ws_inner[:, :, 2].mean())
    w_mean = float(ws_inner.mean())
    w_std = float(ws_inner.std())
    w_max = float(ws_inner.max())
    slot_is_empty_dark = wb < 22.0 and wr < 22.0 and abs(wb - wr) < 10.0 and w_std < 15.0
    slot_has_item = w_mean >= 35.0 and w_std >= 25.0 and w_max >= 140.0
    if not (slot_is_empty_dark or slot_has_item):
        return None

    # For shifted offsets (dy != 0), verify dark neutral card wings left/right of 2x2 slot
    # so bright open Atlas terrain is never misclassified as a floating node panel.
    card_bonus = 0.0
    left_wing = bgr[
        max(0, int(round(w_y0 * h))) : min(h, int(round(w_y1 * h))),
        max(0, int(round(0.335 * w))) : min(w, int(round(0.388 * w))),
    ]
    right_wing = bgr[
        max(0, int(round(w_y0 * h))) : min(h, int(round(w_y1 * h))),
        max(0, int(round(0.478 * w))) : min(w, int(round(0.528 * w))),
    ]
    if left_wing.size > 0 and right_wing.size > 0:
        l_dark = float((left_wing.max(axis=2) < 42).mean())
        r_dark = float((right_wing.max(axis=2) < 42).mean())
        l_ocean = float(left_wing[:, :, 0].mean() - left_wing[:, :, 2].mean())
        r_ocean = float(right_wing[:, :, 0].mean() - right_wing[:, :, 2].mean())
        wings_ok = (l_dark >= 0.45 and r_dark >= 0.45 and l_ocean < 14.0 and r_ocean < 14.0)
        if require_card_backdrop and not wings_ok:
            return None
        if wings_ok:
            card_bonus = 20.0 + 10.0 * (l_dark + r_dark)
    elif require_card_backdrop:
        return None

    score = card_bonus + (35.0 if act_enabled else 20.0) + min(a_std, 40.0) * 0.5
    if slot_is_empty_dark:
        score += max(0.0, 22.0 - w_mean)
    elif slot_has_item:
        score += 18.0
    return {
        "dy": dy,
        "score": score,
        "activate_enabled": act_enabled,
        "activate_pt": (round(acx, 4), round(a_cy, 4)) if act_enabled else None,
        "waystone_inserted": slot_has_item,
    }


def build_atlas_observation_from_frame(
    frame: Any,
    *,
    zone_kind: str,
    goal_text: str = "",
    anchors: Optional[Dict[str, Any]] = None,
    foreground_ok: bool = True,
    esc_pressed: bool = False,
    now: Optional[float] = None,
    hunt_elapsed_sec: float = 0.0,
    no_enemy_no_frontier_sec: float = 0.0,
    cleanup_steps_done: bool = False,
) -> "AtlasObservation":
    """Derive AtlasObservation from a BGR/BGRA frame using fixed UI chrome + dynamic detection."""
    anc = anchors if isinstance(anchors, dict) else load_atlas_ui_anchors()
    if frame is None or not hasattr(frame, "shape") or len(frame.shape) != 3:
        return AtlasObservation(
            zone_kind=zone_kind,
            goal_text=goal_text,
            foreground_ok=foreground_ok,
            esc_pressed=esc_pressed,
            now=now,
        )
    bgr = frame[:, :, :3] if frame.shape[2] == 4 else frame
    if bgr.shape[2] != 3:
        return AtlasObservation(
            zone_kind=zone_kind,
            goal_text=goal_text,
            foreground_ok=foreground_ok,
            esc_pressed=esc_pressed,
            now=now,
        )
    h, w = int(bgr.shape[0]), int(bgr.shape[1])
    if h < 120 or w < 200 or float(bgr.mean()) < 2.0:
        return AtlasObservation(
            zone_kind=zone_kind,
            goal_text=goal_text,
            foreground_ok=foreground_ok,
            esc_pressed=esc_pressed,
            now=now,
        )

    atlas_ui_cfg = anc.get("atlas_ui", {}) if isinstance(anc, dict) else {}

    # 1) Detect Atlas UI via fixed top chrome ('세계' banner + close X / endgame tabs)
    top_chrome_mode = _detect_atlas_top_chrome_mode(bgr, h, w)
    top_chrome_open = top_chrome_mode is not None
    client_y = top_chrome_mode == "client"

    # 2) Check inventory 12x5 grid & waystone candidates (never inside equipped danger zone)
    inv_summary = scan_inventory_slots_summary(bgr, anc, client_y=client_y)
    inventory_open = bool(inv_summary["inventory_open"])
    empty_count = int(inv_summary["empty_count"])
    waystone_cands = [
        WaystoneCandidate(
            source="inventory",
            x=cx,
            y=cy,
            item_text="경로석 웨이스트스톤",
            item_type="Waystone",
            in_equipped_region=False,
            tier=1,
        )
        for cx, cy in inv_summary["safe_loot_points"]
    ] if inventory_open else []

    # 3) Dynamic node panel + 2x2 waystone slot + activate button ('이동') scan across vertical offsets
    activate_pt: Optional[Tuple[float, float]] = None
    activate_enabled = True
    atlas_node_selected = False
    waystone_inserted = False
    panel_dy = 0.0

    act_bounds = atlas_ui_cfg.get("activate_button_bounds_norm")
    act_center = atlas_ui_cfg.get("activate_button_norm")
    if not (
        isinstance(act_bounds, (list, tuple))
        and len(act_bounds) == 4
        and isinstance(act_center, (list, tuple))
        and len(act_center) == 2
    ):
        act_bounds = (0.402, 0.678, 0.462, 0.712)
        act_center = (0.432, 0.695)
    ax0, ay0, ax1, ay1 = [float(v) for v in act_bounds]
    acx, acy = float(act_center[0]), float(act_center[1])
    ws_bounds = atlas_ui_cfg.get("waystone_device_2x2_bounds_norm")
    if not (isinstance(ws_bounds, (list, tuple)) and len(ws_bounds) == 4):
        ws_bounds = (0.399, 0.520, 0.465, 0.638)
    wx0, wy0, wx1, wy1 = [float(v) for v in ws_bounds]
    if client_y:
        ay0, ay1, acy = _to_client_y(ay0), _to_client_y(ay1), _to_client_y(acy)
        wy0, wy1 = _to_client_y(wy0), _to_client_y(wy1)

    if top_chrome_open:
        dy_offsets = (0.0, -0.072, -0.08, -0.064, -0.056, -0.048, -0.04, -0.032, -0.024, -0.016, -0.008, 0.012, 0.024)
        best_panel: Optional[Dict[str, Any]] = None
        for dy in dy_offsets:
            cand = _evaluate_node_panel_at_offset(
                bgr,
                h,
                w,
                ax0=ax0,
                ay0=ay0,
                ax1=ax1,
                ay1=ay1,
                acx=acx,
                acy=acy,
                wx0=wx0,
                wy0=wy0,
                wx1=wx1,
                wy1=wy1,
                dy=dy,
                require_card_backdrop=(dy != 0.0),
            )
            if cand is not None and (best_panel is None or cand["score"] > best_panel["score"]):
                best_panel = cand
        if best_panel is not None:
            atlas_node_selected = True
            waystone_inserted = bool(best_panel["waystone_inserted"])
            activate_enabled = bool(best_panel["activate_enabled"])
            activate_pt = best_panel["activate_pt"]
            panel_dy = float(best_panel["dy"])
    else:
        # Backward-compatible warm-gold activate button detection for minimal synthetic frames
        apatch = bgr[
            max(0, int(round(ay0 * h))) : min(h, int(round(ay1 * h))),
            max(0, int(round(ax0 * w))) : min(w, int(round(ax1 * w))),
        ]
        if apatch.size > 0:
            r_m = float(apatch[:, :, 2].mean())
            g_m = float(apatch[:, :, 1].mean())
            b_m = float(apatch[:, :, 0].mean())
            if r_m >= 100.0 and g_m >= 75.0 and r_m > b_m + 18.0:
                activate_pt = (round(acx, 4), round(acy, 4))
                activate_enabled = True

    # 5) Dynamic blue node scan (or anchor fallback for minimal synthetic test frames)
    detected_nodes: list[AtlasNodeCandidate] = []
    if top_chrome_open:
        detected_nodes = _scan_dynamic_blue_nodes(
            bgr,
            h,
            w,
            anc,
            inventory_open=inventory_open,
            node_panel_open=atlas_node_selected,
            client_y=client_y,
        )
    else:
        # Backward-compatible check for synthetic frames that only draw anchor blue nodes
        nodes_cfg = atlas_ui_cfg.get("reachable_blue_nodes_norm") or []
        for idx, pt in enumerate(nodes_cfg):
            if not (isinstance(pt, (list, tuple)) and len(pt) == 2):
                continue
            nx, ny = float(pt[0]), float(pt[1])
            px, py = int(round(nx * w)), int(round(ny * h))
            patch = bgr[max(0, py - 6) : min(h, py + 7), max(0, px - 6) : min(w, px + 7)]
            if patch.size == 0:
                continue
            b_mean = float(patch[:, :, 0].mean())
            g_mean = float(patch[:, :, 1].mean())
            r_mean = float(patch[:, :, 2].mean())
            if b_mean >= 130.0 and g_mean >= 110.0 and (b_mean - r_mean) >= 35.0:
                detected_nodes.append(
                    AtlasNodeCandidate(node_id=f"anchor_node_{idx}", x=nx, y=ny, reachable=True, completed=False)
                )

    atlas_ui_open = top_chrome_open or len(detected_nodes) > 0 or (activate_pt is not None)
    if not atlas_node_selected:
        activate_enabled = True

    # 6) Hideout dynamic map device & portal detection when Atlas UI is closed
    raw_close = atlas_ui_cfg.get("selected_node_close_x_norm")
    if isinstance(raw_close, (list, tuple)) and len(raw_close) == 2:
        close_x, close_y = float(raw_close[0]), float(raw_close[1])
    else:
        close_x, close_y = 0.5487, 0.371
    raw_ws = atlas_ui_cfg.get("waystone_primary_slot_norm")
    if isinstance(raw_ws, (list, tuple)) and len(raw_ws) == 2:
        ws_x, ws_y = float(raw_ws[0]), float(raw_ws[1])
    else:
        ws_x, ws_y = 0.415, 0.549
    if client_y:
        close_y = _to_client_y(close_y)
        ws_y = _to_client_y(ws_y)
    node_close_pt = (round(close_x, 4), round(max(0.05, min(0.95, close_y + panel_dy)), 4))
    waystone_slot_pt = (round(ws_x, 4), round(max(0.05, min(0.95, ws_y + panel_dy)), 4))

    map_dev_pt: Optional[Tuple[float, float]] = None
    portal_pt: Optional[Tuple[float, float]] = None
    if not atlas_ui_open:
        if zone_kind in ("hideout", "town"):
            map_dev_pt = _detect_dynamic_map_device(bgr, h, w)
            if map_dev_pt is None:
                md = (anc.get("hideout", {}) if isinstance(anc, dict) else {}).get("map_device", {})
                raw_md = md.get("world_norm_from_north_hall")
                if isinstance(raw_md, (list, tuple)) and len(raw_md) == 2:
                    map_dev_pt = (float(raw_md[0]), float(raw_md[1]))
        portal_pt = _detect_portal_point(bgr, h, w)

    inv_full = bool(inventory_open and empty_count <= 6)
    map_done = bool(float(no_enemy_no_frontier_sec) >= 25.0 or float(hunt_elapsed_sec) >= 240.0)
    return AtlasObservation(
        zone_kind=zone_kind,
        goal_text=goal_text,
        foreground_ok=foreground_ok,
        esc_pressed=esc_pressed,
        map_device_point=map_dev_pt,
        atlas_ui_open=atlas_ui_open,
        atlas_nodes=tuple(detected_nodes),
        atlas_node_selected=atlas_node_selected,
        waystone_inserted=waystone_inserted,
        activate_button_point=activate_pt,
        activate_button_enabled=activate_enabled,
        node_panel_close_point=node_close_pt,
        waystone_slot_point=waystone_slot_pt,
        map_activated=(zone_kind in ("hideout", "town") and portal_pt is not None and not atlas_ui_open),
        portal_point=portal_pt,
        return_portal_point=portal_pt if zone_kind in ("field", "combat") else None,
        inventory_open=inventory_open,
        inventory_full=inv_full,
        map_completed=map_done,
        cleanup_done=bool(cleanup_steps_done),
        candidates=tuple(waystone_cands) if (atlas_ui_open and inventory_open) else (),
        entered_field_zone=(zone_kind in ("field", "combat")),
        now=now,
    )

ATLAS_GOAL_KEYWORDS: Tuple[str, ...] = ("아틀라스", "지도장치", "매핑", "맵")
PROTECTED_GEAR_NAMES: Tuple[str, ...] = (
    "과부우박",
    "유황 창",
    "여우 그림자",
    "밤의 방랑자",
    "검은 심장",
)
WAYSTONE_KEYWORDS: Tuple[str, ...] = ("waystone", "웨이스트스톤", "경로석", "지도")
FLASK_CHARM_KEYWORDS: Tuple[str, ...] = ("flask", "플라스크", "charm", "부적", "호신부")
UNIQUE_KEYWORDS: Tuple[str, ...] = ("unique", "고유", "유니크")
CURRENCY_KEYWORDS: Tuple[str, ...] = (
    "currency", "화폐", "커런시", "엑잘", "exalted", "디바인", "divine", "카오스", "chaos", "오브", "orb",
)
GEM_KEYWORDS: Tuple[str, ...] = ("gem", "젬", "스킬 젬", "보조 젬")

REWARD_MAP_DEVICE_OPENED = 0.15
REWARD_ATLAS_NODE_SELECTED = 0.15
REWARD_WAYSTONE_INSERTED = 0.25
REWARD_MAP_ACTIVATED = 0.30
REWARD_PORTAL_ENTERED_FIELD = 1.00
REWARD_RETURNED_TO_HIDEOUT = 0.20
REWARD_ITEMS_CLEANED_UP = 0.30
REWARD_NEW_BEST_TIER_BONUS = 0.50
PENALTY_RETRY_LOOP = -0.05
PENALTY_UNSAFE_SLOT_BLOCKED = -1.00
PENALTY_MAP_DEATH = -1.50
MAX_WAYSTONE_TIER = 16


def is_atlas_mapping_goal(goal_text: Optional[str]) -> bool:
    raw = str(goal_text or "").strip().lower()
    if not raw:
        return False
    return any(kw in raw for kw in ATLAS_GOAL_KEYWORDS)


class AtlasState(StrEnum):
    IDLE = "idle"
    FIND_MAP_DEVICE = "find_map_device"
    AWAITING_ATLAS_UI = "awaiting_atlas_ui"
    SELECT_ATLAS_NODE = "select_atlas_node"
    SELECT_WAYSTONE = "select_waystone"
    ACTIVATE_MAP = "activate_map"
    AWAITING_PORTAL = "awaiting_portal"
    ENTERING_MAP = "entering_map"
    HUNTING_IN_MAP = "hunting_in_map"
    RETURN_TO_HIDEOUT = "return_to_hideout"
    CLEANUP_ITEMS = "cleanup_items"
    STOPPED = "stopped"


class CleanupAction(StrEnum):
    PROTECT = "PROTECT"
    STASH = "STASH"
    SELL = "SELL"


@dataclass(frozen=True)
class AtlasNodeCandidate:
    node_id: str
    x: float
    y: float
    reachable: bool = True
    completed: bool = False


@dataclass(frozen=True)
class WaystoneCandidate:
    source: str  # "inventory" | "stash" | "equipped" | "unknown"
    x: float
    y: float
    item_text: str = ""
    item_type: str = ""
    in_equipped_region: bool = False
    tier: int = 0
    monster_level: int = 0


@dataclass(frozen=True)
class CleanupItem:
    item_text: str
    item_type: str = ""
    rarity: str = ""  # "normal" | "magic" | "rare" | "unique" | "currency" | "gem"
    equipped: bool = False
    in_equipped_region: bool = False
    is_upgrade_candidate: bool = False
    attempted_sell: bool = False
    x: float = 0.0
    y: float = 0.0


@dataclass(frozen=True)
class AtlasObservation:
    zone_kind: str  # "hideout" | "town" | "field" | "combat"
    goal_text: str = ""
    foreground_ok: bool = True
    esc_pressed: bool = False
    destroy_confirm_open: bool = False
    map_device_point: Optional[Tuple[float, float]] = None
    atlas_ui_open: bool = False
    atlas_nodes: Tuple[AtlasNodeCandidate, ...] = ()
    atlas_node_selected: bool = False
    waystone_inserted: bool = False
    activate_button_point: Optional[Tuple[float, float]] = None
    activate_button_enabled: bool = True
    map_activated: bool = False
    portal_point: Optional[Tuple[float, float]] = None
    entered_field_zone: bool = False
    map_completed: bool = False
    inventory_full: bool = False
    return_portal_point: Optional[Tuple[float, float]] = None
    cleanup_items: Tuple[CleanupItem, ...] = ()
    cleanup_done: bool = False
    inventory_open: bool = True
    node_panel_close_point: Optional[Tuple[float, float]] = None
    waystone_slot_point: Optional[Tuple[float, float]] = None
    candidates: Tuple[WaystoneCandidate, ...] = ()
    tier: int = 0
    monster_level: int = 0
    deaths: int = 0
    now: Optional[float] = None


@dataclass(frozen=True)
class AtlasRewardEvent:
    event: str
    reward: float
    confirmed: bool
    reason: str = ""


@dataclass(frozen=True)
class AtlasDecision:
    state: AtlasState
    action: Optional[str] = None
    point: Optional[Tuple[float, float]] = None
    blocked_reason: Optional[str] = None
    reward_event: Optional[AtlasRewardEvent] = None
    cleanup_plan: Optional[Dict[str, int]] = None
    tier_bonus: float = 0.0


def check_waystone_candidate_safety(
    cand: WaystoneCandidate,
    *,
    destroy_confirm_open: bool = False,
) -> Tuple[bool, str]:
    """Hard safety guard: NEVER touch equipped gear, protected gear, destroy dialogs, or non-waystones."""
    if destroy_confirm_open:
        return False, "destroy_confirm_open"
    if cand.source == "equipped" or cand.in_equipped_region:
        return False, "equipped_slot_forbidden"
    if cand.source not in ("inventory", "stash"):
        return False, "unsupported_source"
    blob = f"{cand.item_text} {cand.item_type}".lower()
    for name in PROTECTED_GEAR_NAMES:
        if name.lower() in blob:
            return False, f"protected_gear:{name}"
    if not any(kw in blob for kw in WAYSTONE_KEYWORDS):
        return False, "not_waystone"
    return True, "ok"


def select_preferred_waystone(
    candidates: Tuple[WaystoneCandidate, ...] | list[WaystoneCandidate],
    *,
    safe_max_tier: int = MAX_WAYSTONE_TIER,
    destroy_confirm_open: bool = False,
) -> Optional[WaystoneCandidate]:
    """Select the highest-tier safe waystone within safe_max_tier (preferring inventory on ties)."""
    cap = max(1, min(MAX_WAYSTONE_TIER, int(safe_max_tier)))
    eligible: list[WaystoneCandidate] = []
    for cand in candidates:
        safe, _ = check_waystone_candidate_safety(cand, destroy_confirm_open=destroy_confirm_open)
        if not safe:
            continue
        if cand.tier > 0 and cand.tier > cap:
            continue
        eligible.append(cand)
    if not eligible:
        return None
    eligible.sort(
        key=lambda c: (int(c.tier), int(c.monster_level), 1 if c.source == "inventory" else 0),
        reverse=True,
    )
    return eligible[0]


def tier_progression_bonus(
    tier: int,
    deaths: int,
    best_cleared_tier: int,
) -> Tuple[float, bool]:
    """Compute deathless clear tier scaling bonus and +0.50 new-best-tier bonus."""
    if int(tier) <= 0 or int(deaths) > 0:
        return 0.0, False
    t = int(tier)
    base = round(min(2.0, max(0, t - 1) * 0.10), 6)
    is_new_best = t > int(best_cleared_tier)
    total = round(base + (REWARD_NEW_BEST_TIER_BONUS if is_new_best else 0.0), 6)
    return total, is_new_best


def classify_cleanup_item(item: CleanupItem) -> CleanupAction:
    """Classify inventory item into PROTECT / STASH / SELL (never drop or destroy)."""
    blob = f"{item.item_text} {item.item_type} {item.rarity}".lower()
    if item.equipped or item.in_equipped_region:
        return CleanupAction.PROTECT
    if any(name.lower() in blob for name in PROTECTED_GEAR_NAMES):
        return CleanupAction.PROTECT
    if any(kw in blob for kw in WAYSTONE_KEYWORDS):
        return CleanupAction.PROTECT
    if any(kw in blob for kw in FLASK_CHARM_KEYWORDS):
        return CleanupAction.PROTECT
    if item.is_upgrade_candidate:
        return CleanupAction.STASH
    if any(kw in blob for kw in UNIQUE_KEYWORDS):
        return CleanupAction.STASH
    if any(kw in blob for kw in CURRENCY_KEYWORDS):
        return CleanupAction.STASH
    if any(kw in blob for kw in GEM_KEYWORDS):
        return CleanupAction.STASH
    return CleanupAction.SELL


class AtlasMappingRewardScorer:
    """Objective per-cycle milestone scorer (no double-crediting within a cycle)."""

    def __init__(self) -> None:
        self._credited: set[str] = set()
        self.cycle_score: float = 0.0
        self.total_score: float = 0.0

    def start_cycle(self) -> None:
        self._credited.clear()
        self.cycle_score = 0.0

    def credit_milestone(self, name: str, reward: float) -> Optional[AtlasRewardEvent]:
        if name in self._credited:
            return None
        self._credited.add(name)
        self.cycle_score = round(self.cycle_score + reward, 6)
        self.total_score = round(self.total_score + reward, 6)
        return AtlasRewardEvent(event=name, reward=reward, confirmed=True, reason="milestone")

    def penalize(self, name: str, penalty: float, reason: str = "") -> AtlasRewardEvent:
        self.cycle_score = round(self.cycle_score + penalty, 6)
        self.total_score = round(self.total_score + penalty, 6)
        return AtlasRewardEvent(event=name, reward=penalty, confirmed=True, reason=reason or name)


def _waystone_slot_key(cand: "WaystoneCandidate") -> str:
    return f"{cand.source}:{round(float(cand.x), 3):.3f},{round(float(cand.y), 3):.3f}"


class AtlasMappingController:
    """Full-loop Atlas controller: node -> waystone -> map -> hunt -> return -> cleanup -> repeat."""

    def __init__(
        self,
        root: Optional[Path | str] = None,
        *,
        stage_timeout_sec: float = 15.0,
        max_retries: int = 3,
        max_recovery_cycles: int = 5,
        recovery_cooldown_sec: float = 2.0,
        await_ui_min_wait_sec: float = 3.5,
        node_click_cooldown_sec: float = 0.7,
        waystone_click_cooldown_sec: float = 0.8,
    ) -> None:
        if root is None:
            root = Path(os.environ.get("LOCALAPPDATA", "")) / "Poe2Guide" / "training"
        self.root = Path(root)
        self.stage_timeout_sec = float(stage_timeout_sec)
        self.max_retries = max(1, int(max_retries))
        self.max_recovery_cycles = max(1, int(max_recovery_cycles))
        self.recovery_cooldown_sec = max(0.0, float(recovery_cooldown_sec))
        self.await_ui_min_wait_sec = max(0.0, float(await_ui_min_wait_sec))
        self.node_click_cooldown_sec = max(0.0, float(node_click_cooldown_sec))
        self.waystone_click_cooldown_sec = max(0.0, float(waystone_click_cooldown_sec))
        self.scorer = AtlasMappingRewardScorer()
        self._lock = Lock()
        self._state = AtlasState.IDLE
        self._stage_started_at: float = 0.0
        self._stage_retries: int = 0
        self._recovery_cycles: int = 0
        self._next_recovery_at: float = 0.0
        self._map_device_search_idx: int = 0
        self._excluded_node_ids: set[str] = set()
        self._excluded_node_points: list[Tuple[float, float]] = []
        self._node_click_counts: Dict[str, int] = {}
        self._last_node_click_at: float = -999.0
        self._last_selected_node_id: Optional[str] = None
        self._last_selected_node_point: Optional[Tuple[float, float]] = None
        self._excluded_waystone_ids: set[str] = set()
        self._waystone_click_counts: Dict[str, int] = {}
        self._last_waystone_click_ts: float = -999.0
        self._waystone_panel_missing_streak: int = 0
        self._pending_panel_close: bool = False
        self._closing_panel_until: float = -999.0
        self._closing_panel_attempts: int = 0
        self._suppress_reenter_waystone_until: float = -999.0
        self._reclaim_attempts: int = 0
        self._last_reclaim_at: float = -999.0
        self._activate_clicked: bool = False
        self._portal_fallback_idx: int = 0
        self._last_portal_click_at: float = -999.0
        self._direct_portal_entry_active: bool = False
        self._direct_portal_entry_failed: bool = False
        self._last_open_inventory_at: float = -999.0
        self._cycle_id: int = 0
        self._completed_cycles: int = 0
        self._safety_blocks: int = 0
        self._stashed_count: int = 0
        self._sold_count: int = 0
        self._last_event: Optional[str] = None
        self._last_reason: Optional[str] = None
        self._current_tier: int = 0
        self._current_monster_level: int = 0
        self._best_cleared_tier: int = 0
        self._safe_max_tier: int = MAX_WAYSTONE_TIER
        self._cycle_deaths: int = 0
        self._death_penalized_in_cycle: bool = False
        self._tier_bonus_awarded_in_cycle: bool = False

    def _begin_cycle_state(self) -> None:
        self._cycle_id += 1
        self.scorer.start_cycle()
        self._stashed_count = 0
        self._sold_count = 0
        self._current_tier = 0
        self._current_monster_level = 0
        self._cycle_deaths = 0
        self._death_penalized_in_cycle = False
        self._tier_bonus_awarded_in_cycle = False
        self._recovery_cycles = 0
        self._next_recovery_at = 0.0
        self._map_device_search_idx = 0
        self._excluded_node_ids.clear()
        self._excluded_node_points.clear()
        self._node_click_counts.clear()
        self._last_node_click_at = -999.0
        self._last_return_retry_at = -999.0
        self._last_selected_node_id = None
        self._last_selected_node_point = None
        self._excluded_waystone_ids.clear()
        self._waystone_click_counts.clear()
        self._last_waystone_click_ts = -999.0
        self._waystone_panel_missing_streak = 0
        self._pending_panel_close = False
        self._closing_panel_until = -999.0
        self._closing_panel_attempts = 0
        self._suppress_reenter_waystone_until = -999.0
        self._reclaim_attempts = 0
        self._last_reclaim_at = -999.0
        self._activate_clicked = False
        self._portal_fallback_idx = 0
        self._last_portal_click_at = -999.0
        self._direct_portal_entry_active = False
        self._direct_portal_entry_failed = False

    def notify_gear_upgraded(self, *, max_tier: int = MAX_WAYSTONE_TIER) -> int:
        """Unlock higher-tier waystone challenges after verified gear upgrade."""
        with self._lock:
            target = max(1, min(MAX_WAYSTONE_TIER, int(max_tier)))
            self._safe_max_tier = max(self._safe_max_tier, target)
            return self._safe_max_tier

    def sync_direct_field_start(self, *, now: Optional[float] = None) -> None:
        """Initialize tracking directly in HUNTING_IN_MAP when practice starts inside a combat field."""
        ts = float(now) if now is not None else time.monotonic()
        with self._lock:
            if self._state == AtlasState.IDLE:
                self._begin_cycle_state()
                self._set_state(AtlasState.HUNTING_IN_MAP, ts, "direct_field_start")

    def record_death(self, total_deaths: int) -> Optional[AtlasRewardEvent]:
        """Sync verified client-log death count into Atlas deaths and safe tier cap."""
        with self._lock:
            deaths_int = max(0, int(total_deaths))
            if deaths_int <= self._cycle_deaths:
                return None
            self._cycle_deaths = deaths_int
            if not self._death_penalized_in_cycle:
                self._death_penalized_in_cycle = True
                death_ev = self.scorer.penalize("map_death_penalty", PENALTY_MAP_DEATH, "map_death")
                self._last_event = death_ev.event
                if self._current_tier > 1:
                    self._safe_max_tier = max(1, min(self._safe_max_tier, self._current_tier - 1))
                else:
                    self._safe_max_tier = max(1, self._safe_max_tier - 1)
                return death_ev
            return None

    def _exclude_node(
        self,
        node_id: Optional[str],
        point: Optional[Tuple[float, float]] = None,
    ) -> None:
        if node_id:
            self._excluded_node_ids.add(node_id)
        if point is not None:
            px, py = float(point[0]), float(point[1])
            if not any(math.hypot(px - ex, py - ey) < 0.005 for ex, ey in self._excluded_node_points):
                self._excluded_node_points.append((px, py))

    def _is_node_excluded(self, node: AtlasNodeCandidate, radius: float = 0.035) -> bool:
        if node.node_id in self._excluded_node_ids:
            return True
        nx, ny = float(node.x), float(node.y)
        return any(math.hypot(nx - ex, ny - ey) <= radius for ex, ey in self._excluded_node_points)

    def _fallback_default_close_node_panel_point(self) -> Tuple[float, float]:
        return (0.5487, round(_to_client_y(0.371), 4))

    def _default_close_node_panel_point(self, obs: AtlasObservation) -> Tuple[float, float]:
        if obs.node_panel_close_point is not None:
            return obs.node_panel_close_point
        return self._fallback_default_close_node_panel_point()

    def _begin_close_node_panel(
        self,
        obs: AtlasObservation,
        now: float,
        reason: str,
    ) -> AtlasDecision:
        self._excluded_waystone_ids.clear()
        self._waystone_click_counts.clear()
        self._last_waystone_click_ts = -999.0
        self._waystone_panel_missing_streak = 0
        self._reclaim_attempts = 0
        self._last_reclaim_at = -999.0
        self._activate_clicked = False
        self._pending_panel_close = True
        self._closing_panel_attempts = 1
        self._closing_panel_until = now + 0.6
        self._set_state(AtlasState.SELECT_ATLAS_NODE, now, reason)
        return AtlasDecision(
            state=self._state,
            action="close_node_panel",
            point=self._default_close_node_panel_point(obs),
            blocked_reason=reason,
        )

    def _handle_disabled_node_reclaim(self, obs: AtlasObservation, now: float) -> AtlasDecision:
        self._exclude_node(self._last_selected_node_id, self._last_selected_node_point)
        if not obs.inventory_open:
            if (now - self._last_open_inventory_at) >= 2.5:
                self._last_open_inventory_at = now
                self._last_reason = "opening_inventory_for_reclaim"
                return AtlasDecision(
                    state=self._state,
                    action="open_inventory",
                    blocked_reason="opening_inventory_for_reclaim",
                )
            self._last_reason = "awaiting_inventory_for_reclaim"
            return AtlasDecision(state=self._state, blocked_reason="awaiting_inventory_for_reclaim")
        if (now - self._last_reclaim_at) < 0.6:
            self._last_reason = "awaiting_reclaim_cooldown"
            return AtlasDecision(state=self._state, blocked_reason="awaiting_reclaim_cooldown")
        if self._reclaim_attempts >= 2:
            return self._begin_close_node_panel(obs, now, "reclaim_exhausted_close_panel")
        self._reclaim_attempts += 1
        self._last_reclaim_at = now
        self._last_reason = "node_activate_disabled_reclaim"
        return AtlasDecision(
            state=self._state,
            action="reclaim_waystone",
            point=self._default_reclaim_waystone_point(obs),
            blocked_reason="node_activate_disabled_reclaim",
        )

    def _default_reclaim_waystone_point(self, obs: AtlasObservation) -> Tuple[float, float]:
        if obs.waystone_slot_point is not None:
            return obs.waystone_slot_point
        return (0.415, round(_to_client_y(0.549), 4))

    @property
    def state(self) -> AtlasState:
        with self._lock:
            return self._state

    def _set_state(self, new_state: AtlasState, now: float, reason: Optional[str] = None) -> None:
        self._state = new_state
        self._stage_started_at = now
        self._stage_retries = 0
        if reason is not None:
            self._last_reason = reason

    def _log_cycle(self, outcome: str) -> None:
        try:
            log_path = self.root / "atlas_mapping_experiment" / "session.jsonl"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "cycle_id": self._cycle_id,
                "outcome": outcome,
                "state": str(self._state),
                "cycle_score": self.scorer.cycle_score,
                "total_score": self.scorer.total_score,
                "stashed_count": self._stashed_count,
                "sold_count": self._sold_count,
                "completed_cycles": self._completed_cycles,
                "safety_blocks": self._safety_blocks,
                "current_tier": self._current_tier,
                "monster_level": self._current_monster_level,
                "best_cleared_tier": self._best_cleared_tier,
                "safe_max_tier": self._safe_max_tier,
                "deaths": self._cycle_deaths,
                "last_reason": self._last_reason,
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
        except Exception:
            pass

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "state": str(self._state),
                "cycle_id": self._cycle_id,
                "cycle_score": self.scorer.cycle_score,
                "total_score": self.scorer.total_score,
                "stashed_count": self._stashed_count,
                "sold_count": self._sold_count,
                "completed_cycles": self._completed_cycles,
                "safety_blocks": self._safety_blocks,
                "current_tier": self._current_tier,
                "monster_level": self._current_monster_level,
                "best_cleared_tier": self._best_cleared_tier,
                "safe_max_tier": self._safe_max_tier,
                "deaths": self._cycle_deaths,
                "last_event": self._last_event,
                "last_reason": self._last_reason,
            }

    def _trigger_safety_stop(self, now: float, reason: str) -> AtlasDecision:
        ev = self.scorer.penalize("unsafe_slot_blocked", PENALTY_UNSAFE_SLOT_BLOCKED, reason)
        self._safety_blocks += 1
        self._last_event = ev.event
        self._set_state(AtlasState.STOPPED, now, reason)
        self._log_cycle("unsafe_stopped")
        return AtlasDecision(state=self._state, blocked_reason=reason, reward_event=ev)

    def step(self, obs: AtlasObservation) -> AtlasDecision:
        now = float(obs.now) if obs.now is not None else time.monotonic()
        with self._lock:
            # 1) Hard foreground / Esc / destroy-confirm safety guard
            if obs.esc_pressed:
                self._set_state(AtlasState.STOPPED, now, "esc_pressed")
                return AtlasDecision(state=self._state, blocked_reason="esc_pressed")
            if not obs.foreground_ok:
                self._set_state(AtlasState.STOPPED, now, "foreground_lost")
                return AtlasDecision(state=self._state, blocked_reason="foreground_lost")
            if obs.destroy_confirm_open:
                return self._trigger_safety_stop(now, "destroy_confirm_open")

            if self._state == AtlasState.STOPPED:
                return AtlasDecision(state=self._state, blocked_reason=self._last_reason or "stopped")

            # 2) IDLE -> start cycle in hideout/town with an Atlas mapping goal
            if self._state == AtlasState.IDLE:
                if obs.zone_kind in ("hideout", "town") and is_atlas_mapping_goal(obs.goal_text):
                    self._begin_cycle_state()
                    self._set_state(AtlasState.FIND_MAP_DEVICE, now, "cycle_started")
                else:
                    return AtlasDecision(state=self._state, blocked_reason="not_atlas_hub_goal")

            # 3) Stage timeout check (not applied while actively hunting in map; wider window for multi-node/slot cycling)
            effective_timeout = (
                max(self.stage_timeout_sec, 25.0)
                if self._state in (AtlasState.SELECT_ATLAS_NODE, AtlasState.SELECT_WAYSTONE)
                else self.stage_timeout_sec
            )
            if (
                self._state != AtlasState.HUNTING_IN_MAP
                and self._stage_started_at > 0.0
                and (now - self._stage_started_at) > effective_timeout
            ):
                ev = self.scorer.penalize("retry_loop", PENALTY_RETRY_LOOP, "stage_timeout")
                self._last_event = ev.event
                self._set_state(AtlasState.STOPPED, now, "stage_timeout")
                self._log_cycle("timeout")
                return AtlasDecision(state=self._state, blocked_reason="stage_timeout", reward_event=ev)

            # 4) State transitions
            if self._state == AtlasState.FIND_MAP_DEVICE:
                if obs.atlas_ui_open:
                    self._recovery_cycles = 0
                    ev = self.scorer.credit_milestone("map_device_opened", REWARD_MAP_DEVICE_OPENED)
                    if ev:
                        self._last_event = ev.event
                    self._set_state(AtlasState.SELECT_ATLAS_NODE, now, "atlas_ui_already_open")
                    return AtlasDecision(state=self._state, reward_event=ev)
                if not obs.atlas_ui_open and obs.portal_point is not None and not self._direct_portal_entry_failed:
                    self._recovery_cycles = 0
                    ev = self.scorer.credit_milestone("map_activated", REWARD_MAP_ACTIVATED)
                    if ev:
                        self._last_event = ev.event
                    self._direct_portal_entry_active = True
                    self._last_portal_click_at = now
                    self._set_state(AtlasState.ENTERING_MAP, now, "entering_existing_hideout_portal")
                    return AtlasDecision(
                        state=self._state,
                        action="click_portal",
                        point=obs.portal_point,
                        reward_event=ev,
                    )
                if now < self._next_recovery_at:
                    return AtlasDecision(state=self._state, blocked_reason="map_device_recovery_cooldown")
                if obs.map_device_point is not None:
                    click_pt = obs.map_device_point
                    # On recovery retries, rotate hideout search points instead of spamming one fixed miss
                    if self._recovery_cycles > 0 and abs(click_pt[0] - 0.502) < 0.01 and abs(click_pt[1] - 0.123) < 0.01:
                        fallback_pts = (
                            (0.365, 0.485),
                            (0.502, 0.180),
                            (0.500, 0.350),
                            (0.502, 0.123),
                        )
                        click_pt = fallback_pts[self._map_device_search_idx % len(fallback_pts)]
                        self._map_device_search_idx += 1
                    self._set_state(AtlasState.AWAITING_ATLAS_UI, now, "clicked_map_device")
                    return AtlasDecision(state=self._state, action="click_map_device", point=click_pt)
                return self._record_retry(now, "map_device_not_found")

            if self._state == AtlasState.AWAITING_ATLAS_UI:
                if obs.atlas_ui_open:
                    self._recovery_cycles = 0
                    ev = self.scorer.credit_milestone("map_device_opened", REWARD_MAP_DEVICE_OPENED)
                    if ev:
                        self._last_event = ev.event
                    self._set_state(AtlasState.SELECT_ATLAS_NODE, now, "atlas_ui_opened")
                    return AtlasDecision(state=self._state, reward_event=ev)
                if (now - self._stage_started_at) < self.await_ui_min_wait_sec:
                    self._last_reason = "awaiting_atlas_ui_walk"
                    return AtlasDecision(state=self._state, blocked_reason="awaiting_atlas_ui_walk")
                self._stage_retries += 1
                self._last_reason = "awaiting_atlas_ui"
                if self._stage_retries >= self.max_retries:
                    self._recovery_cycles += 1
                    if self._recovery_cycles >= self.max_recovery_cycles:
                        ev = self.scorer.penalize("retry_loop", PENALTY_RETRY_LOOP, "awaiting_atlas_ui_deadlock")
                        self._last_event = ev.event
                        self._set_state(AtlasState.STOPPED, now, "max_recovery_cycles:awaiting_atlas_ui")
                        self._log_cycle("retry_stopped")
                        return AtlasDecision(
                            state=self._state,
                            blocked_reason="max_recovery_cycles:awaiting_atlas_ui",
                            reward_event=ev,
                        )
                    self._next_recovery_at = now + self.recovery_cooldown_sec
                    self._set_state(AtlasState.FIND_MAP_DEVICE, now, "retrying_find_map_device")
                    return AtlasDecision(state=self._state, blocked_reason="retrying_find_map_device")
                return AtlasDecision(state=self._state, blocked_reason="awaiting_atlas_ui")

            if self._state == AtlasState.SELECT_ATLAS_NODE:
                if not obs.atlas_node_selected:
                    self._pending_panel_close = False
                    self._closing_panel_attempts = 0
                    self._suppress_reenter_waystone_until = -999.0
                if obs.atlas_node_selected:
                    if self._pending_panel_close:
                        if now < self._closing_panel_until:
                            self._last_reason = "awaiting_node_panel_close"
                            return AtlasDecision(state=self._state, blocked_reason="awaiting_node_panel_close")
                        if self._closing_panel_attempts < 2:
                            self._closing_panel_attempts += 1
                            self._closing_panel_until = now + 0.6
                            self._last_reason = "retry_close_node_panel"
                            default_pt = self._fallback_default_close_node_panel_point()
                            cur_pt = self._default_close_node_panel_point(obs)
                            retry_pt = default_pt if abs(cur_pt[1] - default_pt[1]) >= 0.015 else cur_pt
                            return AtlasDecision(
                                state=self._state,
                                action="close_node_panel",
                                point=retry_pt,
                                blocked_reason="retry_close_node_panel",
                            )
                        # After 2 close attempts, suppress immediate re-entry into SELECT_WAYSTONE
                        # and fall through to click the next reachable blue node directly
                        self._pending_panel_close = False
                        self._closing_panel_attempts = 0
                        self._suppress_reenter_waystone_until = now + max(self.node_click_cooldown_sec, 1.5)
                    elif now < self._suppress_reenter_waystone_until:
                        # Still switching away from an unclosed panel: do not bounce back to SELECT_WAYSTONE
                        pass
                    else:
                        self._excluded_waystone_ids.clear()
                        self._waystone_click_counts.clear()
                        self._last_waystone_click_ts = -999.0
                        self._waystone_panel_missing_streak = 0
                        self._reclaim_attempts = 0
                        self._last_reclaim_at = -999.0
                        self._activate_clicked = False
                        ev = self.scorer.credit_milestone("atlas_node_selected", REWARD_ATLAS_NODE_SELECTED)
                        if ev:
                            self._last_event = ev.event
                        self._set_state(AtlasState.SELECT_WAYSTONE, now, "atlas_node_selected")
                        return AtlasDecision(state=self._state, reward_event=ev)
                if (now - self._last_node_click_at) < self.node_click_cooldown_sec:
                    self._last_reason = "awaiting_node_panel_cooldown"
                    return AtlasDecision(state=self._state, blocked_reason="awaiting_node_panel_cooldown")
                reachable = [
                    n
                    for n in obs.atlas_nodes
                    if n.reachable and not n.completed and not self._is_node_excluded(n)
                ]
                if reachable:
                    node = reachable[0]
                    self._last_selected_node_id = node.node_id
                    self._last_selected_node_point = (float(node.x), float(node.y))
                    self._last_node_click_at = now
                    cnt = self._node_click_counts.get(node.node_id, 0) + 1
                    self._node_click_counts[node.node_id] = cnt
                    if cnt >= 2:
                        self._exclude_node(node.node_id, self._last_selected_node_point)
                    return AtlasDecision(state=self._state, action="select_atlas_node", point=(node.x, node.y))
                if (now - self._stage_started_at) < 2.5:
                    self._last_reason = "awaiting_atlas_nodes_fade"
                    return AtlasDecision(state=self._state, blocked_reason="awaiting_atlas_nodes_fade")
                return self._record_retry(now, "no_reachable_atlas_node")

            if self._state == AtlasState.SELECT_WAYSTONE:
                if obs.waystone_inserted:
                    self._waystone_panel_missing_streak = 0
                    if not obs.activate_button_enabled:
                        return self._handle_disabled_node_reclaim(obs, now)
                    if obs.tier > 0:
                        self._current_tier = int(obs.tier)
                    if obs.monster_level > 0:
                        self._current_monster_level = int(obs.monster_level)
                    ev = self.scorer.credit_milestone("waystone_verified_inserted", REWARD_WAYSTONE_INSERTED)
                    if ev:
                        self._last_event = ev.event
                    self._set_state(AtlasState.ACTIVATE_MAP, now, "waystone_inserted")
                    return AtlasDecision(state=self._state, reward_event=ev)
                if obs.atlas_ui_open and not obs.atlas_node_selected:
                    self._waystone_panel_missing_streak += 1
                    if self._waystone_panel_missing_streak < 2:
                        self._last_reason = "awaiting_node_panel_open"
                        return AtlasDecision(state=self._state, blocked_reason="awaiting_node_panel_open")
                    self._exclude_node(self._last_selected_node_id, self._last_selected_node_point)
                    self._excluded_waystone_ids.clear()
                    self._waystone_click_counts.clear()
                    self._last_waystone_click_ts = -999.0
                    self._waystone_panel_missing_streak = 0
                    self._set_state(AtlasState.SELECT_ATLAS_NODE, now, "node_panel_not_open_reselect")
                    return AtlasDecision(state=self._state, blocked_reason="node_panel_not_open_reselect")
                if obs.atlas_node_selected:
                    self._waystone_panel_missing_streak = 0
                if (
                    obs.atlas_node_selected
                    and not obs.activate_button_enabled
                    and self._last_selected_node_id is not None
                    and self._last_selected_node_id in self._excluded_node_ids
                ):
                    return self._begin_close_node_panel(obs, now, "node_activate_disabled_bypass")
                if not obs.candidates:
                    if not obs.inventory_open and (now - self._last_open_inventory_at) >= 2.5:
                        self._last_open_inventory_at = now
                        self._last_reason = "opening_inventory_for_waystone"
                        return AtlasDecision(state=self._state, action="open_inventory")
                    return self._record_retry(now, "no_waystone_candidates")
                if (now - self._last_waystone_click_ts) < self.waystone_click_cooldown_sec:
                    self._last_reason = "awaiting_waystone_insert_cooldown"
                    return AtlasDecision(state=self._state, blocked_reason="awaiting_waystone_insert_cooldown")
                remaining_cands = tuple(
                    c for c in obs.candidates if _waystone_slot_key(c) not in self._excluded_waystone_ids
                )
                if not remaining_cands:
                    self._exclude_node(self._last_selected_node_id, self._last_selected_node_point)
                    other_nodes = [
                        n
                        for n in obs.atlas_nodes
                        if n.reachable and not n.completed and not self._is_node_excluded(n)
                    ]
                    if other_nodes or (obs.atlas_node_selected and self._last_selected_node_id is not None):
                        if obs.atlas_node_selected:
                            return self._begin_close_node_panel(obs, now, "waystone_candidates_exhausted_next_node")
                        self._excluded_waystone_ids.clear()
                        self._waystone_click_counts.clear()
                        self._last_waystone_click_ts = -999.0
                        self._waystone_panel_missing_streak = 0
                        self._set_state(AtlasState.SELECT_ATLAS_NODE, now, "waystone_candidates_exhausted_next_node")
                        return AtlasDecision(
                            state=self._state,
                            action=None,
                            point=None,
                            blocked_reason="waystone_candidates_exhausted_next_node",
                        )
                    return self._record_retry(now, "no_waystone_candidates")
                preferred = select_preferred_waystone(
                    remaining_cands,
                    safe_max_tier=self._safe_max_tier,
                    destroy_confirm_open=obs.destroy_confirm_open,
                )
                if preferred is not None:
                    slot_key = _waystone_slot_key(preferred)
                    self._last_waystone_click_ts = now
                    w_cnt = self._waystone_click_counts.get(slot_key, 0) + 1
                    self._waystone_click_counts[slot_key] = w_cnt
                    if w_cnt >= 2:
                        self._excluded_waystone_ids.add(slot_key)
                    if preferred.tier > 0:
                        self._current_tier = int(preferred.tier)
                    if preferred.monster_level > 0:
                        self._current_monster_level = int(preferred.monster_level)
                    return AtlasDecision(state=self._state, action="insert_waystone", point=(preferred.x, preferred.y))
                safe_any = [
                    check_waystone_candidate_safety(c, destroy_confirm_open=obs.destroy_confirm_open)
                    for c in remaining_cands
                ]
                first_unsafe = next((reason for ok, reason in safe_any if not ok), None)
                if any(ok for ok, _ in safe_any):
                    return self._record_retry(now, "waystones_exceed_safe_max_tier")
                return self._trigger_safety_stop(now, first_unsafe or "unsafe_slot_blocked")

            if self._state == AtlasState.ACTIVATE_MAP:
                if obs.map_activated or (self._activate_clicked and not obs.atlas_ui_open):
                    ev = self.scorer.credit_milestone("map_activated", REWARD_MAP_ACTIVATED)
                    if ev:
                        self._last_event = ev.event
                    self._portal_fallback_idx = 0
                    self._last_portal_click_at = -999.0
                    self._set_state(AtlasState.AWAITING_PORTAL, now, "map_activated")
                    return AtlasDecision(state=self._state, reward_event=ev)
                if not obs.atlas_ui_open and obs.portal_point is not None:
                    ev = self.scorer.credit_milestone("map_activated", REWARD_MAP_ACTIVATED)
                    if ev:
                        self._last_event = ev.event
                    self._portal_fallback_idx = 0
                    self._last_portal_click_at = -999.0
                    self._set_state(AtlasState.AWAITING_PORTAL, now, "atlas_closed_portal_visible")
                    return AtlasDecision(state=self._state, reward_event=ev)
                if not obs.activate_button_enabled:
                    if obs.waystone_inserted:
                        return self._handle_disabled_node_reclaim(obs, now)
                    self._exclude_node(self._last_selected_node_id, self._last_selected_node_point)
                    return self._begin_close_node_panel(obs, now, "node_activate_disabled_bypass")
                if obs.activate_button_point is not None:
                    self._activate_clicked = True
                    return AtlasDecision(state=self._state, action="click_activate", point=obs.activate_button_point)
                return self._record_retry(now, "activate_button_not_found")

            if self._state == AtlasState.AWAITING_PORTAL:
                if obs.portal_point is not None:
                    self._last_portal_click_at = now
                    self._set_state(AtlasState.ENTERING_MAP, now, "clicked_portal")
                    return AtlasDecision(state=self._state, action="click_portal", point=obs.portal_point)
                elapsed_wait = now - self._stage_started_at
                if elapsed_wait < 8.0:
                    if elapsed_wait >= 3.0 and (now - self._last_portal_click_at) >= 1.2:
                        fallback_portals = ((0.50, 0.36), (0.42, 0.38), (0.58, 0.38))
                        fb_pt = fallback_portals[self._portal_fallback_idx % len(fallback_portals)]
                        self._portal_fallback_idx += 1
                        self._last_portal_click_at = now
                        self._last_reason = "click_portal_fallback"
                        return AtlasDecision(state=self._state, action="click_portal", point=fb_pt, blocked_reason="click_portal_fallback")
                    self._last_reason = "awaiting_portal_spawn"
                    return AtlasDecision(state=self._state, blocked_reason="awaiting_portal_spawn")
                return self._record_retry(now, "portal_not_found")

            if self._state == AtlasState.ENTERING_MAP:
                if obs.entered_field_zone or obs.zone_kind in ("field", "combat"):
                    self._direct_portal_entry_active = False
                    self._direct_portal_entry_failed = False
                    ev = self.scorer.credit_milestone("portal_entered_field", REWARD_PORTAL_ENTERED_FIELD)
                    if ev:
                        self._last_event = ev.event
                    self._set_state(AtlasState.HUNTING_IN_MAP, now, "entered_field_zone")
                    return AtlasDecision(state=self._state, reward_event=ev)
                elapsed_enter = now - self._stage_started_at
                if elapsed_enter < 6.0:
                    if elapsed_enter >= 2.5 and obs.portal_point is not None and (now - self._last_portal_click_at) >= 1.5:
                        self._last_portal_click_at = now
                        self._last_reason = "retry_click_portal"
                        return AtlasDecision(state=self._state, action="click_portal", point=obs.portal_point, blocked_reason="retry_click_portal")
                    self._last_reason = "awaiting_zone_transition"
                    return AtlasDecision(state=self._state, blocked_reason="awaiting_zone_transition")
                if self._direct_portal_entry_active:
                    self._direct_portal_entry_active = False
                    self._direct_portal_entry_failed = True
                    self._set_state(AtlasState.FIND_MAP_DEVICE, now, "direct_portal_entry_timeout_fallback")
                    return AtlasDecision(state=self._state, blocked_reason="direct_portal_entry_timeout_fallback")
                return self._record_retry(now, "awaiting_zone_transition")

            death_ev: Optional[AtlasRewardEvent] = None
            if (
                self._state in (AtlasState.ENTERING_MAP, AtlasState.HUNTING_IN_MAP, AtlasState.RETURN_TO_HIDEOUT)
                and int(obs.deaths) > self._cycle_deaths
            ):
                self._cycle_deaths = int(obs.deaths)
                if not self._death_penalized_in_cycle:
                    self._death_penalized_in_cycle = True
                    death_ev = self.scorer.penalize("map_death_penalty", PENALTY_MAP_DEATH, "map_death")
                    self._last_event = death_ev.event
                    if self._current_tier > 1:
                        self._safe_max_tier = max(1, min(self._safe_max_tier, self._current_tier - 1))
                    else:
                        self._safe_max_tier = max(1, self._safe_max_tier - 1)

            if self._state == AtlasState.HUNTING_IN_MAP:
                if obs.map_completed or obs.inventory_full:
                    reason = "map_completed" if obs.map_completed else "inventory_full"
                    self._set_state(AtlasState.RETURN_TO_HIDEOUT, now, reason)
                    return AtlasDecision(
                        state=self._state,
                        action="open_return_portal",
                        point=obs.return_portal_point,
                        reward_event=death_ev,
                    )
                return AtlasDecision(state=self._state, action="delegate_field_hunt", reward_event=death_ev)

            if self._state == AtlasState.RETURN_TO_HIDEOUT:
                if obs.zone_kind in ("hideout", "town"):
                    ev = self.scorer.credit_milestone("returned_to_hideout", REWARD_RETURNED_TO_HIDEOUT)
                    if ev:
                        self._last_event = ev.event
                    tier_bonus = 0.0
                    if self._current_tier > 0 and self._cycle_deaths == 0 and not self._tier_bonus_awarded_in_cycle:
                        bonus, is_new_best = tier_progression_bonus(
                            self._current_tier,
                            self._cycle_deaths,
                            self._best_cleared_tier,
                        )
                        self._tier_bonus_awarded_in_cycle = True
                        if bonus > 0.0:
                            t_ev = self.scorer.credit_milestone("tier_progression_bonus", bonus)
                            if t_ev:
                                self._last_event = t_ev.event
                                tier_bonus = bonus
                        if is_new_best:
                            self._best_cleared_tier = self._current_tier
                    self._set_state(AtlasState.CLEANUP_ITEMS, now, "returned_to_hideout")
                    return AtlasDecision(state=self._state, reward_event=ev, tier_bonus=tier_bonus)
                if obs.return_portal_point is not None:
                    return AtlasDecision(state=self._state, action="click_return_portal", point=obs.return_portal_point)
                if (now - self._stage_started_at) < 5.0:
                    return AtlasDecision(state=self._state, blocked_reason="awaiting_return_portal_spawn")
                last_ret = float(getattr(self, "_last_return_retry_at", -999.0))
                if (now - last_ret) < 1.0:
                    return AtlasDecision(state=self._state, blocked_reason="awaiting_return_portal_spawn")
                self._last_return_retry_at = now
                return self._record_retry(now, "awaiting_hideout_return")

            if self._state == AtlasState.CLEANUP_ITEMS:
                stashed = 0
                sold = 0
                protected = 0
                for item in obs.cleanup_items:
                    cls = classify_cleanup_item(item)
                    if cls == CleanupAction.PROTECT:
                        protected += 1
                        if item.attempted_sell:
                            return self._trigger_safety_stop(now, f"protected_item_sell_blocked:{item.item_text}")
                    elif cls == CleanupAction.STASH:
                        stashed += 1
                    else:
                        sold += 1

                if stashed or sold:
                    self._stashed_count += stashed
                    self._sold_count += sold

                if obs.cleanup_done:
                    ev = self.scorer.credit_milestone("items_cleaned_up", REWARD_ITEMS_CLEANED_UP)
                    if ev:
                        self._last_event = ev.event
                    self._completed_cycles += 1
                    self._log_cycle("completed")
                    # Automatically start next cycle in hideout/town
                    self._begin_cycle_state()
                    self._set_state(AtlasState.FIND_MAP_DEVICE, now, "next_cycle_ready")
                    return AtlasDecision(
                        state=self._state,
                        action="start_next_cycle",
                        reward_event=ev,
                        cleanup_plan={"stash": stashed, "sell": sold, "protect": protected},
                    )
                return AtlasDecision(
                    state=self._state,
                    action="execute_cleanup",
                    cleanup_plan={"stash": stashed, "sell": sold, "protect": protected},
                )

            return AtlasDecision(state=self._state)

    def _record_retry(self, now: float, reason: str) -> AtlasDecision:
        self._stage_retries += 1
        self._last_reason = reason
        if self._stage_retries >= self.max_retries:
            ev = self.scorer.penalize("retry_loop", PENALTY_RETRY_LOOP, reason)
            self._last_event = ev.event
            self._set_state(AtlasState.STOPPED, now, f"max_retries:{reason}")
            self._log_cycle("retry_stopped")
            return AtlasDecision(state=self._state, blocked_reason=f"max_retries:{reason}", reward_event=ev)
        return AtlasDecision(state=self._state, blocked_reason=reason)
