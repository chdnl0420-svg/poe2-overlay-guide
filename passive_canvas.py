"""POE2 패시브 트리 투명 좌표변환 오버레이 캔버스 (메모리 읽기/후킹 없음)."""
from __future__ import annotations

from collections import deque
import ctypes
from ctypes import wintypes
import json
import math
from pathlib import Path
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple

from PySide6 import QtCore, QtGui, QtWidgets

from win_utils import (
    WindowRectInfo,
    get_window_rect_physical,
    set_window_click_through,
    set_window_rect_physical,
)

# POE2 실제 패시브 창 스크린샷 실측 기준 기본 레인저 시작점(50459) 비율 및 1080p 기본 줌 스케일
# Ranger(50459) ↔ 첫 인접 노드(56651/13828) 거리 ≈ 261.2 → 70px / 261.2 ≈ 0.27
DEFAULT_ORIGIN_X_RATIO = 0.265
DEFAULT_ORIGIN_Y_RATIO = 0.43
DEFAULT_SCALE = 0.27
MIN_VALID_SCALE = 0.12

IS_WINDOWS = sys.platform == "win32"
VK_LBUTTON = 0x01
WH_MOUSE_LL = 14
WM_MOUSEWHEEL = 0x020A
WM_QUIT = 0x0012


def apply_cursor_zoom(
    origin_x: float,
    origin_y: float,
    scale: float,
    cursor_x: float,
    cursor_y: float,
    wheel_steps: float,
    zoom_factor: float = 1.12,
    min_scale: float = 0.08,
    max_scale: float = 1.20,
) -> Tuple[float, float, float]:
    """커서 위치(cursor_x, cursor_y)를 고정점으로 삼아 줌 스케일과 원점을 함께 갱신합니다."""
    cur_scale = float(scale) if scale and scale > 0 else DEFAULT_SCALE
    new_scale = cur_scale * (float(zoom_factor) ** float(wheel_steps))
    new_scale = max(float(min_scale), min(float(max_scale), new_scale))
    ratio = new_scale / cur_scale
    new_origin_x = float(cursor_x) - (float(cursor_x) - float(origin_x)) * ratio
    new_origin_y = float(cursor_y) - (float(cursor_y) - float(origin_y)) * ratio
    return new_origin_x, new_origin_y, new_scale


class _MSLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("pt", wintypes.POINT),
        ("mouseData", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _ReadOnlyWheelListener:
    """읽기 전용 WH_MOUSE_LL 패스스루 휠 감지기 (게임 입력을 절대 차단하지 않음)."""

    def __init__(self) -> None:
        self.events: deque[Tuple[int, int, float]] = deque(maxlen=64)
        self._thread: Optional[threading.Thread] = None
        self._thread_id: int = 0
        self._hook: int = 0
        self._running = False
        self._proc_ref: Any = None

    def start(self) -> None:
        if not IS_WINDOWS or self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if IS_WINDOWS and self._thread_id:
            try:
                ctypes.windll.user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
            except Exception:
                pass

    def drain(self) -> List[Tuple[int, int, float]]:
        out: List[Tuple[int, int, float]] = []
        while self.events:
            try:
                out.append(self.events.popleft())
            except IndexError:
                break
        return out

    def _run_loop(self) -> None:
        try:
            user32 = ctypes.windll.user32
            kernel32 = ctypes.windll.kernel32
            self._thread_id = int(kernel32.GetCurrentThreadId())

            hook_proc_t = ctypes.WINFUNCTYPE(
                ctypes.c_ssize_t,
                ctypes.c_int,
                wintypes.WPARAM,
                wintypes.LPARAM,
            )
            user32.SetWindowsHookExW.argtypes = [
                ctypes.c_int,
                hook_proc_t,
                wintypes.HINSTANCE,
                wintypes.DWORD,
            ]
            user32.SetWindowsHookExW.restype = wintypes.HHOOK
            user32.CallNextHookEx.argtypes = [
                wintypes.HHOOK,
                ctypes.c_int,
                wintypes.WPARAM,
                wintypes.LPARAM,
            ]
            user32.CallNextHookEx.restype = ctypes.c_ssize_t
            user32.UnhookWindowsHookEx.argtypes = [wintypes.HHOOK]
            user32.UnhookWindowsHookEx.restype = wintypes.BOOL

            def _low_level_proc(n_code: int, w_param: int, l_param: int) -> int:
                if n_code >= 0 and int(w_param) == WM_MOUSEWHEEL and l_param:
                    try:
                        info = ctypes.cast(l_param, ctypes.POINTER(_MSLLHOOKSTRUCT)).contents
                        raw_delta = ctypes.c_short((int(info.mouseData) >> 16) & 0xFFFF).value
                        if raw_delta != 0:
                            self.events.append((int(info.pt.x), int(info.pt.y), raw_delta / 120.0))
                    except Exception:
                        pass
                # 무조건 즉시 다음 훅으로 전달 (패스스루 — 입력 차단 절대 없음)
                return int(user32.CallNextHookEx(None, n_code, w_param, l_param))

            self._proc_ref = hook_proc_t(_low_level_proc)
            hook = user32.SetWindowsHookExW(WH_MOUSE_LL, self._proc_ref, None, 0)
            if not hook:
                return
            self._hook = int(hook)

            msg = wintypes.MSG()
            while self._running:
                rc = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if rc <= 0:
                    break
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        except Exception:
            pass
        finally:
            if self._hook:
                try:
                    ctypes.windll.user32.UnhookWindowsHookEx(wintypes.HHOOK(self._hook))
                except Exception:
                    pass
                self._hook = 0
            self._running = False


def is_passive_tree_screen_open(poe_rect: Optional[WindowRectInfo]) -> bool:
    """메모리 읽기 없이 순수 PySide6 화면 캡처로 POE2 '패시브 스킬' 창 열림 여부를 감지합니다.

    관리자 권한(Elevated) POE2에서도 UIPI 영향 없이 100% 동작합니다.
    """
    if not poe_rect or poe_rect.is_minimized or poe_rect.width < 400 or poe_rect.height < 300:
        return False
    try:
        screens = QtGui.QGuiApplication.screens()
        if not screens:
            return False
        best_scr = QtGui.QGuiApplication.primaryScreen() or screens[0]
        cx = (poe_rect.left + poe_rect.right) // 2
        cy = (poe_rect.top + poe_rect.bottom) // 2
        for scr in screens:
            dpr = scr.devicePixelRatio()
            g = scr.geometry()
            px_l, px_t = g.left(), g.top()
            px_r = px_l + int(round(g.width() * dpr))
            px_b = px_t + int(round(g.height() * dpr))
            if px_l <= cx <= px_r and px_t <= cy <= px_b:
                best_scr = scr
                break

        dpr = best_scr.devicePixelRatio()
        sg = best_scr.geometry()
        lx = int(round((poe_rect.left - sg.left()) / dpr))
        ly = int(round((poe_rect.top - sg.top()) / dpr))
        lw = max(10, int(round(poe_rect.width / dpr)))
        lh = max(10, int(round(poe_rect.height / dpr)))

        # 상단 14% 띠 영역만 초경량 캡처
        cap_h = max(20, int(lh * 0.14))
        pm = best_scr.grabWindow(0, lx, ly, lw, cap_h)
        if pm.isNull():
            return False
        img = pm.toImage()
        iw, ih = img.width(), img.height()
        if iw < 100 or ih < 16:
            return False

        def _sample_region(x0f: float, x1f: float, y0f: float, y1f: float, step: int = 3):
            x0, x1 = int(iw * x0f), int(iw * x1f)
            y0, y1 = int(ih * y0f / 0.14), int(ih * y1f / 0.14)
            x1 = min(iw, max(x0 + 1, x1))
            y1 = min(ih, max(y0 + 1, y1))
            tot = gold = red = dark = 0
            for y in range(y0, y1, step):
                for x in range(x0, x1, step):
                    c = img.pixelColor(x, y)
                    r, g_, b = c.red(), c.green(), c.blue()
                    tot += 1
                    if r >= 120 and g_ >= 85 and b <= 115 and (r - b) >= 28:
                        gold += 1
                    if r >= 95 and g_ <= 65 and b <= 65 and (r - g_) >= 35:
                        red += 1
                    if r <= 55 and g_ <= 55 and b <= 65:
                        dark += 1
            denom = max(1, tot)
            return gold / denom, red / denom, dark / denom

        # 1) 상단 중앙 황금색 '패시브 스킬' 배너 + 어두운 헤더
        c_gold, _, c_dark = _sample_region(0.40, 0.60, 0.015, 0.095, step=3)
        if c_gold < 0.035 or c_dark < 0.30:
            return False

        # 2) 오른쪽 붉은 닫기(X) 버튼 (x: 61%~66%)
        _, x_red, _ = _sample_region(0.61, 0.66, 0.015, 0.095, step=2)
        if x_red < 0.008:
            return False

        # 3) 우상단 검색창/스킬 포인트 어두운 패널 (x: 84%~99%)
        _, _, r_dark = _sample_region(0.84, 0.99, 0.015, 0.130, step=4)
        if r_dark < 0.50:
            return False

        return True
    except Exception:
        return False


def tree_to_screen(
    rx: float,
    ry: float,
    origin_x: float,
    origin_y: float,
    scale: float,
    poe_height: float,
) -> Tuple[float, float]:
    """레인저 원점 기준 상대 좌표 (rx, ry)를 POE2 화면 좌표 (sx, sy)로 변환합니다."""
    factor = float(scale) * (float(poe_height) / 1080.0)
    sx = float(origin_x) + float(rx) * factor
    sy = float(origin_y) + float(ry) * factor
    return sx, sy


# 외부 JSON(passive_tree_layout.json / all_passive_coords.json) 미존재 시 내장 폴백 트리
FALLBACK_TREE_LAYOUT: Dict[str, Any] = {
    "nodes": [
        {"id": "ranger_start", "name_ko": "레인저 시작점", "name_en": "Ranger Start", "rx": 0, "ry": 0, "kind": "origin"},
        {"id": "honed_instincts", "name_ko": "연마된 본능", "name_en": "Honed Instincts", "rx": 115, "ry": -55, "kind": "notable"},
        {"id": "flow_like_water", "name_ko": "흐르는 물처럼", "name_en": "Flow Like Water", "rx": 220, "ry": -110, "kind": "notable"},
        {"id": "clean_shot", "name_ko": "깔끔한 사격", "name_en": "Clean Shot", "rx": 145, "ry": 65, "kind": "notable"},
        {"id": "lightning_cluster", "name_ko": "감전/번개 피해", "name_en": "Lightning / Shock Nodes", "rx": 260, "ry": 115, "kind": "notable"},
        {"id": "cold_heart", "name_ko": "혹한의 손길", "name_en": "Heart of Ice", "rx": 310, "ry": -45, "kind": "notable"},
        {"id": "freeze_buildup", "name_ko": "동결 축적", "name_en": "Endless Blizzard", "rx": 410, "ry": -105, "kind": "notable"},
        {"id": "master_fletching", "name_ko": "화살 제작의 대가", "name_en": "Master Fletching", "rx": 340, "ry": 70, "kind": "notable"},
        {"id": "deadly_force", "name_ko": "치명타 확률 & 배율", "name_en": "Deadly Force", "rx": 445, "ry": 35, "kind": "notable"},
        {"id": "subterfuge_mask", "name_ko": "교묘한 가면", "name_en": "Subterfuge Mask", "rx": 290, "ry": -195, "kind": "notable"},
        {"id": "spectral_ward", "name_ko": "스펙트럴 수호", "name_en": "Spectral Ward", "rx": 395, "ry": -220, "kind": "notable"},
    ],
    "edges": [
        ["ranger_start", "honed_instincts"],
        ["honed_instincts", "flow_like_water"],
        ["ranger_start", "clean_shot"],
        ["clean_shot", "lightning_cluster"],
        ["honed_instincts", "cold_heart"],
        ["cold_heart", "freeze_buildup"],
        ["clean_shot", "master_fletching"],
        ["master_fletching", "deadly_force"],
        ["flow_like_water", "subterfuge_mask"],
        ["subterfuge_mask", "spectral_ward"],
    ],
}


def _norm(text: str) -> str:
    return "".join(ch.lower() for ch in (text or "") if ch.isalnum() or "\uac00" <= ch <= "\ud7a3")


def load_passive_tree_layout(data_dir: Path) -> Dict[str, Any]:
    """data/passive_tree_layout.json 및 data/all_passive_coords.json을 유연하게 로드합니다."""
    nodes_by_id: Dict[str, Dict[str, Any]] = {}
    edges: List[Tuple[str, str]] = []
    stage_routes: Dict[str, Any] = {}

    def _ingest_nodes(raw_nodes: Any) -> None:
        if isinstance(raw_nodes, list):
            for idx, item in enumerate(raw_nodes):
                if not isinstance(item, dict):
                    continue
                nid = str(item.get("id", f"n_{idx}"))
                rx = item.get("rx", item.get("x", 0.0))
                ry = item.get("ry", item.get("y", 0.0))
                nodes_by_id[nid] = {
                    "id": nid,
                    "name_ko": str(item.get("name_ko", item.get("name", nid))),
                    "name_en": str(item.get("name_en", item.get("en", ""))),
                    "rx": float(rx),
                    "ry": float(ry),
                    "kind": str(item.get("kind", item.get("type", "small"))),
                }
        elif isinstance(raw_nodes, dict):
            for nid, item in raw_nodes.items():
                if not isinstance(item, dict):
                    continue
                rx = item.get("rx", item.get("x", 0.0))
                ry = item.get("ry", item.get("y", 0.0))
                nodes_by_id[str(nid)] = {
                    "id": str(nid),
                    "name_ko": str(item.get("name_ko", item.get("name", nid))),
                    "name_en": str(item.get("name_en", item.get("en", ""))),
                    "rx": float(rx),
                    "ry": float(ry),
                    "kind": str(item.get("kind", item.get("type", "small"))),
                }

    def _ingest_edges(raw_edges: Any) -> None:
        if not isinstance(raw_edges, list):
            return
        for e in raw_edges:
            if isinstance(e, (list, tuple)) and len(e) >= 2:
                edges.append((str(e[0]), str(e[1])))
            elif isinstance(e, dict):
                a = e.get("from", e.get("source", e.get("a")))
                b = e.get("to", e.get("target", e.get("b")))
                if a is not None and b is not None:
                    edges.append((str(a), str(b)))

    loaded_any = False
    for fname in ("all_passive_coords.json", "passive_tree_layout.json"):
        fpath = data_dir / fname
        if not fpath.is_file():
            continue
        try:
            raw = json.loads(fpath.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                if "nodes" in raw:
                    _ingest_nodes(raw["nodes"])
                    loaded_any = True
                if "edges" in raw:
                    _ingest_edges(raw["edges"])
                if "stage_overlays" in raw and isinstance(raw["stage_overlays"], dict):
                    stage_routes.update(raw["stage_overlays"])
                elif "stages" in raw and isinstance(raw["stages"], dict):
                    stage_routes.update(raw["stages"])
                elif "stage_routes" in raw and isinstance(raw["stage_routes"], dict):
                    stage_routes.update(raw["stage_routes"])
        except Exception:
            continue

    if not loaded_any or not nodes_by_id:
        _ingest_nodes(FALLBACK_TREE_LAYOUT["nodes"])
        _ingest_edges(FALLBACK_TREE_LAYOUT["edges"])

    # 중복 엣지 제거
    unique_edges = list(dict.fromkeys(edges))
    return {
        "nodes": nodes_by_id,
        "edges": unique_edges,
        "stage_routes": stage_routes,
        "from_external": loaded_any,
    }


class PassiveTreeOverlayCanvas(QtWidgets.QWidget):
    """POE2 창 위에 투명하게 겹쳐 패시브 경로·리스펙 노드를 그리는 클릭통과 캔버스."""

    calibration_saved = QtCore.Signal(dict)
    closed_by_user = QtCore.Signal()

    def __init__(self, data_dir: Path, calibration: Optional[Dict[str, Any]] = None) -> None:
        super().__init__()
        self.data_dir = data_dir
        self.layout_data = load_passive_tree_layout(data_dir)

        cal = calibration or {}
        self.origin_dx: float = float(cal.get("dx", 0.0))
        self.origin_dy: float = float(cal.get("dy", 0.0))
        raw_scale = float(cal.get("scale", DEFAULT_SCALE))
        # 구버전 잔재(< 0.12, 예: 0.045) 또는 구 기본값(1.0, dx=0, dy=0)이면 실측 기본 스케일(0.27)로 보정
        if raw_scale < MIN_VALID_SCALE or (
            abs(raw_scale - 1.0) < 1e-6 and self.origin_dx == 0.0 and self.origin_dy == 0.0
        ):
            raw_scale = DEFAULT_SCALE
        self.scale: float = raw_scale

        # 실시간 패닝/줌 동기화 오프셋 (패시브 창 새로 열릴 때마다 0/1.0 리셋)
        self._live_pan_x: float = 0.0
        self._live_pan_y: float = 0.0
        self._live_zoom_mul: float = 1.0
        self._pan_last_cursor: Optional[Tuple[int, int]] = None
        self._wheel_listener = _ReadOnlyWheelListener()

        self.show_bg_tree: bool = True
        self.calibration_mode: bool = False
        self._drag_last: Optional[QtCore.QPointF] = None
        self._pulse_phase: float = 0.0

        # 현재 단계 하이라이트 대상 노드 ID 집합
        self.stage_title: str = ""
        self.taken_ids: set[str] = set()
        self.next_ids: set[str] = set()
        self.remove_ids: set[str] = set()
        self.add_ids: set[str] = set()

        self._setup_window()
        self._build_calibration_hud()

        self._pulse_timer = QtCore.QTimer(self)
        self._pulse_timer.timeout.connect(self._tick_pulse)
        self._pulse_timer.start(60)

        # 16ms(~60fps) 실시간 드래그 패닝 + 휠 줌 동기화 타이머
        self._sync_timer = QtCore.QTimer(self)
        self._sync_timer.timeout.connect(self._poll_live_pan_and_zoom)
        self._sync_timer.start(16)

    def _setup_window(self) -> None:
        self.setWindowTitle("POE2 패시브 트리 투명 오버레이")
        self.setWindowFlags(
            QtCore.Qt.WindowType.FramelessWindowHint
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.Tool
        )
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setGeometry(0, 0, 1920, 1080)

    def _build_calibration_hud(self) -> None:
        self.cal_bar = QtWidgets.QFrame(self)
        self.cal_bar.setStyleSheet(
            "QFrame { background-color: rgba(13, 20, 32, 235); border: 1.5px solid #5FD3FF; border-radius: 8px; }"
            "QLabel { color: #E6F6FF; font-family: 'Malgun Gothic'; font-size: 12px; font-weight: bold; }"
            "QPushButton { background-color: #1D3B54; color: #FFFFFF; border: 1px solid #5FD3FF; "
            "border-radius: 5px; padding: 4px 10px; font-family: 'Malgun Gothic'; font-size: 12px; font-weight: bold; }"
            "QPushButton:hover { background-color: #295273; }"
        )
        lay = QtWidgets.QHBoxLayout(self.cal_bar)
        lay.setContentsMargins(12, 6, 12, 6)
        lay.setSpacing(8)

        self.lbl_cal_info = QtWidgets.QLabel(
            "🎯 좌표 맞추기 모드 — 드래그: 원점 이동 | 마우스 휠: 줌 조절"
        )
        lay.addWidget(self.lbl_cal_info)

        btn_reset = QtWidgets.QPushButton("초기화")
        btn_reset.clicked.connect(self._reset_calibration)
        lay.addWidget(btn_reset)

        btn_bg = QtWidgets.QPushButton("배경 트리 토글")
        btn_bg.clicked.connect(self._toggle_bg_tree)
        lay.addWidget(btn_bg)

        btn_save = QtWidgets.QPushButton("저장 및 잠금 (Alt+P)")
        btn_save.setStyleSheet(
            "background-color: #185B4A; border: 1px solid #4CE0B3; color: #FFFFFF; padding: 4px 12px; border-radius: 5px;"
        )
        btn_save.clicked.connect(lambda: self.set_calibration_mode(False, save=True))
        lay.addWidget(btn_save)

        self.cal_bar.adjustSize()
        self.cal_bar.setVisible(False)

    def reload_layout(self) -> None:
        self.layout_data = load_passive_tree_layout(self.data_dir)
        self.update()

    def sync_to_target_rect(self, poe_rect: Optional[WindowRectInfo]) -> None:
        if poe_rect and not poe_rect.is_minimized and poe_rect.width >= 200 and poe_rect.height >= 200:
            hwnd = int(self.winId())
            cur = get_window_rect_physical(hwnd)
            target = (poe_rect.left, poe_rect.top, poe_rect.right, poe_rect.bottom)
            if cur != target:
                if not set_window_rect_physical(hwnd, poe_rect.left, poe_rect.top, poe_rect.width, poe_rect.height):
                    self.setGeometry(poe_rect.left, poe_rect.top, poe_rect.width, poe_rect.height)
        else:
            screen = QtGui.QGuiApplication.primaryScreen()
            if screen:
                g = screen.geometry()
                if self.geometry() != g:
                    self.setGeometry(g)
        self._position_cal_bar()

    def _position_cal_bar(self) -> None:
        self.cal_bar.adjustSize()
        x = max(12, (self.width() - self.cal_bar.width()) // 2)
        self.cal_bar.move(x, 18)

    def set_stage_highlights(
        self,
        stage: Dict[str, Any],
        checked_names: Optional[set[str]] = None,
    ) -> None:
        """현재 패시브 단계(passive_progression.json)를 캔버스 노드에 매칭합니다."""
        self.stage_title = str(stage.get("title", ""))
        self.taken_ids.clear()
        self.next_ids.clear()
        self.remove_ids.clear()
        self.add_ids.clear()

        nodes = self.layout_data.get("nodes", {})
        checked_norm = {_norm(x) for x in (checked_names or set())}

        # 1) stage_overlays / stage_routes에 명시적 ID 목록이 있으면 우선 적용
        stage_id = str(stage.get("id", ""))
        route_cfg = self.layout_data.get("stage_routes", {}).get(stage_id)
        if isinstance(route_cfg, dict):
            self.taken_ids.update(str(x) for x in route_cfg.get("taken", []))
            self.taken_ids.update(str(x) for x in route_cfg.get("active_path", []))
            self.next_ids.update(str(x) for x in route_cfg.get("take_next", []))
            self.next_ids.update(str(x) for x in route_cfg.get("next_nodes", []))
            self.remove_ids.update(str(x) for x in route_cfg.get("respec_remove", []))
            self.add_ids.update(str(x) for x in route_cfg.get("respec_add", []))

        # 2) 이름 매칭으로 보조 매핑 (한글/영문 부분 포함 허용)
        def _match_node_list(items: List[Dict[str, Any]]) -> List[str]:
            found: List[str] = []
            for it in items:
                ko = _norm(it.get("name_ko", ""))
                en = _norm(it.get("name_en", ""))
                for nid, nd in nodes.items():
                    nko = _norm(nd.get("name_ko", ""))
                    nen = _norm(nd.get("name_en", ""))
                    if (ko and nko and (ko in nko or nko in ko)) or (en and nen and (en in nen or nen in en)):
                        found.append(nid)
                        break
            return found

        for nid in _match_node_list(stage.get("take_next", [])):
            nd = nodes.get(nid, {})
            if _norm(nd.get("name_ko", "")) in checked_norm or _norm(nd.get("name_en", "")) in checked_norm:
                self.taken_ids.add(nid)
            else:
                self.next_ids.add(nid)

        for nid in _match_node_list(stage.get("respec_remove", [])):
            self.remove_ids.add(nid)

        for nid in _match_node_list(stage.get("respec_add", [])):
            self.add_ids.add(nid)

        # 시작점 노드는 항상 진행 경로 기점으로 포함
        for nid, nd in nodes.items():
            if nd.get("kind") == "origin" or "start" in nid.lower():
                self.taken_ids.add(nid)

        self.update()

    def open_overlay(self, poe_rect: Optional[WindowRectInfo], calibrate: bool = False) -> None:
        was_visible = self.isVisible()
        self.sync_to_target_rect(poe_rect)
        if not was_visible:
            self._live_pan_x = 0.0
            self._live_pan_y = 0.0
            self._live_zoom_mul = 1.0
            self._pan_last_cursor = None
            self._wheel_listener.drain()
            self._wheel_listener.start()
        self.show()
        self.raise_()
        self.set_calibration_mode(calibrate, save=False)

    def close_overlay(self) -> None:
        self.calibration_mode = False
        self.cal_bar.setVisible(False)
        self._pan_last_cursor = None
        self._wheel_listener.drain()
        self.hide()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._wheel_listener.stop()
        super().closeEvent(event)

    def set_calibration_mode(self, enabled: bool, save: bool = False) -> None:
        self.calibration_mode = enabled
        self.cal_bar.setVisible(enabled)
        self._position_cal_bar()
        # 정렬 모드일 때는 클릭 가능, 평소에는 완전 클릭 통과!
        set_window_click_through(int(self.winId()), not enabled)
        if save:
            self.calibration_saved.emit(
                {"dx": round(self.origin_dx, 1), "dy": round(self.origin_dy, 1), "scale": round(self.scale, 3)}
            )
        self.update()

    def _reset_calibration(self) -> None:
        self.origin_dx = 0.0
        self.origin_dy = 0.0
        self.scale = DEFAULT_SCALE
        self._live_pan_x = 0.0
        self._live_pan_y = 0.0
        self._live_zoom_mul = 1.0
        self.update()

    def _toggle_bg_tree(self) -> None:
        self.show_bg_tree = not self.show_bg_tree
        self.update()

    def _tick_pulse(self) -> None:
        if self.isVisible():
            self._pulse_phase = (self._pulse_phase + 0.14) % (2.0 * math.pi)
            self.update()

    def _poll_live_pan_and_zoom(self) -> None:
        """60fps 주기로 POE2 패시브 창의 좌클릭 드래그 패닝과 커서 중심 휠 줌을 1:1 동기화합니다."""
        if not IS_WINDOWS or not self.isVisible() or self.calibration_mode:
            self._pan_last_cursor = None
            self._wheel_listener.drain()
            return

        phys = get_window_rect_physical(int(self.winId()))
        if phys is None:
            return
        cl, ct, cr, cb = phys
        dpr = max(1.0, float(self.devicePixelRatioF()))
        changed = False

        # 1) 좌클릭 드래그 패닝 1:1 동기화
        try:
            user32 = ctypes.windll.user32
            lbtn_down = bool(user32.GetAsyncKeyState(VK_LBUTTON) & 0x8000)
            if lbtn_down:
                pt = wintypes.POINT()
                if user32.GetCursorPos(ctypes.byref(pt)):
                    px, py = int(pt.x), int(pt.y)
                    if cl <= px <= cr and ct <= py <= cb:
                        if self._pan_last_cursor is not None:
                            dx = px - self._pan_last_cursor[0]
                            dy = py - self._pan_last_cursor[1]
                            if dx != 0 or dy != 0:
                                self._live_pan_x += dx / dpr
                                self._live_pan_y += dy / dpr
                                changed = True
                        self._pan_last_cursor = (px, py)
                    else:
                        self._pan_last_cursor = None
            else:
                self._pan_last_cursor = None
        except Exception:
            self._pan_last_cursor = None

        # 2) 커서 중심 마우스 휠 줌 1:1 동기화
        wheel_events = self._wheel_listener.drain()
        if wheel_events:
            base_ox = self.width() * DEFAULT_ORIGIN_X_RATIO + self.origin_dx
            base_oy = self.height() * DEFAULT_ORIGIN_Y_RATIO + self.origin_dy
            eff_ox = base_ox + self._live_pan_x
            eff_oy = base_oy + self._live_pan_y
            eff_scale = max(0.05, self.scale * self._live_zoom_mul)

            for wx, wy, steps in wheel_events:
                if cl <= wx <= cr and ct <= wy <= cb:
                    cx = (wx - cl) / dpr
                    cy = (wy - ct) / dpr
                    eff_ox, eff_oy, eff_scale = apply_cursor_zoom(
                        eff_ox,
                        eff_oy,
                        eff_scale,
                        cx,
                        cy,
                        steps,
                    )
                    changed = True

            self._live_pan_x = eff_ox - base_ox
            self._live_pan_y = eff_oy - base_oy
            self._live_zoom_mul = eff_scale / max(0.01, self.scale)

        if changed:
            self.update()

    # ── 마우스 정렬 제어 (calibration_mode ON일 때만 수신) ────────
    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if self.calibration_mode and event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._drag_last = event.position()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self.calibration_mode and self._drag_last is not None:
            delta = event.position() - self._drag_last
            self._drag_last = event.position()
            self.origin_dx += delta.x()
            self.origin_dy += delta.y()
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._drag_last is not None:
            self._drag_last = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        if self.calibration_mode:
            step = 0.025 if event.angleDelta().y() > 0 else -0.025
            self.scale = max(0.05, min(3.0, self.scale + step))
            self.update()
            event.accept()
            return
        super().wheelEvent(event)

    # ── 투명 캔버스 렌더링 ─────────────────────────────────────────
    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        if self.calibration_mode:
            painter.fillRect(self.rect(), QtGui.QColor(8, 16, 28, 55))
            pen_border = QtGui.QPen(QtGui.QColor(95, 211, 255, 200), 2, QtCore.Qt.PenStyle.DashLine)
            painter.setPen(pen_border)
            painter.drawRect(self.rect().adjusted(2, 2, -2, -2))

        origin_x = self.width() * DEFAULT_ORIGIN_X_RATIO + self.origin_dx + self._live_pan_x
        origin_y = self.height() * DEFAULT_ORIGIN_Y_RATIO + self.origin_dy + self._live_pan_y
        eff_scale = max(0.05, self.scale * self._live_zoom_mul)
        poe_h = max(200.0, float(self.height()))

        nodes: Dict[str, Dict[str, Any]] = self.layout_data.get("nodes", {})
        edges: List[Tuple[str, str]] = self.layout_data.get("edges", [])

        # 화면 좌표 미리 계산 (뷰포트 밖 노드 빠른 판별)
        vw, vh = float(self.width()), float(self.height())
        margin = 60.0
        screen_pts: Dict[str, Tuple[float, float]] = {}
        in_view: set[str] = set()
        for nid, nd in nodes.items():
            sx, sy = tree_to_screen(nd["rx"], nd["ry"], origin_x, origin_y, eff_scale, poe_h)
            screen_pts[nid] = (sx, sy)
            if -margin <= sx <= vw + margin and -margin <= sy <= vh + margin:
                in_view.add(nid)

        # 1) 연결선 그리기 (둘 다 화면 밖이면 스킵)
        for a, b in edges:
            if a not in screen_pts or b not in screen_pts:
                continue
            if a not in in_view and b not in in_view:
                continue
            p1 = QtCore.QPointF(*screen_pts[a])
            p2 = QtCore.QPointF(*screen_pts[b])

            if a in self.remove_ids or b in self.remove_ids:
                pen = QtGui.QPen(QtGui.QColor(255, 93, 115, 225), 3.0, QtCore.Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.drawLine(p1, p2)
            elif a in self.add_ids or b in self.add_ids:
                painter.setPen(QtGui.QPen(QtGui.QColor(76, 224, 179, 90), 8.0))
                painter.drawLine(p1, p2)
                painter.setPen(QtGui.QPen(QtGui.QColor(92, 242, 196, 240), 3.0))
                painter.drawLine(p1, p2)
            elif a in self.next_ids or b in self.next_ids:
                painter.setPen(QtGui.QPen(QtGui.QColor(95, 211, 255, 90), 8.0))
                painter.drawLine(p1, p2)
                painter.setPen(QtGui.QPen(QtGui.QColor(126, 224, 255, 245), 3.2))
                painter.drawLine(p1, p2)
            elif a in self.taken_ids and b in self.taken_ids:
                painter.setPen(QtGui.QPen(QtGui.QColor(68, 196, 214, 165), 2.6))
                painter.drawLine(p1, p2)
            elif self.show_bg_tree:
                painter.setPen(QtGui.QPen(QtGui.QColor(150, 185, 220, 55), 1.4))
                painter.drawLine(p1, p2)

        pulse = 0.5 + 0.5 * math.sin(self._pulse_phase)
        font_lbl = QtGui.QFont("Malgun Gothic", 10, QtGui.QFont.Weight.Bold)
        painter.setFont(font_lbl)

        # 2) 노드 그리기 (화면 안쪽만 렌더링)
        for nid, nd in nodes.items():
            if nid not in in_view:
                continue
            sx, sy = screen_pts[nid]
            pt = QtCore.QPointF(sx, sy)
            name_ko = nd.get("name_ko", nid)

            if nid in self.remove_ids:
                painter.setBrush(QtGui.QColor(60, 18, 28, 215))
                painter.setPen(QtGui.QPen(QtGui.QColor(255, 93, 115, 245), 2.5, QtCore.Qt.PenStyle.DashLine))
                painter.drawEllipse(pt, 14, 14)
                # X 마크
                painter.setPen(QtGui.QPen(QtGui.QColor(255, 130, 145, 255), 2.6))
                painter.drawLine(QtCore.QPointF(sx - 5, sy - 5), QtCore.QPointF(sx + 5, sy + 5))
                painter.drawLine(QtCore.QPointF(sx + 5, sy - 5), QtCore.QPointF(sx - 5, sy + 5))
                self._draw_label_pill(painter, sx, sy - 22, f"✕ 빼기: {name_ko}", QtGui.QColor(255, 125, 142))

            elif nid in self.add_ids:
                r_pulse = 15 + 5 * pulse
                painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                painter.setPen(QtGui.QPen(QtGui.QColor(76, 224, 179, int(110 + 110 * pulse)), 2.5))
                painter.drawEllipse(pt, r_pulse, r_pulse)
                painter.setBrush(QtGui.QColor(16, 52, 46, 225))
                painter.setPen(QtGui.QPen(QtGui.QColor(92, 242, 196, 250), 2.5))
                painter.drawEllipse(pt, 12, 12)
                # + 마크
                painter.setPen(QtGui.QPen(QtGui.QColor(220, 255, 245, 255), 2.4))
                painter.drawLine(QtCore.QPointF(sx - 5, sy), QtCore.QPointF(sx + 5, sy))
                painter.drawLine(QtCore.QPointF(sx, sy - 5), QtCore.QPointF(sx, sy + 5))
                self._draw_label_pill(painter, sx, sy - 22, f"+ 새로찍기: {name_ko}", QtGui.QColor(92, 242, 196))

            elif nid in self.next_ids:
                r_pulse = 15 + 6 * pulse
                painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                painter.setPen(QtGui.QPen(QtGui.QColor(95, 211, 255, int(110 + 120 * pulse)), 2.8))
                painter.drawEllipse(pt, r_pulse, r_pulse)
                painter.setBrush(QtGui.QColor(18, 44, 68, 225))
                painter.setPen(QtGui.QPen(QtGui.QColor(126, 224, 255, 255), 2.6))
                painter.drawEllipse(pt, 11, 11)
                self._draw_label_pill(painter, sx, sy - 22, f"★ {name_ko}", QtGui.QColor(126, 224, 255))

            elif nid in self.taken_ids:
                painter.setBrush(QtGui.QColor(24, 66, 82, 200))
                painter.setPen(QtGui.QPen(QtGui.QColor(92, 212, 226, 210), 2.0))
                painter.drawEllipse(pt, 9, 9)
                if self.calibration_mode and nd.get("kind") == "origin":
                    self._draw_label_pill(painter, sx, sy + 24, "★ 레인저 시작점 (원점)", QtGui.QColor(242, 210, 122))

            elif self.show_bg_tree:
                painter.setBrush(QtGui.QColor(120, 155, 195, 70))
                painter.setPen(QtCore.Qt.PenStyle.NoPen)
                painter.drawEllipse(pt, 4.5, 4.5)

        # 상단 클릭통과 안내 배지 (정렬 모드가 아닐 때)
        if not self.calibration_mode:
            top_txt = "❄️ 패시브 가이드 활성 · 파란선: 다음 찍을 노드 · 빨간✕→초록+: 리스펙 · Alt+P: 위치 미세조정"
            self._draw_label_pill(painter, self.width() / 2.0, 26.0, top_txt, QtGui.QColor(150, 232, 255))

        # 하단 소형 범례 배지
        legend_txt = f"🗺️ {self.stage_title or '패시브 가이드'}  |  Alt+P: 드래그·휠 미세조정  |  패시브 창 닫으면 자동 숨김"
        self._draw_label_pill(painter, self.width() / 2.0, self.height() - 28, legend_txt, QtGui.QColor(168, 226, 255))

    def _draw_label_pill(
        self,
        painter: QtGui.QPainter,
        cx: float,
        cy: float,
        text: str,
        fg: QtGui.QColor,
    ) -> None:
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(text)
        th = fm.height()
        rect = QtCore.QRectF(cx - tw / 2.0 - 8, cy - th / 2.0 - 3, tw + 16, th + 6)
        painter.setBrush(QtGui.QColor(10, 16, 26, 215))
        painter.setPen(QtGui.QPen(fg, 1.2))
        painter.drawRoundedRect(rect, 5, 5)
        painter.setPen(fg)
        painter.drawText(rect, QtCore.Qt.AlignmentFlag.AlignCenter, text)
