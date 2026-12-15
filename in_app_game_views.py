"""실제 POE2 인게임 UI와 동일한 다크·황금 석판 테마의 인앱 시각 위젯 3종.

- InAppPassiveTreeWidget: 앱 내 인터랙티브 패시브 스킬트리 (드래그 패닝 · 휠 줌 · 클릭 체크 · 순서 번호 · 공식 한글 툴팁)
- InAppSkillGuideWidget: 실제 POE2 스킬(G) 5소켓 행 + 젬 가공(활) 7행 23개 카드 그리드 + 정신력 스킬 젬 TOP 3
- InAppEquipmentPaperdollWidget: 실제 POE2 소지품창 10슬롯 2D 종이인형(Paperdoll) 장비 추천/장착 현황
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from PySide6 import QtCore, QtGui, QtWidgets

from gem_cutting_overlay import (
    BOW_GEM_GRID,
    get_recommended_bow_gems,
    get_recommended_spirit_gems,
    get_skill_links_guide,
)
from passive_canvas import compute_unallocated_node_order


def _resolve_data_file(filename: str) -> Path:
    candidates = [
        Path(__file__).resolve().parent / "data" / filename,
        Path(sys.executable).resolve().parent / "data" / filename,
    ]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "data" / filename)
    for p in candidates:
        if p.is_file():
            return p
    return candidates[0]


# 단계 순서 (레벨별 추천 패시브 목표 자동 필터용)
_STAGE_LEVEL_CUTOFFS: List[Tuple[str, int]] = [
    ("stage1_act1_2_lightning", 1),
    ("stage2_act3_iceshot_swap", 14),
    ("stage3_act4_6_freeze_crit", 36),
    ("stage4_early_mapping_noncrit", 56),
    ("stage5_endgame_crit_hybrid_swap", 72),
    ("stage6_highend_onebutton", 85),
]


# ── 1. 인앱 패시브 스킬트리 ─────────────────────────────────────────────
class _PassiveTreeCanvas(QtWidgets.QWidget):
    """실제 POE2 패시브 트리 좌표를 앱 안에 렌더링하는 인터랙티브 2D 캔버스."""

    node_clicked = QtCore.Signal(str)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(420)
        self.setMouseTracking(True)
        self.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)

        self.nodes_dict: Dict[str, Dict[str, Any]] = {}
        self.edges: List[Tuple[str, str]] = []
        self.origin_id: str = "50459"

        self.allocated_ids: Set[str] = set()
        self.target_ids: Set[str] = set()
        self.remove_ids: Set[str] = set()
        self.unallocated_order: Dict[str, int] = {}
        self.search_match_ids: Set[str] = set()

        self.zoom: float = 0.08
        self.pan_x: float = 0.0
        self.pan_y: float = 0.0
        self._origin_x: float = 0.0
        self._origin_y: float = 0.0

        self._dragging: bool = False
        self._drag_moved: bool = False
        self._press_pos: QtCore.QPointF = QtCore.QPointF()
        self._last_pos: QtCore.QPointF = QtCore.QPointF()
        self._hovered_id: Optional[str] = None
        self._hover_pos: QtCore.QPointF = QtCore.QPointF()

    def load_layout(self, layout_data: Dict[str, Any]) -> None:
        self.nodes_dict.clear()
        self.edges.clear()
        self.origin_id = str(layout_data.get("origin_node_id", "50459"))
        for n in layout_data.get("nodes", []):
            nid = str(n.get("id", ""))
            if not nid:
                continue
            self.nodes_dict[nid] = dict(n)
        for e in layout_data.get("edges", []):
            if isinstance(e, (list, tuple)) and len(e) >= 2:
                self.edges.append((str(e[0]), str(e[1])))
        if self.origin_id in self.nodes_dict:
            self._origin_x = float(self.nodes_dict[self.origin_id].get("x", 0.0))
            self._origin_y = float(self.nodes_dict[self.origin_id].get("y", 0.0))
        self.fit_to_tree()

    def _world_to_screen(self, wx: float, wy: float) -> Tuple[float, float]:
        cx = self.width() * 0.5
        cy = self.height() * 0.5
        sx = cx + (wx - self._origin_x) * self.zoom + self.pan_x
        sy = cy + (wy - self._origin_y) * self.zoom + self.pan_y
        return sx, sy

    def fit_to_tree(self) -> None:
        if not self.nodes_dict:
            return
        xs = [float(n.get("x", 0.0)) for n in self.nodes_dict.values()]
        ys = [float(n.get("y", 0.0)) for n in self.nodes_dict.values()]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        span_x = max(100.0, max_x - min_x)
        span_y = max(100.0, max_y - min_y)
        w = max(320.0, float(self.width() or 700))
        h = max(320.0, float(self.height() or 460))
        self.zoom = max(0.03, min(0.35, min((w - 80.0) / span_x, (h - 80.0) / span_y)))
        mid_x = (min_x + max_x) * 0.5
        mid_y = (min_y + max_y) * 0.5
        self.pan_x = -(mid_x - self._origin_x) * self.zoom
        self.pan_y = -(mid_y - self._origin_y) * self.zoom
        self.update()

    def focus_node(self, node_id: str) -> None:
        nd = self.nodes_dict.get(node_id)
        if not nd:
            return
        wx = float(nd.get("x", 0.0))
        wy = float(nd.get("y", 0.0))
        self.zoom = max(self.zoom, 0.14)
        self.pan_x = -(wx - self._origin_x) * self.zoom
        self.pan_y = -(wy - self._origin_y) * self.zoom
        self.update()

    def _node_radius(self, kind: str) -> float:
        k = (kind or "small").lower()
        if k in ("start", "origin"):
            return 16.0
        if k == "notable":
            return 11.0
        if k == "jewel":
            return 10.0
        return 6.5

    def _hit_test(self, pos: QtCore.QPointF) -> Optional[str]:
        best_id: Optional[str] = None
        best_dist = 18.0
        px, py = pos.x(), pos.y()
        for nid, nd in self.nodes_dict.items():
            sx, sy = self._world_to_screen(float(nd.get("x", 0.0)), float(nd.get("y", 0.0)))
            r = self._node_radius(str(nd.get("kind", "small"))) + 5.0
            d = math.hypot(px - sx, py - sy)
            if d <= max(r, 11.0) and d < best_dist:
                best_dist = d
                best_id = nid
        return best_id

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else (1.0 / 1.15)
        old_zoom = self.zoom
        # 사용자 체감 기준 0.35x ~ 2.6x 범위 (월드 좌표 스케일 보정)
        new_zoom = max(0.025, min(0.45, old_zoom * factor))
        if abs(new_zoom - old_zoom) < 1e-6:
            return
        pos = event.position()
        cx = self.width() * 0.5
        cy = self.height() * 0.5
        rel_x = pos.x() - cx - self.pan_x
        rel_y = pos.y() - cy - self.pan_y
        ratio = new_zoom / old_zoom
        self.pan_x = pos.x() - cx - rel_x * ratio
        self.pan_y = pos.y() - cy - rel_y * ratio
        self.zoom = new_zoom
        event.accept()
        self.update()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._dragging = True
            self._drag_moved = False
            self._press_pos = event.position()
            self._last_pos = event.position()
            self.setCursor(QtCore.Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        pos = event.position()
        self._hover_pos = pos
        if self._dragging:
            dx = pos.x() - self._last_pos.x()
            dy = pos.y() - self._last_pos.y()
            if math.hypot(pos.x() - self._press_pos.x(), pos.y() - self._press_pos.y()) > 5.0:
                self._drag_moved = True
            self.pan_x += dx
            self.pan_y += dy
            self._last_pos = pos
            self.update()
            event.accept()
            return
        hit = self._hit_test(pos)
        if hit != self._hovered_id:
            self._hovered_id = hit
            self.setCursor(
                QtCore.Qt.CursorShape.PointingHandCursor
                if hit is not None
                else QtCore.Qt.CursorShape.OpenHandCursor
            )
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)
            if not self._drag_moved:
                hit = self._hit_test(event.position())
                if hit is not None and hit != self.origin_id:
                    self.node_clicked.emit(hit)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        rect = self.rect()
        # 다크 별자리 배경
        grad = QtGui.QRadialGradient(rect.center(), max(rect.width(), rect.height()) * 0.7)
        grad.setColorAt(0.0, QtGui.QColor("#0D1522"))
        grad.setColorAt(1.0, QtGui.QColor("#070B12"))
        painter.fillRect(rect, grad)
        painter.setPen(QtGui.QPen(QtGui.QColor("#8C6D38"), 1.5))
        painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), 8, 8)

        if not self.nodes_dict:
            painter.setPen(QtGui.QColor("#94A3B8"))
            painter.drawText(rect, QtCore.Qt.AlignmentFlag.AlignCenter, "패시브 트리 데이터를 불러오는 중...")
            return

        screen_pos: Dict[str, Tuple[float, float]] = {}
        for nid, nd in self.nodes_dict.items():
            screen_pos[nid] = self._world_to_screen(float(nd.get("x", 0.0)), float(nd.get("y", 0.0)))

        # 1) 연결선 (황금: 찍은 연결 / 하늘색: 추천 경로 / 어두운 회색: 기타)
        alloc_or_origin = self.allocated_ids | {self.origin_id}
        for u, v in self.edges:
            if u not in screen_pos or v not in screen_pos:
                continue
            x1, y1 = screen_pos[u]
            x2, y2 = screen_pos[v]
            if u in alloc_or_origin and v in alloc_or_origin:
                painter.setPen(QtGui.QPen(QtGui.QColor(246, 211, 101, 75), 6.0, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap))
                painter.drawLine(QtCore.QPointF(x1, y1), QtCore.QPointF(x2, y2))
                painter.setPen(QtGui.QPen(QtGui.QColor("#F6D365"), 2.8, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap))
                painter.drawLine(QtCore.QPointF(x1, y1), QtCore.QPointF(x2, y2))
            elif (u in self.target_ids or u in alloc_or_origin) and (v in self.target_ids or v in alloc_or_origin):
                painter.setPen(QtGui.QPen(QtGui.QColor(56, 189, 248, 130), 2.0))
                painter.drawLine(QtCore.QPointF(x1, y1), QtCore.QPointF(x2, y2))
            else:
                painter.setPen(QtGui.QPen(QtGui.QColor(71, 85, 105, 105), 1.2))
                painter.drawLine(QtCore.QPointF(x1, y1), QtCore.QPointF(x2, y2))

        # 2) 노드 렌더링
        font_badge = QtGui.QFont("Malgun Gothic", 7, QtGui.QFont.Weight.Bold)
        font_label = QtGui.QFont("Malgun Gothic", 8, QtGui.QFont.Weight.Bold)
        for nid, nd in self.nodes_dict.items():
            sx, sy = screen_pos[nid]
            if sx < -40 or sx > rect.width() + 40 or sy < -40 or sy > rect.height() + 40:
                continue
            kind = str(nd.get("kind", "small")).lower()
            r = self._node_radius(kind)
            is_origin = nid == self.origin_id or kind in ("start", "origin")
            is_alloc = nid in self.allocated_ids
            is_remove = nid in self.remove_ids
            order_num = self.unallocated_order.get(nid)
            is_search = nid in self.search_match_ids

            if is_search:
                painter.setPen(QtGui.QPen(QtGui.QColor("#FBBF24"), 3.0))
                painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QtCore.QPointF(sx, sy), r + 6.0, r + 6.0)

            if is_origin:
                painter.setPen(QtGui.QPen(QtGui.QColor("#F6D365"), 2.5))
                painter.setBrush(QtGui.QColor("#14532D"))
                painter.drawEllipse(QtCore.QPointF(sx, sy), r, r)
                painter.setFont(font_badge)
                painter.setPen(QtGui.QColor("#FEF08A"))
                painter.drawText(QtCore.QRectF(sx - r, sy - r, r * 2, r * 2), QtCore.Qt.AlignmentFlag.AlignCenter, "활")
            elif is_alloc:
                painter.setPen(QtGui.QPen(QtGui.QColor(246, 211, 101, 90), 5.0))
                painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QtCore.QPointF(sx, sy), r + 2.0, r + 2.0)
                painter.setPen(QtGui.QPen(QtGui.QColor("#F6D365"), 2.2))
                painter.setBrush(QtGui.QColor("#A16207"))
                painter.drawEllipse(QtCore.QPointF(sx, sy), r, r)
            elif is_remove:
                painter.setPen(QtGui.QPen(QtGui.QColor("#F87171"), 2.2))
                painter.setBrush(QtGui.QColor("#450A0A"))
                painter.drawEllipse(QtCore.QPointF(sx, sy), r, r)
                painter.setFont(font_badge)
                painter.setPen(QtGui.QColor("#FECACA"))
                painter.drawText(QtCore.QRectF(sx - r, sy - r, r * 2, r * 2), QtCore.Qt.AlignmentFlag.AlignCenter, "✕")
            elif order_num is not None:
                painter.setPen(QtGui.QPen(QtGui.QColor("#38BDF8"), 2.0))
                painter.setBrush(QtGui.QColor("#0C2438"))
                painter.drawEllipse(QtCore.QPointF(sx, sy), r, r)
                if order_num <= 99:
                    painter.setFont(font_badge)
                    painter.setPen(QtGui.QColor("#E0F2FE"))
                    painter.drawText(
                        QtCore.QRectF(sx - r - 4, sy - r - 4, (r + 4) * 2, (r + 4) * 2),
                        QtCore.Qt.AlignmentFlag.AlignCenter,
                        str(order_num),
                    )
            else:
                painter.setPen(QtGui.QPen(QtGui.QColor("#475569"), 1.2))
                painter.setBrush(QtGui.QColor("#111827"))
                painter.drawEllipse(QtCore.QPointF(sx, sy), r, r)

            # 주요 노드(notable/jewel) 이름 표기 (확대 시 또는 검색 일치 시)
            if kind in ("notable", "jewel") and (self.zoom >= 0.095 or is_search):
                painter.setFont(font_label)
                lbl = str(nd.get("name_ko", ""))
                painter.setPen(QtGui.QColor("#FDE68A") if is_alloc else QtGui.QColor("#CBD5E1"))
                painter.drawText(
                    QtCore.QRectF(sx - 60, sy + r + 2, 120, 16),
                    QtCore.Qt.AlignmentFlag.AlignHCenter | QtCore.Qt.AlignmentFlag.AlignTop,
                    lbl,
                )

        # 3) 호버 시 실제 게임 스타일 황금 테두리 툴팁
        if self._hovered_id and self._hovered_id in self.nodes_dict:
            nd = self.nodes_dict[self._hovered_id]
            name_ko = str(nd.get("name_ko", ""))
            kind_ko = {"notable": "주요 패시브", "jewel": "주얼 소켓", "origin": "시작점", "start": "시작점"}.get(
                str(nd.get("kind", "small")).lower(), "소형 패시브"
            )
            if self._hovered_id in self.allocated_ids:
                status_txt = "✅ 찍음 (클릭 시 해제)"
            elif self._hovered_id in self.remove_ids:
                status_txt = "✕ 리스펙 제거 대상"
            elif self._hovered_id in self.unallocated_order:
                status_txt = f"추천 순서 #{self.unallocated_order[self._hovered_id]} (클릭 시 찍음 표시)"
            else:
                status_txt = "클릭 시 찍음 토글"

            tip_w, tip_h = 220, 56
            tx = min(rect.width() - tip_w - 10, max(10, int(self._hover_pos.x()) + 14))
            ty = min(rect.height() - tip_h - 10, max(10, int(self._hover_pos.y()) - tip_h - 8))
            tip_rect = QtCore.QRectF(tx, ty, tip_w, tip_h)
            painter.setPen(QtGui.QPen(QtGui.QColor("#C99846"), 1.5))
            painter.setBrush(QtGui.QColor(11, 16, 26, 240))
            painter.drawRoundedRect(tip_rect, 6, 6)
            painter.setFont(QtGui.QFont("Malgun Gothic", 9, QtGui.QFont.Weight.Bold))
            painter.setPen(QtGui.QColor("#FDE68A"))
            painter.drawText(tip_rect.adjusted(8, 6, -8, -26), QtCore.Qt.AlignmentFlag.AlignLeft, f"{name_ko}  [{kind_ko}]")
            painter.setFont(QtGui.QFont("Malgun Gothic", 8))
            painter.setPen(QtGui.QColor("#93C5FD"))
            painter.drawText(tip_rect.adjusted(8, 28, -8, -6), QtCore.Qt.AlignmentFlag.AlignLeft, status_txt)


class InAppPassiveTreeWidget(QtWidgets.QWidget):
    """🌳 패시브 추천 탭용 인앱 인터랙티브 패시브 스킬트리 위젯."""

    def __init__(
        self,
        on_allocated_changed: Optional[Callable[[Set[str]], None]] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setMinimumHeight(460)
        self._on_allocated_changed = on_allocated_changed
        self._level: int = 1
        self._stage_summary: str = ""

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        # 상단 미니 툴바
        bar = QtWidgets.QHBoxLayout()
        bar.setSpacing(6)
        self.lbl_summary = QtWidgets.QLabel("🌳 패시브 트리 준비 완료 (노드 클릭=찍음 토글 · 드래그=이동 · 휠=줌)")
        self.lbl_summary.setStyleSheet("color: #FDE68A; font-weight: bold; font-size: 12px;")
        bar.addWidget(self.lbl_summary, 1)

        self.txt_search = QtWidgets.QLineEdit()
        self.txt_search.setPlaceholderText("🔍 한글 패시브 검색 (예: 화살 장인)")
        self.txt_search.setFixedWidth(200)
        self.txt_search.textChanged.connect(self.search_nodes)
        bar.addWidget(self.txt_search)

        self.btn_fit = QtWidgets.QPushButton("🎯 경로 맞춤")
        self.btn_fit.clicked.connect(self.fit_to_tree)
        bar.addWidget(self.btn_fit)

        self.btn_reset_alloc = QtWidgets.QPushButton("🔄 체크 초기화")
        self.btn_reset_alloc.clicked.connect(self.reset_allocated)
        bar.addWidget(self.btn_reset_alloc)
        lay.addLayout(bar)

        self.canvas = _PassiveTreeCanvas(self)
        self.canvas.node_clicked.connect(self.toggle_node_allocated)
        lay.addWidget(self.canvas, 1)

        # 범례 바
        legend = QtWidgets.QLabel(
            "🟡 황금=내가 찍은 노드   🔵 하늘+번호=추천 순서   🔴 ✕=리스펙 제거   |   좌클릭=찍음/해제 · 드래그=이동 · 마우스 휠=확대/축소"
        )
        legend.setStyleSheet("color: #94A3B8; font-size: 11px;")
        lay.addWidget(legend)

        self._load_default_layout()

    @property
    def nodes_dict(self) -> Dict[str, Dict[str, Any]]:
        return self.canvas.nodes_dict

    @property
    def allocated_ids(self) -> Set[str]:
        return self.canvas.allocated_ids

    @property
    def unallocated_order(self) -> Dict[str, int]:
        return self.canvas.unallocated_order

    def _load_default_layout(self) -> None:
        p = _resolve_data_file("passive_tree_layout.json")
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8-sig"))
                self.canvas.load_layout(data)
            except Exception:
                pass
        self.set_build_state(level=1, allocated_ids=set())

    def _recompute_order(self) -> None:
        self.canvas.unallocated_order = compute_unallocated_node_order(
            target_ids=self.canvas.target_ids,
            allocated_ids=self.canvas.allocated_ids,
            nodes_dict=self.canvas.nodes_dict,
            edges=self.canvas.edges,
            remove_ids=self.canvas.remove_ids,
        )
        n_alloc = len(self.canvas.allocated_ids)
        n_rem = len(self.canvas.unallocated_order)
        prefix = f"Lv.{self._level}"
        if self._stage_summary:
            prefix = f"{prefix} · {self._stage_summary}"
        self.lbl_summary.setText(f"🌳 {prefix}  |  찍음 {n_alloc}개 · 남은 추천 {n_rem}개")
        self.canvas.update()

    def set_build_state(
        self,
        level: int = 1,
        allocated_ids: Optional[Iterable[str]] = None,
        stage_summary: str = "",
        target_ids: Optional[Iterable[str]] = None,
        remove_ids: Optional[Iterable[str]] = None,
    ) -> None:
        self._level = max(1, int(level or 1))
        if stage_summary:
            self._stage_summary = stage_summary
        if allocated_ids is not None:
            self.canvas.allocated_ids = {str(x) for x in allocated_ids if str(x) in self.canvas.nodes_dict}
        if remove_ids is not None:
            self.canvas.remove_ids = {str(x) for x in remove_ids if str(x) in self.canvas.nodes_dict}

        if target_ids is not None:
            self.canvas.target_ids = {str(x) for x in target_ids if str(x) in self.canvas.nodes_dict}
        else:
            allowed_stages = {sid for sid, min_lv in _STAGE_LEVEL_CUTOFFS if self._level >= min_lv}
            if not allowed_stages:
                allowed_stages = {"stage1_act1_2_lightning"}
            # 최소 1단계 + 현재 레벨 단계까지의 노드를 추천 목표로 설정
            tset = {
                nid
                for nid, nd in self.canvas.nodes_dict.items()
                if str(nd.get("stage_id", "")) in allowed_stages or nid == self.canvas.origin_id
            }
            if len(tset) <= 1:
                tset = set(self.canvas.nodes_dict.keys())
            self.canvas.target_ids = tset

        self._recompute_order()

    def toggle_node_allocated(self, node_id: str) -> None:
        nid = str(node_id)
        if nid not in self.canvas.nodes_dict or nid == self.canvas.origin_id:
            return
        if nid in self.canvas.allocated_ids:
            self.canvas.allocated_ids.remove(nid)
        else:
            self.canvas.allocated_ids.add(nid)
        self._recompute_order()
        if self._on_allocated_changed is not None:
            self._on_allocated_changed(set(self.canvas.allocated_ids))

    def reset_allocated(self) -> None:
        self.canvas.allocated_ids.clear()
        self._recompute_order()
        if self._on_allocated_changed is not None:
            self._on_allocated_changed(set())

    def fit_to_tree(self) -> None:
        self.canvas.fit_to_tree()

    def search_nodes(self, query: str) -> None:
        q = (query or "").strip().lower()
        if not q:
            self.canvas.search_match_ids.clear()
            self.canvas.update()
            return
        matches = {
            nid
            for nid, nd in self.canvas.nodes_dict.items()
            if q in str(nd.get("name_ko", "")).lower() or q in str(nd.get("name_en", "")).lower()
        }
        self.canvas.search_match_ids = matches
        if matches:
            self.canvas.focus_node(next(iter(matches)))
        else:
            self.canvas.update()


# ── 2. 인앱 스킬 추천 (스킬 G창 + 젬 가공 활 7행 + 정신력 젬) ──────────────
class InAppSkillGuideWidget(QtWidgets.QWidget):
    """⚔️ 스킬 추천 탭용 실제 POE2 스킬(G) + 젬 가공(활) + 정신력 젬 UI 위젯."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._level: int = 1
        self._recommended_bow_map: Dict[str, Dict[str, Any]] = {}
        self.skill_rows: List[QtWidgets.QFrame] = []
        self.bow_gem_cards: Dict[str, QtWidgets.QFrame] = {}
        self.spirit_cards: List[QtWidgets.QFrame] = []

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        self._content = QtWidgets.QWidget()
        self._lay = QtWidgets.QVBoxLayout(self._content)
        self._lay.setContentsMargins(16, 14, 16, 16)
        self._lay.setSpacing(12)
        scroll.setWidget(self._content)
        outer.addWidget(scroll)

        # 1) 상단: 실제 POE2 '스킬 (G)' 창 동일 헤더 + 소켓 행 컨테이너
        self._skills_panel = QtWidgets.QFrame()
        self._skills_panel.setStyleSheet(
            "QFrame { background-color: #0B1018; border: 1px solid #8C6D38; border-radius: 10px; }"
        )
        sp_lay = QtWidgets.QVBoxLayout(self._skills_panel)
        sp_lay.setContentsMargins(14, 12, 14, 12)
        sp_lay.setSpacing(8)

        self.lbl_skills_banner = QtWidgets.QLabel("⚔️ 스킬 (G) — 레벨별 보조 젬 연결")
        self.lbl_skills_banner.setStyleSheet(
            "background-color: #2A2010; color: #FDE68A; border: 1px solid #C99846; border-radius: 6px; "
            "padding: 6px 12px; font-size: 13px; font-weight: bold;"
        )
        sp_lay.addWidget(self.lbl_skills_banner)

        self._skill_rows_box = QtWidgets.QVBoxLayout()
        self._skill_rows_box.setSpacing(6)
        sp_lay.addLayout(self._skill_rows_box)

        self.lbl_skills_footer = QtWidgets.QLabel("")
        self.lbl_skills_footer.setWordWrap(True)
        self.lbl_skills_footer.setStyleSheet("color: #93C5FD; font-size: 11px; border: none;")
        sp_lay.addWidget(self.lbl_skills_footer)
        self._lay.addWidget(self._skills_panel)

        # 2) 중단: 실제 POE2 '젬 가공 - 활' 7행 카드 그리드
        self._bow_panel = QtWidgets.QFrame()
        self._bow_panel.setStyleSheet(
            "QFrame { background-color: #090D14; border: 1px solid #7C6235; border-radius: 10px; }"
        )
        bp_lay = QtWidgets.QVBoxLayout(self._bow_panel)
        bp_lay.setContentsMargins(14, 12, 14, 12)
        bp_lay.setSpacing(8)

        lbl_bow_hdr = QtWidgets.QLabel("💎 젬 가공 — 활 스킬 젬 (실제 인게임 7행 배치)")
        lbl_bow_hdr.setStyleSheet(
            "background-color: #241C0F; color: #FDE68A; border: 1px solid #B88A3E; border-radius: 6px; "
            "padding: 5px 12px; font-size: 13px; font-weight: bold;"
        )
        bp_lay.addWidget(lbl_bow_hdr)

        self._bow_grid_box = QtWidgets.QVBoxLayout()
        self._bow_grid_box.setSpacing(6)
        bp_lay.addLayout(self._bow_grid_box)
        self._lay.addWidget(self._bow_panel)

        # 3) 하단: 정신력 스킬 젬 추천 TOP 3
        self._spirit_panel = QtWidgets.QFrame()
        self._spirit_panel.setStyleSheet(
            "QFrame { background-color: #0B121C; border: 1px solid #3B5B78; border-radius: 10px; }"
        )
        stp_lay = QtWidgets.QVBoxLayout(self._spirit_panel)
        stp_lay.setContentsMargins(14, 12, 14, 12)
        stp_lay.setSpacing(8)

        lbl_spirit_hdr = QtWidgets.QLabel("✨ 정신력 스킬 젬 추천 TOP 3")
        lbl_spirit_hdr.setStyleSheet(
            "background-color: #132234; color: #7DD3FC; border: 1px solid #38BDF8; border-radius: 6px; "
            "padding: 5px 12px; font-size: 13px; font-weight: bold;"
        )
        stp_lay.addWidget(lbl_spirit_hdr)

        self._spirit_cards_row = QtWidgets.QHBoxLayout()
        self._spirit_cards_row.setSpacing(8)
        stp_lay.addLayout(self._spirit_cards_row)
        self._lay.addWidget(self._spirit_panel)
        self._lay.addStretch(1)

        self.set_level(1)

    @staticmethod
    def _clear_layout(layout: QtWidgets.QLayout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
            elif item.layout() is not None:
                InAppSkillGuideWidget._clear_layout(item.layout())

    def is_bow_gem_recommended(self, gem_name: str) -> bool:
        return gem_name in self._recommended_bow_map

    def set_level(self, level: int) -> None:
        self._level = max(1, int(level or 1))
        self._rebuild_skill_rows()
        self._rebuild_bow_grid()
        self._rebuild_spirit_cards()

    def _rebuild_skill_rows(self) -> None:
        self._clear_layout(self._skill_rows_box)
        self.skill_rows.clear()
        guide = get_skill_links_guide(self._level)
        self.lbl_skills_banner.setText(f"⚔️ 스킬 (G)  ·  {guide.get('stage_label', '')}")
        self.lbl_skills_footer.setText(str(guide.get("footer_tip", "")))

        for row_data in guide.get("rows", []):
            row_frame = QtWidgets.QFrame()
            row_frame.setStyleSheet(
                "QFrame { background-color: #101826; border: 1px solid #26364D; border-radius: 8px; }"
            )
            r_lay = QtWidgets.QHBoxLayout(row_frame)
            r_lay.setContentsMargins(10, 8, 10, 8)
            r_lay.setSpacing(10)

            accent = str(row_data.get("color", "#5FD3FF"))
            role = str(row_data.get("role", "스킬"))
            skill_name = str(row_data.get("skill", ""))

            # 좌측: 원형 스킬 젬 배지 + 이름
            gem_dot = QtWidgets.QLabel(role[:2])
            gem_dot.setFixedSize(36, 36)
            gem_dot.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            gem_dot.setStyleSheet(
                f"background-color: #162336; color: {accent}; border: 2px solid {accent}; "
                "border-radius: 18px; font-weight: bold; font-size: 11px;"
            )
            r_lay.addWidget(gem_dot)

            lbl_sk = QtWidgets.QLabel(skill_name)
            lbl_sk.setMinimumWidth(165)
            lbl_sk.setWordWrap(True)
            lbl_sk.setStyleSheet(f"color: {accent}; font-weight: bold; font-size: 12px; border: none;")
            r_lay.addWidget(lbl_sk)

            # 우측: 실제 게임처럼 5개 원형 보조 젬 소켓 슬롯
            supports = list(row_data.get("supports", []))
            for idx in range(5):
                slot_box = QtWidgets.QVBoxLayout()
                slot_box.setSpacing(2)
                slot_box.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                has_sup = idx < len(supports)
                circle = QtWidgets.QLabel(str(idx + 1) if has_sup else "")
                circle.setFixedSize(26, 26)
                circle.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                if has_sup:
                    circle.setStyleSheet(
                        "background-color: #1A2F48; color: #E0F2FE; border: 2px solid #60A5FA; "
                        "border-radius: 13px; font-weight: bold; font-size: 10px;"
                    )
                else:
                    circle.setStyleSheet(
                        "background-color: #090E16; color: #334155; border: 1px dashed #334155; "
                        "border-radius: 13px;"
                    )
                slot_box.addWidget(circle, 0, QtCore.Qt.AlignmentFlag.AlignCenter)

                lbl_sup = QtWidgets.QLabel(supports[idx] if has_sup else "빈 소켓")
                lbl_sup.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                lbl_sup.setWordWrap(True)
                lbl_sup.setFixedWidth(96)
                lbl_sup.setStyleSheet(
                    "color: #E2E8F0; font-size: 10px; border: none;"
                    if has_sup
                    else "color: #475569; font-size: 9px; border: none;"
                )
                slot_box.addWidget(lbl_sup)
                r_lay.addLayout(slot_box)

            r_lay.addStretch(1)
            self._skill_rows_box.addWidget(row_frame)
            self.skill_rows.append(row_frame)

    def _rebuild_bow_grid(self) -> None:
        self._clear_layout(self._bow_grid_box)
        self.bow_gem_cards.clear()
        recs = get_recommended_bow_gems(self._level)
        self._recommended_bow_map = {str(r["name"]): r for r in recs}

        for row_cfg in BOW_GEM_GRID:
            tier = str(row_cfg["tier"])
            gems = list(row_cfg["gems"])
            row_h = QtWidgets.QHBoxLayout()
            row_h.setSpacing(8)

            lbl_tier = QtWidgets.QLabel(tier)
            lbl_tier.setFixedSize(32, 32)
            lbl_tier.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            lbl_tier.setStyleSheet(
                "background-color: #21190D; color: #E0B05C; border: 1px solid #8C6D38; "
                "border-radius: 16px; font-weight: bold; font-size: 11px;"
            )
            row_h.addWidget(lbl_tier)
            row_h.addStretch(1)

            for gname in gems:
                rec = self._recommended_bow_map.get(gname)
                card = QtWidgets.QFrame()
                card.setFixedSize(156, 54)
                card.setProperty("gem_name", gname)
                if rec is not None:
                    bcol = str(rec.get("border_color", "#38BDF8"))
                    tcol = str(rec.get("text_color", "#E0F2FE"))
                    card.setStyleSheet(
                        f"QFrame {{ background-color: #132234; border: 2px solid {bcol}; border-radius: 7px; }}"
                    )
                    badge_txt = str(rec.get("badge", "★ 추천"))
                else:
                    tcol = "#94A3B8"
                    card.setStyleSheet(
                        "QFrame { background-color: #101620; border: 1px solid #263244; border-radius: 7px; }"
                    )
                    badge_txt = ""

                c_lay = QtWidgets.QVBoxLayout(card)
                c_lay.setContentsMargins(8, 5, 8, 5)
                c_lay.setSpacing(2)
                lbl_n = QtWidgets.QLabel(gname)
                lbl_n.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                lbl_n.setStyleSheet(f"color: {tcol}; font-weight: bold; font-size: 11px; border: none;")
                c_lay.addWidget(lbl_n)
                if badge_txt:
                    lbl_b = QtWidgets.QLabel(badge_txt)
                    lbl_b.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                    lbl_b.setStyleSheet("color: #FDE68A; font-size: 9px; font-weight: bold; border: none;")
                    c_lay.addWidget(lbl_b)

                row_h.addWidget(card)
                self.bow_gem_cards[gname] = card

            row_h.addStretch(1)
            self._bow_grid_box.addLayout(row_h)

    def _rebuild_spirit_cards(self) -> None:
        self._clear_layout(self._spirit_cards_row)
        self.spirit_cards.clear()
        for sp in get_recommended_spirit_gems(self._level):
            card = QtWidgets.QFrame()
            col = str(sp.get("color", "#5FD3FF"))
            gname = str(sp.get("name", ""))
            card.setProperty("gem_name", gname)
            card.setStyleSheet(
                f"QFrame {{ background-color: #101C2B; border: 1.5px solid {col}; border-radius: 8px; }}"
            )
            c_lay = QtWidgets.QVBoxLayout(card)
            c_lay.setContentsMargins(10, 8, 10, 8)
            c_lay.setSpacing(4)
            lbl_t = QtWidgets.QLabel(f"★ {sp.get('rank', 1)}순위 · {gname}")
            lbl_t.setStyleSheet(f"color: {col}; font-weight: bold; font-size: 12px; border: none;")
            c_lay.addWidget(lbl_t)
            lbl_d = QtWidgets.QLabel(str(sp.get("desc", "")))
            lbl_d.setWordWrap(True)
            lbl_d.setStyleSheet("color: #CBD5E1; font-size: 11px; border: none;")
            c_lay.addWidget(lbl_d)
            self._spirit_cards_row.addWidget(card, 1)
            self.spirit_cards.append(card)


# ── 3. 인앱 아이템 추천 (소지품창 10슬롯 2D 종이인형) ────────────────────
_PAPERDOLL_SLOT_META: Dict[str, Dict[str, Any]] = {
    "helmet": {
        "label": "투구",
        "eq_keys": ("helmet",),
        "core_stats": "최대 생명력 + 원소 저항 + 회피/에너지 보호막",
        "uniques": [
            (1, "금테", "모든 원소 저항 +25~35% · 캠페인 저항 해결 1순위"),
            (27, "전율강철", "상시 맹공(공속·이속 +15%) · 레벨링 속도 최강"),
        ],
    },
    "amulet": {
        "label": "목걸이",
        "eq_keys": ("amulet",),
        "core_stats": "투사체 스킬 레벨 + / 정신력(Spirit) / 생명력·힘·지능",
        "uniques": [],
    },
    "bow": {
        "label": "활",
        "eq_keys": ("bow",),
        "core_stats": "플랫 냉기/물리 피해 + 물리 피해 % + 공격 속도 + 추가 화살",
        "uniques": [
            (1, "과부우박", "화살통 옵션 최대 250% 증폭 · 캠페인 종결급 유니크 활"),
        ],
    },
    "body": {
        "label": "갑옷",
        "eq_keys": ("body", "body_armour"),
        "core_stats": "높은 회피(후반 회피+ES) + 최대 생명력 + 원소 저항 + 정신력",
        "uniques": [
            (1, "여우 그림자", "최대 생명력 시 이동 속도 +10% · 초반 회피 갑옷"),
            (11, "유령의 몸서리", "생명력 50%→에너지 보호막 전환 · 생존력 최강"),
        ],
    },
    "quiver": {
        "label": "화살통",
        "eq_keys": ("quiver",),
        "core_stats": "플랫 냉기 피해 + 활 스킬 피해 + 공격 속도 + 투사체 스킬 레벨",
        "uniques": [],
    },
    "gloves": {
        "label": "장갑",
        "eq_keys": ("gloves",),
        "core_stats": "공격 속도 + 플랫 냉기 피해 + 최대 생명력 + 원소 저항",
        "uniques": [
            (16, "록토니얼의 손길", "공격 속도 +15% · 처치 시 생명력/마나 회복"),
        ],
    },
    "ring1": {
        "label": "반지 1",
        "eq_keys": ("ring", "ring1"),
        "core_stats": "플랫 냉기 피해 + 최대 생명력 + 원소 저항 + 힘/지능",
        "uniques": [
            (1, "검은 심장", "초반 플랫 피해 · 위협 효과로 딜 보강"),
        ],
    },
    "belt": {
        "label": "허리띠",
        "eq_keys": ("belt",),
        "core_stats": "최대 생명력 + 원소 저항 + 힘 + 추가 호부 슬롯",
        "uniques": [],
    },
    "ring2": {
        "label": "반지 2",
        "eq_keys": ("ring2",),
        "core_stats": "원소 저항 + 플랫 냉기 피해 + 마나 수급 + 부족 능력치",
        "uniques": [],
    },
    "boots": {
        "label": "장화",
        "eq_keys": ("boots",),
        "core_stats": "이동 속도 20~35% (필수) + 최대 생명력 + 원소 저항",
        "uniques": [
            (1, "방랑벽", "이동 속도 +20% · 감속 면역 · 액트 필수 장화"),
        ],
    },
}


class InAppEquipmentPaperdollWidget(QtWidgets.QWidget):
    """🛡️ 아이템 추천 탭용 실제 POE2 소지품창 10슬롯 2D 종이인형(Paperdoll) 위젯."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._level: int = 1
        self._equipped_items: Dict[str, Any] = {}
        self.slot_widgets: Dict[str, QtWidgets.QPushButton] = {}
        self._selected_slot: str = "bow"

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)

        frame = QtWidgets.QFrame()
        frame.setStyleSheet(
            "QFrame { background-color: #090D14; border: 1.5px solid #8C6D38; border-radius: 10px; }"
        )
        f_lay = QtWidgets.QVBoxLayout(frame)
        f_lay.setContentsMargins(14, 12, 14, 12)
        f_lay.setSpacing(10)

        self.lbl_header = QtWidgets.QLabel("🛡️ 소지품창 장비 추천 (실제 인게임 10슬롯 배치 · 슬롯 클릭 시 상세 팁)")
        self.lbl_header.setStyleSheet(
            "background-color: #261D0F; color: #FDE68A; border: 1px solid #C99846; border-radius: 6px; "
            "padding: 5px 12px; font-size: 13px; font-weight: bold;"
        )
        f_lay.addWidget(self.lbl_header)

        # 실제 POE2 소지품창 2D 그리드 (6열 x 4행)
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(8)

        layout_specs = [
            # (slot_key, row, col, row_span, col_span, min_h)
            ("helmet", 0, 2, 1, 2, 62),
            ("amulet", 0, 4, 1, 2, 62),
            ("bow", 1, 0, 2, 2, 134),
            ("body", 1, 2, 2, 2, 134),
            ("quiver", 1, 4, 2, 2, 134),
            ("gloves", 3, 0, 1, 1, 66),
            ("ring1", 3, 1, 1, 1, 66),
            ("belt", 3, 2, 1, 2, 66),
            ("ring2", 3, 4, 1, 1, 66),
            ("boots", 3, 5, 1, 1, 66),
        ]
        for skey, r, c, rs, cs, min_h in layout_specs:
            btn = QtWidgets.QPushButton("")
            btn.setMinimumHeight(min_h)
            btn.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, k=skey: self.select_slot(k))
            grid.addWidget(btn, r, c, rs, cs)
            self.slot_widgets[skey] = btn

        f_lay.addLayout(grid)

        self.lbl_slot_detail = QtWidgets.QLabel("슬롯을 클릭하면 추천 옵션과 유니크 구매 팁을 보여줍니다.")
        self.lbl_slot_detail.setWordWrap(True)
        self.lbl_slot_detail.setStyleSheet(
            "background-color: #101A28; color: #E2E8F0; border: 1px solid #334E68; "
            "border-radius: 7px; padding: 8px 12px; font-size: 12px;"
        )
        f_lay.addWidget(self.lbl_slot_detail)
        outer.addWidget(frame)

        self.update_gear(level=1, equipped_items={})

    def _find_equipped_for_slot(self, slot_key: str) -> Optional[Dict[str, Any]]:
        meta = _PAPERDOLL_SLOT_META[slot_key]
        for ek in meta["eq_keys"]:
            rec = self._equipped_items.get(ek)
            if isinstance(rec, dict) and rec.get("name"):
                return rec
        return None

    def _recommended_unique_for_slot(self, slot_key: str) -> Optional[Tuple[int, str, str]]:
        meta = _PAPERDOLL_SLOT_META[slot_key]
        elig = [u for u in meta["uniques"] if self._level >= u[0]]
        if elig:
            return elig[-1]
        return meta["uniques"][0] if meta["uniques"] else None

    def update_gear(self, level: int = 1, equipped_items: Optional[Dict[str, Any]] = None) -> None:
        self._level = max(1, int(level or 1))
        self._equipped_items = dict(equipped_items or {})
        self.lbl_header.setText(f"🛡️ 소지품창 장비 추천 (Lv.{self._level} 기준 · 초록=장착 중 · 금색=추천 장비)")

        for skey, btn in self.slot_widgets.items():
            meta = _PAPERDOLL_SLOT_META[skey]
            label = meta["label"]
            eq = self._find_equipped_for_slot(skey)
            rec_u = self._recommended_unique_for_slot(skey)
            if eq is not None:
                ename = str(eq.get("name", "장착 중"))
                grade = str(eq.get("grade", ""))
                score = eq.get("score", "")
                extra = f" ({grade}/{score}점)" if grade else ""
                btn.setText(f"[{label}]\n✅ {ename}{extra}")
                btn.setStyleSheet(
                    "QPushButton { background-color: #0D2920; color: #A7F3D0; border: 1.5px solid #34D399; "
                    "border-radius: 7px; padding: 6px; font-weight: bold; font-size: 11px; text-align: center; }"
                    "QPushButton:hover { background-color: #133B2E; }"
                )
            elif rec_u is not None:
                min_lv, uname, _note = rec_u
                lv_tag = f"Lv.{min_lv}+" if min_lv > 1 else "Lv.1+"
                btn.setText(f"[{label}]\n🛒 {uname}\n({lv_tag})")
                btn.setStyleSheet(
                    "QPushButton { background-color: #211A0E; color: #FDE68A; border: 1.5px solid #C99846; "
                    "border-radius: 7px; padding: 6px; font-weight: bold; font-size: 11px; text-align: center; }"
                    "QPushButton:hover { background-color: #302514; }"
                )
            else:
                btn.setText(f"[{label}]\n레어 추천\n{meta['core_stats'][:14]}...")
                btn.setStyleSheet(
                    "QPushButton { background-color: #111926; color: #CBD5E1; border: 1px solid #334155; "
                    "border-radius: 7px; padding: 6px; font-size: 11px; text-align: center; }"
                    "QPushButton:hover { background-color: #182334; border-color: #5FD3FF; }"
                )

        self.select_slot(self._selected_slot)

    def select_slot(self, slot_key: str) -> None:
        if slot_key not in _PAPERDOLL_SLOT_META:
            return
        self._selected_slot = slot_key
        meta = _PAPERDOLL_SLOT_META[slot_key]
        eq = self._find_equipped_for_slot(slot_key)
        lines = [f"📌 [{meta['label']}] 핵심 추천 스탯: {meta['core_stats']}"]
        if eq is not None:
            lines.append(f"✅ 현재 장착 중: {eq.get('name', '')} ({eq.get('score', 0)}점 / {eq.get('grade', '-')})")
        if meta["uniques"]:
            u_str = "  |  ".join(f"🛒 {name} (Lv.{lv}+): {note}" for lv, name, note in meta["uniques"])
            lines.append(u_str)
        self.lbl_slot_detail.setText("\n".join(lines))
