"""장착 장비 등록·비교 로직 및 4초 반투명 업그레이드 하이라이트 토스트 배너."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from PySide6 import QtCore, QtGui, QtWidgets

from clipboard_eval import ItemEvaluation
from win_utils import (
    WindowRectInfo,
    get_window_rect_physical,
    move_window_physical,
    set_exclude_from_capture,
    set_window_click_through,
)


@dataclass
class ComparisonResult:
    status: str  # "upgrade" | "keep" | "no_equipped"
    delta: int
    headline: str
    detail: str
    gained_mods: List[str] = field(default_factory=list)


def item_eval_to_equipped_record(ev: ItemEvaluation) -> Dict[str, Any]:
    return {
        "slot_key": ev.slot_key,
        "slot_label_ko": ev.slot_label_ko,
        "name": ev.name,
        "rarity": ev.rarity,
        "item_level": ev.item_level,
        "score": int(ev.score),
        "grade": ev.grade,
        "mod_labels": [m.label for m in ev.matched_mods],
    }


def compare_with_equipped(
    candidate: ItemEvaluation,
    equipped_record: Optional[Dict[str, Any]],
) -> ComparisonResult:
    """새로 복사한(Ctrl+C) 아이템을 현재 장착 중인 같은 부위 장비와 비교합니다."""
    if not equipped_record:
        top_mods = ", ".join(m.label for m in candidate.matched_mods[:3]) or "핵심 옵션 없음"
        return ComparisonResult(
            status="no_equipped",
            delta=candidate.score,
            headline=f"[{candidate.slot_label_ko}] 등급 {candidate.grade} ({candidate.score}점) — 비교 장비 미등록",
            detail=f"감지 옵션: {top_mods} · '현재 장착으로 등록' 후 바로 비교하세요.",
            gained_mods=[m.label for m in candidate.matched_mods],
        )

    eq_score = int(equipped_record.get("score", 0))
    eq_name = str(equipped_record.get("name", "장착 장비"))
    eq_mods = set(equipped_record.get("mod_labels", []))
    cand_mods = [m.label for m in candidate.matched_mods]
    gained = [m for m in cand_mods if m not in eq_mods]
    delta = int(candidate.score) - eq_score

    if delta >= 5:
        if gained:
            detail = f"추가 우위 옵션: {', '.join(gained[:3])} (기존 '{eq_name}' {eq_score}점 대비)"
        else:
            detail = f"기존 '{eq_name}' ({eq_score}점)보다 종합 적합도 +{delta}점 높음"
        return ComparisonResult(
            status="upgrade",
            delta=delta,
            headline=f"▲ 업그레이드 추천! (+{delta}점) · 바로 착용하세요",
            detail=detail,
            gained_mods=gained,
        )

    missing = [m for m in eq_mods if m not in set(cand_mods)]
    if missing:
        detail = f"기존 '{eq_name}' 대비 부족 옵션: {', '.join(list(missing)[:3])}"
    else:
        detail = f"기존 '{eq_name}' ({eq_score}점)과 비슷하거나 낮습니다."
    return ComparisonResult(
        status="keep",
        delta=delta,
        headline=f"▼ 현재 장착 장비 유지 ({delta:+d}점)",
        detail=detail,
        gained_mods=gained,
    )


class UpgradeToastBanner(QtWidgets.QWidget):
    """게임 내 Ctrl+C 직후 4초간 뜨는 클릭통과 업그레이드 하이라이트 토스트 배너."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowFlags(
            QtCore.Qt.WindowType.FramelessWindowHint
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.Tool
        )
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.box = QtWidgets.QFrame(self)
        lay = QtWidgets.QVBoxLayout(self.box)
        lay.setContentsMargins(16, 10, 16, 10)
        lay.setSpacing(4)

        self.lbl_head = QtWidgets.QLabel("")
        self.lbl_head.setStyleSheet("font-family: 'Malgun Gothic'; font-size: 14px; font-weight: bold;")
        lay.addWidget(self.lbl_head)

        self.lbl_detail = QtWidgets.QLabel("")
        self.lbl_detail.setWordWrap(True)
        self.lbl_detail.setStyleSheet("font-family: 'Malgun Gothic'; font-size: 12px; color: #DCE9F5;")
        lay.addWidget(self.lbl_detail)

        self.lbl_context = QtWidgets.QLabel("")
        self.lbl_context.setWordWrap(True)
        self.lbl_context.setStyleSheet("font-family: 'Malgun Gothic'; font-size: 11px; color: #9EDFFF;")
        self.lbl_context.setVisible(False)
        lay.addWidget(self.lbl_context)

        self.lbl_price = QtWidgets.QLabel("")
        self.lbl_price.setWordWrap(True)
        self.lbl_price.setStyleSheet("font-family: 'Malgun Gothic'; font-size: 11px; font-weight: bold; color: #F2D27A;")
        self.lbl_price.setVisible(False)
        lay.addWidget(self.lbl_price)

        outer.addWidget(self.box)

        self._hide_timer = QtCore.QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.hide)

    def show_comparison(
        self,
        comp: ComparisonResult,
        poe_rect: Optional[WindowRectInfo] = None,
        duration_ms: int = 4000,
        context_line: str = "",
        price_line: str = "",
    ) -> None:
        if comp.status == "upgrade":
            bg = "rgba(14, 52, 42, 238)"
            border = "#4CE0B3"
            head_color = "#68FFCF"
        elif comp.status == "keep":
            bg = "rgba(28, 34, 44, 232)"
            border = "#6B7C93"
            head_color = "#CBD6E2"
        else:
            bg = "rgba(16, 36, 54, 235)"
            border = "#5FD3FF"
            head_color = "#8BE0FF"

        self.box.setStyleSheet(
            f"QFrame {{ background-color: {bg}; border: 2px solid {border}; border-radius: 10px; }}"
        )
        self.lbl_head.setStyleSheet(
            f"font-family: 'Malgun Gothic'; font-size: 14px; font-weight: bold; color: {head_color};"
        )
        self.lbl_head.setText(comp.headline)
        self.lbl_detail.setText(comp.detail)
        if context_line:
            self.lbl_context.setText(context_line)
            self.lbl_context.setVisible(True)
        else:
            self.lbl_context.setVisible(False)
        if price_line:
            self.lbl_price.setText(price_line)
            self.lbl_price.setVisible(True)
        else:
            self.lbl_price.setVisible(False)
        self.setFixedWidth(460)
        self.adjustSize()
        self.show()
        hwnd = int(self.winId())
        set_window_click_through(hwnd, True)

        if poe_rect and not poe_rect.is_minimized and poe_rect.width >= 300:
            phys = get_window_rect_physical(hwnd)
            phys_w = (phys[2] - phys[0]) if phys else self.width()
            tx = poe_rect.left + (poe_rect.width - phys_w) // 2
            ty = poe_rect.top + 56
            if not move_window_physical(hwnd, tx, ty):
                self.move(int(tx), int(ty))
        else:
            screen = QtGui.QGuiApplication.primaryScreen()
            g = screen.geometry() if screen else QtCore.QRect(0, 0, 1920, 1080)
            tx = g.left() + (g.width() - self.width()) // 2
            ty = g.top() + 56
            self.move(int(tx), int(ty))

        self._hide_timer.start(duration_ms)

    def update_price_line(self, price_line: str) -> None:
        if not price_line:
            return
        self.lbl_price.setText(price_line)
        self.lbl_price.setVisible(True)
        self.adjustSize()


class TutorialGuideBanner(QtWidgets.QWidget):
    """새 지역 진입(7초) / 레벨업(8초) 시 POE2 상단 중앙에 잠깐 떴다 사라지는 클릭통과 튜토리얼 배너."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowFlags(
            QtCore.Qt.WindowType.FramelessWindowHint
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.Tool
        )
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.box = QtWidgets.QFrame(self)
        lay = QtWidgets.QVBoxLayout(self.box)
        lay.setContentsMargins(18, 10, 18, 10)
        lay.setSpacing(4)

        self.lbl_title = QtWidgets.QLabel("")
        self.lbl_title.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.lbl_title.setStyleSheet("font-family: 'Malgun Gothic'; font-size: 14px; font-weight: bold;")
        lay.addWidget(self.lbl_title)

        self.lbl_body = QtWidgets.QLabel("")
        self.lbl_body.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.lbl_body.setWordWrap(True)
        self.lbl_body.setStyleSheet("font-family: 'Malgun Gothic'; font-size: 12px; color: #E8F4FF;")
        lay.addWidget(self.lbl_body)

        outer.addWidget(self.box)

        self._hide_timer = QtCore.QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.hide)

    def _show_styled(
        self,
        title: str,
        body: str,
        bg: str,
        border: str,
        title_color: str,
        poe_rect: Optional[WindowRectInfo],
        duration_ms: int,
    ) -> None:
        self.box.setStyleSheet(
            f"QFrame {{ background-color: {bg}; border: 2px solid {border}; border-radius: 10px; }}"
        )
        self.lbl_title.setStyleSheet(
            f"font-family: 'Malgun Gothic'; font-size: 14px; font-weight: bold; color: {title_color};"
        )
        self.lbl_title.setText(title)
        self.lbl_body.setText(body)
        self.setFixedWidth(520)
        self.adjustSize()
        self.show()

        hwnd = int(self.winId())
        set_window_click_through(hwnd, True)

        if poe_rect and not poe_rect.is_minimized and poe_rect.width >= 300:
            phys = get_window_rect_physical(hwnd)
            phys_w = (phys[2] - phys[0]) if phys else self.width()
            tx = poe_rect.left + (poe_rect.width - phys_w) // 2
            ty = poe_rect.top + 38
            if not move_window_physical(hwnd, tx, ty):
                self.move(int(tx), int(ty))
        else:
            screen = QtGui.QGuiApplication.primaryScreen()
            g = screen.geometry() if screen else QtCore.QRect(0, 0, 1920, 1080)
            tx = g.left() + (g.width() - self.width()) // 2
            ty = g.top() + 38
            self.move(int(tx), int(ty))

        self._hide_timer.start(duration_ms)

    def show_zone_entry(
        self,
        act: Any,
        zone_name_ko: str,
        first_todo: str,
        next_zone_ko: str,
        poe_rect: Optional[WindowRectInfo] = None,
        duration_ms: int = 7000,
    ) -> None:
        title = f"📍 [액트 {act} · {zone_name_ko}] 진입"
        body = f"지금 할 일: {first_todo}  |  → 다음 이동: {next_zone_ko}"
        self._show_styled(
            title=title,
            body=body,
            bg="rgba(12, 24, 40, 236)",
            border="#5FD3FF",
            title_color="#8BE4FF",
            poe_rect=poe_rect,
            duration_ms=duration_ms,
        )

    def show_level_up(
        self,
        level: int,
        tip_text: str,
        poe_rect: Optional[WindowRectInfo] = None,
        duration_ms: int = 8000,
    ) -> None:
        title = f"⚡ Lv.{level} 달성!"
        self._show_styled(
            title=title,
            body=tip_text,
            bg="rgba(38, 30, 14, 238)",
            border="#F2D27A",
            title_color="#FFE28A",
            poe_rect=poe_rect,
            duration_ms=duration_ms,
        )

    def show_custom_banner(
        self,
        title: str,
        body: str,
        poe_rect: Optional[WindowRectInfo] = None,
        duration_ms: int = 7000,
    ) -> None:
        self._show_styled(
            title=title or "❄ POE2 가이드 알림",
            body=body or "",
            bg="rgba(14, 26, 44, 238)",
            border="#38BDF8",
            title_color="#7EE0FF",
            poe_rect=poe_rect,
            duration_ms=duration_ms,
        )


class LiveStatusPill(QtWidgets.QWidget):
    """POE2 게임 화면 좌측 상단 안쪽에 뜨는 초슬림 반투명 클릭통과 상태 배지."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowFlags(
            QtCore.Qt.WindowType.FramelessWindowHint
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.Tool
        )
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        outer = QtWidgets.QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.pill = QtWidgets.QFrame(self)
        self.pill.setFixedHeight(28)
        self.pill.setStyleSheet(
            "QFrame { background-color: rgba(11, 16, 24, 195); "
            "border: 1px solid rgba(56, 189, 248, 170); border-radius: 14px; }"
        )
        lay = QtWidgets.QHBoxLayout(self.pill)
        lay.setContentsMargins(10, 0, 12, 0)
        lay.setSpacing(6)

        self.lbl_dot = QtWidgets.QLabel("●")
        self.lbl_dot.setStyleSheet(
            "color: #34D399; font-family: 'Malgun Gothic'; font-size: 11px; font-weight: bold; border: none; background: transparent;"
        )
        lay.addWidget(self.lbl_dot, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)

        self.lbl_text = QtWidgets.QLabel("가이드 ON")
        self.lbl_text.setStyleSheet(
            "color: #E6F4FF; font-family: 'Malgun Gothic'; font-size: 11px; font-weight: bold; border: none; background: transparent;"
        )
        lay.addWidget(self.lbl_text, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)

        outer.addWidget(self.pill)
        self._last_text: str = ""
        self._last_pos: Optional[tuple[int, int]] = None
        self._click_through_applied: bool = False

    def update_status(self, text: str, poe_rect: Optional[WindowRectInfo]) -> None:
        if not poe_rect or poe_rect.is_minimized or poe_rect.width < 200 or poe_rect.height < 120:
            if self.isVisible():
                self.hide()
            return

        if text != self._last_text:
            self._last_text = text
            self.lbl_text.setText(text)
            self.pill.adjustSize()
            self.adjustSize()

        if not self.isVisible():
            self.show()
            self._click_through_applied = False

        hwnd = int(self.winId())
        if not self._click_through_applied:
            set_window_click_through(hwnd, True)
            set_exclude_from_capture(hwnd, True)
            self._click_through_applied = True

        tx = int(poe_rect.left + 14)
        ty = int(poe_rect.top + 38)
        if self._last_pos != (tx, ty):
            self._last_pos = (tx, ty)
            if not move_window_physical(hwnd, tx, ty):
                self.move(tx, ty)
