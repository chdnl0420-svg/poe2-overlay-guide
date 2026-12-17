"""장착 장비 등록·비교 로직 및 4초 반투명 업그레이드 하이라이트 토스트 배너."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass, field
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from PySide6 import QtCore, QtGui, QtWidgets

from clipboard_eval import ItemEvaluation
from win_utils import (
    WindowRectInfo,
    get_window_rect_physical,
    move_window_physical,
    set_exclude_from_capture,
    set_window_click_through,
    set_window_no_activate,
)


@dataclass
class ComparisonResult:
    status: str  # "upgrade" | "keep" | "no_equipped"
    delta: int
    headline: str
    detail: str
    gained_mods: List[str] = field(default_factory=list)
    equipped_name: str = ""
    equipped_score: Optional[int] = None
    missing_mods: List[str] = field(default_factory=list)


@dataclass
class ActionVerdict:
    action_key: str  # "equip" | "sell" | "salvage"
    badge_text: str
    reason: str
    bg_color: str
    border_color: str
    accent_color: str


def is_cursor_in_equipped_slot_area(
    cursor_xy: Optional[Tuple[int, int]],
    poe_rect: Optional[WindowRectInfo],
) -> bool:
    """커서 물리 좌표가 POE2 인벤토리(I) 우측 상단 장착 슬롯 영역(x: 62~99%, y: 8~50%) 안인지 판별합니다."""
    if cursor_xy is None or poe_rect is None or poe_rect.is_minimized:
        return False
    if poe_rect.width < 300 or poe_rect.height < 250:
        return False
    cx, cy = int(cursor_xy[0]), int(cursor_xy[1])
    rel_x = (cx - int(poe_rect.left)) / float(poe_rect.width)
    rel_y = (cy - int(poe_rect.top)) / float(poe_rect.height)
    return (0.62 <= rel_x <= 0.99) and (0.08 <= rel_y <= 0.50)


def is_same_as_equipped(
    ev: Optional[ItemEvaluation],
    equipped_record: Optional[Dict[str, Any]],
) -> bool:
    """Ctrl+C한 아이템이 현재 해당 부위에 이미 등록된 내 장비와 동일한지 판별합니다."""
    if ev is None or not isinstance(equipped_record, dict):
        return False
    eq_name = str(equipped_record.get("name", "")).strip()
    if not eq_name or eq_name != str(ev.name or "").strip():
        return False
    if int(equipped_record.get("score", -1)) != int(ev.score):
        return False
    raw_labels = equipped_record.get("mod_labels")
    if raw_labels is None:
        raw_labels = equipped_record.get("matched_labels")
    eq_labels = tuple(sorted(str(x) for x in (raw_labels or [])))
    ev_labels = tuple(sorted(m.label for m in ev.matched_mods))
    return eq_labels == ev_labels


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
            detail=f"감지 옵션: {top_mods} · 아래 버튼으로 내 장비를 등록하면 1:1 비교됩니다.",
            gained_mods=[m.label for m in candidate.matched_mods],
            equipped_name="",
            equipped_score=None,
            missing_mods=[],
        )

    eq_score = int(equipped_record.get("score", 0))
    eq_name = str(equipped_record.get("name", "장착 장비"))
    eq_mods = list(equipped_record.get("mod_labels", []))
    eq_mod_set = set(eq_mods)
    cand_mods = [m.label for m in candidate.matched_mods]
    cand_mod_set = set(cand_mods)
    gained = [m for m in cand_mods if m not in eq_mod_set]
    missing = [m for m in eq_mods if m not in cand_mod_set]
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
            equipped_name=eq_name,
            equipped_score=eq_score,
            missing_mods=missing,
        )

    if missing:
        detail = f"기존 '{eq_name}' 대비 부족 옵션: {', '.join(missing[:3])}"
    else:
        detail = f"기존 '{eq_name}' ({eq_score}점)과 비슷하거나 낮습니다."
    return ComparisonResult(
        status="keep",
        delta=delta,
        headline=f"▼ 현재 장착 장비 유지 ({delta:+d}점)",
        detail=detail,
        gained_mods=gained,
        equipped_name=eq_name,
        equipped_score=eq_score,
        missing_mods=missing,
    )


def decide_item_action(
    ev: Optional[ItemEvaluation],
    comp: ComparisonResult,
    quote: Optional[Any] = None,
) -> ActionVerdict:
    """빌드 적합도·장착 장비 비교·실시간 거래소 시세를 종합해 3단 결론을 산출합니다."""
    score = int(ev.score) if ev is not None else int(max(0, comp.delta))
    slot_key = str(ev.slot_key) if ev is not None else "unknown"

    div_val = getattr(quote, "divine_value", None) if quote is not None else None
    ex_val = getattr(quote, "exalt_value", None) if quote is not None else None
    quote_found = bool(getattr(quote, "found", False)) if quote is not None else False
    is_valuable = quote_found and (
        (isinstance(div_val, (int, float)) and div_val >= 0.05)
        or (isinstance(ex_val, (int, float)) and ex_val >= 2.0)
    )

    # 1) 착용 추천: 빌드 부위이고 업그레이드이거나(장착 대비 +5점↑), 빈 슬롯에 쓸 만한 등급(25점↑)
    if slot_key != "unknown" and (
        comp.status == "upgrade" or (comp.status == "no_equipped" and score >= 25)
    ):
        reason = (
            f"장착 장비 대비 +{comp.delta}점 업그레이드"
            if comp.status == "upgrade"
            else f"빌드 적합도 {score}점 (등급 {ev.grade if ev else '-'})"
        )
        return ActionVerdict(
            action_key="equip",
            badge_text="✅ 착용 추천",
            reason=reason,
            bg_color="rgba(12, 42, 34, 242)",
            border_color="#34D399",
            accent_color="#6EE7B7",
        )

    # 2) 거래소 판매 추천: 착용은 아니지만 실시간 시세가 2엑잘/디바인 이상
    if is_valuable:
        summary = getattr(quote, "summary", "") or "거래소 시세 높음"
        return ActionVerdict(
            action_key="sell",
            badge_text="💰 거래소 판매 추천",
            reason=f"내 빌드 착용 비추천이지만 시세 높음 ({summary})",
            bg_color="rgba(42, 33, 14, 242)",
            border_color="#E0B05C",
            accent_color="#FDE08D",
        )

    # 3) 상점 분해 · 버림
    if comp.status == "keep":
        reason = f"현재 장착 장비보다 낮거나 비슷 ({comp.delta:+d}점)"
    else:
        reason = f"빌드 유효 옵션 부족 ({score}점)"
    return ActionVerdict(
        action_key="salvage",
        badge_text="🗑️ 상점 분해 · 버림",
        reason=reason,
        bg_color="rgba(24, 28, 36, 238)",
        border_color="#F59E0B" if score >= 15 else "#64748B",
        accent_color="#FBBF24" if score >= 15 else "#CBD5E1",
    )


class UpgradeToastBanner(QtWidgets.QWidget):
    """게임 내 Ctrl+C 직후 우측 상단에 뜨는 클릭 가능한 인게임 아이템 판정 · 장비 비교 카드."""

    register_equipped_requested = QtCore.Signal()
    open_trade_requested = QtCore.Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self._last_ev: Optional[ItemEvaluation] = None
        self._last_comp: Optional[ComparisonResult] = None
        self._last_quote: Optional[Any] = None
        self._last_poe_rect: Optional[WindowRectInfo] = None
        self._last_duration_ms: int = 9000
        self._is_already_equipped: bool = False
        self._current_trade_url: str = ""
        self._dismissed_by_user: bool = False
        self._styled_hwnd: int = 0
        self._last_trade_open_ts: float = 0.0

        self.setWindowFlags(
            QtCore.Qt.WindowType.FramelessWindowHint
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.Tool
        )
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.box = QtWidgets.QFrame(self)
        lay = QtWidgets.QVBoxLayout(self.box)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(6)

        # 1) 상단 1줄 큰 결론 배지 + 닫기 버튼
        top_row = QtWidgets.QHBoxLayout()
        top_row.setSpacing(8)
        self.lbl_badge = QtWidgets.QLabel("")
        self.lbl_badge.setStyleSheet(
            "font-family: 'Malgun Gothic'; font-size: 15px; font-weight: bold; color: #6EE7B7;"
        )
        top_row.addWidget(self.lbl_badge, 1)

        self.btn_close_top = QtWidgets.QPushButton("×")
        self.btn_close_top.setFixedSize(24, 24)
        self.btn_close_top.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.btn_close_top.setStyleSheet(
            "QPushButton { background: rgba(255,255,255,16); color: #CBD5E1; border: 1px solid rgba(255,255,255,35); "
            "border-radius: 5px; font-size: 14px; font-weight: bold; }"
            "QPushButton:hover { background: rgba(248,113,113,120); color: #FFFFFF; }"
        )
        self.btn_close_top.pressed.connect(self.dismiss_by_user)
        self.btn_close_top.clicked.connect(self.dismiss_by_user)
        top_row.addWidget(self.btn_close_top)
        lay.addLayout(top_row)

        # 2) 아이템 이름 · 등급 · 점수 요약 (호환용 lbl_head 유지)
        self.lbl_head = QtWidgets.QLabel("")
        self.lbl_head.setWordWrap(True)
        self.lbl_head.setStyleSheet(
            "font-family: 'Malgun Gothic'; font-size: 13px; font-weight: bold; color: #F8FAFC;"
        )
        lay.addWidget(self.lbl_head)

        # 3) 현재 장착 장비 vs 새 아이템 1:1 비교 박스
        self.compare_box = QtWidgets.QFrame(self.box)
        self.compare_box.setStyleSheet(
            "QFrame { background-color: rgba(8, 14, 24, 175); border: 1px solid rgba(148, 163, 184, 65); border-radius: 7px; }"
        )
        c_lay = QtWidgets.QVBoxLayout(self.compare_box)
        c_lay.setContentsMargins(10, 7, 10, 7)
        c_lay.setSpacing(3)

        self.lbl_compare_line = QtWidgets.QLabel("")
        self.lbl_compare_line.setWordWrap(True)
        self.lbl_compare_line.setStyleSheet(
            "font-family: 'Malgun Gothic'; font-size: 12px; font-weight: bold; color: #E2E8F0; border: none; background: transparent;"
        )
        c_lay.addWidget(self.lbl_compare_line)

        self.lbl_detail = QtWidgets.QLabel("")
        self.lbl_detail.setWordWrap(True)
        self.lbl_detail.setStyleSheet(
            "font-family: 'Malgun Gothic'; font-size: 11px; color: #BFD4E8; border: none; background: transparent;"
        )
        c_lay.addWidget(self.lbl_detail)
        lay.addWidget(self.compare_box)

        # 4) 레벨·구간 컨텍스트 경고/팁
        self.lbl_context = QtWidgets.QLabel("")
        self.lbl_context.setWordWrap(True)
        self.lbl_context.setStyleSheet("font-family: 'Malgun Gothic'; font-size: 11px; color: #9EDFFF;")
        self.lbl_context.setVisible(False)
        lay.addWidget(self.lbl_context)

        # 5) 실시간 거래소 시세 줄
        self.lbl_price = QtWidgets.QLabel("")
        self.lbl_price.setWordWrap(True)
        self.lbl_price.setStyleSheet(
            "font-family: 'Malgun Gothic'; font-size: 12px; font-weight: bold; color: #F2D27A;"
        )
        self.lbl_price.setVisible(False)
        lay.addWidget(self.lbl_price)

        # 6) 하단 원클릭 버튼 행
        btn_row = QtWidgets.QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_register_eq = QtWidgets.QPushButton("📌 내 현재 장비로 등록")
        self.btn_register_eq.setFixedHeight(28)
        self.btn_register_eq.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.btn_register_eq.setStyleSheet(
            "QPushButton { background-color: #0E3A54; color: #E6F7FF; border: 1px solid #38BDF8; "
            "border-radius: 6px; padding: 3px 10px; font-family: 'Malgun Gothic'; font-size: 11px; font-weight: bold; }"
            "QPushButton:hover { background-color: #16557A; }"
            "QPushButton:disabled { background-color: #1E293B; color: #64748B; border-color: #334155; }"
        )
        self.btn_register_eq.pressed.connect(self._on_register_clicked)
        self.btn_register_eq.clicked.connect(self._on_register_clicked)
        btn_row.addWidget(self.btn_register_eq, 1)

        self.btn_open_trade = QtWidgets.QPushButton("🌐 거래소에서 보기")
        self.btn_open_trade.setFixedHeight(28)
        self.btn_open_trade.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.btn_open_trade.setStyleSheet(
            "QPushButton { background-color: #2B2412; color: #FDE68A; border: 1px solid #C99846; "
            "border-radius: 6px; padding: 3px 10px; font-family: 'Malgun Gothic'; font-size: 11px; font-weight: bold; }"
            "QPushButton:hover { background-color: #3F3319; color: #FFFFFF; }"
        )
        self.btn_open_trade.pressed.connect(self._on_open_trade_clicked)
        self.btn_open_trade.clicked.connect(self._on_open_trade_clicked)
        self.btn_open_trade.setVisible(False)
        btn_row.addWidget(self.btn_open_trade)

        self.btn_close_bottom = QtWidgets.QPushButton("닫기")
        self.btn_close_bottom.setFixedHeight(28)
        self.btn_close_bottom.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.btn_close_bottom.setStyleSheet(
            "QPushButton { background-color: #1E293B; color: #CBD5E1; border: 1px solid #475569; "
            "border-radius: 6px; padding: 3px 12px; font-family: 'Malgun Gothic'; font-size: 11px; font-weight: bold; }"
            "QPushButton:hover { border-color: #94A3B8; color: #FFFFFF; }"
        )
        self.btn_close_bottom.pressed.connect(self.dismiss_by_user)
        self.btn_close_bottom.clicked.connect(self.dismiss_by_user)
        btn_row.addWidget(self.btn_close_bottom)
        lay.addLayout(btn_row)

        outer.addWidget(self.box)

        self._hide_timer = QtCore.QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.hide)

    def dismiss_by_user(self) -> None:
        """사용자가 닫기(×/닫기) 버튼을 눌렀을 때 즉시 타이머를 멈추고 카드를 숨깁니다."""
        self._hide_timer.stop()
        self._dismissed_by_user = True
        self.hide()

    def _on_register_clicked(self) -> None:
        if not self.btn_register_eq.isEnabled():
            return
        self.btn_register_eq.setText("✅ 등록 완료!")
        self.btn_register_eq.setEnabled(False)
        self.register_equipped_requested.emit()
        self._hide_timer.stop()
        QtCore.QTimer.singleShot(350, self.hide)

    def _on_open_trade_clicked(self) -> None:
        if not self._current_trade_url:
            return
        now = time.monotonic()
        if (now - self._last_trade_open_ts) < 0.5:
            return
        self._last_trade_open_ts = now
        self.open_trade_requested.emit(self._current_trade_url)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.RightButton:
            self.dismiss_by_user()
            event.accept()
            return
        super().mousePressEvent(event)

    def _hit_test_banner_button(self, lx: float, ly: float) -> Optional[str]:
        """배너 로컬 논리 좌표(lx, ly)가 닫기/등록/거래소 버튼(±6px 여유 마진) 안에 있는지 판정합니다."""
        pt = QtCore.QPoint(int(round(lx)), int(round(ly)))
        candidates = (
            ("close_top", self.btn_close_top),
            ("close_bottom", self.btn_close_bottom),
            ("register", self.btn_register_eq),
            ("trade", self.btn_open_trade),
        )
        for name, btn in candidates:
            if not btn.isVisible():
                continue
            top_left = btn.mapTo(self, QtCore.QPoint(0, 0))
            rect = QtCore.QRect(top_left, btn.size()).adjusted(-6, -6, 6, 6)
            if rect.contains(pt):
                return name
        return None

    def nativeEvent(self, eventType: Any, message: Any) -> Tuple[bool, int]:
        if sys.platform == "win32" and eventType in (b"windows_generic_MSG", "windows_generic_MSG"):
            try:
                msg = ctypes.cast(int(message), ctypes.POINTER(wintypes.MSG)).contents
                if msg.message == 0x0021:  # WM_MOUSEACTIVATE -> 게임 포커스는 안 뺏고 클릭은 그대로 통과
                    return True, 3  # MA_NOACTIVATE
                if msg.message == 0x0204:  # WM_RBUTTONDOWN -> 카드 우클릭 즉시 닫기
                    self.dismiss_by_user()
                    return True, 0
                if msg.message == 0x0201:  # WM_LBUTTONDOWN -> 버튼 직접 히트테스트로 누락 원천 차단
                    raw_x = ctypes.c_short(int(msg.lParam) & 0xFFFF).value
                    raw_y = ctypes.c_short((int(msg.lParam) >> 16) & 0xFFFF).value
                    dpr = max(1.0, float(self.devicePixelRatioF()))
                    hit = self._hit_test_banner_button(raw_x / dpr, raw_y / dpr)
                    if hit in ("close_top", "close_bottom"):
                        self.dismiss_by_user()
                        return True, 0
                    if hit == "register":
                        self._on_register_clicked()
                        return True, 0
                    if hit == "trade":
                        self._on_open_trade_clicked()
                        return True, 0
            except Exception:
                pass
        return super().nativeEvent(eventType, message)

    def enterEvent(self, event: QtCore.QEvent) -> None:
        self._hide_timer.stop()
        super().enterEvent(event)

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        if self.isVisible():
            self._hide_timer.start(max(3500, self._last_duration_ms // 2))
        super().leaveEvent(event)

    def _apply_verdict_style(self, verdict: ActionVerdict) -> None:
        self.box.setStyleSheet(
            f"QFrame {{ background-color: {verdict.bg_color}; border: 2px solid {verdict.border_color}; border-radius: 10px; }}"
        )
        self.lbl_badge.setStyleSheet(
            f"font-family: 'Malgun Gothic'; font-size: 15px; font-weight: bold; color: {verdict.accent_color};"
        )
        self.lbl_badge.setText(f"{verdict.badge_text}  ·  {verdict.reason}")

    def _place_card(self, poe_rect: Optional[WindowRectInfo]) -> None:
        hwnd = int(self.winId())
        # 반복 Ctrl+C / 비동기 시세 갱신 시 SetWindowLong 연타로 히트테스트가 꼬이지 않도록 hwnd당 1회만 적용
        if hwnd != self._styled_hwnd:
            set_window_click_through(hwnd, False)
            set_window_no_activate(hwnd)
            set_exclude_from_capture(hwnd, True)
            self._styled_hwnd = hwnd

        phys = get_window_rect_physical(hwnd)
        phys_w = (phys[2] - phys[0]) if phys else self.width()
        phys_h = (phys[3] - phys[1]) if phys else self.height()

        if poe_rect and not poe_rect.is_minimized and poe_rect.width >= 300:
            # POE2 창 우측 상단 안쪽에 깔끔하게 배치 (중앙 시야·좌측 채팅 방해 없음)
            tx = poe_rect.right - phys_w - 24
            ty = poe_rect.top + 68
            tx = max(poe_rect.left + 12, min(tx, poe_rect.right - phys_w - 8))
            ty = max(poe_rect.top + 42, min(ty, poe_rect.bottom - phys_h - 12))
            if not move_window_physical(hwnd, tx, ty):
                self.move(int(tx), int(ty))
        else:
            screen = QtGui.QGuiApplication.primaryScreen()
            g = screen.geometry() if screen else QtCore.QRect(0, 0, 1920, 1080)
            tx = g.right() - self.width() - 24
            ty = g.top() + 68
            self.move(int(tx), int(ty))
        self.raise_()

    def show_comparison(
        self,
        comp: ComparisonResult,
        poe_rect: Optional[WindowRectInfo] = None,
        duration_ms: int = 9000,
        context_line: str = "",
        price_line: str = "",
        ev: Optional[ItemEvaluation] = None,
        quote: Optional[Any] = None,
        is_already_equipped: bool = False,
    ) -> None:
        self._last_ev = ev
        self._last_comp = comp
        self._last_quote = quote
        self._last_poe_rect = poe_rect
        self._last_duration_ms = max(4000, int(duration_ms))
        self._is_already_equipped = bool(is_already_equipped)
        self._dismissed_by_user = False
        self._hide_timer.stop()

        if self._is_already_equipped:
            verdict = ActionVerdict(
                action_key="equipped",
                badge_text="🛡️ 현재 장착 중인 내 장비",
                reason="이미 내 장비로 등록되어 있습니다",
                bg_color="rgba(12, 26, 44, 242)",
                border_color="#38BDF8",
                accent_color="#7DD3FC",
            )
        else:
            verdict = decide_item_action(ev, comp, quote)
        self._apply_verdict_style(verdict)

        self.btn_register_eq.setVisible(not self._is_already_equipped)
        if ev is not None:
            rar = ev.rarity or "-"
            self.lbl_head.setText(f"[{ev.slot_label_ko}] {ev.name}  ({rar} · 등급 {ev.grade} · {ev.score}점)")
            self.btn_register_eq.setEnabled(ev.slot_key != "unknown" and not self._is_already_equipped)
            self.btn_register_eq.setText(f"📌 내 현재 [{ev.slot_label_ko}] 장비로 등록" if ev.slot_key != "unknown" else "📌 미분류 부위")
        else:
            self.lbl_head.setText(comp.headline)
            self.btn_register_eq.setEnabled(False)

        # 1:1 장착 장비 비교 문구
        if comp.equipped_score is not None and comp.equipped_name:
            cand_score = ev.score if ev is not None else (comp.equipped_score + comp.delta)
            cand_name = ev.name if ev is not None else "새 아이템"
            arrow = f"▲ +{comp.delta}점 업그레이드!" if comp.delta >= 5 else f"▼ {comp.delta:+d}점 하위/비슷"
            self.lbl_compare_line.setText(
                f"현재 장착: {comp.equipped_name} ({comp.equipped_score}점)\n"
                f"새 아이템: {cand_name} ({cand_score}점)  →  {arrow}"
            )
            diff_parts: List[str] = []
            if comp.gained_mods:
                diff_parts.append(f"▲ 우위: {', '.join(comp.gained_mods[:3])}")
            if comp.missing_mods:
                diff_parts.append(f"▼ 부족: {', '.join(comp.missing_mods[:3])}")
            self.lbl_detail.setText("  |  ".join(diff_parts) if diff_parts else comp.detail)
        else:
            self.lbl_compare_line.setText("현재 부위 내 장비 미등록 → 아래 버튼으로 등록하면 즉시 1:1 비교")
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

        self._current_trade_url = str(getattr(quote, "trade_url", "") or "")
        self.btn_open_trade.setVisible(bool(self._current_trade_url))

        self.setFixedWidth(440)
        self.adjustSize()
        self.show()
        self._place_card(poe_rect)
        self._hide_timer.start(self._last_duration_ms)

    def update_price_line(self, price_line: str) -> None:
        if not price_line or self._dismissed_by_user or not self.isVisible():
            return
        self.lbl_price.setText(price_line)
        self.lbl_price.setVisible(True)
        self.adjustSize()

    def update_price_quote(self, quote: Any, price_line: str = "") -> None:
        """비동기 시세 도착 시 가격 줄과 3단 결론 배지, 거래소 열기 버튼을 함께 갱신합니다."""
        if self._dismissed_by_user or not self.isVisible():
            return
        self._last_quote = quote
        q_found = bool(getattr(quote, "found", False))
        q_summary = str(getattr(quote, "summary", "") or "").strip()
        if price_line and (q_found or q_summary):
            self.lbl_price.setText(price_line)
            self.lbl_price.setVisible(True)
        else:
            # 비거래 아이템·매물 0건일 때는 거슬리는 실패 문구 대신 시세 줄을 깔끔히 숨김
            self.lbl_price.setVisible(False)
        trade_url = str(getattr(quote, "trade_url", "") or "")
        self._current_trade_url = trade_url
        self.btn_open_trade.setVisible(bool(trade_url) and (q_found or bool(q_summary)))
        if self._last_comp is not None and not self._is_already_equipped:
            verdict = decide_item_action(self._last_ev, self._last_comp, quote)
            self._apply_verdict_style(verdict)
        self.adjustSize()
        if self.isVisible() and not self._dismissed_by_user:
            self._place_card(self._last_poe_rect)

    def show_gem_guide(
        self,
        result: Dict[str, Any],
        poe_rect: Optional[WindowRectInfo] = None,
        duration_ms: int = 9000,
        price_line: str = "",
    ) -> None:
        """스킬젬·정신력젬·보조젬·미가공 젬 Ctrl+C 시 인게임 가이드 카드를 표시합니다."""
        self._last_ev = None
        self._last_comp = None
        self._last_quote = None
        self._last_poe_rect = poe_rect
        self._last_duration_ms = max(4000, int(duration_ms))
        self._dismissed_by_user = False
        self._hide_timer.stop()

        v_kind = str(result.get("verdict_kind", "skip"))
        palette = {
            "equip": ("rgba(12, 42, 34, 242)", "#34D399", "#6EE7B7"),
            "replace": ("rgba(12, 30, 48, 242)", "#38BDF8", "#7DD3FC"),
            "keep": ("rgba(42, 33, 14, 242)", "#E0B05C", "#FDE08D"),
            "skip": ("rgba(24, 28, 36, 238)", "#64748B", "#CBD5E1"),
        }
        bg_c, border_c, accent_c = palette.get(v_kind, palette["skip"])
        self.box.setStyleSheet(
            f"QFrame {{ background-color: {bg_c}; border: 2px solid {border_c}; border-radius: 10px; }}"
        )
        self.lbl_badge.setStyleSheet(
            f"font-family: 'Malgun Gothic'; font-size: 15px; font-weight: bold; color: {accent_c};"
        )
        self.lbl_badge.setText(str(result.get("verdict_badge", "💎 젬 가이드")))

        cat = str(result.get("gem_category", "스킬 젬"))
        gname = str(result.get("gem_name", "젬"))
        glv = result.get("gem_level")
        lv_txt = f"  (Lv.{glv})" if glv is not None and f"Lv.{glv}" not in gname else ""
        self.lbl_head.setText(f"[{cat}] {gname}{lv_txt}")

        where_txt = str(result.get("where_to_socket", ""))
        replace_txt = str(result.get("replace_target", ""))
        top3 = list(result.get("recommended_top3") or [])
        summary_lines = [str(x) for x in (result.get("summary_lines") or []) if str(x).strip()]

        if result.get("is_uncut") and top3:
            top_lines = [f"{i + 1}. {it.get('name_ko', '')} — {it.get('socket_target', '')}" for i, it in enumerate(top3[:3])]
            self.lbl_compare_line.setText("지금 깎기 추천 TOP 3:\n" + "\n".join(top_lines))
            self.lbl_detail.setText(f"🔄 1순위 교체 안내: {replace_txt}" if replace_txt else "")
        else:
            self.lbl_compare_line.setText(
                f"📍 장착 위치: {where_txt}\n🔄 교체 대상: {replace_txt}"
            )
            self.lbl_detail.setText("\n".join(summary_lines[-2:]) if summary_lines else "")

        rec_sup = list(result.get("recommended_supports") or [])
        if rec_sup:
            self.lbl_context.setText(f"추천 보조젬: {', '.join(rec_sup[:5])}")
            self.lbl_context.setVisible(True)
        elif result.get("stage_label"):
            self.lbl_context.setText(f"적용 구간: {result['stage_label']}")
            self.lbl_context.setVisible(True)
        else:
            self.lbl_context.setVisible(False)

        if price_line:
            self.lbl_price.setText(price_line)
            self.lbl_price.setVisible(True)
        else:
            self.lbl_price.setVisible(False)
        self._current_trade_url = str(result.get("trade_url") or "")
        self.btn_open_trade.setVisible(bool(self._current_trade_url))
        # 젬 카드에서는 장비 등록 버튼 숨김 ([🌐 거래소에서 보기] + [닫기] 표시)
        self.btn_register_eq.setVisible(False)

        self.setFixedWidth(440)
        self.adjustSize()
        self.show()
        self._place_card(poe_rect)
        self._hide_timer.start(self._last_duration_ms)


class TutorialGuideBanner(QtWidgets.QWidget):
    """새 지역 진입(7초 자동 숨김) / 레벨업(수동 [× 닫기] 전용) 시 POE2 상단 중앙에 뜨는 튜토리얼 배너."""

    def __init__(self) -> None:
        super().__init__()
        self._pending_manual_close: bool = False
        self._last_poe_rect: Optional[WindowRectInfo] = None

        self.setWindowFlags(
            QtCore.Qt.WindowType.FramelessWindowHint
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.Tool
            | QtCore.Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.box = QtWidgets.QFrame(self)
        lay = QtWidgets.QVBoxLayout(self.box)
        lay.setContentsMargins(18, 10, 14, 10)
        lay.setSpacing(5)

        top_row = QtWidgets.QHBoxLayout()
        top_row.setSpacing(8)
        self.lbl_title = QtWidgets.QLabel("")
        self.lbl_title.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.lbl_title.setStyleSheet("font-family: 'Malgun Gothic'; font-size: 14px; font-weight: bold;")
        top_row.addWidget(self.lbl_title, 1)

        self.btn_close = QtWidgets.QPushButton("× 닫기")
        self.btn_close.setFixedHeight(24)
        self.btn_close.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.btn_close.setStyleSheet(
            "QPushButton { background: rgba(255,255,255,18); color: #FFE28A; border: 1px solid rgba(242,210,122,160); "
            "border-radius: 5px; padding: 0px 8px; font-family: 'Malgun Gothic'; font-size: 11px; font-weight: bold; }"
            "QPushButton:hover { background: rgba(248,113,113,160); color: #FFFFFF; border-color: #F87171; }"
        )
        self.btn_close.clicked.connect(self.dismiss_by_user)
        self.btn_close.setVisible(False)
        top_row.addWidget(self.btn_close)
        lay.addLayout(top_row)

        self.lbl_body = QtWidgets.QLabel("")
        self.lbl_body.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.lbl_body.setWordWrap(True)
        self.lbl_body.setStyleSheet("font-family: 'Malgun Gothic'; font-size: 12px; color: #E8F4FF;")
        lay.addWidget(self.lbl_body)

        outer.addWidget(self.box)

        self._hide_timer = QtCore.QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.hide)

    def dismiss_by_user(self) -> None:
        """사용자가 [× 닫기] 버튼을 직접 눌렀을 때만 수동 닫기 배너를 종료합니다."""
        self._pending_manual_close = False
        self._hide_timer.stop()
        self.hide()

    def has_pending_manual_banner(self) -> bool:
        return bool(self._pending_manual_close)

    @staticmethod
    def compute_bottom_center_pos(
        area_left: int,
        area_top: int,
        area_width: int,
        area_height: int,
        banner_w: int,
        banner_h: int,
    ) -> Tuple[int, int]:
        """상단 적·보스 체력 바를 피하고 최하단 경험치 바(하단 약 1.5~2%) 살짝 위에 배치할 좌표를 계산합니다."""
        tx = area_left + (area_width - banner_w) // 2
        bottom_margin = max(26, int(round(area_height * 0.028)))
        ty = area_top + area_height - banner_h - bottom_margin
        tx = max(area_left + 8, min(max(area_left + 8, area_left + area_width - banner_w - 8), tx))
        ty = max(area_top + 16, min(max(area_top + 16, area_top + area_height - banner_h - 16), ty))
        return (int(tx), int(ty))

    def _position_banner(self, poe_rect: Optional[WindowRectInfo], click_through: bool) -> None:
        hwnd = int(self.winId())
        set_window_click_through(hwnd, click_through)
        set_window_no_activate(hwnd)
        set_exclude_from_capture(hwnd, True)

        if poe_rect and not poe_rect.is_minimized and poe_rect.width >= 300:
            phys = get_window_rect_physical(hwnd)
            phys_w = (phys[2] - phys[0]) if phys else self.width()
            phys_h = (phys[3] - phys[1]) if phys else self.height()
            tx, ty = self.compute_bottom_center_pos(
                poe_rect.left, poe_rect.top, poe_rect.width, poe_rect.height, phys_w, phys_h
            )
            self._last_placed_pos = (tx, ty)
            if not move_window_physical(hwnd, tx, ty):
                self.move(int(tx), int(ty))
        else:
            screen = QtGui.QGuiApplication.primaryScreen()
            g = screen.geometry() if screen else QtCore.QRect(0, 0, 1920, 1080)
            tx, ty = self.compute_bottom_center_pos(
                g.left(), g.top(), g.width(), g.height(), self.width(), self.height()
            )
            self._last_placed_pos = (tx, ty)
            self.move(int(tx), int(ty))

    def restore_if_pending(self, poe_rect: Optional[WindowRectInfo]) -> None:
        """POE2가 다시 포그라운드로 돌아왔을 때 미확인 수동 닫기(레벨업) 안내를 복원합니다."""
        if not self._pending_manual_close:
            return
        self._last_poe_rect = poe_rect
        if not self.isVisible():
            self.show()
        self._position_banner(poe_rect, click_through=False)

    def _show_styled(
        self,
        title: str,
        body: str,
        bg: str,
        border: str,
        title_color: str,
        poe_rect: Optional[WindowRectInfo],
        duration_ms: int = 0,
        manual_close_only: bool = True,
    ) -> None:
        # 모든 상단 가이드(구역 입장·레벨업·일반 안내)는 사용자가 [× 닫기]를 직접 누를 때까지
        # 자동으로 닫히지 않도록 무조건 수동 닫기 전용으로 유지합니다.
        # (클릭 통과는 끄되 WS_EX_NOACTIVATE를 걸어 닫기 클릭 시에도 POE2 게임 포커스를 뺏지 않음)
        del duration_ms, manual_close_only
        self._pending_manual_close = True
        self._last_poe_rect = poe_rect
        self.btn_close.setVisible(True)

        self.box.setStyleSheet(
            f"QFrame {{ background-color: {bg}; border: 2px solid {border}; border-radius: 10px; }}"
        )
        self.lbl_title.setStyleSheet(
            f"font-family: 'Malgun Gothic'; font-size: 14px; font-weight: bold; color: {title_color};"
        )
        self.lbl_title.setText(title)
        self.lbl_body.setText(body)
        self.setFixedWidth(540)
        self.adjustSize()
        self.show()

        self._position_banner(poe_rect, click_through=False)
        self._hide_timer.stop()

    def show_zone_entry(
        self,
        act: Any,
        zone_name_ko: str,
        first_todo: str,
        next_zone_ko: str,
        poe_rect: Optional[WindowRectInfo] = None,
        duration_ms: int = 0,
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
            manual_close_only=True,
        )

    def show_level_up(
        self,
        level: int,
        tip_text: str,
        poe_rect: Optional[WindowRectInfo] = None,
        duration_ms: int = 0,
        manual_close_only: bool = True,
    ) -> None:
        """레벨업 안내: 수동 닫기 전용([× 닫기] 버튼을 누르기 전까지 자동 닫힘 없음)."""
        title = f"⚡ Lv.{level} 달성!"
        self._show_styled(
            title=title,
            body=tip_text,
            bg="rgba(38, 30, 14, 242)",
            border="#F2D27A",
            title_color="#FFE28A",
            poe_rect=poe_rect,
            duration_ms=duration_ms,
            manual_close_only=manual_close_only,
        )

    def show_custom_banner(
        self,
        title: str,
        body: str,
        poe_rect: Optional[WindowRectInfo] = None,
        duration_ms: int = 0,
    ) -> None:
        self._show_styled(
            title=title or "❄ POE2 가이드 알림",
            body=body or "",
            bg="rgba(14, 26, 44, 238)",
            border="#38BDF8",
            title_color="#7EE0FF",
            poe_rect=poe_rect,
            duration_ms=duration_ms,
            manual_close_only=True,
        )

    def show_guide(
        self,
        title: str,
        body: str,
        poe_rect: Optional[WindowRectInfo] = None,
        auto_close_ms: int = 0,
    ) -> None:
        """일반 상단 가이드 표시 진입점 (항상 수동 닫기 전용)."""
        self.show_custom_banner(title=title, body=body, poe_rect=poe_rect, duration_ms=auto_close_ms)


class LiveStatusPill(QtWidgets.QWidget):
    """POE2 게임 화면 좌측 상단 안쪽에 뜨는 초슬림 반투명 클릭통과 상태 배지."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowFlags(
            QtCore.Qt.WindowType.FramelessWindowHint
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.Tool
            | QtCore.Qt.WindowType.WindowDoesNotAcceptFocus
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


def is_cursor_in_item_hover_zone(
    cursor_xy: Optional[Tuple[int, int]],
    poe_rect: Optional[WindowRectInfo],
) -> bool:
    """커서가 POE2 우측 인벤토리·장착창 또는 좌측 보관함·상인창 영역 안인지 판별합니다 (전투 중앙 영역 제외)."""
    if cursor_xy is None or poe_rect is None or poe_rect.is_minimized:
        return False
    if poe_rect.width < 300 or poe_rect.height < 250:
        return False
    cx, cy = int(cursor_xy[0]), int(cursor_xy[1])
    rel_x = (cx - int(poe_rect.left)) / float(poe_rect.width)
    rel_y = (cy - int(poe_rect.top)) / float(poe_rect.height)
    in_right_inv = (0.62 <= rel_x <= 0.99) and (0.08 <= rel_y <= 0.89)
    in_left_stash = (0.01 <= rel_x <= 0.39) and (0.10 <= rel_y <= 0.89)
    return in_right_inv or in_left_stash


def detect_item_tooltip_rect_bgr(
    frame_bgr: Any,
    cursor_rel_xy: Tuple[int, int],
    is_right_panel: bool = True,
) -> Optional[Tuple[int, int, int, int]]:
    """POE2 창 캡처(BGR)에서 현재 커서 근처의 네이티브 아이템 상세창 경계 (x0, y0, x1, y1)를 픽셀 단위로 탐지합니다."""
    if frame_bgr is None or not hasattr(frame_bgr, "shape") or len(frame_bgr.shape) != 3:
        return None
    try:
        import cv2
        import numpy as np
    except Exception:
        return None

    h_img, w_img = frame_bgr.shape[:2]
    if w_img < 300 or h_img < 200:
        return None
    cx, cy = int(cursor_rel_xy[0]), int(cursor_rel_xy[1])

    # 커서 주변 검색 ROI만 크롭해 초고속(<5ms) 처리 (거대한 고정 인벤토리 전체가 잡히지 않도록 세로 범위 제한)
    if is_right_panel:
        rx0 = max(0, cx - int(w_img * 0.48))
        rx1 = min(w_img, cx + int(w_img * 0.14))
    else:
        rx0 = max(0, cx - int(w_img * 0.16))
        rx1 = min(w_img, cx + int(w_img * 0.48))
    ry0 = max(0, cy - int(h_img * 0.48))
    ry1 = min(h_img, cy + int(h_img * 0.22))
    if rx1 - rx0 < 120 or ry1 - ry0 < 70:
        return None

    roi_bgr = frame_bgr[ry0:ry1, rx0:rx1]
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    # POE2 아이템 상세창 본문은 매우 어두운(<=20) 불투명/반투명 사각형; 가로 방향 텍스트 틈만 닫음
    dark = (gray <= 20).astype(np.uint8) * 255
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, int(w_img * 0.018)), 3))
    h_closed = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, hk)
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (5, max(7, int(h_img * 0.024))))
    clean = cv2.morphologyEx(h_closed, cv2.MORPH_OPEN, vk)

    cnts, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: Optional[Tuple[float, int, int, int, int]] = None
    min_w = max(140, int(w_img * 0.12))
    max_w = int(w_img * 0.46)
    min_h = max(55, int(h_img * 0.06))
    max_h = int(h_img * 0.54)

    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w < min_w or w > max_w or h < min_h or h > max_h:
            continue
        gx, gy = rx0 + x, ry0 + y
        if is_right_panel and (gx + w * 0.5) > cx + int(w_img * 0.06):
            continue
        area_ratio = cv2.contourArea(c) / float(w * h)
        if area_ratio < 0.58:
            continue
        dx = max(gx - cx, 0, cx - (gx + w))
        dy = max(gy - cy, 0, cy - (gy + h))
        dist = (dx * dx + dy * dy) ** 0.5
        score = dist - w * 0.14
        if best is None or score < best[0]:
            best = (score, gx, gy, gx + w, gy + h)

    if best is None:
        return None
    _, x0, y0, x1, y1 = best
    # 상단 장식 헤더 바(고유 주황/희귀 노랑/마법 파랑) 높이만큼 위쪽 경계 확장
    hdr_pad = max(16, int(round(h_img * 0.044)))
    y0_top = max(0, y0 - hdr_pad)
    return (int(x0), int(y0_top), int(x1), int(y1))


def compute_hover_popup_position(
    cursor_xy: Tuple[int, int],
    poe_rect: Optional[WindowRectInfo],
    popup_size: Tuple[int, int] = (260, 128),
    tooltip_rect: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[int, int]:
    """POE2 아이템 상세창(툴팁) 바로 왼쪽에 겹치지 않게 바짝 붙도록 소형 팝업 물리 좌표를 계산합니다."""
    cx, cy = int(cursor_xy[0]), int(cursor_xy[1])
    pw, ph = max(180, int(popup_size[0])), max(72, int(popup_size[1]))
    gap = 10
    if poe_rect is None or poe_rect.width < 300 or poe_rect.height < 250:
        if tooltip_rect is not None:
            tx0, ty0, _, _ = tooltip_rect
            return max(8, int(tx0) - pw - gap), max(8, int(ty0))
        return cx + 24, max(8, cy - ph // 2)

    left_lim = int(poe_rect.left) + 8
    top_lim = int(poe_rect.top) + 8
    right_lim = int(poe_rect.left) + int(poe_rect.width) - pw - 8
    bottom_lim = int(poe_rect.top) + int(poe_rect.height) - ph - 8

    # 1순위: OpenCV로 실제 탐지한 POE2 아이템 상세창 경계(tooltip_rect) 기준 왼쪽 바짝·상단 정렬 배치
    if tooltip_rect is not None:
        tx0, ty0, tx1, _ty1 = tooltip_rect
        tx = int(tx0) - pw - gap
        if tx < left_lim:
            # 왼쪽 공간이 부족하면 상세창 오른쪽에 겹치지 않게 배치
            tx = int(tx1) + gap
        ty = int(ty0)
        tx = max(left_lim, min(right_lim, tx))
        ty = max(top_lim, min(bottom_lim, ty))
        return int(tx), int(ty)

    # 2순위(폴백): 화면 캡처가 없을 때는 넓은 고유 활 상세창도 겹치지 않도록 넉넉한 폭(27%) 적용
    rel_x = (cx - int(poe_rect.left)) / float(poe_rect.width)
    native_tooltip_w = max(520, min(720, int(round(poe_rect.width * 0.27))))

    if rel_x >= 0.50:
        tx = cx - native_tooltip_w - pw - gap
        if tx < left_lim:
            tx = cx + 26
    else:
        tx = cx + native_tooltip_w + gap
        if tx > right_lim:
            tx = cx - pw - 26

    ty = cy - int(ph * 0.45)
    tx = max(left_lim, min(right_lim, tx))
    ty = max(top_lim, min(bottom_lim, ty))
    return int(tx), int(ty)


class HoverItemEvalPopup(QtWidgets.QWidget):
    """인벤토리/장착창 호버 즉시 아이템 상세창 옆에 바짝 붙어 뜨는 초소형 핵심 평가 팝업 (클릭 통과)."""

    def __init__(self) -> None:
        super().__init__()
        self._styled_hwnd: int = 0
        self.setWindowFlags(
            QtCore.Qt.WindowType.FramelessWindowHint
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.Tool
            | QtCore.Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setMinimumWidth(220)
        self.setMaximumWidth(272)

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.box = QtWidgets.QFrame(self)
        lay = QtWidgets.QVBoxLayout(self.box)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(4)

        self.lbl_badge = QtWidgets.QLabel("")
        self.lbl_badge.setStyleSheet(
            "font-family: 'Malgun Gothic'; font-size: 12px; font-weight: bold; color: #6EE7B7; border: none; background: transparent;"
        )
        lay.addWidget(self.lbl_badge)

        self.lbl_title = QtWidgets.QLabel("")
        self.lbl_title.setWordWrap(True)
        self.lbl_title.setStyleSheet(
            "font-family: 'Malgun Gothic'; font-size: 11px; font-weight: bold; color: #F8FAFC; border: none; background: transparent;"
        )
        lay.addWidget(self.lbl_title)

        self.lbl_core = QtWidgets.QLabel("")
        self.lbl_core.setWordWrap(True)
        self.lbl_core.setStyleSheet(
            "font-family: 'Malgun Gothic'; font-size: 10px; color: #CBD5E1; border: none; background: transparent;"
        )
        lay.addWidget(self.lbl_core)

        self.lbl_auto_eq = QtWidgets.QLabel("")
        self.lbl_auto_eq.setStyleSheet(
            "font-family: 'Malgun Gothic'; font-size: 10px; font-weight: bold; color: #7DD3FC; border: none; background: transparent;"
        )
        self.lbl_auto_eq.setVisible(False)
        lay.addWidget(self.lbl_auto_eq)

        self.lbl_hint = QtWidgets.QLabel("Ctrl+C → 시세 조회 창 열기")
        self.lbl_hint.setStyleSheet(
            "font-family: 'Malgun Gothic'; font-size: 9px; color: #64748B; border: none; background: transparent;"
        )
        lay.addWidget(self.lbl_hint)

        outer.addWidget(self.box)

    def _apply_shell_style(self, bg_color: str, border_color: str, accent_color: str) -> None:
        self.box.setStyleSheet(
            f"QFrame {{ background-color: {bg_color}; border: 1.5px solid {border_color}; border-radius: 8px; }}"
        )
        self.lbl_badge.setStyleSheet(
            f"font-family: 'Malgun Gothic'; font-size: 12px; font-weight: bold; color: {accent_color}; border: none; background: transparent;"
        )

    def _place_and_show(
        self,
        cursor_xy: Tuple[int, int],
        poe_rect: Optional[WindowRectInfo],
        tooltip_rect: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        self.box.adjustSize()
        self.adjustSize()
        if not self.isVisible():
            self.show()
        hwnd = int(self.winId())
        if hwnd != self._styled_hwnd:
            set_window_click_through(hwnd, True)
            set_window_no_activate(hwnd)
            set_exclude_from_capture(hwnd, True)
            self._styled_hwnd = hwnd

        # Windows DPI 배율(125%/150% 등)을 반영한 실제 물리 픽셀 폭·높이 계산 (겹침 원천 차단)
        dpr = max(1.0, float(self.devicePixelRatioF() or 1.0))
        pw_phys = int(round(min(272, max(220, self.width() or 256)) * dpr))
        ph_phys = int(round(max(78, self.height() or 110) * dpr))
        real_rect = get_window_rect_physical(hwnd)
        if isinstance(real_rect, tuple) and len(real_rect) == 4:
            rw = int(real_rect[2]) - int(real_rect[0])
            rh = int(real_rect[3]) - int(real_rect[1])
            if rw > 0 and rh > 0:
                pw_phys = max(pw_phys, rw)
                ph_phys = max(ph_phys, rh)
        elif real_rect is not None and getattr(real_rect, "width", 0) > 0 and getattr(real_rect, "height", 0) > 0:
            pw_phys = max(pw_phys, int(real_rect.width))
            ph_phys = max(ph_phys, int(real_rect.height))

        tx, ty = compute_hover_popup_position(
            cursor_xy, poe_rect, popup_size=(pw_phys, ph_phys), tooltip_rect=tooltip_rect
        )
        if not move_window_physical(hwnd, tx, ty):
            self.move(int(round(tx / dpr)), int(round(ty / dpr)))

    def show_hover_eval(
        self,
        ev: ItemEvaluation,
        comp: ComparisonResult,
        cursor_xy: Tuple[int, int],
        poe_rect: Optional[WindowRectInfo],
        auto_registered: bool = False,
        is_already_equipped: bool = False,
        tooltip_rect: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        verdict = decide_item_action(ev, comp)
        if is_already_equipped:
            self._apply_shell_style("rgba(10, 26, 20, 232)", "#34D399", "#6EE7B7")
            self.lbl_badge.setText("✅ 현재 장착 중인 장비")
        else:
            self._apply_shell_style(verdict.bg_color, verdict.border_color, verdict.accent_color)
            self.lbl_badge.setText(verdict.badge_text)
        self.lbl_title.setText(f"[{ev.slot_label_ko}] {ev.name} · {ev.grade}({ev.score}점)")

        core_parts: List[str] = []
        if comp.status == "upgrade":
            core_parts.append(f"기존 대비 +{comp.delta}점")
        elif comp.status == "keep" and comp.equipped_score is not None:
            core_parts.append(f"기존 대비 {comp.delta:+d}점")
        top_mods = ", ".join(m.label for m in ev.matched_mods[:3])
        if top_mods:
            core_parts.append(top_mods)
        if ev.req_level_warning:
            core_parts.append(f"⚠ {ev.req_level_warning}")
        self.lbl_core.setText(" · ".join(core_parts) if core_parts else (verdict.reason or "핵심 유효 옵션 없음"))

        if auto_registered:
            self.lbl_auto_eq.setText("✅ 장착 칸 감지 → 내 장비 자동 등록됨")
            self.lbl_auto_eq.setVisible(True)
        else:
            self.lbl_auto_eq.setVisible(False)

        self._place_and_show(cursor_xy, poe_rect, tooltip_rect=tooltip_rect)

    def show_hover_gem(
        self,
        gem_res: Dict[str, Any],
        cursor_xy: Tuple[int, int],
        poe_rect: Optional[WindowRectInfo],
        tooltip_rect: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        self._apply_shell_style("rgba(10, 22, 34, 232)", "#38BDF8", "#7DD3FC")
        cat = str(gem_res.get("gem_category", "젬"))
        gname = str(gem_res.get("gem_name", "젬"))
        self.lbl_badge.setText(str(gem_res.get("verdict_badge", "💎 젬 가이드")))
        self.lbl_title.setText(f"[{cat}] {gname}")
        where = str(gem_res.get("where_to_socket") or "").strip()
        recs = ", ".join(list(gem_res.get("recommended_supports") or [])[:3])
        core = f"위치: {where}" if where else ""
        if recs:
            core = f"{core} · 추천: {recs}" if core else f"추천: {recs}"
        self.lbl_core.setText(core or "Ctrl+C로 거래소 시세 확인")
        self.lbl_auto_eq.setVisible(False)
        self._place_and_show(cursor_xy, poe_rect, tooltip_rect=tooltip_rect)


class ItemPriceCheckWindow(QtWidgets.QWidget):
    """Ctrl+C 전용 별도 거래소 시세 조회 창 (호버 평가 팝업과 완전 분리)."""

    open_trade_requested = QtCore.Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self._current_trade_url: str = ""
        self._styled_hwnd: int = 0
        self.setWindowTitle("💰 POE2 시세 조회")
        self.setWindowFlags(
            QtCore.Qt.WindowType.FramelessWindowHint
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.Tool
        )
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setMinimumWidth(310)
        self.setMaximumWidth(390)

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.box = QtWidgets.QFrame(self)
        self.box.setStyleSheet(
            "QFrame { background-color: rgba(11, 18, 30, 240); border: 1.8px solid #E0B05C; border-radius: 10px; }"
        )
        lay = QtWidgets.QVBoxLayout(self.box)
        lay.setContentsMargins(13, 10, 13, 10)
        lay.setSpacing(6)

        hdr = QtWidgets.QHBoxLayout()
        hdr.setSpacing(6)
        self.lbl_header = QtWidgets.QLabel("💰 거래소 시세 조회 (Ctrl+C)")
        self.lbl_header.setStyleSheet(
            "font-family: 'Malgun Gothic'; font-size: 12px; font-weight: bold; color: #FCD34D; border: none; background: transparent;"
        )
        hdr.addWidget(self.lbl_header, 1)

        self.btn_close = QtWidgets.QPushButton("×")
        self.btn_close.setFixedSize(22, 22)
        self.btn_close.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.btn_close.setStyleSheet(
            "QPushButton { background: rgba(255,255,255,14); color: #CBD5E1; border: 1px solid rgba(255,255,255,30); "
            "border-radius: 5px; font-size: 13px; font-weight: bold; }"
            "QPushButton:hover { background: rgba(248,113,113,130); color: #FFFFFF; }"
        )
        self.btn_close.clicked.connect(self.hide)
        hdr.addWidget(self.btn_close)
        lay.addLayout(hdr)

        self.lbl_item = QtWidgets.QLabel("")
        self.lbl_item.setWordWrap(True)
        self.lbl_item.setStyleSheet(
            "font-family: 'Malgun Gothic'; font-size: 12px; font-weight: bold; color: #F8FAFC; border: none; background: transparent;"
        )
        lay.addWidget(self.lbl_item)

        self.lbl_meta = QtWidgets.QLabel("")
        self.lbl_meta.setWordWrap(True)
        self.lbl_meta.setStyleSheet(
            "font-family: 'Malgun Gothic'; font-size: 10px; color: #94A3B8; border: none; background: transparent;"
        )
        lay.addWidget(self.lbl_meta)

        self.lbl_price = QtWidgets.QLabel("")
        self.lbl_price.setWordWrap(True)
        self.lbl_price.setStyleSheet(
            "font-family: 'Malgun Gothic'; font-size: 13px; font-weight: bold; color: #FDE68A; "
            "background-color: rgba(24, 34, 52, 200); border: 1px solid #334155; border-radius: 6px; padding: 7px 9px;"
        )
        lay.addWidget(self.lbl_price)

        btn_row = QtWidgets.QHBoxLayout()
        btn_row.setSpacing(6)
        self.btn_open_trade = QtWidgets.QPushButton("🌐 카카오 거래소 열기")
        self.btn_open_trade.setFixedHeight(28)
        self.btn_open_trade.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.btn_open_trade.setStyleSheet(
            "QPushButton { background-color: #2B2412; color: #FDE68A; border: 1px solid #C99846; "
            "border-radius: 6px; padding: 0 10px; font-family: 'Malgun Gothic'; font-size: 11px; font-weight: bold; }"
            "QPushButton:hover { background-color: #3F3319; color: #FFFFFF; }"
        )
        self.btn_open_trade.clicked.connect(self._on_open_trade)
        self.btn_open_trade.setVisible(False)
        btn_row.addWidget(self.btn_open_trade, 1)

        btn_dismiss = QtWidgets.QPushButton("닫기")
        btn_dismiss.setFixedHeight(28)
        btn_dismiss.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        btn_dismiss.setStyleSheet(
            "QPushButton { background-color: #1E293B; color: #CBD5E1; border: 1px solid #475569; "
            "border-radius: 6px; padding: 0 12px; font-family: 'Malgun Gothic'; font-size: 11px; font-weight: bold; }"
            "QPushButton:hover { border-color: #94A3B8; color: #FFFFFF; }"
        )
        btn_dismiss.clicked.connect(self.hide)
        btn_row.addWidget(btn_dismiss)
        lay.addLayout(btn_row)

        outer.addWidget(self.box)

        self._auto_hide_timer = QtCore.QTimer(self)
        self._auto_hide_timer.setSingleShot(True)
        self._auto_hide_timer.timeout.connect(self.hide)

    def _on_open_trade(self) -> None:
        if self._current_trade_url:
            self.open_trade_requested.emit(self._current_trade_url)

    def show_loading(
        self,
        item_name: str,
        meta_text: str,
        poe_rect: Optional[WindowRectInfo],
        cursor_xy: Optional[Tuple[int, int]] = None,
        status_text: str = "⏳ 거래소 시세 조회 중...",
    ) -> None:
        self._current_trade_url = ""
        self.lbl_item.setText(item_name or "아이템")
        self.lbl_meta.setText(meta_text or "")
        self.lbl_meta.setVisible(bool(meta_text))
        self.lbl_price.setText(status_text)
        self.btn_open_trade.setVisible(False)
        self.box.adjustSize()
        self.adjustSize()

        pw = max(310, self.width() or 340)
        ph = max(120, self.height() or 150)
        try:
            dpr = max(1.0, float(self.devicePixelRatioF() or 1.0))
        except Exception:
            dpr = 1.0
        pw_phys = max(pw, int(round(pw * dpr)))
        ph_phys = max(ph, int(round(ph * dpr)))

        if poe_rect is not None and poe_rect.width >= 300 and poe_rect.height >= 250:
            min_x = int(poe_rect.left) + 16
            max_x = max(min_x, int(poe_rect.left) + int(poe_rect.width) - pw_phys - 28)
            min_y = int(poe_rect.top) + 48
            max_y = max(min_y, int(poe_rect.top) + int(poe_rect.height) - ph_phys - 48)
            tx = max_x
            ty = min(max_y, max(min_y, int(poe_rect.top) + 72))
        elif cursor_xy is not None:
            tx = max(16, int(cursor_xy[0]) - pw_phys - 20)
            ty = max(16, int(cursor_xy[1]) - ph_phys // 2)
        else:
            tx, ty = 80, 80

        if not self.isVisible():
            self.show()
        hwnd = int(self.winId())
        if hwnd != self._styled_hwnd:
            set_window_no_activate(hwnd)
            set_exclude_from_capture(hwnd, True)
            self._styled_hwnd = hwnd
        if not move_window_physical(hwnd, tx, ty):
            self.move(tx, ty)
        self._auto_hide_timer.start(18000)

    def update_quote(self, quote: Optional[Any], price_text: str) -> None:
        trade_url = str(getattr(quote, "trade_url", "") or "").strip() if quote is not None else ""
        self._current_trade_url = trade_url
        self.lbl_price.setText(price_text or "거래소 매물 없음 — 공식 거래소 버튼으로 확인")
        self.btn_open_trade.setVisible(bool(trade_url))
        self.box.adjustSize()
        self.adjustSize()
        self._auto_hide_timer.start(18000)

