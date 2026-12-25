"""POE2 가이드 컨트롤러 v1.0 — 시안 기반 메인 UI + 빌드 URL 전환 + MCP/업데이트 통합."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional
import webbrowser

from PySide6 import QtCore, QtGui, QtWidgets
from local_play import PlayChat
from play_runtime.learning_page import LearningPage

import build_importer
from clipboard_eval import ItemClipboardEvaluator, ItemEvaluation
from data_loader import GuideDataStore, load_user_state, save_user_state
from equipped_compare import (
    HoverItemEvalPopup,
    ItemPriceCheckWindow,
    LiveStatusPill,
    TutorialGuideBanner,
    UpgradeToastBanner,
    compare_with_equipped,
    detect_item_tooltip_rect_bgr,
    is_cursor_in_equipped_slot_area,
    is_cursor_in_item_hover_zone,
    is_same_as_equipped,
    item_eval_to_equipped_record,
)
from ai_direction_guide import (
    DEFAULT_ARRIVAL_RECALL_SEC,
    DEFAULT_MIN_CONFIDENCE_PCT,
    DIRECTION_KO_LABELS,
    AiDirectionEngine,
    AiDirectionOverlay,
    DirectionResult,
    clamp_arrival_recall_sec,
    clamp_interval_sec,
    clamp_min_confidence_pct,
    get_ai_nav_provider_display_name,
    is_town_zone,
    should_display_direction,
)
import gem_guide
from korean_dubbing import KoreanDubbingEngine
from log_watcher import LogTailWatcher, PoeLogParser, find_poe2_log_file, match_zone
import mcp_server
from play_runtime import guide_control, vision_town_goal
from minimap_stitcher import (
    MinimapStitcher,
    default_stitched_map_dir,
    default_stitched_map_path,
)
from npc_dialog_dubber import NpcDialogWatcher
from passive_canvas import PassiveTreeOverlayCanvas, is_passive_tree_bgr, is_passive_tree_screen_open
from quest_tracker_ocr import QuestTrackerWatcher, format_active_quest_summary
from ui_header_detector import UiHeaderState, detect_ui_headers, has_ui_header_templates
from currency_stash_scanner import (
    CurrencyStashTriggerGuard,
    detect_currency_stash_panel,
    scan_currency_stash_image,
)
from in_app_game_views import (
    InAppBuildRoadmapWidget,
    InAppEquipmentPaperdollWidget,
    InAppPassiveTreeWidget,
    InAppQuestGuideWidget,
    InAppSkillGuideWidget,
    derive_default_deadeye_skills,
    match_passive_stage_for_level,
    nonoverlap_stage_bounds,
)
from zone_router import analyze_zone_route, rank_quests_for_current_zone
from gem_cutting_overlay import (
    GemCuttingOverlay,
    SkillLinksOverlay,
    detect_gem_cutting_mode,
    detect_gem_cutting_panel,
    detect_skills_panel,
)
import updater
from win_utils import (
    DEFAULT_KAKAO_TRADE_URL,
    SafeGlobalHotkeyPoller,
    WindowRectInfo,
    apply_win32_window_icon,
    capture_rect_physical_bgr,
    find_poe2_window,
    get_client_rect_physical,
    get_cursor_pos_physical,
    is_window_foreground,
    normalize_poe2_trade_url,
    open_trade_url_single_tab,
    set_exclude_from_capture,
    set_window_click_through,
    set_window_no_activate,
)


SAMPLE_BOW_KO = """아이템 종류: 활
희귀도: 희귀
서리송곳니 쌍줄 활
쌍줄 활
--------
물리 피해: 48-89
냉기 피해: 32-64
치명타 확률: 7.40%
초당 공격 횟수: 1.45
--------
아이템 레벨: 48
--------
물리 피해 115% 증가
냉기 피해 32~64 추가
공격 속도 18% 증가
모든 투사체 스킬 레벨 +2
치명타 확률 24% 증가
"""

SAMPLE_BOOTS_KO = """아이템 종류: 장화
희귀도: 희귀
바람걸음 가죽 장화
가죽 장화
--------
회피: 142
--------
아이템 레벨: 42
--------
이동 속도 25% 증가
최대 생명력 +72
화염 저항 +34%
냉기 저항 +29%
"""

DARK_FANTASY_QSS = """
QWidget#RootContainer {
    background-color: #0B1018;
}
QWidget {
    color: #E6EEF8;
    font-family: "Malgun Gothic", "맑은 고딕", sans-serif;
    font-size: 12px;
}
QFrame#HeaderBar {
    background-color: #0E1520;
    border-bottom: 1px solid #1E2E42;
}
QFrame#Sidebar {
    background-color: #0E1520;
    border-right: 1px solid #1E2E42;
}
QLabel#BrandTitle {
    color: #E8F7FF;
    font-size: 15px;
    font-weight: bold;
}
QLineEdit#UrlInput {
    background-color: #121A26;
    color: #E6EEF8;
    border: 1px solid #223349;
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 12px;
}
QLineEdit#UrlInput:focus {
    border: 1px solid #38BDF8;
}
QPushButton#UrlApplyBtn {
    background-color: #38BDF8;
    color: #07131E;
    border: none;
    border-radius: 8px;
    padding: 0px 14px;
    font-weight: bold;
}
QPushButton#UrlApplyBtn:hover {
    background-color: #5FD3FF;
}
QPushButton#UrlApplyBtn:disabled {
    background-color: #1F394D;
    color: #8CA5BA;
}
QPushButton#GuideToggleBtn[active="true"] {
    background-color: #34D399;
    color: #062117;
    border: none;
    border-radius: 8px;
    padding: 0px 14px;
    font-weight: bold;
}
QPushButton#GuideToggleBtn[active="true"]:hover {
    background-color: #4AE2AC;
}
QPushButton#GuideToggleBtn[active="false"] {
    background-color: #3B1C25;
    color: #F87171;
    border: 1px solid #7F3443;
    border-radius: 8px;
    padding: 0px 14px;
    font-weight: bold;
}
QLabel#LogPill[connected="true"] {
    background-color: #0F2B24;
    color: #34D399;
    border: 1px solid #1E5B4A;
    border-radius: 8px;
    padding: 0px 12px;
    font-size: 11px;
    font-weight: bold;
}
QLabel#LogPill[connected="false"] {
    background-color: #2A2013;
    color: #E0B05C;
    border: 1px solid #5B4320;
    border-radius: 8px;
    padding: 0px 12px;
    font-size: 11px;
    font-weight: bold;
}
QPushButton.NavBtn {
    text-align: left;
    background-color: transparent;
    color: #93A8C0;
    border: none;
    border-left: 3px solid transparent;
    border-radius: 0px;
    padding: 12px 14px;
    font-size: 13px;
    font-weight: bold;
}
QPushButton.NavBtn:hover {
    background-color: #131E2D;
    color: #DCEAF8;
}
QPushButton.NavBtn[selected="true"] {
    background-color: #132234;
    color: #5FD3FF;
    border-left: 3px solid #38BDF8;
}
QFrame.Card {
    background-color: #121A26;
    border: 1px solid #223349;
    border-radius: 10px;
}
QFrame#TipCard {
    background-color: #122232;
    border: 1px solid #2A506E;
    border-radius: 10px;
}
QFrame#RemoveCard {
    background-color: #27131A;
    border: 1px solid #7F3142;
    border-radius: 10px;
}
QFrame#AddCard {
    background-color: #0F2623;
    border: 1px solid #287564;
    border-radius: 10px;
}
QLabel#GoldPill {
    background-color: #292114;
    color: #E0B05C;
    border: 1px solid #6E5327;
    border-radius: 10px;
    padding: 4px 10px;
    font-weight: bold;
    font-size: 11px;
}
QLabel#StatusGreenPill {
    background-color: #0F2B24;
    color: #34D399;
    border: 1px solid #1E5B4A;
    border-radius: 10px;
    padding: 4px 10px;
    font-size: 11px;
    font-weight: bold;
}
QLabel#StatusBluePill {
    background-color: #112437;
    color: #5FD3FF;
    border: 1px solid #254E70;
    border-radius: 10px;
    padding: 4px 10px;
    font-size: 11px;
    font-weight: bold;
}
QLabel.SectionTitle {
    color: #5FD3FF;
    font-weight: bold;
    font-size: 12px;
}
QLabel.Muted {
    color: #8BA1B9;
    font-size: 11px;
}
QPushButton {
    background-color: #182334;
    color: #DCE9F8;
    border: 1px solid #273B54;
    border-radius: 6px;
    padding: 5px 10px;
}
QPushButton:hover {
    background-color: #213148;
    border-color: #38BDF8;
}
QPushButton:pressed {
    background-color: #131D2B;
}
QPushButton#PrimaryAction {
    background-color: #183750;
    color: #7EE0FF;
    border: 1px solid #38BDF8;
    font-weight: bold;
    padding: 6px 12px;
}
QPushButton#PrimaryAction:hover {
    background-color: #204969;
}
QCheckBox {
    spacing: 8px;
    padding: 3px 0;
    font-size: 12px;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #3D5E82;
    background-color: #0D141F;
}
QCheckBox::indicator:checked {
    background-color: #38BDF8;
    border-color: #7EE0FF;
}
QComboBox, QSpinBox {
    background-color: #0E1520;
    color: #E6EEF8;
    border: 1px solid #263B54;
    border-radius: 6px;
    padding: 4px 8px;
}
QProgressBar {
    background-color: #0E1520;
    border: 1px solid #223349;
    border-radius: 5px;
    text-align: center;
    color: #E6EEF8;
    height: 16px;
}
QProgressBar::chunk {
    background-color: #38BDF8;
    border-radius: 4px;
}
QScrollArea {
    border: none;
    background: transparent;
}
QScrollBar:vertical {
    background: #0D141F;
    width: 7px;
    border-radius: 3px;
}
QScrollBar::handle:vertical {
    background: #273D57;
    border-radius: 3px;
    min-height: 24px;
}
"""


def create_tray_icon() -> QtGui.QIcon:
    """외부 파일 없이 QPainter로 다크 네이비 + 아이스 블루 눈꽃/화살 심볼 트레이 아이콘을 생성합니다."""
    pm = QtGui.QPixmap(64, 64)
    pm.fill(QtCore.Qt.GlobalColor.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

    p.setBrush(QtGui.QColor("#0D1522"))
    p.setPen(QtGui.QPen(QtGui.QColor("#5FD3FF"), 3.2))
    p.drawEllipse(4, 4, 56, 56)

    p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
    p.setPen(QtGui.QPen(QtGui.QColor(95, 211, 255, 95), 2.0))
    p.drawEllipse(9, 9, 46, 46)

    cx, cy = 32.0, 32.0
    p.setPen(
        QtGui.QPen(
            QtGui.QColor("#8CE5FF"),
            2.4,
            QtCore.Qt.PenStyle.SolidLine,
            QtCore.Qt.PenCapStyle.RoundCap,
        )
    )
    for i in range(6):
        ang = math.radians(i * 60 - 90)
        ex = cx + math.cos(ang) * 18.0
        ey = cy + math.sin(ang) * 18.0
        p.drawLine(QtCore.QPointF(cx, cy), QtCore.QPointF(ex, ey))
        bx = cx + math.cos(ang) * 11.5
        by = cy + math.sin(ang) * 11.5
        for side in (-1, 1):
            sang = ang + side * math.radians(42)
            p.drawLine(
                QtCore.QPointF(bx, by),
                QtCore.QPointF(bx + math.cos(sang) * 5.2, by + math.sin(sang) * 5.2),
            )

    poly = QtGui.QPolygonF(
        [
            QtCore.QPointF(cx, cy - 8.5),
            QtCore.QPointF(cx + 6.5, cy),
            QtCore.QPointF(cx, cy + 8.5),
            QtCore.QPointF(cx - 6.5, cy),
        ]
    )
    p.setBrush(QtGui.QColor("#5FD3FF"))
    p.setPen(QtGui.QPen(QtGui.QColor("#E8FAFF"), 1.3))
    p.drawPolygon(poly)
    p.end()
    return QtGui.QIcon(pm)


def find_app_icon_ico_path() -> Optional[Path]:
    """실행 환경(PyInstaller _MEIPASS / 설치 폴더 / 소스 폴더)에서 app_icon.ico 경로를 찾습니다."""
    candidates: List[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "assets" / "app_icon.ico")
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent / "assets" / "app_icon.ico")
    candidates.append(Path(__file__).resolve().parent / "assets" / "app_icon.ico")
    for p in candidates:
        if p.is_file():
            return p
    return None


def load_app_icon() -> QtGui.QIcon:
    """assets/app_icon.ico(멀티사이즈)를 우선 로드하고, 없으면 내장 create_tray_icon()으로 폴백합니다."""
    ico = find_app_icon_ico_path()
    if ico is not None:
        icon = QtGui.QIcon(str(ico))
        if not icon.isNull():
            return icon
    for p in (
        Path(__file__).resolve().parent / "assets" / "app_icon.png",
        Path(sys.executable).resolve().parent / "assets" / "app_icon.png",
    ):
        if p.is_file():
            icon = QtGui.QIcon(str(p))
            if not icon.isNull():
                return icon
    return create_tray_icon()


def _bgr_to_qpixmap(bgr: Optional[Any]) -> Optional[QtGui.QPixmap]:
    """OpenCV BGR numpy 배열을 복사 안전한 Qt QPixmap으로 변환합니다."""
    if bgr is None or not hasattr(bgr, "shape") or len(bgr.shape) != 3:
        return None
    h, w, ch = bgr.shape
    if w <= 0 or h <= 0 or ch < 3:
        return None
    rgb = bgr[:, :, ::-1].copy()
    qimg = QtGui.QImage(rgb.data, w, h, w * 3, QtGui.QImage.Format.Format_RGB888)
    return QtGui.QPixmap.fromImage(qimg.copy())


class _ClickableMapLabel(QtWidgets.QLabel):
    """클릭 시 큰 화면 전체 지도 뷰어를 여는 미리보기 라벨."""

    clicked = QtCore.Signal()

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class StitchedMapViewerDialog(QtWidgets.QDialog):
    """누적 전체 지도를 720x720 큰 화면으로 실시간(1초 갱신) 확인하는 팝업 뷰어."""

    def __init__(
        self,
        stitcher: MinimapStitcher,
        on_reset: Any,
        parent: Optional[QtWidgets.QWidget] = None,
        get_search_target: Optional[Any] = None,
    ) -> None:
        super().__init__(parent)
        self._stitcher = stitcher
        self._on_reset = on_reset
        self._get_search_target = get_search_target
        self.setWindowTitle("🗺️ 실시간 누적 전체 지도 (720×720)")
        self.resize(760, 845)
        self.setStyleSheet(
            "QDialog { background-color: #0B1018; color: #E2E8F0; font-family: 'Malgun Gothic'; }"
            "QPushButton { background-color: #162233; color: #E2E8F0; border: 1px solid #2A3F5C; "
            "border-radius: 6px; padding: 6px 14px; font-weight: bold; }"
            "QPushButton:hover { background-color: #1E3048; border-color: #38BDF8; }"
        )

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 14)
        lay.setSpacing(10)

        self.lbl_header = QtWidgets.QLabel("🗺️ 누적 전체 지도 대기 중")
        self.lbl_header.setStyleSheet("color: #5FD3FF; font-size: 13px; font-weight: bold;")
        lay.addWidget(self.lbl_header)

        self.lbl_target = QtWidgets.QLabel("🎯 찾는 대상: 현재 구역 퀘스트·출구 탐색 중")
        self.lbl_target.setWordWrap(True)
        self.lbl_target.setStyleSheet("color: #FCD34D; font-size: 12px; font-weight: bold;")
        lay.addWidget(self.lbl_target)

        self.lbl_map = QtWidgets.QLabel("사냥터에서 이동하면 미니맵이 자동으로 이어붙여집니다.")
        self.lbl_map.setFixedSize(720, 720)
        self.lbl_map.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.lbl_map.setStyleSheet(
            "background-color: #05080E; border: 1px solid #223349; border-radius: 8px; color: #64748B;"
        )
        lay.addWidget(self.lbl_map, alignment=QtCore.Qt.AlignmentFlag.AlignCenter)

        bot = QtWidgets.QHBoxLayout()
        lbl_legend = QtWidgets.QLabel(
            "청회=미탐색 안개 · 어두운 바닥=열린 통로 · 연보라선=벽/장애물 · 밝은 하늘색선=안개 경계(진행!) · 금빛 ◎=목적지"
        )
        lbl_legend.setStyleSheet("color: #94A3B8; font-size: 11px;")
        bot.addWidget(lbl_legend, stretch=1)

        btn_reset = QtWidgets.QPushButton("🔄 지도 초기화")
        btn_reset.clicked.connect(self._handle_reset)
        bot.addWidget(btn_reset)

        btn_close = QtWidgets.QPushButton("닫기")
        btn_close.clicked.connect(self.close)
        bot.addWidget(btn_close)
        lay.addLayout(bot)

        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self.refresh)
        self._timer.start(1000)
        self.refresh()

    def _handle_reset(self) -> None:
        if callable(self._on_reset):
            self._on_reset()
        self.refresh()

    def refresh(self) -> None:
        stats = self._stitcher.get_stats()
        tgt_txt = ""
        if stats["target_dir"] != "NONE" and stats["target_conf"] >= 0.45:
            ko = DIRECTION_KO_LABELS.get(stats["target_dir"], stats["target_dir"])
            tgt_txt = f" · 목표: {ko}({int(round(stats['target_conf'] * 100))}%)"
        floor_txt = f" · {int(stats.get('subfloor_index', 0)) + 1}층" if int(stats.get("subfloor_count", 1)) > 1 else ""
        self.lbl_header.setText(
            f"🗺️ {stats['zone_name']}{floor_txt} · {stats['mode_label']} · 벽 {stats['outline_pixels']:,}px{tgt_txt}"
        )
        if callable(self._get_search_target):
            try:
                self.lbl_target.setText(str(self._get_search_target() or ""))
            except Exception:
                pass
        bgr = self._stitcher.render_stitched_map_bgr(720, show_target=True)
        pm = _bgr_to_qpixmap(bgr)
        if pm is not None and not pm.isNull():
            self.lbl_map.setPixmap(pm)
        else:
            self.lbl_map.setPixmap(QtGui.QPixmap())
            self.lbl_map.setText("사냥터에서 이동하면 미니맵이 자동으로 이어붙여집니다.")


# 현재 레벨 기준 핵심 유니크/레벨링 구매 추천 테이블 (공식 카카오 POE2 한글 명칭)
LEVEL_BUY_RECOMMENDATION_CATALOG: List[Dict[str, Any]] = [
    {"name": "과부우박", "aliases": ("과부우박", "widowhail"), "slot": "활", "min_level": 1, "note": "화살통 옵션 최대 250% 증폭 · 캠페인 종결급"},
    {"name": "금테", "aliases": ("금테", "goldrim"), "slot": "투구", "min_level": 1, "note": "모든 원소 저항 대폭 확보"},
    {"name": "여우 그림자", "aliases": ("여우 그림자", "여우그림자", "foxshade"), "slot": "갑옷", "min_level": 1, "note": "최대 생명력 시 이동 속도 +10% · 회피"},
    {"name": "유령의 몸서리", "aliases": ("유령의 몸서리", "유령의몸서리", "ghostwrithe"), "slot": "갑옷", "min_level": 11, "note": "생명력 50%→ES 전환 생존 갑옷"},
    {"name": "방랑벽", "aliases": ("방랑벽", "wanderlust"), "slot": "장화", "min_level": 1, "note": "이동 속도 +20% · 감속 면역"},
    {"name": "검은 심장", "aliases": ("검은 심장", "검은심장", "blackheart"), "slot": "반지", "min_level": 1, "note": "초반 깡딜·위협 효과 보강"},
    {"name": "록토니얼의 손길", "aliases": ("록토니얼", "록토니얼의 손길", "loctonial"), "slot": "장갑", "min_level": 16, "note": "공격 속도 +15% · 처치 시 생명력/마나"},
    {"name": "전율강철", "aliases": ("전율강철", "thrillsteel"), "slot": "투구", "min_level": 27, "note": "상시 맹공(공속·이속 +15%)"},
]


def build_level_buy_recommendations(
    level: int,
    equipped_items: Optional[Dict[str, Any]] = None,
) -> List[str]:
    lv = max(1, int(level or 1))
    eq_map = equipped_items if isinstance(equipped_items, dict) else {}
    if lv >= 41:
        if lv <= 64:
            return [
                "활: 높은 물리 DPS 레어 활 (얼음 화살 80% 냉기 전환, 물리 피해 증가, 공격 고정 피해, 공격 속도, 투사체 스킬 레벨)",
                "화살통: 공격 고정 피해, 활 스킬 피해, 공격 속도, 투사체 스킬 레벨 우선",
                "방어구와 장신구: 최대 생명력, 회피, 부족한 원소 저항, 장화 이동 속도, 목걸이 정신력과 투사체 스킬 레벨",
            ]
        if lv <= 79:
            return [
                "활: 초반 맵핑 비치명타 높은 물리 DPS 레어 활 (80% 냉기 전환, 공격 고정 피해, 공격 속도, 투사체 스킬 레벨)",
                "화살통: 공격 고정 피해, 활 스킬 피해, 공격 속도, 투사체 스킬 레벨",
                "방어구와 장신구: 원소 저항 75% 상한, 최대 생명력, 높은 회피, 장화 이동 속도, 목걸이 정신력",
            ]
        return [
            "활: 상위 물리 DPS 활 (80% 냉기 전환, 공격 고정 피해, 공격 속도, 치명타 확률, 투사체 스킬 레벨)",
            "화살통: 공격 고정 피해, 활 스킬 피해, 공격 속도, 투사체 스킬 레벨, 치명타",
            "방어구와 장신구: 원소와 카오스 저항, 최대 생명력, 회피와 에너지 보호막, 목걸이 정신력",
        ]

    equipped_names_blob = " ".join(
        str(rec.get("name", "") if isinstance(rec, dict) else rec).lower()
        for rec in eq_map.values()
    )

    lines: List[str] = []
    for item in LEVEL_BUY_RECOMMENDATION_CATALOG:
        min_lv = int(item["min_level"])
        if lv < min_lv:
            continue
        aliases = item.get("aliases", (item["name"],))
        is_equipped = any(str(a).lower() in equipped_names_blob for a in aliases)
        lv_tag = f"Lv.{min_lv}+" if min_lv > 1 else "Lv.1+"
        if is_equipped:
            lines.append(f"✅ 장착 중 · [{item['slot']}] {item['name']} ({lv_tag})")
        else:
            lines.append(f"🛒 지금 구매 추천 · [{item['slot']}] {item['name']} ({lv_tag}) — {item['note']}")
    return lines


class _NoWheelChangeFilter(QtCore.QObject):
    """스핀박스·드롭다운·슬라이더 위에서 마우스 휠 스크롤 시 실수로 값이 바뀌는 현상을 원천 차단합니다."""

    def eventFilter(self, obj: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if event.type() == QtCore.QEvent.Type.Wheel:
            event.ignore()
            return True
        return super().eventFilter(obj, event)


class MapSyncAlertBanner(QtWidgets.QWidget):
    """매핑 기준점 상실 시 POE2 게임 화면 상단 중앙에 클릭-통과로 [Tab] 재동기화 안내를 띄우는 초경량 배너."""

    TEXT_NEED_TAB = "🗺️ 지도 기준점을 놓쳤습니다 — [Tab] 키를 잠깐 눌렀다 떼면 위치가 재동기화됩니다"
    TEXT_SYNCED = "✅ [Tab] 지도 위치 재동기화 완료!"

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("POE2 지도 재동기화 안내")
        self.setWindowFlags(
            QtCore.Qt.WindowType.FramelessWindowHint
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.Tool
            | QtCore.Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self._mode: str = ""

        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.card = QtWidgets.QFrame()
        card_lay = QtWidgets.QHBoxLayout(self.card)
        card_lay.setContentsMargins(16, 8, 16, 8)
        self.lbl_text = QtWidgets.QLabel(self.TEXT_NEED_TAB)
        self.lbl_text.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        card_lay.addWidget(self.lbl_text)
        lay.addWidget(self.card)
        self._apply_style("need_tab")

    def _apply_style(self, mode: str) -> None:
        if self._mode == mode:
            return
        self._mode = mode
        if mode == "synced":
            self.card.setStyleSheet(
                "QFrame { background-color: rgba(10, 26, 20, 228); border: 1.8px solid #34D399; border-radius: 9px; }"
            )
            self.lbl_text.setStyleSheet(
                "color: #A7F3D0; font-family: 'Malgun Gothic'; font-size: 12px; font-weight: bold; background: transparent; border: none;"
            )
            self.lbl_text.setText(self.TEXT_SYNCED)
        else:
            self.card.setStyleSheet(
                "QFrame { background-color: rgba(14, 18, 28, 228); border: 1.8px solid #E0B05C; border-radius: 9px; }"
            )
            self.lbl_text.setStyleSheet(
                "color: #FDE68A; font-family: 'Malgun Gothic'; font-size: 12px; font-weight: bold; background: transparent; border: none;"
            )
            self.lbl_text.setText(self.TEXT_NEED_TAB)
        self.adjustSize()

    def _place_top_center(self, poe_rect: Optional[WindowRectInfo]) -> None:
        self.adjustSize()
        w = max(320, self.width())
        h = max(34, self.height())
        if poe_rect is not None and poe_rect.width >= 300:
            x = int(poe_rect.left + (poe_rect.width - w) // 2)
            y = int(poe_rect.top + 72)
        else:
            x, y = 400, 72
        self.move(x, y)
        try:
            hwnd = int(self.winId())
            set_window_no_activate(hwnd)
            set_window_click_through(hwnd, True)
            set_exclude_from_capture(hwnd, True)
        except Exception:
            pass

    def show_need_tab(self, poe_rect: Optional[WindowRectInfo]) -> None:
        self._apply_style("need_tab")
        if not self.isVisible():
            self.show()
        self._place_top_center(poe_rect)

    def show_synced(self, poe_rect: Optional[WindowRectInfo]) -> None:
        self._apply_style("synced")
        if not self.isVisible():
            self.show()
        self._place_top_center(poe_rect)


DUBBING_REASON_LABELS: Dict[str, str] = {
    "": "",
    "none": "",
    "ok": "",
    "ready": "",
    "idle": "",
    "waiting": "",
    "active": "",
    "playing": "",
    "speaking": "",
    "gemini_free": "",
    "gemini_ready": "",
    "verified": "",
    "verified_free": "",
    "cache_hit": "",
    "cached": "",
    "disabled": "더빙 꺼짐",
    "off": "더빙 꺼짐",
    "stopped": "더빙 중지됨",
    "test_speak": "테스트는 Windows 음성 사용",
    "test_only": "테스트는 Windows 음성 사용",
    "test_windows_only": "테스트는 Windows 음성 사용",
    "windows_test": "테스트는 Windows 음성 사용",
    "freeform_test": "테스트는 Windows 음성 사용",
    "manual_test": "테스트는 Windows 음성 사용",
    "non_dialogue": "게임 대사만 무료 Gemini 사용",
    "not_game_dialogue": "게임 대사만 무료 Gemini 사용",
    "no_key": "API 키 없음",
    "missing_key": "API 키 없음",
    "no_api_key": "API 키 없음",
    "missing_api_key": "API 키 없음",
    "unconfigured": "API 키 없음",
    "no_credentials": "API 키 없음",
    "invalid_key": "인증 확인 실패",
    "bad_key": "인증 확인 실패",
    "auth_error": "인증 확인 실패",
    "auth_failed": "인증 확인 실패",
    "unauthorized": "인증 확인 실패",
    "forbidden": "인증 확인 실패",
    "permission_denied": "인증 확인 실패",
    "unverified": "무료 확인 전",
    "unverified_free": "무료 확인 전",
    "not_verified": "무료 확인 전",
    "free_tier_unverified": "무료 확인 전",
    "free_unverified": "무료 확인 전",
    "unknown_tier": "무료 확인 전",
    "tier_unknown": "무료 확인 전",
    "free_tier_unknown": "무료 확인 전",
    "not_checked": "무료 확인 전",
    "verification_failed": "무료 확인 실패",
    "verify_failed": "무료 확인 실패",
    "verifier_unavailable": "무료 확인 불가",
    "no_verifier": "무료 확인 불가",
    "paid_tier": "유료 결제 감지됨",
    "paid_account": "유료 결제 감지됨",
    "billing_enabled": "유료 결제 감지됨",
    "billing_active": "유료 결제 감지됨",
    "not_free": "유료 결제 감지됨",
    "paid_project": "유료 결제 감지됨",
    "non_free_tier": "유료 결제 감지됨",
    "rate_limit": "무료 한도 초과",
    "rate_limited": "무료 한도 초과",
    "quota": "무료 한도 초과",
    "quota_exceeded": "무료 한도 초과",
    "resource_exhausted": "무료 한도 초과",
    "http_429": "무료 한도 초과",
    "429": "무료 한도 초과",
    "cooldown": "재시도 대기 중",
    "throttled": "무료 한도 초과",
    "daily_limit": "일일 무료 한도 초과",
    "rpm_limit": "분당 무료 한도 초과",
    "rpd_limit": "일일 무료 한도 초과",
    "network_error": "네트워크 연결 실패",
    "network": "네트워크 연결 실패",
    "offline": "네트워크 연결 실패",
    "connection_error": "네트워크 연결 실패",
    "dns_error": "네트워크 연결 실패",
    "ssl_error": "보안 연결 실패",
    "timeout": "응답 시간 초과",
    "timed_out": "응답 시간 초과",
    "request_timeout": "응답 시간 초과",
    "server_error": "Gemini 응답 오류",
    "service_unavailable": "Gemini 일시 중단",
    "http_500": "Gemini 응답 오류",
    "http_503": "Gemini 일시 중단",
    "503": "Gemini 일시 중단",
    "upstream_error": "Gemini 응답 오류",
    "unavailable": "Gemini 사용 불가",
    "api_error": "Gemini 응답 오류",
    "gemini_error": "Gemini 음성 생성 실패",
    "gemini_failed": "Gemini 음성 생성 실패",
    "tts_error": "Gemini 음성 생성 실패",
    "tts_failed": "Gemini 음성 생성 실패",
    "synth_failed": "Gemini 음성 생성 실패",
    "synthesis_failed": "Gemini 음성 생성 실패",
    "empty_audio": "Gemini 음성 생성 실패",
    "invalid_audio": "Gemini 음성 생성 실패",
    "decode_error": "Gemini 음성 생성 실패",
    "bad_response": "Gemini 응답 오류",
    "module_missing": "Gemini 모듈 없음",
    "gemini_unavailable": "Gemini 사용 불가",
    "backend_unavailable": "Gemini 사용 불가",
    "not_installed": "Gemini 모듈 없음",
    "import_error": "Gemini 모듈 없음",
    "windows_fallback": "Windows 음성으로 전환",
    "fallback_windows": "Windows 음성으로 전환",
    "fallback": "Windows 음성으로 전환",
    "windows_error": "Windows 음성 생성 실패",
    "windows_failed": "Windows 음성 생성 실패",
    "windows_unavailable": "Windows 음성 사용 불가",
    "sapi_error": "Windows 음성 생성 실패",
    "sapi_failed": "Windows 음성 생성 실패",
    "sapi_unavailable": "Windows 음성 사용 불가",
    "audio_error": "오디오 재생 실패",
    "playback_error": "오디오 재생 실패",
}

_DUBBING_NON_WARNING_REASONS = frozenset({
    "",
    "더빙 꺼짐",
    "더빙 중지됨",
    "테스트는 Windows 음성 사용",
})


def map_dubbing_reason(reason: Any, provider: str = "idle") -> str:
    if isinstance(reason, str):
        code = reason.strip().lower()
        if code in DUBBING_REASON_LABELS:
            return DUBBING_REASON_LABELS[code]
    return "Windows 음성으로 전환" if provider == "windows" else "상태 확인 필요"


def _parse_dubbing_cooldown_seconds(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    try:
        secs = int(math.ceil(float(value)))
    except (TypeError, ValueError, OverflowError):
        return 0
    return secs if secs > 0 else 0


def format_dubbing_status(
    status: Any,
    enabled: bool = False,
    signal_message: str = "",
    override_note: str = "",
    force_warning: bool = False,
) -> tuple[str, str]:
    data = status if isinstance(status, dict) else {}
    raw_provider = data.get("provider")
    provider = raw_provider.strip().lower() if isinstance(raw_provider, str) else "idle"
    if provider not in ("gemini_free", "windows", "idle"):
        provider = "idle"

    verified_free = data.get("verified_free") is True
    cached = data.get("cached") is True
    cooldown_sec = _parse_dubbing_cooldown_seconds(data.get("cooldown_seconds", 0))
    raw_reason = data.get("reason", "")

    if provider == "gemini_free" and verified_free:
        backend_label = "Gemini 무료"
    elif provider == "windows":
        backend_label = "Windows 음성"
    else:
        backend_label = "대기" if enabled else "꺼짐"

    free_label = "무료 확인됨" if verified_free else "무료 미확인"

    reason_label = ""
    if isinstance(raw_reason, str):
        if raw_reason.strip():
            reason_label = map_dubbing_reason(raw_reason, provider=provider)
    elif raw_reason is not None:
        reason_label = map_dubbing_reason(raw_reason, provider=provider)

    signal_is_warning = False
    clean_signal = signal_message.strip() if isinstance(signal_message, str) else ""
    if not reason_label and clean_signal:
        low_signal = clean_signal.lower()
        if low_signal in DUBBING_REASON_LABELS:
            reason_label = DUBBING_REASON_LABELS[low_signal]
        elif (
            clean_signal.startswith("⚠")
            or "확인할 수 없" in clean_signal
            or "오류" in clean_signal
            or "실패" in clean_signal
        ):
            signal_is_warning = True
            reason_label = "Windows 음성으로 전환" if provider == "windows" else "음성 처리 오류"

    if provider == "gemini_free" and not verified_free and not reason_label:
        reason_label = "무료 확인 전"

    if cooldown_sec > 0 and reason_label == "재시도 대기 중":
        reason_label = ""

    details: List[str] = [free_label]
    if reason_label:
        details.append(reason_label)
    if cooldown_sec > 0:
        details.append(f"{cooldown_sec}초 대기")
    if cached:
        details.append("캐시 사용")
    if override_note:
        details.append(override_note)

    text = f"음성: {backend_label} ({', '.join(details)})"
    if (
        force_warning
        or signal_is_warning
        or cooldown_sec > 0
        or (reason_label and reason_label not in _DUBBING_NON_WARNING_REASONS)
    ):
        level = "warning"
    elif provider == "gemini_free" and verified_free:
        level = "active"
    else:
        level = "muted"
    return text, level


class Poe2OverlayWindow(QtWidgets.QWidget):
    """시안 기반 POE2 가이드 컨트롤러 v1.0 (일반 데스크톱 창 + 게임 위 상황별 튜토리얼)."""

    price_quote_ready = QtCore.Signal(int, object)
    build_import_ready = QtCore.Signal(object)
    update_check_ready = QtCore.Signal(object, bool)
    update_download_progress = QtCore.Signal(int, int)
    update_download_finished = QtCore.Signal(str, str)
    dubbing_status_changed = QtCore.Signal(str)
    ai_direction_result_ready = QtCore.Signal(object)
    ai_direction_status_changed = QtCore.Signal(str)
    active_quests_changed = QtCore.Signal(list)
    quest_observation_ready = QtCore.Signal(int, int, str, str, object, float, object)
    currency_scan_ready = QtCore.Signal(int, int, str, object)

    def __init__(self, data_store: Optional[GuideDataStore] = None) -> None:
        super().__init__()
        self.store = data_store or GuideDataStore()
        self.user_state = load_user_state()
        self.version_cfg = updater.load_version_config()
        self._latest_update_info: Optional[updater.UpdateInfo] = None

        self.parser = PoeLogParser(self.store.acts_zones.get("log_patterns"))
        self.watcher = LogTailWatcher(self.parser)
        self.evaluator = ItemClipboardEvaluator(self.store.item_eval_rules)
        self.hotkeys = SafeGlobalHotkeyPoller()

        self.current_level: int = 1
        self.current_zone_name: str = ""
        self._prev_zone_name: str = ""
        self.current_zone_data: Optional[Dict[str, Any]] = None
        self.manual_stage_override: Optional[str] = None
        self._active_build_profile: Optional[Dict[str, Any]] = build_importer.load_active_build_profile(
            self.store.data_dir
        )

        self.guide_active: bool = bool(self.user_state.get("guide_active", True))
        # v1.0.86: 하단 가이드 배너(TutorialGuideBanner) 기본 비활성화 (기존 user_state의 show_zone_tutorial=true도 기본 OFF 전환)
        self.show_zone_tutorial: bool = bool(self.user_state.get("show_zone_tutorial_v2", False))
        # v1.0.68: 게임 화면 위 패시브/스킬/젬가공 투명 오버레이 자동 갱신 기본 OFF (앱 왼쪽 전용 탭 사용)
        self.show_ingame_ui_overlays: bool = bool(self.user_state.get("show_ingame_ui_overlays", False))
        self.show_passive_overlay: bool = self.show_ingame_ui_overlays
        self.show_item_toast: bool = bool(self.user_state.get("show_item_toast", True))
        self.show_status_pill: bool = bool(self.user_state.get("show_status_pill_v2", False))
        # v1.0.84: Tab 전체맵 상시 사용 환경에서 상단 [Tab] 재동기화 안내 배너 기본 OFF
        self.show_map_sync_banner: bool = bool(self.user_state.get("show_map_sync_banner", False))
        self.dubbing_enabled: bool = bool(self.user_state.get("dubbing_enabled", False))
        self.ai_nav_enabled = bool(self.user_state.get("ai_nav_enabled",False))
        self.ai_nav_interval_sec: int = clamp_interval_sec(self.user_state.get("ai_nav_interval_sec", 30))
        self.ai_nav_arrival_delay_sec: int = clamp_arrival_recall_sec(
            self.user_state.get("ai_nav_arrival_delay_sec", DEFAULT_ARRIVAL_RECALL_SEC)
        )
        self.ai_nav_min_confidence_pct: int = clamp_min_confidence_pct(
            self.user_state.get("ai_nav_min_confidence_pct", DEFAULT_MIN_CONFIDENCE_PCT)
        )
        self.ai_nav_provider = "local"
        self._last_ai_dir_result: Optional[DirectionResult] = None
        self.auto_update_enabled: bool = bool(self.user_state.get("auto_update_enabled", True))
        self._update_downloading: bool = False
        self._update_auto_silent: bool = False
        self._mcp_update_requested = False

        self._last_clipboard_text: str = ""
        self._last_clipboard_seq: int = 0
        self._clipboard_enabled: bool = True
        self._last_poe_rect: Optional[WindowRectInfo] = None
        self._last_item_eval: Optional[ItemEvaluation] = None
        self._price_req_seq: int = 0
        self._price_client: Any = None
        self._current_trade_url: str = "https://poe2.kakaogames.com/trade/search/poe2"
        self._quitting: bool = False
        self._geom_restore_done: bool = False
        self._geom_save_timer = QtCore.QTimer(self)
        self._geom_save_timer.setSingleShot(True)
        self._geom_save_timer.timeout.connect(self._save_window_geometry)
        self._shown_hide_notice: bool = False
        self._passive_hit_streak: int = 0
        self._passive_miss_streak: int = 0
        self._passive_auto_opened: bool = False
        self._auto_switched_from_key: Optional[str] = None
        self._passive_manual_open: bool = False
        self._manual_preview_until: float = 0.0
        self._mcp_cmd_path: Path = updater.get_app_base_dir() / "mcp_commands.json"

        # 게임 위 상황별 클릭통과 팝업 3종
        self.passive_canvas = PassiveTreeOverlayCanvas(
            self.store.data_dir,
            calibration=self.user_state.get("passive_cal"),
        )
        self.passive_canvas.calibration_saved.connect(self._on_passive_cal_saved)
        self.passive_canvas.zoom_factor_learned.connect(self._on_zoom_factor_learned)
        self.toast_banner = UpgradeToastBanner()
        self.toast_banner.register_equipped_requested.connect(self._on_toast_register_equipped)
        self.toast_banner.open_trade_requested.connect(self._open_trade_url)
        self.hover_eval_popup = HoverItemEvalPopup()
        self.price_check_window = ItemPriceCheckWindow()
        self.price_check_window.open_trade_requested.connect(self._open_trade_url)
        self._hover_still_xy: Optional[Tuple[int, int]] = None
        self._hover_still_since: float = 0.0
        self._hover_last_inspected_xy: Optional[Tuple[int, int]] = None
        self._hover_anchor_xy: Optional[Tuple[int, int]] = None
        self._hover_copy_pending_until: float = 0.0
        self._hover_copy_anchor_xy: Optional[Tuple[int, int]] = None
        self._hover_restore_clipboard_text: Optional[str] = None
        self.tutorial_banner = TutorialGuideBanner()
        self.status_pill = LiveStatusPill()
        self.map_sync_banner = MapSyncAlertBanner()
        self.gem_cutting_overlay = GemCuttingOverlay()
        self._gem_cutting_hit_streak: int = 0
        self._gem_cutting_miss_streak: int = 0
        self.skill_links_overlay = SkillLinksOverlay()
        self._skill_links_hit_streak: int = 0
        self._skill_links_miss_streak: int = 0
        self._skills_hotkey_open: bool = False
        self._last_ui_headers: UiHeaderState = UiHeaderState()
        self._ui_pause_minimap: bool = False
        self.dubbing_engine = KoreanDubbingEngine(
            enabled=self.dubbing_enabled,
            on_status=self.dubbing_status_changed.emit,
        )
        self.watcher.on_raw_line = self._on_raw_log_line
        self.watcher.on_quest_progress = self._on_quest_progress
        self.npc_dialog_watcher = NpcDialogWatcher()
        self.minimap_stitcher = MinimapStitcher(
            persist_path=default_stitched_map_path(),
            cache_dir=default_stitched_map_dir(),
            allow_tab_assist=True,
        )
        self.quest_tracker_watcher = QuestTrackerWatcher()
        self._quest_scene_token: int = 0
        self._zone_is_simulated: bool = True
        self._verified_town_goal: Optional[Dict[str, Any]] = None
        self._town_goal_wait_reason: str = "실제 게임 로그 및 퀘스트 확인 대기"
        self._last_verified_log_stat: Optional[Tuple[str, int, int]] = None
        self._poe_was_active_for_quest: bool = False
        self._last_quest_hwnd: int = 0
        self._quest_guide_base_summary: str = ""
        self._stash_scan_guard = CurrencyStashTriggerGuard(cooldown_sec=10.0)
        self._stash_scan_busy: bool = False
        self._active_quests: List[Dict[str, str]] = []
        self._selected_quest_key: str = ""
        self._ranked_quests: List[Dict[str, Any]] = []

        self.ai_direction_overlay = AiDirectionOverlay()
        self.ai_direction_engine = AiDirectionEngine(
            enabled=self.ai_nav_enabled,
            interval_sec=self.ai_nav_interval_sec,
            on_result=self.ai_direction_result_ready.emit,
            on_status=self.ai_direction_status_changed.emit,
            provider_mode=self.ai_nav_provider,
            arrival_recall_sec=self.ai_nav_arrival_delay_sec,
        )

        self.price_quote_ready.connect(self._on_price_quote_ready)
        self.build_import_ready.connect(self._on_build_import_ready)
        self.update_check_ready.connect(self._on_update_check_ready)
        self.update_download_progress.connect(self._on_update_download_progress)
        self.update_download_finished.connect(self._on_update_download_finished)
        self.dubbing_status_changed.connect(self._on_dubbing_status_changed)
        self.ai_direction_result_ready.connect(self._on_ai_direction_result)
        self.ai_direction_status_changed.connect(self._on_ai_direction_status_changed)
        self.active_quests_changed.connect(self._on_active_quests_changed)
        self.quest_observation_ready.connect(self._on_quest_observation_ready)
        self.currency_scan_ready.connect(self._on_currency_scan_ready)

        self._setup_window_flags()
        self._startup_trace("w_step=build_ui_begin")
        self._build_ui()
        self._startup_trace("w_step=build_ui_ok")
        if self._active_build_profile is not None:
            self._apply_build_profile_to_views(self._active_build_profile)
        self._no_wheel_filter = _NoWheelChangeFilter(self)
        self.install_no_wheel_filters()
        self._startup_trace("w_step=tray_begin")
        self._setup_system_tray()
        self._startup_trace("w_step=tray_ok")
        self._apply_saved_state()
        self._refresh_preset_combo()
        self._refresh_equipped_list()
        self._refresh_mcp_status()
        self._startup_trace("w_step=log_conn_begin")
        self._init_log_connection()
        self._init_timers()
        self._startup_trace("w_step=timers_ok")

        zones = self.store.get_zones()
        # 실제 로그에서 현재 구역명을 전혀 못 읽었을 때만 기본 안내용 구역으로 초기화 (미등록 구역을 강둑으로 덮어쓰지 않음!)
        if zones and not self.current_zone_name and not self.current_zone_data:
            self._apply_zone_info(zones[0]["name_ko"], zones[0], simulated=True)
        self._refresh_passive_panel()
        self._startup_trace("w_step=init_done")

    @staticmethod
    def _startup_trace(message: str) -> None:
        try:
            main_mod = sys.modules.get("__main__") or sys.modules.get("main")
            fn = getattr(main_mod, "_append_startup_log", None)
            if callable(fn):
                fn(message)
        except Exception:
            pass

    def install_no_wheel_filters(self) -> int:
        """앱 내 모든 스핀박스·드롭다운·슬라이더에 마우스 휠 값 변경 차단 필터를 일괄 설치합니다."""
        count = 0
        for cls in (QtWidgets.QAbstractSpinBox, QtWidgets.QComboBox, QtWidgets.QSlider):
            for w in self.findChildren(cls):
                w.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
                w.installEventFilter(self._no_wheel_filter)
                count += 1
        return count

    def _setup_window_flags(self) -> None:
        # 일반 Windows 데스크톱 창 (Always-on-Top / Frameless / Tool 없음)
        ver = self.version_cfg.get("version", "1.0.0")
        short_ver = ".".join(ver.split(".")[:2]) if "." in ver else ver
        self.setWindowTitle(f"POE2 가이드 컨트롤러 v{short_ver}")
        self.setMinimumSize(880, 620)
        self.resize(940, 660)

    def _build_ui(self) -> None:
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.root = QtWidgets.QWidget(self)
        self.root.setObjectName("RootContainer")
        self.root.setStyleSheet(DARK_FANTASY_QSS)
        outer.addWidget(self.root)

        root_layout = QtWidgets.QVBoxLayout(self.root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # ── 1. 상단 헤더 바 (브랜드 + 빌드 URL 자동 전환 바 + 로그 상태 + 가이드 토글) ──
        header = QtWidgets.QFrame(self.root)
        header.setObjectName("HeaderBar")
        header.setFixedHeight(62)
        h_lay = QtWidgets.QHBoxLayout(header)
        h_lay.setContentsMargins(16, 10, 16, 10)
        h_lay.setSpacing(10)

        lbl_brand = QtWidgets.QLabel("❄️ POE2 가이드")
        lbl_brand.setObjectName("BrandTitle")
        lbl_brand.setFixedWidth(155)
        h_lay.addWidget(lbl_brand, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)

        self.txt_build_url = QtWidgets.QLineEdit()
        self.txt_build_url.setObjectName("UrlInput")
        self.txt_build_url.setFixedHeight(36)
        self.txt_build_url.setPlaceholderText("🔗 빌드 URL 붙여넣기 (Mobalytics / Maxroll...)")
        self.txt_build_url.returnPressed.connect(self._on_import_build_clicked)
        h_lay.addWidget(self.txt_build_url, 1, QtCore.Qt.AlignmentFlag.AlignVCenter)

        self.btn_import_build = QtWidgets.QPushButton("빌드 자동 적용")
        self.btn_import_build.setObjectName("UrlApplyBtn")
        self.btn_import_build.setFixedHeight(36)
        self.btn_import_build.clicked.connect(self._on_import_build_clicked)
        h_lay.addWidget(self.btn_import_build, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)

        self.lbl_log_dot = QtWidgets.QLabel("● 로그 대기")
        self.lbl_log_dot.setObjectName("LogPill")
        self.lbl_log_dot.setProperty("connected", "false")
        self.lbl_log_dot.setFixedHeight(36)
        self.lbl_log_dot.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        h_lay.addWidget(self.lbl_log_dot, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)

        self.btn_guide_toggle = QtWidgets.QPushButton("▶ 가이드 실행 중")
        self.btn_guide_toggle.setObjectName("GuideToggleBtn")
        self.btn_guide_toggle.setFixedHeight(36)
        self.btn_guide_toggle.clicked.connect(self.toggle_guide_active)
        h_lay.addWidget(self.btn_guide_toggle, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)

        root_layout.addWidget(header)

        # ── 2. 본문 (좌측 180px 슬림 사이드바 + 우측 QStackedWidget 4페이지) ──
        body_row = QtWidgets.QHBoxLayout()
        body_row.setContentsMargins(0, 0, 0, 0)
        body_row.setSpacing(0)

        sidebar = QtWidgets.QFrame(self.root)
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(185)
        sb_lay = QtWidgets.QVBoxLayout(sidebar)
        sb_lay.setContentsMargins(0, 12, 0, 12)
        sb_lay.setSpacing(2)

        self.nav_buttons: List[QtWidgets.QPushButton] = []
        nav_items = [
            "🏠 대시보드 · 지도",
            "⚔️ 스킬 추천",
            "🌳 패시브 추천",
            "🛡️ 아이템 추천",
            "📜 퀘스트 가이드",
            "📈 성장 로드맵",
            "⚙️ MCP · 업데이트",
            "✦ 로컬 자동 진행",
            "학습",
        ]
        for idx, text in enumerate(nav_items):
            btn = QtWidgets.QPushButton(text)
            btn.setProperty("class", "NavBtn")
            btn.setProperty("selected", "true" if idx == 0 else "false")
            btn.clicked.connect(lambda _=False, i=idx: self.switch_page(i))
            sb_lay.addWidget(btn)
            self.nav_buttons.append(btn)

        market = QtWidgets.QPushButton("거래소 검색")
        market.setProperty("class", "NavBtn")
        market.clicked.connect(self._market_dialog)
        sb_lay.addWidget(market)
        sb_lay.addStretch(1)

        self.lbl_poe_dot = QtWidgets.QLabel("● POE2 창 대기")
        self.lbl_poe_dot.setStyleSheet("color: #8BA1B9; font-size: 11px; padding: 6px 14px;")
        sb_lay.addWidget(self.lbl_poe_dot)

        self.lbl_ver_small = QtWidgets.QLabel(f"v{self.version_cfg.get('version', '1.0.0')}")
        self.lbl_ver_small.setStyleSheet("color: #5C728C; font-size: 11px; padding: 0px 14px 4px 14px;")
        sb_lay.addWidget(self.lbl_ver_small)

        body_row.addWidget(sidebar)

        self.stack = QtWidgets.QStackedWidget(self.root)
        self._startup_trace("b_step=dashboard")
        self.stack.addWidget(self._build_dashboard_page())
        self._startup_trace("b_step=skill")
        self.stack.addWidget(self._build_skill_page())
        self._startup_trace("b_step=passive")
        self.stack.addWidget(self._build_passive_page())
        self._startup_trace("b_step=item")
        self.stack.addWidget(self._build_item_page())
        self._startup_trace("b_step=quest")
        self.stack.addWidget(self._build_quest_page())
        self._startup_trace("b_step=roadmap")
        self.stack.addWidget(self._build_roadmap_page())
        self._startup_trace("b_step=mcp_update")
        self.stack.addWidget(self._build_mcp_update_page())
        self._startup_trace("b_step=play_chat")
        self.play_chat = PlayChat()
        self.play_chat.decisionPending.connect(
            lambda pending: self.nav_buttons[7].setText("● 로컬 선택 요청" if pending else "✦ 로컬 자동 진행"))
        self.stack.addWidget(self.play_chat)
        self.play_effect = QtWidgets.QGraphicsOpacityEffect(self.play_chat)
        self.play_effect.setOpacity(1)
        self.play_chat.setGraphicsEffect(self.play_effect)
        self.play_fade = QtCore.QPropertyAnimation(self.play_effect, b"opacity", self)
        self.play_fade.setDuration(170)
        self.play_fade.setStartValue(.3)
        self.play_fade.setEndValue(1.)
        self._startup_trace("b_step=learning_page")
        self.learning_page = LearningPage(self.play_chat.blocks_recording)
        self._startup_trace("b_step=learning_page_ok")
        self.play_chat.recording_active = self.learning_page.is_recording
        self.watcher.on_live_line = self.learning_page.speed_line
        self.stack.addWidget(self.learning_page)
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.learning_page.shutdown)
        effect = QtWidgets.QGraphicsOpacityEffect(self.learning_page)
        effect.setOpacity(1.)
        self.learning_page.setGraphicsEffect(effect)
        self.learning_fade = QtCore.QPropertyAnimation(effect, b"opacity", self)
        self.learning_fade.setDuration(170)
        self.learning_fade.setStartValue(.3)
        self.learning_fade.setEndValue(1.)
        body_row.addWidget(self.stack, 1)

        root_layout.addLayout(body_row, 1)

    def _market_dialog(self):
        if hasattr(self, "_market_window"):
            self._market_window.show()
            self._market_window.raise_()
            return
        dialog = self._market_window = QtWidgets.QDialog(self)
        dialog.setWindowTitle("거래소 검색")
        layout = QtWidgets.QVBoxLayout(dialog)
        field = QtWidgets.QLineEdit()
        field.setPlaceholderText("아이템 이름 (한글, 영문, 숫자, 공백 64자 이내)")
        status = QtWidgets.QLabel("검색만 합니다. 구매는 아이템별 승인이 필요합니다.")
        status.setWordWrap(True)
        search = QtWidgets.QPushButton("검색")
        resume = QtWidgets.QPushButton("거래소 닫고 자동 진행 재개")
        for button in (search, resume):
            button.setAutoDefault(False)
        for widget in (field, search, resume, status):
            layout.addWidget(widget)
        dialog.resize(380, 190)
        timer = QtCore.QTimer(dialog)

        def request(query):
            session = self.play_chat.session
            if (not session or not session.is_alive() or not session.live.connected
                    or self.play_chat.recording_active()):
                status.setText("녹화를 종료하고 로컬 자동 진행을 시작하세요.")
                return
            job = session.live.market_search
            error = job.request(query)
            if error:
                status.setText(error)
                return
            dialog.pending_session = session
            status.setText("게임 화면 확인 중…")
            search.setEnabled(False)
            resume.setEnabled(False)
            timer.start(150)

        def poll():
            session = dialog.pending_session
            job = session.live.market_search
            if session.is_alive() and job.pending:
                return
            timer.stop()
            status.setText(job.status if session.is_alive() else "세션이 종료되었습니다.")
            search.setEnabled(True)
            resume.setEnabled(True)

        timer.timeout.connect(poll)
        search.clicked.connect(lambda: request(field.text()))
        field.returnPressed.connect(search.click)
        resume.clicked.connect(lambda: request(None))
        dialog.show()

    def switch_page(self, index: int, manual: bool = True) -> None:
        if 0 <= index < self.stack.count():
            if manual:
                # 사용자가 직접 사이드바 등으로 탭을 고르면 자동 복귀 플래그를 해제해 수동 선택을 존중합니다.
                self._auto_switched_from_key = None
            self.stack.setCurrentIndex(index)
            if self.stack.currentWidget() is self.play_chat:
                self.play_fade.start()
            elif self.stack.currentWidget() is self.learning_page:
                self.learning_fade.start()
            for i, btn in enumerate(self.nav_buttons):
                btn.setProperty("selected", "true" if i == index else "false")
                btn.style().unpolish(btn)
                btn.style().polish(btn)
            if index == 2 and hasattr(self, "in_app_passive_tree"):
                self.in_app_passive_tree.focus_next_node()
            elif index == 4 and hasattr(self, "in_app_quest_guide"):
                self._refresh_quest_guide_view()

    def _return_to_dashboard_if_auto_switched(self, expected_keys: Tuple[str, ...] = ("P", "I")) -> None:
        """P/I 단축키로 자동 전환된 탭이 열려 있었을 때만 대시보드(0)로 자동 복귀합니다."""
        if self._auto_switched_from_key in expected_keys:
            self._auto_switched_from_key = None
            self.switch_page(0, manual=False)

    # ── 페이지 0: 🏠 대시보드 · 튜토리얼 ────────────────────────────
    def _build_dashboard_page(self) -> QtWidgets.QWidget:
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(14)

        # 카드 1: 현재 적용 빌드 + 프리셋 전환 + 지역·레벨 + 다음 이동 골드 배지
        card1 = QtWidgets.QFrame()
        card1.setProperty("class", "Card")
        c1 = QtWidgets.QVBoxLayout(card1)
        c1.setContentsMargins(16, 14, 16, 14)
        c1.setSpacing(8)

        c1_top = QtWidgets.QHBoxLayout()
        lbl_c1_sub = QtWidgets.QLabel("현재 적용 빌드")
        lbl_c1_sub.setProperty("class", "Muted")
        c1_top.addWidget(lbl_c1_sub)
        c1_top.addStretch(1)

        self.cmb_preset = QtWidgets.QComboBox()
        self.cmb_preset.setMinimumWidth(220)
        self.cmb_preset.setToolTip("저장된 빌드 프리셋으로 1초 만에 전환")
        self.cmb_preset.currentIndexChanged.connect(self._on_preset_selected)
        c1_top.addWidget(self.cmb_preset)
        c1.addLayout(c1_top)

        c1_main = QtWidgets.QHBoxLayout()
        self.lbl_build_headline = QtWidgets.QLabel("레인저 · 데드아이 아이스샷 (Lv.1 · 액트 1 클리어펠 야영지)")
        self.lbl_build_headline.setStyleSheet("font-size: 16px; font-weight: bold; color: #FFFFFF;")
        self.lbl_build_headline.setWordWrap(True)
        c1_main.addWidget(self.lbl_build_headline, 1)

        self.lbl_next_zone_pill = QtWidgets.QLabel("다음 이동: -")
        self.lbl_next_zone_pill.setObjectName("GoldPill")
        c1_main.addWidget(self.lbl_next_zone_pill)
        c1.addLayout(c1_main)

        self.lbl_todo_list = QtWidgets.QLabel("")
        self.lbl_todo_list.setWordWrap(True)
        self.lbl_todo_list.setStyleSheet("color: #CFE0F2; line-height: 1.45;")
        c1.addWidget(self.lbl_todo_list)

        self.lbl_level_tip = QtWidgets.QLabel("")
        self.lbl_level_tip.setWordWrap(True)
        self.lbl_level_tip.setStyleSheet("color: #E0B05C; font-weight: bold;")
        c1.addWidget(self.lbl_level_tip)

        c1_btn_row = QtWidgets.QHBoxLayout()
        self.btn_preview_tutorial = QtWidgets.QPushButton("🔔 지역 튜토리얼 미리보기")
        self.btn_preview_tutorial.setObjectName("PrimaryAction")
        self.btn_preview_tutorial.clicked.connect(self.preview_zone_tutorial)
        c1_btn_row.addWidget(self.btn_preview_tutorial)

        self.lbl_import_status = QtWidgets.QLabel("")
        self.lbl_import_status.setProperty("class", "Muted")
        self.lbl_import_status.setWordWrap(True)
        c1_btn_row.addWidget(self.lbl_import_status, 1)
        c1.addLayout(c1_btn_row)
        lay.addWidget(card1)

        # 카드 2: 게임 위 튜토리얼 스위치 + 로그/시뮬레이터 컴팩트 바
        card2 = QtWidgets.QFrame()
        card2.setProperty("class", "Card")
        c2 = QtWidgets.QVBoxLayout(card2)
        c2.setContentsMargins(16, 14, 16, 14)
        c2.setSpacing(8)

        lbl_c2 = QtWidgets.QLabel("게임 위 튜토리얼 스위치")
        lbl_c2.setProperty("class", "SectionTitle")
        c2.addWidget(lbl_c2)

        self.chk_zone_tutorial = QtWidgets.QCheckBox("지역 이동·레벨업 튜토리얼 배너 (게임 상단 중앙 7~8초 자동 숨김)")
        self.chk_zone_tutorial.setChecked(self.show_zone_tutorial)
        self.chk_zone_tutorial.toggled.connect(self._on_tutorial_option_changed)
        c2.addWidget(self.chk_zone_tutorial)

        self.chk_passive_overlay = QtWidgets.QCheckBox("P 키 / 패시브 창 자동 감지 투명 패시브 라인 (Alt+P 위치 미세조정)")
        self.chk_passive_overlay.setChecked(self.show_passive_overlay)
        self.chk_passive_overlay.toggled.connect(self._on_tutorial_option_changed)
        c2.addWidget(self.chk_passive_overlay)

        self.chk_item_toast = QtWidgets.QCheckBox("Ctrl+C 아이템 맞춤 추천·실시간 시세 배너 (게임 상단 5초 자동 숨김)")
        self.chk_item_toast.setChecked(self.show_item_toast)
        self.chk_item_toast.toggled.connect(self._on_tutorial_option_changed)
        c2.addWidget(self.chk_item_toast)

        self.chk_status_pill = QtWidgets.QCheckBox("게임 좌측 상단 적용 상태 배지 표시 (클릭 통과)")
        self.chk_status_pill.setChecked(self.show_status_pill)
        self.chk_status_pill.toggled.connect(self._on_tutorial_option_changed)
        c2.addWidget(self.chk_status_pill)

        # 로그 & 시뮬레이터 컴팩트 줄
        sep = QtWidgets.QFrame()
        sep.setFrameShape(QtWidgets.QFrame.Shape.HLine)
        sep.setStyleSheet("color: #1F3045;")
        c2.addWidget(sep)

        log_row = QtWidgets.QHBoxLayout()
        self.lbl_log_path = QtWidgets.QLabel("로그 파일: 자동 탐색 대기 중")
        self.lbl_log_path.setProperty("class", "Muted")
        self.lbl_log_path.setWordWrap(True)
        log_row.addWidget(self.lbl_log_path, 1)

        btn_auto = QtWidgets.QPushButton("자동탐색")
        btn_auto.clicked.connect(self._auto_find_log)
        btn_pick = QtWidgets.QPushButton("파일지정")
        btn_pick.clicked.connect(self._pick_log_file)
        btn_reload = QtWidgets.QPushButton("JSON 새로고침")
        btn_reload.clicked.connect(self._reload_data_files)
        log_row.addWidget(btn_auto)
        log_row.addWidget(btn_pick)
        log_row.addWidget(btn_reload)
        c2.addLayout(log_row)

        sim_row = QtWidgets.QHBoxLayout()
        lbl_sim = QtWidgets.QLabel("🎮 시뮬레이터:")
        lbl_sim.setProperty("class", "Muted")
        sim_row.addWidget(lbl_sim)

        self.cmb_sim_zone = QtWidgets.QComboBox()
        self._populate_sim_zones()
        self.cmb_sim_zone.currentIndexChanged.connect(self._on_sim_zone_changed)
        sim_row.addWidget(self.cmb_sim_zone, 1)

        self.spn_sim_lv = QtWidgets.QSpinBox()
        self.spn_sim_lv.setRange(1, 100)
        self.spn_sim_lv.setPrefix("Lv.")
        self.spn_sim_lv.setValue(self.current_level)
        self.spn_sim_lv.valueChanged.connect(self._on_sim_level_changed)
        sim_row.addWidget(self.spn_sim_lv)

        for label, act_num, kw, lv in [
            ("액트1 Lv.5", 1, "클리어펠", 5),
            ("Lv.31 전환", 3, "지구라트", 31),
            ("맵핑 Lv.65", 6, "", 65),
        ]:
            b = QtWidgets.QPushButton(label)
            b.clicked.connect(lambda _=False, a=act_num, k=kw, l=lv: self._apply_sim_preset_by_act(a, k, l))
            sim_row.addWidget(b)
        c2.addLayout(sim_row)
        lay.addWidget(card2)

        card_dub = QtWidgets.QFrame()
        card_dub.setProperty("class", "Card")
        cdub = QtWidgets.QVBoxLayout(card_dub)
        cdub.setContentsMargins(16, 12, 16, 12)
        cdub.setSpacing(8)

        lbl_dub = QtWidgets.QLabel("🎙️ 한국어 더빙")
        lbl_dub.setProperty("class", "SectionTitle")
        cdub.addWidget(lbl_dub)

        self.chk_dubbing = QtWidgets.QCheckBox("실시간 NPC와 보스 한국어 더빙 켜기")
        self.chk_dubbing.setChecked(self.dubbing_enabled)
        self.chk_dubbing.toggled.connect(self._on_dubbing_config_changed)
        cdub.addWidget(self.chk_dubbing)

        dub_row = QtWidgets.QHBoxLayout()
        dub_row.setSpacing(8)
        self.btn_dub_test = QtWidgets.QPushButton("🔊 Windows 음성 테스트")
        self.btn_dub_test.setFixedHeight(32)
        self.btn_dub_test.clicked.connect(self._on_dubbing_test_clicked)
        dub_row.addWidget(self.btn_dub_test)
        cdub.addLayout(dub_row)

        self.lbl_dub_status = QtWidgets.QLabel()
        self.lbl_dub_status.setProperty("class", "Muted")
        self.lbl_dub_status.setWordWrap(True)
        cdub.addWidget(self.lbl_dub_status)
        self._refresh_dubbing_status()
        lay.addWidget(card_dub)

        # 카드 2-C: 🧭 로컬 8방향 가이드 (OpenCV · BFS)
        card_nav = QtWidgets.QFrame()
        card_nav.setProperty("class", "Card")
        cnav = QtWidgets.QVBoxLayout(card_nav)
        cnav.setContentsMargins(16, 12, 16, 12)
        cnav.setSpacing(8)

        lbl_nav = QtWidgets.QLabel("🧭 로컬 8방향 가이드 (OpenCV · BFS)")
        lbl_nav.setProperty("class", "SectionTitle")
        cnav.addWidget(lbl_nav)

        nav_top = QtWidgets.QHBoxLayout()
        nav_top.setSpacing(10)
        self.chk_ai_nav = QtWidgets.QCheckBox("화면·미니맵 보고 최적 8방향 자동 표시")
        self.chk_ai_nav.setChecked(self.ai_nav_enabled)
        self.chk_ai_nav.toggled.connect(self._on_ai_nav_config_changed)
        nav_top.addWidget(self.chk_ai_nav, 1)

        self.btn_ai_nav_now = QtWidgets.QPushButton("🧭 지금 방향 판단")
        self.btn_ai_nav_now.setFixedHeight(30)
        self.btn_ai_nav_now.clicked.connect(self._on_ai_nav_judge_now)
        nav_top.addWidget(self.btn_ai_nav_now)
        cnav.addLayout(nav_top)

        # 숫자·단위(120초, 100%, 5초)가 ▲▼ 버튼에 잘리지 않도록 별도 설정 줄 + 최소 폭 96px 확보
        nav_params = QtWidgets.QHBoxLayout()
        nav_params.setSpacing(8)
        lbl_int = QtWidgets.QLabel("자동 판단 주기:")
        lbl_int.setProperty("class", "Muted")
        nav_params.addWidget(lbl_int)

        self.spin_ai_nav_interval = QtWidgets.QSpinBox()
        self.spin_ai_nav_interval.setRange(5, 120)
        self.spin_ai_nav_interval.setValue(self.ai_nav_interval_sec)
        self.spin_ai_nav_interval.setSuffix(" 초")
        self.spin_ai_nav_interval.setMinimumWidth(96)
        self.spin_ai_nav_interval.setFixedHeight(30)
        self.spin_ai_nav_interval.valueChanged.connect(self._on_ai_nav_config_changed)
        nav_params.addWidget(self.spin_ai_nav_interval)

        lbl_min_c = QtWidgets.QLabel("최소 확률:")
        lbl_min_c.setProperty("class", "Muted")
        nav_params.addWidget(lbl_min_c)

        self.spin_ai_nav_min_conf = QtWidgets.QSpinBox()
        self.spin_ai_nav_min_conf.setRange(0, 100)
        self.spin_ai_nav_min_conf.setValue(self.ai_nav_min_confidence_pct)
        self.spin_ai_nav_min_conf.setSuffix("%")
        self.spin_ai_nav_min_conf.setMinimumWidth(96)
        self.spin_ai_nav_min_conf.setFixedHeight(30)
        self.spin_ai_nav_min_conf.setToolTip("설정한 확률(%) 이상일 때만 화살표와 지도 TARGET을 표시합니다.")
        self.spin_ai_nav_min_conf.valueChanged.connect(self._on_ai_nav_config_changed)
        nav_params.addWidget(self.spin_ai_nav_min_conf)

        lbl_arr = QtWidgets.QLabel("도착 재탐색:")
        lbl_arr.setProperty("class", "Muted")
        nav_params.addWidget(lbl_arr)

        self.spin_ai_nav_arrival_delay = QtWidgets.QSpinBox()
        self.spin_ai_nav_arrival_delay.setRange(1, 60)
        self.spin_ai_nav_arrival_delay.setValue(self.ai_nav_arrival_delay_sec)
        self.spin_ai_nav_arrival_delay.setSuffix(" 초")
        self.spin_ai_nav_arrival_delay.setMinimumWidth(96)
        self.spin_ai_nav_arrival_delay.setFixedHeight(30)
        self.spin_ai_nav_arrival_delay.setToolTip("목적지(◎ TARGET) 근처 도달 시 자동 재탐색 최소 딜레이(초)")
        self.spin_ai_nav_arrival_delay.valueChanged.connect(self._on_ai_nav_config_changed)
        nav_params.addWidget(self.spin_ai_nav_arrival_delay)
        nav_params.addStretch(1)
        cnav.addLayout(nav_params)

        self.lbl_ai_nav_status = QtWidgets.QLabel(
            f"사냥터에서 {self.ai_nav_interval_sec}초마다 누적 매핑 지도를 분석해 8방향 화살표를 표시합니다."
        )
        self.lbl_ai_nav_status.setProperty("class", "Muted")
        cnav.addWidget(self.lbl_ai_nav_status)

        self.lbl_ai_nav_target = QtWidgets.QLabel("🎯 찾는 대상: 현재 구역 퀘스트·출구 탐색 중")
        self.lbl_ai_nav_target.setWordWrap(True)
        self.lbl_ai_nav_target.setStyleSheet("color: #FCD34D; font-size: 11px; font-weight: bold;")
        cnav.addWidget(self.lbl_ai_nav_target)

        self.list_ai_quests = QtWidgets.QListWidget()
        self.list_ai_quests.setMaximumHeight(92)
        self.list_ai_quests.setSpacing(1)
        self.list_ai_quests.setWordWrap(False)
        self.list_ai_quests.setTextElideMode(QtCore.Qt.TextElideMode.ElideRight)
        self.list_ai_quests.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.list_ai_quests.setStyleSheet(
            "QListWidget { background: rgba(15, 23, 42, 190); border: 1px solid #334155; border-radius: 6px; "
            "color: #E2E8F0; font-size: 11px; padding: 2px; }"
            "QListWidget::item { padding: 2px 6px; margin: 0px; min-height: 18px; border-radius: 4px; }"
            "QListWidget::item:selected { background: #1D4ED8; color: #FFFFFF; font-weight: bold; }"
        )
        self.list_ai_quests.itemClicked.connect(self._on_ai_quest_selected)
        cnav.addWidget(self.list_ai_quests)

        self.lbl_ai_nav_countdown = QtWidgets.QLabel("")
        self.lbl_ai_nav_countdown.setStyleSheet("color: #38BDF8; font-size: 11px; font-weight: bold;")
        cnav.addWidget(self.lbl_ai_nav_countdown)

        self._refresh_ai_nav_target()
        self._refresh_ai_nav_countdown()

        # 실시간 누적 전체 지도 미리보기 (클릭 시 720x720 큰 화면 확대) + 상태 요약 + 초기화 버튼
        map_row = QtWidgets.QHBoxLayout()
        map_row.setSpacing(12)
        self.lbl_stitched_map_preview = _ClickableMapLabel("지도 대기 중\n(사냥터 이동 시\n자동 이어붙이기)")
        self.lbl_stitched_map_preview.setFixedSize(240, 240)
        self.lbl_stitched_map_preview.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.lbl_stitched_map_preview.setToolTip("클릭하면 큰 화면(720×720)으로 확대해서 봅니다")
        self.lbl_stitched_map_preview.setStyleSheet(
            "background-color: #05080E; border: 1px solid #223349; border-radius: 8px; "
            "color: #64748B; font-size: 11px;"
        )
        self.lbl_stitched_map_preview.clicked.connect(self._open_stitched_map_viewer)
        map_row.addWidget(self.lbl_stitched_map_preview, alignment=QtCore.Qt.AlignmentFlag.AlignTop)

        map_info_col = QtWidgets.QVBoxLayout()
        map_info_col.setSpacing(6)
        self.lbl_stitched_map_stats = QtWidgets.QLabel("🗺️ 대기 중 · 벽 0px · 이동 시 자동 누적")
        self.lbl_stitched_map_stats.setWordWrap(True)
        self.lbl_stitched_map_stats.setStyleSheet("color: #CBD5E1; font-size: 12px; font-weight: bold;")
        map_info_col.addWidget(self.lbl_stitched_map_stats)

        lbl_map_hint = QtWidgets.QLabel(
            "• 연보라선: 벽/장애물  ·  밝은 하늘색선: 미탐색 안개 경계\n"
            "• 빨강 +: 내 위치  ·  금빛 ◎: AI 예측 목적지\n"
            "• 지도를 클릭하면 720×720 큰 화면으로 확대됩니다."
        )
        lbl_map_hint.setWordWrap(True)
        lbl_map_hint.setStyleSheet("color: #94A3B8; font-size: 11px;")
        map_info_col.addWidget(lbl_map_hint)

        map_btn_row = QtWidgets.QHBoxLayout()
        self.btn_reset_stitched_map = QtWidgets.QPushButton("🔄 지도 초기화")
        self.btn_reset_stitched_map.setFixedHeight(28)
        self.btn_reset_stitched_map.clicked.connect(self._on_reset_stitched_map)
        map_btn_row.addWidget(self.btn_reset_stitched_map)

        btn_expand_map = QtWidgets.QPushButton("🔍 크게 보기")
        btn_expand_map.setFixedHeight(28)
        btn_expand_map.clicked.connect(self._open_stitched_map_viewer)
        map_btn_row.addWidget(btn_expand_map)
        map_btn_row.addStretch(1)
        map_info_col.addLayout(map_btn_row)
        map_info_col.addStretch(1)

        map_row.addLayout(map_info_col, stretch=1)
        cnav.addLayout(map_row)
        self._stitched_map_dialog: Optional[StitchedMapViewerDialog] = None
        lay.addWidget(card_nav)

        # 카드 3: 연동 상태 요약
        card3 = QtWidgets.QFrame()
        card3.setProperty("class", "Card")
        c3 = QtWidgets.QVBoxLayout(card3)
        c3.setContentsMargins(16, 12, 16, 12)
        c3.setSpacing(8)

        lbl_c3 = QtWidgets.QLabel("연동 상태")
        lbl_c3.setProperty("class", "SectionTitle")
        c3.addWidget(lbl_c3)

        pills_row = QtWidgets.QHBoxLayout()
        pills_row.setSpacing(10)
        self.lbl_dash_mcp_pill = QtWidgets.QLabel("● Antigravity MCP 확인 중")
        self.lbl_dash_mcp_pill.setObjectName("StatusGreenPill")
        pills_row.addWidget(self.lbl_dash_mcp_pill)

        self.lbl_dash_update_pill = QtWidgets.QLabel(f"● 자동 업데이트 v{self.version_cfg.get('version', '1.0.0')} 최신")
        self.lbl_dash_update_pill.setObjectName("StatusBluePill")
        pills_row.addWidget(self.lbl_dash_update_pill)

        pills_row.addStretch(1)
        btn_go_mcp = QtWidgets.QPushButton("MCP · 업데이트 관리 →")
        btn_go_mcp.clicked.connect(lambda: self.switch_page(6))
        pills_row.addWidget(btn_go_mcp)
        c3.addLayout(pills_row)
        lay.addWidget(card3)

        lay.addStretch(1)
        scroll.setWidget(page)
        return scroll

    # ── 페이지 1: ⚔️ 스킬 추천 ──────────────────────────────────────
    def _build_skill_page(self) -> QtWidgets.QWidget:
        self.in_app_skill_view = InAppSkillGuideWidget(store=self.store)
        self.in_app_skill_view.set_level(self.current_level)
        return self.in_app_skill_view

    # ── 페이지 2: 🌳 패시브 추천 ────────────────────────────────────
    def _build_passive_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        top_row = QtWidgets.QHBoxLayout()
        self.cmb_stage = QtWidgets.QComboBox()
        self._populate_passive_stages()
        self.cmb_stage.currentIndexChanged.connect(self._on_stage_combo_changed)
        top_row.addWidget(self.cmb_stage, 1)

        btn_sync = QtWidgets.QPushButton("현재 Lv 맞춤")
        btn_sync.clicked.connect(self._sync_stage_to_level)
        top_row.addWidget(btn_sync)

        self.btn_passive_canvas = QtWidgets.QPushButton("🗺️ 패시브 라인 열기 (P)")
        self.btn_passive_canvas.setObjectName("PrimaryAction")
        self.btn_passive_canvas.clicked.connect(self.toggle_passive_canvas)
        top_row.addWidget(self.btn_passive_canvas)

        self.btn_passive_cal = QtWidgets.QPushButton("🎯 좌표 맞추기 (Alt+P)")
        self.btn_passive_cal.clicked.connect(self.toggle_passive_calibration)
        top_row.addWidget(self.btn_passive_cal)
        layout.addLayout(top_row)

        self.in_app_passive_tree = InAppPassiveTreeWidget(
            on_allocated_changed=self._on_in_app_passive_allocated_changed,
            store=self.store,
        )
        saved_alloc = set(str(x) for x in (self.user_state.get("allocated_passive_ids") or []))
        self.in_app_passive_tree.set_build_state(level=self.current_level, allocated_ids=saved_alloc)
        layout.addWidget(self.in_app_passive_tree, 3)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMaximumHeight(220)
        self.passive_container = QtWidgets.QWidget()
        self.passive_layout = QtWidgets.QVBoxLayout(self.passive_container)
        self.passive_layout.setContentsMargins(2, 2, 4, 4)
        self.passive_layout.setSpacing(10)
        scroll.setWidget(self.passive_container)
        layout.addWidget(scroll, 1)
        return page

    def _on_in_app_passive_allocated_changed(self, allocated_ids: set) -> None:
        self.user_state["allocated_passive_ids"] = sorted(str(x) for x in allocated_ids)
        save_user_state(self.user_state)

    # ── 페이지 3: 🛡️ 아이템 추천 · 장비 비교 · 시세 ───────────────────
    def _build_item_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        ctrl_row = QtWidgets.QHBoxLayout()
        self.chk_clip_watch = QtWidgets.QCheckBox("게임 내 Ctrl+C 자동 감지")
        self.chk_clip_watch.setChecked(True)
        self.chk_clip_watch.toggled.connect(lambda v: setattr(self, "_clipboard_enabled", v))
        ctrl_row.addWidget(self.chk_clip_watch)
        ctrl_row.addStretch(1)

        btn_bow = QtWidgets.QPushButton("샘플 활 테스트")
        btn_bow.clicked.connect(lambda: self._evaluate_and_display_item(SAMPLE_BOW_KO, switch_page=False))
        btn_boots = QtWidgets.QPushButton("샘플 장화 테스트")
        btn_boots.clicked.connect(lambda: self._evaluate_and_display_item(SAMPLE_BOOTS_KO, switch_page=False))
        ctrl_row.addWidget(btn_bow)
        ctrl_row.addWidget(btn_boots)
        layout.addLayout(ctrl_row)

        # 장착 장비 비교 + 거래소 시세 2열 카드
        top_cards = QtWidgets.QHBoxLayout()
        top_cards.setSpacing(10)

        cmp_card = QtWidgets.QFrame()
        cmp_card.setProperty("class", "Card")
        cmp_lay = QtWidgets.QVBoxLayout(cmp_card)
        cmp_lay.setContentsMargins(12, 10, 12, 10)
        cmp_lay.setSpacing(6)
        cmp_top = QtWidgets.QHBoxLayout()
        self.lbl_compare_head = QtWidgets.QLabel("장착 장비 비교: Ctrl+C 후 등록하세요")
        self.lbl_compare_head.setWordWrap(True)
        self.lbl_compare_head.setStyleSheet("color: #5FD3FF; font-weight: bold;")
        cmp_top.addWidget(self.lbl_compare_head, 1)
        self.btn_register_equipped = QtWidgets.QPushButton("현재 장착으로 등록")
        self.btn_register_equipped.setEnabled(False)
        self.btn_register_equipped.clicked.connect(self._register_current_as_equipped)
        cmp_top.addWidget(self.btn_register_equipped)
        cmp_lay.addLayout(cmp_top)
        self.lbl_compare_detail = QtWidgets.QLabel("부위별 장착 장비를 등록하면 게임 상단 5초 업그레이드 배너가 자동 표시됩니다.")
        self.lbl_compare_detail.setWordWrap(True)
        self.lbl_compare_detail.setProperty("class", "Muted")
        cmp_lay.addWidget(self.lbl_compare_detail)
        top_cards.addWidget(cmp_card, 1)

        price_card = QtWidgets.QFrame()
        price_card.setProperty("class", "Card")
        p_lay = QtWidgets.QVBoxLayout(price_card)
        p_lay.setContentsMargins(12, 10, 12, 10)
        p_lay.setSpacing(6)
        p_top = QtWidgets.QHBoxLayout()
        self.lbl_price_summary = QtWidgets.QLabel("💰 거래소 시세: 아이템 Ctrl+C 시 자동 조회")
        self.lbl_price_summary.setWordWrap(True)
        self.lbl_price_summary.setStyleSheet("color: #E0B05C; font-weight: bold;")
        p_top.addWidget(self.lbl_price_summary, 1)
        self.btn_open_trade = QtWidgets.QPushButton("🌐 거래소 열기")
        self.btn_open_trade.setObjectName("PrimaryAction")
        self.btn_open_trade.clicked.connect(self._open_trade_url)
        p_top.addWidget(self.btn_open_trade)
        p_lay.addLayout(p_top)
        lbl_p_hint = QtWidgets.QLabel("poe2scout / poe.ninja / 공식 거래소 URL 자동 연동")
        lbl_p_hint.setProperty("class", "Muted")
        p_lay.addWidget(lbl_p_hint)
        top_cards.addWidget(price_card, 1)
        layout.addLayout(top_cards)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        content = QtWidgets.QWidget()
        c_lay = QtWidgets.QVBoxLayout(content)
        c_lay.setContentsMargins(2, 2, 4, 4)
        c_lay.setSpacing(10)

        self.in_app_equipment_view = InAppEquipmentPaperdollWidget(
            on_open_trade_url=self._open_trade_url,
            store=self.store,
        )
        self.in_app_equipment_view.update_gear(
            level=self.current_level,
            equipped_items=self.user_state.get("equipped_items", {}) or {},
        )
        c_lay.addWidget(self.in_app_equipment_view)

        hdr_card = QtWidgets.QFrame()
        hdr_card.setProperty("class", "Card")
        h_lay = QtWidgets.QHBoxLayout(hdr_card)
        h_lay.setContentsMargins(14, 12, 14, 12)
        h_lay.setSpacing(12)

        self.lbl_item_grade = QtWidgets.QLabel("-")
        self.lbl_item_grade.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.lbl_item_grade.setFixedSize(52, 52)
        self.lbl_item_grade.setStyleSheet(
            "background-color: #16263A; color: #5FD3FF; font-size: 24px; font-weight: bold; "
            "border: 2px solid #38BDF8; border-radius: 10px;"
        )
        h_lay.addWidget(self.lbl_item_grade)

        info_col = QtWidgets.QVBoxLayout()
        self.lbl_item_name = QtWidgets.QLabel("게임에서 아이템에 마우스를 올리고 Ctrl+C 를 누르세요")
        self.lbl_item_name.setWordWrap(True)
        self.lbl_item_name.setStyleSheet("font-size: 14px; font-weight: bold; color: #FFFFFF;")
        info_col.addWidget(self.lbl_item_name)

        self.lbl_item_meta = QtWidgets.QLabel("한글(카카오 POE2) · 영문 모두 자동 지원")
        self.lbl_item_meta.setProperty("class", "Muted")
        info_col.addWidget(self.lbl_item_meta)
        h_lay.addLayout(info_col, 1)
        c_lay.addWidget(hdr_card)

        verdict_card = QtWidgets.QFrame()
        verdict_card.setObjectName("TipCard")
        v_lay = QtWidgets.QVBoxLayout(verdict_card)
        v_lay.setContentsMargins(14, 10, 14, 10)
        v_lay.setSpacing(5)
        self.lbl_item_verdict = QtWidgets.QLabel("위 '샘플 활 테스트' 버튼으로 레벨·패시브 맞춤 추천을 바로 확인해 보세요.")
        self.lbl_item_verdict.setWordWrap(True)
        self.lbl_item_verdict.setStyleSheet("font-weight: bold; color: #E6F6FF;")
        v_lay.addWidget(self.lbl_item_verdict)
        self.lbl_req_warning = QtWidgets.QLabel("")
        self.lbl_req_warning.setWordWrap(True)
        self.lbl_req_warning.setStyleSheet("color: #F87171; font-weight: bold;")
        self.lbl_req_warning.setVisible(False)
        v_lay.addWidget(self.lbl_req_warning)
        self.lbl_item_context = QtWidgets.QLabel("")
        self.lbl_item_context.setWordWrap(True)
        self.lbl_item_context.setStyleSheet("color: #5FD3FF; font-size: 11px;")
        self.lbl_item_context.setVisible(False)
        v_lay.addWidget(self.lbl_item_context)
        self.lbl_item_tip = QtWidgets.QLabel("")
        self.lbl_item_tip.setWordWrap(True)
        self.lbl_item_tip.setProperty("class", "Muted")
        v_lay.addWidget(self.lbl_item_tip)
        c_lay.addWidget(verdict_card)

        mods_card = QtWidgets.QFrame()
        mods_card.setProperty("class", "Card")
        m_lay = QtWidgets.QVBoxLayout(mods_card)
        m_lay.setContentsMargins(14, 10, 14, 10)
        m_lay.setSpacing(6)
        m_hdr = QtWidgets.QLabel("✦ 감지된 핵심 유효 옵션")
        m_hdr.setProperty("class", "SectionTitle")
        m_lay.addWidget(m_hdr)
        self.lbl_item_mods = QtWidgets.QLabel("아직 평가된 아이템이 없습니다.")
        self.lbl_item_mods.setWordWrap(True)
        m_lay.addWidget(self.lbl_item_mods)
        c_lay.addWidget(mods_card)

        # 등록된 내 현재 장비 현황 카드 (9개 주요 부위 2열 배지 + 해제 버튼)
        eq_card = QtWidgets.QFrame()
        eq_card.setProperty("class", "Card")
        eq_lay = QtWidgets.QVBoxLayout(eq_card)
        eq_lay.setContentsMargins(14, 10, 14, 10)
        eq_lay.setSpacing(8)
        eq_hdr = QtWidgets.QLabel("📌 등록된 내 현재 장비 현황")
        eq_hdr.setProperty("class", "SectionTitle")
        eq_lay.addWidget(eq_hdr)

        self.equipped_grid = QtWidgets.QGridLayout()
        self.equipped_grid.setSpacing(6)
        eq_lay.addLayout(self.equipped_grid)
        c_lay.addWidget(eq_card)

        # 부위별 추천 장비 세팅 가이드라인 카드 (데드아이 아이스샷)
        guide_card = QtWidgets.QFrame()
        guide_card.setProperty("class", "Card")
        g_lay = QtWidgets.QVBoxLayout(guide_card)
        g_lay.setContentsMargins(14, 12, 14, 12)
        g_lay.setSpacing(8)

        self.lbl_gear_guide_hdr = QtWidgets.QLabel("📖 부위별 추천 장비 세팅 가이드라인")
        self.lbl_gear_guide_hdr.setProperty("class", "SectionTitle")
        g_lay.addWidget(self.lbl_gear_guide_hdr)

        self.lbl_level_buy_guide = QtWidgets.QLabel("")
        self.lbl_level_buy_guide.setWordWrap(True)
        self.lbl_level_buy_guide.setStyleSheet(
            "background-color: #102032; border: 1px solid #2A4B6C; border-radius: 7px; "
            "padding: 8px 10px; color: #E2E8F0; font-size: 11px; line-height: 1.45;"
        )
        g_lay.addWidget(self.lbl_level_buy_guide)

        self._gear_guide_rows_layout = QtWidgets.QVBoxLayout()
        self._gear_guide_rows_layout.setContentsMargins(0, 0, 0, 0)
        self._gear_guide_rows_layout.setSpacing(4)
        self._gear_guide_row_labels: List[QtWidgets.QLabel] = []
        g_lay.addLayout(self._gear_guide_rows_layout)

        self.lbl_gear_priority_tip = QtWidgets.QLabel("")
        self.lbl_gear_priority_tip.setWordWrap(True)
        self.lbl_gear_priority_tip.setStyleSheet(
            "background-color: #112333; color: #7DD3FC; border: 1px solid #1E4968; "
            "border-radius: 6px; padding: 7px 10px; font-size: 12px; font-weight: bold;"
        )
        g_lay.addWidget(self.lbl_gear_priority_tip)
        self._refresh_level_buy_guide()
        self._refresh_gear_guide()
        c_lay.addWidget(guide_card)

        c_lay.addStretch(1)
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)
        return page

    # ── 페이지 4: 📜 퀘스트 가이드 ─────────────────────────────────
    def _build_quest_page(self) -> QtWidgets.QWidget:
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(12)

        self.in_app_quest_guide = InAppQuestGuideWidget(
            completed_rewards=self.user_state.get("completed_reward_quests", []),
            on_refresh_requested=self._on_quest_guide_refresh_requested,
            on_reward_toggled=self._on_reward_quest_toggled,
            completed_steps=self.user_state.get("completed_quest_steps", []),
            on_step_toggled=self._on_quest_step_toggled,
            visited_zones=self.user_state.get("visited_zones", []),
        )
        lay.addWidget(self.in_app_quest_guide, 1)
        scroll.setWidget(page)
        return scroll

    def _resolve_current_act(self) -> int:
        if isinstance(self.current_zone_data, dict):
            try:
                act = int(self.current_zone_data.get("act", 1) or 1)
                if act in (1, 2, 3):
                    return act
            except Exception:
                pass
        return 1

    def _refresh_quest_guide_view(self, advice: Optional[Any] = None) -> None:
        if not hasattr(self, "in_app_quest_guide"):
            return
        adv = advice if advice is not None else self._compute_zone_route_advice()
        # v1.0.94: 게임 화면 우측 퀘스트 순서(_active_quests) 그대로 렌더링
        all_quests = list(self._active_quests)
        self.in_app_quest_guide.update_state(
            active_quests=all_quests,
            current_zone=self.current_zone_name,
            current_act=self._resolve_current_act(),
            route_advice=adv,
            completed_rewards=self.user_state.get("completed_reward_quests", []),
            completed_steps=self.user_state.get("completed_quest_steps", []),
            visited_zones=self.user_state.get("visited_zones", []),
        )
        if hasattr(self.in_app_quest_guide, "lbl_route_summary"):
            self._quest_guide_base_summary = self.in_app_quest_guide.lbl_route_summary.text()
        self._sync_town_goal_display()

    def _on_quest_guide_refresh_requested(self) -> None:
        self._invalidate_town_goal("퀘스트 다시 읽기 대기", bump_scene=True, reset_watcher=True)
        self._refresh_quest_guide_view()

    def _on_reward_quest_toggled(self, reward_id: str, checked: bool) -> None:
        cur = [str(x) for x in (self.user_state.get("completed_reward_quests") or []) if str(x).strip()]
        if checked and reward_id not in cur:
            cur.append(reward_id)
        elif not checked and reward_id in cur:
            cur = [x for x in cur if x != reward_id]
        self.user_state["completed_reward_quests"] = cur
        save_user_state(self.user_state)

    def _on_quest_step_toggled(self, step_id: str, checked: bool) -> None:
        cur = [str(x) for x in (self.user_state.get("completed_quest_steps") or []) if str(x).strip()]
        if checked and step_id not in cur:
            cur.append(step_id)
        elif not checked and step_id in cur:
            cur = [x for x in cur if x != step_id]
        self.user_state["completed_quest_steps"] = cur
        save_user_state(self.user_state)

    # ── 페이지 5: 📈 성장 로드맵 ───────────────────────────────────
    def _build_roadmap_page(self) -> QtWidgets.QWidget:
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(12)

        self.in_app_build_roadmap = InAppBuildRoadmapWidget(
            level=self.current_level,
            exalted=int(self.user_state.get("roadmap_exalted", 0) or 0),
            divine=int(self.user_state.get("roadmap_divine", 0) or 0),
            target_build=str(self.user_state.get("roadmap_target_build", "crit_eves_allrounder") or "crit_eves_allrounder"),
            currencies=dict(self.user_state.get("roadmap_currencies") or {}),
            active_quests=list(getattr(self, "_active_quests", []) or []),
            visited_zones=list(self.user_state.get("visited_zones") or []),
            completed_quest_steps=list(self.user_state.get("completed_quest_steps") or []),
            on_state_changed=self._on_roadmap_state_changed,
            on_scan_stash_requested=self._on_manual_stash_scan_requested,
            on_open_trade_url=self._open_trade_url,
        )
        lay.addWidget(self.in_app_build_roadmap, 1)
        scroll.setWidget(page)
        return scroll

    def _on_roadmap_state_changed(self, exalted: int, divine: int, target_build: str) -> None:
        self.user_state["roadmap_exalted"] = max(0, int(exalted))
        self.user_state["roadmap_divine"] = max(0, int(divine))
        self.user_state["roadmap_target_build"] = str(target_build or "crit_eves_allrounder")
        save_user_state(self.user_state)

    def _on_currency_scan_ready(self, exalted: int, divine: int, source: str, currencies: Any) -> None:
        self._stash_scan_busy = False
        if exalted < 0 or divine < 0:
            if hasattr(self, "in_app_build_roadmap"):
                self.in_app_build_roadmap.lbl_scan_status.setText(f"⚠ {source}")
            return
        curr_dict = dict(self.user_state.get("roadmap_currencies") or {})
        if isinstance(currencies,dict):
            curr_dict.update(currencies)
        curr_dict["exalted"] = exalted
        curr_dict["divine"] = divine
        self.user_state["roadmap_exalted"] = exalted
        self.user_state["roadmap_divine"] = divine
        self.user_state["roadmap_currencies"] = curr_dict
        save_user_state(self.user_state)
        if hasattr(self, "in_app_build_roadmap"):
            self.in_app_build_roadmap.update_currency(
                exalted=exalted, divine=divine, source=source, currencies=curr_dict
            )

    def _launch_currency_stash_scan_async(self, bgr: Any, source: str) -> None:
        if self._stash_scan_busy or bgr is None:
            return
        self._stash_scan_busy = True
        frame_copy = bgr.copy()

        def _worker() -> None:
            try:
                res = scan_currency_stash_image(frame_copy)
                if res is not None and res.get("is_currency_stash"):
                    self.currency_scan_ready.emit(
                        int(res["exalted"] if res["exalted"] is not None else self.user_state.get("roadmap_exalted",0)),
                        int(res["divine"] if res["divine"] is not None else self.user_state.get("roadmap_divine",0)),
                        source,
                        dict(res.get("currencies") or {}),
                    )
                else:
                    if source == "수동 스캔":
                        self.currency_scan_ready.emit(
                            -1,
                            -1,
                            "화폐 보관함을 인식하지 못했습니다 (보관함 화폐 탭을 연 상태에서 다시 눌러주세요)",
                            {},
                        )
                    else:
                        self._stash_scan_guard.reset_for_retry()
                        self._stash_scan_busy = False
            except Exception:
                self._stash_scan_guard.reset_for_retry()
                self._stash_scan_busy = False

        threading.Thread(target=_worker, daemon=True).start()

    def _maybe_trigger_currency_stash_scan(self, bgr: Any) -> None:
        is_open = detect_currency_stash_panel(bgr) is not None
        if self._stash_scan_guard.should_trigger(is_open=is_open):
            self._launch_currency_stash_scan_async(bgr, source="보관함 자동 인식")

    def _on_manual_stash_scan_requested(self) -> None:
        info = self._last_poe_rect or find_poe2_window(exclude_hwnd=int(self.winId()))
        if info is None or info.is_minimized:
            self._on_currency_scan_ready(-1, -1, "POE2 게임 창을 찾을 수 없습니다.", {})
            return
        crect = get_client_rect_physical(int(info.hwnd)) or (info.left, info.top, info.right, info.bottom)
        cw, ch = crect[2] - crect[0], crect[3] - crect[1]
        if cw < 300 or ch < 250:
            self._on_currency_scan_ready(-1, -1, "POE2 창 크기를 확인할 수 없습니다.", {})
            return
        bgr = capture_rect_physical_bgr(crect[0], crect[1], cw, ch, max_width=0)
        if bgr is None:
            self._on_currency_scan_ready(-1, -1, "화면 캡처에 실패했습니다.", {})
            return
        self._launch_currency_stash_scan_async(bgr, source="수동 스캔")

    # ── 페이지 6: 🔌 MCP · 업데이트 ────────────────────────────────
    def _build_mcp_update_page(self) -> QtWidgets.QWidget:
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(14)

        # Antigravity MCP 카드
        mcp_card = QtWidgets.QFrame()
        mcp_card.setProperty("class", "Card")
        mc = QtWidgets.QVBoxLayout(mcp_card)
        mc.setContentsMargins(16, 14, 16, 14)
        mc.setSpacing(10)

        lbl_mc_title = QtWidgets.QLabel("🔌 Codex · Antigravity MCP 연동 (poe2-guide)")
        lbl_mc_title.setProperty("class", "SectionTitle")
        mc.addWidget(lbl_mc_title)

        self.lbl_mcp_status = QtWidgets.QLabel("등록 상태 확인 중...")
        self.lbl_mcp_status.setWordWrap(True)
        mc.addWidget(self.lbl_mcp_status)
        self.lbl_codex_status = QtWidgets.QLabel()
        self.lbl_codex_status.setWordWrap(True)
        mc.addWidget(self.lbl_codex_status)

        lbl_mc_desc = QtWidgets.QLabel(
            "연결된 에이전트에서 가이드 업데이트, 로컬 실행·정지, 현재 게임 화면과 최근 전투 기록 조회를 요청할 수 있습니다."
        )
        lbl_mc_desc.setWordWrap(True)
        lbl_mc_desc.setProperty("class", "Muted")
        mc.addWidget(lbl_mc_desc)

        mc_btn_row = QtWidgets.QHBoxLayout()
        self.btn_reg_antigravity = QtWidgets.QPushButton("Antigravity MCP 지금 등록")
        self.btn_reg_antigravity.setObjectName("PrimaryAction")
        self.btn_reg_antigravity.clicked.connect(lambda: self._register_mcp_target("antigravity"))
        mc_btn_row.addWidget(self.btn_reg_antigravity)

        btn_reg_claude = QtWidgets.QPushButton("Claude Desktop에도 등록")
        btn_reg_claude.clicked.connect(lambda: self._register_mcp_target("claude"))
        mc_btn_row.addWidget(btn_reg_claude)
        mc_btn_row.addStretch(1)
        mc.addLayout(mc_btn_row)
        lay.addWidget(mcp_card)

        # 자동 업데이트 카드
        upd_card = QtWidgets.QFrame()
        upd_card.setProperty("class", "Card")
        uc = QtWidgets.QVBoxLayout(upd_card)
        uc.setContentsMargins(16, 14, 16, 14)
        uc.setSpacing(10)

        lbl_uc_title = QtWidgets.QLabel("🔄 GitHub Releases 자동 업데이트")
        lbl_uc_title.setProperty("class", "SectionTitle")
        uc.addWidget(lbl_uc_title)

        cur_ver = self.version_cfg.get("version", "1.0.0")
        repo = self.version_cfg.get("github_repo", "-")
        self.lbl_upd_info = QtWidgets.QLabel(f"현재 버전: v{cur_ver}  |  저장소: {repo}")
        self.lbl_upd_info.setStyleSheet("font-weight: bold; color: #FFFFFF;")
        uc.addWidget(self.lbl_upd_info)

        self.lbl_upd_status = QtWidgets.QLabel("상태: 최신 버전 여부 확인 대기 중")
        self.lbl_upd_status.setWordWrap(True)
        self.lbl_upd_status.setProperty("class", "Muted")
        uc.addWidget(self.lbl_upd_status)

        self.chk_auto_update = QtWidgets.QCheckBox("새 버전 발견 시 자동으로 다운로드 및 설치 (자동 업데이트)")
        self.chk_auto_update.setChecked(self.auto_update_enabled)
        self.chk_auto_update.toggled.connect(self._on_auto_update_toggled)
        uc.addWidget(self.chk_auto_update)

        self.pb_update = QtWidgets.QProgressBar()
        self.pb_update.setRange(0, 100)
        self.pb_update.setValue(0)
        self.pb_update.setVisible(False)
        uc.addWidget(self.pb_update)

        uc_btn_row = QtWidgets.QHBoxLayout()
        self.btn_check_update = QtWidgets.QPushButton("지금 업데이트 확인")
        self.btn_check_update.setObjectName("PrimaryAction")
        self.btn_check_update.clicked.connect(lambda: self._start_update_check(silent=False))
        uc_btn_row.addWidget(self.btn_check_update)

        self.btn_install_update = QtWidgets.QPushButton("업데이트 다운로드 및 설치")
        self.btn_install_update.setEnabled(False)
        self.btn_install_update.clicked.connect(lambda: self._start_update_download(auto_silent=False))
        uc_btn_row.addWidget(self.btn_install_update)
        uc_btn_row.addStretch(1)
        uc.addLayout(uc_btn_row)
        lay.addWidget(upd_card)

        lay.addStretch(1)
        scroll.setWidget(page)
        return scroll

    # ── 데이터 / 상태 초기화 ───────────────────────────────────────
    def _apply_saved_state(self) -> None:
        self.restore_window_geometry()
        self._geom_restore_done = True
        self._update_guide_toggle_style()
        self._sync_tray_menu_states()

    def restore_window_geometry(self) -> None:
        """저장된 앱 창 위치·크기·최대화 상태를 복원(연결 해제된 모니터 좌표는 주 모니터로 안전 보정)."""
        screens = QtGui.QGuiApplication.screens()
        primary = QtGui.QGuiApplication.primaryScreen()
        g = self.user_state.get("window_geometry")
        if isinstance(g, dict):
            try:
                w = max(self.minimumWidth(), int(g.get("w", self.width()) or self.width()))
                h = max(self.minimumHeight(), int(g.get("h", self.height()) or self.height()))
                x = int(g.get("x", self.x()))
                y = int(g.get("y", self.y()))
            except Exception:
                return
            rect = QtCore.QRect(x, y, w, h)
            on_screen = False
            for s in screens:
                inter = rect.intersected(s.availableGeometry())
                if inter.width() >= 80 and inter.height() >= 60:
                    on_screen = True
                    break
            if on_screen:
                self.setGeometry(x, y, w, h)
            elif primary is not None:
                avail = primary.availableGeometry()
                cw = max(self.minimumWidth(), min(w, avail.width()))
                ch = max(self.minimumHeight(), min(h, avail.height()))
                cx = avail.x() + max(0, (avail.width() - cw) // 2)
                cy = avail.y() + max(0, (avail.height() - ch) // 2)
                self.setGeometry(cx, cy, cw, ch)
            if bool(g.get("maximized", False)):
                self.setWindowState(self.windowState() | QtCore.Qt.WindowState.WindowMaximized)
            return

        # 하위 호환: 구버전 pos([x, y])만 저장된 경우
        legacy_pos = self.user_state.get("pos")
        if isinstance(legacy_pos, (list, tuple)) and len(legacy_pos) >= 2:
            try:
                lx, ly = int(legacy_pos[0]), int(legacy_pos[1])
            except Exception:
                return
            rect = QtCore.QRect(lx, ly, self.width(), self.height())
            for s in screens:
                inter = rect.intersected(s.availableGeometry())
                if inter.width() >= 80 and inter.height() >= 60:
                    self.move(lx, ly)
                    return

    def _save_window_geometry(self) -> None:
        """현재 창 크기·위치·최대화 상태를 user_state.json에 영구 저장."""
        if not getattr(self, "_geom_restore_done", False) or self.isMinimized():
            return
        is_max = bool(self.isMaximized())
        rect = self.normalGeometry() if is_max else self.geometry()
        if rect.width() <= 0 or rect.height() <= 0:
            rect = QtCore.QRect(self.x(), self.y(), self.width(), self.height())
        w = max(self.minimumWidth(), int(rect.width()))
        h = max(self.minimumHeight(), int(rect.height()))
        x = int(rect.x())
        y = int(rect.y())
        self.user_state["window_geometry"] = {
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "maximized": is_max,
        }
        self.user_state["pos"] = [x, y]
        save_user_state(self.user_state)

    def _init_log_connection(self) -> None:
        saved = self.user_state.get("log_path", "")
        if saved and Path(saved).is_file():
            self._attach_log_file(Path(saved), emit_tutorial=False)
        else:
            self._auto_find_log()

    def _init_timers(self) -> None:
        self.log_timer = QtCore.QTimer(self)
        self.log_timer.timeout.connect(self._poll_log)
        self.log_timer.start(500)

        self.hotkey_timer = QtCore.QTimer(self)
        self.hotkey_timer.timeout.connect(self._poll_hotkeys)
        self.hotkey_timer.start(50)

        cb = QtWidgets.QApplication.clipboard()
        cb.dataChanged.connect(self._check_clipboard)
        self.clip_timer = QtCore.QTimer(self)
        self.clip_timer.timeout.connect(self._check_clipboard)
        self.clip_timer.start(250)

        # 인벤토리/장착창/보관함 마우스 호버 자동 평가 & 이탈 즉시 닫힘 타이머 (60ms)
        self.hover_timer = QtCore.QTimer(self)
        self.hover_timer.timeout.connect(self._poll_hover_item_eval)
        self.hover_timer.start(60)

        self.poe_timer = QtCore.QTimer(self)
        self.poe_timer.timeout.connect(self._poll_poe2_window)
        self.poe_timer.start(150)

        self.passive_detect_timer = QtCore.QTimer(self)
        self.passive_detect_timer.timeout.connect(self._poll_passive_tree_screen)
        self.passive_detect_timer.start(450)

        # POE2 젬 가공 창 자동 감지 및 추천 젬 하이라이트 (300ms)
        self.gem_cutting_timer = QtCore.QTimer(self)
        self.gem_cutting_timer.timeout.connect(self._poll_gem_cutting_panel)
        self.gem_cutting_timer.start(300)

        # Jev · 로컬 비전 8방향 AI 방향 판단 타이머 (기본 30초, 사용자 5~120초 조절)
        self.ai_nav_timer = QtCore.QTimer(self)
        self.ai_nav_timer.timeout.connect(self._poll_ai_direction)
        self.ai_nav_timer.start(self.ai_nav_interval_sec * 1000)

        # POE2 우측 퀘스트 추적창 실시간 동기화 타이머 (4초 주기, 텍스트 변화 시에만 추출)
        self.quest_tracker_timer = QtCore.QTimer(self)
        self.quest_tracker_timer.timeout.connect(self._poll_quest_tracker)
        self.quest_tracker_timer.start(4000)

        # 대시보드 누적 전체 지도 미리보기 1초 주기 갱신 타이머
        self.stitched_map_ui_timer = QtCore.QTimer(self)
        self.stitched_map_ui_timer.timeout.connect(self._refresh_stitched_map_preview)
        self.stitched_map_ui_timer.start(1000)

        # MCP 명령 큐 폴링 (500ms)
        self.mcp_cmd_timer = QtCore.QTimer(self)
        self.mcp_cmd_timer.timeout.connect(self._poll_mcp_commands)
        self.mcp_cmd_timer.start(500)

        QtCore.QTimer.singleShot(3000, lambda: self._start_update_check(silent=True))
        self.update_timer = QtCore.QTimer(self)
        self.update_timer.timeout.connect(lambda: self._start_update_check(silent=True))
        self.update_timer.start(300_000)

    # ── 빌드 URL 자동 전환 & 프리셋 관리 ───────────────────────────
    def _refresh_preset_combo(self) -> None:
        try:
            presets = build_importer.list_build_presets(self.store.data_dir)
        except Exception:
            presets = []
        self.cmb_preset.blockSignals(True)
        self.cmb_preset.clear()
        cur_build = str(self.store.passive_progression.get("build_name", ""))
        selected_idx = 0
        for idx, p in enumerate(presets):
            label = str(p.get("build_name") or p.get("preset_id"))
            pid = str(p.get("preset_id"))
            self.cmb_preset.addItem(label, pid)
            if cur_build and (label in cur_build or cur_build in label):
                selected_idx = idx
        if self.cmb_preset.count() > 0:
            self.cmb_preset.setCurrentIndex(selected_idx)
        self.cmb_preset.blockSignals(False)

    def _on_import_build_clicked(self) -> None:
        url = self.txt_build_url.text().strip()
        if not url:
            self.lbl_import_status.setText("⚠ Mobalytics 또는 Maxroll 빌드 URL을 먼저 붙여넣어 주세요.")
            return
        self.btn_import_build.setEnabled(False)
        self.btn_import_build.setText("분석 중...")
        self.lbl_import_status.setText("⏳ 빌드 가이드 분석 및 5,422노드 패시브 경로 생성 중...")

        def _worker() -> None:
            res = build_importer.apply_imported_build(url, self.store.data_dir)
            self.build_import_ready.emit(res)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_build_import_ready(self, res: Any) -> None:
        self.btn_import_build.setEnabled(True)
        self.btn_import_build.setText("빌드 자동 적용")
        if not getattr(res, "ok", False):
            self.lbl_import_status.setText(f"⚠ {getattr(res, 'message', '빌드 가져오기 실패')}")
            return
        self._reload_data_files()
        self._refresh_preset_combo()
        self.lbl_import_status.setText(f"✔ {res.message}")
        self.txt_build_url.clear()
        if hasattr(self, "tray_icon") and self.tray_icon.isVisible():
            self.tray_icon.showMessage(
                "POE2 빌드 전환 완료",
                res.message,
                QtWidgets.QSystemTrayIcon.MessageIcon.Information,
                3000,
            )

    def _on_preset_selected(self, idx: int) -> None:
        pid = self.cmb_preset.itemData(idx)
        if not pid:
            return
        res = build_importer.switch_build_preset(str(pid), self.store.data_dir)
        if res.ok:
            self._reload_data_files()
            self.lbl_import_status.setText(f"✔ {res.message}")

    # ── MCP 등록 & 명령 큐 폴링 ────────────────────────────────────
    def _refresh_mcp_status(self) -> None:
        cfg_path = Path.home() / ".gemini" / "antigravity" / "mcp_config.json"
        registered = False
        if cfg_path.is_file():
            try:
                raw = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
                servers = raw.get("mcpServers", {}) if isinstance(raw, dict) else {}
                registered = mcp_server.SERVER_NAME in servers
            except Exception:
                registered = False

        if registered:
            self.lbl_mcp_status.setText(f"✔ 등록됨 ({cfg_path})")
            self.lbl_mcp_status.setStyleSheet("color: #34D399; font-weight: bold;")
            self.lbl_dash_mcp_pill.setText("● Antigravity MCP 연결됨")
            self.lbl_dash_mcp_pill.setObjectName("StatusGreenPill")
        else:
            self.lbl_mcp_status.setText(f"미등록 ({cfg_path}) — 아래 버튼으로 1초 만에 자동 등록할 수 있습니다.")
            self.lbl_mcp_status.setStyleSheet("color: #E0B05C; font-weight: bold;")
            self.lbl_dash_mcp_pill.setText("● Antigravity MCP 미등록")
            self.lbl_dash_mcp_pill.setObjectName("GoldPill")
        self.lbl_codex_status.setText("Codex MCP 등록됨" if mcp_server.codex_registered() else "Codex MCP 미등록")
        self.lbl_dash_mcp_pill.style().unpolish(self.lbl_dash_mcp_pill)
        self.lbl_dash_mcp_pill.style().polish(self.lbl_dash_mcp_pill)

    def _register_mcp_target(self, target: str) -> None:
        try:
            res = mcp_server.register_mcp_config(target)
            self._refresh_mcp_status()
            if res:
                self.lbl_mcp_status.setText(f"✔ {target} MCP 등록 완료! ({res[0].get('config_path', '')})")
                self.lbl_mcp_status.setStyleSheet("color: #34D399; font-weight: bold;")
        except Exception as exc:
            self.lbl_mcp_status.setText(f"⚠ MCP 등록 오류: {exc}")
            self.lbl_mcp_status.setStyleSheet("color: #F87171; font-weight: bold;")

    def _focus_self_for_vision_practice(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _focus_self_for_recording(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _handle_play_command(self, action, args=None):
        if self._quitting:
            return {"error": "가이드를 종료하는 중입니다."}
        if action in ("get_vision_practice_status", "start_vision_practice", "stop_vision_practice"):
            page = getattr(self, "learning_page", None)
            if page is None:
                return {"error": "학습 화면이 준비되지 않았습니다."}
            if action == "get_vision_practice_status":
                return page.vision_practice_status()
            if action == "start_vision_practice":
                return page.start_vision_practice_mcp(
                    args,
                    on_confirmed_start=self._focus_self_for_vision_practice,
                )
            return page.stop_vision_practice_mcp()
        if action in ("get_learning_status", "stop_learning", "get_recording_status", "start_recording", "stop_recording"):
            page = getattr(self, "learning_page", None)
            if page is None:
                return {"error": "학습 화면이 준비되지 않았습니다."}
            if action == "get_learning_status":
                return page.learning_status()
            if action == "stop_learning":
                return page.stop_learning_mcp(args)
            if action == "get_recording_status":
                return page.recording_status()
            if action == "start_recording":
                btn_check = getattr(self, "btn_check_update", None)
                play_chat = getattr(self, "play_chat", None)
                def _is_update_busy():
                    return bool(
                        getattr(self, "_update_downloading", False)
                        or getattr(self, "_mcp_update_requested", False)
                        or (
                            btn_check is not None
                            and callable(getattr(btn_check, "isEnabled", None))
                            and btn_check.isEnabled() is False
                        )
                    )
                def _is_play_busy():
                    session = getattr(play_chat, "session", None)
                    return bool(
                        session is not None
                        and callable(getattr(session, "is_alive", None))
                        and session.is_alive() is True
                    )
                return page.start_recording_mcp(
                    args,
                    on_confirmed_start=self._focus_self_for_recording,
                    is_update_busy=_is_update_busy,
                    is_play_busy=_is_play_busy,
                )
            return page.stop_recording_mcp(args)
        if action in ("get_pending_exalted_observations", "confirm_exalted_change"):
            page = getattr(self, "learning_page", None)
            if page is None:
                return {"error": "학습 화면이 준비되지 않았습니다."}
            from play_runtime.economy_confirm_control import handle_economy_confirm_command
            return handle_economy_confirm_command(self, page, action, args)
        session = self.play_chat.session
        active = bool(session and session.is_alive())
        if action=="send_local_task":
            msg=args.get("message") if isinstance(args,dict) and set(args)=={"message"} else None
            if not isinstance(msg,str) or not 0<len(msg.strip())<=600 or msg.strip() in ("실행","정지","상태","진행 상황"):
                return {"error":"유효한 로컬 요청이 필요합니다."}
            if not active or not session.live.connected:
                return {"error":"로컬 진행을 실행한 뒤 다시 시도하세요."}
            stripped = msg.strip()
            passive_match = re.fullmatch(r"패시브\s+([가-힣A-Za-z0-9%+\- ]{2,40})", stripped)
            passive_ok = bool(passive_match and passive_match[1].strip() not in ("변경", "초기화", "환불"))
            if stripped not in ("가방 정리","인벤토리 정리","정리","보관","마우스 이동으로 변경") and not re.fullmatch(r"골드 목표 ([0-9]{1,9}|취소)", stripped) and not passive_ok:
                return {"error":"가방 정리, 골드 목표, 패시브 또는 ‘마우스 이동으로 변경’만 지원합니다."}
            self.play_chat.send(stripped)
            return {"state":"queued"}
        if action == "game_panel":
            if not active or not isinstance(args, dict):
                return {"error": "실행 중인 로컬 세션이 필요합니다."}
            return session.live.computer.control(args.get("action"), args.get("x"), args.get("y"))
        if action == "start_local_play":
            if self.play_chat.recording_active():
                return {"error": "학습 화면에서 녹화를 먼저 정지하세요."}
            if active:
                return {"state": "active"}
            self.play_chat.start_session()
            if not self.play_chat.session or not self.play_chat.session.is_alive():
                return {"error": "로컬 진행을 시작하지 못했습니다. 게임 창을 확인하세요."}
            return {"state": "starting"}
        if action == "stop_local_play":
            self.play_chat.send("정지")
            return {"state": "stopping" if active else "stopped"}
        if action == "update_guide":
            if self._update_downloading:
                return {"state": "downloading"}
            page = getattr(self, "learning_page", None)
            if page is not None:
                if page.is_recording():
                    return {"state": "deferred"}
                if page.is_training():
                    if getattr(page, "_auto_job", False) is not True:
                        return {"state": "deferred"}
                    if callable(getattr(page, "pause_auto_training_for_update", None)):
                        page.pause_auto_training_for_update()
                    if callable(getattr(page, "stop_learning_mcp", None)):
                        page.stop_learning_mcp({"for_update": True})
                    self._mcp_update_requested = True
                    if not page.is_training():
                        if self.btn_check_update.isEnabled():
                            self._start_update_check(silent=False)
                        return {"state": "checking", "auto_training_stopped": True}
                    return {"state": "checking", "auto_training_stopping": True}
            if (page is not None
                    and callable(getattr(page, "is_auto_paused_for_update", None))
                    and page.is_auto_paused_for_update() is True
                    and callable(getattr(page, "pause_auto_training_for_update", None))):
                page.pause_auto_training_for_update()
            self._mcp_update_requested = True
            if self.btn_check_update.isEnabled():
                self._start_update_check(silent=False)
            return {"state": "checking"}
        return {"error": "지원하지 않는 명령입니다."}

    def _poll_mcp_commands(self) -> None:
        if getattr(self, "_mcp_dispatching", False):
            return
        self._mcp_dispatching = True
        try:
            guide_control.dispatch(self._mcp_cmd_path.parent, self._handle_play_command)
        finally:
            self._mcp_dispatching = False
        if (
            getattr(self, "_mcp_update_requested", False)
            and not self._quitting
            and not self._update_downloading
            and self.btn_check_update.isEnabled()
        ):
            page = getattr(self, "learning_page", None)
            if page is None or not (page.is_recording() or page.is_training()):
                self._start_update_check(silent=False)
        session=self.play_chat.session
        if (self.auto_update_enabled and session and session.is_alive() and not session.stop_event.is_set()
                and session.live.policy_update.is_set() and not self._quitting and not self._update_downloading
                and self.btn_check_update.isEnabled()):
            session.live.policy_update.clear()
            self.btn_check_update.click()
        if not self._mcp_cmd_path.is_file():
            return
        try:
            raw = json.loads(self._mcp_cmd_path.read_text(encoding="utf-8-sig"))
            cmds = raw.get("commands", []) if isinstance(raw, dict) else []
            if not cmds:
                return
            # 큐 비우기 (원자적 교체)
            tmp = self._mcp_cmd_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"commands": []}, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self._mcp_cmd_path)

            if not self.guide_active:
                return
            last_cmd = cmds[-1]
            if isinstance(last_cmd, dict):
                self.tutorial_banner.show_custom_banner(
                    title=str(last_cmd.get("title", "❄ MCP 가이드 알림")),
                    body=str(last_cmd.get("body", "")),
                    poe_rect=self._last_poe_rect,
                    duration_ms=7000,
                )
        except Exception:
            pass

    # ── GitHub 자동 업데이트 비동기 확인 & 설치 ────────────────────
    def _on_auto_update_toggled(self, checked: bool) -> None:
        self.auto_update_enabled = bool(checked)
        self.user_state["auto_update_enabled"] = self.auto_update_enabled
        save_user_state(self.user_state)

    def _release_learning_update_pause(self) -> None:
        page = getattr(self, "learning_page", None)
        release = getattr(page, "release_update_pause", None)
        if callable(release):
            release()

    def _defer_update_for_learning(self, *, notify: bool) -> bool:
        page = getattr(self, "learning_page", None)
        if page is None or not (page.is_recording() or page.is_training()):
            return False
        if notify:
            self.lbl_upd_status.setText("녹화 또는 학습 중이라 업데이트를 보류했습니다. 종료 후 다시 확인합니다.")
            self.lbl_upd_status.setStyleSheet("color: #8BA1B9;")
        return True

    def _start_update_check(self, silent: bool = False) -> None:
        if self._defer_update_for_learning(notify=not silent):
            if not silent:
                self._mcp_update_requested = False
            return
        if not silent:
            self.btn_check_update.setEnabled(False)
            self.lbl_upd_status.setText("⏳ GitHub Releases 최신 버전 확인 중...")

        cur_ver = self.version_cfg.get("version", "1.0.0")
        repo = self.version_cfg.get("github_repo", "")
        asset = self.version_cfg.get("installer_asset_name", "Poe2GuideSetup.exe")

        def _worker() -> None:
            info = updater.check_for_update(cur_ver, repo, timeout=8.0, installer_asset_name=asset)
            self.update_check_ready.emit(info, silent)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_update_check_ready(self, info: Any, silent: bool) -> None:
        self.btn_check_update.setEnabled(True)
        requested = self._mcp_update_requested and not silent
        if not silent:
            self._mcp_update_requested = False
        if self._defer_update_for_learning(notify=not silent):
            if not silent:
                self._release_learning_update_pause()
            return
        self._latest_update_info = info
        if getattr(info, "has_update", False):
            self.lbl_upd_status.setText(
                f"🎉 새 버전 v{info.latest_version} 출시! (현재 v{info.current_version})\n{info.release_notes[:160]}"
            )
            self.lbl_upd_status.setStyleSheet("color: #34D399; font-weight: bold;")
            self.btn_install_update.setEnabled(bool(info.download_url))
            self.lbl_dash_update_pill.setText(f"● 새 버전 v{info.latest_version} 사용 가능")
            self.lbl_dash_update_pill.setObjectName("GoldPill")
            self.lbl_dash_update_pill.style().unpolish(self.lbl_dash_update_pill)
            self.lbl_dash_update_pill.style().polish(self.lbl_dash_update_pill)

            if (self.auto_update_enabled or requested) and info.download_url and not self._update_downloading:
                notice = f"새 버전 v{info.latest_version} 자동 다운로드 및 업데이트를 시작합니다..."
                self.lbl_upd_status.setText(f"⏳ {notice}")
                self.lbl_dash_update_pill.setText(f"● v{info.latest_version} 자동 업데이트 중...")
                if hasattr(self, "tray_icon") and self.tray_icon.isVisible():
                    self.tray_icon.showMessage(
                        "POE2 가이드 자동 업데이트",
                        notice,
                        QtWidgets.QSystemTrayIcon.MessageIcon.Information,
                        4000,
                    )
                self._start_update_download(auto_silent=True)
                return

            if silent and hasattr(self, "tray_icon") and self.tray_icon.isVisible():
                self.tray_icon.showMessage(
                    "POE2 가이드 업데이트 알림",
                    f"새 버전 v{info.latest_version}을 설치할 수 있습니다. (MCP · 업데이트 탭)",
                    QtWidgets.QSystemTrayIcon.MessageIcon.Information,
                    4000,
                )
        else:
            ver = getattr(info, "current_version", self.version_cfg.get("version", "1.0.0"))
            self.lbl_upd_status.setText(f"✔ 현재 최신 버전(v{ver})을 사용 중입니다.")
            self.lbl_upd_status.setStyleSheet("color: #8BA1B9;")
            self.btn_install_update.setEnabled(False)
            self.lbl_dash_update_pill.setText(f"● 자동 업데이트 v{ver} 최신")
        if not silent:
            self._release_learning_update_pause()

    def _start_update_download(self, auto_silent: bool = False) -> None:
        info = self._latest_update_info
        if not info or not info.download_url or self._update_downloading:
            if not self._update_downloading:
                self._release_learning_update_pause()
            return
        if self._defer_update_for_learning(notify=True):
            self._release_learning_update_pause()
            return
        page = getattr(self, "learning_page", None)
        if (page is not None
                and callable(getattr(page, "is_auto_paused_for_update", None))
                and page.is_auto_paused_for_update() is True
                and callable(getattr(page, "pause_auto_training_for_update", None))):
            page.pause_auto_training_for_update()
        self._update_downloading = True
        self._update_auto_silent = bool(auto_silent)
        self._update_expected_sha256 = ""
        self.btn_install_update.setEnabled(False)
        self.pb_update.setVisible(True)
        self.pb_update.setValue(0)
        if self._update_auto_silent:
            self.lbl_upd_status.setText(
                f"⏳ 새 버전 v{info.latest_version} 자동 다운로드 및 업데이트를 시작합니다..."
            )
        else:
            self.lbl_upd_status.setText("⏳ 새 설치 파일 다운로드 중...")

        fast_url = str(getattr(info, "fast_download_url", "") or "").strip()
        fast_sha_url = str(getattr(info, "fast_sha256_url", "") or "").strip()
        fast_sha_hex = str(getattr(info, "fast_expected_sha256", "") or "").strip()
        can_fast_zip = False
        if self._update_auto_silent and fast_url and (fast_sha_url or fast_sha_hex):
            try:
                can_fast_zip = (updater.get_app_base_dir() / "Poe2GuideMCP.exe").is_file()
            except Exception:
                can_fast_zip = False

        asset_name = self.version_cfg.get("installer_asset_name", "Poe2GuideSetup.exe")
        dest_exe = Path(tempfile.gettempdir()) / asset_name
        dest_zip = Path(tempfile.gettempdir()) / "Poe2GuidePayload.zip"

        def _worker() -> None:
            try:
                if can_fast_zip:
                    try:
                        expected_sha = fast_sha_hex or updater.fetch_expected_sha256(fast_sha_url, timeout=8.0)
                        if expected_sha:
                            zip_path = updater.download_installer(
                                fast_url,
                                dest_zip,
                                progress_cb=lambda cur, tot: self.update_download_progress.emit(cur, tot),
                            )
                            if updater.verify_file_sha256(zip_path, expected_sha):
                                self._update_expected_sha256 = expected_sha
                                self.update_download_finished.emit(str(zip_path), "")
                                return
                    except Exception:
                        pass
                path = updater.download_installer(
                    info.download_url,
                    dest_exe,
                    progress_cb=lambda cur, tot: self.update_download_progress.emit(cur, tot),
                )
                self.update_download_finished.emit(str(path), "")
            except Exception as exc:
                self.update_download_finished.emit("", str(exc))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_update_download_progress(self, downloaded: int, total: int) -> None:
        if total > 0:
            pct = min(100, int(downloaded * 100 / total))
            self.pb_update.setValue(pct)

    def _on_update_download_finished(self, path_str: str, err: str) -> None:
        self._update_downloading = False
        if err or not path_str:
            self.btn_install_update.setEnabled(True)
            self.lbl_upd_status.setText(f"⚠ 다운로드 실패: {err}")
            self.lbl_upd_status.setStyleSheet("color: #F87171;")
            self._release_learning_update_pause()
            return
        if self._defer_update_for_learning(notify=True):
            self.pb_update.setVisible(False)
            self.btn_install_update.setEnabled(True)
            self.lbl_dash_update_pill.setText("● 업데이트 보류 중")
            self._release_learning_update_pause()
            return
        self.pb_update.setValue(100)
        if self._update_auto_silent:
            self.lbl_upd_status.setText("✔ 다운로드 완료! 자동 무인 설치 후 새 버전으로 재실행합니다...")
        else:
            self.lbl_upd_status.setText("✔ 다운로드 완료! 설치 마법사를 실행합니다...")
        try:
            self._save_window_geometry()
            page = getattr(self, "learning_page", None)
            if page is not None:
                page.shutdown()
            downloaded_path = Path(path_str)
            if downloaded_path.suffix.lower() == ".zip":
                updater.launch_payload_updater_and_exit(
                    downloaded_path,
                    updater.get_app_base_dir(),
                    expected_sha256=getattr(self, "_update_expected_sha256", ""),
                    exit_app=False,
                )
            else:
                updater.launch_installer_and_exit(
                    downloaded_path,
                    silent=self._update_auto_silent,
                    exit_app=False,
                )
            self.quit_app()
        except Exception as exc:
            self.btn_install_update.setEnabled(True)
            self.lbl_upd_status.setText(f"⚠ 설치 파일 실행 오류: {exc}")
            self._release_learning_update_pause()

    # ── 가이드 실행/중지 및 튜토리얼 제어 ──────────────────────────
    def _populate_sim_zones(self) -> None:
        self.cmb_sim_zone.blockSignals(True)
        self.cmb_sim_zone.clear()
        for z in self.store.get_zones():
            self.cmb_sim_zone.addItem(f"액트 {z.get('act', '?')} · {z.get('name_ko', '')}", z)
        self.cmb_sim_zone.blockSignals(False)

    def _populate_passive_stages(self) -> None:
        self.cmb_stage.blockSignals(True)
        self.cmb_stage.clear()
        for st in self.store.get_passive_stages():
            self.cmb_stage.addItem(st.get("title", st.get("id", "단계")), st.get("id"))
        self.cmb_stage.blockSignals(False)

    def toggle_guide_active(self) -> None:
        self.guide_active = not self.guide_active
        self.user_state["guide_active"] = self.guide_active
        save_user_state(self.user_state)
        self._update_guide_toggle_style()
        self._sync_tray_menu_states()
        if not self.guide_active:
            self._passive_auto_opened = False
            self._passive_manual_open = False
            self.passive_canvas.close_overlay()
            self.tutorial_banner.hide()
            self.toast_banner.hide()
            self.status_pill.hide()
            if not self._is_town_goal_tracking_active():
                self._invalidate_town_goal("가이드 및 자동 진행 비활성", bump_scene=True, reset_watcher=True)
        else:
            self._sync_status_pill()

    def _update_guide_toggle_style(self) -> None:
        self.btn_guide_toggle.setProperty("active", "true" if self.guide_active else "false")
        self.btn_guide_toggle.setText("▶ 가이드 실행 중" if self.guide_active else "⏹ 가이드 중지됨")
        self.btn_guide_toggle.style().unpolish(self.btn_guide_toggle)
        self.btn_guide_toggle.style().polish(self.btn_guide_toggle)

    def _on_tutorial_option_changed(self) -> None:
        self.show_zone_tutorial = self.chk_zone_tutorial.isChecked()
        self.show_ingame_ui_overlays = self.chk_passive_overlay.isChecked()
        self.show_passive_overlay = self.show_ingame_ui_overlays
        self.show_item_toast = self.chk_item_toast.isChecked()
        self.show_status_pill = self.chk_status_pill.isChecked()
        self.user_state["show_zone_tutorial"] = self.show_zone_tutorial
        self.user_state["show_zone_tutorial_v2"] = self.show_zone_tutorial
        self.user_state["show_ingame_ui_overlays"] = self.show_ingame_ui_overlays
        self.user_state["show_passive_overlay"] = self.show_passive_overlay
        self.user_state["show_item_toast"] = self.show_item_toast
        self.user_state["show_status_pill_v2"] = self.show_status_pill
        save_user_state(self.user_state)
        if not self.show_zone_tutorial and self.tutorial_banner.isVisible():
            self.tutorial_banner.hide()
        if not self.show_ingame_ui_overlays:
            if self.passive_canvas.isVisible():
                self.passive_canvas.close_overlay()
            if self.gem_cutting_overlay.isVisible():
                self.gem_cutting_overlay.hide()
            if self.skill_links_overlay.isVisible():
                self.skill_links_overlay.hide()
        self._sync_status_pill()

    def _build_status_pill_text(self) -> str:
        zone_short = (
            str(self.current_zone_data.get("name_ko", self.current_zone_name))
            if self.current_zone_data
            else self.current_zone_name
        )
        zone_short = zone_short[:12]
        raw_build = str(self.store.passive_progression.get("build_name") or "데드아이 아이스샷")
        build_short = raw_build.replace("POE2 1.0 ", "").replace("레인저 ", "").strip()
        if len(build_short) > 16:
            build_short = build_short[:16]
        return f"가이드 ON · Lv.{self.current_level} · {zone_short} · {build_short}"

    def _is_poe2_active_foreground(self) -> bool:
        """POE2 창(또는 패시브 원클릭 검색 바·정렬 모드 캔버스)이 현재 포그라운드인지 판별합니다."""
        info = self._last_poe_rect
        if info is None or info.is_minimized:
            return False
        allowed: List[int] = []
        if self.passive_canvas.quick_bar.isVisible():
            allowed.append(int(self.passive_canvas.quick_bar.winId()))
        if self.toast_banner.isVisible():
            allowed.append(int(self.toast_banner.winId()))
        if hasattr(self, "price_check_window") and self.price_check_window.isVisible():
            allowed.append(int(self.price_check_window.winId()))
        if self.tutorial_banner.isVisible():
            allowed.append(int(self.tutorial_banner.winId()))
        if self.passive_canvas.calibration_mode and self.passive_canvas.isVisible():
            allowed.append(int(self.passive_canvas.winId()))
        return is_window_foreground(info.hwnd, allowed_hwnds=allowed)

    def _hide_all_ingame_overlays(self, keep_manual_preview: bool = False) -> None:
        """POE2가 비활성(Unity/브라우저 등 다른 앱 포그라운드)일 때 모든 인게임 오버레이를 즉시 숨깁니다."""
        if self.status_pill.isVisible():
            self.status_pill.hide()
        self._gem_cutting_hit_streak = 0
        self._gem_cutting_miss_streak = 0
        if self.gem_cutting_overlay.isVisible():
            self.gem_cutting_overlay.hide()
        self._skill_links_hit_streak = 0
        self._skill_links_miss_streak = 0
        self._skills_hotkey_open = False
        if self.skill_links_overlay.isVisible():
            self.skill_links_overlay.hide()
        if self.ai_direction_overlay.isVisible():
            self.ai_direction_overlay.hide()
        self.npc_dialog_watcher.reset()
        if self.toast_banner.isVisible():
            self.toast_banner.hide()
        if hasattr(self, "hover_eval_popup") and self.hover_eval_popup.isVisible():
            self.hover_eval_popup.hide()
        if hasattr(self, "price_check_window") and self.price_check_window.isVisible():
            self.price_check_window.hide()
        if not keep_manual_preview and self.tutorial_banner.isVisible():
            self.tutorial_banner.hide()
        if self.passive_canvas.isVisible() and not self.passive_canvas.calibration_mode:
            self._passive_auto_opened = False
            self._passive_manual_open = False
            self.passive_canvas.close_overlay()

    def _poll_ui_headers(self) -> None:
        """300ms 주기로 POE2 13종 상단 배너 템플릿을 고속 감시해 모든 가이드 오버레이와 미니맵 일시정지를 자동 동기화합니다."""
        self._poll_gem_cutting_panel()

    def _poll_gem_cutting_panel(self) -> None:
        """300ms 주기로 POE2 13종 상단 배너(젬 가공·스킬·패시브·인벤·세계 등)를 물리 캡처 감지해 오버레이를 동기화합니다."""
        info = self._last_poe_rect
        # 보관함 자동 스캔은 POE2 창이 최소화만 아니면(다른 모니터에서 가이드 앱을 보고 있어도) 즉시 동작
        if (
            self.guide_active
            and info is not None
            and not info.is_minimized
            and not self._is_poe2_active_foreground()
        ):
            crect_bg = get_client_rect_physical(int(info.hwnd)) or (info.left, info.top, info.right, info.bottom)
            cw_bg, ch_bg = crect_bg[2] - crect_bg[0], crect_bg[3] - crect_bg[1]
            if cw_bg >= 300 and ch_bg >= 250:
                bgr_bg = capture_rect_physical_bgr(crect_bg[0], crect_bg[1], cw_bg, ch_bg, max_width=0)
                if bgr_bg is not None:
                    self._maybe_trigger_currency_stash_scan(bgr_bg)

        if (
            not self.guide_active
            or info is None
            or info.is_minimized
            or not self._is_poe2_active_foreground()
        ):
            self._ui_pause_minimap = False
            self._gem_cutting_hit_streak = 0
            self._gem_cutting_miss_streak = 0
            if self.gem_cutting_overlay.isVisible():
                self.gem_cutting_overlay.hide()
            self._skill_links_hit_streak = 0
            self._skill_links_miss_streak = 0
            if self.skill_links_overlay.isVisible():
                self.skill_links_overlay.hide()
            if self.ai_direction_overlay.isVisible():
                self.ai_direction_overlay.hide()
            if self.map_sync_banner.isVisible():
                self.map_sync_banner.hide()
            return

        crect = get_client_rect_physical(int(info.hwnd)) or (info.left, info.top, info.right, info.bottom)
        cw = crect[2] - crect[0]
        ch = crect[3] - crect[1]
        if cw < 300 or ch < 250:
            return

        bgr = capture_rect_physical_bgr(crect[0], crect[1], cw, ch, max_width=0)
        if bgr is None:
            return

        # 0) 화폐 보관함 열림 전이 감지 -> 보유 커런시(전체 화폐) 자동 1회 스캔
        self._maybe_trigger_currency_stash_scan(bgr)

        # 1) 13종 상단 금색 배너 템플릿 고속 감시
        has_tpl = has_ui_header_templates()
        hdr = detect_ui_headers(bgr)
        self._last_ui_headers = hdr
        self._ui_pause_minimap = bool(hdr.pause_minimap)

        # v1.0.68: 게임 화면 위 패시브/스킬/젬가공 투명 오버레이가 꺼져 있으면(기본 OFF)
        # 미니맵 오염 방지(pause_minimap)와 AI 방향 화살표만 유지하고 게임 위 UI 오버레이는 절대 띄우지 않습니다.
        allow_ingame_ui = bool(self.show_ingame_ui_overlays or self.show_passive_overlay)
        if not allow_ingame_ui:
            self._gem_cutting_hit_streak = 0
            self._gem_cutting_miss_streak = 0
            if self.gem_cutting_overlay.isVisible():
                self.gem_cutting_overlay.hide()
            self._skill_links_hit_streak = 0
            self._skill_links_miss_streak = 0
            if self.skill_links_overlay.isVisible():
                self.skill_links_overlay.hide()
            if self._passive_auto_opened and self.passive_canvas.isVisible():
                self._passive_auto_opened = False
                self.passive_canvas.close_overlay()
            if self._ui_pause_minimap:
                if self.ai_direction_overlay.isVisible():
                    self.ai_direction_overlay.hide()
                return
        else:
            # 2) 패시브 스킬 창 감지 (템플릿 로드 시 오직 'passive' 배너로만 판정 -> 세계(U) 등 레거시 색상 오탐 0% 차단)
            passive_open = (
                ("passive" in hdr.visible_panels)
                if has_tpl
                else (("passive" in hdr.visible_panels) or is_passive_tree_bgr(bgr))
            )
            if passive_open:
                self._ui_pause_minimap = True
                self._gem_cutting_hit_streak = 0
                self._gem_cutting_miss_streak = 0
                if self.gem_cutting_overlay.isVisible():
                    self.gem_cutting_overlay.hide()
                self._skill_links_hit_streak = 0
                self._skill_links_miss_streak = 0
                if self.skill_links_overlay.isVisible():
                    self.skill_links_overlay.hide()
                if self.ai_direction_overlay.isVisible():
                    self.ai_direction_overlay.hide()
                if (
                    "passive" in hdr.visible_panels
                    and allow_ingame_ui
                    and not self.passive_canvas.isVisible()
                ):
                    self._passive_auto_opened = True
                    self._passive_manual_open = False
                    self._refresh_passive_panel()
                    self.passive_canvas.open_overlay(info, calibrate=False)
                return

            # 패시브 창이 닫힌 경우 자동 열렸던 패시브 오버레이 자동 숨김
            if self.passive_canvas.isVisible():
                if self._passive_auto_opened and not self._passive_manual_open:
                    self._passive_auto_opened = False
                    self.passive_canvas.close_overlay()
                else:
                    self._gem_cutting_hit_streak = 0
                    self._gem_cutting_miss_streak = 0
                    if self.gem_cutting_overlay.isVisible():
                        self.gem_cutting_overlay.hide()
                    self._skill_links_hit_streak = 0
                    self._skill_links_miss_streak = 0
                    if self.skill_links_overlay.isVisible():
                        self.skill_links_overlay.hide()
                    if self.ai_direction_overlay.isVisible():
                        self.ai_direction_overlay.hide()
                    return

            bh, bw = bgr.shape[:2]
            sx = float(cw) / float(bw) if bw > 0 else 1.0
            sy = float(ch) / float(bh) if bh > 0 else 1.0

            # 3) 젬 가공 창 감지 (템플릿 로드 시 오직 'gem_cutting' 배너로만 활성화; 조기 return 없이 스킬 창과 독립 동기화)
            header_gem_open = "gem_cutting" in hdr.visible_panels
            panel = detect_gem_cutting_panel(bgr) if (header_gem_open or not has_tpl) else None
            gem_active = header_gem_open if has_tpl else (panel is not None)
            if gem_active:
                self._gem_cutting_hit_streak = (
                    max(2, self._gem_cutting_hit_streak + 1) if header_gem_open else (self._gem_cutting_hit_streak + 1)
                )
                self._gem_cutting_miss_streak = 0
                if self._gem_cutting_hit_streak >= 2:
                    if panel is not None:
                        px, py, pw, ph = panel
                        phys_x = int(round(crect[0] + px * sx))
                        phys_y = int(round(crect[1] + py * sy))
                        phys_w = int(round(pw * sx))
                        phys_h = int(round(ph * sy))
                    else:
                        phys_x = int(round(crect[0] + cw * 0.25))
                        phys_y = int(round(crect[1] + ch * 0.12))
                        phys_w = int(round(cw * 0.50))
                        phys_h = int(round(ch * 0.78))
                    mode = (
                        hdr.gem_cutting_mode
                        if (header_gem_open and hdr.gem_cutting_mode)
                        else (detect_gem_cutting_mode(bgr, panel) if panel is not None else "skill")
                    )
                    self.gem_cutting_overlay.set_level(self.current_level)
                    self.gem_cutting_overlay.set_mode(mode)
                    if not self.gem_cutting_overlay.isVisible():
                        self.gem_cutting_overlay.show()
                    self.gem_cutting_overlay.sync_to_panel_rect(phys_x, phys_y, phys_w, phys_h, bounds_rect=crect)
                    self.gem_cutting_overlay.update()
                    if self.ai_direction_overlay.isVisible():
                        self.ai_direction_overlay.hide()
            else:
                self._gem_cutting_hit_streak = 0
                self._gem_cutting_miss_streak += 1
                if self._gem_cutting_miss_streak >= 2 and self.gem_cutting_overlay.isVisible():
                    self.gem_cutting_overlay.hide()

            # 4) 스킬 창(G) 감지 (젬 가공과 독립적으로 항상 도달하여 SkillLinksOverlay 정상 동기화)
            header_skills_open = "skills" in hdr.visible_panels
            skills_panel = detect_skills_panel(bgr) if (not gem_active) else None
            if (not gem_active) and (header_skills_open or skills_panel is not None):
                self._skill_links_hit_streak = (
                    max(2, self._skill_links_hit_streak + 1) if header_skills_open else (self._skill_links_hit_streak + 1)
                )
                self._skill_links_miss_streak = 0
                if self._skill_links_hit_streak >= 2:
                    if skills_panel is not None:
                        spx, spy, spw, sph = skills_panel
                        phys_x = int(round(crect[0] + spx * sx))
                        phys_y = int(round(crect[1] + spy * sy))
                        phys_w = int(round(spw * sx))
                        phys_h = int(round(sph * sy))
                    else:
                        phys_x = int(crect[0])
                        phys_y = int(crect[1])
                        phys_w = int(round(cw * 0.38))
                        phys_h = int(ch)
                    self.skill_links_overlay.set_level(self.current_level)
                    if not self.skill_links_overlay.isVisible():
                        self.skill_links_overlay.show()
                    self.skill_links_overlay.sync_to_skills_panel(phys_x, phys_y, phys_w, phys_h, client_rect=crect)
                    self.skill_links_overlay.update()
                    if self.ai_direction_overlay.isVisible():
                        self.ai_direction_overlay.hide()
            else:
                self._skill_links_hit_streak = 0
                self._skill_links_miss_streak += 1
                if (gem_active or self._skill_links_miss_streak >= 2) and self.skill_links_overlay.isVisible():
                    self.skill_links_overlay.hide()

            # 5) pause_minimap UI(인벤·세계·순간이동·설정·소셜·도전과제 등) 열림 시 미니맵 일시정지 & 화살표 자동 숨김
            if self._ui_pause_minimap:
                if self.ai_direction_overlay.isVisible():
                    self.ai_direction_overlay.hide()
                if self.map_sync_banner.isVisible():
                    self.map_sync_banner.hide()
                return

        # 추가 캡처 비용 0: 사냥터(마을 제외) + 패시브·젬·스킬·메뉴 창 모두 닫힘 시 2D SLAM 누적 전체 지도 갱신
        if (
            not self.gem_cutting_overlay.isVisible()
            and not self.skill_links_overlay.isVisible()
            and not is_town_zone(self.current_zone_name)
        ):
            self.minimap_stitcher.update(bgr, self.current_zone_name)
            self._sync_live_target_arrow()
        self._sync_map_recalibration_banner()

        # 추가 캡처 비용 0: 패시브·젬 가공·스킬 창이 모두 닫혀 있을 때 동일 프레임으로 NPC 대화 팝업 감지
        if (
            self.dubbing_enabled
            and not self.gem_cutting_overlay.isVisible()
            and not self.skill_links_overlay.isVisible()
        ):
            self.npc_dialog_watcher.process_frame(
                bgr,
                "",
                on_dialogue_ready=self.dubbing_engine.speak_dialogue,
            )

    def _sync_map_recalibration_banner(self) -> None:
        """매핑 기준점 상실 시 POE2 화면 상단 중앙에 [Tab] 안내 배너를 표시하고, 재동기화 완료 시 1.5초간 초록 완료 배너를 표시합니다."""
        info = self._last_poe_rect
        can_show = (
            self.guide_active
            and self.show_map_sync_banner
            and info is not None
            and not info.is_minimized
            and self._is_poe2_active_foreground()
            and not self._ui_pause_minimap
            and not self.passive_canvas.isVisible()
            and not self.gem_cutting_overlay.isVisible()
            and not self.skill_links_overlay.isVisible()
            and not is_town_zone(self.current_zone_name)
        )
        if not can_show:
            if self.map_sync_banner.isVisible():
                self.map_sync_banner.hide()
            return

        if getattr(self.minimap_stitcher, "needs_tab_recalibration", False):
            self.map_sync_banner.show_need_tab(info)
            return

        synced_ts = float(getattr(self.minimap_stitcher, "last_tab_recalibrated_ts", 0.0) or 0.0)
        if synced_ts > 0.0 and (time.monotonic() - synced_ts) <= 1.5:
            self.map_sync_banner.show_synced(info)
            return

        if self.map_sync_banner.isVisible():
            self.map_sync_banner.hide()

    def _sync_status_pill(self) -> None:
        if (
            self.guide_active
            and self.show_status_pill
            and self._is_poe2_active_foreground()
            and self._last_poe_rect is not None
        ):
            self.status_pill.update_status(self._build_status_pill_text(), self._last_poe_rect)
        else:
            if self.status_pill.isVisible():
                self.status_pill.hide()

    def preview_zone_tutorial(self) -> None:
        self._last_poe_rect = find_poe2_window(exclude_hwnd=int(self.winId()))
        self._manual_preview_until = time.monotonic() + 7.5
        self._show_zone_tutorial_banner(self.current_zone_name, self.current_zone_data)

    def _is_zone_completed(self, raw_name: str, zone_data: Optional[Dict[str, Any]] = None) -> bool:
        completed = set(str(z).strip() for z in (self.user_state.get("completed_zones") or []) if z)
        if raw_name and raw_name.strip() in completed:
            return True
        if zone_data:
            zko = str(zone_data.get("name_ko") or "").strip()
            if zko and zko in completed:
                return True
        return False

    def _on_raw_log_line(self, line: str) -> None:
        """로그 원문 수신 시 더빙 엔진에 전달하고, NPC/보스 대사 감지 시 퀘스트 추적창을 즉시 리셋합니다."""
        if self.dubbing_engine.on_log_line(line):
            self.quest_tracker_watcher.reset()

    def _on_quest_progress(self, event_text: str) -> None:
        """퀘스트 완료·보스 처치·영구 보상 로그 감지 시 현재 구역을 완료 기록하고 상단 배너를 즉시 갱신합니다."""
        self._invalidate_town_goal("퀘스트 상태 변경 — 재확인 대기", bump_scene=True, reset_watcher=True)
        zone_ko = (
            str(self.current_zone_data.get("name_ko", self.current_zone_name))
            if self.current_zone_data
            else (self.current_zone_name or "현재 구역")
        )
        next_zone = (
            str(self.current_zone_data.get("next_zone_ko", "다음 메인 지역"))
            if self.current_zone_data
            else "지도(U)에서 다음 지역 확인"
        )
        completed: List[str] = list(self.user_state.get("completed_zones") or [])
        for name in (self.current_zone_name, zone_ko):
            clean = (name or "").strip()
            if clean and clean not in completed:
                completed.append(clean)
        self.user_state["completed_zones"] = completed
        save_user_state(self.user_state)

        if self.guide_active and self.show_zone_tutorial:
            self.tutorial_banner.show_custom_banner(
                title=f"✅ [{zone_ko}] 퀘스트·보스 완료!",
                body=f"→ 다음 이동: {next_zone}  ({event_text})",
                poe_rect=self._last_poe_rect,
                duration_ms=0,
            )

    def _show_zone_tutorial_banner(self, raw_name: str, zone_data: Optional[Dict[str, Any]]) -> None:
        if zone_data:
            act = zone_data.get("act", "?")
            name_ko = zone_data.get("name_ko", raw_name)
            todos = zone_data.get("todo", [])
            first_todo = todos[0] if todos else "메인 퀘스트를 따라 다음 지역으로 이동하세요."
            next_zone = zone_data.get("next_zone_ko", "다음 메인 지역")
        else:
            act = "?"
            name_ko = raw_name
            first_todo = "퀘스트 마커와 보스 처치 후 다음 지역으로 이동하세요."
            next_zone = "지도(U)에서 다음 지역 확인"
        if self._is_zone_completed(raw_name, zone_data):
            first_todo = f"✓ 이미 완료한 구역 · 다음 이동: {next_zone}"
        elif self._active_quests:
            q0 = self._active_quests[0]
            qt = q0.get("title", "")
            qo = q0.get("objective", "")
            first_todo = f"📌 {qt} · {qo}" if (qt and qo) else f"📌 {qo or qt}"
        self.tutorial_banner.show_zone_entry(
            act=act,
            zone_name_ko=name_ko,
            first_todo=first_todo,
            next_zone_ko=next_zone,
            poe_rect=self._last_poe_rect,
            duration_ms=7000,
        )
        # 구역 입장 직후 0.9초 뒤 우측 실제 퀘스트 추적창을 즉시 읽어 상단 배너를 동기화합니다.
        QtCore.QTimer.singleShot(900, self._poll_quest_tracker)

    def _show_level_tutorial_banner(self, level: int) -> None:
        # 레벨업 안내는 사용자가 [× 닫기] 버튼을 누를 때까지 닫히지 않도록 수동 닫기 전용(duration_ms=0)!
        self.tutorial_banner.show_level_up(
            level=level,
            tip_text=self.store.get_level_build_tip(level),
            poe_rect=self._last_poe_rect,
            duration_ms=0,
            manual_close_only=True,
        )

    def _on_dubbing_config_changed(self) -> None:
        self.dubbing_enabled = self.chk_dubbing.isChecked()
        self.user_state["dubbing_enabled"] = self.dubbing_enabled
        save_user_state(self.user_state)
        self.dubbing_engine.set_config(self.dubbing_enabled, "")
        self._refresh_dubbing_status()

    def _on_ai_nav_config_changed(self) -> None:
        self.ai_nav_enabled = self.chk_ai_nav.isChecked()
        self.ai_nav_interval_sec = clamp_interval_sec(self.spin_ai_nav_interval.value())
        if hasattr(self, "spin_ai_nav_min_conf"):
            self.ai_nav_min_confidence_pct = clamp_min_confidence_pct(self.spin_ai_nav_min_conf.value())
        if hasattr(self, "spin_ai_nav_arrival_delay"):
            self.ai_nav_arrival_delay_sec = clamp_arrival_recall_sec(self.spin_ai_nav_arrival_delay.value())
        self.user_state["ai_nav_enabled"] = self.ai_nav_enabled
        self.user_state["ai_nav_interval_sec"] = self.ai_nav_interval_sec
        self.user_state["ai_nav_min_confidence_pct"] = self.ai_nav_min_confidence_pct
        self.user_state["ai_nav_arrival_delay_sec"] = self.ai_nav_arrival_delay_sec
        self.user_state["ai_nav_provider"] = self.ai_nav_provider
        save_user_state(self.user_state)

        self.ai_direction_engine.set_config(
            self.ai_nav_enabled,
            self.ai_nav_interval_sec,
            min_confidence_pct=self.ai_nav_min_confidence_pct,
            provider_mode=self.ai_nav_provider,
            arrival_recall_sec=self.ai_nav_arrival_delay_sec,
        )
        self.ai_direction_overlay.set_min_confidence_pct(self.ai_nav_min_confidence_pct)
        if self.minimap_stitcher._target_conf * 100.0 + 1e-9 < float(self.ai_nav_min_confidence_pct):
            self.minimap_stitcher.set_predicted_direction("NONE", 0.0)
            self._refresh_stitched_map_preview()
            if self.ai_direction_overlay.isVisible():
                self.ai_direction_overlay.hide()
        if hasattr(self, "ai_nav_timer"):
            self.ai_nav_timer.setInterval(self.ai_nav_interval_sec * 1000)
        if not self.ai_nav_enabled and self.ai_direction_overlay.isVisible():
            self.ai_direction_overlay.hide()
        elif self._last_ai_dir_result is not None:
            self._apply_ai_direction_display(self._last_ai_dir_result)

    def _on_ai_direction_status_changed(self, message: str) -> None:
        if not hasattr(self, "lbl_ai_nav_status"):
            return
        self.lbl_ai_nav_status.setText(message)
        if message.startswith("⚠"):
            self.lbl_ai_nav_status.setStyleSheet("color: #F59E0B; font-size: 11px; font-weight: bold;")
        elif message.startswith("🧭"):
            self.lbl_ai_nav_status.setStyleSheet("color: #38BDF8; font-size: 11px; font-weight: bold;")
        else:
            self.lbl_ai_nav_status.setStyleSheet("color: #94A3B8; font-size: 11px;")

    def _apply_ai_direction_display(self, result: DirectionResult) -> None:
        """사용자 설정 최소 확률(%) 기준에 따라 인게임 화살표·지도 TARGET·대시보드 상태를 즉시 반영합니다."""
        min_pct = self.ai_nav_min_confidence_pct
        self.ai_direction_overlay.set_min_confidence_pct(min_pct)
        if not should_display_direction(result, min_pct):
            self.minimap_stitcher.set_predicted_direction("NONE", 0.0)
            self._refresh_stitched_map_preview()
            if self.ai_direction_overlay.isVisible():
                self.ai_direction_overlay.hide()
            if result.direction != "NONE":
                ko = DIRECTION_KO_LABELS.get(result.direction, result.direction)
                conf_pct = int(round(result.confidence * 100.0))
                eng_name = get_ai_nav_provider_display_name(getattr(result, "provider", "") or self.ai_nav_provider)
                self._on_ai_direction_status_changed(
                    f"🧭 {eng_name} 결과: {ko} ({conf_pct}%) — 설정 기준({min_pct}%) 미만으로 숨김"
                )
            return

        # 기준 충족: 누적 지도 위 예측 목적지 마커(◎) 갱신
        self.minimap_stitcher.set_predicted_direction(result.direction, result.confidence)
        self._refresh_stitched_map_preview()
        ko = DIRECTION_KO_LABELS.get(result.direction, result.direction)
        conf_pct = int(round(result.confidence * 100.0))
        eng_name = get_ai_nav_provider_display_name(getattr(result, "provider", "") or self.ai_nav_provider)
        reason_part = f" · {result.reason}" if result.reason else ""
        self._on_ai_direction_status_changed(f"🧭 {eng_name} 결과: {ko} ({conf_pct}%){reason_part}")

        info = self._last_poe_rect
        if (
            not self.guide_active
            or info is None
            or info.is_minimized
            or not self._is_poe2_active_foreground()
            or self.passive_canvas.isVisible()
            or self.gem_cutting_overlay.isVisible()
            or self.skill_links_overlay.isVisible()
            or is_town_zone(self.current_zone_name)
        ):
            if self.ai_direction_overlay.isVisible():
                self.ai_direction_overlay.hide()
            if self.map_sync_banner.isVisible():
                self.map_sync_banner.hide()
            return

        crect = get_client_rect_physical(int(info.hwnd)) or (info.left, info.top, info.right, info.bottom)
        if not self.ai_direction_overlay.isVisible():
            self.ai_direction_overlay.show()
        self.ai_direction_overlay.sync_to_poe_client_rect(*crect)
        self.ai_direction_overlay.set_result(result)
        self._sync_live_target_arrow()

    def _on_ai_direction_result(self, result: Any) -> None:
        if not isinstance(result, DirectionResult):
            return
        self._last_ai_dir_result = result
        self._apply_ai_direction_display(result)

    def _sync_live_target_arrow(self, allow_arrival_poll: bool = True) -> None:
        """추가 API 비용 없이 현재 캐릭터 이동에 맞춰 예상 목적지(◎ TARGET) 방향으로 화살표를 실시간 회전합니다."""
        if self.minimap_stitcher._target_conf * 100.0 + 1e-9 < float(self.ai_nav_min_confidence_pct):
            if self.ai_direction_overlay.isVisible():
                self.ai_direction_overlay.hide()
            return
        # 목적지(◎ TARGET) 근처 도달 시 기존 화살표 즉시 자동 숨김 + 최소 딜레이 경과 후 자동 재탐색
        if self.minimap_stitcher.is_near_target(70.0):
            if self.ai_direction_overlay.isVisible():
                self.ai_direction_overlay.hide()
                self._on_ai_direction_status_changed("✅ 목적지 근처 도달 — 다음 방향 재탐색 대기")
            if allow_arrival_poll and self.ai_nav_enabled:
                self._poll_ai_direction(force=False)
            return
        if not self.ai_direction_overlay.isVisible():
            return
        bearing = self.minimap_stitcher.get_live_target_bearing()
        if bearing is None:
            return
        angle_deg, dir8, _dist = bearing
        self.ai_direction_overlay.set_live_angle(angle_deg, dir8, self.minimap_stitcher._target_conf)

    def _poll_ai_direction(self, force: bool = False) -> None:
        if getattr(getattr(self,"play_chat",None),"session",None) and self.play_chat.session.is_alive():
            return
        info = self._last_poe_rect
        if (
            (not force and not self.ai_nav_enabled)
            or not self.guide_active
            or info is None
            or info.is_minimized
            or (not force and not self._is_poe2_active_foreground())
            or self.passive_canvas.isVisible()
            or self.gem_cutting_overlay.isVisible()
            or self.skill_links_overlay.isVisible()
            or (not force and self._ui_pause_minimap)
            or (not force and is_town_zone(self.current_zone_name))
        ):
            if self.ai_direction_overlay.isVisible():
                self.ai_direction_overlay.hide()
            if self.map_sync_banner.isVisible():
                self.map_sync_banner.hide()
            return

        crect = get_client_rect_physical(int(info.hwnd)) or (info.left, info.top, info.right, info.bottom)
        cw = crect[2] - crect[0]
        ch = crect[3] - crect[1]
        if cw < 300 or ch < 250:
            return
        bgr = capture_rect_physical_bgr(crect[0], crect[1], cw, ch, max_width=0)
        if bgr is not None:
            if is_passive_tree_bgr(bgr):
                return
            if not is_town_zone(self.current_zone_name):
                self.minimap_stitcher.update(bgr, self.current_zone_name)
                self._sync_live_target_arrow(allow_arrival_poll=False)
            # Jev 입력용에는 show_target=False, show_start_marker=True로 호출해 이전 예측 오염을 막고 시작 입구(START)를 구분
            stitched = self.minimap_stitcher.render_stitched_map_bgr(512, show_target=False, show_start_marker=True)
            advice = self._compute_zone_route_advice()
            self._refresh_ai_nav_target(advice=advice)
            path_info = self.minimap_stitcher.analyze_open_directions()
            exploration_ctx = self.minimap_stitcher.get_exploration_context_text()
            near_target = self.minimap_stitcher.is_near_target(70.0)
            if near_target and self.ai_direction_overlay.isVisible():
                self.ai_direction_overlay.hide()
                self._on_ai_direction_status_changed("✅ 목적지 근처 도달 — 다음 방향 재탐색 대기")
            self.ai_direction_engine.request_judge(
                bgr,
                self.current_zone_name,
                force=force,
                active_quest=format_active_quest_summary(self._get_prioritized_quests()),
                stitched_map_bgr=stitched,
                goal_type=advice.goal_type,
                goal_target=advice.goal_target,
                discovered_portals=self.minimap_stitcher.get_portal_directions_summary(),
                layout_hint=advice.layout_hint,
                open_directions=path_info["open_directions"],
                blocked_directions=path_info["blocked_directions"],
                exploration_context=exploration_ctx,
                near_target=near_target,
            )

    def _get_prioritized_quests(self) -> List[Any]:
        """사용자가 목록에서 선택한 퀘스트를 최우선(단독/맨 앞)으로 정렬한 활성 퀘스트 목록을 반환합니다."""
        if not self._active_quests:
            return []
        ranked = rank_quests_for_current_zone(
            self.current_zone_name,
            self._active_quests,
            self.store.get_zones(),
        )
        self._ranked_quests = ranked
        if not ranked:
            return list(self._active_quests)
        if self._selected_quest_key:
            for entry in ranked:
                if entry["key"] == self._selected_quest_key:
                    return [entry["_raw"]]
        return [entry["_raw"] for entry in ranked]

    def _refresh_ai_quest_list(self) -> None:
        """대시보드 퀘스트 우선순위 목록(list_ai_quests)을 현재 구역 기준으로 갱신합니다."""
        ranked = rank_quests_for_current_zone(
            self.current_zone_name,
            self._active_quests,
            self.store.get_zones(),
        )
        self._ranked_quests = ranked
        if not hasattr(self, "list_ai_quests"):
            return
        self.list_ai_quests.blockSignals(True)
        try:
            self.list_ai_quests.clear()
            selected_row = -1
            for idx, entry in enumerate(ranked):
                it = QtWidgets.QListWidgetItem(entry["display_text"])
                it.setData(QtCore.Qt.ItemDataRole.UserRole, entry["key"])
                self.list_ai_quests.addItem(it)
                if self._selected_quest_key and entry["key"] == self._selected_quest_key:
                    selected_row = idx
            if ranked:
                if selected_row < 0:
                    selected_row = 0
                    self._selected_quest_key = ranked[0]["key"]
                self.list_ai_quests.setCurrentRow(selected_row)
            else:
                self._selected_quest_key = ""
        finally:
            self.list_ai_quests.blockSignals(False)
        self._refresh_ai_nav_target()

    def _on_ai_quest_selected(self, item: QtWidgets.QListWidgetItem) -> None:
        if item is None:
            return
        self._selected_quest_key = str(item.data(QtCore.Qt.ItemDataRole.UserRole) or "")
        self._refresh_ai_nav_target()

    def _compute_zone_route_advice(self) -> Any:
        return analyze_zone_route(
            self.current_zone_name,
            self._get_prioritized_quests(),
            self.store.get_zones(),
            prev_zone=self._prev_zone_name,
        )

    def _show_wrong_zone_warning_banner(self, advice: Any) -> None:
        if hasattr(self, "lbl_next_zone_pill") and advice.next_exit_zone:
            self.lbl_next_zone_pill.setText(f"⚠️ 되돌아가기: {advice.next_exit_zone} 입구")
        if not self.show_zone_tutorial:
            return
        title = advice.banner_title or f"⚠️ [{self.current_zone_name}] 퀘스트 무관 구역!"
        body = advice.banner_detail or f"'{advice.next_exit_zone}' 입구로 되돌아가세요."
        self.tutorial_banner._show_styled(
            title=title,
            body=body,
            bg="rgba(48, 22, 10, 244)",
            border="#F97316",
            title_color="#FDBA74",
            poe_rect=self._last_poe_rect,
            duration_ms=0,
            manual_close_only=True,
        )

    def _current_jev_search_target_text(self, advice: Optional[Any] = None) -> str:
        last_res = getattr(self, "_last_ai_dir_result", None)
        resolved = (getattr(last_res, "resolved_target", "") or "").strip() if last_res is not None else ""
        if resolved:
            return f"🎯 찾는 대상: {resolved}"
        if not hasattr(self, "ai_direction_engine"):
            return "🎯 찾는 대상: 현재 구역 퀘스트·출구 탐색 중"
        adv = advice if advice is not None else self._compute_zone_route_advice()
        quest_hint = format_active_quest_summary(self._get_prioritized_quests())
        return self.ai_direction_engine.get_search_target_text(
            goal_type=getattr(adv, "goal_type", ""),
            goal_target=getattr(adv, "goal_target", ""),
            quest_hint=quest_hint,
            zone_name=self.current_zone_name,
        )

    def _refresh_ai_nav_target(self, advice: Optional[Any] = None) -> None:
        text = self._current_jev_search_target_text(advice=advice)
        if hasattr(self, "lbl_ai_nav_target"):
            self.lbl_ai_nav_target.setText(text)
        if getattr(self, "_stitched_map_dialog", None) is not None and self._stitched_map_dialog.isVisible():
            self._stitched_map_dialog.lbl_target.setText(text)

    def _refresh_ai_nav_countdown(self) -> None:
        self._refresh_ai_nav_target()
        if not hasattr(self, "lbl_ai_nav_countdown") or not hasattr(self, "ai_direction_engine"):
            return
        text, rem = self.ai_direction_engine.get_next_call_status()
        self.lbl_ai_nav_countdown.setText(text)
        if rem is None:
            self.lbl_ai_nav_countdown.setStyleSheet("color: #94A3B8; font-size: 11px;")
        elif "분석 중" in text:
            self.lbl_ai_nav_countdown.setStyleSheet("color: #FACC15; font-size: 11px; font-weight: bold;")
        else:
            self.lbl_ai_nav_countdown.setStyleSheet("color: #38BDF8; font-size: 11px; font-weight: bold;")

    def _refresh_stitched_map_preview(self) -> None:
        """대시보드 240x240 누적 전체 지도 미리보기와 상태 요약을 갱신합니다."""
        self._refresh_ai_nav_countdown()
        if not hasattr(self, "lbl_stitched_map_preview") or not hasattr(self, "lbl_stitched_map_stats"):
            return
        stats = self.minimap_stitcher.get_stats()
        tgt_txt = ""
        if stats["target_dir"] != "NONE" and stats["target_conf"] >= 0.10:
            ko = DIRECTION_KO_LABELS.get(stats["target_dir"], stats["target_dir"])
            tgt_txt = f" · 목표: {ko}({int(round(stats['target_conf'] * 100))}%)"
        path_info = self.minimap_stitcher.analyze_open_directions()
        open_txt = ""
        if path_info["open_directions"] or path_info["blocked_directions"]:
            op = "·".join(path_info["open_directions"][:3]) or "-"
            bl = "·".join(path_info["blocked_directions"][:3]) or "-"
            open_txt = f" · 열린:{op} / 막힘:{bl}"
        floor_txt = f" · {int(stats.get('subfloor_index', 0)) + 1}층" if int(stats.get("subfloor_count", 1)) > 1 else ""
        self.lbl_stitched_map_stats.setText(
            f"🗺️ {stats['zone_name']}{floor_txt} · {stats['mode_label']} · 벽 {stats['outline_pixels']:,}px{tgt_txt}{open_txt}"
        )
        bgr = self.minimap_stitcher.render_stitched_map_bgr(240, show_target=True)
        pm = _bgr_to_qpixmap(bgr)
        if pm is not None and not pm.isNull():
            self.lbl_stitched_map_preview.setPixmap(pm)
        else:
            self.lbl_stitched_map_preview.setPixmap(QtGui.QPixmap())
            self.lbl_stitched_map_preview.setText("지도 대기 중\n(사냥터 이동 시\n자동 이어붙이기)")

    def _on_reset_stitched_map(self) -> None:
        self.minimap_stitcher.reset(self.current_zone_name, clear_instance_cache=True)
        self._refresh_stitched_map_preview()

    def _open_stitched_map_viewer(self) -> None:
        if self._stitched_map_dialog is None:
            self._stitched_map_dialog = StitchedMapViewerDialog(
                self.minimap_stitcher,
                on_reset=self._on_reset_stitched_map,
                parent=self,
                get_search_target=self._current_jev_search_target_text,
            )
        self._stitched_map_dialog.refresh()
        self._stitched_map_dialog.show()
        self._stitched_map_dialog.raise_()
        self._stitched_map_dialog.activateWindow()

    def _town_goal_root(self) -> Optional[Path]:
        page = getattr(self, "learning_page", None)
        root = getattr(page, "root", None)
        return Path(root) if root is not None else None

    def _current_verified_log_path(self) -> Optional[Path]:
        raw = getattr(self.watcher, "log_path", None)
        return Path(raw) if raw else None

    def _is_town_goal_tracking_active(self) -> bool:
        if self.guide_active:
            return True
        page = getattr(self, "learning_page", None)
        if page is not None:
            is_play = bool(page.is_playing()) if callable(getattr(page, "is_playing", None)) else False
            is_rec = bool(page.is_recording()) if callable(getattr(page, "is_recording", None)) else False
            is_train = bool(page.is_training()) if callable(getattr(page, "is_training", None)) else False
            if is_play or (is_rec and not is_train):
                return True
        session = getattr(getattr(self, "play_chat", None), "session", None)
        return bool(session is not None and callable(getattr(session, "is_alive", None)) and session.is_alive())

    def _stat_log_file(self, log_path: Optional[Path]) -> Optional[Tuple[str, int, int]]:
        if log_path is None:
            return None
        try:
            st = os.lstat(log_path)
        except OSError:
            return None
        return (str(log_path), int(st.st_mtime_ns), int(st.st_size))

    def _format_town_goal_status_line(self) -> str:
        if isinstance(self._verified_town_goal, dict):
            target = str(self._verified_town_goal.get("target") or "").strip()
            quest_target = str(self._verified_town_goal.get("quest_target") or "").strip()
            if target:
                if quest_target and quest_target != target:
                    return f"검증된 다음 구역: {target} (퀘스트 목표: {quest_target})"
                return f"검증된 다음 구역: {target}"
        if self._town_goal_wait_reason:
            return f"이동 목표 대기: {self._town_goal_wait_reason}"
        return ""

    def _sync_town_goal_display(self) -> None:
        if not hasattr(self, "in_app_quest_guide") or not hasattr(self.in_app_quest_guide, "lbl_route_summary"):
            return
        base = self._quest_guide_base_summary
        line = self._format_town_goal_status_line()
        text = f"{base}\n{line}" if (base and line) else (line or base)
        self.in_app_quest_guide.lbl_route_summary.setText(text)

    def _invalidate_town_goal(
        self,
        reason: str = "",
        *,
        bump_scene: bool = False,
        reset_watcher: bool = False,
    ) -> None:
        if bump_scene:
            self._quest_scene_token += 1
        if reset_watcher:
            self.quest_tracker_watcher.reset()
        root = self._town_goal_root()
        had_goal = self._verified_town_goal is not None
        self._verified_town_goal = None
        self._last_verified_log_stat = None
        if reason:
            self._town_goal_wait_reason = reason
        if root is not None:
            learning_page = getattr(self, "learning_page", None)
            is_playing_fn = getattr(learning_page, "is_playing", None)
            if callable(is_playing_fn) and is_playing_fn():
                return
            should_clear = had_goal
            if not should_clear:
                try:
                    should_clear = (root / vision_town_goal.TOWN_GOAL_FILENAME).exists()
                except OSError:
                    should_clear = True
            if should_clear:
                vision_town_goal.publish_goal(root, None)
        self._sync_town_goal_display()

    def _handle_poe2_quest_inactive(self, reason: str) -> None:
        was_active = self._poe_was_active_for_quest
        self._poe_was_active_for_quest = False
        self._last_quest_hwnd = 0
        if was_active or self._verified_town_goal is not None:
            self._invalidate_town_goal(reason, bump_scene=True, reset_watcher=True)
        elif self._town_goal_wait_reason != reason:
            self._town_goal_wait_reason = reason
            self._sync_town_goal_display()

    def _town_goal_wait_reason_for_miss(
        self,
        quests: List[Dict[str, str]],
        log_path: Optional[Path],
        log_zone: Optional[str],
        zones: List[Dict[str, Any]],
    ) -> str:
        if self._zone_is_simulated:
            return "시뮬레이터 모드 (실제 로그 대기)"
        if log_path is None:
            return "실제 게임 로그 미연결"
        if not log_zone:
            return "게임 로그 구역 확인 대기"
        matched = match_zone(self.current_zone_name, zones)
        app_canon = str(matched.get("name_ko") or "").strip() if isinstance(matched, dict) else ""
        if not app_canon or app_canon != log_zone:
            return "앱 구역과 게임 로그 불일치"
        if not quests:
            return "퀘스트 목표 미감지"
        return "확정 가능한 다음 구역 없음"

    def _validate_existing_town_goal_freshness(self) -> None:
        goal = self._verified_town_goal
        if goal is None:
            return
        now = time.time()
        obs = float(goal.get("observed_at") or 0.0)
        if now < obs or (now - obs) > vision_town_goal.MAX_FRESHNESS_SECONDS:
            self._invalidate_town_goal("퀘스트 관측 만료", bump_scene=False, reset_watcher=True)
            return
        log_path = self._current_verified_log_path()
        if log_path is None:
            self._invalidate_town_goal("실제 게임 로그 미연결", bump_scene=True, reset_watcher=True)
            return
        cur_stat = self._stat_log_file(log_path)
        if cur_stat is None:
            self._invalidate_town_goal("게임 로그 구역 확인 대기", bump_scene=True, reset_watcher=True)
            return
        if cur_stat != self._last_verified_log_stat:
            zones = list(self.store.get_zones())
            log_zone = vision_town_goal.latest_zone(log_path, zones)
            self._last_verified_log_stat = cur_stat
            if not log_zone or log_zone != goal.get("zone"):
                reason = "앱 구역과 게임 로그 불일치" if log_zone else "게임 로그 구역 확인 대기"
                self._invalidate_town_goal(reason, bump_scene=True, reset_watcher=True)

    def _on_quest_observation_ready(
        self,
        scene_token: int,
        expected_hwnd: int,
        expected_zone: str,
        expected_log_path: str,
        quests_obj: object,
        observed_at: float,
        log_zone_obj: object,
    ) -> None:
        if scene_token != self._quest_scene_token:
            return
        if not self._is_town_goal_tracking_active():
            self._invalidate_town_goal("가이드 및 자동 진행 비활성", bump_scene=True, reset_watcher=True)
            return
        if self._zone_is_simulated:
            self._invalidate_town_goal("시뮬레이터 모드 (실제 로그 대기)", bump_scene=True, reset_watcher=True)
            return
        info = self._last_poe_rect
        if (
            info is None
            or info.is_minimized
            or int(info.hwnd) != int(expected_hwnd)
            or not self._is_poe2_active_foreground()
        ):
            self._invalidate_town_goal("POE2 창 비활성", bump_scene=True, reset_watcher=True)
            return
        if (
            self.passive_canvas.isVisible()
            or self.gem_cutting_overlay.isVisible()
            or self.skill_links_overlay.isVisible()
        ):
            self._invalidate_town_goal("오버레이 패널 열림", bump_scene=True, reset_watcher=True)
            return
        cur_zone = (self.current_zone_name or "").strip()
        if cur_zone != expected_zone:
            self._invalidate_town_goal("구역 이동 — 퀘스트 재확인 대기", bump_scene=True, reset_watcher=True)
            return
        cur_log_path = self._current_verified_log_path()
        cur_log_path_str = str(cur_log_path) if cur_log_path is not None else ""
        if cur_log_path_str != expected_log_path:
            self._invalidate_town_goal("게임 로그 변경 — 퀘스트 재확인 대기", bump_scene=True, reset_watcher=True)
            return

        quests = list(quests_obj) if isinstance(quests_obj, list) else []
        log_zone = log_zone_obj if isinstance(log_zone_obj, str) else ""
        zones = list(self.store.get_zones())
        goal = vision_town_goal.resolve_goal(
            cur_zone,
            quests,
            zones,
            log_zone=log_zone,
            observed_at=observed_at,
            now=time.time(),
        )
        root = self._town_goal_root()
        if goal is None:
            reason = self._town_goal_wait_reason_for_miss(quests, cur_log_path, log_zone or None, zones)
            self._invalidate_town_goal(reason, bump_scene=False, reset_watcher=False)
            return
        published = vision_town_goal.publish_goal(root, goal) if root is not None else None
        if published is None:
            self._invalidate_town_goal("목표 저장 실패", bump_scene=False, reset_watcher=False)
            return
        self._verified_town_goal = published
        self._town_goal_wait_reason = ""
        self._last_verified_log_stat = self._stat_log_file(cur_log_path)
        self._sync_town_goal_display()

    def _poll_quest_tracker(self) -> None:
        if not self._is_town_goal_tracking_active():
            self._invalidate_town_goal("가이드 및 자동 진행 비활성", bump_scene=True, reset_watcher=True)
            return
        info = self._last_poe_rect
        if (
            info is None
            or info.is_minimized
            or not self._is_poe2_active_foreground()
        ):
            self._poe_was_active_for_quest = False
            self._last_quest_hwnd = 0
            self._invalidate_town_goal("POE2 창 비활성", bump_scene=True, reset_watcher=True)
            return
        if (
            self.passive_canvas.isVisible()
            or self.gem_cutting_overlay.isVisible()
            or self.skill_links_overlay.isVisible()
        ):
            self._invalidate_town_goal("오버레이 패널 열림", bump_scene=True, reset_watcher=True)
            return

        cur_hwnd = int(info.hwnd)
        if self._last_quest_hwnd and self._last_quest_hwnd != cur_hwnd:
            self._invalidate_town_goal("POE2 창 변경", bump_scene=True, reset_watcher=True)
        self._poe_was_active_for_quest = True
        self._last_quest_hwnd = cur_hwnd

        if self._zone_is_simulated:
            self._invalidate_town_goal("시뮬레이터 모드 (실제 로그 대기)", bump_scene=False, reset_watcher=False)
            if not self.guide_active:
                return
        else:
            self._validate_existing_town_goal_freshness()

        crect = get_client_rect_physical(cur_hwnd) or (info.left, info.top, info.right, info.bottom)
        cw = crect[2] - crect[0]
        ch = crect[3] - crect[1]
        if cw < 300 or ch < 250:
            self._invalidate_town_goal("게임 창 크기 확인 불가", bump_scene=False, reset_watcher=False)
            return
        bgr = capture_rect_physical_bgr(crect[0], crect[1], cw, ch, max_width=1024)
        if bgr is None:
            return

        on_observed = None
        if not self._zone_is_simulated:
            scene_token = self._quest_scene_token
            expected_zone = (self.current_zone_name or "").strip()
            log_path = self._current_verified_log_path()
            expected_log_path = str(log_path) if log_path is not None else ""
            zones_snapshot = list(self.store.get_zones())

            def _emit_observed(quests: List[Dict[str, str]], observed_at: float) -> None:
                log_zone = (
                    vision_town_goal.latest_zone(log_path, zones_snapshot)
                    if log_path is not None
                    else None
                )
                self.quest_observation_ready.emit(
                    scene_token,
                    cur_hwnd,
                    expected_zone,
                    expected_log_path,
                    quests,
                    observed_at,
                    log_zone,
                )

            on_observed = _emit_observed

        self.quest_tracker_watcher.process_frame(
            bgr,
            "",
            self.active_quests_changed.emit,
            on_quests_observed=on_observed,
        )

    def _on_active_quests_changed(self, quests: List[Dict[str, str]]) -> None:
        """우측 게임 퀘스트 추적창에서 실제 퀘스트가 추출/변경되면 상단 배너와 할 일 목록을 즉시 갱신합니다."""
        if not quests:
            return
        self._active_quests = list(quests)
        self._refresh_ai_quest_list()
        if hasattr(self, "in_app_build_roadmap"):
            self.in_app_build_roadmap.update_state(
                active_quests=self._active_quests,
                visited_zones=list(self.user_state.get("visited_zones") or []),
                completed_quest_steps=list(self.user_state.get("completed_quest_steps") or []),
            )
        lines: List[str] = []
        for q in self._active_quests:
            qt = str(q.get("title") or "").strip()
            qo = str(q.get("objective") or "").strip()
            if qt and qo:
                lines.append(f"• [{qt}] {qo}")
            elif qo or qt:
                lines.append(f"• {qo or qt}")
        if lines and hasattr(self, "lbl_todo_list"):
            self.lbl_todo_list.setText("\n".join(lines))

        q0 = self._active_quests[0]
        t0 = str(q0.get("title") or "").strip()
        o0 = str(q0.get("objective") or "").strip()
        primary = f"📌 {t0} · {o0}" if (t0 and o0) else f"📌 {o0 or t0}"
        sub_quest = ""
        if len(self._active_quests) >= 2:
            q1 = self._active_quests[1]
            t1 = str(q1.get("title") or "").strip()
            o1 = str(q1.get("objective") or "").strip()
            sub_quest = f"{t1}: {o1}" if (t1 and o1) else (o1 or t1)

        advice = self._compute_zone_route_advice()
        self._refresh_ai_nav_target(advice=advice)
        self._refresh_quest_guide_view(advice=advice)
        if advice.is_wrong_zone:
            self._show_wrong_zone_warning_banner(advice)
            return

        act = self.current_zone_data.get("act", "?") if isinstance(self.current_zone_data, dict) else "?"
        name_ko = (
            self.current_zone_data.get("name_ko", self.current_zone_name)
            if isinstance(self.current_zone_data, dict)
            else self.current_zone_name
        )
        todo_text = primary
        if advice.status == "transit" and advice.next_exit_zone:
            todo_text = f"🧭 경유지 통과 중 → '{advice.next_exit_zone}' 입구로 이동 ({primary})"
        elif advice.status == "on_target" and advice.goal_target:
            todo_text = f"🎯 [{advice.goal_type}] {advice.goal_target} ({primary})"
        if advice.permanent_reward:
            todo_text = f"{todo_text}  |  🎁 영구 보상: {advice.permanent_reward}"

        next_zone = (
            (f"{advice.next_exit_zone} 입구" if advice.status == "transit" and advice.next_exit_zone else "")
            or sub_quest
            or (self.current_zone_data.get("next_zone_ko", "") if isinstance(self.current_zone_data, dict) else "")
            or "우측 퀘스트 추적"
        )
        if hasattr(self, "lbl_next_zone_pill") and o0:
            self.lbl_next_zone_pill.setText(f"현재 퀘스트: {o0}")
        if self.guide_active and self.show_zone_tutorial:
            self.tutorial_banner.show_zone_entry(
                act=act,
                zone_name_ko=name_ko or "현재 구역",
                first_todo=todo_text,
                next_zone_ko=next_zone,
                poe_rect=self._last_poe_rect,
                duration_ms=0,
            )

    def _on_ai_nav_judge_now(self) -> None:
        self._on_ai_nav_config_changed()
        info = self._last_poe_rect or find_poe2_window(exclude_hwnd=int(self.winId()))
        if info is None or info.is_minimized:
            self._on_ai_direction_status_changed("⚠ 실행 중인 POE2 창을 찾지 못했습니다.")
            return
        self._last_poe_rect = info
        self._poll_ai_direction(force=True)

    def _read_dubbing_status(self) -> Dict[str, Any]:
        getter = getattr(self.dubbing_engine, "dubbing_status", None)
        if callable(getter):
            try:
                raw = getter()
                if isinstance(raw, dict):
                    return raw
            except Exception:
                pass
        return {
            "provider": "idle",
            "reason": "",
            "cached": False,
            "cooldown_seconds": 0,
            "verified_free": False,
            "model": "",
        }

    def _refresh_dubbing_status(
        self,
        signal_message: str = "",
        override_note: str = "",
        force_warning: bool = False,
    ) -> None:
        if not hasattr(self, "lbl_dub_status"):
            return
        status = self._read_dubbing_status()
        text, level = format_dubbing_status(
            status,
            enabled=self.dubbing_enabled,
            signal_message=signal_message,
            override_note=override_note,
            force_warning=force_warning,
        )
        self.lbl_dub_status.setText(text)
        if level == "warning":
            self.lbl_dub_status.setStyleSheet("color: #F59E0B; font-size: 11px; font-weight: bold;")
        elif level == "active":
            self.lbl_dub_status.setStyleSheet("color: #38BDF8; font-size: 11px; font-weight: bold;")
        else:
            self.lbl_dub_status.setStyleSheet("color: #94A3B8; font-size: 11px;")

    def _on_dubbing_status_changed(self, message: str) -> None:
        self._refresh_dubbing_status(signal_message=message if isinstance(message, str) else "")

    def _on_dubbing_test_clicked(self) -> None:
        self._on_dubbing_config_changed()
        ok = self.dubbing_engine.test_speak("유배자여, 클리어펠 야영지에 온 것을 환영하오.")
        if ok:
            status = self._read_dubbing_status()
            raw_provider = status.get("provider")
            provider = raw_provider.strip().lower() if isinstance(raw_provider, str) else ""
            note = "" if provider == "windows" else "Windows 테스트 요청"
            self._refresh_dubbing_status(override_note=note)
        else:
            self._refresh_dubbing_status(override_note="Windows 테스트 실패", force_warning=True)

    # ── 로그 처리 ──────────────────────────────────────────────────
    def _set_log_pill(self, connected: bool, label: str) -> None:
        self.lbl_log_dot.setText(label)
        self.lbl_log_dot.setProperty("connected", "true" if connected else "false")
        self.lbl_log_dot.style().unpolish(self.lbl_log_dot)
        self.lbl_log_dot.style().polish(self.lbl_log_dot)

    def _auto_find_log(self) -> None:
        found = find_poe2_log_file(self.store.acts_zones.get("kakao_default_paths"))
        if found:
            self._attach_log_file(found, emit_tutorial=False)
        else:
            self._set_log_pill(False, "● 로그 미연결")
            self.lbl_log_path.setText("로그 파일: 자동 탐색 실패 (파일지정 또는 시뮬레이터 사용)")

    def _pick_log_file(self) -> None:
        path_str, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "카카오 POE2 로그 파일 선택 (KakaoClient.txt / LatestClient.txt)",
            "",
            "POE2 Log (*.txt);;All Files (*.*)",
        )
        if path_str:
            self._attach_log_file(Path(path_str), emit_tutorial=False)

    def _attach_log_file(self, path: Path, emit_tutorial: bool = False) -> None:
        self._invalidate_town_goal("게임 로그 변경 — 퀘스트 재확인 대기", bump_scene=True, reset_watcher=True)
        events = self.watcher.set_path(path)
        self.user_state["log_path"] = str(path)
        save_user_state(self.user_state)
        self._set_log_pill(True, "● 카카오 로그 연결됨")
        self.lbl_log_path.setText(f"로그 파일: {path}")
        if not any(ev.kind == "zone" for ev in events):
            self._zone_is_simulated = True
        self._process_log_events(events, emit_tutorial=emit_tutorial)

    def _poll_log(self) -> None:
        events = self.watcher.poll()
        if events:
            self._process_log_events(events, emit_tutorial=True)
            session=self.play_chat.session
            if session and session.is_alive() and not session.stop_event.is_set():
                session.live.passive_events(events)

    def _process_log_events(self, events: List[Any], emit_tutorial: bool = True) -> None:
        last_zone = None
        last_level = None
        last_instance_key = ""
        visited_changed = False
        visited_list: List[str] = [str(z).strip() for z in (self.user_state.get("visited_zones") or []) if str(z).strip()]
        for ev in events:
            if ev.kind == "zone":
                last_zone = ev.value
                zv = str(ev.value or "").strip()
                if zv and zv not in visited_list:
                    visited_list.append(zv)
                    visited_changed = True
            elif ev.kind == "level":
                last_level = ev.value
            elif ev.kind == "instance" and isinstance(ev.value, dict):
                last_instance_key = str(ev.value.get("instance_key") or "")
        if visited_changed:
            self.user_state["visited_zones"] = visited_list
            save_user_state(self.user_state)

        active_inst_key = last_instance_key or getattr(self.watcher, "current_instance_key", "")

        if last_zone is not None:
            matched = match_zone(last_zone, self.store.get_zones())
            changed_zone = last_zone != self.current_zone_name
            self._apply_zone_info(last_zone, matched, instance_key=active_inst_key, simulated=False)
            if emit_tutorial and changed_zone and self.guide_active and self.show_zone_tutorial:
                self._show_zone_tutorial_banner(last_zone, matched)
        elif last_instance_key and not is_town_zone(self.current_zone_name):
            # 같은 구역에 새 시드로 재입장해 instance 이벤트만 먼저 도착한 경우에도 즉시 전환
            self.minimap_stitcher.switch_instance(self.current_zone_name, last_instance_key)
            self._refresh_stitched_map_preview()

        if last_level is not None:
            new_lv = int(last_level)
            changed_lv = new_lv > self.current_level
            self._set_level(new_lv)
            if emit_tutorial and changed_lv and self.guide_active and self.show_zone_tutorial:
                self._show_level_tutorial_banner(new_lv)

    def _update_build_headline(self) -> None:
        bname = str(self.store.passive_progression.get("build_name") or "레인저 · 데드아이 아이스샷")
        if self.current_zone_data:
            act = self.current_zone_data.get("act", "?")
            zko = self.current_zone_data.get("name_ko", self.current_zone_name)
            loc = f"Lv.{self.current_level} · 액트 {act} {zko}"
        else:
            loc = f"Lv.{self.current_level} · {self.current_zone_name}"
        self.lbl_build_headline.setText(f"{bname}  ({loc})")
        self._sync_status_pill()

    def _apply_zone_info(
        self,
        raw_name: str,
        zone_data: Optional[Dict[str, Any]],
        instance_key: str = "",
        *,
        simulated: Optional[bool] = None,
    ) -> None:
        if simulated is not None:
            self._zone_is_simulated = bool(simulated)
        zone_changed = (raw_name or "").strip() != (self.current_zone_name or "").strip()
        clean_z = (raw_name or "").strip()
        if clean_z:
            visited_list = [str(z).strip() for z in (self.user_state.get("visited_zones") or []) if str(z).strip()]
            if clean_z not in visited_list:
                visited_list.append(clean_z)
                self.user_state["visited_zones"] = visited_list
                save_user_state(self.user_state)
                if hasattr(self, "in_app_build_roadmap"):
                    self.in_app_build_roadmap.update_state(
                        visited_zones=visited_list,
                        completed_quest_steps=list(self.user_state.get("completed_quest_steps") or []),
                    )
        if zone_changed:
            self._last_ai_dir_result = None
            self._selected_quest_key = ""
            self._refresh_ai_quest_list()
        if zone_changed and (self.current_zone_name or "").strip():
            self._prev_zone_name = (self.current_zone_name or "").strip()
        self.current_zone_name = raw_name
        self.current_zone_data = zone_data
        if is_town_zone(raw_name):
            # 마을 진입 시에는 직전 사냥터 지도를 디스크에 보존해 두고 재입장 시 시드 일치 여부로 복원/초기화합니다.
            if int((self.minimap_stitcher.canvas > 0).sum()) > 0:
                self.minimap_stitcher.save_state()
        elif instance_key:
            self.minimap_stitcher.switch_instance(raw_name, instance_key)
            self._refresh_stitched_map_preview()
        elif zone_changed:
            self.minimap_stitcher.reset(raw_name)
            self._refresh_stitched_map_preview()
        self._invalidate_town_goal(
            "시뮬레이터 모드 (실제 로그 대기)" if self._zone_is_simulated else "구역 이동 — 퀘스트 재확인 대기",
            bump_scene=True,
            reset_watcher=True,
        )
        if is_town_zone(raw_name) and self.ai_direction_overlay.isVisible():
            self.ai_direction_overlay.hide()
        self._update_build_headline()
        if zone_data:
            todos = zone_data.get("todo", [])
            self.lbl_todo_list.setText(
                "\n".join(f"• {t}" for t in todos) if todos else "• 메인 퀘스트를 따라 다음 지역으로 이동하세요."
            )
            self.lbl_next_zone_pill.setText(f"다음 이동: {zone_data.get('next_zone_ko', '다음 지역')}")
        else:
            self.lbl_todo_list.setText(
                "• 퀘스트 마커 및 보스 처치 후 다음 연결 지역으로 이동하세요.\n• 5~10레벨마다 주무기 교체를 점검하세요."
            )
            self.lbl_next_zone_pill.setText("다음 이동: 지도(U) 확인")
        self.lbl_level_tip.setText(f"★ {self._current_level_tip_text()}")
        advice_now = self._compute_zone_route_advice()
        self._refresh_ai_nav_target(advice=advice_now)
        self._refresh_quest_guide_view(advice=advice_now)
        if zone_changed and (raw_name or "").strip():
            advice = advice_now
            if advice.is_wrong_zone:
                self._show_wrong_zone_warning_banner(advice)
            elif advice.permanent_reward and hasattr(self, "lbl_next_zone_pill"):
                cur_pill = self.lbl_next_zone_pill.text()
                if "영구 보상" not in cur_pill:
                    self.lbl_next_zone_pill.setText(f"{cur_pill}  ·  🎁 {advice.permanent_reward}")

    def _set_level(self, level: int) -> None:
        self.current_level = max(1, min(100, level))
        self.play_chat.character_level=self.current_level
        if self.play_chat.session:
            self.play_chat.session.live.computer.level=self.current_level
        self.spn_sim_lv.blockSignals(True)
        self.spn_sim_lv.setValue(self.current_level)
        self.spn_sim_lv.blockSignals(False)
        self._update_build_headline()
        self.lbl_level_tip.setText(f"★ {self._current_level_tip_text()}")
        self._refresh_level_buy_guide()
        self._refresh_gear_guide()
        if hasattr(self, "in_app_skill_view"):
            self.in_app_skill_view.set_level(self.current_level)
        if hasattr(self, "in_app_equipment_view"):
            self.in_app_equipment_view.update_gear(
                level=self.current_level,
                equipped_items=self.user_state.get("equipped_items", {}) or {},
            )
        if hasattr(self, "in_app_build_roadmap"):
            self.in_app_build_roadmap.update_state(
                level=self.current_level,
                active_quests=list(getattr(self, "_active_quests", []) or []),
                visited_zones=list(self.user_state.get("visited_zones") or []),
                completed_quest_steps=list(self.user_state.get("completed_quest_steps") or []),
            )
        if self.manual_stage_override is None:
            self._refresh_passive_panel()

    def _on_sim_zone_changed(self, idx: int) -> None:
        z = self.cmb_sim_zone.itemData(idx)
        if isinstance(z, dict):
            self._apply_zone_info(z.get("name_ko", ""), z, simulated=True)

    def _on_sim_level_changed(self, lv: int) -> None:
        self.manual_stage_override = None
        self._set_level(lv)

    def _apply_sim_preset(self, zone_index: int, level: int) -> None:
        self.manual_stage_override = None
        self._zone_is_simulated = True
        self._invalidate_town_goal("시뮬레이터 모드 (실제 로그 대기)", bump_scene=True, reset_watcher=True)
        self._set_level(level)
        if 0 <= zone_index < self.cmb_sim_zone.count():
            self.cmb_sim_zone.setCurrentIndex(zone_index)

    def _apply_sim_preset_by_act(self, act_num: int, keyword: str, level: int) -> None:
        target_idx = 0
        fallback_idx = None
        for i in range(self.cmb_sim_zone.count()):
            z = self.cmb_sim_zone.itemData(i)
            if not isinstance(z, dict):
                continue
            if int(z.get("act", 0)) == act_num:
                if fallback_idx is None:
                    fallback_idx = i
                if keyword and keyword in z.get("name_ko", ""):
                    target_idx = i
                    break
        else:
            if fallback_idx is not None:
                target_idx = fallback_idx
        self._apply_sim_preset(target_idx, level)

    def _reload_data_files(self) -> None:
        self.store.reload()
        self.parser = PoeLogParser(self.store.acts_zones.get("log_patterns"))
        self.watcher.parser = self.parser
        self.evaluator.update_rules(self.store.item_eval_rules)
        self.passive_canvas.reload_layout()
        self._populate_sim_zones()
        self._populate_passive_stages()
        matched = match_zone(self.current_zone_name, self.store.get_zones())
        self._apply_zone_info(self.current_zone_name, matched, simulated=self._zone_is_simulated)
        self._sync_in_app_build_views()
        self._refresh_passive_panel()

    def _current_level_tip_text(self) -> str:
        profile = getattr(self, "_active_build_profile", None)
        if isinstance(profile, dict) and not profile.get("is_default", False):
            bname = str(profile.get("build_name", "커스텀 빌드")).strip()
            return f"{bname} 기준 Lv.{self.current_level} 장비와 패시브를 점검하세요."
        derived = derive_default_deadeye_skills(self.current_level, self.store)
        if 41 <= self.current_level <= 64:
            return (
                f"{derived['stage_range']} 구간: 얼음 화살, 저격, 회오리 사격(Lv.41 민첩 74 미가공 스킬 11레벨)과 "
                "높은 물리 DPS 활(80% 냉기 전환), 화살통, 생명력, 회피, 부족한 저항을 우선 챙기세요."
            )
        return self.store.get_level_build_tip(self.current_level)

    def _sync_in_app_build_views(self) -> None:
        profile = build_importer.load_active_build_profile(self.store.data_dir)
        layout_data: Optional[Dict[str, Any]] = None
        layout_file = self.store.data_dir / "passive_tree_layout.json"
        if layout_file.is_file():
            try:
                layout_data = json.loads(layout_file.read_text(encoding="utf-8-sig"))
            except Exception:
                layout_data = None
        self._apply_build_profile_to_views(profile, layout_data=layout_data)

    def _apply_build_profile_to_views(
        self,
        profile: Optional[Dict[str, Any]],
        layout_data: Optional[Dict[str, Any]] = None,
    ) -> None:
        if isinstance(profile, dict) and not profile.get("is_default", False):
            self._active_build_profile = dict(profile)
        else:
            self._active_build_profile = None
        is_default = self._active_build_profile is None
        if hasattr(self, "in_app_skill_view"):
            self.in_app_skill_view.set_custom_build_profile(self._active_build_profile)
        if hasattr(self, "in_app_equipment_view"):
            self.in_app_equipment_view.set_custom_build_profile(self._active_build_profile)
        if hasattr(self, "in_app_passive_tree"):
            self.in_app_passive_tree.set_custom_build_profile(self._active_build_profile)
            if isinstance(layout_data, dict):
                self.in_app_passive_tree.reload_from_layout(
                    layout_data,
                    level=self.current_level,
                    is_default=is_default,
                )
        self._refresh_level_buy_guide()
        self._refresh_gear_guide()
        if hasattr(self, "lbl_level_tip"):
            self.lbl_level_tip.setText(f"★ {self._current_level_tip_text()}")
        if hasattr(self, "passive_layout"):
            self._refresh_passive_panel()

    def _refresh_gear_guide(self) -> None:
        if not hasattr(self, "_gear_guide_rows_layout"):
            return
        while self._gear_guide_rows_layout.count():
            item = self._gear_guide_rows_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self._gear_guide_row_labels = []

        profile = getattr(self, "_active_build_profile", None)
        if isinstance(profile, dict) and not profile.get("is_default", False):
            bname = str(profile.get("build_name", "커스텀 빌드")).strip()
            self.lbl_gear_guide_hdr.setText(f"📖 부위별 추천 장비 세팅 가이드라인 ({bname})")
            custom_stats = profile.get("slot_core_stats") or {}
            slot_labels = [
                ("bow", "🏹 주무기"),
                ("quiver", "🎯 보조무기"),
                ("boots", "👢 장화"),
                ("body", "🛡 갑옷"),
                ("helmet", "🪖 투구"),
                ("gloves", "🧤 장갑"),
                ("amulet", "📿 목걸이"),
                ("ring1", "💍 반지"),
                ("belt", "🧷 허리띠"),
            ]
            rows: List[Tuple[str, str]] = []
            for skey, slabel in slot_labels:
                val = str(custom_stats.get(skey, "") or "").strip()
                if val:
                    rows.append((slabel, val))
            if not rows:
                rows.append(("📌 핵심 옵션", f"{bname} 빌드 옵션과 생존 저항을 우선 확보하세요."))
            for slot_title, slot_desc in rows:
                row_lbl = QtWidgets.QLabel(
                    f"<b style='color:#F3DC9B;'>{slot_title}</b>  "
                    f"<span style='color:#E2E8F0;'>{slot_desc}</span>"
                )
                row_lbl.setTextFormat(QtCore.Qt.TextFormat.RichText)
                row_lbl.setWordWrap(True)
                row_lbl.setStyleSheet("font-size: 12px; padding: 2px 0px;")
                self._gear_guide_rows_layout.addWidget(row_lbl)
                self._gear_guide_row_labels.append(row_lbl)
            self.lbl_gear_priority_tip.setText(f"⚡ {bname} 기준 주무기 화력과 부족한 저항, 생명력을 함께 맞추세요.")
            return

        lv = self.current_level
        _, _, rng_lbl = nonoverlap_stage_bounds(lv)
        derived = derive_default_deadeye_skills(lv, self.store)
        skill_names = ", ".join(c["name_ko"] for c in derived["active_core"]) or "번개 화살"
        self.lbl_gear_guide_hdr.setText(
            f"📖 부위별 추천 장비 세팅 가이드라인 (데드아이 {rng_lbl}, {skill_names})"
        )
        if lv < 80:
            guide_rows = [
                (
                    "🏹 활 (Bow)",
                    "<span style='color:#38BDF8; font-weight:bold;'>높은 물리 DPS 레어 활 (얼음 화살 80% 냉기 전환)</span>, "
                    "물리 피해 증가, 공격 고정 피해, 공격 속도, 투사체 스킬 레벨",
                ),
                (
                    "🎯 화살통 (Quiver)",
                    "<span style='color:#38BDF8; font-weight:bold;'>공격 고정 피해, 활 스킬 피해, 공격 속도, 투사체 스킬 레벨</span>",
                ),
                (
                    "👢 장화 (Boots)",
                    "<span style='color:#E0B05C; font-weight:bold;'>이동 속도 우선</span>, 최대 생명력, 회피, 부족한 원소 저항",
                ),
                (
                    "🛡 갑옷 (Body Armour)",
                    "높은 회피, <span style='color:#E0B05C; font-weight:bold;'>정신력</span>, 최대 생명력, 부족한 원소 저항",
                ),
                (
                    "🪖 투구와 장갑",
                    "투구(최대 생명력, 회피, 부족한 원소 저항) / 장갑(공격 속도, 공격 고정 피해, 최대 생명력, 부족한 원소 저항)",
                ),
                (
                    "💍 목걸이, 반지, 허리띠",
                    "목걸이(투사체 스킬 레벨, 정신력, 부족한 능력치) / 반지(공격 고정 피해, 최대 생명력, 부족한 원소 저항, 마나 수급) / 허리띠(최대 생명력, 부족한 원소 저항, 힘, 호부 슬롯)",
                ),
            ]
            priority_txt = (
                "⚡ 교체 우선순위: 화력은 높은 물리 DPS 활(80% 냉기 전환)과 화살통, 공격 고정 피해, 공격 속도, 스킬 레벨 / "
                "생존은 최대 생명력, 회피, 부족한 원소 저항과 장화 이동 속도"
            )
        else:
            guide_rows = [
                (
                    "🏹 활 (Bow)",
                    "<span style='color:#38BDF8; font-weight:bold;'>상위 물리 DPS 활 (80% 냉기 전환)</span>, "
                    "물리 피해 증가, 공격 고정 피해, 공격 속도, 치명타 확률, 투사체 스킬 레벨",
                ),
                (
                    "🎯 화살통 (Quiver)",
                    "<span style='color:#38BDF8; font-weight:bold;'>공격 고정 피해, 활 스킬 피해, 공격 속도, 투사체 스킬 레벨, 치명타</span>",
                ),
                (
                    "👢 장화 (Boots)",
                    "<span style='color:#E0B05C; font-weight:bold;'>이동 속도 30% 이상</span>, 최대 생명력, 회피, 원소와 카오스 저항",
                ),
                (
                    "🛡 갑옷 (Body Armour)",
                    "높은 회피와 에너지 보호막, <span style='color:#E0B05C; font-weight:bold;'>정신력</span>, 최대 생명력, 원소 저항",
                ),
                (
                    "🪖 투구와 장갑",
                    "투구(에너지 보호막, 최대 생명력, 회피, 저항) / 장갑(공격 속도, 공격 고정 피해, 최대 생명력, 저항)",
                ),
                (
                    "💍 목걸이, 반지, 허리띠",
                    "목걸이(투사체 스킬 레벨, 정신력, 치명타) / 반지(공격 고정 피해, 생명력, 저항, 마나 수급) / 허리띠(생명력, 저항, 힘, 호부 슬롯)",
                ),
            ]
            priority_txt = (
                "⚡ 엔드게임 우선순위: 상위 물리 DPS 활과 치명타 전환, 화살통, 회피와 에너지 보호막 하이브리드, 원소와 카오스 저항 확보"
            )

        for slot_title, slot_desc in guide_rows:
            row_lbl = QtWidgets.QLabel(
                f"<b style='color:#F3DC9B;'>{slot_title}</b>  "
                f"<span style='color:#E2E8F0;'>{slot_desc}</span>"
            )
            row_lbl.setTextFormat(QtCore.Qt.TextFormat.RichText)
            row_lbl.setWordWrap(True)
            row_lbl.setStyleSheet("font-size: 12px; padding: 2px 0px;")
            self._gear_guide_rows_layout.addWidget(row_lbl)
            self._gear_guide_row_labels.append(row_lbl)
        self.lbl_gear_priority_tip.setText(priority_txt)

    # ── 패시브 & 리스펙 렌더링 ─────────────────────────────────────
    def _on_stage_combo_changed(self, idx: int) -> None:
        stage_id = self.cmb_stage.itemData(idx)
        self.manual_stage_override = stage_id
        self._refresh_passive_panel()

    def _sync_stage_to_level(self) -> None:
        self.manual_stage_override = None
        self._refresh_passive_panel()

    def _refresh_passive_panel(self) -> None:
        stages = self.store.get_passive_stages()
        manual_override = getattr(self, "manual_stage_override", None)
        stage = None
        if manual_override:
            for st in stages:
                if st.get("id") == manual_override:
                    stage = st
                    break
        if stage is None:
            self.manual_stage_override = None
            manual_override = None
            stage = match_passive_stage_for_level(stages, self.current_level) or self.store.match_passive_stage(self.current_level)
            for i in range(self.cmb_stage.count()):
                if self.cmb_stage.itemData(i) == stage.get("id"):
                    self.cmb_stage.blockSignals(True)
                    self.cmb_stage.setCurrentIndex(i)
                    self.cmb_stage.blockSignals(False)
                    break

        if hasattr(self, "in_app_passive_tree"):
            saved_alloc = set(str(x) for x in (self.user_state.get("allocated_passive_ids") or []))
            self.in_app_passive_tree.set_build_state(
                level=self.current_level,
                preview_stage_id=manual_override,
                allocated_ids=saved_alloc,
                stage_summary=str(stage.get("title", "")),
            )
            if manual_override:
                self.in_app_passive_tree.fit_to_tree()

        while self.passive_layout.count():
            item = self.passive_layout.takeAt(0)
            w = item.widget()
            if w:
                w.setParent(None)
                w.deleteLater()

        if getattr(self, "_active_build_profile", None) is None:
            derived = derive_default_deadeye_skills(self.current_level, self.store)
            trio_card = QtWidgets.QFrame()
            trio_card.setProperty("class", "Card")
            tr_lay = QtWidgets.QVBoxLayout(trio_card)
            tr_lay.setContentsMargins(14, 10, 14, 10)
            tr_lay.setSpacing(4)
            tr_hdr = QtWidgets.QLabel(f"▸ {derived['short_summary']}")
            tr_hdr.setWordWrap(True)
            tr_hdr.setStyleSheet("color: #7DD3FC; font-weight: bold;")
            tr_lay.addWidget(tr_hdr)
            tr_body = QtWidgets.QLabel(derived["combo_guide"])
            tr_body.setWordWrap(True)
            tr_body.setProperty("class", "Muted")
            tr_lay.addWidget(tr_body)
            self.passive_layout.addWidget(trio_card)

        sum_card = QtWidgets.QFrame()
        sum_card.setObjectName("TipCard")
        s_lay = QtWidgets.QVBoxLayout(sum_card)
        s_lay.setContentsMargins(14, 10, 14, 10)
        s_lbl = QtWidgets.QLabel(stage.get("summary", ""))
        s_lbl.setWordWrap(True)
        s_lay.addWidget(s_lbl)
        self.passive_layout.addWidget(sum_card)

        take_card = QtWidgets.QFrame()
        take_card.setProperty("class", "Card")
        t_lay = QtWidgets.QVBoxLayout(take_card)
        t_lay.setContentsMargins(14, 10, 14, 10)
        t_lay.setSpacing(5)
        t_hdr = QtWidgets.QLabel("▸ 지금 찍을 다음 패시브 노드 (체크 시 자동 저장)")
        t_hdr.setProperty("class", "SectionTitle")
        t_lay.addWidget(t_hdr)

        checked_map = self.user_state.setdefault("checked_nodes", {})
        stage_id = stage.get("id", "stage")
        for idx, node in enumerate(stage.get("take_next", [])):
            key = f"{stage_id}:{idx}:{node.get('name_en') or node.get('name_ko')}"
            cb = QtWidgets.QCheckBox(f"{node.get('name_ko', '')}")
            cb.setChecked(bool(checked_map.get(key, False)))
            cb.setToolTip(node.get("name_en", ""))
            cb.toggled.connect(lambda checked, k=key: self._on_node_checked(k, checked))
            t_lay.addWidget(cb)
            reason = node.get("reason", "")
            if reason:
                r_lbl = QtWidgets.QLabel(f"   └ {reason}")
                r_lbl.setProperty("class", "Muted")
                r_lbl.setWordWrap(True)
                t_lay.addWidget(r_lbl)
        self.passive_layout.addWidget(take_card)

        rem_list = stage.get("respec_remove", [])
        add_list = stage.get("respec_add", [])
        if rem_list or add_list:
            if rem_list:
                rem_card = QtWidgets.QFrame()
                rem_card.setObjectName("RemoveCard")
                r_lay = QtWidgets.QVBoxLayout(rem_card)
                r_lay.setContentsMargins(14, 10, 14, 10)
                r_lay.setSpacing(4)
                r_hdr = QtWidgets.QLabel("✕ 빼기 (리스펙 반환 노드)")
                r_hdr.setStyleSheet("color: #F87171; font-weight: bold;")
                r_lay.addWidget(r_hdr)
                for n in rem_list:
                    lbl = QtWidgets.QLabel(f"• {n.get('name_ko', '')} — {n.get('reason', '')}")
                    lbl.setWordWrap(True)
                    r_lay.addWidget(lbl)
                self.passive_layout.addWidget(rem_card)

            if add_list:
                add_card = QtWidgets.QFrame()
                add_card.setObjectName("AddCard")
                a_lay = QtWidgets.QVBoxLayout(add_card)
                a_lay.setContentsMargins(14, 10, 14, 10)
                a_lay.setSpacing(4)
                a_hdr = QtWidgets.QLabel("+ 새로 찍기 (리스펙 교체 노드)")
                a_hdr.setStyleSheet("color: #34D399; font-weight: bold;")
                a_lay.addWidget(a_hdr)
                for n in add_list:
                    lbl = QtWidgets.QLabel(f"• {n.get('name_ko', '')} — {n.get('reason', '')}")
                    lbl.setWordWrap(True)
                    a_lay.addWidget(lbl)
                self.passive_layout.addWidget(add_card)
        else:
            no_respec = QtWidgets.QLabel("✓ 이 단계에서는 아직 리스펙(초기화)이 필요 없습니다.")
            no_respec.setProperty("class", "Muted")
            self.passive_layout.addWidget(no_respec)

        meta_card = QtWidgets.QFrame()
        meta_card.setProperty("class", "Card")
        m_lay = QtWidgets.QVBoxLayout(meta_card)
        m_lay.setContentsMargins(14, 10, 14, 10)
        m_lay.setSpacing(5)
        asc = QtWidgets.QLabel(f"⚔ 전직 추천: {stage.get('ascendancy_tip', '-')}")
        asc.setWordWrap(True)
        asc.setStyleSheet("color: #E0B05C; font-weight: bold;")
        m_lay.addWidget(asc)
        anoint = QtWidgets.QLabel(f"💧 목걸이 성유: {stage.get('anoint_tip', '-')}")
        anoint.setWordWrap(True)
        anoint.setStyleSheet("color: #5FD3FF;")
        m_lay.addWidget(anoint)
        self.passive_layout.addWidget(meta_card)

        self.passive_layout.addStretch(1)

        checked_names: set[str] = set()
        for idx, node in enumerate(stage.get("take_next", [])):
            key = f"{stage_id}:{idx}:{node.get('name_en') or node.get('name_ko')}"
            if checked_map.get(key, False):
                if node.get("name_ko"):
                    checked_names.add(str(node["name_ko"]))
                if node.get("name_en"):
                    checked_names.add(str(node["name_en"]))
        self.passive_canvas.set_stage_highlights(stage, checked_names)

    def _on_node_checked(self, key: str, checked: bool) -> None:
        self.user_state.setdefault("checked_nodes", {})[key] = checked
        save_user_state(self.user_state)
        self._refresh_passive_panel()

    # ── 클립보드 아이템 평가 & 시세 비동기 조회 ────────────────────
    @staticmethod
    def _get_clipboard_sequence_number() -> int:
        if sys.platform != "win32":
            return 0
        try:
            import ctypes

            return int(ctypes.windll.user32.GetClipboardSequenceNumber())
        except Exception:
            return 0

    @staticmethod
    def _send_silent_ctrl_c() -> None:
        """POE2가 활성 창일 때 호버 중인 아이템 정보를 읽기 위해 조용히 Ctrl+C를 1회 전송합니다."""
        if sys.platform != "win32":
            return
        try:
            import ctypes

            user32 = ctypes.windll.user32
            VK_CONTROL = 0x11
            VK_C = 0x43
            KEYEVENTF_KEYUP = 0x0002
            user32.keybd_event(VK_CONTROL, 0, 0, 0)
            user32.keybd_event(VK_C, 0, 0, 0)
            user32.keybd_event(VK_C, 0, KEYEVENTF_KEYUP, 0)
            user32.keybd_event(VK_CONTROL, 0, KEYEVENTF_KEYUP, 0)
        except Exception:
            pass

    @staticmethod
    def _is_any_mouse_or_modifier_pressed() -> bool:
        if sys.platform != "win32":
            return False
        try:
            import ctypes

            user32 = ctypes.windll.user32
            for vk in (0x01, 0x02, 0x10, 0x11, 0x12):  # LMB, RMB, Shift, Ctrl, Alt
                if int(user32.GetAsyncKeyState(vk)) & 0x8000:
                    return True
        except Exception:
            pass
        return False

    def _poll_hover_item_eval(self) -> None:
        """인벤토리/장착/보관함 호버 시 즉시 소형 평가 팝업을 띄우고, 커서를 치우면 즉시 닫습니다."""
        if not self.guide_active or not self.show_item_toast or not self._clipboard_enabled:
            if self.hover_eval_popup.isVisible():
                self.hover_eval_popup.hide()
                self._hover_anchor_xy = None
            return
        if not self._is_poe2_active_foreground() or self._last_poe_rect is None:
            if self.hover_eval_popup.isVisible():
                self.hover_eval_popup.hide()
                self._hover_anchor_xy = None
            self._hover_still_xy = None
            return

        cursor_xy = get_cursor_pos_physical()
        if cursor_xy is None:
            return
        cx, cy = int(cursor_xy[0]), int(cursor_xy[1])

        # 1) 호버 이탈 즉시 팝업 닫힘
        if self.hover_eval_popup.isVisible() and self._hover_anchor_xy is not None:
            ax, ay = self._hover_anchor_xy
            if math.hypot(cx - ax, cy - ay) >= 28.0:
                self.hover_eval_popup.hide()
                self._hover_anchor_xy = None

        # 2) 인벤토리/장착/보관함 영역 밖이거나 클릭·수정키 입력 중이면 자동 복사 안 함
        if not is_cursor_in_item_hover_zone(cursor_xy, self._last_poe_rect):
            self._hover_still_xy = None
            self._hover_last_inspected_xy = None
            return
        if self._is_any_mouse_or_modifier_pressed():
            self._hover_still_xy = None
            return

        now = time.monotonic()
        if self._hover_still_xy is None:
            self._hover_still_xy = (cx, cy)
            self._hover_still_since = now
            return

        sx, sy = self._hover_still_xy
        if math.hypot(cx - sx, cy - sy) > 5.0:
            self._hover_still_xy = (cx, cy)
            self._hover_still_since = now
            return

        if now - self._hover_still_since < 0.20:
            return
        if self._hover_last_inspected_xy is not None:
            lx, ly = self._hover_last_inspected_xy
            if math.hypot(cx - lx, cy - ly) < 18.0:
                return

        self._hover_last_inspected_xy = (cx, cy)
        self._hover_copy_anchor_xy = (cx, cy)
        self._hover_copy_pending_until = now + 0.45
        try:
            cur_cb = QtWidgets.QApplication.clipboard().text()
            if cur_cb and not ItemClipboardEvaluator.is_poe_item_text(cur_cb) and not gem_guide.is_gem_clipboard(cur_cb):
                self._hover_restore_clipboard_text = cur_cb
            else:
                self._hover_restore_clipboard_text = None
        except Exception:
            self._hover_restore_clipboard_text = None
        self._send_silent_ctrl_c()
        QtCore.QTimer.singleShot(55, self._check_clipboard)

    def _detect_live_tooltip_rect_physical(self, cursor_xy: Tuple[int, int]) -> Optional[Tuple[int, int, int, int]]:
        """현재 POE2 창을 초고속 캡처해 마우스 옆 아이템 상세창의 실제 물리 좌표를 반환합니다."""
        rect = self._last_poe_rect
        if rect is None or rect.is_minimized or rect.width < 300 or rect.height < 250:
            return None
        try:
            frame = capture_rect_physical_bgr(rect.left, rect.top, rect.width, rect.height)
            if frame is None:
                return None
            rel_cx = int(cursor_xy[0]) - int(rect.left)
            rel_cy = int(cursor_xy[1]) - int(rect.top)
            is_right = (rel_cx / float(rect.width)) >= 0.50
            det = detect_item_tooltip_rect_bgr(frame, (rel_cx, rel_cy), is_right_panel=is_right)
            if det is None:
                return None
            x0, y0, x1, y1 = det
            return (int(rect.left) + x0, int(rect.top) + y0, int(rect.left) + x1, int(rect.top) + y1)
        except Exception:
            return None

    def _handle_hover_item_text(self, text: str, cursor_xy: Optional[Tuple[int, int]] = None) -> None:
        """호버 자동 복사된 아이템/젬 텍스트를 소형 팝업으로 표시하고, 장착 칸이면 자동 등록합니다 (시세 조회 X)."""
        pos_xy = cursor_xy or get_cursor_pos_physical()
        if pos_xy is None:
            return
        tooltip_rect = self._detect_live_tooltip_rect_physical(pos_xy)

        if gem_guide.is_gem_clipboard(text):
            gem_res = gem_guide.evaluate_gem_clipboard(
                text,
                level=self.current_level,
                guide_path=self.store.data_dir / "skill_gem_guide.json",
            )
            if gem_res and self.guide_active and self.show_item_toast:
                self._hover_anchor_xy = pos_xy
                self.hover_eval_popup.show_hover_gem(
                    gem_res, pos_xy, self._last_poe_rect, tooltip_rect=tooltip_rect
                )
            return

        if not ItemClipboardEvaluator.is_poe_item_text(text):
            return

        active_stage = self.store.match_passive_stage(self.current_level)
        stage_id = self.manual_stage_override or str(active_stage.get("id", ""))
        ev: ItemEvaluation = self.evaluator.evaluate(
            text,
            current_level=self.current_level,
            stage_id=stage_id,
            checked_nodes=self.user_state.get("checked_nodes"),
        )
        if not ev.is_poe_item:
            return

        self._last_item_eval = ev
        equipped_map = self.user_state.setdefault("equipped_items", {})
        eq_rec = equipped_map.get(ev.slot_key)
        already_eq = is_same_as_equipped(ev, eq_rec)
        auto_registered = False
        if (
            self._is_poe2_active_foreground()
            and ev.slot_key != "unknown"
            and is_cursor_in_equipped_slot_area(pos_xy, self._last_poe_rect)
        ):
            if not already_eq:
                equipped_map[ev.slot_key] = item_eval_to_equipped_record(ev)
                eq_rec = equipped_map[ev.slot_key]
                save_user_state(self.user_state)
                self._refresh_equipped_list()
                auto_registered = True
            already_eq = True

        comp = compare_with_equipped(ev, eq_rec)
        self._render_comparison_card(comp)
        if self.guide_active and self.show_item_toast:
            self._hover_anchor_xy = pos_xy
            self.hover_eval_popup.show_hover_eval(
                ev=ev,
                comp=comp,
                cursor_xy=pos_xy,
                poe_rect=self._last_poe_rect,
                auto_registered=auto_registered,
                is_already_equipped=already_eq,
                tooltip_rect=tooltip_rect,
            )

    def _handle_manual_ctrl_c_price_check(self, text: str) -> None:
        """사용자가 직접 Ctrl+C를 눌렀을 때 별도 시세 전용 창(ItemPriceCheckWindow)을 열고 거래소 시세를 조회합니다."""
        cursor_xy = get_cursor_pos_physical()
        if gem_guide.is_gem_clipboard(text):
            gem_res = gem_guide.evaluate_gem_clipboard(
                text,
                level=self.current_level,
                guide_path=self.store.data_dir / "skill_gem_guide.json",
            )
            if gem_res:
                gname = str(gem_res.get("gem_name", "젬"))
                cat = str(gem_res.get("gem_category", "스킬 젬"))
                glv = gem_res.get("gem_level")
                meta = f"{cat}" + (f" · Lv.{glv}" if glv is not None else "")
                if self.guide_active and self.show_item_toast:
                    self.price_check_window.show_loading(
                        item_name=gname,
                        meta_text=meta,
                        poe_rect=self._last_poe_rect,
                        cursor_xy=cursor_xy,
                    )
                self._start_async_gem_price_lookup(text, gem_res)
            return

        if not ItemClipboardEvaluator.is_poe_item_text(text):
            return

        active_stage = self.store.match_passive_stage(self.current_level)
        stage_id = self.manual_stage_override or str(active_stage.get("id", ""))
        ev: ItemEvaluation = self.evaluator.evaluate(
            text,
            current_level=self.current_level,
            stage_id=stage_id,
            checked_nodes=self.user_state.get("checked_nodes"),
        )
        if not ev.is_poe_item:
            return

        self._last_item_eval = ev
        from trade_price import is_non_tradeable_item

        non_tradeable = is_non_tradeable_item(ev.rarity, ev.item_class)
        ilvl_txt = f" · iLv.{ev.item_level}" if ev.item_level else ""
        meta = f"{ev.rarity or '-'} · {ev.slot_label_ko}{ilvl_txt}"
        if self.guide_active and self.show_item_toast:
            self.price_check_window.show_loading(
                item_name=ev.name,
                meta_text=meta,
                poe_rect=self._last_poe_rect,
                cursor_xy=cursor_xy,
                status_text="상점 판매·분해 또는 직접 착용 대상 (거래 비대상)" if non_tradeable else "⏳ 거래소 시세 조회 중...",
            )
        if non_tradeable:
            self._price_req_seq += 1
            self.lbl_price_summary.setText("상점 판매·분해 또는 직접 착용 대상")
        else:
            self._start_async_price_lookup(ev, raw_text=text)

    def _check_clipboard(self) -> None:
        if not self._clipboard_enabled:
            return
        seq = self._get_clipboard_sequence_number()
        text = QtWidgets.QApplication.clipboard().text()
        if not text:
            return
        seq_changed = seq != 0 and seq != self._last_clipboard_seq
        if not seq_changed and text == self._last_clipboard_text:
            return
        self._last_clipboard_seq = seq
        self._last_clipboard_text = text

        # 내부 호버 자동 복사 응답이면 소형 호버 팝업만 갱신 (시세 조회 X)
        if time.monotonic() <= self._hover_copy_pending_until:
            self._hover_copy_pending_until = 0.0
            anchor = self._hover_copy_anchor_xy
            self._handle_hover_item_text(text, cursor_xy=anchor)
            if self._hover_restore_clipboard_text:
                restore_txt = self._hover_restore_clipboard_text
                self._hover_restore_clipboard_text = None
                try:
                    QtWidgets.QApplication.clipboard().setText(restore_txt)
                    self._last_clipboard_text = restore_txt
                    self._last_clipboard_seq = self._get_clipboard_sequence_number()
                except Exception:
                    pass
            return

        # 사용자가 직접 Ctrl+C를 눌렀을 때는 별도 시세 전용 창으로 조회!
        if gem_guide.is_gem_clipboard(text) or ItemClipboardEvaluator.is_poe_item_text(text):
            self._handle_manual_ctrl_c_price_check(text)

    def _evaluate_and_display_item(self, text: str, switch_page: bool = False) -> None:
        active_stage = self.store.match_passive_stage(self.current_level)
        stage_id = self.manual_stage_override or str(active_stage.get("id", ""))
        ev: ItemEvaluation = self.evaluator.evaluate(
            text,
            current_level=self.current_level,
            stage_id=stage_id,
            checked_nodes=self.user_state.get("checked_nodes"),
        )
        if not ev.is_poe_item:
            return

        grade_styles = {
            "S": "background-color: #12364A; color: #5FD3FF; border: 2px solid #38BDF8;",
            "A": "background-color: #11352A; color: #34D399; border: 2px solid #34D399;",
            "B": "background-color: #362B14; color: #E0B05C; border: 2px solid #C99846;",
            "C": "background-color: #381922; color: #F87171; border: 2px solid #B84256;",
        }
        style = grade_styles.get(ev.grade, grade_styles["C"])
        self.lbl_item_grade.setText(ev.grade)
        self.lbl_item_grade.setStyleSheet(
            f"{style} font-size: 24px; font-weight: bold; border-radius: 10px;"
        )
        self.lbl_item_name.setText(f"[{ev.slot_label_ko}] {ev.name}")
        ilvl_txt = f"  |  아이템 Lv.{ev.item_level}" if ev.item_level else ""
        req_txt = f"  |  요구 Lv.{ev.req_level}" if ev.req_level else ""
        self.lbl_item_meta.setText(f"희귀도: {ev.rarity or '-'}  |  적합도: {ev.score}점{ilvl_txt}{req_txt}")
        self.lbl_item_verdict.setText(ev.verdict)

        if ev.req_level_warning:
            self.lbl_req_warning.setText(f"⚠ {ev.req_level_warning}")
            self.lbl_req_warning.setVisible(True)
        else:
            self.lbl_req_warning.setVisible(False)

        if ev.context_summary:
            self.lbl_item_context.setText(f"🎯 맞춤 기준: {ev.context_summary}")
            self.lbl_item_context.setVisible(True)
        else:
            self.lbl_item_context.setVisible(False)

        self.lbl_item_tip.setText(f"💡 부위 팁: {ev.stage_tip}" if ev.stage_tip else "")

        if ev.matched_mods:
            lines = [f"✔ [{m.label} +{m.weight}]  {m.line}" for m in ev.matched_mods]
            self.lbl_item_mods.setText("\n".join(lines))
        else:
            self.lbl_item_mods.setText("감지된 핵심 유효 옵션이 없습니다.")

        self._last_item_eval = ev
        self.btn_register_equipped.setEnabled(ev.slot_key != "unknown")
        equipped_map = self.user_state.setdefault("equipped_items", {})
        eq_rec = equipped_map.get(ev.slot_key)
        already_eq = is_same_as_equipped(ev, eq_rec)
        auto_registered_equipped = False
        if (
            self._is_poe2_active_foreground()
            and ev.slot_key != "unknown"
            and is_cursor_in_equipped_slot_area(get_cursor_pos_physical(), self._last_poe_rect)
        ):
            if not already_eq:
                equipped_map[ev.slot_key] = item_eval_to_equipped_record(ev)
                eq_rec = equipped_map[ev.slot_key]
                save_user_state(self.user_state)
                self._refresh_equipped_list()
                auto_registered_equipped = True
            already_eq = True

        comp = compare_with_equipped(ev, eq_rec)
        self._render_comparison_card(comp)

        from trade_price import is_non_tradeable_item

        non_tradeable = is_non_tradeable_item(ev.rarity, ev.item_class)
        if self.guide_active and self.show_item_toast:
            ctx_line = (
                "✅ 장착 칸 감지 → 내 현재 장비 자동 등록됨"
                if auto_registered_equipped
                else (
                    f"⚠ {ev.req_level_warning}"
                    if ev.req_level_warning
                    else (f"🎯 {ev.context_summary}" if ev.context_summary else "")
                )
            )
            self.toast_banner.show_comparison(
                comp,
                self._last_poe_rect,
                duration_ms=9000,
                context_line=ctx_line,
                price_line="" if non_tradeable else "💰 거래소 시세: 조회 중...",
                ev=ev,
                is_already_equipped=already_eq,
            )

        if non_tradeable:
            # 일반·마법·플라스크 등 비거래 아이템은 시세 조회를 생략하고 깔끔하게 안내
            self._price_req_seq += 1
            self.lbl_price_summary.setText("상점 판매·분해 또는 직접 착용 대상")
        else:
            self._start_async_price_lookup(ev, raw_text=text)
        if switch_page:
            self.switch_page(3, manual=False)
            if self._auto_switched_from_key is None and self._is_poe2_active_foreground():
                self._auto_switched_from_key = "I"

    def _evaluate_and_display_gem(
        self,
        text: str,
        gem_res: Dict[str, Any],
        switch_page: bool = False,
    ) -> None:
        """젬 Ctrl+C 시 0ms로 빌드 가이드를 표시하고 백그라운드에서 공식 거래소 시세를 조회합니다."""
        cat = str(gem_res.get("gem_category", "스킬 젬"))
        gname = str(gem_res.get("gem_name", "젬"))
        glv = gem_res.get("gem_level")
        qual = int(gem_res.get("quality") or 0)
        socks = gem_res.get("gem_sockets")
        corrupted = bool(gem_res.get("corrupted", False))

        # 1) 메인 앱 '장비 비교 · 시세' 탭 즉시(0ms) 갱신
        self.lbl_item_grade.setText("💎")
        self.lbl_item_grade.setStyleSheet(
            "background-color: #12364A; color: #5FD3FF; border: 2px solid #38BDF8; "
            "font-size: 22px; font-weight: bold; border-radius: 10px;"
        )
        self.lbl_item_name.setText(f"[{cat}] {gname}")
        meta_parts: List[str] = []
        if glv is not None:
            meta_parts.append(f"레벨: {glv}")
        if qual > 0:
            meta_parts.append(f"퀄리티: +{qual}%")
        if socks is not None:
            meta_parts.append(f"홈: {socks}개")
        if corrupted:
            meta_parts.append("타락")
        self.lbl_item_meta.setText("  |  ".join(meta_parts) if meta_parts else f"분류: {cat}")
        self.lbl_item_verdict.setText(str(gem_res.get("verdict_badge", "💎 젬 가이드")))
        self.lbl_req_warning.setVisible(False)

        stage_lbl = str(gem_res.get("stage_label", ""))
        if stage_lbl:
            self.lbl_item_context.setText(f"🎯 적용 구간: {stage_lbl}")
            self.lbl_item_context.setVisible(True)
        else:
            self.lbl_item_context.setVisible(False)

        rec_sup = list(gem_res.get("recommended_supports") or [])
        self.lbl_item_tip.setText(
            f"💡 추천 보조젬: {', '.join(rec_sup[:5])}" if rec_sup else ""
        )
        summary_lines = [str(x) for x in (gem_res.get("summary_lines") or []) if str(x).strip()]
        self.lbl_item_mods.setText("\n".join(summary_lines) if summary_lines else "-")

        self._last_item_eval = None
        self.btn_register_equipped.setEnabled(False)
        self.lbl_compare_head.setStyleSheet("color: #5FD3FF; font-weight: bold;")
        self.lbl_compare_head.setText(f"📍 장착 위치: {gem_res.get('where_to_socket', '-')}")
        self.lbl_compare_detail.setText(f"🔄 교체 안내: {gem_res.get('replace_target', '-')}")

        # 2) 인게임 오버레이 카드 즉시(0ms) 표시
        if self.guide_active and self.show_item_toast:
            self.toast_banner.show_gem_guide(
                gem_res,
                self._last_poe_rect,
                duration_ms=9000,
                price_line="💰 거래소 시세: 조회 중...",
            )

        # 3) 백그라운드 스레드에서 공식 거래소 시세 조회 시작
        self._start_async_gem_price_lookup(text, gem_res)
        if switch_page:
            self.switch_page(3, manual=False)
            if self._auto_switched_from_key is None and self._is_poe2_active_foreground():
                self._auto_switched_from_key = "I"

    def _start_async_gem_price_lookup(self, raw_text: str, gem_res: Dict[str, Any]) -> None:
        self._price_req_seq += 1
        req_id = self._price_req_seq
        self.lbl_price_summary.setText("💰 거래소 시세: 조회 중...")
        guide_path = self.store.data_dir / "skill_gem_guide.json"

        def _worker() -> None:
            try:
                from gem_trade_price import fetch_gem_trade_price  # type: ignore

                est = fetch_gem_trade_price(
                    raw_text=raw_text,
                    gem_info=gem_res,
                    guide_path=guide_path,
                )
                self.price_quote_ready.emit(req_id, est)
            except ImportError:
                self.price_quote_ready.emit(req_id, None)
            except Exception as exc:
                self.price_quote_ready.emit(req_id, {"error": str(exc)})

        threading.Thread(target=_worker, daemon=True).start()

    def _start_async_price_lookup(self, ev: ItemEvaluation, raw_text: str = "") -> None:
        self._price_req_seq += 1
        req_id = self._price_req_seq
        self.lbl_price_summary.setText("💰 거래소 시세: 조회 중...")

        def _worker() -> None:
            try:
                if self._price_client is None:
                    from trade_price import TradePriceClient  # type: ignore

                    self._price_client = TradePriceClient()
                quote = self._price_client.lookup(
                    ev.name,
                    ev.rarity,
                    ev.item_class,
                    ev.slot_key,
                    raw_text=raw_text,
                )
                self.price_quote_ready.emit(req_id, quote)
            except ImportError:
                self.price_quote_ready.emit(req_id, None)
            except Exception as exc:
                self.price_quote_ready.emit(req_id, {"error": str(exc)})

        threading.Thread(target=_worker, daemon=True).start()

    def _on_price_quote_ready(self, req_id: int, quote: Any) -> None:
        if req_id != self._price_req_seq:
            return
        if quote is None or (isinstance(quote, dict) and "error" in quote):
            self._current_trade_url = "https://poe2.kakaogames.com/trade/search/poe2"
            self.lbl_price_summary.setText("거래소 매물 없음 — 공식 거래소 버튼으로 확인")
            if self.toast_banner.isVisible():
                self.toast_banner.lbl_price.setVisible(False)
                self.toast_banner.adjustSize()
            if hasattr(self, "price_check_window") and self.price_check_window.isVisible():
                self.price_check_window.update_quote(None, "거래소 매물 없음 — 공식 거래소 버튼으로 확인")
            return

        found = bool(getattr(quote, "found", False))
        summary = (getattr(quote, "summary", "") or "").strip()
        trade_url = getattr(quote, "trade_url", "") or "https://poe2.kakaogames.com/trade/search/poe2"
        source = (getattr(quote, "source", "") or "").strip()
        self._current_trade_url = trade_url

        if not found and not summary:
            if source == "거래 비대상":
                self.lbl_price_summary.setText("상점 판매·분해 또는 직접 착용 대상")
            else:
                self.lbl_price_summary.setText("거래소 매물 없음 — 공식 거래소 버튼으로 확인")
            if self.toast_banner.isVisible():
                self.toast_banner.update_price_quote(quote, "")
            if hasattr(self, "price_check_window") and self.price_check_window.isVisible():
                self.price_check_window.update_quote(
                    quote,
                    "상점 판매·분해 또는 직접 착용 대상" if source == "거래 비대상" else "거래소 매물 없음 — 공식 거래소 버튼으로 확인",
                )
            return

        src_tag = f" ({source})" if source else ""
        self.lbl_price_summary.setText(f"💰 거래소 시세: {summary}{src_tag}")
        if self.toast_banner.isVisible():
            self.toast_banner.update_price_quote(quote, f"💰 거래소 시세: {summary}")
        if hasattr(self, "price_check_window") and self.price_check_window.isVisible():
            self.price_check_window.update_quote(quote, f"💰 {summary}{src_tag}")

    def _open_trade_url(self, url: Any = None) -> None:
        # QPushButton.clicked는 bool을 넘기므로 str일 때만 인자 URL을 우선 사용합니다.
        raw_url = (
            url
            if isinstance(url, str) and url.strip()
            else (self._current_trade_url or DEFAULT_KAKAO_TRADE_URL)
        )
        target = normalize_poe2_trade_url(raw_url, default_url=DEFAULT_KAKAO_TRADE_URL)
        if (
            os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen"
            or getattr(webbrowser.open, "__module__", "") == "unittest.mock"
        ):
            webbrowser.open(target)
            return
        open_trade_url_single_tab(target, default_url=DEFAULT_KAKAO_TRADE_URL)

    def _render_comparison_card(self, comp: Any) -> None:
        color = "#34D399" if comp.status == "upgrade" else ("#C8D3DF" if comp.status == "keep" else "#5FD3FF")
        self.lbl_compare_head.setStyleSheet(f"color: {color}; font-weight: bold;")
        self.lbl_compare_head.setText(comp.headline)
        self.lbl_compare_detail.setText(comp.detail)

    def _refresh_equipped_list(self) -> None:
        """장비 비교 탭 하단 '📌 등록된 내 현재 장비 현황' 9개 부위 2열 목록을 실시간 갱신합니다."""
        if not hasattr(self, "equipped_grid"):
            return
        while self.equipped_grid.count():
            item = self.equipped_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        slots = [
            ("bow", "활 (Bow)"),
            ("quiver", "화살통 (Quiver)"),
            ("helmet", "투구 (Helmet)"),
            ("body", "갑옷 (Body)"),
            ("gloves", "장갑 (Gloves)"),
            ("boots", "장화 (Boots)"),
            ("amulet", "목걸이 (Amulet)"),
            ("ring", "반지 (Ring)"),
            ("belt", "허리띠 (Belt)"),
        ]
        equipped_map: Dict[str, Any] = self.user_state.get("equipped_items", {}) or {}
        if hasattr(self, "in_app_equipment_view"):
            self.in_app_equipment_view.update_gear(level=self.current_level, equipped_items=equipped_map)
        # 등록된 부위를 먼저 위로, 미등록 부위를 뒤로 정렬
        ordered = sorted(slots, key=lambda pair: (0 if pair[0] in equipped_map else 1))

        for idx, (skey, slabel) in enumerate(ordered):
            rec = equipped_map.get(skey)
            cell = QtWidgets.QFrame()
            row = QtWidgets.QHBoxLayout(cell)
            row.setContentsMargins(10, 6, 8, 6)
            row.setSpacing(6)

            if isinstance(rec, dict):
                cell.setStyleSheet(
                    "QFrame { background-color: #102438; border: 1px solid #2A5070; border-radius: 7px; }"
                )
                rname = str(rec.get("name", "장비"))
                rscore = rec.get("score", 0)
                rgrade = rec.get("grade", "-")
                lbl = QtWidgets.QLabel(f"<b>{slabel}:</b> {rname} · {rscore}점 ({rgrade})")
                lbl.setStyleSheet("color: #E6F4FF; font-size: 11px; border: none; background: transparent;")
                lbl.setWordWrap(True)
                row.addWidget(lbl, 1)

                btn_del = QtWidgets.QPushButton("해제")
                btn_del.setFixedHeight(22)
                btn_del.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
                btn_del.setStyleSheet(
                    "QPushButton { background: #2D1820; color: #FCA5A5; border: 1px solid #7F1D1D; "
                    "border-radius: 4px; padding: 0px 7px; font-size: 10px; font-weight: bold; }"
                    "QPushButton:hover { background: #4C1D24; color: #FFFFFF; }"
                )
                btn_del.clicked.connect(lambda _=False, k=skey: self._unregister_equipped_slot(k))
                row.addWidget(btn_del)
            else:
                cell.setStyleSheet(
                    "QFrame { background-color: #0E1520; border: 1px solid #1C2A3B; border-radius: 7px; }"
                )
                lbl = QtWidgets.QLabel(f"{slabel}: 미등록")
                lbl.setStyleSheet("color: #64748B; font-size: 11px; border: none; background: transparent;")
                row.addWidget(lbl, 1)

            self.equipped_grid.addWidget(cell, idx // 2, idx % 2)
        self._refresh_level_buy_guide()

    def _refresh_level_buy_guide(self) -> None:
        if not hasattr(self, "lbl_level_buy_guide"):
            return
        profile = getattr(self, "_active_build_profile", None)
        if isinstance(profile, dict) and not profile.get("is_default", False):
            bname = str(profile.get("build_name", "커스텀 빌드")).strip()
            uniques_map = profile.get("recommended_uniques") or {}
            lines: List[str] = []
            for slot_k, entries in uniques_map.items():
                if not isinstance(entries, list):
                    continue
                for u in entries:
                    if isinstance(u, (list, tuple)) and len(u) >= 3:
                        lines.append(f"[{slot_k}] {u[1]} (Lv.{u[0]}+) {u[2]}")
            header = f"<b>{bname} Lv.{self.current_level} 장비 가이드</b>"
            body = "<br>".join(lines) if lines else "가져온 빌드의 부위별 핵심 옵션에 맞춰 레어 장비를 우선 맞추세요."
            self.lbl_level_buy_guide.setText(f"{header}<br>{body}")
            return

        eq_map: Dict[str, Any] = self.user_state.get("equipped_items", {}) or {}
        recs = build_level_buy_recommendations(self.current_level, eq_map)
        _, _, rng_lbl = nonoverlap_stage_bounds(self.current_level)
        if self.current_level >= 41:
            header = f"<b>현재 Lv.{self.current_level} ({rng_lbl}) 우선 확보 장비 기준</b>"
        else:
            header = f"<b>🛒 현재 Lv.{self.current_level} 기준 즉시 착용·구매 추천 장비</b>"
        body = "<br>".join(recs) if recs else "현재 레벨 맞춤 추천 항목 없음"
        self.lbl_level_buy_guide.setText(f"{header}<br>{body}")

    def _unregister_equipped_slot(self, slot_key: str) -> None:
        equipped_map = self.user_state.setdefault("equipped_items", {})
        if slot_key in equipped_map:
            equipped_map.pop(slot_key, None)
            save_user_state(self.user_state)
        self._refresh_equipped_list()

    def _register_current_as_equipped(self) -> None:
        if not self._last_item_eval or self._last_item_eval.slot_key == "unknown":
            return
        rec = item_eval_to_equipped_record(self._last_item_eval)
        self.user_state.setdefault("equipped_items", {})[rec["slot_key"]] = rec
        save_user_state(self.user_state)
        self.lbl_compare_head.setStyleSheet("color: #34D399; font-weight: bold;")
        self.lbl_compare_head.setText(f"✓ [{rec['slot_label_ko']}] 현재 장착 등록 완료 ({rec['score']}점)")
        self.lbl_compare_detail.setText(f"등록됨: {rec['name']} — 이제 같은 부위를 Ctrl+C하면 즉시 비교합니다.")
        self._refresh_equipped_list()

    def _on_toast_register_equipped(self) -> None:
        self._register_current_as_equipped()
        if self._last_item_eval and self.toast_banner.isVisible():
            self.toast_banner.lbl_compare_line.setText(
                f"✓ 내 [{self._last_item_eval.slot_label_ko}] 장비로 등록 완료 ({self._last_item_eval.score}점)"
            )
            self.toast_banner.lbl_detail.setText("이제 같은 부위 새 아이템에 Ctrl+C를 누르면 즉시 1:1 비교됩니다.")
            self.toast_banner.adjustSize()

    # ── POE2 창 감지 & 패시브 자동 감지 & 전역 단축키 ──────────────
    def _poll_poe2_window(self) -> None:
        info = find_poe2_window(exclude_hwnd=int(self.winId()))
        self._last_poe_rect = info
        in_preview = time.monotonic() < self._manual_preview_until

        if info is None:
            self.lbl_poe_dot.setText("● POE2 창 대기")
            self.lbl_poe_dot.setStyleSheet("color: #8BA1B9; font-size: 11px; padding: 6px 14px;")
            self._hide_all_ingame_overlays(keep_manual_preview=in_preview)
            self._handle_poe2_quest_inactive("POE2 창 대기")
            return
        if info.is_minimized:
            self.lbl_poe_dot.setText("● POE2 최소화")
            self.lbl_poe_dot.setStyleSheet("color: #E0B05C; font-size: 11px; padding: 6px 14px;")
            self._hide_all_ingame_overlays(keep_manual_preview=in_preview)
            self._handle_poe2_quest_inactive("POE2 창 최소화")
            return

        if not self._is_poe2_active_foreground():
            self.lbl_poe_dot.setText("● POE2 비활성")
            self.lbl_poe_dot.setStyleSheet("color: #E0B05C; font-size: 11px; padding: 6px 14px;")
            self._hide_all_ingame_overlays(keep_manual_preview=in_preview)
            self._handle_poe2_quest_inactive("POE2 창 비활성")
            return

        cur_hwnd = int(info.hwnd)
        if self._last_quest_hwnd and self._last_quest_hwnd != cur_hwnd:
            self._invalidate_town_goal("POE2 창 변경", bump_scene=True, reset_watcher=True)
        self._poe_was_active_for_quest = True
        self._last_quest_hwnd = cur_hwnd

        self.lbl_poe_dot.setText("● POE2 활성")
        self.lbl_poe_dot.setStyleSheet("color: #34D399; font-size: 11px; font-weight: bold; padding: 6px 14px;")
        if self.passive_canvas.isVisible():
            self.passive_canvas.sync_to_target_rect(info)
        if self.guide_active:
            self.tutorial_banner.restore_if_pending(info)
        self._sync_status_pill()

    def _poll_passive_tree_screen(self) -> None:
        if not self.guide_active or not (self.show_ingame_ui_overlays or self.show_passive_overlay):
            self._passive_hit_streak = 0
            self._passive_miss_streak = 0
            if self._passive_auto_opened and self.passive_canvas.isVisible():
                self._passive_auto_opened = False
                self.passive_canvas.close_overlay()
            return
        if self.passive_canvas.calibration_mode:
            return
        info = self._last_poe_rect
        if not info or info.is_minimized or not self._is_poe2_active_foreground():
            self._passive_hit_streak = 0
            self._passive_miss_streak += 1
            if self._passive_auto_opened and self.passive_canvas.isVisible():
                self._passive_auto_opened = False
                self.passive_canvas.close_overlay()
                self._return_to_dashboard_if_auto_switched(("P",))
            return

        passive_detected = (
            ("passive" in self._last_ui_headers.visible_panels)
            if has_ui_header_templates()
            else is_passive_tree_screen_open(info)
        )
        if passive_detected:
            self._passive_hit_streak += 1
            self._passive_miss_streak = 0
            if self._passive_hit_streak >= 2 and not self.passive_canvas.isVisible():
                self._passive_auto_opened = True
                self._passive_manual_open = False
                self.passive_canvas.open_overlay(info, calibrate=False)
                self.switch_page(2, manual=False)
                self._auto_switched_from_key = "P"
        else:
            self._passive_miss_streak += 1
            self._passive_hit_streak = 0
            if (
                self._passive_miss_streak >= 3
                and self._passive_auto_opened
                and not self._passive_manual_open
                and self.passive_canvas.isVisible()
            ):
                self._passive_auto_opened = False
                self.passive_canvas.close_overlay()
                self._return_to_dashboard_if_auto_switched(("P",))

    def _poll_hotkeys(self) -> None:
        poe_fg = bool(self._last_poe_rect and self._last_poe_rect.is_foreground)
        for key in self.hotkeys.poll_triggered():
            self._handle_hotkey(key, poe_fg=poe_fg)

    def _handle_hotkey(self, key: str, poe_fg: bool) -> None:
        allow_ingame_ui = bool(self.show_ingame_ui_overlays or self.show_passive_overlay)
        if key == "ALT+P":
            if self.guide_active and allow_ingame_ui:
                self.toggle_passive_calibration()
        elif key == "P":
            if self._skills_hotkey_open or self.skill_links_overlay.isVisible():
                self._skills_hotkey_open = False
                self.skill_links_overlay.hide()
            if self.passive_canvas.isVisible():
                self._passive_auto_opened = False
                self._passive_manual_open = False
                self.passive_canvas.close_overlay()
                self._return_to_dashboard_if_auto_switched(("P",))
            elif poe_fg and self.guide_active and allow_ingame_ui:
                self.toggle_passive_canvas()
                self.switch_page(2, manual=False)
                self._auto_switched_from_key = "P"
        elif key == "G":
            if poe_fg and self.guide_active and allow_ingame_ui:
                # 블라인드 토글 금지: 180ms 뒤 실제 화면 상단 배너 감시 1회를 앞당겨 싱크 뒤집힘 원천 차단
                QtCore.QTimer.singleShot(180, self._poll_ui_headers)
        elif key == "I":
            if poe_fg:
                if self.stack.currentIndex() == 3:
                    self._auto_switched_from_key = None
                    self.switch_page(0, manual=False)
                else:
                    self.switch_page(3, manual=False)
                    self._auto_switched_from_key = "I"
        elif key == "ESC":
            if self.toast_banner.isVisible():
                self.toast_banner.dismiss_by_user()
            if self._skills_hotkey_open or self.skill_links_overlay.isVisible():
                self._skills_hotkey_open = False
                self.skill_links_overlay.hide()
            if self.passive_canvas.isVisible():
                self._passive_auto_opened = False
                self._passive_manual_open = False
                self.passive_canvas.close_overlay()
            self._return_to_dashboard_if_auto_switched(("P", "I"))
        elif key == "F9":
            self.toggle_visibility()
        elif key == "F10":
            self.toggle_debug_overlay_visibility(from_hotkey=True)

    def toggle_debug_overlay_visibility(self, from_hotkey: bool = False) -> bool:
        from play_runtime.poe2_monster_debug_overlay import (
            DEBUG_OVERLAY_VISIBLE_FILE,
            toggle_debug_overlay_visible,
        )

        vis_path = (
            self.play_chat._debug_visible_path()
            if hasattr(self, "play_chat") and hasattr(self.play_chat, "_debug_visible_path")
            else DEBUG_OVERLAY_VISIBLE_FILE
        )
        new_vis = toggle_debug_overlay_visible(vis_path, debounce_sec=0.30 if from_hotkey else 0.0)
        if hasattr(self, "play_chat") and hasattr(self.play_chat, "_sync_debug_view_button"):
            self.play_chat._sync_debug_view_button()
        self._sync_tray_menu_states()
        return new_vis

    def toggle_passive_canvas(self) -> None:
        if self.passive_canvas.isVisible():
            self._passive_auto_opened = False
            self._passive_manual_open = False
            self.passive_canvas.close_overlay()
            self._return_to_dashboard_if_auto_switched(("P",))
        else:
            self._passive_auto_opened = False
            self._passive_manual_open = True
            self.passive_canvas.open_overlay(self._last_poe_rect, calibrate=False)

    def toggle_passive_calibration(self) -> None:
        if not self.passive_canvas.isVisible():
            self.passive_canvas.open_overlay(self._last_poe_rect, calibrate=True)
        elif self.passive_canvas.calibration_mode:
            self.passive_canvas.set_calibration_mode(False, save=True)
        else:
            self.passive_canvas.set_calibration_mode(True, save=False)

    def _on_passive_cal_saved(self, cal: Dict[str, Any]) -> None:
        self.user_state["passive_cal"] = cal
        save_user_state(self.user_state)

    def _on_zoom_factor_learned(self, zf: float) -> None:
        cal = self.user_state.setdefault("passive_cal", {"dx": 0.0, "dy": 0.0, "scale": 0.27})
        cal["zoom_factor"] = round(float(zf), 4)
        save_user_state(self.user_state)

    def toggle_visibility(self) -> None:
        if self.isVisible():
            self.hide()
        else:
            self.showNormal()
            self.activateWindow()

    # ── Windows 시스템 트레이 아이콘 & 메뉴 ────────────────────────
    def _setup_system_tray(self) -> None:
        icon = load_app_icon()
        self.setWindowIcon(icon)
        self.tray_icon = QtWidgets.QSystemTrayIcon(icon, self)
        self.tray_icon.setToolTip("POE2 가이드 컨트롤러 (클릭: 창 열기/숨김)")

        self.tray_menu = QtWidgets.QMenu()

        self.act_toggle_vis = self.tray_menu.addAction("컨트롤 창 열기 / 숨기기 (F9)")
        self.act_toggle_vis.triggered.connect(self.toggle_visibility)

        self.act_guide_active = self.tray_menu.addAction("▶ 게임 가이드 실행 중")
        self.act_guide_active.setCheckable(True)
        self.act_guide_active.setChecked(self.guide_active)
        self.act_guide_active.triggered.connect(self._on_tray_guide_toggled)

        self.act_passive_line = self.tray_menu.addAction("🗺️ 패시브 라인 열기 / 닫기 (P)")
        self.act_passive_line.triggered.connect(self.toggle_passive_canvas)

        self.act_passive_cal = self.tray_menu.addAction("🎯 패시브 좌표 맞추기 (Alt+P)")
        self.act_passive_cal.triggered.connect(self.toggle_passive_calibration)

        self.act_preview_tut = self.tray_menu.addAction("🔔 지역 튜토리얼 미리보기")
        self.act_preview_tut.triggered.connect(self.preview_zone_tutorial)

        self.act_debug_overlay_vis = self.tray_menu.addAction("👁️ 디버그 화면 표시 (F10)")
        self.act_debug_overlay_vis.setCheckable(True)
        self.act_debug_overlay_vis.setChecked(True)
        self.act_debug_overlay_vis.triggered.connect(lambda _=False: self.toggle_debug_overlay_visibility(from_hotkey=False))

        self.tray_menu.addSeparator()

        self.act_quit = self.tray_menu.addAction("종료")
        self.act_quit.triggered.connect(self.quit_app)

        self.tray_icon.setContextMenu(self.tray_menu)
        self.tray_icon.activated.connect(self._on_tray_activated)

        if QtWidgets.QSystemTrayIcon.isSystemTrayAvailable():
            self.tray_icon.show()

    def _sync_tray_menu_states(self) -> None:
        if hasattr(self, "act_guide_active"):
            self.act_guide_active.blockSignals(True)
            self.act_guide_active.setChecked(self.guide_active)
            self.act_guide_active.blockSignals(False)
        if hasattr(self, "act_debug_overlay_vis"):
            from play_runtime.poe2_monster_debug_overlay import (
                DEBUG_OVERLAY_VISIBLE_FILE,
                read_debug_overlay_visible,
            )

            vis_path = (
                self.play_chat._debug_visible_path()
                if hasattr(self, "play_chat") and hasattr(self.play_chat, "_debug_visible_path")
                else DEBUG_OVERLAY_VISIBLE_FILE
            )
            self.act_debug_overlay_vis.blockSignals(True)
            self.act_debug_overlay_vis.setChecked(read_debug_overlay_visible(vis_path))
            self.act_debug_overlay_vis.blockSignals(False)

    def _on_tray_activated(self, reason: QtWidgets.QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QtWidgets.QSystemTrayIcon.ActivationReason.Trigger,
            QtWidgets.QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.toggle_visibility()

    def _on_tray_guide_toggled(self, checked: bool) -> None:
        if checked != self.guide_active:
            self.toggle_guide_active()

    def hide_to_tray(self) -> None:
        self.hide()
        if (
            not self._shown_hide_notice
            and hasattr(self, "tray_icon")
            and self.tray_icon.isVisible()
        ):
            self._shown_hide_notice = True
            self.tray_icon.showMessage(
                "POE2 가이드 컨트롤러",
                "트레이로 숨겨졌습니다. 게임 위 튜토리얼 가이드는 계속 동작합니다.",
                QtWidgets.QSystemTrayIcon.MessageIcon.Information,
                3000,
            )

    def apply_native_icon(self) -> None:
        ico = find_app_icon_ico_path()
        if ico is not None:
            apply_win32_window_icon(int(self.winId()), ico)

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        self.apply_native_icon()

    def moveEvent(self, event: QtGui.QMoveEvent) -> None:
        super().moveEvent(event)
        if getattr(self, "_geom_restore_done", False) and not self.isMinimized():
            self._geom_save_timer.start(400)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        if getattr(self, "_geom_restore_done", False) and not self.isMinimized():
            self._geom_save_timer.start(400)

    def changeEvent(self, event: QtCore.QEvent) -> None:
        super().changeEvent(event)
        if (
            event.type() == QtCore.QEvent.Type.WindowStateChange
            and getattr(self, "_geom_restore_done", False)
            and not self.isMinimized()
        ):
            self._geom_save_timer.start(400)

    def quit_app(self) -> None:
        self._quitting = True
        self._save_window_geometry()
        if hasattr(self, "tray_icon"):
            self.tray_icon.hide()
        self.passive_canvas.close()
        self.toast_banner.close()
        if hasattr(self, "hover_eval_popup"):
            self.hover_eval_popup.close()
        if hasattr(self, "price_check_window"):
            self.price_check_window.close()
        self.tutorial_banner.close()
        self.status_pill.close()
        self.map_sync_banner.close()
        self.gem_cutting_overlay.close()
        self.skill_links_overlay.close()
        self.ai_direction_overlay.close()
        self.ai_direction_engine.stop()
        self.dubbing_engine.stop()
        self.minimap_stitcher.save_state()
        self.close()
        QtWidgets.QApplication.quit()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._save_window_geometry()
        if not self._quitting and hasattr(self, "tray_icon") and self.tray_icon.isVisible():
            event.ignore()
            self.hide_to_tray()
            return
        self._invalidate_town_goal("앱 종료", bump_scene=True, reset_watcher=False)
        self.learning_page.shutdown()
        if hasattr(self, "tray_icon"):
            self.tray_icon.hide()
        self.passive_canvas.close()
        self.toast_banner.close()
        if hasattr(self, "hover_eval_popup"):
            self.hover_eval_popup.close()
        if hasattr(self, "price_check_window"):
            self.price_check_window.close()
        self.tutorial_banner.close()
        self.status_pill.close()
        self.map_sync_banner.close()
        self.gem_cutting_overlay.close()
        self.skill_links_overlay.close()
        self.ai_direction_overlay.close()
        self.ai_direction_engine.stop()
        self.dubbing_engine.stop()
        self.minimap_stitcher.save_state()
        super().closeEvent(event)
