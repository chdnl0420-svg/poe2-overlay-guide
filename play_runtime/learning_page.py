import hashlib
from copy import deepcopy
from datetime import datetime
import importlib
import inspect
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
from threading import Event, Lock, Thread
import time
from typing import Callable

from PySide6 import QtCore, QtGui, QtWidgets
from . import learning_history
try:
    from .vision_passive_tree import format_passive_research_summary_line
except ImportError:
    def format_passive_research_summary_line(_root):
        return ""
try:
    from .vision_endgame_crafting import format_endgame_crafting_summary_line
except ImportError:
    def format_endgame_crafting_summary_line(_root):
        return ""
from .demo_speed import SpeedTimers

_PLAYBACK = ("vision_play",)
_VISION = ("vision_train", *_PLAYBACK)
_automatic_lock = Lock()
_log_lock = Lock()
_logger = logging.getLogger(__name__)
_MIDDLE_DOT_RE = re.compile(r"\s*[·•ㆍ・∙⋅]\s*")


def _clean_visible(text):
    return _MIDDLE_DOT_RE.sub(", ", str(text or ""))

_TONE_STYLES = {
    "idle": ("#17263b", "#d2e4f7", "#365273"),
    "live": ("#3a1925", "#ff9ca3", "#a1435a"),
    "cyan": ("#112e42", "#91e6ff", "#3480a8"),
    "mint": ("#0f332c", "#7df7d4", "#2e9178"),
    "warn": ("#352712", "#ffd778", "#966d28"),
    "error": ("#3a1925", "#ffa3aa", "#a1435a"),
}

_EXAM_COMPONENTS = (
    ("action", "행동", "40%", "ExamBarAction", "#67d8ff"),
    ("attack", "공격", "25%", "ExamBarAttack", "#5ef0c6"),
    ("dodge", "회피", "20%", "ExamBarDodge", "#4ae2d6"),
    ("aim", "조준", "15%", "ExamBarAim", "#7cb2ff"),
)


def _pill_qss(tone):
    bg, fg, border = _TONE_STYLES.get(tone, _TONE_STYLES["idle"])
    return (
        f"QLabel {{background:{bg}; color:{fg}; border:1px solid {border};"
        "border-radius:10px; padding:2px 9px; font-size:13px; font-weight:600;}"
    )


def _banner_qss(tone):
    bg, fg, border = _TONE_STYLES.get(tone, _TONE_STYLES["idle"])
    return (
        f"QFrame#VisionLockBox {{background:{bg}; border:1px solid {border};"
        f"border-left:3px solid {fg}; border-radius:8px;}}"
        f"QLabel {{background:transparent; border:none; border-radius:0px; color:{fg}; font-size:14px; font-weight:600;}}"
    )


class _HistoryModel(QtCore.QAbstractTableModel):
    def __init__(self, headers, parent):
        super().__init__(parent)
        self.headers = headers
        self.rows = []

    def rowCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QtCore.QModelIndex()):
        return len(self.headers)

    def headerData(self, section, orientation, role):
        if role == QtCore.Qt.DisplayRole and orientation == QtCore.Qt.Horizontal:
            return self.headers[section]

    def data(self, index, role):
        if index.isValid():
            if role == QtCore.Qt.DisplayRole:
                return self.rows[index.row()][index.column()]
            if role == QtCore.Qt.TextAlignmentRole:
                return QtCore.Qt.AlignCenter

    def replace(self, rows):
        if rows != self.rows:
            self.beginResetModel()
            self.rows = rows
            self.endResetModel()


_RECORDING_STATUS_TOOLTIP = (
    "60초 동안 입력이나 활동이 없으면 유휴 일시 정지됩니다. "
    "창 이탈, 6버튼 Esc 일시정지 메뉴, 로그인 화면, 화면 지연 시에만 보호 대기하며 인게임 UI는 끊김 없이 녹화합니다.\n"
    "마우스 UI와 패널 활동은 필드 프레임, 활동, 활동 UI, 별도 UI로 각각 따로 표시합니다(중복 가능, 합산 안 함).\n"
    "이번 활성은 이번 녹화의 순 활동 시간이며, 필드 누적은 기존 필드 기록 합계입니다."
)
_PAUSE_REASON_MESSAGES = {
    "idle": "60초 무활동 대기 (입력 시 자동 재개)",
    "unsafe_screen": "보호 화면 감지, 일시정지 메뉴 또는 로그인 화면 대기",
    "menu_or_edit": "메뉴 및 채팅 보호 대기",
    "frame_timeout": "화면 수신 지연 대기",
}


def _nonneg_int(value):
    return value if type(value) is int and value >= 0 else 0


def _nonneg_seconds(value):
    if type(value) in (int, float) and math.isfinite(value) and value >= 0:
        return round(float(value), 3)
    return 0.0


class _Progress:
    def __init__(self, now):
        self.started = self.changed = now
        self.frames = 0
        self.ui_frames = 0
        self.activity_frames = 0
        self.activity_ui_frames = 0
        self.observation_frames = 0
        self.ui_only = False
        self.live = False

    def read(self, state, now):
        frames = _nonneg_int(state.get("frames", 0))
        ui_frames = _nonneg_int(state.get("ui_frames", 0))
        activity_frames = _nonneg_int(state.get("activity_frames", 0))
        activity_ui_frames = _nonneg_int(state.get("activity_ui_frames", 0))
        observation_frames = _nonneg_int(state.get("observation_frames", 0))
        frames_inc = frames > self.frames
        ui_inc = ui_frames > self.ui_frames
        activity_inc = activity_frames > self.activity_frames
        activity_ui_inc = activity_ui_frames > self.activity_ui_frames
        obs_inc = observation_frames > self.observation_frames
        any_inc = frames_inc or ui_inc or activity_inc or activity_ui_inc or obs_inc
        if (
            frames != self.frames
            or ui_frames != self.ui_frames
            or activity_frames != self.activity_frames
            or activity_ui_frames != self.activity_ui_frames
            or observation_frames != self.observation_frames
        ):
            self.ui_only = (ui_inc or activity_ui_inc) and not frames_inc
            self.live = any_inc
            self.frames = frames
            self.ui_frames = ui_frames
            self.activity_frames = activity_frames
            self.activity_ui_frames = activity_ui_frames
            self.observation_frames = observation_frames
            if any_inc:
                self.changed = now
        elapsed = max(0, int(now - self.started))
        detail = f"경과 {elapsed // 60:02}:{elapsed % 60:02}"
        running = bool(state.get("running"))
        stage = state.get("stage")
        reason = state.get("reason")
        paused = stage == "paused" or reason == "focus_lost"
        waiting = stage == "waiting"
        gap = now - self.changed
        if not running:
            title = "녹화 종료"
        elif paused:
            self.changed = now
            title = "게임 화면 전환 확인 중" if reason == "rearming" else "일시 정지"
        elif waiting:
            self.changed = now
            title = "녹화 재개 대기"
        elif gap > 2:
            detail += f", 프레임 변화 없음 {gap:.1f}초"
            title = "진행 멈춤"
        elif self.live:
            if self.ui_only:
                return "UI 녹화 중", detail
            return "녹화 중", detail
        else:
            title = "시작 중"
        self.live = False
        return title, detail


class _RecorderBadge(QtWidgets.QLabel):
    def __init__(self, parent):
        qt = QtCore.Qt
        super().__init__(parent, qt.Tool | qt.FramelessWindowHint | qt.WindowStaysOnTopHint
                         | qt.WindowDoesNotAcceptFocus | qt.WindowTransparentForInput)
        self.setAttribute(qt.WA_ShowWithoutActivating)
        self.setAttribute(qt.WA_TransparentForMouseEvents)
        self.setFocusPolicy(qt.NoFocus)
        self.setStyleSheet(
            "QLabel {background:#0c1522; color:#f5faff; border:1px solid #385f8a;"
            "border-radius:10px; padding:6px 12px; font-size:14px; font-weight:600;}"
        )

    def present(self, target, title, counts, color):
        import ctypes
        from ctypes import wintypes
        from .demo_recording import _client, _target
        if _target(target) != target:
            self.hide()
            return
        x, y, width, height = _client(target[0])
        self.setText(f'<span style="color:{color}">{_clean_visible(title)}</span>  {_clean_visible(counts)}')
        self.adjustSize()
        user = ctypes.windll.user32
        handle = wintypes.HWND(int(self.winId()))
        style = user.GetWindowLongW(handle, -20)
        if not style & 0x08000000:  # WS_EX_NOACTIVATE
            user.SetWindowLongW(handle, -20, style | 0x08000000)
        rect = wintypes.RECT()
        if (not user.GetWindowLongW(handle, -20) & 0x08000000
                or not user.GetWindowRect(handle, ctypes.byref(rect))
                or rect.right - rect.left + 24 > width or rect.bottom - rect.top + 24 > height
                or user.GetForegroundWindow() != target[0]
                or not user.SetWindowPos(handle, wintypes.HWND(-1),
                                         x + (width - (rect.right - rect.left)) // 2,
                                         y + height - (rect.bottom - rect.top) - 12,
                                         0, 0, 0x0011)):  # NOSIZE | NOACTIVATE
            self.hide()
            return
        if not self.isVisible():
            self.show()


class _CollapsibleSection(QtWidgets.QFrame):
    def __init__(self, title, subtitle="", parent=None, expanded=False, compact=False):
        super().__init__(parent)
        self.setObjectName("CompactCollapsible" if compact else "CollapsibleCard")
        self._expanded = bool(expanded)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.toggle_btn = QtWidgets.QPushButton()
        self.toggle_btn.setObjectName("CompactCollapsibleHeader" if compact else "CollapsibleHeader")
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setChecked(self._expanded)
        self.toggle_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.toggle_btn.setMinimumHeight(30 if compact else 44)
        self.toggle_btn.clicked.connect(self.set_expanded)
        head = QtWidgets.QHBoxLayout(self.toggle_btn)
        if compact:
            head.setContentsMargins(10, 3, 10, 3)
            head.setSpacing(6)
        else:
            head.setContentsMargins(16, 10, 16, 10)
            head.setSpacing(10)

        self._chevron = QtWidgets.QLabel("▾" if self._expanded else "▸")
        self._chevron.setObjectName("CompactCollapsibleChevron" if compact else "CollapsibleChevron")
        self._chevron.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        head.addWidget(self._chevron)

        title_lbl = QtWidgets.QLabel(title)
        title_lbl.setObjectName("CompactCollapsibleTitle" if compact else "CollapsibleTitle")
        title_lbl.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        head.addWidget(title_lbl)

        self._subtitle = QtWidgets.QLabel(subtitle)
        self._subtitle.setObjectName("CompactCollapsibleSub" if compact else "CollapsibleSub")
        self._subtitle.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self._subtitle.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        head.addWidget(self._subtitle, 1)

        self._badge = QtWidgets.QLabel("")
        self._badge.setStyleSheet(_pill_qss("cyan"))
        self._badge.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self._badge.hide()
        head.addWidget(self._badge)
        outer.addWidget(self.toggle_btn)

        self._container = QtWidgets.QWidget()
        self._container.setObjectName("CollapsibleBody")
        self.content_layout = QtWidgets.QVBoxLayout(self._container)
        if compact:
            self.content_layout.setContentsMargins(10, 2, 10, 8)
            self.content_layout.setSpacing(6)
        else:
            self.content_layout.setContentsMargins(16, 6, 16, 16)
            self.content_layout.setSpacing(12)
        outer.addWidget(self._container)

        self._anim = QtCore.QPropertyAnimation(self._container, b"maximumHeight", self)
        self._anim.setDuration(180)
        self._anim.setEasingCurve(QtCore.QEasingCurve.OutCubic)
        self._anim.finished.connect(self._finish_anim)

        if not self._expanded:
            self._container.setMaximumHeight(0)
            self._container.setVisible(False)

    def set_subtitle(self, text):
        self._subtitle.setText(text)

    def set_badge(self, text, tone="cyan"):
        self._badge.setText(text)
        if text:
            self._badge.setStyleSheet(_pill_qss(tone))
        self._badge.setVisible(bool(text))

    def set_expanded(self, expanded, *, animate=True):
        expanded = bool(expanded)
        if expanded == self._expanded:
            self.toggle_btn.setChecked(expanded)
            return
        self._expanded = expanded
        self.toggle_btn.setChecked(expanded)
        self._chevron.setText("▾" if expanded else "▸")
        self._anim.stop()
        if expanded:
            self._container.setVisible(True)
            self._container.setMaximumHeight(16777215)
            target = max(1, self._container.sizeHint().height())
            if animate and self.isVisible():
                self._container.setMaximumHeight(0)
                self._anim.setStartValue(0)
                self._anim.setEndValue(target)
                self._anim.start()
            else:
                self._container.setMaximumHeight(16777215)
        else:
            current = self._container.height()
            if animate and self.isVisible() and current > 0:
                self._anim.setStartValue(current)
                self._anim.setEndValue(0)
                self._anim.start()
            else:
                self._container.setMaximumHeight(0)
                self._container.setVisible(False)

    def _finish_anim(self):
        if self._expanded:
            self._container.setMaximumHeight(16777215)
        else:
            self._container.setVisible(False)

    def stop_animation(self):
        self._anim.stop()


_PERFORMANCE_AXES = {
    "route_rl": "경로·탐험", "combat_rl": "전투·생존",
    "atlas_loop_rl": "맵·퀘스트 순환", "trade_craft_rl": "거래·제작",
    "build_research_rl": "빌드 연구",
}
_VERDICTS = {
    "insufficient": "표본 부족", "baseline": "첫 평가", "improved": "향상",
    "regressed": "하락", "inconclusive": "판단 보류",
}


def _performance_metadata(raw, *, axis=False):
    result = {}
    for key in (("conditions_id", "policy_id") if axis else ("exam_id", "conditions_id", "policy_id")):
        value = raw.get(key)
        if axis:
            if isinstance(value, str) and re.fullmatch(r"[a-fA-F0-9]{16,64}", value):
                result[key] = value
            continue
        if (isinstance(value, str) and len(value) <= 128
                and re.fullmatch(r"(?:(?:exam|cond|conditions|policy|sha256)[_:-][a-zA-Z0-9_-]+|[a-fA-F0-9-]+)", value)
                and not re.search(r"secret|password|token|api[_-]?key|sk-|gh[pousr]_|github_pat_|AIza|AKIA|bearer", value, re.I)):
            result[key] = value
    for key in (("compared_at",) if axis else ("evaluated_at", "compared_at")):
        value = raw.get(key)
        if value is None and key == "compared_at" and key in raw:
            result[key] = None
        elif isinstance(value, str) and re.fullmatch(r"[0-9T Z:+.-]{16,40}", value):
            try:
                datetime.fromisoformat(value)
            except ValueError:
                continue
            result[key] = value
    return result


def _performance_summary(raw):
    if (not isinstance(raw, dict) or type(raw.get("version")) is not int or raw["version"] != 1
            or raw.get("minimum_samples") != 20 or not isinstance(raw.get("axes"), dict)):
        return {}
    result = dict(version=1, minimum_samples=20, axes={}, **_performance_metadata(raw))
    for axis in _PERFORMANCE_AXES:
        source = raw["axes"].get(axis)
        if not isinstance(source, dict):
            continue
        row = {k: source.get(k) for k in ("samples", "successes", "failures", "unknown", "pending")}
        if any(type(n) is not int or not 0 <= n < 2**63 for n in row.values()):
            continue
        confirmed = row["successes"] + row["failures"]
        if row["samples"] != confirmed + row["unknown"] + row["pending"]:
            continue
        verdict = source.get("verdict")
        if not isinstance(verdict, str) or verdict not in _VERDICTS:
            verdict = "inconclusive"
        for key in ("score", "ci_low", "ci_high", "delta", "score_min", "score_max"):
            n = source.get(key)
            lower = -100 if key == "delta" else 0
            row[key] = n if type(n) in (int, float) and lower <= n <= 100 else None
        if not confirmed or row["score"] is None:
            row.update(score=None, ci_low=None, ci_high=None, score_min=None, score_max=None)
        for lower, upper in (("ci_low", "ci_high"), ("score_min", "score_max")):
            if (row[lower] is None or row[upper] is None
                    or not row[lower] <= row["score"] <= row[upper]):
                row[lower] = row[upper] = None
        if confirmed < 20 or row["score"] is None or verdict == "insufficient":
            row["delta"] = None
            verdict = "insufficient"
        elif verdict == "baseline":
            row["delta"] = None
        elif verdict in ("improved", "regressed") and (
                row["delta"] is None or row["delta"] * (1 if verdict == "improved" else -1) <= 0):
            verdict = "inconclusive"
        if verdict == "improved" and (row["unknown"] or row["pending"]):
            verdict = "inconclusive"
        row.update(_performance_metadata(source, axis=True))
        row["verdict"] = verdict
        result["axes"][axis] = row
    return result


class LearningPage(QtWidgets.QWidget):
    judge_progress = QtCore.Signal(str)
    history_ready = QtCore.Signal(int, object)
    progress = QtCore.Signal(str)
    finished = QtCore.Signal(str, object)
    upload_progress = QtCore.Signal(dict)
    _run_progress = QtCore.Signal(int, str)
    _run_finished = QtCore.Signal(int, str, object)

    def __init__(self, block_play: Callable[[], bool], root=None, *, require_review=False):
        super().__init__()
        self._require_review = require_review
        self.root = (Path(root) if root is not None else
                     Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData/Local") / "Poe2Guide/training")
        self.block_play = block_play
        self.recorder = None
        self._recording = False
        self._upload_job_seq = 0
        self._badge = self._target = None
        self._closing = False
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.shutdown)
        self._job = None
        self._review_active = False
        self._worker = None
        self._run_id = 0
        self._active_run_id = 0
        self._cancel = Event()
        self._play_mode = None
        self._play_practice = False
        self._consumed_mcp_requests = []
        self._consumed_mcp_request_set = set()
        self._saved = {}
        self._saved_seconds = 0.0
        self._stop_generation = 0
        self._folders = ()
        self._seconds = 0.0
        self._last_recorded_seconds = 0.0
        self._active_seconds = 0.0
        self._frames = 0
        self._events = 0
        self._ui_frames = 0
        self._observation_frames = 0
        self._activity_frames = 0
        self._activity_ui_frames = 0
        self._has_recording_state = False
        self._counts = self._format_counts()
        self._marker = self.root / "vision_auto.enabled"
        self._attempt = self.root / "vision_attempt.json"
        self._stopped_file = self.root / "vision_stopped.json"
        self._auto_job = False
        self._teacher_marker = self.root / "demo_teacher.enabled"
        self._judge_marker = self.root / "vision_judge.enabled"
        self._judge_cancel = Event()
        self._busy_at = self._retry_at = 0
        self._retry_snapshot = None
        self._active_snapshot = None
        self._stopped_snapshot = None
        self._stopped_pending = None
        self._last_learning_error = ""
        self._last_recording_error = ""
        self._last_learning_stop_result = None
        self._last_recording_stop_result = None
        self._update_pause_active = False
        self._update_pause_until = 0.0
        self._update_pause_ttl = self._UPDATE_PAUSE_TTL_SEC
        self._tries = 0
        self._attempted = False
        self._exam_bars = {}
        self._exam_bar_anims = []
        self.speed = SpeedTimers(self.root)
        self._ensure_enabled_markers()
        self._load_stopped_state()

        self.setObjectName("LearningPage")
        self.setStyleSheet("""
            #LearningPage {
                background:#080e17;
                font-family:"Malgun Gothic", "Segoe UI", sans-serif;
            }
            #LearningPage QLabel {
                color:#dbe9f9;
                font-size:14px;
                background:transparent;
            }
            #LearningPage QLabel#Title {
                font-size:22px;
                font-weight:700;
                color:#f7fbff;
            }
            #LearningPage QLabel#Subtitle {
                color:#c7daf0;
                font-size:13px;
            }
            #LearningPage QLabel#CardTitle {
                font-size:16px;
                font-weight:700;
                color:#f5faff;
            }
            #LearningPage QLabel#CardTitleCyan {
                font-size:16px;
                font-weight:700;
                color:#96e8ff;
            }
            #LearningPage QLabel#SectionEyebrow {
                font-size:13px;
                font-weight:700;
                color:#c4d8ee;
            }
            #LearningPage QLabel#MutedNote {
                color:#c4d8ee;
                font-size:13px;
            }
            #LearningPage QLabel#CountsStrip {
                color:#c7ecff;
                font-size:14px;
                font-weight:600;
                background:#0b1522;
                border:1px solid #243e5c;
                border-radius:8px;
                padding:8px 12px;
            }
            #LearningPage QLabel#OperationText {
                color:#f5faff;
                font-size:15px;
                font-weight:700;
            }
            #LearningPage QLabel#KpiLabel {
                color:#c2d6ec;
                font-size:13px;
                font-weight:600;
            }
            #LearningPage QLabel#KpiHeroValue {
                color:#91e6ff;
                font-size:20px;
                font-weight:700;
            }
            #LearningPage QLabel#KpiValue {
                color:#f7fbff;
                font-size:18px;
                font-weight:700;
            }
            #LearningPage QLabel#KpiValueMint {
                color:#7af7d3;
                font-size:18px;
                font-weight:700;
            }
            #LearningPage QLabel#KpiSub {
                color:#bfd3e9;
                font-size:13px;
            }
            #LearningPage QLabel#ExamScoreHero {
                color:#f7fbff;
                font-size:28px;
                font-weight:700;
            }
            #LearningPage QLabel#ExamScoreUnit {
                color:#c2d6ec;
                font-size:13px;
                font-weight:600;
                padding-bottom:3px;
            }
            #LearningPage QLabel#ExamBarName {
                color:#f0f7ff;
                font-size:14px;
                font-weight:600;
            }
            #LearningPage QLabel#ExamBarWeight {
                color:#bfd3e9;
                font-size:13px;
            }
            #LearningPage QLabel#ExamBarVal {
                color:#f7fbff;
                font-size:14px;
                font-weight:700;
            }
            #LearningPage QLabel#ExamLogBox, #LearningPage QLabel#ResultBox {
                background:#0a131f;
                color:#d4e4f7;
                border:1px solid #243b57;
                border-radius:8px;
                padding:10px 12px;
                font-size:14px;
            }
            #LearningPage QLabel#ExamHistoryDetail {
                background:transparent;
                color:#d4e4f7;
                border:none;
                border-top:1px solid #1e334d;
                padding:6px 2px 2px 2px;
                font-size:13px;
            }
            #LearningPage QLabel#AutoHistoryBox {
                background:#0a131f;
                color:#cfe1f5;
                border:1px solid #243b57;
                border-radius:8px;
                padding:10px 12px;
                font-size:14px;
            }
            #LearningPage QLabel#MetricsStrip {
                color:#cfe1f5;
                font-size:14px;
            }
            #LearningPage QLabel#VisionStatusText {
                color:#f2f8ff;
                font-size:15px;
                font-weight:700;
            }
            #LearningPage QLabel#InlineStatus {
                color:#c6dcf2;
                font-size:14px;
            }
            #LearningPage QFrame#DashCard {
                background:#0f1826;
                border:1px solid #243a56;
                border-radius:12px;
            }
            #LearningPage QFrame#SubPanel {
                background:#0b1320;
                border:1px solid #203652;
                border-radius:10px;
            }
            #LearningPage QFrame#PrivacyNotice {
                background:#0e1928;
                border:1px solid #325070;
                border-left:3px solid #6bd4ff;
                border-radius:8px;
            }
            #LearningPage QFrame#ApiCostNotice {
                background:#1c1a14;
                border:1px solid #5d4d2a;
                border-left:3px solid #ffc957;
                border-radius:8px;
            }
            #LearningPage QFrame#MetricTile {
                background:#0b1420;
                border:1px solid #213650;
                border-radius:10px;
            }
            #LearningPage QFrame#MetricTileHero {
                background:qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #0f243a, stop:1 #0b1829);
                border:1px solid #326690;
                border-radius:10px;
            }
            #LearningPage QFrame#CollapsibleCard {
                background:#0e1725;
                border:1px solid #243a56;
                border-radius:12px;
            }
            #LearningPage QFrame#CompactCollapsible {
                background:#0a131f;
                border:1px solid #243b57;
                border-radius:8px;
            }
            #LearningPage QPushButton#CollapsibleHeader {
                background:transparent;
                border:none;
                border-radius:11px;
                padding:0;
                text-align:left;
            }
            #LearningPage QPushButton#CollapsibleHeader:hover {
                background:#15253a;
            }
            #LearningPage QPushButton#CompactCollapsibleHeader {
                background:transparent;
                border:none;
                border-radius:7px;
                padding:0;
                text-align:left;
            }
            #LearningPage QPushButton#CompactCollapsibleHeader:hover {
                background:#15253a;
            }
            #LearningPage QLabel#CollapsibleChevron {
                color:#91e6ff;
                font-size:15px;
                font-weight:700;
            }
            #LearningPage QLabel#CompactCollapsibleChevron {
                color:#91e6ff;
                font-size:13px;
                font-weight:700;
            }
            #LearningPage QLabel#CollapsibleTitle {
                color:#f5faff;
                font-size:16px;
                font-weight:700;
            }
            #LearningPage QLabel#CompactCollapsibleTitle {
                color:#f0f7ff;
                font-size:13px;
                font-weight:700;
            }
            #LearningPage QLabel#CollapsibleSub {
                color:#bfd3e9;
                font-size:14px;
            }
            #LearningPage QLabel#CompactCollapsibleSub {
                color:#bfd3e9;
                font-size:13px;
            }
            #LearningPage QWidget#CollapsibleBody {
                background:transparent;
            }
            #LearningPage QPushButton {
                background:#182a42;
                color:#f0f7ff;
                border:1px solid #355478;
                border-radius:8px;
                padding:6px 14px;
                font-size:14px;
                font-weight:600;
            }
            #LearningPage QPushButton:hover {
                background:#223c5e;
                border-color:#5382b3;
                color:#ffffff;
            }
            #LearningPage QPushButton:pressed {
                background:#132236;
            }
            #LearningPage QPushButton:disabled {
                color:#b8cce2;
                background:#141f2e;
                border:1px solid #2b4059;
            }
            #LearningPage QPushButton#PrimaryBtn {
                background:qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #52ccff, stop:1 #7fe7ff);
                color:#051320;
                border:none;
                padding:6px 15px;
                font-size:14px;
                font-weight:600;
            }
            #LearningPage QPushButton#PrimaryBtn:hover {
                background:qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #74d7ff, stop:1 #a1f0ff);
            }
            #LearningPage QPushButton#PrimaryBtn:disabled {
                background:#162434;
                color:#bed3e8;
                border:1px solid #2f4863;
            }
            #LearningPage QPushButton#MintBtn {
                background:qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #2fd4a8, stop:1 #6af2cb);
                color:#041a14;
                border:none;
                padding:6px 15px;
                font-size:14px;
                font-weight:600;
            }
            #LearningPage QPushButton#MintBtn:hover {
                background:qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #4ae0b9, stop:1 #8cf8d8);
            }
            #LearningPage QPushButton#MintBtn:disabled {
                background:#15252d;
                color:#b8d8d0;
                border:1px solid #2c4a4b;
            }
            #LearningPage QPushButton#DangerBtn {
                background:#381a28;
                color:#ffb8bf;
                border:1px solid #8f3e55;
                padding:6px 14px;
                font-size:14px;
                font-weight:600;
            }
            #LearningPage QPushButton#DangerBtn:hover {
                background:#4a2235;
                border-color:#b8516e;
                color:#ffd8dc;
            }
            #LearningPage QPushButton#DangerBtn:disabled {
                background:#1f1c27;
                color:#d1bcc4;
                border:1px solid #403446;
            }
            #LearningPage QPushButton#Folder {
                background:#132338;
                color:#91e6ff;
                border:1px solid #2d4c6e;
                border-radius:8px;
                padding:6px 13px;
                font-size:14px;
                font-weight:600;
            }
            #LearningPage QPushButton#Folder:hover {
                background:#1c3350;
                border-color:#4b89b8;
                color:#c2f1ff;
            }
            #LearningPage QPushButton#Folder:disabled {
                background:#141f2e;
                color:#b8cce2;
                border:1px solid #2b4059;
            }
            #LearningPage QPushButton#CompactBtn {
                padding:5px 12px;
                font-size:14px;
                font-weight:600;
                border-radius:7px;
            }
            #LearningPage QCheckBox {
                color:#eff7ff;
                font-size:14px;
                font-weight:600;
                spacing:9px;
            }
            #LearningPage QCheckBox:disabled {
                color:#b2c6dc;
            }
            #LearningPage QCheckBox::indicator {
                width:17px;
                height:17px;
                border-radius:4px;
                border:1px solid #486d96;
                background:#0b1523;
            }
            #LearningPage QCheckBox::indicator:hover {
                border-color:#7be0ff;
            }
            #LearningPage QCheckBox::indicator:checked {
                background:#42e3b8;
                border:1px solid #76f7d3;
            }
            #LearningPage QCheckBox::indicator:disabled:unchecked {
                background:#141f2e;
                border-color:#384f6b;
            }
            #LearningPage QProgressBar {
                background:#0a131f;
                border:1px solid #233b57;
                border-radius:5px;
                min-height:10px;
                max-height:10px;
            }
            #LearningPage QProgressBar#ExamBarAction::chunk {
                background:qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #2ea9e8, stop:1 #74e0ff);
                border-radius:4px;
            }
            #LearningPage QProgressBar#ExamBarAttack::chunk {
                background:qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #18b88e, stop:1 #5ef0c6);
                border-radius:4px;
            }
            #LearningPage QProgressBar#ExamBarDodge::chunk {
                background:qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #15a8b8, stop:1 #52e8dc);
                border-radius:4px;
            }
            #LearningPage QProgressBar#ExamBarAim::chunk {
                background:qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #4e88eb, stop:1 #80c2ff);
                border-radius:4px;
            }
            #LearningPage QScrollBar:vertical {
                background:#080e17;
                width:9px;
                margin:2px;
                border-radius:4px;
            }
            #LearningPage QScrollBar::handle:vertical {
                background:#2a4566;
                min-height:28px;
                border-radius:4px;
            }
            #LearningPage QScrollBar::handle:vertical:hover {
                background:#406896;
            }
            #LearningPage QScrollBar::add-line:vertical,
            #LearningPage QScrollBar::sub-line:vertical {
                height:0;
            }
        """)

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setStyleSheet("QScrollArea, QWidget#LearningBody {background:#080e17;}")
        outer.addWidget(scroll)

        body = QtWidgets.QWidget()
        body.setObjectName("LearningBody")
        scroll.setWidget(body)
        layout = QtWidgets.QVBoxLayout(body)
        layout.setSizeConstraint(QtWidgets.QLayout.SetMinimumSize)
        layout.setContentsMargins(16, 10, 16, 16)
        layout.setSpacing(8)

        self._build_header(layout)
        self._build_controls_card(layout)
        self._build_performance_panel(layout)
        self._build_hidden_controls()
        self._history_ui(layout)

        self._startup_trace("lp_step=auto_log")
        self._auto_log()
        self._auto_timer = QtCore.QTimer(self)
        self._auto_timer.timeout.connect(self._auto_tick)

        self._retrain_timer = QtCore.QTimer(self)
        self._retrain_timer.timeout.connect(self._refresh_full_retrain_progress)

        self._model_sync_timer = QtCore.QTimer(self)
        self._model_sync_timer.timeout.connect(self._scheduled_sync_models_async)
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            import random as _random
            QtCore.QTimer.singleShot(1200, self._startup_sync_async)
            self._model_sync_timer.start(int((600.0 + _random.uniform(10.0, 60.0)) * 1000))

        self._startup_trace("lp_step=refresh_exam")
        self._refresh_exam()
        self._escape_timer = QtCore.QTimer(self)
        self._escape_timer.timeout.connect(self._check_escape)

        self.progress.connect(self._progress, QtCore.Qt.QueuedConnection)
        self.finished.connect(self._done, QtCore.Qt.QueuedConnection)
        self.upload_progress.connect(self._on_upload_progress, QtCore.Qt.QueuedConnection)
        self._run_progress.connect(self._on_run_progress, QtCore.Qt.QueuedConnection)
        self._run_finished.connect(self._on_run_finished, QtCore.Qt.QueuedConnection)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._poll)
        self._startup_trace("lp_step=sync")
        self._sync()
        self._startup_trace("lp_step=done")

    @staticmethod
    def _startup_trace(message: str) -> None:
        try:
            main_mod = sys.modules.get("__main__") or sys.modules.get("main")
            fn = getattr(main_mod, "_append_startup_log", None)
            if callable(fn):
                fn(message)
        except Exception:
            pass

    def _plain_label(self, text, object_name=None, wrap=True):
        widget = QtWidgets.QLabel(text)
        widget.setTextFormat(QtCore.Qt.PlainText)
        widget.setWordWrap(wrap)
        if object_name:
            widget.setObjectName(object_name)
        return widget

    def _ensure_enabled_markers(self):
        for marker in (self._teacher_marker, self._marker, self._judge_marker):
            try:
                marker.unlink(missing_ok=True)
            except OSError as exc:
                _logger.warning("legacy marker cleanup failed: %s (%s)", marker.name, exc)

    def _build_header(self, layout):
        top = QtWidgets.QHBoxLayout()
        top.setSpacing(10)
        top.addWidget(self._plain_label("학습", "Title", wrap=False))
        top.addStretch()
        layout.addLayout(top)

    def _build_performance_panel(self, layout):
        panel = self._performance_panel = QtWidgets.QFrame()
        panel.setObjectName("DashCard")
        grid = QtWidgets.QGridLayout(panel)
        grid.setContentsMargins(14, 8, 14, 8)
        grid.setVerticalSpacing(3)
        grid.setHorizontalSpacing(9)
        self._performance_rows = {}
        for i, (key, name) in enumerate([("", "실전 점수"), *_PERFORMANCE_AXES.items()]):
            cells = []
            for col, title in enumerate((name, "점수", "성공/확정", "전체", "미확인", "대기", "확정 95% 신뢰구간", "이전 대비")):
                label = self._plain_label(title if not i or not col else "", "", wrap=False)
                label.setStyleSheet("color:#65e6ff;font-weight:600;" if col == 1 or not (i or col)
                                    else "color:#dce8fa;" if i else "color:#a5b8cd;")
                grid.addWidget(label, i, col)
                if col:
                    cells.append(label)
            if i:
                self._performance_rows[key] = cells
        self._performance_meta = self._plain_label("", "MutedNote", wrap=False)
        grid.addWidget(self._performance_meta, grid.rowCount(), 0, 1, 8)
        layout.addWidget(panel)
        self._refresh_performance()
        self._performance_timer = QtCore.QTimer(self)
        self._performance_timer.timeout.connect(self._refresh_performance)
        self._performance_timer.start(10000)

    def _refresh_performance(self):
        summary = {}
        self._performance_exam = summary
        stamp = summary.get("evaluated_at")
        when = "데이터 대기"
        if stamp and any(row["samples"] for row in summary["axes"].values()):
            when = "평가 " + datetime.fromisoformat(stamp).isoformat(" ", timespec="minutes")
        self._performance_meta.setText(f"{when}  ·  항목별 확정 20건부터 평가")
        self._performance_panel.setToolTip("  ·  ".join(
            f"{title} {summary[key][:limit]}" for key, title, limit in (
                ("evaluated_at", "평가", 40), ("compared_at", "비교", 40),
                ("conditions_id", "조건", 12), ("policy_id", "정책", 12))
            if summary.get(key)))
        for key, cells in self._performance_rows.items():
            row = summary.get("axes", {}).get(key, {})
            score, delta = row.get("score"), row.get("delta")
            low, high = row.get("ci_low"), row.get("ci_high")
            bounds = row.get("score_min"), row.get("score_max")
            tip = ""
            if None not in bounds and (row["unknown"] or row["pending"]):
                tip = f"미확인·대기 포함 점수 범위 {bounds[0]:.1f}~{bounds[1]:.1f}"
            identity = " · ".join(
                f"{title} {row[field][:size]}" for field, title, size in (
                    ("conditions_id", "조건", 8), ("policy_id", "정책", 8), ("compared_at", "비교", 10))
                if row.get(field))
            cells[0].setToolTip("\n".join(filter(None, (tip, identity))))
            change = f"{delta:+.1f}점 " if delta is not None else ""
            values = (
                f"{score:.1f}/100" if score is not None else "표본 부족",
                f"{row['successes']}/{row['successes'] + row['failures']}" if row else "—",
                str(row.get("samples", "—")),
                str(row.get("unknown", "—")), str(row.get("pending", "—")),
                f"{low:.1f}~{high:.1f}" if None not in (low, high) else "—",
                change + _VERDICTS[row["verdict"]] if score is not None else "—",
            )
            for label, value in zip(cells, values):
                label.setText(value)

    def _build_controls_card(self, layout):
        card = QtWidgets.QFrame()
        card.setObjectName("DashCard")
        box = QtWidgets.QVBoxLayout(card)
        box.setContentsMargins(14, 10, 14, 10)
        box.setSpacing(8)

        head = QtWidgets.QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(self._plain_label("녹화", "CardTitle", wrap=False))
        self._rec_pill = self._plain_label("대기", wrap=False)
        self._rec_pill.setStyleSheet(_pill_qss("idle"))
        self._rec_pill.setToolTip(_RECORDING_STATUS_TOOLTIP)
        head.addWidget(self._rec_pill)
        head.addStretch()
        head.addWidget(self._plain_label("시각 AI", "CardTitleCyan", wrap=False))
        self._vision_state_pill = self._plain_label("확인 중", wrap=False)
        self._vision_state_pill.setStyleSheet(_pill_qss("idle"))
        head.addWidget(self._vision_state_pill)
        box.addLayout(head)

        btn_row = QtWidgets.QHBoxLayout()
        btn_row.setSpacing(8)
        self.record_start = QtWidgets.QPushButton("녹화")
        self.record_start.setObjectName("PrimaryBtn")
        self.record_start.setCursor(QtCore.Qt.PointingHandCursor)
        self.record_start.clicked.connect(self._start)
        btn_row.addWidget(self.record_start)

        self.record_stop = QtWidgets.QPushButton("녹화 중지")
        self.record_stop.setObjectName("DangerBtn")
        self.record_stop.setCursor(QtCore.Qt.PointingHandCursor)
        self.record_stop.clicked.connect(self._stop)
        btn_row.addWidget(self.record_stop)

        self.vision_play = QtWidgets.QPushButton("AI 플레이")
        self.vision_play.setObjectName("MintBtn")
        self.vision_play.setCursor(QtCore.Qt.PointingHandCursor)
        self.vision_play.clicked.connect(self._toggle_play)
        btn_row.addWidget(self.vision_play)
        btn_row.addStretch()
        box.addLayout(btn_row)

        self._upload_done_visible = False
        self._upload_box = QtWidgets.QFrame()
        self._upload_box.setObjectName("UploadProgressBox")
        self._upload_box.setStyleSheet(
            "QFrame#UploadProgressBox {background:#0b1320; border:1px solid #203652; border-radius:8px;}"
        )
        ubox = QtWidgets.QVBoxLayout(self._upload_box)
        ubox.setContentsMargins(10, 7, 10, 7)
        ubox.setSpacing(5)
        urow = QtWidgets.QHBoxLayout()
        urow.setSpacing(8)
        self._upload_state_pill = self._plain_label("대기", wrap=False)
        self._upload_state_pill.setStyleSheet(_pill_qss("idle"))
        urow.addWidget(self._upload_state_pill)
        self._upload_status_label = self._plain_label("", "MutedNote")
        urow.addWidget(self._upload_status_label, 1)
        ubox.addLayout(urow)
        self._upload_progress_bar = QtWidgets.QProgressBar()
        self._upload_progress_bar.setObjectName("UploadProgressBar")
        self._upload_progress_bar.setRange(0, 100)
        self._upload_progress_bar.setValue(0)
        self._upload_progress_bar.setFixedHeight(7)
        self._upload_progress_bar.setTextVisible(False)
        self._upload_progress_bar.setStyleSheet(self._vision_progress_bar_qss(False))
        ubox.addWidget(self._upload_progress_bar)
        self._upload_box.hide()
        box.addWidget(self._upload_box)

        self.counts = self._plain_label("필드 누적 00:00:00, " + self._counts, "CountsStrip")
        self.counts.setToolTip(_RECORDING_STATUS_TOOLTIP)
        box.addWidget(self.counts)

        self.operation = self._plain_label("", "OperationText")
        self.operation.hide()
        box.addWidget(self.operation)

        self._vision_lock_box = QtWidgets.QFrame()
        self._vision_lock_box.setObjectName("VisionLockBox")
        lock_layout = QtWidgets.QHBoxLayout(self._vision_lock_box)
        lock_layout.setContentsMargins(10, 6, 10, 6)
        self._vision_lock_label = self._plain_label("확인 중")
        lock_layout.addWidget(self._vision_lock_label)
        self._vision_lock_box.setStyleSheet(_banner_qss("idle"))
        box.addWidget(self._vision_lock_box)

        self.vision_status = self._plain_label("", "VisionStatusText")
        self.vision_status.hide()
        box.addWidget(self.vision_status)

        self._vision_progress_seen = False
        self._vision_progress_active = False
        self._vision_progress_indeterminate = False
        self._vision_progress_percent_val = None
        self._vision_progress_stage = ""
        self._vision_progress_box = QtWidgets.QFrame()
        self._vision_progress_box.setObjectName("VisionProgressBox")
        self._vision_progress_box.setStyleSheet(
            "QFrame#VisionProgressBox {background:#0b1320; border:1px solid #203652;"
            "border-radius:8px;}"
        )
        pbox = QtWidgets.QVBoxLayout(self._vision_progress_box)
        pbox.setContentsMargins(10, 7, 10, 7)
        pbox.setSpacing(5)
        prow = QtWidgets.QHBoxLayout()
        prow.setSpacing(8)
        self.vision_progress_detail = self._plain_label("", "VisionProgressDetail")
        self.vision_progress_detail.setStyleSheet(
            "QLabel {background:transparent; color:#dbe9f9; font-size:13px; font-weight:600;}"
        )
        prow.addWidget(self.vision_progress_detail, 1)
        self._vision_progress_percent = self._plain_label("", "VisionProgressPercent", wrap=False)
        self._vision_progress_percent.setStyleSheet(
            "QLabel {background:transparent; color:#91e6ff; font-size:13px; font-weight:700;}"
        )
        prow.addWidget(self._vision_progress_percent)
        pbox.addLayout(prow)
        self.vision_progress = QtWidgets.QProgressBar()
        self.vision_progress.setObjectName("VisionProgressBar")
        self.vision_progress.setRange(0, 100)
        self.vision_progress.setValue(0)
        self.vision_progress.setTextVisible(False)
        self.vision_progress.setAccessibleName("시각 AI 학습 진행률")
        self.vision_progress.setAccessibleDescription("시각 AI 학습 진행 상태")
        self.vision_progress.setStyleSheet(self._vision_progress_bar_qss(False))
        pbox.addWidget(self.vision_progress)
        self._reset_vision_progress()
        box.addWidget(self._vision_progress_box)

        self._full_retrain_box = QtWidgets.QFrame()
        self._full_retrain_box.setObjectName("FullRetrainBox")
        self._full_retrain_box.setStyleSheet(
            "QFrame#FullRetrainBox {background:#0b1320; border:1px solid #2b4b6f;"
            "border-radius:8px;}"
        )
        rbox = QtWidgets.QVBoxLayout(self._full_retrain_box)
        rbox.setContentsMargins(10, 7, 10, 7)
        rbox.setSpacing(5)
        rrow = QtWidgets.QHBoxLayout()
        rrow.setSpacing(8)
        self._full_retrain_label = self._plain_label("", "FullRetrainDetail")
        self._full_retrain_label.setStyleSheet(
            "QLabel {background:transparent; color:#dbe9f9; font-size:12px; font-weight:600;}"
        )
        rrow.addWidget(self._full_retrain_label, 1)
        self._full_retrain_pct = self._plain_label("", "FullRetrainPercent", wrap=False)
        self._full_retrain_pct.setStyleSheet(
            "QLabel {background:transparent; color:#91e6ff; font-size:12px; font-weight:700;}"
        )
        rrow.addWidget(self._full_retrain_pct)
        rbox.addLayout(rrow)
        self._full_retrain_bar = QtWidgets.QProgressBar()
        self._full_retrain_bar.setObjectName("FullRetrainBar")
        self._full_retrain_bar.setRange(0, 100)
        self._full_retrain_bar.setValue(0)
        self._full_retrain_bar.setTextVisible(False)
        self._full_retrain_bar.setStyleSheet(self._vision_progress_bar_qss(False))
        rbox.addWidget(self._full_retrain_bar)
        self._full_retrain_box.hide()
        box.addWidget(self._full_retrain_box)

        goal_box = QtWidgets.QFrame()
        goal_box.setObjectName("AiPlayGoalBox")
        goal_box.setStyleSheet(
            "QFrame#AiPlayGoalBox {background:#0b1320; border:1px solid #203652; border-radius:8px;}"
        )
        gbox = QtWidgets.QVBoxLayout(goal_box)
        gbox.setContentsMargins(10, 7, 10, 7)
        gbox.setSpacing(5)
        ghead = QtWidgets.QHBoxLayout()
        ghead.setSpacing(8)
        ghead.addWidget(self._plain_label("AI 플레이 목표", "CardTitleCyan", wrap=False))
        self._ai_play_goal_status = self._plain_label("", "MutedNote", wrap=False)
        ghead.addWidget(self._ai_play_goal_status)
        ghead.addStretch()
        gbox.addLayout(ghead)
        grow = QtWidgets.QHBoxLayout()
        grow.setSpacing(6)
        self.ai_play_goal_edit = QtWidgets.QLineEdit()
        self.ai_play_goal_edit.setObjectName("AiPlayGoalEdit")
        self.ai_play_goal_edit.setPlaceholderText(
            "화면을 보고 스스로 판단하며 실제 결과 점수로 학습할 목표"
        )
        self.ai_play_goal_edit.returnPressed.connect(self._save_ai_play_goal)
        grow.addWidget(self.ai_play_goal_edit, 1)
        self.ai_play_goal_save = QtWidgets.QPushButton("저장")
        self.ai_play_goal_save.setObjectName("SecondaryBtn")
        self.ai_play_goal_save.setCursor(QtCore.Qt.PointingHandCursor)
        self.ai_play_goal_save.clicked.connect(self._save_ai_play_goal)
        grow.addWidget(self.ai_play_goal_save)
        gbox.addLayout(grow)
        box.addWidget(goal_box)
        self._load_ai_play_goal()

        self.exam_summary = self._plain_label("", "MetricsStrip")
        self.exam_summary.hide()
        box.addWidget(self.exam_summary)

        api_box = QtWidgets.QFrame()
        api_box.setObjectName("ApiCostNotice")
        abox = QtWidgets.QVBoxLayout(api_box)
        abox.setContentsMargins(10, 6, 10, 6)
        self.api_cost_notice = self._plain_label(
            "마스킹한 화면과 행동을 OpenAI에 전송합니다. 수동 회당 100건, 자동 하루 100건 한도. 요금이 발생할 수 있습니다.",
            "MutedNote",
        )
        abox.addWidget(self.api_cost_notice)
        box.addWidget(api_box)

        layout.addWidget(card)

    def _build_hidden_controls(self):
        self._hidden_controls = QtWidgets.QWidget(self)
        self._hidden_controls.hide()

        self.ui_count = self._plain_label("이번 녹화 별도 UI 0장, 활동 UI 0장")
        self.ui_count.setParent(self._hidden_controls)
        self.ui_count.hide()

        self.vision_metrics = self._plain_label("", "MetricsStrip")
        self.vision_metrics.setParent(self._hidden_controls)
        self.vision_metrics.hide()

        self._exam_panel = QtWidgets.QFrame(self._hidden_controls)
        self._exam_panel.setObjectName("SubPanel")
        self._exam_panel.hide()
        self._exam_score_value = self._plain_label("—", "ExamScoreHero", wrap=False)
        self._exam_score_value.setParent(self._exam_panel)
        self._exam_status_badge = self._plain_label("기록 없음", wrap=False)
        self._exam_status_badge.setParent(self._exam_panel)
        self._exam_meta = self._plain_label("", "MutedNote")
        self._exam_meta.setParent(self._exam_panel)
        for key, _title, _weight, obj_name, _color in _EXAM_COMPONENTS:
            bar = QtWidgets.QProgressBar(self._exam_panel)
            bar.setObjectName(obj_name)
            bar.setRange(0, 1000)
            bar.setValue(0)
            val_lbl = self._plain_label("—", "ExamBarVal", wrap=False)
            val_lbl.setParent(self._exam_panel)
            anim = QtCore.QPropertyAnimation(bar, b"value", self)
            anim.setDuration(240)
            anim.setEasingCurve(QtCore.QEasingCurve.OutCubic)
            self._exam_bars[key] = (bar, val_lbl, anim)
            self._exam_bar_anims.append(anim)
        self.vision_exam = self._plain_label("", "ExamLogBox")
        self.vision_exam.setParent(self._exam_panel)
        self.vision_exam.hide()
        self._exam_history_section = _CollapsibleSection(
            "기존 시험",
            "",
            parent=self._exam_panel,
            expanded=False,
            compact=True,
        )
        self._exam_history_detail = self._plain_label("", "ExamHistoryDetail")
        self._exam_history_section.content_layout.addWidget(self._exam_history_detail)
        self._exam_history_section.hide()

        self.vision_train = QtWidgets.QPushButton("AI 학습", self._hidden_controls)
        self.vision_train.setObjectName("PrimaryBtn")
        self.vision_train.clicked.connect(self._toggle_training)
        self.vision_train.hide()

        self.vision_full_retrain = QtWidgets.QPushButton("전체 재학습", self._hidden_controls)
        self.vision_full_retrain.setObjectName("SecondaryBtn")
        self.vision_full_retrain.clicked.connect(self._on_full_retrain_clicked)
        self.vision_full_retrain.hide()

        self.sync_connect_btn = QtWidgets.QPushButton("GitHub 연결", self._hidden_controls)
        self.sync_connect_btn.hide()
        self.sync_upload_btn = QtWidgets.QPushButton("녹화 전송", self._hidden_controls)
        self.sync_upload_btn.hide()
        self.sync_download_btn = QtWidgets.QPushButton("최신 모델 받기", self._hidden_controls)
        self.sync_download_btn.hide()
        self._sync_state_pill = self._plain_label("", wrap=False)
        self._sync_state_pill.setParent(self._hidden_controls)
        self._sync_state_pill.hide()
        self._sync_status_label = self._plain_label("", "MutedNote")
        self._sync_status_label.setParent(self._hidden_controls)
        self._sync_status_label.hide()

        self.teacher = QtWidgets.QCheckBox("API 채점 후 로컬 학습", self._hidden_controls)
        self.teacher.setChecked(False)
        self.teacher.toggled.connect(self._toggle_teacher)
        self.teacher.hide()
        self.teacher_error = self._plain_label("", "InlineStatus")
        self.teacher_error.setParent(self._hidden_controls)
        self.teacher_error.hide()

        self.vision_auto = QtWidgets.QCheckBox("시각 AI 자동 학습", self._hidden_controls)
        self.vision_auto.setChecked(False)
        self.vision_auto.toggled.connect(self._toggle_auto)
        self.vision_auto.hide()
        self.auto_status = self._plain_label("", "InlineStatus", wrap=False)
        self.auto_status.setParent(self._hidden_controls)
        self.auto_status.hide()
        self._set_auto_status("")

        self.vision_judge = QtWidgets.QCheckBox("OpenAI API 자동 판정", self._hidden_controls)
        self.vision_judge.setChecked(False)
        self.vision_judge.toggled.connect(self._toggle_judge)
        self.vision_judge.hide()
        self.judge_status = self._plain_label("", "InlineStatus", wrap=False)
        self.judge_status.setParent(self._hidden_controls)
        self.judge_status.hide()
        self._set_judge_status("자동 학습과 함께 동작")
        self.judge_progress.connect(self._set_judge_status)

        self.auto_history = self._plain_label("", "AutoHistoryBox")
        self.auto_history.setParent(self._hidden_controls)
        self.auto_history.hide()

    def _history_ui(self, layout):
        self._segment_cache = {}
        self._reading = self._pending = False
        self.history_ready.connect(self._display_history)

        card = QtWidgets.QFrame()
        card.setObjectName("DashCard")
        cbox = QtWidgets.QVBoxLayout(card)
        cbox.setContentsMargins(14, 12, 14, 14)
        cbox.setSpacing(8)
        cbox.addWidget(self._plain_label("기록", "CardTitle", wrap=False))

        tabs = self.history_tabs = QtWidgets.QTabWidget()
        cbox.addWidget(tabs, 1)
        tabs.setMinimumHeight(232)
        tabs.setStyleSheet("""
            QTabWidget::pane {
                border:1px solid #243b57;
                border-radius:10px;
                background:#0b1320;
                top:-1px;
            }
            QTabBar::tab {
                background:#111d2e;
                color:#bfd3e9;
                padding:8px 18px;
                margin-right:4px;
                border-top-left-radius:8px;
                border-top-right-radius:8px;
                border-bottom:2px solid transparent;
                font-weight:600;
                font-size:14px;
            }
            QTabBar::tab:hover {
                color:#f2f8ff;
                background:#182b44;
            }
            QTabBar::tab:selected {
                background:#162d45;
                color:#91e6ff;
                border-bottom:2px solid #76f7d3;
                font-weight:700;
            }
            QTableView {
                background:#0a121d;
                alternate-background-color:#101d2e;
                color:#eff7ff;
                border:none;
                border-radius:6px;
                selection-background-color:#22547c;
                selection-color:#ffffff;
                font-size:14px;
            }
            QHeaderView::section {
                background:#16273d;
                color:#d2e6fb;
                border:none;
                border-bottom:1px solid #2b4668;
                padding:6px 6px;
                font-size:14px;
                font-weight:600;
            }
        """)
        self._tables = []
        self._fade = QtCore.QPropertyAnimation(self)
        self._fade.setPropertyName(b"opacity")
        self._fade.setDuration(150)
        self._fade.setEasingCurve(QtCore.QEasingCurve.OutCubic)
        self._fade.setStartValue(.68)
        self._fade.setEndValue(1.)
        for i, (name, headers, hint) in enumerate((
            ("녹화 기록", ["구간 시각", "길이", "프레임", "입력", "상태"],
             "행을 더블클릭하면 폴더가 열립니다."),
            ("학습 기록", ["종료 시각", "결과", "신규", "누적 학습", "검증", "정확도", "적용", "저장"],
             "")
        )):
            page = QtWidgets.QWidget()
            box = QtWidgets.QVBoxLayout(page)
            box.setContentsMargins(12, 10, 12, 10)
            box.setSpacing(8)
            if not i:
                self._live = QtWidgets.QLabel()
                self._live.setWordWrap(True)
                self._live.setStyleSheet(
                    "QLabel {color:#94e6ff; font-weight:600; background:#10273d;"
                    "border:1px solid #30648c; border-radius:7px; padding:7px 11px; font-size:14px;}"
                )
                self._live.hide()
                box.addWidget(self._live)
            if hint:
                note = self._plain_label(hint, "MutedNote")
                box.addWidget(note)
            empty = QtWidgets.QLabel("불러오는 중...")
            empty.setObjectName("MutedNote")
            empty.setAlignment(QtCore.Qt.AlignCenter)
            box.addWidget(empty, 1)
            view = QtWidgets.QTableView()
            view.setModel(_HistoryModel(headers, view))
            view.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
            view.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
            view.setAlternatingRowColors(True)
            view.setShowGrid(False)
            view.verticalHeader().hide()
            view.verticalHeader().setDefaultSectionSize(30)
            view.horizontalHeader().setDefaultSectionSize(84 if i else 105)
            view.setColumnWidth(0, 164)
            view.setColumnWidth(1, 100)
            view.horizontalHeader().setStretchLastSection(True)
            view.hide()
            if not i:
                view.doubleClicked.connect(self._open_segment)
            box.addWidget(view, 1)
            page.setGraphicsEffect(QtWidgets.QGraphicsOpacityEffect(page))
            page.graphicsEffect().setOpacity(1.)
            tabs.addTab(page, name)
            self._tables.append((view, empty))
        tabs.currentChanged.connect(self._switch_history)
        layout.addWidget(card, 1)

    def _set_rec_state(self, pill_text, tone, op_color=None):
        self._rec_pill.setText(_clean_visible(pill_text).strip())
        self._rec_pill.setStyleSheet(_pill_qss(tone))
        color = op_color or _TONE_STYLES.get(tone, _TONE_STYLES["idle"])[1]
        if tone == "idle" and op_color is None:
            color = "#f5faff"
        self.operation.setStyleSheet(
            f"QLabel {{background:transparent; font-size:15px; font-weight:700; color:{color};}}"
        )

    def _set_operation(self, text):
        cleaned = _clean_visible(text).strip()
        self.operation.setText(cleaned)
        self.operation.setVisible(bool(cleaned) and cleaned not in ("대기", "대기 중"))

    @staticmethod
    def _vision_progress_bar_qss(tone):
        if tone is True or tone == "complete":
            chunk = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #18b88e, stop:1 #5ef0c6)"
        elif tone == "warn":
            chunk = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #c98c24, stop:1 #ffd778)"
        elif tone == "neutral":
            chunk = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #456280, stop:1 #7b9bb8)"
        else:
            chunk = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #2ea9e8, stop:1 #74e0ff)"
        return (
            "QProgressBar#VisionProgressBar {background:#0a131f; border:1px solid #233b57;"
            "border-radius:5px; min-height:10px; max-height:10px;}"
            f"QProgressBar#VisionProgressBar::chunk {{background:{chunk}; border-radius:4px;}}"
        )

    @staticmethod
    def _vision_progress_badge_color(tone):
        if tone is True or tone == "complete":
            return "#7af7d3"
        if tone == "warn":
            return "#ffd778"
        if tone == "neutral":
            return "#bfd3e9"
        return "#91e6ff"

    def _reset_vision_progress(self):
        self._vision_progress_active = False
        self._vision_progress_indeterminate = False
        self._vision_progress_percent_val = None
        self._vision_progress_stage = ""
        self.vision_progress.setRange(0, 100)
        self.vision_progress.setValue(0)
        self.vision_progress.setStyleSheet(self._vision_progress_bar_qss("active"))
        self.vision_progress.setAccessibleDescription("시각 AI 학습 진행 상태")
        self.vision_progress_detail.setText("")
        self._vision_progress_percent.setText("")
        self._vision_progress_percent.setStyleSheet(
            "QLabel {background:transparent; color:#91e6ff; font-size:13px; font-weight:700;}"
        )
        self.vision_progress.hide()
        self.vision_progress_detail.hide()
        self._vision_progress_percent.hide()
        self._vision_progress_box.hide()

    def _set_vision_progress_state(
        self,
        *,
        detail,
        stage,
        badge,
        indeterminate=False,
        value=0,
        maximum=100,
        percent=None,
        tone="active",
    ):
        detail_clean = _clean_visible(detail).strip() or "학습 진행 중"
        stage_clean = _clean_visible(stage).strip()
        badge_clean = _clean_visible(badge).strip()
        if indeterminate:
            self.vision_progress.setRange(0, 0)
            self._vision_progress_indeterminate = True
            self._vision_progress_percent_val = None
        else:
            upper = max(1, int(maximum))
            clamped = max(0, min(int(value), upper))
            self.vision_progress.setRange(0, upper)
            self.vision_progress.setValue(clamped)
            self._vision_progress_indeterminate = False
            self._vision_progress_percent_val = percent
        self.vision_progress.setStyleSheet(self._vision_progress_bar_qss(tone))
        acc = f"{badge_clean}, {detail_clean}" if badge_clean else detail_clean
        self.vision_progress.setAccessibleDescription(acc)
        self.vision_progress_detail.setText(detail_clean)
        self._vision_progress_percent.setText(badge_clean)
        color = self._vision_progress_badge_color(tone)
        self._vision_progress_percent.setStyleSheet(
            f"QLabel {{background:transparent; color:{color}; font-size:13px; font-weight:700;}}"
        )
        self._vision_progress_active = True
        self._vision_progress_stage = stage_clean
        self.vision_progress_detail.show()
        self._vision_progress_percent.setVisible(bool(badge_clean))
        self.vision_progress.show()
        self._vision_progress_box.show()

    def _set_vision_progress(self, percent, detail):
        complete = percent == 100
        stage = _clean_visible(detail).strip() or ("학습 완료" if complete else "학습 진행 중")
        self._set_vision_progress_state(
            detail=stage,
            stage="완료" if complete else "모델 학습",
            badge=f"{percent}%",
            indeterminate=False,
            value=percent,
            maximum=100,
            percent=percent,
            tone="complete" if complete else "active",
        )

    def _finish_vision_progress(self, status_text):
        cleaned = _clean_visible(status_text).strip() or "학습 완료"
        if self._is_skipped_train_result(cleaned):
            stage = badge = "건너뜀"
            tone = "neutral"
        elif "유지했습니다" in cleaned:
            stage = badge = "기존 유지"
            tone = "warn"
        elif "기준 미달" in cleaned or "성능 하락" in cleaned or "미리보기" in cleaned:
            stage = badge = "검증 미달"
            tone = "warn"
        else:
            stage = badge = "완료"
            tone = "complete"
        self._set_vision_progress_state(
            detail=cleaned,
            stage=stage,
            badge=badge,
            indeterminate=False,
            value=100,
            maximum=100,
            percent=100,
            tone=tone,
        )

    def _set_vision_status(self, text):
        cleaned = _clean_visible(text).strip()
        if cleaned == "시각 AI 정지 중" and self._job == "vision_train":
            self._vision_progress_seen = False
            self._reset_vision_progress()
        self.vision_status.setText(cleaned)
        self.vision_status.setVisible(bool(cleaned))

    def _set_auto_status(self, text):
        cleaned = _clean_visible(text).strip()
        self.auto_status.setText(cleaned)

    def _set_judge_status(self, text):
        cleaned = _clean_visible(text).strip()
        self.judge_status.setText(cleaned)

    def _open_segment(self, index):
        path = index.model().rows[index.row()][-1]
        if not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path))):
            self._set_rec_state("폴더 오류", "error")
            self._set_operation("녹화 폴더를 열 수 없습니다.")

    def _switch_history(self, index):
        self._fade.stop()
        if self.isVisible():
            self._fade.setTargetObject(self.history_tabs.widget(index).graphicsEffect())
            self._fade.start()
        self._refresh_history()

    def showEvent(self, event):
        super().showEvent(event)
        self._refresh_exam()
        self._sync_vision()
        self._refresh_history()

    def _refresh_history(self):
        if self._closing:
            return
        if self._reading:
            self._pending = True
            return
        self._reading = True
        index = self.history_tabs.currentIndex()
        generation = self._stop_generation

        def read():
            durations = {}
            try:
                rows = learning_history.recordings(self.root, self._segment_cache, durations)
            except OSError:
                durations = None
                rows = None
            if index:
                try:
                    rows = learning_history.training(self.root)
                except OSError:
                    rows = None
            if not self._closing:
                try:
                    self.history_ready.emit(index, (rows, durations, generation))
                except RuntimeError:
                    pass
        Thread(target=read, daemon=True, name="learning-history").start()

    @QtCore.Slot(int, object)
    def _display_history(self, index, result):
        self._reading = False
        if self._closing:
            return
        rows, durations, generation = result
        # A scan started before stop may contain only part of the finished session.
        if durations is not None and generation == self._stop_generation:
            self._saved = durations
            for folder in self._folders:
                self._saved.pop(folder, None)
            self._saved_seconds = sum(self._saved.values())
            self._update_counts()
        view, empty = self._tables[index]
        view.model().replace(rows or [])
        view.setVisible(bool(rows))
        empty.setVisible(not rows)
        empty.setText("기록을 읽을 수 없습니다." if rows is None else
                      "학습 기록이 없습니다." if index else
                      "녹화 기록이 없습니다.")
        if self._pending:
            self._pending = False
            self._refresh_history()

    def _format_counts(self):
        parts = [
            f"필드 프레임 {self._frames:,}",
            f"입력 {self._events:,}",
            f"활동 {self._activity_frames:,}장",
            f"활동 UI {self._activity_ui_frames:,}장",
        ]
        if self._ui_frames:
            parts.append(f"별도 UI {self._ui_frames:,}장")
        return ", ".join(parts)

    def _reset_recording_metrics(self):
        self._frames = 0
        self._events = 0
        self._ui_frames = 0
        self._observation_frames = 0
        self._activity_frames = 0
        self._activity_ui_frames = 0
        self._seconds = 0.0
        self._last_recorded_seconds = 0.0
        self._active_seconds = 0.0
        self._counts = self._format_counts()
        self._has_recording_state = True

    def _update_counts(self):
        total = learning_history.format_duration(self._saved_seconds + self._seconds)
        parts = [f"필드 누적 {total}"]
        if self._recording or self._active_seconds > 0:
            parts.append("이번 활성 " + learning_history.format_duration(self._active_seconds))
        parts.append(self._counts)
        counts = ", ".join(parts)
        self.counts.setText(counts)
        return counts

    def is_recording(self):
        return self._recording or self._job in _VISION

    def is_training(self):
        return self._job == "vision_train"

    def is_playing(self):
        return self._job == "vision_play"

    def speed_line(self, line):
        if self._recording and not self._job:
            state = self.recorder.status()
            if state.get("running"):
                self.speed.live(line, state)

    def _sync(self):
        idle = not self._recording and not self._job
        self.record_start.setEnabled(idle)
        self.teacher.setEnabled(idle)
        self.record_stop.setEnabled(self._recording and not self._job)
        self._sync_vision()

    _VISION_PROGRESS_RE = re.compile(r"^학습 진행 (\d{1,3})%(?:[ \t]+(.*))?$")
    _API_CAP_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
    _STAGE_FRACTION_RE = re.compile(r"(\d+)\s*/\s*(\d+)\s*(세션|건|프레임)")
    _COMPANION_PREFIX_RE = re.compile(r"^(UI|이동|퀘스트)\s*보조\s*시험\b")
    _COMPANION_PAREN_RE = re.compile(r"보조\s*시험.*\((UI|이동|퀘스트)\)")

    @classmethod
    def _parse_vision_progress(cls, message):
        if not isinstance(message, str):
            return None
        match = cls._VISION_PROGRESS_RE.match(message)
        if not match:
            return None
        percent = int(match.group(1))
        if not 0 <= percent <= 100:
            return None
        return percent, (match.group(2) or "").strip()

    def _apply_vision_train_progress(self, message):
        raw = _clean_visible(message).strip()
        if not raw:
            return
        self._vision_progress_seen = True
        parsed = self._parse_vision_progress(raw)
        if parsed is not None:
            percent, detail = parsed
            if percent == 100:
                if not self._auto_job:
                    stage_detail = (
                        f"기본 모델 단계 완료 ({detail}), 보조 시험 대기"
                        if detail
                        else "기본 모델 단계 완료, 보조 시험 대기"
                    )
                    self._set_vision_progress_state(
                        detail=stage_detail,
                        stage="기본 모델 완료",
                        badge="기본 100%",
                        indeterminate=True,
                        tone="active",
                    )
                else:
                    self._set_vision_progress_state(
                        detail=detail or "모델 학습 완료",
                        stage="모델 학습 완료",
                        badge="100%",
                        indeterminate=False,
                        value=100,
                        maximum=100,
                        percent=100,
                        tone="active",
                    )
            else:
                stage_detail = detail or "학습 진행 중"
                if "채택" in stage_detail:
                    stage_name = "채택 검토"
                elif "검증" in stage_detail:
                    stage_name = "검증"
                elif "준비" in stage_detail:
                    stage_name = "학습 준비"
                else:
                    stage_name = "모델 학습"
                self._set_vision_progress_state(
                    detail=stage_detail,
                    stage=stage_name,
                    badge=f"{percent}%",
                    indeterminate=False,
                    value=percent,
                    maximum=100,
                    percent=percent,
                    tone="active",
                )
            self._set_vision_status("자동 학습 중" if self._auto_job else "시각 AI 학습 중")
            if self._auto_job and self.vision_auto.isChecked():
                self._set_auto_status(f"학습 진행 {percent}%")
            return

        if raw.startswith("API 채점"):
            cap_match = self._API_CAP_RE.search(raw)
            if "로컬 학습" in raw:
                self._set_vision_progress_state(
                    detail=raw,
                    stage="API 채점",
                    badge="로컬 전환",
                    indeterminate=True,
                    tone="warn",
                )
            elif cap_match:
                done_n, cap_n = int(cap_match.group(1)), int(cap_match.group(2))
                detail_text = raw if "상한" in raw else f"API 채점 {done_n}/{cap_n} (상한)"
                badge_text = f"{done_n}/{cap_n} 상한"
                self._set_vision_progress_state(
                    detail=detail_text,
                    stage="API 채점",
                    badge=badge_text,
                    indeterminate=True,
                    tone="warn" if "실패" in raw else "active",
                )
            else:
                self._set_vision_progress_state(
                    detail=raw,
                    stage="API 채점",
                    badge="채점 오류" if "실패" in raw else "준비 중" if "준비" in raw else "진행 중",
                    indeterminate=True,
                    tone="warn" if "실패" in raw else "active",
                )
        elif "보조 시험" in raw or self._COMPANION_PREFIX_RE.match(raw):
            comp_match = self._COMPANION_PREFIX_RE.match(raw) or self._COMPANION_PAREN_RE.search(raw)
            comp_name = comp_match.group(1) if comp_match else ""
            stage_name = f"{comp_name} 보조 시험" if comp_name else "보조 시험"
            frac_match = self._STAGE_FRACTION_RE.search(raw)
            if frac_match:
                done_n, total_n, unit = int(frac_match.group(1)), int(frac_match.group(2)), frac_match.group(3)
                badge_text = f"{done_n}/{total_n}{unit}"
                if total_n > 0 and done_n <= total_n:
                    self._set_vision_progress_state(
                        detail=raw,
                        stage=stage_name,
                        badge=badge_text,
                        indeterminate=False,
                        value=done_n,
                        maximum=total_n,
                        percent=None,
                        tone="active",
                    )
                else:
                    self._set_vision_progress_state(
                        detail=raw,
                        stage=stage_name,
                        badge=badge_text,
                        indeterminate=True,
                        tone="active",
                    )
            else:
                prefix = comp_name or "보조"
                if "오류" in raw or "실패" in raw:
                    badge_text, tone = f"{prefix} 오류", "warn"
                elif "건너뜀" in raw:
                    badge_text, tone = f"{prefix} 건너뜀", "neutral"
                elif "완료" in raw:
                    badge_text, tone = f"{prefix} 완료", "active"
                elif "준비" in raw:
                    badge_text, tone = f"{prefix} 준비 중", "active"
                else:
                    badge_text, tone = f"{prefix} 진행 중", "active"
                self._set_vision_progress_state(
                    detail=raw,
                    stage=stage_name,
                    badge=badge_text,
                    indeterminate=True,
                    tone=tone,
                )
        else:
            frac_match = self._STAGE_FRACTION_RE.search(raw)
            if frac_match:
                done_n, total_n, unit = int(frac_match.group(1)), int(frac_match.group(2)), frac_match.group(3)
                if "시험 분리" in raw:
                    stage_name = "시험 분리"
                elif "자료" in raw:
                    stage_name = "자료 확인"
                else:
                    stage_name = "학습 진행"
                badge_text = f"{done_n}/{total_n}{unit}"
                if total_n > 0 and done_n <= total_n:
                    self._set_vision_progress_state(
                        detail=raw,
                        stage=stage_name,
                        badge=badge_text,
                        indeterminate=False,
                        value=done_n,
                        maximum=total_n,
                        percent=None,
                        tone="active",
                    )
                else:
                    self._set_vision_progress_state(
                        detail=raw,
                        stage=stage_name,
                        badge=badge_text,
                        indeterminate=True,
                        tone="active",
                    )
            else:
                if "시험 분리" in raw:
                    stage_name = "시험 분리"
                elif "자료" in raw:
                    stage_name = "자료 확인"
                elif "채택" in raw:
                    stage_name = "채택 검토"
                elif "검증" in raw:
                    stage_name = "검증"
                elif "자동 학습" in raw:
                    stage_name = "자동 학습"
                elif "준비" in raw:
                    stage_name = "준비"
                else:
                    stage_name = "학습 진행"
                self._set_vision_progress_state(
                    detail=raw,
                    stage=stage_name,
                    badge="준비 중" if "준비" in raw else "진행 중",
                    indeterminate=True,
                    tone="active",
                )

        self._set_vision_status(raw)
        if self._auto_job and self.vision_auto.isChecked():
            self._set_auto_status("자동 학습 중")

    def _next_run_id(self):
        self._run_id += 1
        return self._run_id

    def _make_progress_emitter(self, run_id, cancel_event):
        def emit(message):
            if self._closing or run_id != self._active_run_id or cancel_event.is_set():
                return
            try:
                self._run_progress.emit(run_id, str(message))
            except RuntimeError:
                pass
        return emit

    @QtCore.Slot(int, str)
    def _on_run_progress(self, run_id, message):
        if self._closing or run_id != self._active_run_id or self._job is None:
            return
        self._progress(message)

    @QtCore.Slot(int, str, object)
    def _on_run_finished(self, run_id, error, result):
        if self._closing or run_id != self._active_run_id:
            return
        self._active_run_id = 0
        self._done(error, result)

    @QtCore.Slot(str)
    def _progress(self, message):
        if self._closing:
            return
        if self._job in _VISION:
            if not self._cancel.is_set():
                if self._job == "vision_train":
                    self._apply_vision_train_progress(message)
                    return
                self._set_vision_status(message)
                if self._job == "vision_play":
                    if "복구 중" in message:
                        self._vision_state_pill.setText("복구 중")
                        self._vision_state_pill.setStyleSheet(_pill_qss("warn"))
                    elif "대기 중" in message or "기다립니다" in message:
                        self._vision_state_pill.setText("대기 중")
                        self._vision_state_pill.setStyleSheet(_pill_qss("warn"))
                    elif self._play_practice:
                        self._vision_state_pill.setText("연습 중")
                        self._vision_state_pill.setStyleSheet(_pill_qss("warn"))
                    else:
                        self._vision_state_pill.setText("플레이 중")
                        self._vision_state_pill.setStyleSheet(_pill_qss("mint"))
        elif self._job:
            self._set_operation(message)

    def _animate_exam_bar(self, bar, anim, target):
        anim.stop()
        if self.isVisible() and bar.value() != target:
            anim.setStartValue(bar.value())
            anim.setEndValue(target)
            anim.start()
        else:
            bar.setValue(target)

    @staticmethod
    def _read_report(path):
        try:
            data = json.loads(path.read_bytes())
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _refresh_exam(self):
        row = self._read_report(self.root / "vision_exam_v2" / "status.json")
        latest = self._read_report(self.root / "vision_latest.json")
        ready = row.get("ready") is True and row.get("score") is not None
        self._exam_score_value.setText(f"{row['score']:.2f}" if ready else "—")
        self._exam_status_badge.setText("시험 완료" if ready else "새 시험 준비 중")
        self._exam_status_badge.setStyleSheet(_pill_qss("mint" if ready else "idle"))
        expected = row.get("expected", 0)
        required = row.get("required", 20)
        if not isinstance(expected, int) or isinstance(expected, bool):
            expected = 0
        if not isinstance(required, int) or isinstance(required, bool) or required < 0:
            required = 20
        remaining = max(0, required - expected)
        if ready:
            meta = [f"회피 {expected}/{required}회"]
        elif remaining > 0:
            meta = [f"회피 {expected}/{required}회 (독립 회피 {remaining}회 더 필요)"]
        else:
            meta = [f"회피 {expected}/{required}회 (독립 회피 0회 남음, 평가 대기)"]
        if "train_dodge_events" in latest:
            meta.append(f"학습 회피 {latest['train_dodge_events']}회 (구르기)")
        methods = row.get("methods")
        if methods is None and "expected" in row:
            methods = {"roll": row}
        if isinstance(methods, dict):
            parts = []
            for key, name in (("roll", "구르기"), ("walk", "이동"), ("escape_shot", "탈출 사격")):
                counts = methods.get(key, {})
                total = counts.get("expected", 0)
                value = f"{counts.get('matched', 0)}/{total}" if ready else f"{total}회"
                parts.append(f"{name} {value}")
            meta.append(("일치/시연 " if ready else "시연 ") + " · ".join(parts))
            meta.append("회피 시도 타이밍 모방 (±0.25초) · 실제 성공 여부 미확인")
        if ready:
            meta.append(f"일치 {row['matched']}회 · 재현율 {row['recall']:.1f}%")
        for key, (bar, label, anim) in self._exam_bars.items():
            insufficient = key == "dodge" and not ready
            value = row.get(key) if ready else None
            label.setText("표본 부족" if insufficient else "—" if value is None else f"{value:.2f}")
            self._animate_exam_bar(bar, anim, round((value or 0) * 10))

        history = self.root / "vision_exam" / "results.jsonl"
        latest_prior = None
        try:
            report = json.loads((self.root.parent / "vision-policy" / "metrics.json").read_bytes())
            adopted = report.get("exam_adoptions", {})
        except (OSError, ValueError, AttributeError):
            adopted = {}
        try:
            with history.open("rb") as stream:
                start = max(0, stream.seek(0, 2) - 32768)
                stream.seek(start)
                if start:
                    stream.readline(32768)
                offset = stream.tell()
                lines = stream.read(32768).splitlines(keepends=True)
            offset += sum(map(len, lines[:-5]))
            entries = []
            visible_entries = []
            latest_row = None
            for line in lines[-5:]:
                row = json.loads(line)
                old = row["previous_score"]
                score = row["score"]
                delta = "이전 점수 없음" if old is None else f"이전 {old:.2f} ({score-old:+.2f})"
                delta_short = "첫 시험" if old is None else f"{score - old:+.2f}"
                adopted_reason = adopted.get(str(offset))
                if row["regressed"]:
                    raw_status = "성능 하락, 미채택"
                    visible_status = "성능 하락, 미채택"
                elif row["outcome"] == "기준 점수":
                    raw_status = visible_status = "기준 점수"
                elif adopted_reason:
                    raw_status = f"채택, {adopted_reason}"
                    visible_status = f"채택 ({_clean_visible(adopted_reason)})"
                else:
                    raw_status = visible_status = (
                        "판정 중" if self._job == "vision_train" and line is lines[-1] else "미채택"
                    )
                stamp = time.strftime("%m/%d %H:%M", time.localtime(row["time"]))
                entries.append(f"{stamp}, {score:.2f}/100, {delta}, {raw_status}")
                visible_entries.append(f"{stamp}  {score:.2f}/100 ({delta_short})  {visible_status}")
                latest_row = row
                offset += len(line)
            if not entries:
                raise FileNotFoundError
            latest_prior = latest_row
            title = f"고정 시험 {latest_row['exam_id'][:8]}, {latest_row['frames']:,}프레임, 최근 {len(entries)}회"
            detail = "최근 " + ", ".join(f"{name} {latest_row[key]:.2f}" for key, name in (
                ("action", "행동"), ("attack", "공격"), ("dodge", "회피"), ("aim", "조준")))
            self.vision_exam.setText("\n".join([title, detail, *reversed(entries)]))
            self._exam_history_detail.setText("\n".join(reversed(visible_entries)))
            self._exam_history_section.set_subtitle("")
            self._exam_history_section.set_badge(f"최근 {len(entries)}회", "cyan")
            self._exam_history_section.show()
        except FileNotFoundError:
            self.vision_exam.setText("고정 시험, 평가 대기")
            self._exam_history_detail.setText("")
            self._exam_history_section.set_subtitle("")
            self._exam_history_section.set_badge("")
            self._exam_history_section.hide()
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
            self.vision_exam.setText("고정 시험 기록을 읽을 수 없습니다.")
            self._exam_history_detail.setText("시험 기록을 읽을 수 없습니다.")
            self._exam_history_section.set_subtitle("")
            self._exam_history_section.set_badge("오류", "error")
            self._exam_history_section.show()
        if not ready and latest_prior is not None:
            prior_old = latest_prior.get("previous_score")
            prior_score = latest_prior.get("score")
            if prior_old is not None and prior_score is not None:
                prior_diff = prior_score - prior_old
                prior_tag = (
                    "성능 하락" if latest_prior.get("regressed") or prior_diff < 0
                    else "동점" if prior_diff == 0 else "성능 향상"
                )
                meta.insert(1, f"기존 고정 시험 {prior_score:.2f} ({prior_diff:+.2f}, {prior_tag})")
        self._exam_meta.setText("\n".join(meta))
        self._exam_meta.setToolTip("시연과 같은 방향이나 스킬의 입력 시작 시점을 비교합니다.")
        self._exam_meta.show()

    def _score_model_paths(self):
        reward_ai = self.root / "reward_ai" / "reward_net_v1.npz"
        reward_sc = self.root / "score_rl" / "reward_net_v1.npz"
        selected = self.root / "score_rl" / "score_policy_v1.npz"
        if self._review_status().get("stage") == "review_passed":
            from .offline_review import reviewed_policy
            try:
                selected = reviewed_policy(self.root) or selected
            except (OSError, ValueError):
                pass
        return (
            selected,
            reward_ai if reward_ai.is_file() else reward_sc,
        )

    def _vision_play_state(self):
        return True, True, False, not self._review_lock()

    def _review_status(self):
        path = self.root / "offline_review.json"
        if not path.exists():
            return {}
        report = self._read_report(path) or {"stage": "incomplete"}
        if report.get("stage") == "running" and not self._review_active:
            report.update(stage="interrupted", next="resume_review")
        return report

    def _review_lock(self):
        report = self._review_status()
        if not report:
            return "저장 화면 검증 기록이 필요합니다." if self._require_review else ""
        if report.get("stage") == "review_passed":
            from .offline_review import valid_pass
            snapshot = self._vision_model_snapshot()
            if (snapshot and all(snapshot) and report.get("verified_policy") == snapshot[0][3]
                    and report.get("verified_reward") == snapshot[1][3] and valid_pass(self.root, report)):
                return ""
            return "현재 사용 중인 모델과 시험 통과 모델을 대조해야 합니다."
        if report.get("stage") == "needs_evidence":
            from .offline_review import review_notice
            return review_notice(report)
        return "저장 화면 검증을 마쳐야 AI 플레이를 시작할 수 있습니다."

    def _vision_model_snapshot(self):
        items = []
        for idx, path in enumerate(self._score_model_paths()):
            try:
                if not path.is_file():
                    if idx == 0:
                        items.append((0, 0, 0, hashlib.sha256(b"pure_score_run_v1").hexdigest()))
                    else:
                        items.append(None)
                    continue
                stat = path.stat()
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1048576), b""):
                        digest.update(chunk)
                items.append((stat.st_ino, stat.st_mtime_ns, stat.st_size, digest.hexdigest()))
            except OSError:
                return None
        return tuple(items)

    def _update_vision_lock_notice(self, available, candidate, ready, practice=False):
        if self._closing:
            return
        policy_path, reward_path = self._score_model_paths()
        has_policy = policy_path.is_file()
        has_reward = reward_path.is_file() or (self.root / "score_rl" / "reward_net_v1.npz").is_file()
        if self._recording:
            pill, tone = "녹화 중", "warn"
            msg = "녹화 중에는 AI 플레이를 사용할 수 없습니다."
            self.vision_play.setToolTip("녹화 중지 후 사용 가능")
        elif self.is_playing():
            pill, tone = "플레이 중", "mint"
            msg = "ScoreRun AI 플레이 중입니다. Esc로 종료합니다."
            self.vision_play.setToolTip("Esc로 종료")
        elif self._job:
            pill, tone = "작업 중", "cyan"
            msg = "현재 작업이 끝난 뒤 사용할 수 있습니다."
            self.vision_play.setToolTip("현재 작업 완료 후 사용 가능")
        elif not practice and (notice := self._review_lock()):
            pill, tone = "검증 미완료", "warn"
            msg = notice
            self.vision_play.setToolTip(msg)
        elif practice and self._review_status().get("stage")=="review_passed":
            pill, tone = "검증 통과", "mint"
            msg = "저장 화면과 반복 선택 검증 완료. AI 플레이를 누르면 검증된 사본으로 시작합니다."
            self.vision_play.setToolTip("검증된 사본 사용. Esc로 종료")
        elif has_policy and has_reward:
            pill, tone = "모델 준비됨", "mint"
            msg = "ScorePolicy · VisionRewardNet 준비 완료. 바로 AI 플레이를 시작할 수 있습니다 (Esc 종료)."
            self.vision_play.setToolTip("ScoreRun AI 플레이 시작 (Esc 정지)")
        elif has_policy:
            pill, tone = "플레이 가능", "mint"
            msg = "ScorePolicy 준비 완료. 바로 AI 플레이를 시작할 수 있습니다 (Esc 종료)."
            self.vision_play.setToolTip("ScoreRun AI 플레이 시작 (Esc 정지)")
        else:
            pill, tone = "플레이 가능", "cyan"
            msg = "초기 ScorePolicy로 바로 AI 플레이하거나 녹화 후 [최신 모델 받기]로 모델을 동기화하세요 (Esc 종료)."
            self.vision_play.setToolTip("ScoreRun AI 플레이 시작 (Esc 정지)")

        self._vision_state_pill.setText(pill)
        self._vision_state_pill.setStyleSheet(_pill_qss(tone))
        self._vision_lock_label.setText(msg)
        self._vision_lock_box.setStyleSheet(_banner_qss(tone))

    def _sync_vision(self):
        available = candidate = ready = practice = False
        if not (self._closing or self._job or self._recording):
            available, candidate, ready, practice = self._vision_play_state()
            self._play_mode = "practice"
            policy_path, reward_path = self._score_model_paths()
            has_policy = policy_path.is_file()
            has_reward = reward_path.is_file() or (self.root / "score_rl" / "reward_net_v1.npz").is_file()
            summary = (
                f"ScorePolicy={'준비' if has_policy else '초기'}, "
                f"RewardNet={'준비' if has_reward else '대기'}"
            )
            self.vision_metrics.setText(summary)
            self._exam_panel.setToolTip(summary)
            self._vision_lock_box.setToolTip(summary)
        else:
            self._play_mode = None
        training = self.is_training()
        playing = self.is_playing()
        self.vision_train.setEnabled(False)
        self.vision_play.setText("AI 플레이 중 (Esc 종료)" if playing else "AI 플레이")
        self.vision_play.setEnabled(not (playing or self._recording or bool(self._job) or self._review_lock()))
        self._update_vision_lock_notice(available, candidate, ready, practice)
        self._vision_lock_box.setVisible(not training)
        if playing:
            self.vision_play.setToolTip("Esc로 종료")
        if hasattr(self, "_full_retrain_box"):
            self._full_retrain_box.hide()
        if hasattr(self, "_exam_panel"):
            self._exam_panel.hide()

    def _policy_dir(self):
        return self.root.parent / "vision-policy"

    def _load_ai_play_goal(self):
        if not hasattr(self, "ai_play_goal_edit"):
            return
        try:
            from . import play_goal

            saved = play_goal.load_play_goal(self.root.parent)
            self.ai_play_goal_edit.setText(saved)
            self._ai_play_goal_status.setText("저장됨" if saved else "")
        except Exception:
            pass

    def _save_ai_play_goal(self):
        if not hasattr(self, "ai_play_goal_edit"):
            return
        try:
            from . import play_goal

            text = self.ai_play_goal_edit.text().strip()
            play_goal.save_play_goal(text, self.root.parent)
            self.ai_play_goal_edit.setText(text)
            self._ai_play_goal_status.setText("저장 완료" if text else "비워짐")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "목표 저장 실패", str(exc))

    def _refresh_full_retrain_progress(self, *, check_external: bool = False):
        if hasattr(self, "_full_retrain_box"):
            self._full_retrain_box.hide()
        return

    def _on_full_retrain_clicked(self):
        if hasattr(self, "_full_retrain_box"):
            self._full_retrain_box.hide()
        return

        from . import full_retrain

        policy_dir = self._policy_dir()
        if self.is_training() or full_retrain.is_retrain_running(policy_dir, check_external=True):
            QtWidgets.QMessageBox.information(
                self,
                "전체 재학습 진행 중",
                "이미 AI 학습 또는 전체 재학습이 진행 중입니다.\n진행도 표시줄에서 완료 여부를 확인해 주세요.",
            )
            self._refresh_full_retrain_progress()
            return

        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("전체 재학습 방식 선택")
        box.setText("전체 녹화를 어떻게 재학습할까요?")
        box.setInformativeText(
            "• 처음부터 재학습: 기존 모델을 백업한 뒤 맨바닥부터 이진 분할 재학습\n"
            "• 이어서 학습: 기존 모델과 진행 기록을 유지한 채 남은 묶음부터 이어서 학습"
        )
        btn_scratch = box.addButton("처음부터 재학습", QtWidgets.QMessageBox.AcceptRole)
        btn_resume = box.addButton("이어서 학습", QtWidgets.QMessageBox.ActionRole)
        box.addButton("취소", QtWidgets.QMessageBox.RejectRole)
        box.exec()

        clicked = box.clickedButton()
        if clicked == btn_scratch:
            mode = "from_scratch"
        elif clicked == btn_resume:
            mode = "resume"
        else:
            return

        try:
            full_retrain.launch_full_retrain_background(self.root, policy_dir, mode=mode)
            self._refresh_full_retrain_progress()
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "전체 재학습 시작 실패", str(exc))

    def _refresh_exam_summary(self):
        if self._closing:
            return

        def is_number(value):
            return (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and float("-inf") < value < float("inf")
            )

        parts = []
        history = self.root / "vision_exam" / "results.jsonl"
        try:
            with history.open("rb") as stream:
                start = max(0, stream.seek(0, 2) - 32768)
                stream.seek(start)
                if start:
                    stream.readline(32768)
                lines = [line for line in stream.read(32768).splitlines() if line.strip()]
            fixed = json.loads(lines[-1]) if lines else None
        except (OSError, ValueError):
            fixed = None
        if isinstance(fixed, dict) and is_number(fixed.get("score")):
            score = fixed["score"]
            old = fixed.get("previous_score")
            if is_number(old):
                parts.append(f"고정 시험 {old:.2f} → {score:.2f}/100 ({score - old:+.2f})")
            else:
                parts.append(f"고정 시험 {score:.2f}/100")

        new_exam = self._read_report(self.root / "vision_exam_v2" / "status.json")
        if new_exam:
            ready = new_exam.get("ready") is True
            score = new_exam.get("score")
            if ready and is_number(score):
                old = new_exam.get("previous_score")
                if is_number(old):
                    parts.append(f"새 시험 {old:.2f} → {score:.2f}/100 ({score - old:+.2f})")
                else:
                    parts.append(f"새 시험 {score:.2f}/100")
            else:
                expected = new_exam.get("expected")
                required = new_exam.get("required", 20)
                if (
                    isinstance(expected, int)
                    and not isinstance(expected, bool)
                    and expected >= 0
                    and isinstance(required, int)
                    and not isinstance(required, bool)
                    and required > 0
                ):
                    remaining = max(0, required - expected)
                    if ready or remaining == 0:
                        parts.append(f"새 시험 회피 {expected}/{required}회 (평가 대기)")
                    else:
                        parts.append(f"새 시험 회피 {expected}/{required}회 ({remaining}회 더 필요)")

        passive_line = format_passive_research_summary_line(self.root)
        if passive_line:
            parts.append(passive_line)
        endgame_line = format_endgame_crafting_summary_line(self.root)
        if endgame_line:
            parts.append(endgame_line)

        summary = "\n".join(parts)
        self.exam_summary.setText(summary)
        self.exam_summary.setVisible(bool(summary))

    def _build_vision_play_dialog(self, *, practice=False):
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("연습 플레이 시작 확인 (검증 기준 미달)" if practice else "AI 플레이 시작 확인")
        dialog.setStyleSheet("""
            QDialog {background:#0b1320; color:#f2f8ff;}
            QLabel {background:transparent; color:#dbe9f9; font-size:14px;}
            QPushButton {background:#182a42; color:#f0f7ff; border:1px solid #355478;
                border-radius:8px; padding:8px 15px; font-size:14px; font-weight:600;}
            QPushButton:hover {background:#223c5e; border-color:#5382b3; color:#ffffff;}
            QPushButton:disabled {background:#141f2e; color:#b8cce2; border:1px solid #2b4059;}
            QPushButton#ConfirmPlay {background:#2fd4a8; color:#041a14; border:none;
                font-size:15px; font-weight:600;}
            QPushButton#ConfirmPlay:hover {background:#6af2cb;}
            QPushButton#ConfirmPlay:disabled {background:#15252d; color:#b8d8d0; border:1px solid #2c4a4b;}
            QPushButton#ConfirmPractice {background:#e0a83b; color:#1f1404; border:none;
                font-size:15px; font-weight:600;}
            QPushButton#ConfirmPractice:hover {background:#f2c361;}
            QPushButton#ConfirmPractice:disabled {background:#2b2416; color:#d8c8a8; border:1px solid #594a2c;}
        """)
        layout = QtWidgets.QVBoxLayout(dialog)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)
        if practice:
            body = (
                "검증 기준 미달 후보 모델로 연습 플레이를 시작합니다.\n"
                "공격 빗나감, 오동작, 캐릭터 사망 위험이 있습니다.\n"
                "실제 플레이 중 화면과 행동 피드백을 수집해 다음 학습에 활용합니다.\n"
                "드래그, 장비와 아이템 조작, 채팅, 종료, 열린 UI 보호는 그대로 유지합니다.\n"
                "매번 확인 후 시작하며 Esc로 종료합니다."
            )
            button_text = "연습 플레이 시작"
            button_name = "ConfirmPractice"
        else:
            body = (
                "AI가 게임에 입력을 보냅니다.\n"
                "WASD로 이동하고 우클릭과 스킬로 전투합니다.\n"
                "안전한 위치에서 좌클릭을 두 번 연속 예측하면 한 번 클릭합니다.\n"
                "드래그, 장비와 아이템 조작, 채팅, 종료 명령은 차단합니다.\n"
                "Esc로 정지합니다."
            )
            button_text = "AI 플레이 시작"
            button_name = "ConfirmPlay"
        layout.addWidget(QtWidgets.QLabel(body))
        start = QtWidgets.QPushButton(button_text)
        start.setObjectName(button_name)
        start.setAutoDefault(False)
        start.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        start.clicked.connect(dialog.accept)
        layout.addWidget(start)
        cancel = QtWidgets.QPushButton("취소")
        cancel.setDefault(True)
        cancel.clicked.connect(dialog.reject)
        layout.addWidget(cancel)
        cancel.setFocus()
        return dialog

    def _confirm_vision_play(self, *, practice=False):
        dialog = self._build_vision_play_dialog(practice=practice)
        try:
            return dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted
        finally:
            dialog.deleteLater()

    def _vision_allowed(self, job):
        if self._closing or self._job or self._recording or job not in _VISION:
            return False
        if self.block_play():
            self._set_vision_status("자동 진행을 먼저 정지하세요.")
            return False
        self._sync_vision()
        return getattr(self, job).isEnabled()

    def _toggle_teacher(self, enabled):
        with QtCore.QSignalBlocker(self.teacher):
            self.teacher.setChecked(False)
        try:
            self._teacher_marker.unlink(missing_ok=True)
        except OSError:
            pass
        self.teacher_error.clear()
        self.teacher_error.hide()

    def _toggle_auto(self, enabled):
        self._judge_cancel.set()
        if self._auto_job:
            self._cancel.set()
        with QtCore.QSignalBlocker(self.vision_auto):
            self.vision_auto.setChecked(False)
        try:
            self._marker.unlink(missing_ok=True)
        except OSError:
            pass
        self._set_auto_status("")
        self._sync_vision()

    def _append_log(self, message):
        path = self.root / "vision_auto.log"
        entry = time.strftime("%m/%d %H:%M ") + _clean_visible(message)
        with _log_lock:
            try:
                self.root.mkdir(parents=True, exist_ok=True)
                rows = path.read_text(encoding="utf8").splitlines() if path.is_file() else []
                rows.append(entry)
                path.write_text("\n".join(rows[-100:]), encoding="utf8")
            except (OSError, ValueError):
                return

    def _log_api_fallback(self, source, reason):
        detail = f"{source} 실패 ({_clean_visible(reason)}), 로컬 학습 진행"
        _logger.warning("%s", detail)
        self._append_log(detail)

    def _auto_log(self, message=None):
        path = self.root / "vision_auto.log"
        with _log_lock:
            try:
                rows = path.read_text(encoding="utf8").splitlines() if path.is_file() else []
                if message:
                    self.root.mkdir(parents=True, exist_ok=True)
                    rows.append(time.strftime("%m/%d %H:%M ") + _clean_visible(message))
                    path.write_text("\n".join(rows[-100:]), encoding="utf8")
                cleaned_rows = [_clean_visible(row) for row in rows[-3:]]
                self.auto_history.setText("자동 학습 기록\n" + "\n".join(cleaned_rows) if cleaned_rows else "")
            except (OSError, ValueError):
                self.auto_history.setText("자동 학습 기록 파일을 확인하세요.")

    def _toggle_judge(self, enabled):
        self._judge_cancel.set()
        with QtCore.QSignalBlocker(self.vision_judge):
            self.vision_judge.setChecked(False)
        try:
            self._judge_marker.unlink(missing_ok=True)
        except OSError:
            pass
        self._set_judge_status("")

    def _pending_flags(self):
        base = self.root / "vision_pending"
        if not base.is_dir():
            return ()
        return tuple(sorted(p.parent.name for p in base.glob("*/closed.flag")))

    def _auto_tick(self):
        return

    def _automatic(self, busy, judge, *, emit=None, cancel=None):
        cancel_ev = self._cancel if cancel is None else cancel
        if cancel_ev.is_set():
            return "자동 학습 중지"
        if not _automatic_lock.acquire(blocking=False):
            return "다른 자동 학습 작업 대기"
        try:
            return self._check_feedback(busy, judge, emit=emit, cancel=cancel_ev)
        finally:
            _automatic_lock.release()

    def _check_feedback(self, busy, judge, *, emit=None, cancel=None):
        cancel_ev = self._cancel if cancel is None else cancel
        progress_emit = self.progress.emit if emit is None else emit
        if cancel_ev.is_set() or not self._marker.is_file():
            return "자동 학습 중지"
        if self.is_auto_paused_for_update():
            return "업데이트 대기 (자동 학습 보류)"
        if (judge and self._marker.is_file() and self._judge_marker.is_file()
                and not self._judge_cancel.is_set()):
            try:
                from .vision_judge import judge_pending
                counts = judge_pending(self.root, self._judge_cancel, self.judge_progress.emit)
                if isinstance(counts, dict):
                    if counts.get("failed"):
                        self._log_api_fallback("API 판정", f"실패 {counts['failed']}건")
                    self.judge_progress.emit(", ".join(
                        f"{label} {counts[key]}" for label, key in (
                            ("판정", "judged"), ("채택", "accepted"), ("불확실", "unknown"),
                            ("실패", "failed"), ("대기", "pending"))))
            except Exception as exc:
                if cancel_ev.is_set():
                    return "자동 학습 중지"
                reason = str(exc).strip() or type(exc).__name__
                self._log_api_fallback("API 판정", reason)
                self.judge_progress.emit("API 판정 실패 (다음 주기에 재시도)")
        if cancel_ev.is_set() or not self._marker.is_file():
            return "자동 학습 중지"
        now = time.monotonic()
        if now < self._retry_at or (busy and now < self._busy_at):
            return "자동 학습 대기 (5분 간격)"
        try:
            snapshot = self._snapshot(True, busy, cancel=cancel_ev)
            if cancel_ev.is_set():
                return "자동 학습 중지"
            if snapshot is None:
                return "자동 학습 대기 (새 판정 16건 필요)" if busy else "자동 학습 대기 (새 자료 없음)"
            if snapshot == self._stopped_snapshot:
                return "자동 학습 대기 (중지된 자료)"
            if self._stopped_snapshot is not None:
                self._stopped_snapshot = None
                self._save_stopped_state()
            self._active_snapshot = snapshot
            if snapshot != self._retry_snapshot:
                self._retry_snapshot = snapshot
                self._tries = 0
            if self._tries >= 3:
                return "자동 학습 3회 실패 (새 자료 대기 또는 수동 학습)"
            from .vision_bridge import available
            if not available():
                self._retry_at = now + 300
                return "자동 학습 대기 (실행 환경 확인 필요)"
            if cancel_ev.is_set():
                return "자동 학습 중지"
            if busy:
                self._busy_at = now + 300
            self._attempted = True
            self._tries += 1
            progress_emit("자동 학습 중")
            return self._train_snapshot(snapshot, busy, emit=progress_emit, cancel=cancel_ev)
        except Exception:
            if cancel_ev.is_set():
                return "자동 학습 중지"
            self._retry_at = time.monotonic() + 300
            raise

    def _snapshot(self, automatic, busy, *, check_cancel=True, emit=None, cancel=None):
        cancel_ev = self._cancel if cancel is None else cancel
        try:
            previous = json.loads(self._attempt.read_text(encoding="utf8"))
        except (FileNotFoundError, ValueError):
            previous = {}
        if not isinstance(previous, dict):
            previous = {}
        candidates = []
        for group in ("sessions", "vision_feedback"):
            for path in (self.root / group).glob("*/manifest.jsonl"):
                if check_cancel and cancel_ev.is_set():
                    return None
                if group == "vision_feedback" and not path.parent.name.startswith("api_"):
                    continue
                candidates.append((group, path))
        total = len(candidates)
        if emit is not None:
            emit(f"학습 자료 확인 0/{total}건")
        current = {}
        added = 0
        step = 1 if total <= 25 else max(1, total // 25)
        for idx, (group, path) in enumerate(candidates, 1):
            if check_cancel and cancel_ev.is_set():
                return None
            feedback = group == "vision_feedback"
            stat = path.stat()
            if (stat.st_size and path.is_file() and stat.st_nlink == 1
                    and path.resolve() == path.absolute()):
                key = path.relative_to(self.root).as_posix()
                value = [stat.st_size, stat.st_mtime_ns]
                current[key] = value
                old = previous.get(key)
                if busy and feedback and old != value and added < 16:
                    with path.open("rb") as stream:
                        if (isinstance(old, list) and old and isinstance(old[0], int)
                                and 0 < old[0] < stat.st_size):
                            stream.seek(old[0])
                        for line in stream:
                            if line.strip():
                                added += 1
                            if added >= 16:
                                break
            if emit is not None and (idx == 1 or idx == total or idx % step == 0):
                emit(f"학습 자료 확인 {idx}/{total}건")
        if automatic and (busy and added < 16 or not any(
                previous.get(k) != v for k, v in current.items())):
            return None
        return current

    def _run_companions(self, *, emit=None, cancel=None):
        return

    @staticmethod
    def _is_failed_train_result(result):
        text = _clean_visible(result).strip()
        if not text:
            return False
        if text.startswith(("학습 중지", "화면 학습 중지", "자동 학습 중지", "시각 AI 정지")):
            return False
        return "실패" in text or "오류" in text

    @staticmethod
    def _is_skipped_train_result(result):
        text = str(result or "")
        return (
            "새 자료 없음" in text
            or "새 학습 자료가 없" in text
            or "새 프레임이 없" in text
        )

    @staticmethod
    def _is_settled_train_result(result):
        text = str(result or "")
        if "실패" in text or "중지" in text or "대기" in text:
            return False
        return (
            "학습 완료" in text
            or "유지했습니다" in text
            or LearningPage._is_skipped_train_result(text)
        )

    def _train_snapshot(self, snapshot, busy, *, teacher=False, manual=False, emit=None, cancel=None):
        from .vision_bridge import train_vision
        cancel_ev = self._cancel if cancel is None else cancel
        progress_emit = self.progress.emit if emit is None else emit
        if snapshot is None or cancel_ev.is_set():
            return "학습 중지"
        self.root.mkdir(parents=True, exist_ok=True)
        flag = self.root / "vision_background.flag"
        if busy:
            flag.touch()
        try:
            use_teacher = bool(teacher)
            fallback_reason = None
            if use_teacher:
                progress_emit("API 채점 준비 중")
                try:
                    from .vision_teacher import grade
                    report = grade(self.root, cancel_ev, progress_emit)
                except Exception as exc:
                    if cancel_ev.is_set():
                        return "학습 중지"
                    fallback_reason = str(exc).strip() or type(exc).__name__
                else:
                    if cancel_ev.is_set() or (isinstance(report, dict) and report.get("cancelled")):
                        return "학습 중지"
                    if isinstance(report, dict):
                        status = str(report.get("status", ""))
                        if report.get("failed") or report.get("error"):
                            fallback_reason = str(report.get("error") or status or "API 채점 실패")
                        elif "API 키" in status or "로컬 학습만" in status:
                            fallback_reason = status or "API 키 없음"
                if fallback_reason is not None:
                    use_teacher = False
                    self._log_api_fallback("API 채점", fallback_reason)
                    progress_emit(f"API 채점 실패 ({fallback_reason}), 로컬 학습 진행")
            if cancel_ev.is_set():
                return "학습 중지"
            if manual and fallback_reason is None:
                progress_emit("모델 학습 준비 중")
            train_kwargs = {}
            if use_teacher:
                train_kwargs["teacher"] = True
            if not manual:
                train_kwargs["manual"] = False
            result = train_vision(self.root, cancel_ev, progress_emit, **train_kwargs)
        finally:
            if busy:
                flag.unlink(missing_ok=True)
        if not cancel_ev.is_set():
            if self._is_settled_train_result(result):
                tmp = self._attempt.with_suffix(".tmp")
                tmp.write_text(json.dumps(snapshot), encoding="utf8")
                tmp.replace(self._attempt)
                self._retry_at = 0
                self._tries = 0
            elif self._auto_job:
                self._retry_at = time.monotonic() + 300
        if manual and not cancel_ev.is_set() and not self._is_failed_train_result(result):
            self._run_companions(emit=progress_emit, cancel=cancel_ev)
            if cancel_ev.is_set():
                return "학습 중지"
        return result

    _SECRET_MARKERS = (
        "sk-",
        "sk_",
        "aiza",
        "bearer",
        "token",
        "apikey",
        "api_key",
        "secret",
        "password",
        "passwd",
        "credential",
        "authorization",
        "cookie",
        "private_key",
        "data_image",
        "data:image",
        "base64",
        "ghp_",
        "gho_",
        "xoxb",
        "wasd_action_keys",
    )
    _SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
    _MCP_STOP_WAIT_SEC = 1.5
    _UPDATE_PAUSE_TTL_SEC = 120.0
    _PATH_RE = re.compile(
        r"(?:file://[^\s,;\"']+|(?:[A-Za-z]:)[\\/][^\s,;\"']*|\\\\[^\s,;\"']+|(?<![A-Za-z0-9_:/])/(?:[A-Za-z0-9._-]+/)+[A-Za-z0-9._-]*)"
    )
    _SECRET_PREFIX_RE = re.compile(r"(?<![a-z0-9])sk[-_]", re.IGNORECASE)
    _SUBSTR_SECRET_MARKERS = tuple(m for m in _SECRET_MARKERS if m not in ("sk-", "sk_"))

    @classmethod
    def _contains_secret(cls, text):
        lowered = text.lower()
        return bool(
            cls._SECRET_PREFIX_RE.search(text)
            or any(marker in lowered for marker in cls._SUBSTR_SECRET_MARKERS)
        )

    @classmethod
    def _sanitize_status_text(cls, value, *, default=""):
        if not isinstance(value, str):
            return default
        raw = _clean_visible(value).strip()
        if not raw:
            return default
        if cls._contains_secret(raw):
            return "redacted"
        scrubbed = cls._PATH_RE.sub("[path]", raw)
        scrubbed = re.sub(r"\s+", " ", scrubbed).strip()[:160]
        if not scrubbed:
            return default
        if cls._contains_secret(scrubbed):
            return "redacted"
        return scrubbed

    def _load_stopped_state(self):
        try:
            data = json.loads(self._stopped_file.read_text(encoding="utf8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        snapshot = data.get("snapshot")
        if isinstance(snapshot, dict):
            self._stopped_snapshot = snapshot
        pending = data.get("pending")
        if isinstance(pending, list) and all(isinstance(x, str) for x in pending):
            self._stopped_pending = tuple(pending)

    def _save_stopped_state(self):
        try:
            if self._stopped_snapshot is None and self._stopped_pending is None:
                self._stopped_file.unlink(missing_ok=True)
                return
            self.root.mkdir(parents=True, exist_ok=True)
            payload = {
                "snapshot": self._stopped_snapshot if isinstance(self._stopped_snapshot, dict) else None,
                "pending": list(self._stopped_pending) if isinstance(self._stopped_pending, tuple) else None,
            }
            tmp = self._stopped_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload), encoding="utf8")
            tmp.replace(self._stopped_file)
        except OSError:
            return

    def _record_stopped_snapshot(self):
        stopped = self._active_snapshot
        if stopped is None:
            try:
                stopped = self._snapshot(False, False, check_cancel=False)
            except OSError:
                stopped = None
        self._stopped_snapshot = stopped
        self._stopped_pending = self._pending_flags()
        self._save_stopped_state()

    def pause_auto_training_for_update(self, ttl=None):
        duration = self._update_pause_ttl if ttl is None else max(0.0, float(ttl))
        self._update_pause_active = True
        self._update_pause_until = time.monotonic() + duration

    def is_auto_paused_for_update(self):
        if not self._update_pause_active:
            return False
        if time.monotonic() >= self._update_pause_until:
            self._update_pause_active = False
            self._update_pause_until = 0.0
            return False
        return True

    def release_update_pause(self):
        self._update_pause_active = False
        self._update_pause_until = 0.0

    @staticmethod
    def _validate_stop_args(args):
        if args is None:
            return False, None
        if not isinstance(args, dict) or set(args) - {"for_update"}:
            return None, "유효하지 않은 인자입니다."
        if "for_update" in args and type(args["for_update"]) is not bool:
            return None, "for_update는 불리언 값이어야 합니다."
        return bool(args.get("for_update", False)), None

    def _wait_for_job_finish(self, expected_job, timeout):
        deadline = time.monotonic() + max(0.0, float(timeout))
        while time.monotonic() < deadline:
            if self._job != expected_job:
                return True
            worker = self._worker
            if worker is not None and worker.is_alive():
                worker.join(min(0.02, max(0.0, deadline - time.monotonic())))
            else:
                QtCore.QCoreApplication.processEvents(
                    QtCore.QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents
                )
                if self._job != expected_job:
                    return True
                if worker is None:
                    break
                time.sleep(min(0.005, max(0.0, deadline - time.monotonic())))
        if self._worker is None or not self._worker.is_alive():
            QtCore.QCoreApplication.processEvents(
                QtCore.QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents
            )
        return self._job != expected_job

    def _recording_resume_pending(self):
        if (self.root / "resume_recording.json").is_file():
            return True
        recorder = self.recorder
        if recorder is not None:
            pending_fn = getattr(recorder, "pending", None)
            if callable(pending_fn):
                try:
                    if pending_fn() is True:
                        return True
                except Exception:
                    pass
        return False

    def review_guide_policy_mcp(self, args):
        from . import guide_control, offline_review
        if not guide_control.valid_review(args, internal=True) or not self._consume_mcp_request(args["request_id"]):
            return {"error": "유효한 새 검증 요청이 필요합니다."}
        if (self._closing or self._job or self._recording or self.block_play() or self.is_auto_paused_for_update()
                or getattr(self, "_crash_resume_pending", False) or getattr(self, "_vision_play_sync_busy", False)):
            return {"error": "진행 중인 작업이 있어 검증을 시작할 수 없습니다."}
        directory = self.root.parent / "guide_studies" / args["study"]
        fingerprint = args["review_sha256"]
        path = self.root / "offline_review.json"
        try:
            offline_review.register_request(self.root, args["study"], fingerprint)
            offline_review.publish_status(path, dict(stage="running", activated=False, attempts=0))
        except (ValueError, OSError):
            return {"error": "검증 자료가 없거나 해시가 다릅니다."}
        self._reset_cancel()
        self._review_active = True
        self._last_learning_error = ""
        self._set_vision_status("저장 화면 검증 중")
        QtWidgets.QApplication.instance().installEventFilter(self)
        if os.name == "nt":
            self._escape_timer.start(15)
        cancel = self._cancel
        def work():
            offline_review.review(directory, self.root / "offline_reviews", fingerprint, cancel,
                                  publish=lambda row: offline_review.publish_status(path, row))
        self._launch("vision_train", work)
        return self.learning_status()

    def learning_status(self):
        running = bool(self.is_training())
        auto_paused = self.is_auto_paused_for_update()
        if running:
            stage = "stopping" if self._cancel.is_set() else "training"
            mode = "offline_review" if self._review_active else "auto" if self._auto_job else "manual"
        elif auto_paused:
            stage = "paused_for_update"
            mode = "idle"
        elif self._last_learning_error:
            stage = "error"
            mode = "idle"
        else:
            stage = "idle"
            mode = "idle"
        if self._vision_progress_active:
            percent = self._vision_progress_percent_val
            indeterminate = bool(self._vision_progress_indeterminate)
            stage_label = self._sanitize_status_text(self._vision_progress_stage)
            detail = self._sanitize_status_text(self.vision_progress_detail.text())
            label = self._sanitize_status_text(self._vision_progress_percent.text())
        else:
            percent = None
            indeterminate = False
            stage_label = ""
            detail = self._sanitize_status_text(self.vision_status.text())
            label = ""
        return {
            "running": running,
            "stage": stage,
            "mode": mode,
            "offline_review": self._review_status(),
            "auto_enabled": bool(self.vision_auto.isChecked() and self._marker.is_file()),
            "auto_paused_for_update": auto_paused,
            "progress": {
                "percent": percent,
                "indeterminate": indeterminate,
                "stage": stage_label,
                "detail": detail,
                "label": label,
            },
            "status_text": self._sanitize_status_text(self.vision_status.text()),
            "error": self._last_learning_error,
            "last_stop_result": dict(self._last_learning_stop_result) if self._last_learning_stop_result is not None else None,
        }

    def stop_learning_mcp(self, args=None):
        for_update, arg_error = self._validate_stop_args(args)
        if arg_error:
            return {"error": arg_error}
        if self._closing:
            return {"error": "가이드를 종료하는 중입니다."}
        if for_update:
            self.pause_auto_training_for_update()
        if not self.is_training():
            stop_info = {
                "status": "already_stopped",
                "for_update": for_update,
                "auto_paused_for_update": self.is_auto_paused_for_update(),
                "error": "",
            }
            self._last_learning_stop_result = stop_info
            status = self.learning_status()
            status.update(
                result="already_stopped",
                stopped=True,
                pending=False,
                already_stopped=True,
                for_update=for_update,
            )
            return status
        self._cancel_vision()
        if not self._review_active:
            self._record_stopped_snapshot()
        finished = self._wait_for_job_finish("vision_train", self._MCP_STOP_WAIT_SEC)
        if not finished or self.is_training():
            stop_info = {
                "status": "pending",
                "for_update": for_update,
                "auto_paused_for_update": self.is_auto_paused_for_update(),
                "error": "",
            }
            self._last_learning_stop_result = stop_info
            status = self.learning_status()
            status.update(
                result="pending",
                stopped=False,
                pending=True,
                already_stopped=False,
                for_update=for_update,
            )
            return status
        err = self._last_learning_error
        outcome = "error" if err else "stopped"
        stop_info = {
            "status": outcome,
            "for_update": for_update,
            "auto_paused_for_update": self.is_auto_paused_for_update(),
            "error": err,
        }
        self._last_learning_stop_result = stop_info
        status = self.learning_status()
        status.update(
            result=outcome,
            stopped=not bool(err),
            pending=False,
            already_stopped=False,
            for_update=for_update,
        )
        return status

    _RECORDING_STARTING_STAGES = frozenset(
        {"", "starting", "imports", "stop_flags", "bindings", "focus", "capture", "screen"}
    )

    def _recorder_is_running(self):
        if self.recorder is None:
            return False
        try:
            raw = self.recorder.status()
            return bool(isinstance(raw, dict) and raw.get("running"))
        except Exception:
            return False

    def recording_status(self):
        rec_state = {}
        read_error = ""
        from_disk = False
        if self.recorder is not None:
            try:
                raw = self.recorder.status()
                if isinstance(raw, dict):
                    rec_state = raw
            except Exception as exc:
                read_error = self._sanitize_status_text(str(exc) or type(exc).__name__)
        elif not self._has_recording_state:
            disk = self._read_report(self.root / "recorder_status.json")
            if disk:
                rec_state = disk
                from_disk = True
        rec_running = (bool(rec_state.get("running")) if rec_state else False) and not from_disk
        stopping = self._job == "stop"
        running = bool(self._recording or stopping or rec_running)
        disk_error = rec_state.get("error") if (not from_disk or rec_state.get("running") is False) else ""
        error_text = self._sanitize_status_text(
            self._last_recording_error or disk_error or read_error
        )
        frames = self._safe_int(rec_state["frames"] if "frames" in rec_state else self._frames)
        events = self._safe_int(rec_state["events"] if "events" in rec_state else self._events)
        ui_frames = self._safe_int(rec_state["ui_frames"] if "ui_frames" in rec_state else self._ui_frames)
        observation_frames = self._safe_int(
            rec_state["observation_frames"] if "observation_frames" in rec_state else self._observation_frames
        )
        activity_frames = self._safe_int(
            rec_state["activity_frames"] if "activity_frames" in rec_state else self._activity_frames
        )
        activity_ui_frames = self._safe_int(
            rec_state["activity_ui_frames"] if "activity_ui_frames" in rec_state else self._activity_ui_frames
        )
        recorded_seconds = self._safe_seconds(
            rec_state["recorded_seconds"] if "recorded_seconds" in rec_state else self._last_recorded_seconds
        )
        active_seconds = self._safe_seconds(
            rec_state["active_seconds"] if "active_seconds" in rec_state else self._active_seconds
        )
        if not from_disk and rec_state:
            self._frames = frames
            self._events = events
            self._ui_frames = ui_frames
            self._observation_frames = observation_frames
            self._activity_frames = activity_frames
            self._activity_ui_frames = activity_ui_frames
            self._last_recorded_seconds = recorded_seconds
            self._active_seconds = active_seconds
        has_recorded_frames = any(
            count > 0
            for count in (frames, ui_frames, observation_frames, activity_frames, activity_ui_frames)
        )
        raw_stage = self._sanitize_diag_token(rec_state.get("stage"), default="")
        if stopping:
            stage = "stopping"
        elif running:
            if raw_stage in ("paused", "waiting"):
                stage = raw_stage
            elif raw_stage in self._RECORDING_STARTING_STAGES:
                stage = "starting"
            elif raw_stage == "recording":
                stage = "recording" if has_recorded_frames else "starting"
            else:
                stage = raw_stage
        elif error_text:
            stage = "error"
        else:
            stage = "idle"
        return {
            "running": running,
            "stage": stage,
            "frames": frames,
            "events": events,
            "ui_frames": ui_frames,
            "observation_frames": observation_frames,
            "activity_frames": activity_frames,
            "activity_ui_frames": activity_ui_frames,
            "recorded_seconds": recorded_seconds,
            "active_seconds": active_seconds,
            "resume_pending": self._recording_resume_pending(),
            "auto_paused_for_update": self.is_auto_paused_for_update(),
            "reason": self._sanitize_diag_token(rec_state.get("reason"), default=""),
            "error": error_text,
            "last_stop_result": dict(self._last_recording_stop_result) if self._last_recording_stop_result is not None else None,
        }

    def start_recording_mcp(
        self,
        args,
        *,
        on_confirmed_start=None,
        is_update_busy=None,
        is_play_busy=None,
    ):
        if not isinstance(args, dict) or set(args) != {"confirmed", "request_id", "issued_at"}:
            return {"error": "유효한 녹화 시작 요청이 필요합니다."}
        request_id = args.get("request_id")
        issued_at = args.get("issued_at")
        if not isinstance(request_id, str) or not request_id.strip() or len(request_id) > 128:
            return {"error": "유효한 요청 식별자가 필요합니다."}
        if type(issued_at) not in (int, float) or not -0.5 <= time.time() - issued_at <= 4.0:
            return {"error": "만료되었거나 유효하지 않은 시작 요청입니다."}
        if not self._consume_mcp_request(request_id):
            return {"error": "이미 처리된 시작 요청입니다."}
        if args.get("confirmed") is not True:
            return {"error": "녹화 시작에는 confirmed=true가 필요합니다."}
        if self._closing:
            return {"error": "가이드를 종료하는 중입니다."}
        if self._job == "stop":
            return {"error": "녹화를 정지하는 중입니다."}
        if self._recording or self._recorder_is_running():
            return {"error": "이미 녹화 중입니다."}
        if self.is_training():
            return {"error": "시각 AI 학습 중에는 녹화를 시작할 수 없습니다."}
        if self.is_playing():
            return {"error": "시각 AI 플레이 중에는 녹화를 시작할 수 없습니다."}
        if self._job:
            return {"error": "다른 작업이 실행 중에는 녹화를 시작할 수 없습니다."}
        if self.block_play() or (callable(is_play_busy) and is_play_busy()):
            return {"error": "로컬 자동 진행 중에는 녹화를 시작할 수 없습니다."}
        if callable(is_update_busy) and is_update_busy():
            return {"error": "업데이트 진행 중에는 녹화를 시작할 수 없습니다."}
        if self.is_auto_paused_for_update():
            return {"error": "업데이트 대기 중에는 녹화를 시작할 수 없습니다."}
        self._sync()
        if not self.record_start.isEnabled():
            return {"error": "녹화를 시작할 수 없는 상태입니다."}
        if callable(on_confirmed_start):
            on_confirmed_start()
        if (
            self._closing
            or self._recording
            or self._recorder_is_running()
            or self._job
            or self.block_play()
            or (callable(is_play_busy) and is_play_busy())
            or (callable(is_update_busy) and is_update_busy())
            or self.is_auto_paused_for_update()
        ):
            return {"error": "상태가 변경되어 녹화 시작을 취소했습니다."}
        self._start()
        status = self.recording_status()
        if not self._recording or not status.get("running"):
            detail = status.get("error") or self._sanitize_status_text(self.operation.text())
            return {"error": detail or "녹화를 시작하지 못했습니다."}
        return status

    def stop_recording_mcp(self, args=None):
        for_update, arg_error = self._validate_stop_args(args)
        if arg_error:
            return {"error": arg_error}
        if self._closing:
            return {"error": "가이드를 종료하는 중입니다."}
        if for_update:
            self.pause_auto_training_for_update()
        stopping = self._job == "stop"
        if not self._recording and not stopping:
            unlink_error = ""
            try:
                (self.root / "resume_recording.json").unlink(missing_ok=True)
            except OSError as exc:
                unlink_error = self._sanitize_status_text(str(exc) or type(exc).__name__)
            resume_pending = self._recording_resume_pending()
            err = unlink_error or ("resume_intent_remaining" if resume_pending else "")
            if err:
                self._last_recording_error = err
                stop_info = {
                    "status": "error",
                    "for_update": for_update,
                    "auto_paused_for_update": self.is_auto_paused_for_update(),
                    "resume_pending": resume_pending,
                    "error": err,
                }
                self._last_recording_stop_result = stop_info
                status = self.recording_status()
                status.update(
                    result="error",
                    stopped=False,
                    pending=False,
                    already_stopped=False,
                    for_update=for_update,
                )
                return status
            stop_info = {
                "status": "already_stopped",
                "for_update": for_update,
                "auto_paused_for_update": self.is_auto_paused_for_update(),
                "resume_pending": False,
                "error": "",
            }
            self._last_recording_stop_result = stop_info
            status = self.recording_status()
            status.update(
                result="already_stopped",
                stopped=True,
                pending=False,
                already_stopped=True,
                for_update=for_update,
            )
            return status
        if not stopping:
            self._last_recording_error = ""
            try:
                self._stop()
            except Exception as exc:
                err = self._sanitize_status_text(str(exc) or type(exc).__name__)
                self._last_recording_error = err
                stop_info = {
                    "status": "error",
                    "for_update": for_update,
                    "auto_paused_for_update": self.is_auto_paused_for_update(),
                    "resume_pending": self._recording_resume_pending(),
                    "error": err,
                }
                self._last_recording_stop_result = stop_info
                status = self.recording_status()
                status.update(
                    result="error",
                    stopped=False,
                    pending=False,
                    already_stopped=False,
                    for_update=for_update,
                )
                return status
        finished = self._wait_for_job_finish("stop", self._MCP_STOP_WAIT_SEC)
        if not finished or self._job == "stop":
            stop_info = {
                "status": "pending",
                "for_update": for_update,
                "auto_paused_for_update": self.is_auto_paused_for_update(),
                "resume_pending": self._recording_resume_pending(),
                "error": "",
            }
            self._last_recording_stop_result = stop_info
            status = self.recording_status()
            status.update(
                result="pending",
                stopped=False,
                pending=True,
                already_stopped=False,
                for_update=for_update,
            )
            return status
        rec_state = {}
        read_error = ""
        if self.recorder is not None:
            try:
                raw = self.recorder.status()
                if isinstance(raw, dict):
                    rec_state = raw
            except Exception as exc:
                read_error = self._sanitize_status_text(str(exc) or type(exc).__name__)
        unlink_error = ""
        try:
            (self.root / "resume_recording.json").unlink(missing_ok=True)
        except OSError as exc:
            unlink_error = self._sanitize_status_text(str(exc) or type(exc).__name__)
        resume_pending = self._recording_resume_pending()
        still_running = bool(self._recording or rec_state.get("running"))
        err = self._sanitize_status_text(
            self._last_recording_error
            or rec_state.get("error")
            or read_error
            or unlink_error
        )
        if not err and still_running:
            err = "recorder_still_running"
        if not err and resume_pending:
            err = "resume_intent_remaining"
        if err:
            self._last_recording_error = err
            stop_info = {
                "status": "error",
                "for_update": for_update,
                "auto_paused_for_update": self.is_auto_paused_for_update(),
                "resume_pending": resume_pending,
                "error": err,
            }
            self._last_recording_stop_result = stop_info
            status = self.recording_status()
            status.update(
                result="error",
                stopped=False,
                pending=False,
                already_stopped=False,
                for_update=for_update,
            )
            return status
        stop_info = {
            "status": "stopped",
            "for_update": for_update,
            "auto_paused_for_update": self.is_auto_paused_for_update(),
            "resume_pending": False,
            "error": "",
        }
        self._last_recording_stop_result = stop_info
        status = self.recording_status()
        status.update(
            result="stopped",
            stopped=True,
            pending=False,
            already_stopped=False,
            for_update=for_update,
        )
        return status

    @classmethod
    def _sanitize_diag_token(cls, value, *, default=""):
        if not isinstance(value, str):
            return default
        raw = value.strip()
        if not raw:
            return default
        lowered = raw.lower()
        if any(marker in lowered for marker in cls._SECRET_MARKERS):
            return "redacted"
        cleaned = re.sub(r"[^a-z0-9_]+", "_", lowered).strip("_")[:48]
        if not cleaned or any(marker in cleaned for marker in cls._SECRET_MARKERS):
            return "redacted"
        return cleaned

    @staticmethod
    def _safe_int(value):
        return _nonneg_int(value)

    @staticmethod
    def _safe_seconds(value):
        return _nonneg_seconds(value)

    @classmethod
    def _safe_int_map(cls, mapping):
        if not isinstance(mapping, dict):
            return {}
        out = {}
        for key, val in mapping.items():
            if len(out) >= 16:
                break
            if type(val) is not int or val < 0:
                continue
            cleaned = cls._sanitize_diag_token(key)
            if not cleaned or cleaned == "redacted":
                continue
            out[cleaned] = out.get(cleaned, 0) + val
        return out

    @staticmethod
    def _empty_practice_counters():
        return {
            "frames": 0,
            "predictions": 0,
            "inputs": 0,
            "retries": 0,
            "actions": {},
            "drops": {},
            "vetoes": {},
            "recoveries": {},
            "failures": {},
        }

    def _reset_cancel(self):
        self._cancel = Event()

    def _consume_mcp_request(self, request_id):
        if request_id in self._consumed_mcp_request_set:
            return False
        self._consumed_mcp_request_set.add(request_id)
        self._consumed_mcp_requests.append(request_id)
        if len(self._consumed_mcp_requests) > 256:
            stale = self._consumed_mcp_requests.pop(0)
            self._consumed_mcp_request_set.discard(stale)
        return True

    def vision_practice_status(self):
        available, candidate, ready, practice = self._vision_play_state()
        snapshot = self._vision_model_snapshot()
        model_sha256 = snapshot[0][3] if snapshot and snapshot[0] else None
        active = bool(self.is_playing() and self._play_practice)
        recording = bool(self._recording)
        training = bool(self.is_training())
        practice_ready = bool(practice and model_sha256)
        diag = self._read_report(self.root / "vision_session_status.json")
        is_practice_diag = diag.get("mode") == "practice"
        if is_practice_diag and (not active or diag.get("running") is True):
            inputs = diag.get("inputs") if isinstance(diag.get("inputs"), dict) else {}
            counters = {
                "frames": self._safe_int(inputs.get("frames")),
                "predictions": self._safe_int(inputs.get("predictions")),
                "inputs": self._safe_int(inputs.get("total")),
                "retries": self._safe_int(diag.get("retries")),
                "actions": self._safe_int_map(inputs.get("actions")),
                "drops": self._safe_int_map(inputs.get("drops")),
                "vetoes": self._safe_int_map(diag.get("vetoes")),
                "recoveries": self._safe_int_map(diag.get("recoveries")),
                "failures": self._safe_int_map(diag.get("failures")),
            }
        else:
            counters = self._empty_practice_counters()
        if active:
            if self._cancel.is_set():
                stage = "stopping"
                reason = self._sanitize_diag_token(
                    getattr(self._cancel, "_vision_cancel_reason", None) or "stopping",
                    default="stopping",
                )
            elif is_practice_diag and diag.get("running") is True:
                rest_sched = diag.get("rest_schedule") if isinstance(diag.get("rest_schedule"), dict) else {}
                if rest_sched.get("resting") is True:
                    stage = "resting"
                    rem = max(0, self._safe_int(rest_sched.get("rest_remaining_sec")))
                    reason = f"rest_{rem}s"
                else:
                    raw_stage = (
                        diag.get("state")
                        if diag.get("state") in ("waiting", "recovering")
                        else (diag.get("stage") or diag.get("state"))
                    )
                    stage = self._sanitize_diag_token(raw_stage, default="running")
                    reason = self._sanitize_diag_token(
                        diag.get("reason_code") or diag.get("last_reason_code"),
                        default="",
                    )
            else:
                stage = "starting"
                reason = ""
        elif recording:
            stage, reason = "recording", "recording_active"
        elif training:
            stage, reason = "training", "training_active"
        elif self.is_playing():
            stage, reason = "busy", "qualified_play_active"
        elif self._job:
            stage, reason = "busy", "job_active"
        elif not available:
            stage, reason = "idle", "runtime_unavailable"
        elif not candidate:
            stage, reason = "idle", "missing_model"
        elif ready:
            stage, reason = "idle", "model_qualified"
        elif not practice_ready:
            stage, reason = "idle", "practice_not_ready"
        else:
            stage = "idle"
            reason = (
                self._sanitize_diag_token(
                    diag.get("reason_code") or diag.get("last_reason_code"),
                    default="",
                )
                if is_practice_diag
                else ""
            )
        return {
            "active": active,
            "practice_ready": practice_ready,
            "performance_exam": deepcopy(getattr(self, "_performance_exam", {})),
            "model_sha256": model_sha256,
            "recording": recording,
            "training": training,
            "stage": stage,
            "counters": counters,
            "reason": reason,
        }

    def start_vision_practice_mcp(self, args, *, on_confirmed_start=None):
        if not isinstance(args, dict) or set(args) != {"confirmed", "model_sha256", "request_id", "issued_at"}:
            return {"error": "유효한 연습 플레이 시작 요청이 필요합니다."}
        request_id = args.get("request_id")
        issued_at = args.get("issued_at")
        if not isinstance(request_id, str) or not 1 <= len(request_id) <= 128:
            return {"error": "유효한 요청 식별자가 필요합니다."}
        if type(issued_at) not in (int, float) or not -0.5 <= time.time() - issued_at <= 4.0:
            return {"error": "만료되었거나 유효하지 않은 시작 요청입니다."}
        if not self._consume_mcp_request(request_id):
            return {"error": "이미 처리된 시작 요청입니다."}
        if args.get("confirmed") is not True:
            return {"error": "연습 플레이 시작에는 confirmed=true가 필요합니다."}
        expected_sha = args.get("model_sha256")
        if not isinstance(expected_sha, str) or not self._SHA256_RE.match(expected_sha):
            return {"error": "유효한 후보 모델 해시(model_sha256)가 필요합니다."}
        if self._closing:
            return {"error": "가이드를 종료하는 중입니다."}
        if self._recording:
            return {"error": "녹화 중에는 시각 AI 연습 플레이를 시작할 수 없습니다."}
        if self.is_training():
            return {"error": "시각 AI 학습 중에는 연습 플레이를 시작할 수 없습니다."}
        if self._job:
            return {"error": "이미 시각 AI 작업이 실행 중입니다."}
        if self.block_play():
            self._set_vision_status("자동 진행을 먼저 정지하세요.")
            return {"error": "자동 진행을 먼저 정지하세요."}
        available, candidate, ready, practice = self._vision_play_state()
        if not available:
            return {"error": "시각 AI 실행 환경을 찾을 수 없습니다."}
        if not candidate:
            return {"error": "학습된 후보 모델이 없습니다."}
        if ready:
            return {"error": "검증을 통과한 모델은 연습 플레이 MCP로 시작할 수 없습니다."}
        if not practice:
            return {"error": "연습 플레이 가능한 후보 모델이 아닙니다."}
        play_snapshot = self._vision_model_snapshot()
        if play_snapshot is None or play_snapshot[0] is None:
            return {"error": "모델 파일을 확인할 수 없습니다."}
        if play_snapshot[0][3] != expected_sha:
            return {"error": "후보 모델 해시가 일치하지 않습니다. 상태를 다시 조회하세요."}
        self._sync_vision()
        if self._play_mode != "practice" or not self.vision_play.isEnabled():
            return {"error": "연습 플레이를 시작할 수 없는 상태입니다."}
        if callable(on_confirmed_start):
            on_confirmed_start()
        if self._closing or self._recording or self._job or self.block_play():
            self._set_vision_status("모델 파일 또는 상태가 변경되어 시작을 취소했습니다.")
            return {"error": "상태가 변경되어 시작을 취소했습니다."}
        available2, candidate2, ready2, practice2 = self._vision_play_state()
        if (
            not available2
            or not candidate2
            or ready2
            or not practice2
            or self._vision_model_snapshot() != play_snapshot
        ):
            self._set_vision_status("모델 파일 또는 상태가 변경되어 시작을 취소했습니다.")
            return {"error": "모델 파일 또는 상태가 변경되어 시작을 취소했습니다."}
        self._start_vision_play_job(practice=True, expected_snapshot=play_snapshot)
        return self.vision_practice_status()

    def stop_vision_practice_mcp(self):
        if self.is_playing() and self._play_practice:
            self._cancel_vision(reason="manual_stop")
        return self.vision_practice_status()

    def _start_vision_play_job(self, *, practice, expected_snapshot):
        self._play_practice = bool(practice)
        self._reset_cancel()
        self._judge_cancel = Event()
        self._active_snapshot = None
        if self._play_practice:
            self._set_vision_status("연습 플레이 준비 중")
        else:
            self._set_vision_status(self.vision_play.text() + " 준비 중")
        QtWidgets.QApplication.instance().installEventFilter(self)
        if os.name == "nt":
            import ctypes
            ctypes.windll.user32.GetAsyncKeyState.restype = ctypes.c_short
            ctypes.windll.user32.GetAsyncKeyState(0x1B)
            self._escape_timer.start(15)
        run_id = self._next_run_id()
        cancel_ev = self._cancel
        emit = self._make_progress_emitter(run_id, cancel_ev)

        def run():
            if self._require_review and (expected_snapshot is None or self._review_lock()):
                return "저장 화면 검증 결과나 모델이 바뀌어 시작을 취소했습니다."
            if expected_snapshot is not None and self._vision_model_snapshot() != expected_snapshot:
                return "모델 파일이 변경되어 AI 플레이를 취소했습니다."
            from .vision_session import run as play
            return play(
                self.root,
                cancel_ev,
                emit,
                preview=False,
                practice=bool(practice),
                expected_files=expected_snapshot,
            )

        win = self.window()
        minimize_fn = getattr(win, "_focus_self_for_vision_practice", None) if win is not self else None
        if callable(minimize_fn):
            minimize_fn()
        self._launch("vision_play", run, run_id=run_id)

    def _toggle_training(self):
        if self.is_training():
            self._cancel_vision()

    def _toggle_play(self):
        if not self.is_playing():
            self._crash_resume_cancelled = False
            self._crash_resume_pending = False
            self._stop_crash_resume_latch()
            self._vision("vision_play")

    def _continue_vision_play(self, *, skip_flag=False):
        if not skip_flag:
            self._vision_play_sync_busy = False
        crash_pending = bool(getattr(self, "_crash_resume_pending", False))
        if getattr(self, "_crash_resume_cancelled", False) or (crash_pending and self._crash_resume_esc_hit()):
            self._abort_crash_resume()
            return
        if self._closing or not self._vision_allowed("vision_play") or self.is_playing():
            if crash_pending:
                self._abort_crash_resume()
            return
        if crash_pending:
            self._crash_resume_pending = False
            self._stop_crash_resume_latch()
        play_snapshot = self._vision_model_snapshot()
        self._start_vision_play_job(practice=True, expected_snapshot=play_snapshot)

    def _vision(self, job):
        if job != "vision_play" or not self._vision_allowed(job):
            return
        if getattr(self, "_crash_resume_pending", False) and (
            getattr(self, "_crash_resume_cancelled", False) or self._crash_resume_esc_hit()
        ):
            self._abort_crash_resume()
            return
        if not os.environ.get("PYTEST_CURRENT_TEST") and self._review_status().get("stage")!="review_passed":
            if getattr(self, "_vision_play_sync_busy", False):
                return
            self._vision_play_sync_busy = True
            self._set_vision_status("최신 모델 확인 중")

            def sync_then_play():
                try:
                    from .github_sync import sync_latest_models
                    sync_latest_models(self.root, force=True)
                except Exception:
                    pass
                QtCore.QTimer.singleShot(0, self, self._continue_vision_play)

            Thread(target=sync_then_play, daemon=True, name="github-preplay-sync").start()
            return
        self._continue_vision_play(skip_flag=True)

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.KeyPress and event.key() == QtCore.Qt.Key_Escape:
            if self._job in _PLAYBACK or self._review_active:
                self._cancel_vision(reason="escape")
            elif getattr(self, "_crash_resume_pending", False):
                self._abort_crash_resume()
        return super().eventFilter(obj, event)

    def _check_escape(self):
        from . import demo_recording as demo
        if (self._job in _PLAYBACK or self._review_active) and demo.physical_esc_triggered():
            self._cancel_vision(reason="escape")
        elif getattr(self, "_crash_resume_pending", False) and self._crash_resume_esc_hit():
            self._abort_crash_resume()

    def _end_escape_watch(self):
        self._escape_timer.stop()
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)

    def _stop_vision(self):
        self._cancel_vision(reason="manual_stop")

    def _cancel_vision(self, reason=None):
        if getattr(self, "_crash_resume_pending", False):
            self._abort_crash_resume()
        if self._job in _VISION:
            if self._job in _PLAYBACK and not self._cancel.is_set():
                self._cancel._vision_cancel_reason = reason or "manual_stop"
            self._cancel.set()
            self._judge_cancel.set()
            self._end_escape_watch()
            self._set_vision_status("시각 AI 정지 중")
            self._sync_vision()

    def _open_folder(self):
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            if not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self.root))):
                self._set_rec_state("폴더 오류", "error")
                self._set_operation("저장 폴더를 열 수 없습니다.")
        except OSError as exc:
            self._set_rec_state("폴더 오류", "error")
            self._set_operation(str(exc))

    @staticmethod
    def _is_game_process_alive():
        from .game_frames import is_game_process_alive
        return is_game_process_alive()

    def should_auto_resume_vision_play(self, *, crash_restarted=False, is_game_alive_fn=None):
        if not crash_restarted or self._closing or self._recording or self._job or self.block_play():
            return False
        if not self._vision_allowed("vision_play"):
            return False
        status_path = self.root / "vision_session_status.json"
        try:
            if not status_path.is_file() or (time.time() - status_path.stat().st_mtime) > 1800.0:
                return False
        except OSError:
            return False
        diag = self._read_report(status_path)
        if diag.get("running") is not True:
            return False
        if str(diag.get("ended_at") or "").strip():
            return False
        if str(diag.get("cancel_reason") or "").strip():
            return False
        stop_codes = ("escape", "cancelled", "manual_stop", "app_close", "emergency_stop")
        if str(diag.get("reason_code") or "").strip() in stop_codes:
            return False
        if str(diag.get("last_reason_code") or "").strip() in stop_codes:
            return False
        try:
            from . import vision_io_core as bot
            for flag in (bot.STOP_FLAG, bot.OVERLAY_STOP_FLAG, bot.STREAM_STOP_FLAG):
                if flag.exists():
                    return False
        except Exception:
            return False
        alive_fn = is_game_alive_fn or self._is_game_process_alive
        return bool(alive_fn())

    def _stop_crash_resume_latch(self):
        latch = getattr(self, "_crash_resume_latch", None)
        self._crash_resume_latch = None
        if latch is not None:
            try:
                latch.stop()
            except Exception:
                pass

    def _crash_resume_esc_hit(self):
        latch = getattr(self, "_crash_resume_latch", None)
        if latch is not None and getattr(latch, "triggered", False):
            return True
        try:
            from . import demo_recording as demo
            return bool(demo.physical_esc_triggered())
        except Exception:
            return False

    def _abort_crash_resume(self):
        self._crash_resume_cancelled = True
        self._crash_resume_pending = False
        self._crash_resume_seq = int(getattr(self, "_crash_resume_seq", 0)) + 1
        self._stop_crash_resume_latch()
        if self._job not in _PLAYBACK:
            self._end_escape_watch()
        if not self._closing and not self._job:
            self._set_vision_status("시각 AI 정지됨")

    def resume_vision_play_after_crash(self, *, crash_restarted=False, is_game_alive_fn=None):
        if not self.should_auto_resume_vision_play(
            crash_restarted=crash_restarted,
            is_game_alive_fn=is_game_alive_fn,
        ):
            return False
        self._stop_crash_resume_latch()
        self._crash_resume_cancelled = False
        self._crash_resume_pending = True
        seq = int(getattr(self, "_crash_resume_seq", 0)) + 1
        self._crash_resume_seq = seq
        try:
            from . import demo_recording as demo
            self._crash_resume_latch = demo.PhysicalEscLatch(
                hook=not bool(os.environ.get("PYTEST_CURRENT_TEST")),
                on_trigger=None,
            ).start()
        except Exception:
            self._crash_resume_latch = None
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
        if os.name == "nt":
            try:
                import ctypes
                ctypes.windll.user32.GetAsyncKeyState.restype = ctypes.c_short
                ctypes.windll.user32.GetAsyncKeyState(0x1B)
            except Exception:
                pass
            self._escape_timer.start(15)

        def _kickoff():
            if (
                seq != getattr(self, "_crash_resume_seq", 0)
                or getattr(self, "_crash_resume_cancelled", False)
                or self._crash_resume_esc_hit()
                or not self.should_auto_resume_vision_play(
                    crash_restarted=True,
                    is_game_alive_fn=is_game_alive_fn,
                )
            ):
                if getattr(self, "_crash_resume_pending", False):
                    self._abort_crash_resume()
                return
            self._vision("vision_play")

        QtCore.QTimer.singleShot(1200, self, _kickoff)
        return True

    def resume_on_launch(self, play_resumed=False):
        intent = self.root / "resume_recording.json"
        if not intent.is_file():
            return False
        if play_resumed or self.block_play():
            intent.unlink(missing_ok=True)
            self._set_rec_state("재개 취소", "warn")
            self._set_operation("자동 진행 중이라 녹화 재개를 취소했습니다.")
            return False
        self._start(resume=True)
        return True

    def _start(self, *, resume=False):
        if self._recording or self._job:
            return
        if self.block_play():
            self._set_rec_state("차단됨", "warn")
            self._set_operation("로컬 자동 진행을 먼저 정지하세요.")
            return
        self.recorder = None
        self._reset_recording_metrics()
        try:
            from .demo_recording import DemoRecorder
            self.recorder = DemoRecorder(self.root)
            if resume:
                self.recorder.start(resume=True)
            else:
                self.recorder.start()
        except Exception as exc:
            detail = str(exc) if self.recorder and isinstance(exc, RuntimeError) else None
            if not detail:
                detail = f"녹화 구성 요소 설치를 확인하세요 ({type(exc).__name__})."
            self._last_recording_error = self._sanitize_status_text(detail)
            self._set_rec_state("시작 실패", "error")
            self._set_operation(f"녹화 시작 실패: {detail}")
            return
        from ai_direction_guide import is_town_zone
        self.speed = SpeedTimers(self.root, is_town_zone)
        self._last_recording_error = ""
        self._recording = True
        self._tracking = _Progress(time.monotonic())
        self._target = None
        if not resume and os.name == "nt" and QtGui.QGuiApplication.platformName() == "windows":
            try:
                from .controller import game_target
                import psutil
                hwnd, pid = game_target()
                self._target = hwnd, pid, psutil.Process(pid).create_time()
            except Exception:
                pass  # Never show over an unverified window.
        self.timer.start(150)
        self._upload_job_seq += 1
        self._upload_done_visible = False
        self._upload_state_pill.setText("대기")
        self._upload_state_pill.setStyleSheet(_pill_qss("idle"))
        self._upload_status_label.setText("")
        self._upload_progress_bar.setValue(0)
        self._upload_box.hide()
        win = self.window()
        minimize_fn = getattr(win, "_focus_self_for_recording", None) if win is not self else None
        if callable(minimize_fn):
            minimize_fn()
        self._sync()
        self._poll()
        if self._recording:
            self._refresh_history()

    def _poll(self):
        if self._closing or self._job or not self._recording:
            return
        state = self.recorder.status()
        if state.get("target"):
            self._target = state["target"]
        if "frames" in state:
            self._frames = self._safe_int(state["frames"])
        if "events" in state:
            self._events = self._safe_int(state["events"])
        if "ui_frames" in state:
            self._ui_frames = self._safe_int(state["ui_frames"])
        if "observation_frames" in state:
            self._observation_frames = self._safe_int(state["observation_frames"])
        if "activity_frames" in state:
            self._activity_frames = self._safe_int(state["activity_frames"])
        if "activity_ui_frames" in state:
            self._activity_ui_frames = self._safe_int(state["activity_ui_frames"])
        self._counts = self._format_counts()
        # A pause rotates the folder, but the recorder clock spans the whole run.
        folders = state.get("recording_folders", (state.get("session"),))
        if folders != self._folders:
            self._folders = folders
            for folder in folders:
                self._saved_seconds -= self._saved.pop(folder, 0.0)
        if "recorded_seconds" in state:
            recorded_seconds = self._safe_seconds(state["recorded_seconds"])
            self._seconds = recorded_seconds
            self._last_recorded_seconds = recorded_seconds
        if "active_seconds" in state:
            self._active_seconds = self._safe_seconds(state["active_seconds"])
        self.ui_count.setText(
            f"이번 녹화 별도 UI {self._ui_frames:,}장, 활동 UI {self._activity_ui_frames:,}장"
        )
        title, detail = self._tracking.read(state, time.monotonic())
        if state["running"] and state.get("stage") == "waiting":
            title = "녹화 재개 대기"
            detail = "POE2를 전면에 열어 주세요."
        color = "#ff6870" if self._tracking.live else "#ffbf47"
        tone = ("cyan" if self._tracking.live and self._tracking.ui_only else
                "live" if self._tracking.live else "warn")
        self._recording = state["running"]
        if not self._recording:
            self._stop_generation += 1
            self._saved_seconds += self._seconds
            self._folders = ()
            self._seconds = 0.0
        counts = self._update_counts()
        self._live.setVisible(self._recording)
        if self._recording:
            self._live.setText(_clean_visible(f"{title}  {detail}  {counts}"))
        if not self._recording:
            self._refresh_history()
            self.timer.stop()
            self._hide_badge()
            color = "#e3effd"
            tone = "idle"
            self._sync()
        elif self._target:
            try:
                if self._badge is None:
                    self._badge = _RecorderBadge(self)
                self._badge.present(self._target, title, counts, color)
            except Exception:
                self._hide_badge()
                detail += ", 상태 표시창 사용 불가"
        reason = state.get("reason")
        if not self._recording or reason or state.get("error"):
            if self._recording and reason == "focus_lost":
                message = "게임 창 복귀 대기"
            elif self._recording and reason == "rearming":
                message = state.get("message") or ""
            elif self._recording and reason in _PAUSE_REASON_MESSAGES:
                message = state.get("message") or _PAUSE_REASON_MESSAGES[reason]
            else:
                message = state.get("message") or reason
            detail = ", ".join(filter(None, (detail, message, state.get("error"))))
        self._set_rec_state(title, tone, op_color=color)
        self._set_operation(f"{title}: {detail}" if detail else title)

    def _hide_badge(self):
        if self._badge is not None:
            self._badge.hide()
            self._badge.deleteLater()
            self._badge = None

    def _stop(self):
        if self._recording and not self._job:
            try:
                raw = self.recorder.status()
                if isinstance(raw, dict):
                    if "frames" in raw:
                        self._frames = self._safe_int(raw["frames"])
                    if "events" in raw:
                        self._events = self._safe_int(raw["events"])
                    if "ui_frames" in raw:
                        self._ui_frames = self._safe_int(raw["ui_frames"])
                    if "observation_frames" in raw:
                        self._observation_frames = self._safe_int(raw["observation_frames"])
                    if "activity_frames" in raw:
                        self._activity_frames = self._safe_int(raw["activity_frames"])
                    if "activity_ui_frames" in raw:
                        self._activity_ui_frames = self._safe_int(raw["activity_ui_frames"])
                    if "recorded_seconds" in raw:
                        self._last_recorded_seconds = self._safe_seconds(raw["recorded_seconds"])
                    if "active_seconds" in raw:
                        self._active_seconds = self._safe_seconds(raw["active_seconds"])
            except Exception:
                pass
            self.recorder.cancel()
            self.timer.stop()
            self._hide_badge()
            self._set_rec_state("정지 중", "warn")
            self._set_operation("녹화 정지 중")
            self._launch("stop", self.recorder.stop)

    def _launch(self, job, task, *, run_id=None):
        if run_id is None:
            run_id = self._next_run_id()
        self._active_run_id = run_id
        self._job = job
        self._sync()

        def work():
            try:
                result = task()
            except Exception as exc:
                if not self._closing and run_id == self._active_run_id:
                    try:
                        self._run_finished.emit(run_id, str(exc) or type(exc).__name__, None)
                    except RuntimeError:
                        pass
            else:
                if not self._closing and run_id == self._active_run_id:
                    try:
                        self._run_finished.emit(run_id, "", result)
                    except RuntimeError:
                        pass
        self._worker = Thread(target=work, name=f"demo-{job}")
        self._worker.start()

    @QtCore.Slot(str, object)
    def _done(self, error, result):
        if self._closing:
            return
        self._active_run_id = 0
        job, self._job = self._job, None
        if job == "vision_train" and self._review_active:
            self._end_escape_watch()
            self._review_active = False
            self._last_learning_error = "저장 화면 검증 오류" if error else ""
            if error or self._cancel.is_set():
                from .offline_review import publish_status
                report = self._review_status()
                report.update(stage="incomplete" if error else "stopped", activated=False, next="resume_review")
                try:
                    publish_status(self.root / "offline_review.json", report)
                except OSError:
                    self._last_learning_error = "검증 결과 저장 오류"
            self._set_vision_status(self._last_learning_error or self._review_lock() or "저장 화면 검증 완료")
            self._sync()
            return
        if job == "interaction_demo":
            if error:
                self._demo_result.update(state="blocked", message=self._sanitize_status_text(error))
            else:
                self._demo_flow, report = result
                self._demo_result.update(report)
            self._set_operation(self._demo_result["message"])
            self._sync()
            return
        if job == "input_options":
            if not error and isinstance(result, dict) and result.get("step") in ("selector","wasd","restore_selector","point_wasd","check_wasd"):
                self._wasd_flow = result
                result = {"wasd":"WASD 선택 요청", "point_wasd":"WASD 위치 확인", "check_wasd":"입력 화면 재확인"}.get(result["step"],"입력 방식 목록 열기 요청")
            self._input_result = dict(self._input_result, state="blocked" if error else "sent",
                                      message=self._sanitize_status_text(error) if error else str(result))
            self._set_operation(self._input_result["message"])
            self._sync()
            return
        if job in _VISION:
            self._end_escape_watch()
            if job == "vision_play":
                self._play_practice = False
            cancelled = self._cancel.is_set()
            status_text = ("시각 AI 정지" if cancelled else
                           f"작업 실패: {error}" if error else str(result))
            if job == "vision_train":
                failed_result = (not error and not cancelled
                                 and self._is_failed_train_result(status_text))
                self._last_learning_error = (
                    self._sanitize_status_text(error)
                    if error
                    else self._sanitize_status_text(status_text)
                    if failed_result
                    else ""
                )
                self._refresh_exam()
                idle_auto_check = (self._auto_job and not self._attempted
                                   and not self._vision_progress_seen)
                completed = (not error and not cancelled and not failed_result
                             and self._is_settled_train_result(status_text))
                skipped = self._is_skipped_train_result(status_text)
                if cancelled:
                    self._record_stopped_snapshot()
                elif completed:
                    self._stopped_snapshot = None
                    self._stopped_pending = None
                    self._save_stopped_state()
                self._active_snapshot = None
                if error or cancelled or failed_result or (not idle_auto_check and not completed):
                    self._reset_vision_progress()
                elif completed:
                    if self._auto_job and skipped:
                        self._reset_vision_progress()
                    else:
                        self._finish_vision_progress(status_text)
                self._vision_progress_seen = False
            self._set_vision_status(status_text)
            if self._auto_job:
                self._auto_job = False
                if self._attempted or error:
                    self._auto_log(self.vision_status.text())
                self._attempted = False
                if self.vision_auto.isChecked():
                    self._set_auto_status(self.vision_status.text())
            self._sync()
            return
        if job == "stop":
            self._last_recording_error = self._sanitize_status_text(error) if error else ""
            self._poll()
            if self._recording:
                self.timer.start(150)
            elif not error and not os.environ.get("PYTEST_CURRENT_TEST"):
                self._upload_recordings_async(auto=True)
        if error:
            self._set_rec_state("작업 실패", "error")
            self._set_operation(f"작업 실패: {error}")
        self._sync()

    def _refresh_github_sync_badge(self):
        return

    def _set_sync_ui_state(self, pill_text, tone, detail=""):
        return

    def _connect_github_sync(self):
        return

    def _startup_sync_async(self):
        if self._closing:
            return
        self._auto_sync_models_async(force=True)
        if not self._recording:
            self._upload_recordings_async(auto=True)

    @QtCore.Slot(dict)
    def _on_upload_progress(self, info):
        if self._closing or not isinstance(info, dict):
            return
        if "job_seq" in info and int(info.get("job_seq") or 0) != self._upload_job_seq:
            return
        if self._recording:
            return
        phase = str(info.get("phase") or "")
        pct = max(0, min(100, int(round(float(info.get("percent") or 0.0)))))
        sent_mb = float(info.get("sent_bytes") or 0) / (1024.0 * 1024.0)
        total_mb = float(info.get("total_bytes") or 0) / (1024.0 * 1024.0)
        s_idx = int(info.get("session_index") or 1)
        s_tot = int(info.get("session_total") or 1)
        prefix = f"{s_idx}/{s_tot} · " if s_tot > 1 else ""
        if phase == "idle":
            if not self._upload_done_visible:
                self._upload_box.hide()
            return
        self._upload_box.show()
        if phase == "packaging":
            self._upload_done_visible = False
            self._upload_state_pill.setText(f"전송 준비 {pct}%")
            self._upload_state_pill.setStyleSheet(_pill_qss("cyan"))
            self._upload_status_label.setText(f"녹화 압축 준비 중... ({prefix}{pct}%)")
            self._upload_progress_bar.setStyleSheet(self._vision_progress_bar_qss(False))
            self._upload_progress_bar.setValue(pct)
        elif phase == "uploading":
            self._upload_done_visible = False
            self._upload_state_pill.setText(f"전송 중 {pct}%")
            self._upload_state_pill.setStyleSheet(_pill_qss("cyan"))
            self._upload_status_label.setText(f"학습 서버로 자동 전송 중... ({prefix}{sent_mb:.1f} / {total_mb:.1f} MB)")
            self._upload_progress_bar.setStyleSheet(self._vision_progress_bar_qss(False))
            self._upload_progress_bar.setValue(pct)
        elif phase == "done":
            self._upload_done_visible = True
            self._upload_state_pill.setText("✔ 전송 완료")
            self._upload_state_pill.setStyleSheet(_pill_qss("mint"))
            stamp = time.strftime("%H:%M:%S")
            self._upload_status_label.setText(f"학습 서버 전송 완료 (총 {total_mb:.1f} MB, {stamp}) — 앱을 종료해도 됩니다")
            self._upload_progress_bar.setStyleSheet(self._vision_progress_bar_qss(False))
            self._upload_progress_bar.setValue(100)
        elif phase in ("backoff", "error"):
            self._upload_done_visible = False
            if phase == "error" and info.get("reason") == "no_token":
                self._upload_state_pill.setText("동기화 인증 대기")
                self._upload_status_label.setText("GitHub 동기화 토큰을 확인하는 중입니다")
            else:
                self._upload_state_pill.setText("자동 재시도 대기")
                self._upload_status_label.setText("네트워크 대기 중 (잠시 후 자동 재전송)")
            self._upload_state_pill.setStyleSheet(_pill_qss("warn"))
            self._upload_progress_bar.setStyleSheet(self._vision_progress_bar_qss(False))
            self._upload_progress_bar.setValue(pct)

    def _upload_recordings_async(self, *, auto=False):
        _ = auto
        active_sessions = set()
        if self._recording:
            try:
                cur_sess = str((self.recorder.status() or {}).get("session") or "").strip()
                if cur_sess:
                    active_sessions.add(cur_sess)
            except Exception:
                pass
        job_seq = self._upload_job_seq

        def work():
            try:
                from .github_sync import upload_pending_recordings
                upload_pending_recordings(
                    self.root,
                    active_sessions=active_sessions,
                    progress_cb=lambda info: (
                        self.upload_progress.emit(dict(info, job_seq=job_seq)) if not self._closing else None
                    ),
                )
            except Exception:
                if not self._closing:
                    try:
                        self.upload_progress.emit({"phase": "error", "job_seq": job_seq, "sent_bytes": 0, "total_bytes": 0, "percent": 0.0})
                    except RuntimeError:
                        pass

        Thread(target=work, daemon=True, name="github-sync-upload").start()

    def _upload_recordings_clicked(self):
        return

    def _auto_sync_models_async(self, *, force=False):
        self._download_models_async(silent=True, force=force)

    def _scheduled_sync_models_async(self):
        if self._closing:
            return
        self._auto_sync_models_async(force=False)
        if not self._recording:
            self._upload_recordings_async(auto=True)

    def _download_models_async(self, *, silent=False, force=True):
        _ = silent

        def work():
            try:
                from .github_sync import sync_latest_models
                sync_latest_models(self.root, force=force)
            except Exception:
                return

        Thread(target=work, daemon=True, name="github-sync-models").start()

    def _download_models_clicked(self):
        return

    def shutdown(self):
        self._closing = True
        self._crash_resume_cancelled = True
        self._crash_resume_pending = False
        self._stop_crash_resume_latch()
        self._auto_timer.stop()
        self._judge_cancel.set()
        self._end_escape_watch()
        self.timer.stop()
        self._fade.stop()
        self._exam_history_section.stop_animation()
        for anim in self._exam_bar_anims:
            anim.stop()
        self._hide_badge()
        if self._job in _PLAYBACK and not self._cancel.is_set():
            self._cancel._vision_cancel_reason = "app_close"
        self._cancel.set()
        if self._worker and not self._auto_job:
            self._worker.join()
        if self._recording and self.recorder.status()["running"]:
            self.recorder.shutdown()
        self._recording = False
        self._upload_job_seq = 0
        self._play_practice = False
        self._sync()
