import os
from pathlib import Path
import time
import json
from threading import Event, Lock, Thread
from typing import Callable

from PySide6 import QtCore, QtGui, QtWidgets
from . import learning_history
from .demo_speed import BASE_SECONDS, SpeedTimers, speed_points

_PLAYBACK = ("vision_preview", "vision_play")
_VISION = ("vision_train", *_PLAYBACK)
_automatic_lock = Lock()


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


def _summary(data):
    if not isinstance(data, dict):
        return str(data)
    names = {"frames": "프레임", "events": "입력", "samples": "표본", "sessions": "세션",
             "teacher": "OpenAI", "attempts": "호출 시도", "reserved_usd": "예약액 $",
             "usage_usd": "확인된 토큰 비용 $", "usage_unknown": "사용량 미확인 건수",
             "input_tokens": "입력 토큰", "output_tokens": "출력 토큰",
             "cached": "재사용", "graded": "새 채점", "failed": "채점 중단",
             "cache_error": "캐시 저장 실패",
             "accuracy": "정확도", "baseline": "기준", "reason": "사유",
             "train_samples": "누적 학습", "validation_samples": "누적 검증",
             "new_samples": "신규", "checkpoint_saved": "체크포인트 저장",
             "sufficient": "자료 충분", "promoted": "새 모델 적용", "status": "상태"}
    def format_value(value):
        if isinstance(value, bool):
            return "예" if value else "아니요"
        if isinstance(value, float):
            return f"{value:.4g}"
        return _summary(value)
    return "  ·  ".join(f"{names.get(k, k)} {format_value(v)}" for k, v in data.items())


class _Progress:
    def __init__(self, now):
        self.started = self.changed = now
        self.frames = 0
        self.ui_frames = 0
        self.ui_only = False
        self.live = False

    def read(self, state, now):
        frames = state["frames"]
        ui_frames = state.get("ui_frames", 0)
        if frames != self.frames or ui_frames != self.ui_frames:
            self.ui_only = ui_frames > self.ui_frames and frames == self.frames
            self.live = frames > self.frames or self.ui_only
            self.ui_frames = ui_frames
            self.frames = frames
            self.changed = now
        gap = now - self.changed
        elapsed = int(now - self.started)
        detail = f"경과 {elapsed // 60:02}:{elapsed % 60:02}"
        if gap > 2 and state["running"]:
            detail += f" · 프레임 증가 없음 {gap:.1f}초"
        if not state["running"]:
            title = "녹화 종료"
        elif state.get("stage") == "paused" or state.get("reason") == "focus_lost":
            title = "일시 정지"
        elif gap > 2:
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
        self.setStyleSheet("QLabel {background:#101721;color:white;padding:6px 10px;"
                           "font-size:14px;font-weight:bold;}")

    def present(self, target, title, counts, color):
        import ctypes
        from ctypes import wintypes
        from .demo_recording import _client, _target
        if _target(target) != target:
            self.hide()
            return
        x, y, width, height = _client(target[0])
        self.setText(f'<span style="color:{color}">● {title}</span>　{counts}')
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


class LearningPage(QtWidgets.QWidget):
    judge_progress = QtCore.Signal(str)
    history_ready = QtCore.Signal(int, object)
    progress = QtCore.Signal(str)
    finished = QtCore.Signal(str, object)

    def __init__(self, block_play: Callable[[], bool], root=None):
        super().__init__()
        self.root = (Path(root) if root is not None else
                     Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData/Local") / "Poe2Guide/training")
        self.block_play = block_play
        self.recorder = None
        self._recording = False
        self._badge = self._target = None
        self._closing = False
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.shutdown)
        self._job = None
        self._worker = None
        self._cancel = Event()
        self.setObjectName("LearningPage")
        self.setStyleSheet("""
            #LearningPage {background:#0b1018;}
            #LearningPage QLabel {color:#cedff3; font-size:14px;}
            #LearningPage QLabel#Title {font-size:22px; font-weight:bold; color:#eff7ff;}
            #LearningPage QPushButton {background:#162236; color:#daeafd; border:1px solid #30435c;
                border-radius:8px; padding:8px 14px;}
            #LearningPage QPushButton:hover {background:#244465;}
            #LearningPage QPushButton:disabled {color:#667990; background:#101824;}
            #LearningPage QPushButton#Folder {color:#70dbff; text-align:left; border:none;}
        """)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setStyleSheet("QScrollArea, QWidget#LearningBody {background:#0b1018;}")
        outer.addWidget(scroll)
        body = QtWidgets.QWidget()
        body.setObjectName("LearningBody")
        scroll.setWidget(body)
        layout = QtWidgets.QVBoxLayout(body)
        layout.setSizeConstraint(QtWidgets.QLayout.SetMinimumSize)
        layout.setContentsMargins(24, 24, 24, 20)
        layout.setSpacing(15)

        def label(text):
            widget = QtWidgets.QLabel(text)
            widget.setTextFormat(QtCore.Qt.PlainText)
            widget.setWordWrap(True)
            layout.addWidget(widget)
            return widget

        label("학습").setObjectName("Title")
        label("자동 진행을 정지하고 직접 플레이하세요. 게임 화면과 게임 조작 입력만 녹화하며 녹화 자료는 이 PC에만 저장됩니다.")
        folder = QtWidgets.QPushButton(str(self.root))
        folder.setObjectName("Folder")
        folder.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        folder.setToolTip("저장 폴더 열기")
        folder.clicked.connect(self._open_folder)
        layout.addWidget(folder)
        self.operation = label("대기 중")
        self._saved = {}
        self._saved_seconds = 0.0
        self._stop_generation = 0
        self._folders = ()
        self._seconds = 0.0
        self._counts = "프레임 0  ·  입력 0"
        self.counts = label("누적 00:00:00  ·  " + self._counts)
        self.teacher = QtWidgets.QCheckBox("API 채점 후 로컬 학습")
        self.teacher.setStyleSheet("color:#cedff3")
        layout.addWidget(self.teacher)
        label("선택 후 학습 시작 시 기존 OPENAI_API_KEY로 OpenAI에 잘라내고 가린 게임 화면과 행동 유형만 전송합니다. "
              "키 원문·채팅·전체 로그 제외. 한 번에 최대 100개, $1 이내. 모델은 이 PC에서 학습합니다.")
        row = QtWidgets.QHBoxLayout()
        layout.addLayout(row)
        def button(text, slot):
            widget = QtWidgets.QPushButton(text)
            widget.clicked.connect(slot)
            row.addWidget(widget)
            return widget

        label("소지품·보관함·상점과 전리품 클릭 전후는 향후 학습용으로 PC에 별도 저장합니다. 현재 학습·시험·API에서는 제외됩니다.")
        self.ui_count = label("이번 녹화 별도 UI 0장")
        self.record_start = button("녹화 시작", self._start)
        self.record_stop = button("녹화 정지", self._stop)
        self.train_start = button("누적 학습 시작", self._train)
        self.train_stop = button("학습 중지", self._cancel_training)
        row.addStretch()
        label("학습할 때마다 이전 체크포인트가 있으면 자동으로 불러와 새 자료를 추가합니다. "
              "검증 성능이 개선될 때만 사용 모델을 교체합니다. 학습 후 자동 진행은 시작되지 않습니다.")
        label("시각 AI가 학습과 검증에 다시 사용하는 원본 녹화는 계속 보관하세요. 자동으로 삭제하지 않습니다.")
        label("신경망 시각 AI · PC에 저장한 녹화만 사용 · API 채점 설정과 무관하게 API 비용 없음").setStyleSheet(
            "color:#74dbff;font-weight:bold;border-top:1px solid #30435c;padding-top:8px")
        label("호환되는 기존 시각 모델에서 이어 학습합니다. 녹화와 실제 AI 플레이 결과를 PC에서만 학습합니다. "
              "플레이는 직접 시작해야 하며 좌클릭은 차단됩니다. AI 정지를 누르면 자동 학습도 꺼집니다.")
        self._marker = self.root / "vision_auto.enabled"
        self._attempt = self.root / "vision_attempt.json"
        self._auto_job = False
        self.vision_auto = QtWidgets.QCheckBox("지속 자동 학습")
        self.vision_auto.setStyleSheet("color:#cedff3")
        layout.addWidget(self.vision_auto)
        self.vision_auto.setChecked(self._marker.is_file())
        self.vision_auto.toggled.connect(self._toggle_auto)
        self.auto_status = label("자동 학습 대기 · 30초마다 확인" if self.vision_auto.isChecked() else "자동 학습 꺼짐")
        self._judge_marker = self.root / "vision_judge.enabled"
        self._judge_cancel = Event()
        self._busy_at = self._retry_at = 0
        self._retry_snapshot = None
        self._tries = 0
        self._attempted = False
        self.vision_judge = QtWidgets.QCheckBox("자동 진행 피드백 · OpenAI API 자동 판정")
        self.vision_judge.setStyleSheet("color:#cedff3")
        layout.addWidget(self.vision_judge)
        label("지속 자동 학습과 함께 켜면 마스킹한 행동 전후 화면을 OpenAI에 보냅니다. 하루 최대 100건이며 요금이 발생할 수 있습니다.")
        self.vision_judge.setChecked(self._judge_marker.is_file())
        self.vision_judge.toggled.connect(self._toggle_judge)
        self.judge_status = label("지속 자동 학습과 함께 작동" if self.vision_judge.isChecked() else "자동 판정 꺼짐")
        self.judge_progress.connect(self.judge_status.setText)
        self.auto_history = label("")
        self._auto_log()
        self._auto_timer = QtCore.QTimer(self)
        self._auto_timer.timeout.connect(self._auto_tick)
        self._auto_timer.start(30000)
        row = QtWidgets.QHBoxLayout()
        layout.addLayout(row)
        self.vision_train = button("시각 AI 학습", lambda: self._vision("vision_train"))
        self.vision_preview = button("입력 없이 예측", lambda: self._vision("vision_preview"))
        self.vision_play = button("AI 플레이", lambda: self._vision("vision_play"))
        self.vision_stop = button("AI 정지", self._stop_vision)
        row.addStretch()
        self.vision_metrics = label("")
        self.vision_exam = label("")
        self.vision_exam.setTextFormat(QtCore.Qt.PlainText)
        self._refresh_exam()
        self.vision_status = label("대기 중 · 예측과 플레이는 Esc로 정지")
        self._escape_timer = QtCore.QTimer(self)
        self._escape_timer.timeout.connect(self._check_escape)
        self.speed = SpeedTimers(self.root)
        self.speed_rows = {}
        for kind, title in (("quest", "퀘스트"), ("map", "지도")):
            row = QtWidgets.QHBoxLayout()
            layout.addLayout(row)
            info = QtWidgets.QLabel()
            row.addWidget(info, 1)
            start = button("시작", lambda checked=False, k=kind: self._mark_speed(k, False))
            finish = button("완료", lambda checked=False, k=kind: self._mark_speed(k, True))
            self.speed_rows[kind] = title, info, start, finish
        self.result = label("")
        self._history_ui(layout)
        self.progress.connect(self._progress)
        self.finished.connect(self._done)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._poll)
        self._sync()

    def _history_ui(self, layout):
        self._segment_cache = {}
        self._reading = self._pending = False
        self.history_ready.connect(self._display_history)
        tabs = self.history_tabs = QtWidgets.QTabWidget()
        layout.addWidget(tabs, 1)
        tabs.setMinimumHeight(222)
        tabs.setStyleSheet("""
            QTabWidget::pane {border:1px solid #293e56;background:#101a28;}
            QTabBar::tab {background:#121d2c;color:#99afc9;padding:8px 18px;
                border-bottom:2px solid transparent;}
            QTabBar::tab:selected {background:#1a3047;color:#87e2ff;border-color:#56cbff;}
            QTableView {background:#0e1724;alternate-background-color:#132032;
                color:#e0edff;border:none;selection-background-color:#245477;font-size:13px;}
            QHeaderView::section {background:#1b2b40;color:#aecce9;border:none;padding:6px;}
        """)
        self._tables = []
        self._fade = QtCore.QPropertyAnimation(self)
        self._fade.setPropertyName(b"opacity")
        self._fade.setDuration(115)
        self._fade.setStartValue(.72)
        self._fade.setEndValue(1.)
        for i, (name, headers, hint) in enumerate((
            ("녹화 기록", ["구간 시각", "길이", "프레임", "입력", "상태"],
             "폴더별 구간 · 현지 수정 시각 기준(근사) · 행을 두 번 클릭하면 폴더가 열립니다."),
            ("학습 기록", ["종료 시각", "결과", "신규", "누적 학습", "검증", "정확도", "적용", "저장"],
             "적용은 새 모델, 저장은 체크포인트 기준입니다. 기존 자료는 파일 수정 시각으로 표시합니다.")
        )):
            page = QtWidgets.QWidget()
            box = QtWidgets.QVBoxLayout(page)
            if not i:
                self._live = QtWidgets.QLabel()
                self._live.setWordWrap(True)
                self._live.setStyleSheet("color:#74dbff;font-weight:bold")
                self._live.hide()
                box.addWidget(self._live)
            note = QtWidgets.QLabel(hint)
            note.setWordWrap(True)
            box.addWidget(note)
            empty = QtWidgets.QLabel("기록 확인 중…")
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

    def _open_segment(self, index):
        path = index.model().rows[index.row()][-1]
        if not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path))):
            self.operation.setText("녹화 폴더를 열 수 없습니다.")

    def _switch_history(self, index):
        self._fade.stop()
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
                self.history_ready.emit(index, (rows, durations, generation))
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
                      "학습을 실행하면 결과가 여기에 표시됩니다." if index else
                      "녹화 종료 후 구간별 기록이 갱신됩니다.")
        if self._pending:
            self._pending = False
            self._refresh_history()

    def _update_counts(self):
        total = learning_history.format_duration(self._saved_seconds + self._seconds)
        counts = f"누적 {total}  ·  {self._counts}"
        if self._recording:
            counts += "  ·  이번 " + learning_history.format_duration(self._seconds)
        self.counts.setText(counts)
        return counts

    def is_recording(self):
        # Shared exclusion callback for automation and updates.
        return self._recording or self._job in _VISION

    def is_training(self):
        return self._job in ("train", "vision_train")

    def speed_line(self, line):
        if self._recording and not self._job:
            state = self.recorder.status()
            if state.get("running"):
                self.speed.live(line, state)
                self._show_speed(state)

    def _mark_speed(self, kind, finish):
        if self._recording and not self._job:
            state = self.recorder.status()
            if state.get("running"):
                action = self.speed.finish if finish else self.speed.start
                action(kind, state)
                self._show_speed(state)

    def _show_speed(self, state):
        enabled = self._recording and not self._job and state.get("running", False)
        for kind, (title, info, start, finish) in self.speed_rows.items():
            active = kind in self.speed.active
            seconds = self.speed.elapsed(kind, state)
            detail = "측정 중" if active else "대기"
            if kind in self.speed.results:
                detail = f"완료 {speed_points(kind, seconds):+.2f}점"
            elif active and kind in self.speed.errors:
                detail = self.speed.errors[kind]
            info.setText(f"{title} 기준 {BASE_SECONDS[kind] // 60}분 · 경과 {seconds:.1f}초 · {detail}")
            start.setEnabled(bool(enabled and not active))
            finish.setEnabled(bool(enabled and active and seconds > 0 and state.get("last_frame_t") is not None))

    def _sync(self):
        self._show_speed(self.recorder.status() if self._recording else {})
        idle = not self._recording and not self._job
        self.record_start.setEnabled(idle)
        self.train_start.setEnabled(idle)
        self.teacher.setEnabled(idle)
        self.record_stop.setEnabled(self._recording and not self._job)
        self.train_stop.setEnabled(self._job == "train" and not self._cancel.is_set())
        self._sync_vision()

    @QtCore.Slot(str)
    def _progress(self, message):
        if self._job in _VISION:
            if not self._cancel.is_set():
                self.vision_status.setText(message)
        else:
            self.operation.setText(message)

    def _refresh_exam(self):
        history = self.root / "vision_exam" / "results.jsonl"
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
            for line in lines[-5:]:
                row = json.loads(line)
                old = row["previous_score"]
                score = row["score"]
                delta = "이전 점수 없음" if old is None else f"이전 {old:.2f} ({score-old:+.2f})"
                status = adopted.get(str(offset))
                if row["regressed"]:
                    status = "성능 하락 · 미채택"
                elif row["outcome"] == "기준 점수":
                    status = "기준 점수"
                elif status:
                    status = f"채택 · {status}"
                else:
                    status = "판정 중" if self._job == "vision_train" and line is lines[-1] else "미채택"
                stamp = time.strftime("%m/%d %H:%M", time.localtime(row["time"]))
                entries.append(f"{stamp} · {score:.2f}/100 · {delta} · {status}")
                offset += len(line)
            if not entries:
                raise FileNotFoundError
            title = f"고정 시험 {row['exam_id'][:8]} · {row['frames']:,}프레임 · 최근 {len(entries)}회"
            detail = "최근 " + " · ".join(f"{name} {row[key]:.2f}" for key, name in (
                ("action", "행동"), ("attack", "공격"), ("dodge", "회피"), ("aim", "조준")))
            self.vision_exam.setText("\n".join([title, detail, *reversed(entries)]))
        except FileNotFoundError:
            self.vision_exam.setText("고정 시험 · 평가 대기")
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
            self.vision_exam.setText("고정 시험 기록을 읽을 수 없습니다.")

    def _sync_vision(self):
        self.vision_stop.setEnabled(self.vision_auto.isChecked() or
                                    (self._job in _VISION and not self._cancel.is_set()))
        available = candidate = ready = False
        if not (self._closing or self._job or self._recording):
            folder = self.root.parent / "vision-policy"
            try:
                from .vision_bridge import available as installed, model_ready
                available = installed()
                candidate = available and (folder / "candidate.pt").is_file()
                ready = candidate and model_ready(folder)
            except Exception:
                available = candidate = ready = False
            parts = ["구성 요소 확인 필요" if not available else
                     "학습 필요" if not candidate else
                     "검증 통과 · 플레이 가능" if ready else "검증 미통과 · 예측만 가능"]
            try:
                metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                metrics = None
            if isinstance(metrics, dict):
                if "resumed" in metrics:
                    parts.append("이어 학습" if metrics["resumed"] else "신규 학습")
                for key in ("feedback_frames", "feedback_count", "feedback_samples", "feedback"):
                    if type(metrics.get(key)) is int:
                        parts.append(f"피드백 {metrics[key]:,}건")
                        break
                for key, title, fmt in (
                    ("active_accuracy", "행동 조합 정확도", ".1%"), ("baseline", "기준", ".1%"),
                    ("attack_precision", "공격 정밀도", ".1%"), ("attack_recall", "공격 재현율", ".1%"),
                    ("attacks", "공격 수", ","), ("dodge_recall", "회피 재현율", ".1%"),
                    ("dodges", "회피 수", ","), ("cursor_error", "조준 오차", ".3g"),
                ):
                    value = metrics.get(key)
                    if type(value) in (int, float):
                        parts.append(f"{title} {value:{fmt}}")
            self.vision_metrics.setText(" · ".join(parts))
        self.vision_train.setEnabled(bool(available))
        self.vision_preview.setEnabled(bool(candidate))
        self.vision_play.setEnabled(bool(ready))

    def _confirm_vision_play(self):
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("AI 플레이 시작 확인")
        layout = QtWidgets.QVBoxLayout(dialog)
        layout.addWidget(QtWidgets.QLabel(
            "신경망 AI가 실제 게임에 입력을 보냅니다.\n"
            "WASD 이동과 우클릭 전투만 허용합니다.\n"
            "좌클릭, 드래그, 장비 조작, 종료 명령은 차단됩니다.\n"
            "Esc를 누르면 AI 플레이가 정지합니다."))
        start = QtWidgets.QPushButton("AI 플레이 시작")
        start.setAutoDefault(False)
        start.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        start.clicked.connect(dialog.accept)
        layout.addWidget(start)
        cancel = QtWidgets.QPushButton("취소")
        cancel.setDefault(True)
        cancel.clicked.connect(dialog.reject)
        layout.addWidget(cancel)
        cancel.setFocus()
        try:
            return dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted
        finally:
            dialog.deleteLater()

    def _vision_allowed(self, job):
        if self._closing or self._job or self._recording or job not in _VISION:
            return False
        if self.block_play():
            self.vision_status.setText("자동 진행을 먼저 정지하세요.")
            return False
        self._sync_vision()
        return getattr(self, job).isEnabled()

    def _toggle_auto(self, enabled):
        if not enabled:
            self._judge_cancel.set()
            if self._auto_job:
                self._cancel.set()
        try:
            if enabled:
                self.root.mkdir(parents=True, exist_ok=True)
                self._marker.touch()
            else:
                self._marker.unlink(missing_ok=True)
            self.auto_status.setText("자동 학습 대기 · 30초마다 확인" if enabled else "자동 학습 꺼짐")
        except OSError:
            self.auto_status.setText("자동 학습 설정 저장 실패 · 폴더 권한을 확인하세요.")
        self._sync_vision()

    def _auto_log(self, message=None):
        path = self.root / "vision_auto.log"
        try:
            rows = path.read_text(encoding="utf8").splitlines() if path.is_file() else []
            if message:
                rows.append(time.strftime("%m/%d %H:%M ") + message)
                path.write_text("\n".join(rows[-100:]), encoding="utf8")
            self.auto_history.setText("최근 자동 학습 기록\n" + "\n".join(rows[-3:]) if rows else "")
        except (OSError, ValueError):
            self.auto_history.setText("자동 학습 기록 파일을 확인하세요.")

    def _toggle_judge(self, enabled):
        if not enabled:
            self._judge_cancel.set()
        try:
            if enabled:
                self.root.mkdir(parents=True, exist_ok=True)
                self._judge_marker.touch()
            else:
                self._judge_marker.unlink(missing_ok=True)
            self.judge_status.setText("지속 자동 학습과 함께 작동" if enabled else "자동 판정 꺼짐")
        except OSError:
            self.judge_status.setText("API 판정 설정 저장 실패 · 폴더 권한을 확인하세요.")

    def _auto_tick(self):
        if self._closing or not self.vision_auto.isChecked() or not self._marker.is_file():
            return
        if self._job or self._recording:
            return
        busy = self.block_play()
        judge = self.vision_judge.isChecked()
        self._judge_cancel.clear()
        self._cancel.clear()
        self._auto_job = True
        self.auto_status.setText("판정 및 학습 자료 확인 중")
        self._launch("vision_train", lambda: self._automatic(busy, judge))

    def _automatic(self, busy, judge):
        if not _automatic_lock.acquire(blocking=False):
            return "다른 자동 학습 작업 대기"
        try:
            return self._check_feedback(busy, judge)
        finally:
            _automatic_lock.release()

    def _check_feedback(self, busy, judge):
        if (judge and self._marker.is_file() and self._judge_marker.is_file()
                and not self._judge_cancel.is_set()):
            try:
                from .vision_judge import judge_pending
                counts = judge_pending(self.root, self._judge_cancel, self.judge_progress.emit)
                self.judge_progress.emit(" · ".join(
                    f"{label} {counts[key]}" for label, key in (
                        ("판정", "judged"), ("채택", "accepted"), ("불확실", "unknown"),
                        ("실패", "failed"), ("대기", "pending"))))
            except Exception:
                self.judge_progress.emit("API 판정 실패 · 다음 주기에 다시 확인")
        if self._cancel.is_set() or not self._marker.is_file():
            return "자동 학습 중지"
        now = time.monotonic()
        if now < self._retry_at or (busy and now < self._busy_at):
            return "자동 학습 대기 · 5분 간격"
        try:
            snapshot = self._snapshot(True, busy)
            if snapshot is None:
                return "자동 학습 대기 · 새 판정 16건 필요" if busy else "자동 학습 대기 · 새 자료 없음"
            if snapshot != self._retry_snapshot:
                self._retry_snapshot = snapshot
                self._tries = 0
            if self._tries >= 3:
                return "자동 학습 3회 실패 · 새 자료 대기 또는 수동 학습 필요"
            from .vision_bridge import available
            if not available():
                self._retry_at = now + 300
                return "자동 학습 대기 · 실행 환경 확인 필요"
            if busy:
                self._busy_at = now + 300
            self._attempted = True
            self._tries += 1
            self.progress.emit("자동 학습 중")
            return self._train_snapshot(snapshot, busy)
        except Exception:
            self._retry_at = time.monotonic() + 300
            raise

    def _snapshot(self, automatic, busy):
        try:
            previous = json.loads(self._attempt.read_text(encoding="utf8"))
        except (FileNotFoundError, ValueError):
            previous = {}
        if not isinstance(previous, dict):
            previous = {}
        current = {}
        added = 0
        for group in ("sessions", "vision_feedback"):
            for path in (self.root / group).glob("*/manifest.jsonl"):
                if self._cancel.is_set():
                    return None
                feedback = group == "vision_feedback"
                if feedback and not path.parent.name.startswith("api_"):
                    continue
                stat = path.stat()
                if (not stat.st_size or not path.is_file() or stat.st_nlink != 1
                        or path.resolve() != path.absolute()):
                    continue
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
        if automatic and (busy and added < 16 or not any(
                previous.get(k) != v for k, v in current.items())):
            return None
        return current

    def _train_snapshot(self, snapshot, busy):
        from .vision_bridge import train_vision
        if snapshot is None or self._cancel.is_set():
            return "학습 중지"
        self.root.mkdir(parents=True, exist_ok=True)
        flag = self.root / "vision_background.flag"
        if busy:
            flag.touch()
        try:
            result = train_vision(self.root, self._cancel, self.progress.emit)
        finally:
            if busy:
                flag.unlink(missing_ok=True)
        # The bridge reports errors as strings as well as exceptions.
        if not self._cancel.is_set():
            if "학습 완료" in result or "유지했습니다" in result:
                tmp = self._attempt.with_suffix(".tmp")
                tmp.write_text(json.dumps(snapshot), encoding="utf8")
                tmp.replace(self._attempt)
                self._retry_at = 0
                self._tries = 0
            elif self._auto_job:
                self._retry_at = time.monotonic() + 300
        return result

    def _vision(self, job):
        if not self._vision_allowed(job):
            return
        if job == "vision_play" and (not self._confirm_vision_play() or not self._vision_allowed(job)):
            return
        self._cancel.clear()
        self.vision_status.setText(getattr(self, job).text() + " 준비 중")
        if job in _PLAYBACK:
            QtWidgets.QApplication.instance().installEventFilter(self)
            if os.name == "nt":
                self._escape_timer.start(30)

        def run():
            if job == "vision_train":
                return self._train_snapshot(self._snapshot(False, False), False)
            from .vision_session import run as play
            return play(self.root, self._cancel, self.progress.emit, preview=job == "vision_preview")

        self._launch(job, run)

    def eventFilter(self, obj, event):
        if (event.type() == QtCore.QEvent.KeyPress and event.key() == QtCore.Qt.Key_Escape
                and self._job in _PLAYBACK):
            self._cancel_vision()
        return super().eventFilter(obj, event)

    def _check_escape(self):
        import ctypes
        if self._job in _PLAYBACK and ctypes.windll.user32.GetAsyncKeyState(0x1B) & 0x8000:
            self._cancel_vision()

    def _end_escape_watch(self):
        self._escape_timer.stop()
        QtWidgets.QApplication.instance().removeEventFilter(self)

    def _stop_vision(self):
        self.vision_auto.setChecked(False)
        self._cancel_vision()

    def _cancel_vision(self):
        if self._job in _VISION:
            self._cancel.set()
            self._end_escape_watch()
            self.vision_status.setText("시각 AI 정지 중")
            self._sync_vision()

    def _open_folder(self):
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            if not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self.root))):
                self.operation.setText("저장 폴더를 열 수 없습니다.")
        except OSError as exc:
            self.operation.setText(str(exc))

    def resume_on_launch(self, play_resumed=False):
        intent = self.root / "resume_recording.json"
        if not intent.is_file():
            return False
        if play_resumed or self.block_play():
            intent.unlink(missing_ok=True)
            self.operation.setText("자동 진행 중이라 녹화 재개를 취소했습니다.")
            return False
        self._start(resume=True)
        return True

    def _start(self, *, resume=False):
        if self._recording or self._job:
            return
        if self.block_play():
            self.operation.setText("로컬 자동 진행을 먼저 정지하세요.")
            return
        self.recorder = None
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
                detail = f"녹화 구성 요소 설치를 확인하세요. ({type(exc).__name__})"
            self.operation.setText(f"녹화 시작 실패 · {detail}")
            return
        from ai_direction_guide import is_town_zone
        self.speed = SpeedTimers(self.root, is_town_zone)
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
        self._sync()
        self._poll()
        if self._recording:
            self._refresh_history()

    def _poll(self):
        if self._closing or self._job or not self._recording:
            return
        state = self.recorder.status()
        self._show_speed(state)
        if state.get("target"):
            self._target = state["target"]
        self._counts = f"프레임 {state['frames']:,}  ·  입력 {state['events']:,}"
        if state.get("ui_frames"):
            self._counts += f"  ·  별도 UI {state['ui_frames']:,}장"
        # A pause rotates the folder, but the recorder clock spans the whole run.
        folders = state.get("recording_folders", (state.get("session"),))
        if folders != self._folders:
            self._folders = folders
            for folder in folders:
                self._saved_seconds -= self._saved.pop(folder, 0.0)
        self._seconds = state.get("recorded_seconds", 0.0)
        self.ui_count.setText(f"이번 녹화 별도 UI {state.get('ui_frames', 0):,}장")
        title, detail = self._tracking.read(state, time.monotonic())
        if state["running"] and state.get("stage") == "waiting":
            title = "녹화 재개 대기"
            detail = "POE2를 전면에 열어 주세요. 녹화 정지로 취소할 수 있습니다."
        color = "#ff6868" if self._tracking.live else "#ffbf47"
        self._recording = state["running"]
        if not self._recording:
            self._stop_generation += 1
            self._saved_seconds += self._seconds
            self._folders = ()
            self._seconds = 0.0
        counts = self._update_counts()
        self._live.setVisible(self._recording)
        if self._recording:
            self._live.setText(f"● {title} · 이번 녹화 합계 · {detail} · {counts}")
        if not self._recording:
            self._refresh_history()
            self.timer.stop()
            self._hide_badge()
            color = "#cedff3"
            self._sync()
        elif self._target:
            try:
                if self._badge is None:
                    self._badge = _RecorderBadge(self)
                self._badge.present(self._target, title, counts, color)
            except Exception:
                self._hide_badge()
                detail += " · 상태 표시창 사용 불가"
        reason = state.get("reason")
        if not self._recording or reason or state.get("error"):
            message = ("게임 창 복귀 대기" if self._recording and reason == "focus_lost"
                       else state.get("message") or reason)
            detail = " · ".join(filter(None, (detail, message, state.get("error"))))
        self.operation.setStyleSheet(f"QLabel {{font-size:18px;font-weight:bold;color:{color};}}")
        self.operation.setText(f"{title} · {detail}")

    def _hide_badge(self):
        if self._badge is not None:
            self._badge.hide()
            self._badge.deleteLater()
            self._badge = None

    def _stop(self):
        if self._recording and not self._job:
            self.recorder.cancel()
            self.timer.stop()
            self._hide_badge()
            self.operation.setText("녹화 정지 중")
            self._launch("stop", self.recorder.stop)

    def _train(self):
        if self._recording or self._job:
            return
        self._cancel.clear()
        opted_in = self.teacher.isChecked()
        self.teacher.setChecked(False)
        self.result.clear()
        self.operation.setText("이전 체크포인트와 새 학습 자료 확인 중")
        self._history_error = False

        def run():
            result = None
            try:
                from .demo_training import train
                result = train(self.root, self._cancel, lambda info: self.progress.emit(_summary(info)),
                               **({"api_teacher": True} if opted_in else {}))
                return result
            finally:
                try:
                    learning_history.save_run(self.root, result, failed=result is None,
                                              cancelled=self._cancel.is_set())
                except OSError:
                    self._history_error = True
        self._launch("train", run)

    def _cancel_training(self):
        self._cancel.set()
        self.operation.setText("학습 중지 중")
        self._sync()

    def _launch(self, job, task):
        self._job = job
        self._sync()

        def work():
            try:
                result = task()
            except Exception as exc:
                if not self._closing:
                    self.finished.emit(str(exc) or type(exc).__name__, None)
            else:
                if not self._closing:
                    self.finished.emit("", result)
        self._worker = Thread(target=work, name=f"demo-{job}")
        self._worker.start()

    @QtCore.Slot(str, object)
    def _done(self, error, result):
        if self._closing:
            return
        job, self._job = self._job, None
        if job in _VISION:
            self._end_escape_watch()
            if job == "vision_train":
                self._refresh_exam()
            self.vision_status.setText(f"작업 실패 · {error}" if error else
                                       "시각 AI 정지" if self._cancel.is_set() else str(result))
            if self._auto_job:
                self._auto_job = False
                if self._attempted or error:
                    self._auto_log(self.vision_status.text())
                self._attempted = False
                if self.vision_auto.isChecked():
                    self.auto_status.setText(self.vision_status.text())
            self._sync()
            return
        if job == "stop":
            self._poll()
            if self._recording:
                self.timer.start(150)
        else:
            data = dict(result or {})
            saved = data.pop("checkpoint_saved", False)
            promoted = data.pop("promoted", None)
            cancelled = self._cancel.is_set()
            complete = saved is True and not (cancelled or error)
            self.operation.setText("학습 중지" if cancelled else
                                   "누적 학습 완료" if complete else "누적 학습 미완료")
            lines = [_summary(data)] if data else []
            if promoted is not None:
                lines.append("새 모델 적용" if promoted else "기존 모델 유지")
            if complete:
                lines.append("체크포인트 저장 완료 · 시각 AI 학습과 검증을 위해 원본 녹화를 보관하세요.")
            else:
                lines.append("학습과 체크포인트 저장이 모두 완료됐는지 확인할 수 없습니다. 원본 녹화를 보관하세요.")
            if getattr(self, "_history_error", False):
                lines.append("학습 기록을 저장하지 못했습니다.")
            self.result.setText("\n".join(lines))
            self._refresh_history()
        if error:
            self.operation.setText(f"작업 실패 · {error}")
        self._sync()

    def shutdown(self):
        self._closing = True
        self._auto_timer.stop()
        self._judge_cancel.set()
        self._end_escape_watch()
        self.timer.stop()
        self._hide_badge()
        self._cancel.set()
        if self._worker and not self._auto_job:
            self._worker.join()
        if self._recording and self.recorder.status()["running"]:
            self.recorder.shutdown()
        self._recording = False
        self._sync()
