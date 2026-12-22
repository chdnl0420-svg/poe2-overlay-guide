import os
from pathlib import Path
import time
from threading import Event, Thread
from typing import Callable

from PySide6 import QtCore, QtGui, QtWidgets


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
        self.live = False

    def read(self, state, now):
        frames = state["frames"]
        if frames != self.frames:
            self.live = frames > self.frames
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
                or not user.SetWindowPos(handle, wintypes.HWND(-1), x + 12, y + 12,
                                         0, 0, 0x0011)):  # NOSIZE | NOACTIVATE
            self.hide()
            return
        if not self.isVisible():
            self.show()


class LearningPage(QtWidgets.QWidget):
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
        layout = QtWidgets.QVBoxLayout(self)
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
        folder.setToolTip("저장 폴더 열기")
        folder.clicked.connect(self._open_folder)
        layout.addWidget(folder)
        self.operation = label("대기 중")
        self.counts = label("프레임 0  ·  입력 0")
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

        self.record_start = button("녹화 시작", self._start)
        self.record_stop = button("녹화 정지", self._stop)
        self.train_start = button("누적 학습 시작", self._train)
        self.train_stop = button("학습 중지", self._cancel_training)
        row.addStretch()
        label("학습할 때마다 이전 체크포인트가 있으면 자동으로 불러와 새 자료를 추가합니다. "
              "검증 성능이 개선될 때만 사용 모델을 교체합니다. 학습 후 자동 진행은 시작되지 않습니다.")
        label("체크포인트 저장이 완료된 자료만 원본 녹화를 직접 삭제할 수 있습니다. "
              "저장이 끝나지 않았다면 원본을 보관하세요. 자동으로 삭제하지 않습니다.")
        self.result = label("")
        layout.addStretch()
        self.progress.connect(self.operation.setText)
        self.finished.connect(self._done)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._poll)
        self._sync()

    def is_recording(self):
        return self._recording

    def is_training(self):
        return self._job == "train"

    def _sync(self):
        idle = not self._recording and not self._job
        self.record_start.setEnabled(idle)
        self.train_start.setEnabled(idle)
        self.teacher.setEnabled(idle)
        self.record_stop.setEnabled(self._recording and not self._job)
        self.train_stop.setEnabled(self.is_training() and not self._cancel.is_set())

    def _open_folder(self):
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            if not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self.root))):
                self.operation.setText("저장 폴더를 열 수 없습니다.")
        except OSError as exc:
            self.operation.setText(str(exc))

    def _start(self):
        if self._recording or self._job:
            return
        if self.block_play():
            self.operation.setText("로컬 자동 진행을 먼저 정지하세요.")
            return
        self.recorder = None
        try:
            from .demo_recording import DemoRecorder
            self.recorder = DemoRecorder(self.root)
            self.recorder.start()
        except Exception as exc:
            detail = str(exc) if self.recorder and isinstance(exc, RuntimeError) else None
            if not detail:
                detail = f"녹화 구성 요소 설치를 확인하세요. ({type(exc).__name__})"
            self.operation.setText(f"녹화 시작 실패 · {detail}")
            return
        self._recording = True
        self._tracking = _Progress(time.monotonic())
        self._target = None
        if os.name == "nt" and QtGui.QGuiApplication.platformName() == "windows":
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

    def _poll(self):
        if self._closing or self._job or not self._recording:
            return
        state = self.recorder.status()
        counts = f"프레임 {state['frames']:,}  ·  입력 {state['events']:,}"
        self.counts.setText(counts)
        title, detail = self._tracking.read(state, time.monotonic())
        color = "#ff6868" if self._tracking.live else "#ffbf47"
        self._recording = state["running"]
        if not self._recording:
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

        def run():
            from .demo_training import train
            return train(self.root, self._cancel, lambda info: self.progress.emit(_summary(info)),
                         **({"api_teacher": True} if opted_in else {}))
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
                self.finished.emit(str(exc) or type(exc).__name__, None)
            else:
                self.finished.emit("", result)
        self._worker = Thread(target=work, name=f"demo-{job}")
        self._worker.start()

    @QtCore.Slot(str, object)
    def _done(self, error, result):
        if self._closing:
            return
        job, self._job = self._job, None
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
                lines.append("체크포인트 저장 완료 · 이번에 반영된 원본 녹화만 직접 삭제할 수 있습니다.")
            else:
                lines.append("학습과 체크포인트 저장이 모두 완료됐는지 확인할 수 없습니다. 원본 녹화를 보관하세요.")
            self.result.setText("\n".join(lines))
        if error:
            self.operation.setText(f"작업 실패 · {error}")
        self._sync()

    def shutdown(self):
        self._closing = True
        self.timer.stop()
        self._hide_badge()
        self._cancel.set()
        if self._worker:
            self._worker.join()
        if self._recording and self.recorder.status()["running"]:
            self.recorder.stop()
        self._recording = False
        self._sync()
