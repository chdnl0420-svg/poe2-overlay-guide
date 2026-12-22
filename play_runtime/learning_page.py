import os
from pathlib import Path
from threading import Event, Thread
from typing import Callable

from PySide6 import QtCore, QtGui, QtWidgets


def _summary(data):
    if not isinstance(data, dict):
        return str(data)
    names = {"frames": "프레임", "events": "입력", "samples": "표본", "sessions": "세션",
             "accuracy": "정확도", "baseline": "기준", "reason": "사유",
             "sufficient": "자료 충분", "promoted": "모델 저장", "status": "상태"}
    def format_value(value):
        if isinstance(value, bool):
            return "예" if value else "아니요"
        if isinstance(value, float):
            return f"{value:.4g}"
        return _summary(value)
    return "  ·  ".join(f"{names.get(k, k)} {format_value(v)}" for k, v in data.items())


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
        row = QtWidgets.QHBoxLayout()
        layout.addLayout(row)
        def button(text, slot):
            widget = QtWidgets.QPushButton(text)
            widget.clicked.connect(slot)
            row.addWidget(widget)
            return widget

        self.record_start = button("녹화 시작", self._start)
        self.record_stop = button("녹화 정지", self._stop)
        self.train_start = button("학습 시작", self._train)
        self.train_stop = button("학습 중지", self._cancel_training)
        row.addStretch()
        label("검증 성능이 개선된 경우에만 모델을 저장합니다. 학습 후 자동 진행은 시작되지 않습니다.")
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
        self.timer.start(400)
        self._sync()
        self._poll()

    def _poll(self):
        state = self.recorder.status()
        self.counts.setText(f"프레임 {state['frames']:,}  ·  입력 {state['events']:,}")
        self._recording = state["running"]
        if not self._recording:
            self.timer.stop()
            self._sync()
        self.operation.setText(state.get("message") or ("녹화 중" if self._recording else "녹화 종료"))

    def _stop(self):
        if self._recording and not self._job:
            self.timer.stop()
            self.operation.setText("녹화 정지 중")
            self._launch("stop", self.recorder.stop)

    def _train(self):
        if self._recording or self._job:
            return
        self._cancel.clear()
        self.operation.setText("학습 자료 확인 중")

        def run():
            from .demo_training import train
            return train(self.root, self._cancel, lambda info: self.progress.emit(_summary(info)))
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
        job, self._job = self._job, None
        if job == "stop":
            self._poll()
            if self._recording:
                self.timer.start(400)
        elif result:
            self.result.setText(_summary(result))
            self.operation.setText("학습 완료" if result.get("promoted") else "학습 종료 · 기존 모델 유지")
        else:
            self.operation.setText("학습 종료 · 결과 없음")
        if job == "train" and self._cancel.is_set():
            self.operation.setText("학습 중지")
        if error:
            self.operation.setText(f"작업 실패 · {error}")
        self._sync()

    def shutdown(self):
        self.timer.stop()
        self._cancel.set()
        if self._worker:
            self._worker.join()
        if self._recording and self.recorder.status()["running"]:
            self.recorder.stop()
        self._recording = False
        self._sync()
