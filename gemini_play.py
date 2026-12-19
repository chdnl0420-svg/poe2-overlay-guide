from html import escape
from queue import Queue, Empty
import time

from PySide6 import QtCore, QtWidgets

from play_runtime.state import ROOT, read, api_key


def snapshot(root):
    state = read(root / "reflex_bot_status.json")
    stream = read(root / "continuous_stream_status.json")
    overlay = read(root / "overlay_heartbeat.json")
    live = stream.get("live") or {}
    state["online"] = bool(state.get("running") and stream.get("running") and overlay.get("running")
                           and time.time()-overlay.get("ts", 0) < 1.25 and live.get("state") == "streaming")
    state["running"] = bool(state.get("running"))
    state["sessions"] = live.get("sessions", 0)
    return state


class PlayChat(QtWidgets.QWidget):
    decisionPending = QtCore.Signal(bool)

    def __init__(self, root=ROOT):
        super().__init__()
        self.root = root
        self.session = None
        self.events = Queue()
        self.request = None
        self.last = None
        self.setObjectName("PlayChat")
        self.setStyleSheet("""
            #PlayChat {background:#0b1018;}
            #PlayChat QPushButton {border:1px solid #30435c; border-radius:8px; padding:7px 17px;
                background:#162236; color:#daeafd; font-weight:bold;}
            #PlayChat QPushButton:hover {background:#244465;}
            #PlayChat QPushButton:focus, #PlayChat QComboBox:focus {border:1px solid #70dbff;}
            #PlayChat QPushButton#Primary {background:#67d8ff; color:#081627; border:none;}
            #PlayChat QPushButton#Primary:hover {background:#99e7ff;}
            #PlayChat QPushButton#Stop {background:#371f29; color:#ffa9ae; border-color:#824252;}
            #PlayChat QPushButton:disabled, #PlayChat QPushButton#Stop:disabled,
            #PlayChat QPushButton#Primary:disabled {background:#141e2b; color:#718499; border:1px solid #263548;}
            #PlayChat QTextBrowser {background:#0b1018; border:none; padding:0 4px; font-size:14px;}
            #PlayChat QFrame#Compose, #PlayChat QFrame#Question {background:#131f2f; border:1px solid #344d6a; border-radius:12px;}
            #PlayChat QFrame#Question {border-color:#6287a8;}
            #PlayChat QLineEdit {background:transparent; color:#f1f6ff; border:0; font-size:14px; padding:7px;}
            #PlayChat QComboBox {background:#101b29; padding:6px; border:1px solid #365672; border-radius:6px;}
        """)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(24, 19, 24, 16)
        layout.setSpacing(12)
        header = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("✦  Gemini 자동 진행")
        title.setStyleSheet("font-size:20px; font-weight:bold; color:#dff4ff")
        header.addWidget(title)
        header.addStretch()
        self.status = QtWidgets.QLabel()
        self.status.setStyleSheet("color:#81d8ff; font-weight:bold; padding-right:8px")
        header.addWidget(self.status)
        self.start_button = QtWidgets.QPushButton("실행")
        self.stop_button = QtWidgets.QPushButton("정지")
        self.start_button.setObjectName("Primary")
        self.stop_button.setObjectName("Stop")
        self.start_button.clicked.connect(lambda: self.send("실행"))
        self.stop_button.clicked.connect(lambda: self.send("정지"))
        header.addWidget(self.start_button)
        header.addWidget(self.stop_button)
        layout.addLayout(header)
        self.metrics = QtWidgets.QLabel()
        self.metrics.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.metrics.setStyleSheet("color:#a9c4de; padding-bottom:13px; border-bottom:1px solid #233345;")
        layout.addWidget(self.metrics)
        self.skills = QtWidgets.QLabel()
        self.skills.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.skills.setWordWrap(True)
        self.skills.setStyleSheet("color:#a9c4de")
        layout.addWidget(self.skills)
        self.log = QtWidgets.QTextBrowser()
        self.log.setAccessibleName("게임 진행 대화")
        self.log.setOpenLinks(False)
        layout.addWidget(self.log, 1)
        self.card = QtWidgets.QFrame()
        self.card.setObjectName("Question")
        box = QtWidgets.QVBoxLayout(self.card)
        self.question = QtWidgets.QLabel()
        self.question.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.question.setWordWrap(True)
        self.question.setStyleSheet("font-size:14px; font-weight:bold; padding:4px; color:#ffe1a1;")
        box.addWidget(self.question)
        choices = QtWidgets.QHBoxLayout()
        self.options = QtWidgets.QComboBox()
        self.options.setPlaceholderText("답변을 선택하세요")
        self.options.setAccessibleName("Gemini 선택 요청")
        choices.addWidget(self.options, 1)
        self.reject = QtWidgets.QPushButton("거절")
        self.accept = QtWidgets.QPushButton("승인")
        self.accept.setObjectName("Primary")
        choices.addWidget(self.reject)
        choices.addWidget(self.accept)
        box.addLayout(choices)
        self.options.currentIndexChanged.connect(lambda i: self.accept.setEnabled(i >= 0))
        self.accept.clicked.connect(lambda: self.answer(True))
        self.reject.clicked.connect(lambda: self.answer(False))
        self.card.hide()
        layout.addWidget(self.card)
        compose = QtWidgets.QFrame()
        compose.setObjectName("Compose")
        row = QtWidgets.QHBoxLayout(compose)
        self.entry = QtWidgets.QLineEdit()
        self.entry.setPlaceholderText("진행 상황을 묻거나 탐색 방향을 알려 주세요")
        self.entry.setMaxLength(600)
        self.entry.setAccessibleName("Gemini에게 메시지 보내기")
        self.entry.returnPressed.connect(lambda: self.send(self.entry.text()))
        row.addWidget(self.entry, 1)
        submit = QtWidgets.QPushButton("보내기 ↑")
        submit.clicked.connect(lambda: self.send(self.entry.text()))
        row.addWidget(submit)
        layout.addWidget(compose)
        footer = QtWidgets.QLabel("실행 중 게임 화면과 대화를 Gemini에 전송합니다. API 사용료가 발생할 수 있습니다.   Esc  긴급 정지")
        footer.setStyleSheet("color:#93abc4; font-size:11px")
        footer.setWordWrap(True)
        layout.addWidget(footer)
        self.say("진행 도우미", "로컬 도구가 사냥과 퀘스트를 진행하고, Gemini가 아이템을 줍고 정리합니다.\n패시브는 여기서 선택하면 Gemini가 안전한 곳에서 적용합니다.")
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(450)
        self.refresh()
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.shutdown)

    def say(self, who, text):
        mine = who == "나"
        body = escape(str(text)).replace("\n", "<br>")
        side, color, bg = ("right", "#a9e4ff", "#184461") if mine else ("left", "#7ddcff", "#152236")
        self.log.append(f'<p align="{side}" style="color:{color};font-size:12px"><b>{who}</b>'
                        f'　{time.strftime("%H:%M")}</p><table align="{side}" bgcolor="{bg}" cellpadding="11" cellspacing="0">'
                        f'<tr><td style="color:#ecf5ff">{body}</td></tr></table><p></p>')
        self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def ask(self, data):
        self.request, prompt, items = data
        self.question.setText("Gemini  ·  승인 요청" if items == ["승인"] else "Gemini  ·  선택 요청")
        self.options.clear()
        self.options.addItems(items)
        simple = items == ["승인"]
        self.options.setVisible(not simple)
        self.options.setCurrentIndex(0 if simple else -1)
        self.accept.setText("승인" if simple else "선택 확정")
        self.accept.setEnabled(simple)
        self.card.show()
        self.decisionPending.emit(True)
        self.say("Gemini", prompt)
        self.entry.setEnabled(False)

    def answer(self, yes):
        if not self.request or (yes and self.options.currentIndex() < 0):
            return
        choice = self.options.currentText() if yes else None
        if self.session and self.session.live.connected:
            self.session.live.messages.put((self.request, choice))
            self.say("나", choice or "거절")
        self.request = None
        self.card.hide()
        self.decisionPending.emit(False)
        self.entry.setEnabled(True)

    def resume_on_launch(self):
        if self.session is not None or not (self.root / "resume_play.flag").is_file():
            return False
        self.start_session(resuming=True)
        self.refresh()
        return True

    def start_session(self, *, resuming=False):
        if self.session and self.session.is_alive():
            return
        if not api_key():
            (self.root / "resume_play.flag").unlink(missing_ok=True)
            self.say("진행 도우미", "대시보드의 Gemini API 키를 먼저 저장하세요.")
            return
        from play_runtime.controller import Session
        self.session = Session(self.events, resuming=resuming)
        self.session.live.computer.level=getattr(self,"character_level",1)
        self.session.start()
        self.say("진행 도우미", "이전 실행을 이어서 시작합니다. 게임 창과 모듈을 다시 확인합니다." if resuming else
                 "게임 창과 워커를 확인합니다. 게임 창을 자동으로 활성화합니다.")

    def send(self, message):
        message = message.strip()
        if not message:
            return
        self.entry.clear()
        self.say("나", message)
        if message == "실행":
            self.start_session()
        elif message == "정지":
            (self.root / "resume_play.flag").unlink(missing_ok=True)
            if self.session:
                self.session.stop()
            if self.root.exists():
                (self.root / "continuous_stream_stop.flag").touch()
            self.card.hide()
            self.decisionPending.emit(False)
            self.entry.setEnabled(True)
            self.request = None
        elif message in ("상태", "진행 상황"):
            self.say("진행 도우미", self.metrics.text())
        elif self.session and self.session.live.connected:
            self.session.live.messages.put((None, message))
        else:
            self.say("진행 도우미", "Gemini 연결 후 질문을 보내 주세요. ‘상태’로 현재 진행 상황을 확인할 수 있습니다.")
        self.refresh()

    def refresh(self):
        while True:
            try:
                kind, data = self.events.get_nowait()
            except Empty:
                break
            if kind == "ask":
                self.ask(data)
            elif kind == "cancel":
                self.request = None
                self.card.hide()
                self.decisionPending.emit(False)
                self.entry.setEnabled(True)
                self.say("진행 도우미", "연결이 바뀌어 이전 선택 요청을 취소했습니다.")
            else:
                self.say("Gemini" if kind == "reply" else "진행 도우미", data)
        state = snapshot(self.root)
        active = bool(self.session and self.session.is_alive())
        self.start_button.setEnabled(not active)
        self.stop_button.setEnabled(active or state["online"])
        self.status.setText("●  연결됨" if state["online"] else "◌  연결 중" if active else "○  대기")
        if active and state.get("lastAction") == "GAME_NOT_FOREGROUND":
            self.status.setText("○  게임 창 대기")
        mode = {"MOVE": "탐색", "COMBAT": "전투", "EVADE": "회피", "DEATH_DIAGNOSED": "부활 대기",
                "UI_OPEN_SAFE_PAUSE": "창 닫기 대기", "LOADING_SAFE_PAUSE": "게임 화면 대기"}.get(state.get("mode"), "준비 중")
        if not active and not state["online"]:
            mode = "대기"
        zone = state.get("currentZone") or "게임 창 대기"
        self.metrics.setText(f"{zone}    ·    {mode}       이동 {state.get('moves', 0)}     공격 {state.get('attacks', 0)}"
                             f"     회피 {state.get('dodges', 0)}     사망 {state.get('deaths', 0)}")
        slots = state.get("skills") or {}
        self.skills.setText("   ·   ".join(f"{k}  {slot['name']}" for k, slot in slots.items() if slot.get("name")))
        self.skills.setVisible(bool(self.skills.text() and state["running"]))
        if active and state["online"]:
            if self.last and self.last != zone:
                self.say("진행 도우미", zone + "에 진입했습니다.")
            self.last = zone

    def shutdown(self):
        if self.session and self.session.is_alive():
            self.session.stop(closing=True)
            self.session.join(timeout=5)
