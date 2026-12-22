from html import escape
from queue import Queue, Empty
import time
import json

from PySide6 import QtCore, QtGui, QtWidgets

from play_runtime.state import ROOT, read
import copy, re, uuid
from play_runtime import gear_advice, gear_card
from play_runtime.poe2_monster_debug_overlay import (
    read_debug_overlay_visible,
    toggle_debug_overlay_visible,
)


def snapshot(root):
    state = read(root / "reflex_bot_status.json")
    stream = read(root / "continuous_stream_status.json")
    overlay = read(root / "overlay_heartbeat.json")
    live = stream.get("live") or {}
    state["online"] = bool(state.get("running") and stream.get("running") and overlay.get("running")
                           and time.time()-overlay.get("ts", 0) < 1.25 and live.get("state") == "local")
    state["running"] = bool(state.get("running"))
    state["streamRunning"] = bool(stream.get("running"))
    state["sessions"] = live.get("sessions", 0)
    if state["running"] and stream.get("farmingFallback"):
        remaining=stream.get("farmRemainingSec")
        if stream.get("instanceResetNeeded"):
            state["farmLabel"]="반복 사냥 · 새 인스턴스 대기"
        elif isinstance(remaining,int):
            state["farmLabel"]=f"반복 사냥 · 리셋까지 {remaining//60:02d}분 {remaining%60:02d}초"
        else:
            state["farmLabel"]="이전 지역 이동 중"
    elif state["running"] and stream.get("farmReturning"):
        state["farmLabel"]="퀘스트 지역 복귀 중"
    if state["running"] and stream.get("goldTarget"):
        amount=stream.get("verifiedGold")
        current=f"{amount:,}" if amount is not None else "확인 중"
        state["farmLabel"]=(state.get("farmLabel","")+f" 골드 {current} / {stream['goldTarget']:,}").strip()
    return state


def audit_text(state):
    a=state.get("combatAudit") or {}
    q=state.get("questAudit") or {}
    reason={"combat":"교전 중","exploring":"탐색 중","loop":"같은 구간 반복","no_path":"경로 없음",
            "unmapped":"지도 위치 미확인","paused":"대기"}.get(q.get("reason"),"대기")
    goal=q.get("goal") or state.get("goalText") or "목표 확인 중"
    sec=q.get("goalSeconds",0)
    if sec>=600:
        reason+=" · 10분 이상 목표 변경 없음"
    if a.get("targetWait",0)>=5:
        reason+=f" · 표적 감지 후 {a['targetWait']}초간 공격 없음"
    return (f"{goal}  ·  {sec//60}분 {sec%60}초  ·  {reason}    |    현재 표적 {state.get('detectedMonsters',0)}"
            f"    누적 추적 {a.get('detected',0)}\n체력 감소 {a.get('hit',0)}    처치 추정 {a.get('kill',0)}"
            f"    변화 없음 {a.get('unchanged',0)}    오탐 의심 {a.get('suspect',0)}"
            f"    판정 보류 {a.get('unknown',0)}    추적 중 {a.get('pending',0)}")


def audit_rows(root,pid):
    path=root/"audit.jsonl"
    try:
        lines=path.read_text(encoding="utf8").splitlines()
    except OSError:
        return []
    rows=[]
    used=set()
    for line in reversed(lines):
        try:
            event=json.loads(line)
        except ValueError:
            continue
        if event.get("pid")!=pid or event.get("event")!="shot_result":
            continue
        slot=event["id"]%100
        if slot in used:
            continue
        used.add(slot)
        rows.append(event)
        if len(rows)>=100:
            break
    return rows


class PlayChat(QtWidgets.QWidget):
    decisionPending = QtCore.Signal(bool)

    def __init__(self, root=ROOT):
        super().__init__()
        self.root = root
        self.gear_cards = {}
        self.gear_sent = set()
        self.gear_confirmation = None
        self.session = None
        self.recording_active = lambda: False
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
        title = QtWidgets.QLabel("✦  로컬 자동 진행")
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
        audit_button=QtWidgets.QPushButton("전투 기록")
        audit_button.clicked.connect(self.show_audit)
        tidy=QtWidgets.QPushButton("가방 정리")
        tidy.clicked.connect(lambda:self.send("가방 정리"))
        self.equip_paid=QtWidgets.QPushButton("구매 장화 장착")
        self.equip_paid.setToolTip("기존 결제 기록과 가방 실물을 확인합니다. 추가 구매는 하지 않습니다.")
        self.equip_paid.clicked.connect(lambda:self.send("구매 장화 장착"))
        self.debug_view_button = QtWidgets.QPushButton("디버그 화면 ON (F10)")
        self.debug_view_button.setToolTip("자동 진행은 멈추지 않고 화면의 디버그 박스·경로·미니맵 표시만 켜거나 끕니다 (단축키: F10)")
        self.debug_view_button.clicked.connect(self.toggle_debug_view)
        header.addWidget(self.equip_paid)
        header.addWidget(self.debug_view_button)
        header.addWidget(tidy)
        header.addWidget(audit_button)
        header.addWidget(self.start_button)
        header.addWidget(self.stop_button)
        layout.addLayout(header)
        self.metrics = QtWidgets.QLabel()
        self.metrics.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.metrics.setStyleSheet("color:#a9c4de; padding-bottom:13px; border-bottom:1px solid #233345;")
        self.metrics.setWordWrap(True)
        layout.addWidget(self.metrics)
        self.skills = QtWidgets.QLabel()
        self.skills.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.skills.setWordWrap(True)
        self.skills.setStyleSheet("color:#a9c4de")
        layout.addWidget(self.skills)
        self.log = QtWidgets.QTextBrowser()
        self.log.setAccessibleName("게임 진행 대화")
        self.log.setOpenLinks(False)
        self.log.anchorClicked.connect(self.confirm_gear)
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
        self.options.setAccessibleName("로컬 선택 요청")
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
        self.entry.setPlaceholderText("실행 · 정지 · 가방 정리 · 골드 목표 금액/취소")
        self.entry.setMaxLength(600)
        self.entry.setAccessibleName("로컬 명령 입력")
        self.entry.returnPressed.connect(lambda: self.send(self.entry.text()))
        row.addWidget(self.entry, 1)
        submit = QtWidgets.QPushButton("보내기 ↑")
        submit.clicked.connect(lambda: self.send(self.entry.text()))
        row.addWidget(submit)
        layout.addWidget(compose)
        footer = QtWidgets.QLabel("게임 화면은 이 PC에서만 분석합니다.   F10  디버그 화면 켜기/끄기   ·   Esc  긴급 정지")
        footer.setStyleSheet("color:#93abc4; font-size:11px")
        footer.setWordWrap(True)
        layout.addWidget(footer)
        self.say("진행 도우미", "사냥·전투·회피·길찾기와 가방 정리를 이 PC에서 처리합니다.\n장착품과 판독되지 않은 물품은 판매하지 않습니다.")
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(450)
        self.refresh()
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.shutdown)

    def show_audit(self):
        state=snapshot(self.root)
        rows=audit_rows(self.root,state.get("pid"))
        dlg=QtWidgets.QDialog(self)
        dlg.setWindowTitle("전투 판정 기록")
        dlg.resize(740,540)
        dlg.setStyleSheet("QDialog,QListWidget{background:#101926;color:#dbeafa} QLabel{color:#dbeafa} QListWidget::item{padding:6px} QListWidget::item:selected{background:#205271}")
        layout=QtWidgets.QVBoxLayout(dlg)
        title=QtWidgets.QLabel(audit_text(state))
        title.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        title.setWordWrap(True)
        layout.addWidget(title)
        details=QtWidgets.QLabel("최근 공격 100건  ·  왼쪽은 공격 전, 오른쪽은 체력 감소가 가장 컸던 순간 또는 관찰 종료 시점입니다.\n체력 감소는 다른 피해도 포함할 수 있습니다. 적이 사라진 것만으로 처치로 판정하지 않습니다.")
        details.setWordWrap(True)
        counts=state.get("combatAudit") or {}
        details.setText(details.text()+f"\n상단 체력과 표적 체력이 함께 감소한 공격 / 표시 중 공격     희귀 추정 {counts.get('rareDamage',0)}/{counts.get('rareShots',0)}     고유·보스 추정 {counts.get('bossDamage',0)}/{counts.get('bossShots',0)}")
        details.setText(details.text()+f"\n회피 관찰 {counts.get('escapeChecked',0)}회 · 범위 이탈 {counts.get('escapeClear',0)} · 잔류 {counts.get('escapeInside',0)} · 직후 생명력 7%p 이상 감소 {counts.get('escapeDamage',0)}")
        layout.addWidget(details)
        split=QtWidgets.QHBoxLayout()
        layout.addLayout(split,1)
        items=QtWidgets.QListWidget()
        split.addWidget(items,1)
        side=QtWidgets.QVBoxLayout()
        split.addLayout(side)
        picture=QtWidgets.QLabel()
        picture.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        picture.setFixedSize(320,210)
        caption=QtWidgets.QLabel()
        caption.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        caption.setWordWrap(True)
        caption.setFixedWidth(320)
        side.addWidget(picture)
        side.addWidget(caption)
        side.addStretch()
        names={"hit":"체력 감소","unchanged":"변화 없음","suspect":"오탐 의심","unknown":"판정 보류"}
        def select(i):
            if i<0:
                return
            row=rows[i]
            path=self.root/"combat_evidence"/f"shot_{row['id']%100:02d}.jpg"
            if row.get("image")==path.name and path.exists() and abs(path.stat().st_mtime-row["sent"])<8:
                picture.setPixmap(QtGui.QPixmap(str(path)))
            else:
                picture.setText("저장된 비교 화면 없음")
            source="체력바" if row["targetKind"]=="hp_bar" else "움직임"
            note="낮은 체력에서 연속 소실로 처치 추정" if row["killLikely"] else names[row["outcome"]]
            causes={"target_lost":"표적 추적 끊김","no_baseline":"공격 전 체력바 없음","short_track":"후속 표본 부족",
                    "superseded":"다음 공격 시작","interrupted":"관측 중단","inconclusive_bar":"체력바 변화 기준 미달"}
            if row.get("evidence") in causes:
                note=causes[row["evidence"]]+f" · {row['observedMs']}ms · 체력 표본 {row['samples']}회"
            special={"rare":"희귀 추정","boss":"고유·보스 추정"}.get(row.get("special"))
            if special:
                note+=f"\n{special} · 상단 체력 {row['specialBefore']}% → {row['specialAfter'] if row.get('specialAfter') is not None else '미확인'}"
                note+=" · 동반 감소" if row.get("specialDamage") else " · 직접 명중 미확인"
            caption.setText(f"표적 {row['target']}  ·  {source}  ·  {row['skill']}\n"
                            f"체력바 폭  {row['before'] or '미검출'} → {row['after'] or '미검출'} px\n{note}")
        items.currentRowChanged.connect(select)
        for row in rows:
            name="처치 추정" if row["killLikely"] else names[row["outcome"]]
            name={"rare":"희귀? ","boss":"보스? "}.get(row.get("special"),"")+name
            items.addItem(f"{row['time'][11:19]}   #{row['id']}   {name}   {row['skill']}")
        if rows:
            items.setCurrentRow(0)
        else:
            caption.setText("이번 실행에서 판정이 끝난 공격이 없습니다.")
        dlg.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        fade=QtCore.QPropertyAnimation(dlg,b"windowOpacity",dlg)
        fade.setDuration(140)
        fade.setStartValue(0.)
        fade.setEndValue(1.)
        dlg.show()
        fade.start()

    def say(self, who, text):
        mine = who == "나"
        body = escape(str(text)).replace("\n", "<br>")
        side, color, bg = ("right", "#a9e4ff", "#184461") if mine else ("left", "#7ddcff", "#152236")
        self.log.append(f'<p align="{side}" style="color:{color};font-size:12px"><b>{who}</b>'
                        f'　{time.strftime("%H:%M")}</p><table align="{side}" bgcolor="{bg}" cellpadding="11" cellspacing="0">'
                        f'<tr><td style="color:#ecf5ff">{body}</td></tr></table><p></p>')
        self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def show_gear(self, row):
        key = row["id"]
        if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{32}", key):
            return
        body = gear_card.details(row)
        doc = QtGui.QTextDocument()
        doc.setDocumentMargin(16)
        font = QtGui.QFont("Malgun Gothic")
        font.setPixelSize(16)
        doc.setDefaultFont(font)
        doc.setPlainText(body)
        doc.setTextWidth(max(240, min(600, self.log.viewport().width()-32)))
        pix = QtGui.QPixmap(doc.size().toSize() + QtCore.QSize(1, 2))
        pix.fill(QtGui.QColor("#101627"))
        painter = QtGui.QPainter(pix)
        context = QtGui.QAbstractTextDocumentLayout.PaintContext()
        context.palette.setColor(QtGui.QPalette.ColorRole.Text, QtGui.QColor("#edf2ff"))
        doc.documentLayout().draw(painter, context)
        painter.end()
        path = self.root/"gear"/(key+".png")
        if not pix.save(str(path)):
            self.say("진행 도우미", "이미지 저장 실패 · 아래 카드에서 확인하세요.")
        token = uuid.uuid4().hex
        url = QtCore.QUrl("gear-image:"+token)
        self.log.document().addResource(QtGui.QTextDocument.ResourceType.ImageResource, url, pix.toImage())
        links = f'<a href="gear:{key}" style="color:#7ddcff">확인 · 추천 닫기 (구매 안 함)</a>'
        if gear_card.supported(row) and key not in self.gear_sent and not pix.isNull():
            self.gear_cards[token] = copy.deepcopy(row)
            links += f'　<a href="buy-gear:{token}" style="color:#ffda89">구매 승인</a>'
        self.log.append(f'<img src="{url.toString()}"><br>{links}<br>')
        self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def confirm_gear(self, url):
        if url.scheme() == "gear" and gear_advice.ack(self.root, url.path()):
            self.say("진행 도우미", "추천을 닫았습니다. 구매 요청은 보내지 않았습니다.")
        if url.scheme() != "buy-gear":
            return
        row = self.gear_cards.get(url.path())
        session = self.session
        if not row or not self.gear_ready(session, row):
            return
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("이 장화 매물 한 건만 구매·장착하시겠습니까?")
        layout = QtWidgets.QVBoxLayout(dialog)
        view = QtWidgets.QPlainTextEdit()
        view.setReadOnly(True)
        view.setPlainText(gear_card.details(row))
        layout.addWidget(view)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        approve = buttons.addButton("구매 승인", QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole)
        approve.setAutoDefault(False)
        buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Cancel).setDefault(True)
        buttons.rejected.connect(dialog.reject)
        buttons.accepted.connect(dialog.accept)
        layout.addWidget(buttons)
        dialog.resize(510, 600)
        dialog.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.accepted.connect(lambda: self.approve_gear(session, row))
        dialog.show()

    def gear_ready(self, session, row):
        if (session is self.session and not self.request and row["id"] not in self.gear_sent
                and gear_card.ready(self.root, session, row)):
            return True
        self.say("진행 도우미", "실행 상태 또는 매물이 달라졌거나 이미 처리한 후보입니다. 구매 요청을 보내지 않았습니다.")
        return False

    def approve_gear(self, session, row):
        if self.gear_ready(session, row):
            self.gear_confirmation = (session, row)
            try:
                self.send("장비 구매 승인|" + row["id"])
            finally:
                self.gear_confirmation = None

    def ask(self, data):
        self.request, prompt, items = data
        self.question.setText("로컬  ·  승인 요청" if items == ["승인"] else "로컬  ·  선택 요청")
        self.options.clear()
        self.options.addItems(items)
        simple = items == ["승인"]
        self.options.setVisible(not simple)
        self.options.setCurrentIndex(0 if simple else -1)
        self.accept.setText("승인" if simple else "선택 확정")
        self.accept.setEnabled(simple)
        self.card.show()
        self.decisionPending.emit(True)
        self.say("로컬", prompt)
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

    def blocks_recording(self):
        return bool((self.session and self.session.is_alive()) or snapshot(self.root)["online"])

    def resume_on_launch(self):
        if self.recording_active():
            return False
        if self.session is not None or not (self.root / "resume_play.flag").is_file():
            return False
        self.start_session(resuming=True)
        self.refresh()
        return True

    def start_session(self, *, resuming=False, focus_fn=None):
        if self.recording_active():
            self.say("진행 도우미", "학습 화면에서 녹화를 먼저 정지하세요.")
            return
        if self.session and self.session.is_alive():
            return
        from play_runtime.controller import Session
        self.session = Session(self.events, resuming=resuming)
        self.session.live.computer.level=getattr(self,"character_level",1)
        self.session.start()
        if not resuming:
            if focus_fn is None:
                from win_utils import focus_poe2_window
                focus_fn = focus_poe2_window
            try:
                focus_fn()
            except Exception:
                pass
        self.say("진행 도우미", "이전 실행을 이어서 시작합니다. 게임 창과 모듈을 다시 확인합니다." if resuming else
                 "게임 창과 워커를 확인합니다. 게임 창을 자동으로 활성화합니다.")

    def send(self, message):
        message = message.strip()
        if message.split("|", 1)[0].strip() in ("장화 구매 장착", "장비 구매 승인"):
            confirmation = self.gear_confirmation
            self.gear_confirmation = None
            if not confirmation or message != gear_card.APPROVE + confirmation[1]["id"]:
                self.say("진행 도우미", "구매는 해당 후보의 구매 승인 버튼에서만 가능합니다.")
                return
            session, row = confirmation
            if self.gear_ready(session, row):
                self.gear_sent.add(row["id"])
                session.live.messages.put((None, message))
                self.say("나", f'{row["offer"]["name"]} 구매 승인 요청을 보냈습니다.')
            return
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
            if message=="구매 장화 장착" and read(self.root/"boot_order.json").get("stage")=="buy_sent":
                self.session.live.request_paid_review()
                self.say("진행 도우미","장착 확인 요청을 받았습니다. 게임 화면을 확인할 때까지 구매와 이동은 차단됩니다.")
            else:
                self.session.live.messages.put((None, message))
        else:
            self.say("진행 도우미", "실행 후 명령을 입력하세요. ‘상태’로 현재 진행 상황을 확인할 수 있습니다.")
        self.refresh()

    def _debug_visible_path(self):
        return self.root / "debug_overlay_visible.json"

    def _sync_debug_view_button(self):
        vis = read_debug_overlay_visible(self._debug_visible_path())
        self.debug_view_button.setText("디버그 화면 ON (F10)" if vis else "디버그 화면 OFF (F10)")

    def toggle_debug_view(self):
        new_vis = toggle_debug_overlay_visible(self._debug_visible_path(), debounce_sec=0.0)
        self._sync_debug_view_button()
        return new_vis

    def refresh(self):
        while True:
            try:
                kind, data = self.events.get_nowait()
            except Empty:
                break
            if kind=="gear":
                self.show_gear(data)
            elif kind == "ask":
                self.ask(data)
            elif kind == "cancel":
                self.request = None
                self.card.hide()
                self.decisionPending.emit(False)
                self.entry.setEnabled(True)
                self.say("진행 도우미", "연결이 바뀌어 이전 선택 요청을 취소했습니다.")
            else:
                self.say("로컬" if kind == "reply" else "진행 도우미", data)
        state = snapshot(self.root)
        self._sync_debug_view_button()
        active = bool(self.session and self.session.is_alive())
        self.equip_paid.setVisible(read(self.root/"boot_order.json").get("stage")=="buy_sent")
        self.equip_paid.setEnabled(bool(active and self.session.live.connected))
        self.start_button.setEnabled(not active and not self.recording_active())
        self.stop_button.setEnabled(active or state["online"])
        self.status.setText("●  로컬 실행 중" if state["online"] else "◌  준비 중" if active else "○  대기")
        if active and state.get("lastAction") == "GAME_NOT_FOREGROUND":
            self.status.setText("○  게임 창 대기")
        mode = {"MOVE": "탐색", "COMBAT": "전투", "EVADE": "회피", "DEATH_DIAGNOSED": "부활 대기",
                "UI_OPEN_SAFE_PAUSE": "창 닫기 대기", "LOADING_SAFE_PAUSE": "게임 화면 대기"}.get(state.get("mode"), "준비 중")
        if active and self.session.live.computer.manual:
            mode="보호 정지"
            self.status.setText("○  장착 확인 대기" if self.session.live.review_requested else "○  보호 정지")
        if not active and not state["online"]:
            mode = "대기"
        zone = state.get("currentZone") or "게임 창 대기"
        if state.get("farmLabel"):
            mode+=" · "+state["farmLabel"]
        self.metrics.setText(f"{zone}    ·    {mode}       이동 {state.get('moves', 0)}     공격 {state.get('attacks', 0)}"
                             f"     회피 {state.get('dodges', 0)}     사망 {state.get('deaths', 0)}"
                             + ("\n"+audit_text(state) if state.get("combatAudit") else ""))
        slots = state.get("skills") or {}
        labels=[f"{k}  {slot['name']}" for k,slot in slots.items() if slot.get("name")]
        if state.get("dodgeMode"):
            dodge={"shadowstep":"그림자걸음 장화","roll":"일반 구르기 기준"}.get(state["dodgeMode"],"회피 확인 대기")
            labels.insert(0,f"{state.get('dodgeKey') or '키 미확인'}  {dodge} · 입력 간격 {state.get('dodgeInterval',0):g}초")
        self.skills.setText("   ·   ".join(labels))
        self.skills.setVisible(bool(self.skills.text() and state["running"]))
        if active and state["online"]:
            if self.last and self.last != zone:
                self.say("진행 도우미", zone + "에 진입했습니다.")
            self.last = zone

    def shutdown(self):
        if self.session and self.session.is_alive():
            self.session.stop(closing=True)
            self.session.join(timeout=5)
