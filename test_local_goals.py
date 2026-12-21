from play_runtime.controller import FallbackFarmTracker
from play_runtime.farm_travel import new_instance_point

def test_gold_goal():
    farm=FallbackFarmTracker()
    assert not farm.gold_update("field",100,None)
    assert farm.gold_update("field",100,30)=="start"
    for i in range(2):
        farm.update_progress("field",i,mode="MOVE",detected_monsters=0,has_frontier=True,level=10+i)
    assert farm.active
    farm.update_progress("field",902,mode="MOVE",detected_monsters=0,has_frontier=True)
    assert farm.instance_reset_needed
    assert not farm.gold_update("field",100,None)
    assert farm.gold_update("field",100,100)=="complete"
    assert not farm.active and not farm.instance_reset_needed and not farm.destination()

def test_cancel():
    farm=FallbackFarmTracker()
    farm.gold_update("field",100,10)
    assert farm.gold_update("field",0,None)=="cancel"
    assert not farm.active
    farm.active=True
    assert not farm.gold_update("field",0,None)
    assert farm.active

def test_instance_guard():
    rows=[dict(text=s,x=150,y=130,w=30,h=20) for s in ("인스턴스","목적지","신규")]
    assert new_instance_point(rows,"목적지")== (260,170)
    assert not new_instance_point(rows,"다른지역")
    assert not new_instance_point(rows+rows,"목적지")


def test_flasks():
    from play_runtime.flask_upgrade import parse,upgrade
    text="마나 플라스크 3.50초 동안 248 마나 회복 사용 시 충전 75 중 10 소모 요구 사항 레벨 23 회복량 50% 증가 적 처치 시 24%의 확률로 충전 획득"
    old=parse(text)
    better=parse(text.replace("248","310"))
    assert old and upgrade(old,better,30)
    assert not upgrade(old,better,22)
    assert not upgrade(better,old,30)
    assert not upgrade(old,parse(text.replace("248","310").replace("24%","12%")),30)
    assert not parse(text+" 미확인")
    assert not parse("마나 플라스크")


def test_status_and_persistence(tmp_path):
    import queue,threading
    from local_play import snapshot
    from play_runtime.live import Live
    from play_runtime.gear_advice import save
    client=Live(tmp_path,threading.Event(),queue.Queue())
    client.set_gold(12000)
    assert Live(tmp_path,threading.Event(),queue.Queue()).gold_target==12000
    save(tmp_path/"reflex_bot_status.json",dict(running=True))
    save(tmp_path/"continuous_stream_status.json",dict(goldTarget=12000,verifiedGold=5000))
    assert "5,000 / 12,000" in snapshot(tmp_path)["farmLabel"]
    client.set_gold(0)
    assert not Live(tmp_path,threading.Event(),queue.Queue()).gold_target

def test_escape(monkeypatch):
    from play_runtime.controller import Session,ctypes
    from unittest.mock import Mock
    session=Mock()
    session.stop_event.wait.return_value=False
    monkeypatch.setattr(ctypes.windll.user32,"GetAsyncKeyState",lambda key:32768 if key==27 else 0)
    Session.watch_escape(session)
    session.stop.assert_called_once_with(reason='escape')

def test_ocr_charge():
    from play_runtime.flask_upgrade import parse
    text="마나 플라스크 3.50초 동안 248 마나 회복 사용 시 충전 75 중 10 소모 요구 사항 레벨 23 적 처치 시 24%의 확휼로 충전 획득"
    assert parse(text)[6]==24
    assert not parse(text.replace("24%","?"))


def test_native_gold_beats_repeated_thumbnail_error(tmp_path,monkeypatch):
    import cv2,base64,threading
    import numpy as np
    from play_runtime import computer as c
    app=c.GameComputer(tmp_path,threading.Event())
    app.ready=lambda:True
    frame=np.zeros((576,960,3),np.uint8)
    roi=np.zeros((60,156,3),np.uint8)
    monkeypatch.setattr(c.inventory,"gold_amount",lambda f:1417 if f is frame else 3417)
    monkeypatch.setattr(c.bot,"call_worker",lambda *a:dict(ok=True,image=base64.b64encode(cv2.imencode(".png",roi)[1]).decode()))
    assert app.merchant_gold(frame)==3417
    monkeypatch.setattr(c.bot,"call_worker",lambda *a:dict(ok=False))
    assert app.merchant_gold(frame) is None
