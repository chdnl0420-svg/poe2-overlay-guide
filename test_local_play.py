import queue
import threading
from unittest.mock import Mock

from play_runtime import live


def test_offline_loop_no_key_no_connection(tmp_path,monkeypatch):
    client=live.Live(tmp_path,threading.Event(),queue.Queue())
    monkeypatch.setattr(live,"log_event",Mock())
    client.frame=Mock(return_value="image")
    client.computer.inspect=Mock(side_effect=lambda image:client.stop.set())
    client.run_local()
    client.computer.inspect.assert_called_once_with("image")
    assert not client.connected


def test_local_loot_excludes_magic_flasks_and_unknown():
    assert live.category("파랑 마법 장비 주의","장갑") is None
    assert live.category("노랑 희귀 장비","생명력 플라스크") is None
    assert live.category("노랑 희귀 장비","") is None
    assert live.category("노랑 희귀 장비","희귀 장화")=="rare"
    assert live.category("흰색","미가공 스킬 젬")=="gem"
    assert live.category("흰색","엑잘티드 오브")=="currency"
    assert live.category("주황","거점") is None


def test_pending_purchase_freezes_all_input(tmp_path):
    client=live.Live(tmp_path,threading.Event(),queue.Queue())
    (tmp_path/"boot_order.json").write_text('{"stage":"buy_sent"}')
    client.computer.inspect=Mock()
    client.tick("frame")
    assert client.computer.manual
    client.computer.inspect.assert_not_called()


def test_no_active_google_api_endpoints():
    from pathlib import Path
    root=Path(__file__).parent
    for src in [*root.glob("*.py"),*(root/"play_runtime").glob("*.py")]:
        if src.name.startswith("test"):
            continue
        code=src.read_text(encoding="utf8")
        for forbidden in ("generativelanguage.googleapis.com","aiplatform.googleapis.com","GEMINI_API_KEY","google.genai","api.typesafe.ai","websocket.create_connection"):
            assert forbidden not in code,src


def test_local_vendor_requires_verified_review_and_protects_registered_items(tmp_path,monkeypatch):
    from types import SimpleNamespace
    client=live.Live(tmp_path,threading.Event(),queue.Queue())
    app=client.computer
    app.ready=Mock(return_value=True)
    app.storage_step=Mock()
    app.next_service=float("inf")
    app.storage="review"
    app.candidate=((2,3),"item")
    app.service_cards={"selling":("sell",(2,3)),"keeping":("keep",(2,3))}
    client.protected_names={"보호 장비"}
    for name,action,expected in [("보호 장비","review","keeping"),("화폐","stash","keeping"),("낡은 검","review","selling")]:
        monkeypatch.setattr(live.inventory,"classify",lambda *args:SimpleNamespace(name=name,action=action))
        client.local_storage(app)
        app.storage_step.assert_called_once_with(expected)
        app.storage_step.reset_mock()
    client.stop.set()
    client.local_storage(app)
    app.storage_step.assert_not_called()


def test_local_classification_sends_verified_currency_to_its_tab(tmp_path,monkeypatch):
    client=live.Live(tmp_path,threading.Event(),queue.Queue())
    app=client.computer
    app.ready=Mock(return_value=True)
    app.route_items=Mock()
    app.storage="deposit"
    app.next_service=float("inf")
    app.service_cards={"card":("classify",(1,2))}
    app.service_image=object()
    monkeypatch.setattr(app,"local_tab",lambda frame,point:"화폐")
    client.local_storage(app)
    app.route_items.assert_called_once_with(["card"],"화폐")


def test_local_command_does_not_start_network_or_execute_arbitrary_input(tmp_path):
    client=live.Live(tmp_path,threading.Event(),queue.Queue())
    client.computer.inspect=Mock(return_value=None)
    client.computer.start_stash=Mock()
    client.messages.put((None,"구매"))
    client.tick("sample")
    client.computer.start_stash.assert_not_called()
    assert not hasattr(client,"session")
    assert not hasattr(live,"websocket")


def test_local_direction_uses_tab_path(monkeypatch):
    import numpy as np
    from ai_direction_guide import AiDirectionEngine
    from play_runtime import poe2_local_reflex_bot as bot
    monkeypatch.setattr(bot,"choose_bfs_frontier_direction_from_map_bgr",lambda *a,**k:(2,"E",1,0,{"renderInfo":{"usedTabRidge":True}}))
    seen=[]
    engine=AiDirectionEngine(enabled=True,on_result=seen.append)
    assert engine.request_judge(np.zeros((576,960,3),np.uint8))
    assert engine.wait_until_idle()
    assert seen[0].direction=="E" and seen[0].provider=="local"


def test_local_tooltip_does_not_guess_unknown_or_mixed_classes():
    classify=lambda *names: live.inventory.tooltip_tab([{"text":name} for name in names])
    assert classify("엑잘티드 오브")=="화폐"
    assert classify("미가공 스킬 젬")=="스킬"
    assert classify("장갑")=="창고"
    assert classify("장갑","퀘스트 아이템") is None
    assert classify("장갑","엑잘티드 오브") is None
    assert classify("모르는 물건") is None


def test_paid_review_requires_local_choice_and_never_submits_new_purchase(tmp_path,monkeypatch):
    import json
    client=live.Live(tmp_path,threading.Event(),queue.Queue())
    (tmp_path/"boot_order.json").write_text(json.dumps(dict(id="receipt",stage="buy_sent")))
    client.computer.manual=True
    client.computer.ready=Mock(return_value=True)
    client.order.resume_paid=Mock(return_value=False)
    client.order.step=Mock()
    client.tick("image")
    client.order.resume_paid.assert_not_called()
    client.messages.put((None,"구매 장화 장착"))
    client.tick("image")
    client.order.resume_paid.assert_called_once_with(client.computer,"receipt")
    client.order.step.assert_not_called()
    assert client.computer.manual


def test_local_chat_no_api_key_prompt(tmp_path):
    from PySide6 import QtWidgets
    from local_play import PlayChat
    app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    tab=PlayChat(tmp_path)
    assert tab.equip_paid.isHidden()
    (tmp_path/"boot_order.json").write_text('{"stage":"buy_sent"}')
    tab.refresh()
    assert not tab.equip_paid.isHidden() and not tab.equip_paid.isEnabled()
    assert "Gemini" not in tab.log.toPlainText()
    tab.close()


def test_local_loot_yields_to_combat(tmp_path):
    client=live.Live(tmp_path,threading.Event(),queue.Queue())
    client.computer.cards={"id":(10,10,20,10)}
    client.local_loot=Mock()
    (tmp_path/"reflex_bot_status.json").write_text('{"mode":"COMBAT","detectedMonsters":1}')
    client.tick("image")
    assert not client.computer.cards
    client.local_loot.assert_not_called()


def test_protected_order_waits_for_explicit_review_before_focus(tmp_path):
    client=live.Live(tmp_path,threading.Event(),queue.Queue())
    client.computer.manual=True
    assert not client.focus_allowed()
    client.request_paid_review()
    assert client.focus_allowed()
    client.stop.set()
    assert not client.focus_allowed()
    client.stop.clear()
    client.review_requested=False
    client.computer.manual=False
    assert client.focus_allowed()
