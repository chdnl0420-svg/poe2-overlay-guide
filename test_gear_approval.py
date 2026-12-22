import time
import pytest
from play_runtime import boot_purchase as b, gear_advice as g


@pytest.fixture
def card(tmp_path,monkeypatch):
    monkeypatch.setattr(b,"log_event",lambda *a,**k:None)
    item=dict(name="새로운 장화",listing="a"*64,mods=["화염 저항 +20%"],
              exalted=2,evasion=45,requirements=["레벨 20"],properties=["회피 45"])
    row=dict(id="b"*32,current=dict(name="기존 장화"),slot="boots",level=30,
             searched=time.time(),confirmed=False,offer=item,reason="저항 개선")
    g.save(tmp_path/"gear"/(row["id"]+".json"),row)
    g.save(tmp_path/"gear_snapshots"/(row["id"]+".json"),row)
    monkeypatch.setattr(b,"lookup",lambda *_:dict(price=2,base="장화",listing="a"*64))
    return row


def test_one_order(tmp_path,card):
    p=b.Purchase(tmp_path)
    assert p.approve(card["id"],30)["ok"]
    assert not b.Purchase(tmp_path).approve(card["id"],30)["ok"]
    assert p.check(30)["ok"]
    p.mark("cancelled")
    assert not b.Purchase(tmp_path).approve(card["id"],30)["ok"]


@pytest.mark.parametrize("changes",[dict(slot="ring"),dict(confirmed=True),dict(searched=1),
                                    dict(current=dict(name="밤의 방랑자")),dict(offer={})])
def test_rejected(tmp_path,card,changes):
    g.save(tmp_path/"gear_snapshots"/(card["id"]+".json"),dict(card,**changes))
    g.save(tmp_path/"gear"/(card["id"]+".json"),dict(card,**changes))
    p=b.Purchase(tmp_path)
    assert not p.approve(card["id"],30)["ok"]
    assert not p.stage


@pytest.mark.parametrize("change",[dict(price=3),dict(listing="c"*64)])
def test_change(tmp_path,card,monkeypatch,change):
    p=b.Purchase(tmp_path)
    assert p.approve(card["id"],30)["ok"]
    monkeypatch.setattr(b,"lookup",lambda *_:dict(dict(price=2,base="장화",listing="a"*64),**change))
    assert not p.check(30)["ok"]
    assert p.stage is None


def test_changed_card(tmp_path,card):
    card["offer"]["exalted"]=3
    g.save(tmp_path/"gear"/(card["id"]+".json"),card)
    assert not b.Purchase(tmp_path).approve(card["id"],30)["ok"]


def test_local_review_never_orders(tmp_path,card,monkeypatch):
    import queue
    monkeypatch.setattr(g,"log_event",lambda *a,**k:None)
    monkeypatch.setattr(g,"offers",lambda *_:[card["offer"]])
    root=tmp_path/"play"
    g.save(tmp_path/"user_state.json",dict(equipped_items={"boots":card["current"]}))
    advice=g.Advice(root,queue.Queue())
    advice.local_review(30,0,"boots")
    advice.thread.join()
    advice.local_review(30,0)
    row,=g.pending(root)
    assert not (root/"boot_order.json").exists()
    assert b.Purchase(root).approve(row["id"],30)["ok"]


def test_empty_queue_is_not_proof(tmp_path,card):
    from unittest.mock import Mock
    p=b.Purchase(tmp_path)
    assert p.approve(card["id"],30)["ok"]
    p.mark("storage_pending")
    app=Mock(manual=False,keep_cells={},storage=None,stash_opened=False)
    app.stop.is_set.return_value=False
    p.prompt(app,time.monotonic())
    app.block_storage.assert_called_once()
    assert b.read(p.order_file)["stage"]=="storage_pending"


def test_guild_stash_never_deposits(monkeypatch):
    from unittest.mock import Mock
    import numpy as np
    app=Mock(manual=False)
    app.stop.is_set.return_value=False
    app.capture.return_value=({},np.zeros((576,960,3),dtype=np.uint8))
    monkeypatch.setattr(b,"trade_zone",lambda:True)
    monkeypatch.setattr(b,"in_hideout",lambda:False)
    monkeypatch.setattr(b,"stash_title",lambda _:"guild_stash")
    assert not b.verify_private_deposit(Mock(cell=(1,1)),app,"id",(1,1))
    app.storage_step.assert_not_called()
