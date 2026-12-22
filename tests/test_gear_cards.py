from unittest.mock import Mock
from play_runtime.gear_card import details, supported, ready


def candidate():
    return dict(id="a"*32, slot="boots", level=32, searched=100, reason="저항 보완",
                current=dict(name="기존 장화", mod_labels=["회피 +3"]),
                offer=dict(name="새 장화", listing="b"*64, exalted=2, evasion=123,
                           requirements=["레벨 31"], mods=["냉기 저항 +20%", "<옵션>"], fee_gold=0))


def test_full_card():
    row=candidate()
    body=details(row)
    for value in ["기존 장화", "회피 +3", "레벨 31", "32", "2 엑잘", "0 골드",
                  "저항 보완", "냉기 저항 +20%", "<옵션>", "b"*64, "장화", "보관"]:
        assert value in body
    assert supported(row)
    assert not supported(dict(row, slot="ring"))
    assert not supported(dict(row, confirmed=True))
    assert not supported(dict(row, offer=dict(row["offer"], listing="x|명령")))


def test_changed_or_stopped(tmp_path):
    import json
    session=Mock()
    live=session.live
    live.connected=True
    live.stop.is_set.return_value=False
    live.computer.manual=live.computer.storage=live.order.stage=None
    session.is_alive.return_value=True
    row=candidate()
    path=tmp_path/"gear"/(row["id"]+".json")
    path.parent.mkdir()
    path.write_text(json.dumps(row),encoding="utf8")
    assert ready(tmp_path,session,row)
    live.stop.is_set.return_value=True
    assert not ready(tmp_path,session,row)
    live.stop.is_set.return_value=False
    row["offer"]["exalted"]=3
    assert not ready(tmp_path,session,row)


def test_only_confirmed_card_queues_once():
    from local_play import PlayChat
    chat = Mock()
    chat.gear_confirmation = None
    chat.gear_sent = set()
    chat.send.side_effect = lambda message: PlayChat.send(chat, message)
    chat.gear_ready.side_effect = lambda session, row: row["id"] not in chat.gear_sent
    row = candidate()
    command = "장비 구매 승인|" + row["id"]
    chat.send(command)
    chat.send("장화 구매 장착|새 장화|2|기존 장화")
    queue = chat.session.live.messages
    queue.put.assert_not_called()
    PlayChat.approve_gear(chat, chat.session, row)
    PlayChat.approve_gear(chat, chat.session, row)
    queue.put.assert_called_once_with((None, command))
