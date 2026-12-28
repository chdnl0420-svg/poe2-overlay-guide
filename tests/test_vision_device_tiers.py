from types import SimpleNamespace

import numpy as np
import pytest

from play_runtime import vision_score_scene as mod
from tests.test_vision_score_stash import stash_frame


def test_higher_waystone_needs_matching_actual_level_at_both_scales(monkeypatch):
    f = stash_frame()
    f[66, 12:265] = 108
    f[72:82, 98:155:2] = 157
    r = mod.Reader()
    r.desired_tier = 2
    r.bind(f, np.zeros((1351, 2560, 3), np.uint8))
    at = {scale: ["경로석 (2등급)", "몬스터 레벨: 66"] for scale in (4.0, 2.0)}
    monkeypatch.setattr(r, "region", lambda _, box, scale: [dict(text=s) for s in at[scale]])
    assert r.item_tier(f, (31, 247)) == 2
    for bad in (
        ["경로석 (2등급)"],
        ["경로석 (2등급)", "아이템 레벨: 66"],
        ["경로석 (3등급)", "몬스터 레벨: 67"],
        ["경로석 (2등급)", "몬스터 레벨: 65"],
    ):
        at[2.0] = bad
        assert r.item_tier(f, (31, 247)) == 0
    at[2.0] = ["경로석 (2등급)", "몬스터 레벨: 66"]
    at[4.0] = ["경로석 (2등급)", "몬스터 레벨: 66", "경로석 (3등급)"]
    assert r.item_tier(f, (31, 247)) == 0


def atlas_reader(monkeypatch, desired=2):
    frame = stash_frame()
    reader = mod.Reader()
    reader.desired_tier = desired
    reader.bind(frame, frame)
    obs = SimpleNamespace(
        atlas_node_selected=True,
        atlas_nodes=(),
        waystone_slot_point=(0.43, 0.55),
        waystone_inserted=False,
        inventory_open=True,
        unidentified_slots=(),
    )
    monkeypatch.setattr(reader, "region", lambda *args: [])
    monkeypatch.setattr(mod, "activation_point", lambda *args: (420, 390))
    monkeypatch.setattr(mod, "stamped_cells", lambda *args: ((680, 390),))
    return reader, frame, obs


@pytest.mark.parametrize("goal", [1, 2, 8, 16])
def test_target_tier_controls_bag_and_slot(monkeypatch, goal):
    r, f, obs = atlas_reader(monkeypatch, goal)
    monkeypatch.setattr(r, "item_tier", lambda *args: goal)
    assert mod.Target("stone", (680, 390)) in r.atlas(f, obs, (680, 390)).targets
    assert "slot_empty" in r.atlas(f, obs, (680, 390)).signals
    obs.waystone_inserted = True
    slot = (round(0.43 * 960), round(0.55 * 576))
    matched = r.atlas(f, obs, slot)
    assert "slot_empty" not in matched.signals
    assert f"slot_tier_{goal}" in matched.signals
    assert ("slot_tier_one" in matched.signals) == (goal == 1)
    monkeypatch.setattr(r, "item_tier", lambda *args: goal % 16 + 1)
    mismatch = r.atlas(f, obs, slot)
    assert "tier_incompatible" in mismatch.signals
    assert not any(t.name == "activate" for t in mismatch.targets)


def test_only_exact_goal_stock_is_transferable_and_minimum_not_exact_requirement(monkeypatch):
    r, f, obs = atlas_reader(monkeypatch, 3)
    monkeypatch.setattr(r, "region", lambda *args: [dict(text="입장 조건 경로석 (2등급) 이상")])
    monkeypatch.setattr(r, "item_tier", lambda *args: 3)
    assert mod.Target("stone", (680, 390)) in r.atlas(f, obs, (680, 390)).targets
    monkeypatch.setattr(r, "region", lambda *args: [dict(text="입장 조건 경로석 (4등급) 이상")])
    assert "tier_incompatible" in r.atlas(f, obs, (680, 390)).signals
    monkeypatch.setattr(
        r, "region", lambda f, box, scale: [{"text": "보관함" if box[0] < 200 else "소지품창"}]
    )
    monkeypatch.setattr(mod, "stamped_cells", lambda raw: ())
    monkeypatch.setattr(mod, "stock_cells", lambda raw: ((32, 260),))
    assert mod.Target("stone", (32, 260)) in r.stash(f, (32, 260)).targets
    monkeypatch.setattr(r, "item_tier", lambda *args: 4)
    assert not any(t.name == "stone" for t in r.stash(f, (32, 260)).targets)


def test_bag_mismatch_requires_inspection_of_every_current_candidate(monkeypatch):
    r, f, obs = atlas_reader(monkeypatch)
    cells = ((678, 390), (701, 390))
    monkeypatch.setattr(mod, "stamped_cells", lambda raw: cells)
    monkeypatch.setattr(r, "item_tier", lambda *args: 3)
    assert "bag_tier_mismatch" not in r.atlas(f, obs, cells[0]).signals
    assert "bag_tier_mismatch" in r.atlas(f, obs, cells[1]).signals
    monkeypatch.setattr(r, "item_tier", lambda *args: 0)
    assert "bag_tier_mismatch" not in r.atlas(f, obs, cells[0]).signals
    monkeypatch.setattr(r, "item_tier", lambda *args: 2)
    assert "bag_tier_mismatch" not in r.atlas(f, obs, cells[0]).signals


def test_wrong_bag_stone_does_not_block_verified_target_in_stash(monkeypatch):
    r, frame, obs = atlas_reader(monkeypatch)
    monkeypatch.setattr(
        r, "region", lambda f, box, scale: [{"text": "보관함" if box[0] < 200 else "소지품창"}]
    )
    monkeypatch.setattr(mod, "stock_cells", lambda raw: ((32, 260),))
    monkeypatch.setattr(r, "item_tier", lambda f, point: 1 if point == (680, 390) else 2)
    assert not any(t.name == "stone" for t in r.stash(frame, (32, 260)).targets)
    glimpse = r.stash(frame, (680, 390))
    assert "bag_marked" not in glimpse.signals
    assert mod.Target("stone", (32, 260)) in r.stash(frame, (32, 260)).targets
    frame[389, 680] = (111, 133, 155)
    assert not any(t.name == "stone" for t in r.stash(frame, (32, 260)).targets)


def test_new_unexamined_candidate_prevents_bag_mismatch(monkeypatch):
    r, f, obs = atlas_reader(monkeypatch)
    monkeypatch.setattr(r, "item_tier", lambda *args: 3)
    obs.unidentified_slots = ((0.81, 0.65),)
    state = r.atlas(f, obs, (680, 390))
    assert "bag_tier_mismatch" not in state.signals
    assert mod.Target("unread", (round(0.81 * 960), round(0.65 * 576))) in state.targets


@pytest.mark.parametrize("reply,undo",[
    ({"ok":True},False), ({"ok":True,"skipped":"cooldown"},True),
    ({"ok":False,"vetoed":"user_input"},True), ({"ok":True,"vetoed":True,"clicks":1},False),
    ({"ok":False,"interrupted":True},False), (None,False), ("timeout",False),
])
def test_reserved_spend_is_only_cancelled_on_proven_non_delivery(monkeypatch,reply,undo):
    import threading
    from unittest.mock import Mock
    from play_runtime import vision_session as session
    owner=Mock()
    monkeypatch.setattr(session,"_hands_off",lambda **kw:None)
    def worker(command,params):
        if reply=="timeout":
            raise TimeoutError
        return reply
    try:
        session._dispatch(worker,threading.Event(),"click",dict(x=480,y=200,button="left",holdMs=40,aimed=True),
                          reservation=owner)
    except (session._Stop,TimeoutError):
        pass
    assert owner.cancel_unsent.call_count==int(undo)


def test_atlas_worker_checks_the_active_binding_and_rejects_shared_keys(tmp_path):
    import re
    import subprocess
    from pathlib import Path
    from play_runtime.vision_atlas_progress import atlas_binding
    source=Path(mod.__file__).with_name("game_worker.ps1").read_text(encoding="utf-8-sig")
    function=re.search(r"(?s)function Test-SkillBinding\b.*?\r?\n\}",source)[0]
    function=re.sub(r"(?m)^  \$file = .+$","  $file = $configPath",function)
    prefix="[GENERAL]\nlast_selected_KBM_input_mode=wasd\n[ACTION_KEYS]\nuse_bound_skill1=85 2\n[WASD_ACTION_KEYS]\n"
    binding="open_atlas_passives_screen=85 2\n"
    configs=[prefix+binding,prefix+binding+"use_bound_skill1=85 2\n",prefix+"open_portal=85 2\n",
             prefix.replace("wasd","mouse")+binding,prefix+binding+"inventory=85 2\n"]
    expected=[True,False,False,False,False]
    script=function+"\n"
    for i,config in enumerate(configs):
        (tmp_path/f"{i}.ini").write_text(config,encoding="ascii")
        script+=f"$configPath = '{i}.ini'\nTest-SkillBinding 'Ctrl+U'\n"
    assert [atlas_binding(c) for c in configs]==expected
    result=subprocess.run(["powershell","-NoProfile","-NonInteractive","-Command",script],
                          cwd=tmp_path,capture_output=True,text=True,timeout=15,check=True,
                          creationflags=subprocess.CREATE_NO_WINDOW)
    assert result.stdout.splitlines()==list(map(str,expected))


def test_purchase_settles_only_after_two_matching_reads_and_closes_verified_vendor(tmp_path,monkeypatch):
    from play_runtime import inventory,vision_waystone_supply as supplymod
    from tests.test_vision_waystone_supply import ZONE,POINT,prepare,quote
    f=np.zeros((576,960,3),np.uint8)
    reader=SimpleNamespace(frame=f,original=f,region=lambda *a:[dict(text="도리아니"),dict(text="아이템 구매")])
    supply=supplymod.WaystoneSupply(tmp_path)
    prepare(supply)
    assert not quote(supply,5.) and quote(supply,6.)
    assert supply.begin_purchase(ZONE,6.1,POINT)
    supply.shop_at=6.
    monkeypatch.setattr(inventory,"vendor_open",lambda *a:True)
    monkeypatch.setattr(supplymod,"_bag_stock",lambda *a:(1,41,()))
    monkeypatch.setattr(supplymod,"_bag_gold",lambda *a:10000)
    def inspect(t,scene=None):
        return supplymod.observe_supply_scene(supply,reader,f,scene,POINT,"메뉴 또는 패널",True,ZONE,t)
    assert not inspect(6.2).targets and supply.pending
    for t in (6.4,6.5,6.7):
        seen=inspect(t)
        assert "supplied" in seen.signals and not supply.pending
        assert seen.targets==(mod.Target("close",(327,51)),)
        assert {c.label for c in mod.options(seen,()) if c.kind!="wait"}=={"close"}
    monkeypatch.setattr(inventory,"vendor_open",lambda *a:False)
    assert inspect(6.8) is None


def test_doryani_nameplate_needs_two_agreeing_local_reads_and_one_target():
    from play_runtime.vision_waystone_supply import doryani_target
    f=np.full((576,960,3),43,np.uint8)
    f[210:218,438:466:2]=153
    f[274:278,452:468]=150
    def read(frame,box,scale):
        if box[2]-box[0]>50:
            return [dict(text="도리아니 /|十",x=338,y=169,w=43,h=9)]
        return [dict(text=values[scale],x=9,y=3,w=28,h=8)]
    values={3.:"도리아니",4.:"도리아니"}
    reader=SimpleNamespace(region=read)
    assert doryani_target(f,reader)==(451,214)
    raw=np.repeat(np.repeat(f,2,axis=0),2,axis=1)
    downsampled=np.full_like(f,43)
    assert doryani_target(downsampled,SimpleNamespace(frame=downsampled,original=raw,region=read))==(451,214)
    values[3.]="오즈월드"
    assert doryani_target(f,reader) is None
    values[3.]="도리아니"
    cache=SimpleNamespace(vendor_plate=None)
    assert doryani_target(f,reader,cache,5.)==(451,214)
    f[133:141,215:243:2]=153
    assert doryani_target(f,reader) is None
    assert doryani_target(f,reader,cache,5.5) is None


@pytest.mark.parametrize("extra",["에센스 1개","영혼 핵","미지의 교환 재료","도리아니 룬","2","추가 결제", "1 Scroll"])
def test_an_unrecognized_cost_line_always_prevents_purchase(extra):
    from play_runtime.vision_waystone_supply import _vendor_quote
    lines=["경로석 (1등급)","몬스터 레벨: 65","가격: 5,000 골드",extra,"수량: 1"]
    rows=[dict(text=line,x=20,y=5+index*12,w=90,h=10) for index,line in enumerate(lines)]
    reader=SimpleNamespace(item_tier=lambda *a:1,region=lambda *a:rows)
    assert not _vendor_quote(reader,None,(212,188))


def test_vendor_cannot_spend_after_switching_merchant_or_tab(tmp_path,monkeypatch):
    from play_runtime import inventory,vision_waystone_supply as supplymod
    from tests.test_vision_waystone_supply import ZONE,POINT,prepare
    f=np.zeros((576,960,3),np.uint8)
    headings=[dict(text="도리아니"),dict(text="아이템 구매")]
    reader=SimpleNamespace(frame=f,original=f,region=lambda *a:headings)
    supply=supplymod.WaystoneSupply(tmp_path)
    prepare(supply)
    supply.shop_at=5.
    monkeypatch.setattr(inventory,"vendor_open",lambda *a:True)
    monkeypatch.setattr(supplymod,"_vendor_stock",lambda *a:(POINT,))
    monkeypatch.setattr(supplymod,"_bag_stock",lambda *a:(0,41,()))
    monkeypatch.setattr(supplymod,"_bag_gold",lambda *a:15000)
    monkeypatch.setattr(supplymod,"_vendor_quote",lambda *a:dict(tier=1,level=65,price_gold=5000,quantity=1,item_point=POINT))
    def inspect(t):
        return supplymod.observe_supply_scene(supply,reader,f,None,POINT,"메뉴 또는 패널",True,ZONE,t)
    inspect(5.1)
    assert any(t.name=="buy_t1" for t in inspect(5.3).targets)
    headings.append(dict(text="판매"))
    inspect(5.5)
    assert not supply.begin_purchase(ZONE,5.6,POINT)
    assert supply.shop_at < 0
    headings[:]=[dict(text="다른 상인"),dict(text="아이템 구매")]
    inspect(5.7)
    inspect(5.8)
    assert not supply.begin_purchase(ZONE,5.9,POINT)


def test_departure_discards_old_availability_without_losing_pending_receipt(tmp_path):
    from play_runtime.vision_score_run import ScoreRun
    from tests.test_vision_waystone_supply import ZONE,POINT,prepare,quote
    run=ScoreRun(tmp_path,SimpleNamespace(encode=lambda frame:[0.]*96),"trip")
    run.zone=run.book.private_hub=ZONE
    prepare(run.supply)
    assert not quote(run.supply,5.) and quote(run.supply,5.3)
    assert run.supply.begin_purchase(ZONE,5.4,POINT)
    run.offer(np.zeros((576,960,3),np.uint8),scene=mod.Scene("field",life=1.),captured=6.,
              zone="MapCliffside:50",kind="combat",atlas=True,deaths=0,bound=("move_up",))
    assert run.supply.stash_at < 0 and run.supply.device_at < 0 and run.supply.quote is None
    assert run.supply.pending and run.supply.path.exists()
    run.close()


def test_atlas_uses_only_stamped_cells_when_available_ignoring_gear_slots(monkeypatch):
    r, f, obs = atlas_reader(monkeypatch, desired=1)
    monkeypatch.setattr(mod, "stamped_cells", lambda *_: ((668, 357),))
    obs.unidentified_slots = tuple(
        (0.74 + 0.025 * c, 0.58 + 0.05 * row) for row in range(3) for c in range(5)
    )[:14]
    idle = r.atlas(f, obs, None)
    assert [(t.name, t.point) for t in idle.targets if t.name in ("unread", "stone")] == [
        ("unread", (668, 357))
    ]
    monkeypatch.setattr(r, "item_tier", lambda *_: 1)
    hovered = r.atlas(f, obs, (668, 357))
    assert [(t.name, t.point) for t in hovered.targets if t.name in ("unread", "stone")] == [
        ("stone", (668, 357))
    ]


def test_atlas_falls_back_to_unidentified_slots_when_stamps_empty_or_all_wrong_tier(monkeypatch):
    r, f, obs = atlas_reader(monkeypatch, desired=1)
    monkeypatch.setattr(mod, "stamped_cells", lambda *_: ())
    obs.unidentified_slots = ((0.72, 0.68),)
    assert mod.Target("unread", (691, 392)) in r.atlas(f, obs, None).targets

    r2, f2, obs2 = atlas_reader(monkeypatch, desired=1)
    cells = ((678, 390), (701, 390))
    monkeypatch.setattr(mod, "stamped_cells", lambda *_: cells)
    obs2.unidentified_slots = ((0.81, 0.65),)
    monkeypatch.setattr(r2, "item_tier", lambda *_: 3)
    first = r2.atlas(f2, obs2, cells[0])
    assert [t.point for t in first.targets if t.name == "unread"] == [cells[1]]
    second = r2.atlas(f2, obs2, cells[1])
    assert "bag_tier_mismatch" not in second.signals
    assert [t.point for t in second.targets if t.name == "unread"] == [
        (round(0.81 * 960), round(0.65 * 576))
    ]


def test_atlas_fallback_caches_confirmed_non_waystone_tooltip_only_when_tooltip_box_visible(monkeypatch):
    r, f, obs = atlas_reader(monkeypatch, desired=1)
    monkeypatch.setattr(mod, "stamped_cells", lambda *_: ())
    obs.unidentified_slots = ((0.72, 0.68),)
    monkeypatch.setattr(r, "region", lambda *a: [{"text": "두꺼운 톱날 양손 검", "x": 10, "y": 5, "w": 80, "h": 14}])
    r.atlas(f, obs, (691, 392))
    assert mod.Target("unread", (691, 392)) in r.atlas(f, obs, None).targets

    f[180:182, 590:790] = (100, 120, 155)
    f[188:197, 653:732:2] = 171
    hovered = r.atlas(f, obs, (691, 392))
    assert not any(t.point == (691, 392) for t in hovered.targets)
    later = r.atlas(f, obs, None)
    assert not any(t.point == (691, 392) for t in later.targets)

    f[390, 691] = (200, 210, 220)
    changed = r.atlas(f, obs, None)
    assert mod.Target("unread", (691, 392)) in changed.targets


def test_atlas_fallback_does_not_cache_waystone_tooltip_missing_level_as_non_waystone(monkeypatch):
    r, f, obs = atlas_reader(monkeypatch, desired=1)
    monkeypatch.setattr(mod, "stamped_cells", lambda *_: ())
    obs.unidentified_slots = ((0.72, 0.68),)
    f[180:182, 590:790] = (100, 120, 155)
    f[188:197, 653:732:2] = 171
    monkeypatch.setattr(r, "region", lambda *a: [{"text": "경로석 (1등급)", "x": 10, "y": 5, "w": 80, "h": 14}])
    r.atlas(f, obs, (691, 392))
    assert mod.Target("unread", (691, 392)) in r.atlas(f, obs, None).targets
