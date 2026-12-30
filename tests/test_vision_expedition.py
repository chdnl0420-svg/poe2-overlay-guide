from datetime import datetime

import numpy as np

from play_runtime.vision_atlas_mapping import build_atlas_observation_from_frame
from play_runtime.vision_session import _ZoneTracker


def feed(tracker, *lines, pid=36):
    stamp = datetime.now().strftime("%Y/%m/%d %H:%M:%S")
    tracker._consume_log_chunk("".join(
        f"{stamp} 1500000000 2caa061b [DEBUG Client {pid}] {line}\n"
        for line in lines
    ).encode("utf-8"))


def test_scene_does_not_destroy_instance_identity_and_respawn_is_not_a_new_map():
    tracker = _ZoneTracker()
    tracker.bind_target(36)
    feed(tracker, 'Generating level 63 area "G6_4" with seed 1911090852',
         '[SCENE] Set Source [타바카이의 꿈]')
    assert tracker.log_zone_name == "타바카이의 꿈"
    assert tracker.instance_key == "G6_4:1911090852"
    assert not tracker.is_atlas_map
    feed(tracker, 'Generating level 65 area "MapPlaza" with seed 104', pid=12)
    assert not tracker.is_atlas_map
    for _ in range(2):
        feed(tracker, 'Generating level 65 area "MapPlaza" with seed 104',
             '[SCENE] Set Source [대광장]')
        assert tracker.is_atlas_map
        assert tracker.instance_key == "MapPlaza:104"
    feed(tracker, 'Generating level 65 area "HideoutShrine" with seed 200')
    assert not tracker.is_atlas_map
    tracker.bind_target(144)
    assert not tracker.instance_key


def test_generated_area_kind_wins_over_unknown_translated_names():
    tracker = _ZoneTracker()
    tracker.bind_target(36)
    for area, label, kind in (("G6_town", "남은 모든 것", "town"),
                              ("G9_town", "새로운 장소", "town"),
                              ("HideoutShrine", "확인된 장소", "hideout"),
                              ("MapPlaza", "대광장", "combat")):
        feed(tracker, f'Generating level 64 area "{area}" with seed 1',
             '[SCENE] Set Source [(null)]', f'[SCENE] Set Source [{label}]',
             f'[LOADING SCREEN] ({label}) Duration = 1.5 seconds')
        assert tracker.instance_key == f"{area}:1"
        assert tracker.log_zone_name == label
        assert tracker.log_zone_kind == kind
    feed(tracker, "[SCENE] Set Source [킹스마치]")
    assert tracker.log_zone_kind == "town" and not tracker.instance_key
    assert not tracker.is_atlas_map


def test_localized_hideout_keeps_generated_key_and_ignores_scene_tabs():
    tracker = _ZoneTracker()
    tracker.bind_target(36)
    feed(tracker, 'Generating level 65 area "HideoutFelled" with seed 1',
         '[SCENE] Set Source [벌채된 은신처]', '[SCENE] Set Source [6장]')
    assert tracker.log_zone_kind == "hideout"
    assert tracker.instance_key == "HideoutFelled:1"


def test_prior_map_caption_is_linked_to_instance_and_reset_with_process():
    tracker=_ZoneTracker()
    tracker.bind_target(36)
    feed(tracker,'Generating level 65 area "MapTrial" with seed 7','[SCENE] Set Source [실험 해안]',
         'Generating level 65 area "HideoutShrine" with seed 1','[SCENE] Set Source [성소 은신처]')
    assert tracker.last_atlas==("MapTrial:7","실험 해안")
    tracker.bind_target(71)
    assert tracker.last_atlas is None


def test_silence_and_elapsed_time_are_never_completion_proof():
    for elapsed, idle in [(10, 26), (241, 0), (7200, 600)]:
        obs = build_atlas_observation_from_frame(
            np.full((576, 960, 3), 42, np.uint8), zone_kind="combat",
            hunt_elapsed_sec=elapsed, no_enemy_no_frontier_sec=idle,
        )
        assert not obs.map_completed


def test_no_invented_item_identity_or_tier(monkeypatch):
    from play_runtime import vision_atlas_mapping as atlas
    monkeypatch.setattr(atlas, "_detect_atlas_top_chrome_mode", lambda *args: "client")
    monkeypatch.setattr(atlas, "scan_inventory_slots_summary", lambda *args, **kw: {
        "inventory_open": True, "empty_count": 58, "safe_loot_points": [(0.71, 0.65), (0.81, 0.72)],
    })
    obs = build_atlas_observation_from_frame(np.full((576, 960, 3), 42, np.uint8), zone_kind="hideout")
    assert obs.candidates == ()
    assert len(obs.unidentified_slots) == 2


def test_average_overtime_returns_to_fresh_map_without_fake_completion(tmp_path):
    from play_runtime.vision_expedition import Expedition
    book=Expedition(tmp_path)
    book.zone=book.unfinished="MapTrial:3"
    book.kind="combat"
    book.private_hub="HideoutA:1"
    book.seen.update(("MapTrial:1","MapTrial:2",book.zone))
    book.play_seconds={"MapTrial:1":400.,"MapTrial:2":800.,book.zone:899.}
    book.baseline_runs={"MapTrial:1","MapTrial:2"}
    assert book.mean_duration()==600.
    assert book.record_time(book.zone,1.)==0
    assert book.record_time(book.zone,1.)<0
    assert not book.record_time(book.zone,15.)
    assert book.play_seconds[book.zone]==901.
    book.save()
    book=Expedition(tmp_path)
    assert book.mean_duration()==600.
    rewards=book.observe("HideoutA:1","hideout",False,0,{"voluntary_return"})
    assert rewards["overtime_return"]>0 and "early_exit" not in rewards
    assert not book.cleared and not book.returned and not book.cycles
    for name in book.hub_events:
        observed={name,"slot_tier_one"}
        if name=="inserted":
            for death,partial in ((0,observed),(0,{"inserted","occupied"}),(1,observed|{"occupied"})):
                assert "inserted" not in book.observe(book.private_hub,"hideout",False,death,partial)
                assert "inserted" not in book.stages and book.slot_tier is None
            observed.add("occupied")
        rewards=book.observe(book.private_hub,"hideout",False,0,observed)
        if name=="inserted":
            assert rewards["inserted"]>0
            assert not book.observe(book.private_hub,"hideout",False,0,observed)
    assert rewards["activated"]>0
    assert not book.observe(book.private_hub,"hideout",False,0,{"activated"})
    assert book.observe("MapTrial:4","combat",True,0,{"portal_entry"})["entered"]>0
    assert not book.cycles
    book.cleared.add("MapTrial:2")
    assert book.mean_duration()==800.


def test_new_map_after_death_pays_only_for_observed_progress_once(tmp_path):
    from play_runtime.vision_expedition import Expedition, DEATH_PENALTY
    b=Expedition(tmp_path)
    hub=b.zone=b.private_hub="HideoutA:1"
    b.kind="hideout"
    old="MapFailed:7"
    b.observe(old,"combat",True,0,{"portal_entry"})
    b.record_time(old,1.)
    assert b.observe(old,"combat",True,1,set())=={"death":DEATH_PENALTY}
    assert not b.observe(hub,"hideout",False,0,set())
    b=Expedition(tmp_path)
    assert not b.observe(hub,"hideout",False,0,{"atlas","selected"})
    evidence={"inserted","slot_tier_1","occupied"}
    for missing in ("slot_tier_1","occupied"):
        assert not b.observe(hub,"hideout",False,0,evidence-{missing})
    earned=b.observe(hub,"hideout",False,0,{"supplied"})
    assert earned=={"supplied":1.}
    assert not b.observe(hub,"hideout",False,0,{"supplied"})
    earned.update(b.observe(hub,"hideout",False,0,evidence))
    assert earned.get("inserted")==1.25
    assert not b.observe(hub,"hideout",False,0,evidence)
    b=Expedition(tmp_path)
    earned.update(b.observe(hub,"hideout",False,0,{"activated"}))
    assert earned.get("activated")==2.
    assert not b.observe(hub,"hideout",False,0,{"activated"})
    assert not b.observe(old,"combat",True,0,{"portal_entry"})
    assert not b.observe(hub,"hideout",False,0,set())
    assert not b.observe(hub,"hideout",False,0,evidence|{"activated"})
    earned.update(b.observe("MapNext:8","combat",True,0,{"portal_entry"}))
    assert earned.get("entered")==2. and sum(earned.values()) < -DEATH_PENALTY
    assert not b.cycles and not b.cleared and not b.returned and not b.overtime_return
    assert not b.run_deaths


def test_first_death_at_home_transition_qualifies_only_the_departed_map(tmp_path):
    from play_runtime.vision_expedition import Expedition, DEATH_PENALTY
    b=Expedition(tmp_path)
    hub=b.zone=b.private_hub="HideoutA:1"
    b.kind="hideout"
    b.observe("MapFailed:7","combat",True,0,{"portal_entry"})
    b.record_time("MapFailed:7",1.)
    assert b.observe(hub,"hideout",False,1,{"supplied"})=={"death":DEATH_PENALTY}
    b=Expedition(tmp_path)
    assert b.run_deaths==1
    assert b.observe(hub,"hideout",False,0,{"supplied"})=={"supplied":1.}
    assert not b.cycles and not b.returned and not b.overtime_return


def test_death_in_loading_after_a_verified_map_does_not_consume_the_next_receipt(tmp_path):
    from play_runtime.vision_expedition import Expedition, DEATH_PENALTY
    b=Expedition(tmp_path)
    hub=b.zone=b.private_hub="HideoutA:1"
    b.kind="hideout"
    b.observe("MapFailed:7","combat",True,0,{"portal_entry"})
    b.record_time("MapFailed:7",1.)
    assert b.observe("","unknown",False,1,set())=={"death":DEATH_PENALTY}
    b=Expedition(tmp_path)
    assert b.run_deaths==1
    assert not b.observe(hub,"hideout",False,0,set())
    assert b.observe(hub,"hideout",False,0,{"supplied"})=={"supplied":1.}
    assert not b.cycles and not b.returned and not b.overtime_return


def test_death_in_first_loading_window_counts_without_paying_for_zero_duration(tmp_path):
    from play_runtime.vision_expedition import Expedition, DEATH_PENALTY
    b=Expedition(tmp_path)
    hub=b.zone=b.private_hub="HideoutA:1"
    b.kind="hideout"
    b.desired_tier=b.slot_tier=2
    b.stages.update(b.hub_events)
    b.observe("MapFailed:7","combat",True,0,{"portal_entry"})
    assert b.observe("","unknown",False,1,{"supplied"})=={"death":DEATH_PENALTY}
    b=Expedition(tmp_path)
    assert b.run_deaths==1 and not b.supplied
    assert not b.observe(hub,"hideout",False,0,set())
    assert b.desired_tier==1 and b.active_tier is None
    assert not b.observe(hub,"hideout",False,0,{"supplied"})


def test_death_never_erases_a_verified_purchase_or_duplicates_its_credit(tmp_path):
    from play_runtime.vision_expedition import Expedition, DEATH_PENALTY
    b=Expedition(tmp_path)
    hub=b.zone=b.private_hub="HideoutA:1"
    b.kind="hideout"
    b.observe("MapFailed:7","combat",True,0,{"portal_entry"})
    b.record_time("MapFailed:7",1.)
    proof={"supplied","purchase_verified","purchased_tier_1"}
    assert b.observe(hub,"hideout",False,1,proof)=={"death":DEATH_PENALTY}
    b=Expedition(tmp_path)
    assert b.supplied and not b.observe(hub,"hideout",False,0,proof)


def test_unverified_or_untracked_death_does_not_qualify_a_replacement(tmp_path):
    from play_runtime.vision_expedition import Expedition
    b=Expedition(tmp_path)
    hub=b.private_hub="HideoutA:1"
    b.observe("MapUnknown:4","combat",True,1,set())
    assert not b.observe(hub,"hideout",False,0,{"atlas","selected","supplied"})
    assert not b.observe(hub,"hideout",False,0,{"inserted","occupied","slot_tier_1"})
    assert not b.observe(hub,"hideout",False,0,{"activated"})
    assert not b.observe("MapNext:5","combat",True,0,{"portal_entry"})


def test_short_or_unverified_stays_cannot_make_a_farming_threshold(tmp_path):
    from play_runtime.vision_expedition import Expedition
    book=Expedition(tmp_path)
    book.unfinished=book.zone="Map:1"
    book.kind="combat"
    book.private_hub="HideoutA:1"
    book.seen.update(("Map:1","Map:2","Map:3","Map:4"))
    book.play_seconds={"Map:1":800.,"Map:2":3.,"Map:3":10.,"Map:4":7.}
    assert book.mean_duration() is None
    assert book.record_time(book.zone,1.)==0.
    rewards=book.observe(book.private_hub,"hideout",False,0,{"voluntary_return"})
    assert rewards["early_exit"]<0 and "overtime_return" not in rewards


def test_first_finished_attempts_update_the_reference_before_restart(tmp_path):
    from play_runtime.vision_expedition import Expedition
    b=Expedition(tmp_path)
    hub=b.zone=b.private_hub="HideoutA:1"
    b.kind="hideout"
    for n,seconds in enumerate((100,200)):
        b.stages.update(b.hub_events)
        b.slot_tier=1
        zone=f"MapTest:{n}"
        b.observe(zone,"combat",True,0,{"portal_entry"})
        for _ in range(seconds):
            b.record_time(zone,1.)
        b.note_result(zone,{"explore":.09,"damage":.2})
        b.observe(hub,"hideout",False,1,set())
    b.observe("MapTest:new","combat",True,0,set())
    assert b.mean_duration()==150.
    assert Expedition(tmp_path).mean_duration()==150.


def test_first_overdue_hub_observation_considers_fresh_proof_in_the_same_frame(tmp_path):
    from play_runtime.vision_expedition import Expedition
    book=Expedition(tmp_path)
    book.private_hub="HideoutHome:1"
    book.zone=book.unfinished="MapOld:2"
    book.kind="combat"
    book.seen.update({"MapOld:2","MapFull:1"})
    book.cleared.add("MapFull:1")
    book.play_seconds={"MapOld:2":950.,"MapFull:1":600.}
    signals={"voluntary_return","atlas","selected","slot_tier_1","inserted","occupied"}
    first=book.observe(book.private_hub,"hideout",False,0,signals)
    assert first=={"overtime_return":.3,"inserted":1.25}
    assert not book.observe(book.private_hub,"hideout",False,0,signals)
    assert not book.returned and book.cycles==0


def test_reentering_same_overdue_map_keeps_penalizing_repeat_entry(tmp_path):
    from play_runtime.vision_expedition import Expedition
    b=Expedition(tmp_path)
    zone="MapTrial:5"
    hub=b.private_hub=b.zone="HideoutA:1"
    b.kind="hideout"
    b.overtime_return=b.unfinished=zone
    b.seen.add(zone)
    b.play_seconds[zone]=1250.
    assert b.observe(zone,"combat",True,0,{"portal_entry"})=={"repeat_map":-.3}
    assert b.play_seconds[zone]==1250. and not b.cycles
    b.observe(hub,"hideout",False,0,{"voluntary_return"})
    assert b.observe(zone,"combat",True,0,{"portal_entry"})["repeat_map"] < 0
    b.observe(hub,"hideout",False,0,{"voluntary_return"})
    assert b.observe(zone,"combat",True,0,{"portal_entry"})["repeat_map"] < 0
    assert not b.cleared and not b.returned


def test_starting_in_the_middle_of_a_map_cannot_create_a_short_clear_time(tmp_path):
    from play_runtime.vision_expedition import Expedition
    book=Expedition(tmp_path)
    zone="MapPartial:1"
    book.observe(zone,"combat",True,0,set())
    book.record_time(zone,1.)
    book.observe(zone,"combat",True,0,{"complete"})
    book.record_time(zone,1.)
    book.observe(zone,"combat",True,0,{"complete"})
    assert zone in book.cleared and zone not in book.play_seconds
    assert book.mean_duration() is None


def test_no_cycle_for_a_return_without_portal_or_entry_without_approved_action(tmp_path):
    from play_runtime.vision_expedition import Expedition
    b=Expedition(tmp_path)
    b.private_hub="HideoutA:1"
    for signal in (set(),{"complete"},{"complete"}):
        b.observe("MapClear:1","combat",True,0,signal)
    assert b.cleared=={"MapClear:1"}
    assert "return" not in b.observe("HideoutA:1","hideout",False,0,set())
    assert not b.returned
    b.observe("MapClear:1","combat",True,0,set())
    assert "return" in b.observe("HideoutA:1","hideout",False,0,{"voluntary_return"})
    for tag in b.hub_events:
        b.observe("HideoutA:1","hideout",False,0,{tag})
    assert "cycle" not in b.observe("MapClear:2","combat",True,0,set()) and b.cycles==0


def test_only_proved_new_map_closes_cycle_without_repeat_credit(tmp_path):
    from play_runtime.vision_expedition import Expedition
    book = Expedition(tmp_path)
    book.private_hub = "HideoutShrine:1"
    assert not book.observe("G6_4:11", "combat", False, 0, {"complete"})
    assert not book.cleared
    assert not book.observe("G6_4:11", "combat", False, 0, set())
    assert book.observe("G6_town:1", "town", False, 0, set())["town"] > 0
    assert book.observe("HideoutShrine:1", "hideout", False, 0, set())["hideout"] > 0
    for tag in ("atlas", "selected", "inserted", "activated"):
        assert book.observe("HideoutShrine:1", "hideout", False, 0, {tag})[tag] > 0
        assert not book.observe("HideoutShrine:1", "hideout", False, 0, {tag})
    assert book.observe("MapPlaza:8", "combat", True, 0, set())["entered"] > 0
    assert not book.observe("MapPlaza:8", "combat", True, 0, {"complete"})
    assert not book.observe("MapPlaza:8", "combat", True, 0, {"not_sampled"})
    assert book.observe("MapPlaza:8", "combat", True, 0, {"complete"})["clear"] > 0
    assert not book.observe("MapPlaza:8", "combat", True, 0, {"complete"})
    assert book.observe("HideoutShrine:1", "hideout", False, 0, {"voluntary_return"})["return"] > 0
    assert book.cycles == 0
    book.save()
    book = Expedition(tmp_path)
    assert not book.observe("MapPlaza:8", "combat", True, 0, set())
    assert not book.observe("HideoutShrine:1", "hideout", False, 0, set())
    for tag in ("atlas", "selected", "inserted", "activated"):
        signals = {tag, "slot_tier_one"} if tag == "inserted" else {tag}
        book.observe("HideoutShrine:1", "hideout", False, 0, signals)
    assert book.observe("MapPlaza:12", "combat", True, 0, {"portal_entry"})["cycle"] > 0
    assert book.cycles == 1
    assert not book.observe("MapPlaza:12", "combat", True, 0, set())


def test_cycle_requires_private_hub_and_current_matching_slot_tier(tmp_path):
    from play_runtime.vision_expedition import Expedition
    for i, (source, tier) in enumerate((("HideoutOther", 2), ("HideoutOwn", 1), ("HideoutOwn", None))):
        book = Expedition(tmp_path / str(i))
        book.private_hub, book.zone, book.kind = "HideoutOwn", source, "hideout"
        book.last_clear = "MapCleared:1"
        book.cleared.add(book.last_clear)
        book.returned.add(book.last_clear)
        book.stages.update(book.hub_events)
        book.desired_tier, book.slot_tier = 2, tier
        assert "cycle" not in book.observe("MapNext:2", "combat", True, 0, {"portal_entry"})
        assert book.cycles == 0 and book.active_tier is None


def test_confirmed_empty_revokes_unactivated_insert_and_allows_lower_stock_without_repeat_credit(tmp_path):
    from play_runtime.vision_expedition import Expedition
    book = Expedition(tmp_path)
    book.zone = book.private_hub = "HideoutOwn"
    book.kind, book.desired_tier = "hideout", 3
    def visit(*signals):
        return book.observe(book.zone, "hideout", False, 0, set(signals))
    assert "inserted" in visit("atlas","selected","inserted","slot_tier_3")
    visit("atlas","selected","slot_empty")
    visit("atlas","covered_title")
    visit("atlas","selected","slot_empty")
    assert book.slot_tier == 3
    visit("atlas","selected","slot_empty")
    book = Expedition(tmp_path)
    assert book.slot_tier is None and "inserted" not in book.stages
    visit("supply_lower_tier_2")
    assert book.desired_tier == 2
    assert "inserted" not in visit("atlas","selected","inserted","slot_tier_2")
    assert book.slot_tier == 2 and "inserted" in book.stages
    visit("atlas","selected","occupied","tier_incompatible")
    assert book.slot_tier is None and "inserted" not in book.stages


def test_consumed_slot_does_not_revoke_portal_pair_or_credit_failed_map(tmp_path):
    from play_runtime.vision_expedition import Expedition
    book = Expedition(tmp_path)
    hub = book.private_hub = "HideoutOwn"
    book.unfinished = "MapFailed:1"
    book.observe(hub,"hideout",False,0,{"atlas","selected","inserted","slot_tier_1"})
    book.observe(hub,"hideout",False,0,{"activated"})
    for _ in range(2):
        book.observe(hub,"hideout",False,0,{"atlas","selected","slot_empty"})
    assert book.slot_tier == 1 and "activated" in book.stages
    rewards = book.observe("MapNext:2","combat",True,0,{"portal_entry"})
    assert book.active_tier == 1 and not {"clear","cycle","entered"}.intersection(rewards)


def test_tier_change_invalidates_old_preparation_on_disk(tmp_path):
    from play_runtime.vision_expedition import Expedition
    book = Expedition(tmp_path)
    book.zone = book.unfinished = "MapFailed:1"
    book.kind = "combat"
    book.private_hub = "HideoutOwn"
    book.desired_tier = book.slot_tier = book.active_tier = 3
    book.stages.update(book.hub_events)
    book.observe(book.private_hub,"hideout",False,1,set())
    book = Expedition(tmp_path)
    assert book.desired_tier == 2 and book.slot_tier is None
    assert book.stages.isdisjoint(("inserted","activated"))
    assert book.unfinished == "MapFailed:1" and not book.cycles


def test_resupply_state_survives_depletion_without_farming_reward_or_paying_for_failed_map(tmp_path):
    from play_runtime.vision_expedition import Expedition
    book = Expedition(tmp_path)
    hub = book.private_hub = "HideoutOwn"
    def supplied():
        return book.observe(hub,"hideout",False,0,{"supplied"})
    assert supplied()["supplied"] == 1.
    assert book.mark_depleted()
    book = Expedition(tmp_path)
    assert "supplied" not in supplied()
    book = Expedition(tmp_path)
    assert book.supplied
    book.observe("MapFailed:1","combat",True,0,set())
    assert book.mark_depleted()
    assert "supplied" not in supplied()
    assert book.unfinished == "MapFailed:1" and Expedition(tmp_path).supplied
    for _ in range(3):
        book.observe("MapFailed:1","combat",True,0,{"complete"})
    book.observe(hub,"hideout",False,0,{"voluntary_return"})
    assert supplied()["supplied"] == 1.


def test_death_respawn_full_bag_and_unknown_transition_are_not_clear(tmp_path):
    from play_runtime.vision_expedition import Expedition
    book = Expedition(tmp_path)
    assert not book.observe("MapPlaza:2", "combat", True, 0, set())
    assert book.observe("MapPlaza:2", "combat", True, 1, {"complete"})["death"] < -1
    for _ in range(50):
        assert not book.observe("MapPlaza:2", "combat", True, 0, {"full"})
    assert not book.observe("", "unknown", False, 0, {"complete"})
    assert not book.observe("HideoutShrine:1", "hideout", False, 0, set())
    assert not book.observe("MapPlaza:2", "combat", True, 0, set())
    assert not book.cycles and not book.cleared


def test_negative_hp_and_partial_recovery_cannot_farm_points():
    from play_runtime.vision_expedition import Vitality
    v = Vitality()
    assert v.observe(1.) == 0
    assert v.observe(.971) == 0
    assert v.observe(.987) == 0
    assert v.observe(1.) == 0
    assert v.observe(.5) == -1.
    assert v.observe(1.) == .5
    assert v.observe(1.) == 0
    v.observe(None)
    assert v.observe(1.) == 0


def test_world_progress_not_stationary_effects_backtrack_or_dodge():
    import cv2
    from play_runtime.vision_expedition import Exploration
    rng = np.random.default_rng(174)
    world = cv2.GaussianBlur(rng.integers(12, 155, (576, 1250, 3), dtype=np.uint8), (5, 5), 1.2)
    def shot(x):
        return world[:, x:x + 960].copy()
    tour = Exploration()
    scores = [tour.observe(shot(x), .25) for x in range(0, 225, 15)]
    assert max(scores) > 0
    scores = [tour.observe(shot(x), .25, danger=True) for x in range(210, -1, -15)]
    assert sum(scores) == 0
    assert max(tour.observe(shot(x), .25) for x in range(0, 225, 15)) <= 0
    for i in range(24):
        frame = shot(210)
        frame[200:255, 480:520] = 200 - i
        assert tour.observe(frame, .25) <= 0
    assert tour.stalled > 2


def test_progress_needs_continuous_frames_and_no_ui_jump():
    from play_runtime.vision_expedition import Exploration
    tour = Exploration()
    for x in range(12):
        assert tour.observe(np.full((576, 960, 3), x * 11, np.uint8), 1.) == 0


def test_no_score_farming_by_looping_town_and_campaign_or_opening_same_portal(tmp_path):
    from play_runtime.vision_expedition import Expedition
    book = Expedition(tmp_path)
    book.observe("G6_4:13", "combat",False,0,set())
    assert book.observe("G6_4:13","combat",False,0,{"new_portal"})["portal_visible"] > 0
    assert "town" in book.observe("G6_town:1","town",False,0,set())
    book = Expedition(tmp_path)
    assert book.observe("G6_4:13","combat",False,0,set())["wrong_destination"] < 0
    assert not book.observe("G6_4:13","combat",False,0,{"new_portal"})
    assert not book.observe("G6_town:1","town",False,0,set())
    assert "waypoint" in book.observe("G6_town:1","town",False,0,{"waypoint"})
    assert not book.observe("G6_town:1","town",False,0,{"waypoint"})
    assert "hideout" in book.observe("HideoutShrine:1","hideout",False,0,set())
    assert book.observe("MapPlaza:2","combat",True,0,set())["entered"] > 0


def test_landmark_approach_only_scores_verified_new_best_and_no_backtrack_farming():
    from play_runtime.vision_expedition import Landmark
    mark = Landmark()
    assert mark.observe(None) == 0.
    assert mark.observe((245,0)) == 0.
    assert mark.observe((210,0)) > 0.
    assert mark.observe((212,0)) == 0.
    assert mark.observe((246,0)) == 0.
    assert mark.observe((210,0)) == 0.
    assert mark.observe(None) == 0.
    assert mark.observe((185,0)) == 0.
    assert mark.observe((160,0)) > 0.
    assert mark.observe((-190,200)) == 0.
    assert mark.observe((135,0)) == 0.


def test_failed_map_does_not_erase_verified_device_steps_or_pay_for_making_a_retry(tmp_path):
    from play_runtime.vision_expedition import Expedition
    e=Expedition(tmp_path)
    hub="HideoutA:1"
    e.private_hub=hub
    e.unfinished="MapFailed:3"
    e.zone=hub
    e.kind="hideout"
    for stage in ("atlas","selected","inserted"):
        assert not e.observe(hub,"hideout",False,0,{stage})
    e=Expedition(tmp_path)
    assert "inserted" in e.stages
    assert not e.observe(hub,"hideout",False,0,{"activated"})
    assert "activated" in e.stages
    assert not e.observe("MapNew:7","combat",True,0,set())
    assert not e.stages and not e.cycles and not e.cleared


def test_premature_return_has_no_reopening_reward_and_is_not_a_completion(tmp_path):
    from play_runtime.vision_expedition import Expedition
    book=Expedition(tmp_path)
    book.observe("HideoutA:1","hideout",False,0,set())
    assert book.observe("MapD:2","combat",True,0,set())["entered"]>0
    returned=book.observe("HideoutA:1","hideout",False,0,{"voluntary_return"})
    assert returned["early_exit"]<0 and "return" not in returned
    assert not book.observe("HideoutA:1","hideout",False,0,{"atlas","selected"})
    reloaded=Expedition(tmp_path)
    assert not reloaded.observe("MapD:2","combat",True,0,set())
    assert not reloaded.observe("HideoutA:1","hideout",False,0,set())
    assert not reloaded.observe("MapE:3","combat",True,0,set())
    assert reloaded.cycles == 0 and not reloaded.cleared


def test_map_signal_recognizes_objective_not_remaining_text_or_gold():
    from play_runtime.vision_score_scene import map_complete, waystone_tier, portal_button
    assert map_complete(["지도 완료!"])
    assert map_complete(["Map Completed"])
    for text in ["지도 미완료", "지도를 완료하세요", "지도 완료 보상", "미완료", "지도 장치", "100%"]:
        assert not map_complete([text])
    assert waystone_tier(["경로석 (2등급)", "아이템 레벨: 80"]) == 2
    assert waystone_tier(["경로석 (1등급) - 장애물","몬스터 레벨: 65"]) == 1
    assert waystone_tier(["경로석 (1등급) - 불타는 땅","몬스터 레벨: 65"]) == 1
    assert not waystone_tier(["경로석 (1등급) - 장애물", "몬스터 레벨: 74"])
    assert not waystone_tier(["경로석 (1등급) - 상위 필요"])
    assert not waystone_tier(["경로석 (1등급) - 장애물","경로석 (2등급)", "몬스터 레벨: 65"])
    for text in ["경로석 (6등급) 이상", "경로석", "지도의 보상", "경로석 (0등급)"]:
        assert not waystone_tier([text])
    assert not waystone_tier(["경로석 (1등급)", "경로석 (7등급)"])
    frame = np.zeros((576, 960, 3), np.uint8)
    frame[490:570, 680:800] = [0, 180, 196]
    assert portal_button(frame) is None
def test_verified_tier_progress_survives_restarts_and_never_advances_on_death(tmp_path):
    from play_runtime.vision_expedition import Expedition
    b=Expedition(tmp_path)
    b.zone=b.private_hub="HideoutShrine:1"
    b.kind="hideout"
    assert b.desired_tier==1
    def enter(book,zone,tier):
        book.observe(book.private_hub,"hideout",False,0,{"atlas","selected","inserted","activated",f"slot_tier_{tier}"})
        book.observe(zone,"combat",True,0,{"portal_entry"})
    enter(b,"MapCliffside:1",1)
    b.observe(b.zone,"combat",True,0,{"complete"})
    assert b.desired_tier==1
    b.observe(b.zone,"combat",True,0,{"complete"})
    b.observe(b.private_hub,"hideout",False,0,{"voluntary_return"})
    b=Expedition(tmp_path)
    assert b.desired_tier==2
    enter(b,"MapCliffside:2",2)
    assert b.cycles==1
    b.observe(b.zone,"combat",True,1,set())
    assert b.desired_tier==2
    b=Expedition(tmp_path)
    b.observe(b.private_hub,"hideout",False,0,set())
    assert b.desired_tier==1 and b.cycles==1
    b.observe(b.private_hub,"hideout",False,0,{"supply_lower_tier_3"})
    assert b.desired_tier==1


def test_supplied_transition_and_reload_reset_empty_bag_atlas_stages_once_only(tmp_path):
    import json
    from play_runtime.vision_expedition import Expedition
    b = Expedition(tmp_path)
    hub = b.zone = b.private_hub = "HideoutShrine:1"
    b.kind = "hideout"
    assert b.observe(hub, "hideout", False, 0, {"atlas"}) == {"atlas": b.points["atlas"]}
    assert b.observe(hub, "hideout", False, 0, {"selected"}) == {"selected": b.points["selected"]}
    assert {"atlas", "selected"}.issubset(b.stages)

    assert b.observe(hub, "hideout", False, 0, {"supplied"}) == {"supplied": 1.}
    assert b.supplied is True
    assert b.stages.isdisjoint(("atlas", "selected"))
    assert b.paid_stages.isdisjoint(("atlas", "selected"))

    assert b.observe(hub, "hideout", False, 0, {"atlas"}) == {"atlas": b.points["atlas"]}
    assert b.observe(hub, "hideout", False, 0, {"selected"}) == {"selected": b.points["selected"]}
    b.save()

    reloaded = Expedition(tmp_path)
    assert reloaded.supplied is True
    assert {"atlas", "selected"}.issubset(reloaded.stages)
    assert reloaded.observe(hub, "hideout", False, 0, {"atlas", "selected"}) == {}

    legacy_dir = tmp_path / "legacy_json"
    legacy_dir.mkdir()
    (legacy_dir / "expedition_v1.json").write_text(json.dumps({
        "zone": hub, "kind": "hideout", "private_hub": hub, "supplied": True,
        "stages": ["hideout", "atlas", "selected"], "paid_stages": ["hideout", "supplied", "atlas", "selected"],
    }), encoding="utf8")
    leg = Expedition(legacy_dir)
    assert leg.stages.isdisjoint(("atlas", "selected"))
    assert leg.observe(hub, "hideout", False, 0, {"atlas", "selected"}) == {"atlas": leg.points["atlas"], "selected": leg.points["selected"]}
    leg.save()
    leg2 = Expedition(legacy_dir)
    assert {"atlas", "selected"}.issubset(leg2.stages)
    assert leg2.observe(hub, "hideout", False, 0, {"atlas", "selected"}) == {}


def test_replacement_cycle_resets_empty_bag_atlas_stages_and_pays_rewards_once(tmp_path):
    import json
    from play_runtime.vision_expedition import Expedition
    hub = "HideoutShrine:1"
    old_map = "MapWaywardIsle:1214314698"
    (tmp_path / "expedition_v1.json").write_text(json.dumps({
        "zone": hub, "kind": "hideout", "private_hub": hub,
        "seen": [old_map], "play_seconds": {old_map: 120.},
        "unfinished": old_map, "run_deaths": 6, "supplied": True,
        "stages": ["atlas", "selected"], "paid_stages": ["atlas", "selected", "supplied"],
        "desired_tier": 1, "slot_tier": None,
    }), encoding="utf8")

    b = Expedition(tmp_path)
    assert b._replacement() is True
    assert b.stages.isdisjoint(("atlas", "selected"))
    assert b.paid_stages.isdisjoint(("atlas", "selected"))
    assert b.observe(hub, "hideout", False, 0, {"atlas"}) == {"atlas": b.points["atlas"]}
    assert b.observe(hub, "hideout", False, 0, {"selected"}) == {"selected": b.points["selected"]}
    b.save()

    reloaded = Expedition(tmp_path)
    assert {"atlas", "selected"}.issubset(reloaded.stages)
    assert reloaded.observe(hub, "hideout", False, 0, {"atlas", "selected"}) == {}


def test_mark_depleted_keeps_reset_guard_until_new_map_entry_and_legacy_empty_replacement_persists(tmp_path):
    import json
    from play_runtime.vision_expedition import Expedition
    hub = "HideoutShrine:1"

    b = Expedition(tmp_path)
    b.zone = b.private_hub = hub
    b.kind = "hideout"
    assert b.observe(hub, "hideout", False, 0, {"supplied"}) == {"supplied": 1.}
    assert b.observe(hub, "hideout", False, 0, {"atlas", "selected"}) == {"atlas": b.points["atlas"], "selected": b.points["selected"]}
    assert b.mark_depleted() is True
    assert b.supplied is False
    assert b.observe(hub, "hideout", False, 0, {"supplied"}) == {}
    assert {"atlas", "selected"}.issubset(b.stages)
    assert b.observe(hub, "hideout", False, 0, {"atlas", "selected"}) == {}

    assert b.observe(hub, "hideout", False, 0, {"inserted", "occupied", "slot_tier_1", "activated"})
    b.observe("MapCycle:2", "combat", True, 0, {"portal_entry"})
    assert b.atlas_reset_for_supply is False
    b.observe("MapCycle:2", "combat", True, 0, {"complete"})
    b.observe("MapCycle:2", "combat", True, 0, {"complete"})
    b.observe(hub, "hideout", False, 0, {"voluntary_return"})
    b.observe(hub, "hideout", False, 0, {"atlas", "selected"})
    assert b.observe(hub, "hideout", False, 0, {"supplied"}) == {"supplied": 1.}
    assert b.stages.isdisjoint(("atlas", "selected"))

    legacy_dir = tmp_path / "legacy_empty"
    legacy_dir.mkdir()
    old_map = "MapOld:1"
    legacy_file = legacy_dir / "expedition_v1.json"
    legacy_file.write_text(json.dumps({
        "zone": hub, "kind": "hideout", "private_hub": hub,
        "seen": [old_map], "play_seconds": {old_map: 90.},
        "unfinished": old_map, "run_deaths": 2, "supplied": True,
        "stages": [], "paid_stages": ["supplied"],
    }), encoding="utf8")
    leg = Expedition(legacy_dir)
    assert leg.atlas_reset_for_supply is True
    assert json.loads(legacy_file.read_text(encoding="utf8"))["atlas_reset_for_supply"] is True
    assert leg.observe(hub, "hideout", False, 0, {"atlas", "selected"}) == {"atlas": leg.points["atlas"], "selected": leg.points["selected"]}
    leg.save()
    leg2 = Expedition(legacy_dir)
    assert leg2.atlas_reset_for_supply is True
    assert leg2.observe(hub, "hideout", False, 0, {"atlas", "selected"}) == {}
