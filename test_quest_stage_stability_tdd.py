import threading
import time
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from play_runtime import play_audit as pa
from play_runtime.poe2_quest_goal_matcher import (
    QuestGoalTracker,
    parse_quest_and_zone_from_ocr_lines,
)


# Actual 73 distinct OCR strings captured in PID 33016 (12:15:15 ~ 12:19:42)
PID_33016_73_OCR_STRINGS = [
    "지구라트 야영지",
    "바일와 유산",
    "바일의 월렁",
    "바일와 월렁",
    "바일와 일렁",
    "바일의 유산",
    "바일와 일람",
    "바일의 수산",
    "비달의 유산",
    "비일의 유산",
    "비한의 유산",
    "하일의 유산",
    "하한의 유산",
    "하달의 유산",
    "바말의 유산",
    "최한의 유산",
    ".바달의 유산",
    "월일의 유산",
    "바알와 유산",
    "하양의 유산",
    "바달의 유산",
    "바한의 유산",
    ".비달의 유산",
    "비달와 유산",
    "바한와 유산",
    "비양의 유산",
    "죄달의 유산",
    "바9의 유산",
    "`바달의 유산",
    ".바달와 유산",
    ".비알의 유산",
    "바알의 유산",
    "월말의 유산",
    "비알의 유산",
    ".…,!에44”`가%릮;끄로찾기 타디",
    "월림 유것6|",
    "비달의 일월",
    "일류; 유쯔`",
    "일류; 5어가저",
    "일월 유,것å(",
    "일류; 유것에",
    "월림 를어가서",
    "비한의 듬산",
    "비달의 월림",
    "비일의 월림",
    "월림 유聖에",
    "월림 유것에",
    "바일의§산 월림",
    "월림 유찣에",
    "일월 및에",
    "월위 유것에",
    "월림 유娿에",
    "일류; 5어가서",
    "하디가 (十가t춘여",
    "93 하디가",
    "비말의 일위",
    "비양의 슈산",
    "비9의 유산",
    "비양의 바디가",
    "비말의 일월",
    "비달의 수산",
    "일류; 를어가4까",
    "바일의 일류",
    "일월 유것å|",
    "바F의 일류;",
    "비달의 월류1",
    "일월 유것에",
    "!弓'바F의§산 일위",
    "월림 유聖이",
    "월위 및에",
    "월림 및에",
    "바일의 일월",
    "일월 유찣에",
]


def test_1_73_garbled_ocr_variants_and_empty_cause_zero_stage_or_audit_resets(tmp_path, monkeypatch):
    monkeypatch.setattr(pa, "log_event", Mock())
    log_path = tmp_path / "KakaoClient.txt"
    log_path.write_text("[SCENE] Set Source [지구라트 야영지]\n", encoding="utf8")

    samples = iter(["정글 유적 들어가기", *PID_33016_73_OCR_STRINGS, "", "   "])
    frame = np.zeros((576, 960, 3), np.uint8)

    def fake_ocr(crop):
        if crop.shape[1] >= 300:
            return []
        txt = next(samples, "")
        return [{"text": txt, "y": 110}] if txt else []

    tracker = QuestGoalTracker(log_path, ocr_fn=fake_ocr, ocr_interval_sec=0.4, enable_async_ocr=False)
    audit = pa.PlayAudit(tmp_path)
    try:
        # Initial confirmation (2 independent observations of stable step)
        s0 = tracker.step(frame, now=1.0, sync_ocr=True)
        s1 = tracker.step(frame, now=2.0, sync_ocr=True)
        initial_stage_id = s1["stageId"]
        assert initial_stage_id
        initial_changes = s1["stageChangeCount"]

        audit.progress("지구라트 야영지", s1["goalText"], 2.0, (100, 100), "MOVE", False, stage_id=initial_stage_id)

        stage_changes = 0
        dest_clear_triggers = 0
        audit_resets = 0
        prev_goal_sec = 0
        prev_stage_seq = s1["stageSeq"]

        for idx in range(len(PID_33016_73_OCR_STRINGS) + 2):
            t = 4.0 + idx * 1.0
            res = tracker.step(frame, now=t, sync_ocr=True)
            if res["stageId"] != initial_stage_id:
                stage_changes += 1
            if res["stageSeq"] != prev_stage_seq:
                dest_clear_triggers += 1
                prev_stage_seq = res["stageSeq"]
            rep = audit.progress("지구라트 야영지", res["goalText"], t, (100, 100), "MOVE", False, stage_id=res["stageId"])
            if rep["goalSeconds"] < prev_goal_sec:
                audit_resets += 1
            prev_goal_sec = rep["goalSeconds"]

        assert s1["stageChangeCount"] == initial_changes
        assert stage_changes == 0
        assert dest_clear_triggers == 0
        assert audit_resets == 0
        assert prev_goal_sec >= len(PID_33016_73_OCR_STRINGS)
    finally:
        tracker.close()


def test_2_same_ocr_observation_id_never_increments_independent_count(tmp_path):
    log_path = tmp_path / "KakaoClient.txt"
    log_path.write_text("[SCENE] Set Source [정글 유적]\n", encoding="utf8")
    frame = np.zeros((576, 960, 3), np.uint8)
    ocr_mock = Mock(side_effect=lambda crop: [{"text": "독액 지하실 찾기", "y": 110}] if crop.shape[1] < 300 else [])
    tracker = QuestGoalTracker(log_path, ocr_fn=ocr_mock, ocr_interval_sec=0.4, enable_async_ocr=False)
    try:
        r1 = tracker.step(frame, now=1.0, sync_ocr=True, obs_id="obs_same_1")
        obs_after_first = r1["independentObsCount"]
        assert obs_after_first == 1
        for k in range(5):
            rk = tracker.step(frame, now=5.0 + k * 2.0, sync_ocr=True, obs_id="obs_same_1")
            assert rk["independentObsCount"] == obs_after_first
    finally:
        tracker.close()


def test_3_two_consecutive_short_garbled_misreads_never_confirm_new_stage(tmp_path):
    log_path = tmp_path / "KakaoClient.txt"
    log_path.write_text("[SCENE] Set Source [지구라트 야영지]\n", encoding="utf8")
    frame = np.zeros((576, 960, 3), np.uint8)
    seq = iter(["정글 유적 들어가기", "정글 유적 들어가기", "월림 및에", "월림 및에", "93 하디가", "93 하디가"])
    tracker = QuestGoalTracker(
        log_path,
        ocr_fn=lambda crop: [{"text": next(seq, ""), "y": 110}] if crop.shape[1] < 300 else [],
        ocr_interval_sec=0.4,
        enable_async_ocr=False,
    )
    try:
        tracker.step(frame, now=1.0, sync_ocr=True)
        confirmed = tracker.step(frame, now=2.0, sync_ocr=True)
        confirmed_id = confirmed["stageId"]
        confirmed_seq = confirmed["stageSeq"]

        for idx in range(4):
            cur = tracker.step(frame, now=4.0 + idx * 2.0, sync_ocr=True)
            assert cur["stageId"] == confirmed_id
            assert cur["stageSeq"] == confirmed_seq
    finally:
        tracker.close()


def test_4_genuine_stage_transition_kill_to_deliver_confirms_once_without_merging(tmp_path):
    log_path = tmp_path / "KakaoClient.txt"
    log_path.write_text("[SCENE] Set Source [독액 지하실]\n", encoding="utf8")
    frame = np.zeros((576, 960, 3), np.uint8)
    # Stage A (collect/kill) -> Stage B (deliver) with similar-looking prefix words;
    # MUST NOT merge kill/collect into deliver, and MUST switch stageId exactly ONCE after 2 obs.
    lines_seq = iter([
        "시체 약병 회수하기",
        "시체 약병 회수하기",
        "서비에게 시체 약병 반납하기",
        "서비에게 시체 약병 반납하기",
        "서비에게 시체 약병 반납하기",
    ])
    tracker = QuestGoalTracker(
        log_path,
        ocr_fn=lambda crop: [{"text": next(lines_seq, "서비에게 시체 약병 반납하기"), "y": 110}] if crop.shape[1] < 300 else [],
        ocr_interval_sec=0.4,
        enable_async_ocr=False,
    )
    try:
        tracker.step(frame, now=1.0, sync_ocr=True)
        st_collect = tracker.step(frame, now=2.0, sync_ocr=True)
        id_collect = st_collect["stageId"]
        assert st_collect["actionKind"] in ("collect", "find")

        # 1st observation of deliver stage -> pending only, not yet switched
        st_pending = tracker.step(frame, now=4.0, sync_ocr=True)
        assert st_pending["stageId"] == id_collect

        # 2nd independent observation of deliver stage -> switches ONCE cleanly
        st_deliver = tracker.step(frame, now=6.0, sync_ocr=True)
        assert st_deliver["stageId"] != id_collect
        assert st_deliver["actionKind"] == "deliver"
        assert st_deliver["stageChangeCount"] == st_collect["stageChangeCount"] + 1
        assert "서비" in st_deliver["goalText"] or "반납" in st_deliver["goalText"] or "독액" in st_deliver["goalText"]

        # Subsequent frame in deliver stage stays stable (0 extra changes)
        st_steady = tracker.step(frame, now=8.0, sync_ocr=True)
        assert st_steady["stageId"] == st_deliver["stageId"]
        assert st_steady["stageChangeCount"] == st_deliver["stageChangeCount"]
    finally:
        tracker.close()


def test_5_stale_async_ocr_dropped_by_epoch_and_same_zone_new_seed_refreshes(tmp_path):
    log_path = tmp_path / "KakaoClient.txt"
    log_path.write_text(
        "[DEBUG Client 1] Generating level 35 area \"G3_2\" with seed 101\n"
        "[SCENE] Set Source [정글 유적]\n",
        encoding="utf8",
    )
    frame = np.zeros((576, 960, 3), np.uint8)
    started = threading.Event()
    release = threading.Event()

    def slow_ocr(crop):
        if crop.shape[1] >= 300:
            return []
        started.set()
        release.wait(timeout=2.0)
        return [{"text": "옛 지역 목표 찾기", "y": 110}]

    tracker = QuestGoalTracker(log_path, ocr_fn=slow_ocr, ocr_interval_sec=0.4, enable_async_ocr=True)
    try:
        tracker.step(frame, now=1.0, sync_ocr=False)
        assert started.wait(timeout=1.5)
        old_epoch = tracker._epoch

        # Zone changes BEFORE old async OCR finishes
        log_path.write_text(
            "[DEBUG Client 1] Generating level 36 area \"G3_3\" with seed 555\n"
            "[SCENE] Set Source [독액 지하실]\n",
            encoding="utf8",
        )
        switched = tracker.step(None, now=1.2)
        assert switched["zoneChanged"] and switched["currentZone"] == "독액 지하실"
        assert tracker._epoch > old_epoch

        # Release stale async OCR -> MUST be discarded by epoch check!
        release.set()
        if tracker._worker is not None:
            tracker._worker.join(timeout=1.5)
        after = tracker.step(None, now=1.5)
        assert after["currentZone"] == "독액 지하실"
        assert "옛 지역" not in after["questObjective"]
        assert "옛 지역" not in after["goalText"]

        # Same-zone new instance seed refresh
        prev_epoch = tracker._epoch
        prev_seed = after["instanceSeed"]
        assert prev_seed == "555"
        log_path.write_text(
            "[DEBUG Client 1] Generating level 36 area \"G3_3\" with seed 777\n"
            "[SCENE] Set Source [독액 지하실]\n",
            encoding="utf8",
        )
        re_seeded = tracker.step(None, now=2.0)
        assert re_seeded["instanceSeed"] == "777"
        assert re_seeded["instanceChanged"] is True
        assert tracker._epoch > prev_epoch
    finally:
        release.set()
        tracker.close()


def test_6_farming_mode_preserves_story_stage_and_audit_keeps_movement_combat_semantics(tmp_path, monkeypatch):
    monkeypatch.setattr(pa, "log_event", Mock())
    log_path = tmp_path / "KakaoClient.txt"
    log_path.write_text("[SCENE] Set Source [침수된 도시]\n", encoding="utf8")
    frame = np.zeros((576, 960, 3), np.uint8)
    ocr_texts = iter(["아자크 습지대 찾기", "아자크 습지대 찾기", "골드 5,000 / 12,000", "골드 마련하기"])
    tracker = QuestGoalTracker(
        log_path,
        ocr_fn=lambda crop: [{"text": next(ocr_texts, "골드 6,000 / 12,000"), "y": 110}] if crop.shape[1] < 300 else [],
        ocr_interval_sec=0.4,
        enable_async_ocr=False,
    )
    audit = pa.PlayAudit(tmp_path)
    try:
        tracker.step(frame, now=1.0, sync_ocr=True)
        story = tracker.step(frame, now=2.0, sync_ocr=True)
        story_stage_id = story["stageId"]
        story_changes = story["stageChangeCount"]

        # Enter farming mode: story stage preserved; farming text doesn't corrupt quest stage
        tracker.set_farming_mode(True, label="골드 마련 · 미탐험 통로")
        f1 = tracker.step(frame, now=4.0, sync_ocr=True)
        f2 = tracker.step(frame, now=6.0, sync_ocr=True)
        assert f2["goalText"] == "골드 마련 · 미탐험 통로"
        assert f2["storyStageId"] == story_stage_id
        assert f2["stageChangeCount"] == story_changes

        # Exit farming mode -> restores original confirmed story stage with 0 inflation
        tracker.set_farming_mode(False)
        restored = tracker.step(None, now=7.0)
        assert restored["stageId"] == story_stage_id
        assert restored["stageChangeCount"] == story_changes

        # Audit preserves coordinate movement, COMBAT, and rest pause semantics while ignoring OCR jitter on same stageId
        r1 = audit.progress("침수된 도시", "아자크 습지대", 10.0, (100, 100), "MOVE", False, stage_id=story_stage_id)
        r2 = audit.progress("침수된 도시", "아작그 습지대 찾기", 40.0, (100, 100), "MOVE", False, stage_id=story_stage_id)
        assert r2["goalSeconds"] == 30 and r2["sameAreaSeconds"] == 30
        # Moving >38px resets sameAreaSeconds while preserving goalSeconds
        r3 = audit.progress("침수된 도시", "아자크 습지대", 41.0, (160, 100), "MOVE", False, stage_id=story_stage_id)
        assert r3["goalSeconds"] == 31 and r3["sameAreaSeconds"] == 0
        # COMBAT holds stall timer
        r4 = audit.progress("침수된 도시", "아자크 습지대", 90.0, (160, 100), "COMBAT", False, stage_id=story_stage_id)
        assert r4["reason"] == "combat" and r4["sameAreaSeconds"] == 0
        # Rest/UI pause holds stall timer
        r5 = audit.progress("침수된 도시", "아자크 습지대", 95.0, (160, 100), "UI_OPEN_SAFE_PAUSE", False, stage_id=story_stage_id)
        assert r5["reason"] == "paused" and r5["sameAreaSeconds"] == 0
    finally:
        tracker.close()


def test_7_live_jungle_ruins_long_prefix_ocr_variants_canonicalize_to_single_stage(tmp_path, monkeypatch):
    monkeypatch.setattr(pa, "log_event", Mock())
    log_path = tmp_path / "KakaoClient.txt"
    log_path.write_text("[SCENE] Set Source [밀림 유적]\n", encoding="utf8")
    frame = np.zeros((576, 960, 3), np.uint8)
    live_variants = [
        "• 밀림 유적 너머 탐험하여 마틀란 수로 찾기",
        "• 밀림 유적 너머 탐험하여 마틀란 수로 찾기",
        "유적 너하 탕험하이 다s란 수로 찾기",
        "유적 너하 탕험하이 다s란 수로 찾기",
        "황렁 유적 너여 탕험해이 다젤란 수로 찾기",
        "황렁 유적 너여 탕험해이 다젤란 수로 찾기",
        "홀b 유적 너수 탕험해여 다를란 수로 찾기",
        "홀b 유적 너수 탕험해여 다를란 수로 찾기",
        "물렁 유책 탕험하이 다젤란 수로 찾기",
        "물렁 유책 탕험하이 다젤란 수로 찾기",
        "유적 탕험해여 다란 수로 찾기",
        "유적 탕험해여 다란 수로 찾기",
        "홀렁 유 탕험하이 다를란 수로 찾기",
        "홀렁 유 탕험하이 다를란 수로 찾기",
        "너이 탕험하여 다를란 수로 찾기",
        "너이 탕험하여 다를란 수로 찾기",
        "유테 탕영해이 다를란 수로 찾기",
        "유테 탕영해이 다를란 수로 찾기",
    ]
    seq = iter(live_variants)
    tracker = QuestGoalTracker(
        log_path,
        ocr_fn=lambda crop: [{"text": next(seq, ""), "y": 110}] if crop.shape[1] < 300 else [],
        ocr_interval_sec=0.4,
        enable_async_ocr=False,
    )
    try:
        tracker.step(frame, now=1.0, sync_ocr=True)
        base = tracker.step(frame, now=2.0, sync_ocr=True)
        base_id = base["stageId"]
        base_seq = base["stageSeq"]
        base_changes = base["stageChangeCount"]

        for idx in range(len(live_variants) - 2):
            cur = tracker.step(frame, now=3.0 + idx, sync_ocr=True)
            assert cur["stageId"] == base_id
            assert cur["stageSeq"] == base_seq
            assert cur["stageChangeCount"] == base_changes
    finally:
        tracker.close()

