"""체력바 없는 몬스터 생애주기 탐지·추적 및 사망 후 허공 공격/해제 8대 시나리오 회귀 테스트."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np

from play_runtime import combat_flight_recorder as cfr
from play_runtime import play_audit
from play_runtime import poe2_local_reflex_bot as bot
from play_runtime import poe2_monster_debug_overlay as dbg_overlay
from play_runtime import poe2_monster_detector as md
from play_runtime.tab_atlas import TabAtlas


def _make_world(w: int = 1280, h: int = 800, seed: int = 313) -> np.ndarray:
    rng = np.random.default_rng(seed)
    canvas = rng.integers(28, 72, size=(h, w, 3), dtype=np.uint8)
    canvas = cv2.GaussianBlur(canvas, (5, 5), 0)
    for y in range(24, h - 24, 36):
        for x in range(24, w - 24, 42):
            c = int(rng.integers(48, 96))
            cv2.rectangle(canvas, (x, y), (x + 22, y + 18), (c - 4, c, c + 6), 1)
            cv2.circle(canvas, (x + 11, y + 9), 3, (c + 14, c + 12, c + 10), -1)
    return canvas


def _draw_mob(img: np.ndarray, cx: float, cy: float, with_hp_bar: bool = False) -> None:
    ix, iy = int(round(cx)), int(round(cy))
    cv2.ellipse(img, (ix, iy), (18, 25), 0, 0, 360, (24, 30, 38), -1, lineType=cv2.LINE_AA)
    cv2.ellipse(img, (ix, iy - 3), (13, 16), 0, 0, 360, (98, 114, 132), -1, lineType=cv2.LINE_AA)
    cv2.circle(img, (ix - 4, iy - 8), 4, (152, 160, 172), -1, lineType=cv2.LINE_AA)
    cv2.circle(img, (ix + 5, iy + 5), 4, (136, 144, 156), -1, lineType=cv2.LINE_AA)
    if with_hp_bar:
        bx0, by0 = ix - 15, iy - 42
        cv2.rectangle(img, (bx0 - 1, by0 - 1), (bx0 + 31, by0 + 4), (16, 16, 20), -1)
        cv2.rectangle(img, (bx0, by0), (bx0 + 30, by0 + 3), (24, 28, 210), -1)


def _draw_ice_fx(img: np.ndarray, cx: int, cy: int) -> None:
    cv2.circle(img, (cx, cy), 22, (235, 195, 120), -1, lineType=cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 12, (255, 250, 240), -1, lineType=cv2.LINE_AA)


def _draw_loot_label(img: np.ndarray, x: int, y: int, text: str = "6 골드") -> None:
    cv2.rectangle(img, (x, y), (x + 84, y + 20), (14, 16, 20), -1)
    cv2.rectangle(img, (x, y), (x + 84, y + 20), (96, 110, 130), 1)
    cv2.putText(img, "6 GOLD", (x + 8, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 200, 140), 1)


def test_1_pre_hp_monster_survives_single_miss_and_promotes_same_track_id() -> None:
    """① 체력바 전 적 등장·카메라 보정·1프레임 누락 유예·HP바 출현 시 동일 trackId 승격."""
    world = _make_world(1280, 800, seed=11)
    mf = md.MultiFrameMotionDetector()
    tr = bot.MonsterTracker(confirm_hits=3, max_miss_frames=3)

    # 1) 카메라 이동 중 체력바 없는 저속 적 관측
    diag: dict = {}
    mob_world_x, mob_world_y = 390.0, 310.0
    prev = None
    tracks = []
    tid = None
    for t in range(5):
        cx0 = 100 + t * 14
        cy0 = 80 + t * 6
        canvas = world.copy()
        _draw_mob(canvas, mob_world_x + t * 7.5, mob_world_y + t * 2.5, with_hp_bar=False)
        frame = canvas[cy0:cy0 + 576, cx0:cx0 + 960].copy()
        if prev is not None:
            dx, dy, sh = bot.estimate_background_shift_vec(prev, frame)
            _, mb = bot.detect_moving_monsters_with_boxes_bgr(
                prev, frame, bg_shift=sh, multi_detector=mf, hint_shift=(dx, dy), diagnostics=diag,
            )
            assert diag.get("alignOk") is True, diag
            # t == 2에서 의도적 1프레임 검출 누락 주입 (미확정 후보 유예 검증)
            det_input = [] if t == 2 else mb
            tracks = tr.update(det_input, bg_dx=dx, bg_dy=dy, img_w=960, img_h=576, now=10.0 + t * 0.25)
            if t == 2:
                assert any(d["state"] in ("DISCOVERED", "CANDIDATE") and not d["attackAllowed"] for d in tr.debug_tracks)
        else:
            mf.update_and_detect(frame, primary_boxes=[])
        prev = frame

    assert len(tracks) == 1
    assert tracks[0]["kind"] == "motion"
    assert tracks[0]["state"] == "ALIVE_CONFIRMED"
    assert tracks[0]["attackAllowed"] is True
    tid = tracks[0]["trackId"]

    # 2) 동일 개체에 체력바가 생기면 동일 trackId로 승격되고 sourceLabel == "promoted" 유지
    cx0, cy0 = 100 + 5 * 14, 80 + 5 * 6
    canvas = world.copy()
    _draw_mob(canvas, mob_world_x + 5 * 7.5, mob_world_y + 5 * 2.5, with_hp_bar=True)
    frame_hp = canvas[cy0:cy0 + 576, cx0:cx0 + 960].copy()
    dx, dy, _ = bot.estimate_background_shift_vec(prev, frame_hp)
    _, hp_boxes = bot.detect_monsters_with_boxes_bgr(frame_hp)
    assert len(hp_boxes) >= 1
    promoted_tracks = tr.update(hp_boxes, bg_dx=dx, bg_dy=dy, img_w=960, img_h=576, now=11.5)
    assert len(promoted_tracks) >= 1
    matched = [b for b in promoted_tracks if b["trackId"] == tid]
    assert matched, f"기대 trackId={tid}, 실제={[b['trackId'] for b in promoted_tracks]}"
    assert matched[0]["kind"] == "hp_bar"
    assert matched[0]["promoted"] is True
    assert matched[0]["sourceLabel"] == "promoted"


def test_2_empty_corpse_ice_fx_and_loot_label_yield_zero_attacks(tmp_path: Path) -> None:
    """② 빈 화면·정지 사체(템플릿 고상관)·자기 얼음 이펙트·드랍 이름표 팝업만 존재 시 신규 공격 승인 0회."""
    world = _make_world(1280, 800, seed=22)
    audit = play_audit.PlayAudit(tmp_path)
    volley = bot.IceVolley()

    # 1) 빈 화면
    f0 = world[100:676, 120:1080].copy()
    f1 = world[104:680, 132:1092].copy()
    mf = md.MultiFrameMotionDetector()
    dx, dy, sh = bot.estimate_background_shift_vec(f0, f1)
    _, mb_empty = bot.detect_moving_monsters_with_boxes_bgr(f0, f1, bg_shift=sh, multi_detector=mf, hint_shift=(dx, dy))
    assert mb_empty == []

    # 2) 정지한 사체(이전/현재 프레임에서 동일 위치에 정지, 템플릿 상관 ~1.0) -> _current_target_present False
    corpse_canvas = world.copy()
    _draw_mob(corpse_canvas, 500, 340, with_hp_bar=False)
    c0 = corpse_canvas[100:676, 120:1080].copy()
    c1 = corpse_canvas[102:678, 128:1088].copy()  # 카메라 (dx=-8, dy=-2) 이동, 사체는 월드 정지
    zones = SimpleNamespace(
        forbidden=np.zeros((576, 960), np.uint8),
        waypoint_mask=np.zeros((576, 960), np.uint8),
        waypoints=[],
    )
    corpse_box = {"x": 356, "y": 212, "w": 48, "h": 56, "kind": "motion", "aimX": 380, "aimY": 240, "trackId": 91}
    assert bot._current_target_present(c0, c1, cv2.cvtColor(c1, cv2.COLOR_BGR2HSV), zones, corpse_box, (380, 240)) is False

    # 3) 자기 얼음 이펙트 + 드랍 라벨 팝업만 존재 -> motion 공격 후보 0건
    fx0 = f0.copy()
    fx1 = f0.copy()
    _draw_ice_fx(fx1, 360, 240)
    _draw_loot_label(fx1, 430, 300)
    vision = bot.ReflexVision()
    try:
        goal = {"currentZone": "밀림 유적", "zoneChanged": False}
        vision.analyze(fx0, cv2.cvtColor(fx0, cv2.COLOR_BGR2HSV), goal, 1.0, False, True, True)
        a_fx = vision.analyze(fx1, cv2.cvtColor(fx1, cv2.COLOR_BGR2HSV), goal, 1.2, False, True, True)
        approved = [b for b in a_fx.boxes if bot._is_attack_eligible(b, volley, audit, 1.2)[0]]
        assert approved == []
    finally:
        vision.close()


def test_3_last_enemy_death_blocks_new_shots_and_releases_worker(monkeypatch, tmp_path: Path) -> None:
    """③ 마지막 적 사망 시 마지막 생존 근거 소실 프레임부터 신규 공격·ice_keep 차단 및 워커 해제 확인."""
    tr = bot.MonsterTracker(confirm_hits=3, max_miss_frames=2)
    audit = play_audit.PlayAudit(tmp_path)
    hp_det = [{"x": 400, "y": 220, "w": 48, "h": 72, "kind": "hp_bar", "aimX": 424, "aimY": 260, "barPixels": 8}]
    t_alive = tr.update(hp_det, img_w=960, img_h=576, now=10.0)
    assert len(t_alive) == 1 and t_alive[0]["attackAllowed"] is True

    # 마지막 적 HP바 소실 (사망 추정 DYING_SUSPECT)
    t_lost = tr.update([], img_w=960, img_h=576, now=10.2)
    assert t_lost == [] or all(not b["attackAllowed"] for b in t_lost)
    assert any(d["state"] == "DYING_SUSPECT" and not d["attackAllowed"] for d in tr.debug_tracks)

    # IceVolley 즉시 차단 및 워커 해제 확인
    calls = []
    monkeypatch.setattr(bot, "call_worker", lambda act, params=None, **kw: (calls.append(act), {"ok": True, "iceHeld": False, "iceEpoch": 4})[1])
    monkeypatch.setattr(bot, "log_event", Mock())
    volley = bot.IceVolley()
    volley.start(t_alive[0], (424, 260), 10.0, epoch=3, cmd_seq=1)
    assert volley.update(np.zeros((576, 960, 3), np.uint8), None, 10.2) is False
    volley.release("no_alive_evidence")
    assert "ice_release" in calls
    assert volley.active is False
    assert volley.rmb_state == "OFF"
    assert volley.worker_confirmed is True


def test_4_target_a_failure_preserves_neighbor_b_and_multiframe_history() -> None:
    """④ 적 A 사격 2회 실패 시 B 트랙과 다중 프레임 이력이 지워지지 않고 B로 정상 전환."""
    tr = bot.MonsterTracker(confirm_hits=3, max_miss_frames=3)
    mf = md.MultiFrameMotionDetector()
    world = _make_world(1280, 800, seed=44)
    mf.update_and_detect(world[100:676, 120:1080], primary_boxes=[])
    mf.update_and_detect(world[104:680, 126:1086], primary_boxes=[])
    assert mf.history_len == 2

    det_a = {"x": 300, "y": 200, "w": 44, "h": 54, "kind": "motion", "aimX": 322, "aimY": 227, "flowMag": 2.4}
    det_b = {"x": 620, "y": 240, "w": 44, "h": 54, "kind": "motion", "aimX": 642, "aimY": 267, "flowMag": 2.6}
    for i in range(3):
        out = tr.update([det_a, det_b], img_w=960, img_h=576, now=20.0 + i * 0.2)
    assert len(out) == 2
    id_a = out[0]["trackId"]
    id_b = out[1]["trackId"]

    # A에 2회 사격 실패 -> A만 LOST/억제, B와 다중프레임 이력은 그대로 유지
    assert tr.record_motion_shot(id_a, 20.6, max_shots_without_hp=2, cooldown_sec=2.5) is False
    assert tr.record_motion_shot(id_a, 20.8, max_shots_without_hp=2, cooldown_sec=2.5) is True
    out_after = tr.update([det_a, det_b], img_w=960, img_h=576, now=21.0)
    assert [b["trackId"] for b in out_after] == [id_b]
    assert mf.history_len == 2


def test_5_freeze_occlusion_and_offscreen_never_count_as_kill(tmp_path: Path) -> None:
    """⑤ 동결·이펙트 가림·정렬실패·화면 밖 이탈 시 잘못된 kill_confirmed 0건, 재관측 시 복구."""
    audit = play_audit.PlayAudit(tmp_path)
    frame = np.zeros((576, 960, 3), dtype=np.uint8)
    box_edge = {"x": 20, "y": 200, "w": 44, "h": 60, "kind": "hp_bar", "aimX": 42, "aimY": 230, "trackId": 501, "barPixels": 6}
    audit.shot(frame, box_edge, "RMB", 100.0)
    # 이펙트 가림 + 화면 가장자리(이탈)에서 소실 -> kill_confirmed == 0
    fx = [{"x": 15, "y": 195, "w": 60, "h": 70}]
    for i in range(1, 10):
        audit.observe(frame, [], 100.0 + i * 0.25, (0.0, 0.0), effects=fx)
    assert audit.counts["kill_confirmed"] == 0

    # 정렬 실패 프레임(observation_valid=False) 시 확정 적 B가 삭제되지 않고 OCCLUDED로 보존 후 재관측 복구
    tr = bot.MonsterTracker(confirm_hits=3, max_miss_frames=2)
    det = [{"x": 450, "y": 220, "w": 48, "h": 68, "kind": "hp_bar", "aimX": 474, "aimY": 254, "barPixels": 22}]
    tr.update(det, img_w=960, img_h=576, now=1.0)
    tid = tr._tracks[0]["id"]
    for j in range(4):  # max_miss_frames(2) 초과해도 align_bad 프레임 동안은 보존
        tr.update([], img_w=960, img_h=576, now=1.2 + j * 0.1, observation_valid=False)
    assert any(t["id"] == tid and t["state"] == "OCCLUDED" for t in tr._tracks)
    restored = tr.update(det, img_w=960, img_h=576, now=1.8, observation_valid=True)
    assert len(restored) == 1 and restored[0]["trackId"] == tid and restored[0]["attackAllowed"] is True


def test_6_release_failure_blocks_new_attacks_and_reconciles_worker(monkeypatch, tmp_path: Path) -> None:
    """⑥ 해제 응답 손실 시 WAIT_REL 상태 유지·신규 공격 차단·상태 재조회로 해제 확인."""
    monkeypatch.setattr(bot, "log_event", Mock())
    audit = play_audit.PlayAudit(tmp_path)
    volley = bot.IceVolley()
    box = {"trackId": 77, "kind": "hp_bar", "aimX": 500, "aimY": 260, "state": "ALIVE_CONFIRMED", "attackAllowed": True, "misses": 0}
    volley.start(box, (500, 260), 50.0, epoch=5, cmd_seq=10)

    # 1차 release 응답 손실(HTTP_ERROR) -> WAIT_REL 진입 & 신규 공격 전면 차단
    monkeypatch.setattr(bot, "call_worker", lambda act, params=None, **kw: {"ok": False, "error": "HTTP_ERROR"})
    volley.release("no_alive_evidence")
    assert volley.rmb_state == "WAIT_REL"
    assert volley.worker_confirmed is False
    ok, reason = bot._is_attack_eligible(box, volley, audit, 50.2)
    assert ok is False and reason == "worker_release_wait"

    # 워커 상태 재조회(status -> iceHeld=False)로 해제 확정 -> WAIT_REL 해제
    volley.reconcile_worker_status({"ok": True, "iceHeld": False, "iceEpoch": 6})
    assert volley.rmb_state == "OFF"
    assert volley.worker_confirmed is True
    ok2, _ = bot._is_attack_eligible(box, volley, audit, 50.4)
    assert ok2 is True


def test_7_post_combat_preserves_tab_atlas_destination() -> None:
    """⑦ 전투 종료 후 기존 TabAtlas 목적지가 초기화되지 않고 그대로 유지."""
    atlas = TabAtlas()
    atlas.set_destination((312, 188), 10.0, "frontier")
    dest_before = atlas.goal
    dest_id_before = atlas.destination_id
    vision = SimpleNamespace(atlas=atlas)

    # 전투 진입 후 -> 마지막 적 소실(MOVE 복귀) 시 sync_atlas_pending_state가 goal을 지우면 안 됨
    bot.sync_atlas_pending_state(vision, "COMBAT", [{"trackId": 1}], None, 11.0, 0.0)
    bot.sync_atlas_pending_state(vision, "MOVE", [], None, 11.5, 0.0)
    assert atlas.goal == dest_before
    assert atlas.destination_id == dest_id_before


def test_8_flight_recorder_writes_matched_raw_and_dbg_pairs_and_overlay_visual(tmp_path: Path) -> None:
    """⑧ CombatFlightRecorder 동일 frame_id _raw/_dbg 비동기 저장 + 6단계 오버레이 상태 스타일/배지 검증."""
    rec_dir = tmp_path / "flight_recorder"
    rec = cfr.CombatFlightRecorder(rec_dir, buffer_size=8, post_frames=0, min_trigger_gap_sec=0.0)
    try:
        frame = np.zeros((240, 400, 3), dtype=np.uint8)
        fid = rec.record_frame(
            frame,
            meta={
                "mode": "COMBAT",
                "boxes": [{"x": 80, "y": 70, "w": 40, "h": 50, "kind": "hp_bar", "trackId": 9, "attackAllowed": True}],
                "candidates": [{"x": 160, "y": 80, "w": 30, "h": 40, "kind": "motion", "trackId": 10, "hits": 1}],
                "lostTargets": [{"x": 240, "y": 90, "w": 35, "h": 45, "trackId": 11, "misses": 1, "holdReason": "DYING"}],
                "allowedTargetId": 9,
                "aim": (100, 95),
                "worker": {"iceHeld": False, "releasePending": False},
            },
            frame_id=42,
            frame_ts=123.4,
        )
        assert fid == 42
        rec.attach_command(42, action="RMB", cmd_seq=7, target_id=9, issued_ts=123.41, reply_ts=123.42, result="accepted")
        inc = rec.trigger("attack_approved", immediate=True)
        assert inc is not None
        rec.flush(timeout=3.0)
    finally:
        rec.close(timeout=3.0)

    inc_dirs = list(rec_dir.iterdir())
    assert len(inc_dirs) == 1
    assert (inc_dirs[0] / "000042_raw.jpg").is_file()
    assert (inc_dirs[0] / "000042_dbg.jpg").is_file()
    jsonl = (inc_dirs[0] / "frames.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(jsonl) == 1 and json.loads(jsonl[0])["frame_id"] == 42

    # 6단계 디버그 오버레이 시각 스타일·카운트 검증
    cand_vis = dbg_overlay._resolve_box_visual({"trackId": 1, "kind": "motion", "state": "CANDIDATE", "confidence": 0.45})
    engaged_vis = dbg_overlay._resolve_box_visual({"trackId": 2, "kind": "hp_bar", "state": "ENGAGED", "promoted": True, "confidence": 0.92, "isTarget": True})
    dying_vis = dbg_overlay._resolve_box_visual({"trackId": 3, "kind": "hp_bar", "state": "DYING_SUSPECT", "confidence": 0.20})
    assert cand_vis["attackAllowed"] is False and "CAND" in cand_vis["label"]
    assert engaged_vis["attackAllowed"] is True and "promoted" in engaged_vis["label"] and engaged_vis["engaged"] is True
    assert dying_vis["attackAllowed"] is False and dying_vis["inactive"] is True
    counts = dbg_overlay.build_legend_counts({
        "boxes": [
            {"kind": "hp_bar", "state": "ALIVE_CONFIRMED"},
            {"kind": "motion", "state": "LOST"},
        ]
    })
    assert counts["hp_bar"] == 1 and counts["motion"] == 0


def test_9_worker_idle_releases_never_block_first_ice_start(tmp_path: Path) -> None:
    """⑨ 평상시 ReleaseIce 12회 후에도 IceReleaseSeq 폭주 없으며 IceVolley 시퀀스 동기화로 ice_start 거절 0회."""
    import re
    import subprocess

    ps_src = Path("play_runtime/game_worker.ps1").read_text(encoding="utf-8")
    m = re.search(r"(?s)\$csCode\s*=\s*@'\r?\n(.*?)\r?\n'@", ps_src)
    assert m is not None
    ps_file = tmp_path / "check_worker_seq.ps1"
    ps_file.write_text(
        f"$code = @'\n{m.group(1)}\n'@\n"
        "Add-Type -TypeDefinition $code -ReferencedAssemblies System.Drawing, System.Windows.Forms\n"
        "for ($i = 0; $i -lt 12; $i++) { [AgComputerUseNative]::ReleaseIce() }\n"
        "Write-Output ([AgComputerUseNative]::IceReleaseSeq)\n"
        "$null = [AgComputerUseNative]::ReleaseIceWithSeq(5)\n"
        "Write-Output ([AgComputerUseNative]::IceReleaseSeq)\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_file)],
        capture_output=True, text=True, check=True,
    )
    out_lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
    assert out_lines[-2] == "0", f"유휴 ReleaseIce 12회 후 IceReleaseSeq는 0이어야 함: {out_lines}"
    assert out_lines[-1] == "5", f"명시적 seq=5 이후 IceReleaseSeq는 5여야 함: {out_lines}"

    volley = bot.IceVolley()
    volley.reconcile_worker_status({"ok": True, "iceHeld": False, "releaseSeq": 12, "iceEpoch": 2})
    first_seq = volley.next_cmd_seq()
    assert first_seq > 12
    assert volley.cmd_seq == first_seq and volley.release_seq == first_seq


def test_10_reacquire_motion_rejects_static_corpse_patch() -> None:
    """⑩ reacquire_motion 순수 템플릿 분기가 정지 사체 패치(상관도 ~1.0)에 None을 반환해 재발사 차단."""
    world = _make_world(1280, 800, seed=55)
    _draw_mob(world, 500, 340, with_hp_bar=False)
    f0 = world[100:676, 120:1080].copy()
    # 카메라만 (8, -2) 이동, 월드 사체는 완전 정지
    f1 = world[102:678, 128:1088].copy()
    zones = SimpleNamespace(
        forbidden=np.zeros((576, 960), np.uint8),
        waypoint_mask=np.zeros((576, 960), np.uint8),
        waypoints=[],
    )
    corpse_box = {"x": 356, "y": 212, "w": 48, "h": 56, "kind": "motion", "aimX": 380, "aimY": 240, "trackId": 88}
    assert bot.reacquire_motion(f0, f1, cv2.cvtColor(f1, cv2.COLOR_BGR2HSV), zones, corpse_box, (-8.0, -2.0)) is None

    # 살아 실제로 이동한 적은 정상 재포착
    w_alive = _make_world(1280, 800, seed=55)
    _draw_mob(w_alive, 514, 336, with_hp_bar=False)
    f1_alive = w_alive[102:678, 128:1088].copy()
    res = bot.reacquire_motion(f0, f1_alive, cv2.cvtColor(f1_alive, cv2.COLOR_BGR2HSV), zones, corpse_box, (-8.0, -2.0))
    assert res is not None and res["kind"] == "motion"


def test_11_dying_hp_bar_spot_suppresses_new_motion_track_until_real_hp_bar() -> None:
    """⑪ hp_bar 소실(DYING_SUSPECT) 자리의 죽는 애니메이션 motion은 새 트랙 생성 차단, 실제 hp_bar만 즉시 복원."""
    tr = bot.MonsterTracker(confirm_hits=3, max_miss_frames=2)
    hp_det = [{"x": 400, "y": 220, "w": 48, "h": 72, "kind": "hp_bar", "aimX": 424, "aimY": 260, "barPixels": 8}]
    t0 = tr.update(hp_det, img_w=960, img_h=576, now=30.0)
    assert len(t0) == 1

    # HP바 소실 -> DYING_SUSPECT 진입 및 사체 자리 등록
    tr.update([], img_w=960, img_h=576, now=30.2)
    assert any(d["state"] == "DYING_SUSPECT" for d in tr.debug_tracks)

    # 같은 자리(426, 262)에 죽는 모션 잔상 유입 -> 새 motion 트랙으로 부활 금지
    dying_mot = [{"x": 404, "y": 224, "w": 44, "h": 68, "kind": "motion", "aimX": 426, "aimY": 262, "flowMag": 2.3}]
    tr.update(dying_mot, img_w=960, img_h=576, now=30.4)
    assert not any(t["kind"] == "motion" for t in tr._tracks)

    # 같은 자리에 실제 새 hp_bar 적이 나타나면 즉시 허용
    new_hp = [{"x": 402, "y": 222, "w": 48, "h": 72, "kind": "hp_bar", "aimX": 426, "aimY": 262, "barPixels": 26}]
    restored = tr.update(new_hp, img_w=960, img_h=576, now=30.6)
    assert len(restored) == 1 and restored[0]["kind"] == "hp_bar" and restored[0]["attackAllowed"] is True



def test_worker_timeout_window_and_recovery():
    from play_runtime.controller import WorkerHealth
    health = WorkerHealth()
    assert [health.observe(False,t) for t in (0,1.25,2.6,3.2,8)] == ["busy","busy","busy","pause","stalled"]
    assert health.observe(True,9)=="ready"
    assert health.observe(False,12)=="busy"


def test_attack_mask_blocks_exit_text_and_marker_but_not_neighbor(monkeypatch):
    from play_runtime import poe2_local_reflex_bot as b
    import cv2
    import numpy as np
    img=np.full((576,960,3),110,np.uint8)
    cv2.rectangle(img,(320,220),(450,244),(0,0,0),-1)
    cv2.putText(img,"Camp exit",(325,238),cv2.FONT_HERSHEY_SIMPLEX,.55,(235,235,235),1)
    monkeypatch.setattr(b,"detect_zone_portal_exits_bgr",lambda *a:[(490,330)])
    zones=b.build_interaction_zones_bgr(img,zone_name="field")
    assert b.attack_marker(zones,(380,232))
    assert b.attack_marker(zones,(490,330))
    assert not b.attack_marker(zones,(560,305))
    for kind in ("motion","hp_bar","boss_hold"):
        box=dict(x=360,y=220,w=40,h=24,aimX=380,aimY=232,kind=kind)
        assert b._aim_for_target([box],zones)==(None,None)


def test_counterattack_follows_current_skill_and_cooldown():
    from types import SimpleNamespace
    from play_runtime.poe2_local_reflex_bot import counter_skill
    slots={"RMB":"dash","Q":"arrow","W":"blast"}
    roles={"RMB":"retreat","Q":"primary","W":"area"}
    skills=SimpleNamespace(slots=slots,role=roles.get,ready=set(slots),until={"arrow":5})
    assert counter_skill(skills,3)=="W"
    assert counter_skill(skills,6)=="Q"
    skills.ready={"RMB"}
    assert counter_skill(skills,7) is None


def test_counterattack_passes_fresh_frame_and_reaim_guard(tmp_path,monkeypatch):
    from play_runtime import poe2_local_reflex_bot as bot
    from types import SimpleNamespace
    import numpy as np,time
    from unittest.mock import Mock
    for key in ("STOP_FLAG","PAUSE_FLAG","STREAM_STATUS_FILE","DEBUG_BOXES_FILE"):
        monkeypatch.setattr(bot,key,tmp_path/key)
    shot=dict(ok=True,imageWidth=960,imageHeight=576,cropWidth=960,cropHeight=576)
    frame=np.zeros((576,960,3),np.uint8)
    old=dict(kind="hp_bar",aimX=260,aimY=205,x=250,y=180,w=20,h=50,barPixels=30,trackId=7)
    moved=dict(old,aimX=315,x=305)
    ts=time.time()
    bot.write_json_safe(bot.DEBUG_BOXES_FILE,dict(ts=ts,mode="COMBAT",boxes=[bot.img_box_to_screen_box(old,shot)]))
    monkeypatch.setattr(bot,"game_window_matches",lambda *a:True)
    monkeypatch.setattr(bot,"load_tools_state",lambda:dict(auto_attack=True))
    monkeypatch.setattr(bot,"check_all_modules_ready",lambda *a:(True,""))
    monkeypatch.setattr(bot,"capture_game_frame",lambda **kw:(shot,frame,frame,None))
    monkeypatch.setattr(bot,"_zones_for_frame",lambda *a:SimpleNamespace(forbidden=frame[:,:,0],waypoint_mask=None,waypoints=[]))
    monkeypatch.setattr(bot,"detect_attack_cues",lambda *a:[])
    monkeypatch.setattr(bot,"predict_attacks",lambda *a:None)
    monkeypatch.setattr(bot,"detect_monsters_with_boxes_bgr",lambda *a,**kw:([],[moved]))
    monkeypatch.setattr(bot,"estimate_background_shift_vec",lambda *a:(45,0,45))
    monkeypatch.setattr(bot,"aim_and_fire_target",lambda fn,x,y,**kw:fn("click",dict(x=x,y=y)))
    monkeypatch.setattr(bot,"call_worker",Mock(return_value=dict(ok=True)))
    monkeypatch.setattr(bot,"log_event",Mock())
    result=bot.send_frame_input(shot,frame,(260,205),"RMB",old,ts,{},Mock(step=lambda f:{}),SimpleNamespace(danger=SimpleNamespace(kind='poison'),patterns=[],counterattack=True))
    x,y=result["correctedAim"]
    assert 305<x<325 and 180<y<230
    bot.call_worker.assert_called_once_with("click",dict(x=x,y=y))

def test_marker_appearing_at_last_frame_blocks_counterattack(tmp_path, monkeypatch):
    from play_runtime import poe2_local_reflex_bot as bot
    from types import SimpleNamespace
    import numpy as np
    import time
    from unittest.mock import Mock

    for key in ("STOP_FLAG", "PAUSE_FLAG", "STREAM_STATUS_FILE", "DEBUG_BOXES_FILE"):
        monkeypatch.setattr(bot, key, tmp_path / key)

    shot = dict(ok=True, imageWidth=960, imageHeight=576, cropWidth=960, cropHeight=576)
    frame = np.zeros((576, 960, 3), np.uint8)
    attack_mask = np.zeros((576, 960), np.uint8)
    attack_mask[205, 260] = 255
    old = dict(kind="hp_bar", aimX=260, aimY=205, x=250, y=180, w=20, h=50, barPixels=30, trackId=7)
    moved = dict(old, aimX=315, x=305)
    ts = time.time()
    bot.write_json_safe(bot.DEBUG_BOXES_FILE, dict(ts=ts, mode="COMBAT", boxes=[bot.img_box_to_screen_box(old, shot)]))

    monkeypatch.setattr(bot, "game_window_matches", lambda *a: True)
    monkeypatch.setattr(bot, "load_tools_state", lambda: dict(auto_attack=True))
    monkeypatch.setattr(bot, "check_all_modules_ready", lambda *a: (True, ""))
    monkeypatch.setattr(bot, "capture_game_frame", lambda **kw: (shot, frame, frame, None))
    monkeypatch.setattr(bot, "_zones_for_frame", lambda *a: SimpleNamespace(
        forbidden=frame[:, :, 0], attack_mask=attack_mask, waypoint_mask=None, waypoints=[]
    ))
    monkeypatch.setattr(bot, "detect_attack_cues", lambda *a: [])
    monkeypatch.setattr(bot, "predict_attacks", lambda *a: None)
    monkeypatch.setattr(bot, "detect_monsters_with_boxes_bgr", lambda *a, **kw: ([], [moved]))
    monkeypatch.setattr(bot, "estimate_background_shift_vec", lambda *a: (45, 0, 45))
    monkeypatch.setattr(bot, "aim_and_fire_target", lambda fn, x, y, **kw: fn("click", dict(x=x, y=y)))
    monkeypatch.setattr(bot, "call_worker", Mock(return_value=dict(ok=True)))
    monkeypatch.setattr(bot, "log_event", Mock())

    result = bot.send_frame_input(
        shot, frame, (260, 205), "RMB", old, ts, {}, Mock(step=lambda f: {}),
        SimpleNamespace(danger=SimpleNamespace(kind="poison"), patterns=[], counterattack=True)
    )

    assert result["error"] == "INTERACTION_LABEL"
    bot.call_worker.assert_not_called()


def test_ambient_label_motion():
    import cv2
    import numpy as np
    from play_runtime.poe2_local_reflex_bot import ambient_label_motion

    gray = np.full((576, 960), 65, dtype=np.uint8)
    cv2.rectangle(gray, (640, 447), (710, 460), 12, -1)
    cv2.putText(
        gray, "ENTRANCE", (644, 458),
        cv2.FONT_HERSHEY_SIMPLEX, 0.35, 215, 1, cv2.LINE_8,
    )

    motion = {"kind": "motion", "aimX": 690, "aimY": 410}
    assert ambient_label_motion(gray, motion) is True

    offside = dict(motion, aimX=595)
    assert ambient_label_motion(gray, offside) is False

    hp_bar = dict(motion, kind="hp_bar")
    assert ambient_label_motion(gray, hp_bar) is False

    blank = np.full_like(gray, 65)
    assert ambient_label_motion(blank, motion) is False

    cv2.rectangle(blank, (640, 447), (710, 460), 12, -1)
    assert ambient_label_motion(blank, motion) is False

def test_ground_label_at_edges():
    import numpy as np
    from play_runtime.poe2_local_reflex_bot import ground_label_at

    frame = np.zeros((576, 960, 3), dtype=np.uint8)

    invalid_points = [
        (0, 0),
        (959, 0),
        (0, 575),
        (959, 575),
        (-2, 100),
        (10, 230),
        (450, 10),
        (960, 576),
        (930, 240),
        (200, 560),
    ]
    for x, y in invalid_points:
        assert ground_label_at(frame, (x, y)), f"Expected True for invalid 65x35 patch at ({x}, {y})"

    valid_points = [
        (32, 17),
        (927, 558),
        (500, 300),
    ]
    for x, y in valid_points:
        assert not ground_label_at(frame, (x, y)), f"Expected False for valid 65x35 patch at ({x}, {y})"

def test_rigid_background_match():
    import cv2
    import numpy as np
    from play_runtime.poe2_local_reflex_bot import rigid_background_match

    rng = np.random.default_rng(42)
    coarse = cv2.resize(
        rng.integers(0, 256, size=(144, 240, 3), dtype=np.uint8),
        (960, 576),
        interpolation=cv2.INTER_LINEAR,
    )
    fine = rng.integers(0, 256, size=(576, 960, 3), dtype=np.uint8)
    before = cv2.addWeighted(coarse, 0.7, fine, 0.3, 0)

    transform = np.array([[1.0, 0.0, 18.0], [0.0, 1.0, -3.0]], dtype=np.float32)
    current = cv2.warpAffine(before, transform, (960, 576), flags=cv2.INTER_NEAREST)

    box = {"x": 200, "y": 100, "w": 60, "h": 75}
    exp_dx, exp_dy = 14, -1

    assert rigid_background_match(before, current, box, exp_dx, exp_dy)

    noisy = current.copy()
    noisy[box["y"]:box["y"] + box["h"], box["x"]:box["x"] + box["w"]] = rng.integers(
        0, 256, size=(box["h"], box["w"], 3), dtype=np.uint8
    )
    assert not rigid_background_match(before, noisy, box, exp_dx, exp_dy)

    blank = np.zeros((576, 960, 3), dtype=np.uint8)
    assert not rigid_background_match(blank, blank, box, exp_dx, exp_dy)
