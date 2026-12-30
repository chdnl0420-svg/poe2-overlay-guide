import hashlib
import io
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch
import zipfile

import cv2
import numpy as np
import pytest

from play_runtime import demo_recording as demo
from play_runtime import github_sync, vision_judge
from play_runtime.vision_activity_recorder import ALLOWED_ACTIONS, ActivityRecorder
from play_runtime.vision_reward_net import ACTION_DIM, VEC_DIM, VisionRewardNet, build_img_in, build_vec_in
from play_runtime.vision_score_policy import ScorePolicy
from play_runtime.vision_score_scene import Reader, Target
from play_runtime.vision_waystone_supply import WaystoneSupply, _inspected_item


def _make_dummy_reward_weights(seed=11):
    rng = np.random.default_rng(seed)
    return {
        "c1_w": rng.normal(0.0, 0.05, size=(16, 10, 3, 3)).astype(np.float32),
        "c1_b": np.zeros(16, dtype=np.float32),
        "c2_w": rng.normal(0.0, 0.05, size=(32, 16, 3, 3)).astype(np.float32),
        "c2_b": np.zeros(32, dtype=np.float32),
        "c3_w": rng.normal(0.0, 0.05, size=(64, 32, 3, 3)).astype(np.float32),
        "c3_b": np.zeros(64, dtype=np.float32),
        "fc1_w": rng.normal(0.0, 0.05, size=(192, 128)).astype(np.float32),
        "fc1_b": np.zeros(128, dtype=np.float32),
        "head_score_w": rng.normal(0.0, 0.05, size=(128, 1)).astype(np.float32),
        "head_score_b": np.zeros(1, dtype=np.float32),
        "head_unc_w": rng.normal(0.0, 0.05, size=(128, 1)).astype(np.float32),
        "head_unc_b": np.zeros(1, dtype=np.float32),
    }


def test_v11485_true_live_currency_stash_ctrl_click_records_unmasked_with_log_context(tmp_path):
    live_path = Path(r"C:\Users\NX3GAMES\AppData\Local\Temp\poe2-v484-watch\true_live_w5.png")
    if live_path.is_file():
        raw_img = cv2.imread(str(live_path))
        frame = cv2.resize(raw_img, (960, 576), interpolation=cv2.INTER_AREA)
    else:
        frame = np.full((576, 960, 3), 90, np.uint8)
        frame[406:408, 16:306] = 160
        frame[50:465, 318:435] = (16, 66, 61)
    frame[118:322, 408:552] = np.clip(frame[118:322, 408:552], 35, 190)

    log_path = tmp_path / "KakaoClient.txt"
    log_path.write_text(
        '2026/12/29 22:00:00 111 222 [DEBUG Client 1] Generating level 66 area "HideoutShrine" with seed 777\n'
        '2026/12/29 22:00:01 111 222 [INFO Client 1] [SCENE] Set Source [성소 은신처]\n'
        '2026/12/29 22:00:02 111 222 [INFO Client 1] [SCENE] Set Source [아틀라스]\n',
        encoding="utf-8",
    )

    root = tmp_path / "training"
    flag = tmp_path / "stop.flag"
    flag.write_text("ok", encoding="utf-8")
    baseline = demo._flags([flag])
    rec = demo.DemoRecorder(root)
    pauses = []
    step_n = [0]

    class LiveSource:
        def start(self):
            pass

        def close(self):
            pass

        def read(self, **kwargs):
            step_n[0] += 1
            if step_n[0] <= 2:
                return (
                    dict(
                        ok=True,
                        gameHwnd=7,
                        cropFallback=False,
                        cropX=0,
                        cropY=0,
                        cropWidth=960,
                        cropHeight=576,
                        cursorX=200,
                        cursorY=320,
                        captureStart=float(step_n[0]),
                        capturedAt=1700000000.0 + step_n[0],
                    ),
                    frame.copy(),
                )
            return dict(ok=False, error="NO_FRESH_FRAME"), None

    def down(code):
        if step_n[0] > 2:
            return False
        return code in (17, 1)

    orig_pub = rec._publish

    def pub(stage, reason="", *args, **kwargs):
        orig_pub(stage, reason, *args, **kwargs)
        if stage == "paused" and kwargs.get("running"):
            pauses.append(reason)
            if reason == "frame_timeout":
                rec._stop.set()

    bot = Mock()
    bot.detect_ground_loot_label_candidates_bgr.return_value = []
    header = SimpleNamespace(visible_panels={"stash", "inventory"})

    with patch.object(demo, "_verify"), \
            patch.object(demo, "GameFrames", return_value=LiveSource()), \
            patch.object(demo, "_target", side_effect=lambda t: t), \
            patch.object(demo, "_client", return_value=(0, 0, 960, 576)), \
            patch.object(demo, "_down", side_effect=down), \
            patch.object(rec, "_publish", side_effect=pub), \
            patch("ui_header_detector.detect_ui_headers", return_value=header), \
            patch("play_runtime.inventory.vendor_open", return_value=False), \
            patch("play_runtime.poe2_quest_goal_matcher.find_poe2_log_path", return_value=log_path):
        rec._run(bot, [flag], baseline, {1: "mouse_left", 17: "ctrl"}, (7, 1, 2))

    assert "menu_or_edit" not in pauses
    assert "unsafe_screen" not in pauses
    state = rec.status()
    assert state["frames"] == 2
    session_dir = root / "sessions" / state["session"]
    rows = [json.loads(line) for line in (session_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    for row in rows:
        assert "ctrl" in row["actions"] and "mouse_left" in row["actions"]
        assert row["cursor"] == [200 / 960.0, 320 / 576.0]
        assert set(row["panels"]) == {"inventory", "stash"}
        assert row["area_level"] == 66 and row["seed"] == "777" and row["scene"] == "아틀라스"
        jpg = cv2.imread(str(session_dir / row["frame"]))
        assert jpg.shape == (576, 960, 3)
        assert int(jpg[245:, :435].max()) > 10

    act_dirs = list((root / "activity_recordings").iterdir())
    assert len(act_dirs) == 1
    act_rows = [json.loads(line) for line in (act_dirs[0] / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(act_rows) >= 1
    act_img = cv2.imread(str(act_dirs[0] / act_rows[0]["frame"]))
    assert int(act_img[245:, :435].max()) > 10


def test_v11485_bindings_all_ui_keys_and_login_only_pause(tmp_path):
    cfg = (
        "[GENERAL]\nuser_input_mode=wasd\nlast_selected_KBM_input_mode=wasd\n"
        "[WASD_ACTION_KEYS]\n"
        "move_up=87\nmove_left=65\nmove_down=83\nmove_right=68\n"
        "use_dodge_roll=32\nuse_bound_skill1=1\nuse_bound_skill4=81\n"
        "use_flask_in_slot1=49\nuse_flask_in_slot2=50\nopen_map=9\n"
        "open_inventory_panel=73\nuse_portal_scroll=66\n"
    )
    keys = demo._bindings(cfg)
    assert keys[17] == "ctrl"
    assert keys[16] == "shift"
    assert keys[18] == "alt"
    assert keys[9] == "tab"
    assert keys[49] == "flask_1"
    assert keys[50] == "flask_2"
    assert keys[51] == "flask_3"
    assert keys[73] == "inventory_toggle"
    assert keys[66] == "portal"
    for act in ("ctrl", "shift", "alt", "tab", "flask_1", "inventory_toggle", "portal"):
        assert act in ALLOWED_ACTIONS

    with patch.object(demo, "_down", side_effect=lambda c: c in (16, 17, 18, 9, 13, 191, 27)):
        assert demo._guard() is True

    esc_menu = np.full((576, 960, 3), 24, dtype=np.uint8)
    for top in range(10, 180, 28):
        esc_menu[118 + top:118 + top + 20, 408:552] = 44
        esc_menu[118 + top, 408:552] = (70, 110, 145)
        esc_menu[118 + top + 19, 408:552] = (70, 110, 145)
    with pytest.raises(demo._End) as caught:
        demo._human_screen(Mock(), esc_menu)
    assert caught.value.risk_code == "pause_menu"

    log_path = tmp_path / "KakaoClient.txt"
    log_path.write_text('2026/12/29 22:00:00 1 2 [INFO Client 1] [SCENE] Set Source [login]\n', encoding="utf-8")
    zc = demo._ZoneContext()
    with patch("play_runtime.poe2_quest_goal_matcher.find_poe2_log_path", return_value=log_path):
        ctx = zc.context(1.0)
        assert ctx["login_screen"] is True
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write('2026/12/29 22:00:05 1 2 [DEBUG Client 1] Generating level 65 area "HideoutShrine" with seed 1\n')
        ctx2 = zc.context(2.0)
        assert ctx2["login_screen"] is False and ctx2["area_level"] == 65 and ctx2["seed"] == "1"


def test_v11485_vision_judge_accepts_unmasked_and_masks_chat_for_api():
    frame = np.full((576, 960, 3), 80, dtype=np.uint8)
    frame[494:549, 869:922] = (240, 10, 10)
    frame[-20::2, 448:652] = 255
    frame[430:560, 20:140] = (25, 30, 210)
    frame[350, 16:348] = 180
    with patch.object(vision_judge, "_panel", return_value=False):
        cleaned, masked, _ = vision_judge._masked_image(frame, read_bar=lambda *_: None)
    assert int(cleaned[250:408, :380].max()) == 0
    assert int(cleaned[430:560, 20:140].mean()) > 80
    assert int(masked[245:, :435].max()) == 0


def test_v11485_reward_net_spec_and_under_2ms_latency(tmp_path):
    weights = _make_dummy_reward_weights()
    path = tmp_path / "reward_ai" / "reward_net_v1.npz"
    path.parent.mkdir(parents=True)
    np.savez(path, **weights)
    net = VisionRewardNet.load_from_root(tmp_path)
    assert net is not None

    before = np.random.default_rng(1).integers(0, 255, (576, 960, 3), dtype=np.uint8)
    after = np.random.default_rng(2).integers(0, 255, (576, 960, 3), dtype=np.uint8)
    act = np.zeros(ACTION_DIM, dtype=np.float32)
    act[3] = 1.0
    img_in = build_img_in(before, after, [0.5, 0.5])
    vec_in = build_vec_in(act, "field")
    assert img_in.shape == (10, 64, 96) and img_in.dtype == np.float32
    assert vec_in.shape == (VEC_DIM,) and vec_in[57] == 1.0

    score, unc, _ = net.predict(before, after, [0.5, 0.5], act, "field")
    assert -3.0 <= score <= 3.0
    assert 0.0 <= unc <= 1.0

    t0 = time.perf_counter()
    for _ in range(50):
        net.predict(before, after, [0.5, 0.5], act, "field")
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
    assert avg_ms < 2.0


def test_v11485_score_policy_removes_4pct_random_floor_on_confirmed_bad_actions(tmp_path, monkeypatch):
    pol = ScorePolicy(tmp_path, 4, 3, seed=7)
    state = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    actions = np.eye(3, dtype=np.float32)
    monkeypatch.setattr(pol, "values", lambda s, a: np.array([-4.0, 2.0, 1.0], dtype=np.float64))
    probs = pol.probabilities(state, actions)
    assert probs[0] < 1e-4
    assert np.isclose(probs.sum(), 1.0)

    monkeypatch.setattr(pol, "values", lambda s, a: np.array([-2.0, -2.0, -2.0], dtype=np.float64))
    all_bad_probs = pol.probabilities(state, actions, advantage=np.array([-2.0, -2.0, -2.0], dtype=np.float32))
    assert np.all(np.isfinite(all_bad_probs)) and np.isclose(all_bad_probs.sum(), 1.0)


def test_v11485_github_sync_dpapi_split_zip_model_and_audit_flow(tmp_path, monkeypatch):
    auth_file = tmp_path / "github_sync_auth.dat"
    github_sync.save_sync_token_dpapi("ghp_test_token_12345", auth_file)
    assert github_sync.load_sync_token_dpapi(auth_file) == "ghp_test_token_12345"

    sess = tmp_path / "training" / "sessions" / "abcdef1234567890"
    (sess / "frames").mkdir(parents=True)
    for i in range(4):
        img = np.full((576, 960, 3), 50 + i * 30, dtype=np.uint8)
        cv2.imwrite(str(sess / "frames" / f"frame_{i:08d}.jpg"), img)
    (sess / "manifest.jsonl").write_text('{"frame":"frames/frame_00000000.jpg"}\n', encoding="utf-8")
    (sess / "events.jsonl").write_text("", encoding="utf-8")
    (sess / ".recording_active").write_bytes(b"1")
    active_skip = github_sync.upload_recording_session(sess, token="tok")
    assert active_skip["uploaded"] is False and active_skip["reason"] == "session_active"
    (sess / ".recording_active").unlink()

    uploaded_assets = {}

    def fake_request_bytes(url, *, method="GET", token="", data=None, accept="", content_type=None, timeout=30.0, extra_headers=None, return_meta=False):
        def ret(st, body, hdrs=None):
            return (st, body, hdrs or {}) if return_meta else (st, body)
        if "/releases/tags/recordings-inbox" in url and method == "GET":
            return ret(200, json.dumps({"upload_url": "https://uploads.github.com/repos/x/y/releases/1/assets{?name}", "assets": []}).encode())
        if "uploads.github.com" in url and method == "POST":
            name = url.split("name=")[-1]
            uploaded_assets[name] = data
            return ret(201, json.dumps({"name": name, "id": len(uploaded_assets)}).encode())
        if "/releases/tags/models-latest" in url and method == "GET":
            return ret(200, json.dumps({
                "assets": [
                    {"name": "model_manifest.json", "url": "https://api.github.com/assets/manifest"},
                    {"name": "models_bundle_latest.zip", "url": "https://api.github.com/assets/bundle"},
                ]
            }).encode(), {"ETag": '"etag-v3"'})
        if url.endswith("/assets/manifest"):
            return ret(200, uploaded_assets["__manifest__"])
        if url.endswith("/assets/bundle"):
            return ret(200, uploaded_assets["__bundle__"])
        if "/releases/tags/audit-inbox" in url and method == "GET":
            return ret(200, json.dumps({"upload_url": "https://uploads.github.com/repos/x/y/releases/2/assets{?name}", "assets": []}).encode())
        raise AssertionError(f"unexpected request {method} {url}")

    monkeypatch.setattr(github_sync, "_request_bytes", fake_request_bytes)
    res_up = github_sync.upload_recording_session(sess, token="tok", max_zip_bytes=1_048_576)
    assert res_up["uploaded"] is True and (sess / ".uploaded_github.json").is_file()
    with zipfile.ZipFile(io.BytesIO(uploaded_assets[res_up["assets"][0]]), "r") as up_zf:
        up_jpg = cv2.imdecode(np.frombuffer(up_zf.read("frames/frame_00000000.jpg"), np.uint8), cv2.IMREAD_COLOR)
        assert int(up_jpg[430:560, 20:140].mean()) >= 40
        assert int(up_jpg[:200, 500:].mean()) >= 40
    local_jpg = cv2.imread(str(sess / "frames" / "frame_00000000.jpg"))
    assert int(local_jpg[245:, :435].max()) > 10
    res_again = github_sync.upload_recording_session(sess, token="tok")
    assert res_again["uploaded"] is False and res_again["reason"] == "already_uploaded"

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        np_buf = io.BytesIO()
        np.savez(np_buf, **_make_dummy_reward_weights())
        zf.writestr("reward_net_v1.npz", np_buf.getvalue())
        from play_runtime.vision_score_scene import ACTION_DIM, STATE_DIM
        sp_buf = io.BytesIO()
        np.savez(
            sp_buf,
            np.zeros((STATE_DIM, 64), dtype=np.float32),
            np.zeros((65, ACTION_DIM), dtype=np.float32),
            np.zeros((STATE_DIM, 64), dtype=np.float32),
            np.zeros((65, ACTION_DIM), dtype=np.float32),
        )
        zf.writestr("score_policy_v1.npz", sp_buf.getvalue())
    bundle_bytes = buf.getvalue()
    uploaded_assets["__bundle__"] = bundle_bytes
    uploaded_assets["__manifest__"] = json.dumps({
        "schema": 1,
        "version_seq": 3,
        "bundle_sha256": hashlib.sha256(bundle_bytes).hexdigest(),
        "bundle_file": "models_bundle_latest.zip",
        "reward_net_file": "reward_net_v1.npz",
        "score_policy_file": "score_policy_v1.npz",
    }).encode()

    dl = github_sync.sync_latest_models(tmp_path / "training", token="tok")
    assert dl["updated"] is True and dl["version_seq"] == 3
    assert (tmp_path / "training" / "reward_ai" / "reward_net_v1.npz").is_file()
    assert (tmp_path / "training" / "score_rl" / "score_policy_v1.npz").is_file()
    assert github_sync.sync_latest_models(tmp_path / "training", token="tok", force=True)["reason"] == "up_to_date"
    assert github_sync.sync_latest_models(tmp_path / "training", token="tok", force=False)["reason"] == "cooldown_skipped"

    uploaded_assets["__manifest__"] = json.dumps({
        "schema": 1,
        "version_seq": 4,
        "bundle_sha256": hashlib.sha256(bundle_bytes).hexdigest(),
        "bundle_file": "models_bundle_latest.zip",
        "reward_net_file": "../evil.npz",
        "score_policy_file": "score_policy_v1.npz",
    }).encode()
    with pytest.raises(ValueError):
        github_sync.sync_latest_models(tmp_path / "training", token="tok", force=True)

    def etag_304_request(url, *, method="GET", token="", data=None, accept="", content_type=None, timeout=30.0, extra_headers=None, return_meta=False):
        if return_meta:
            return 304, b"", {"ETag": '"etag-v3"'}
        raise AssertionError("should not download bundle on 304")

    monkeypatch.setattr(github_sync, "_request_bytes", etag_304_request)
    assert github_sync.sync_latest_models(tmp_path / "training", token="tok", force=True)["reason"] == "not_modified_304"

    def rate_limit_429(url, **kwargs):
        err = RuntimeError("GitHub HTTP 429: rate limit")
        err.http_code = 429
        err.headers = {"Retry-After": "120"}
        raise err

    monkeypatch.setattr(github_sync, "_request_bytes", rate_limit_429)
    assert github_sync.sync_latest_models(tmp_path / "training", token="tok", force=True)["reason"] == "rate_limited_429"
    assert github_sync.sync_latest_models(tmp_path / "training", token="tok", force=True)["reason"] == "rate_limit_backoff"

    monkeypatch.setattr(github_sync, "_request_bytes", fake_request_bytes)
    audit_dir = tmp_path / "training" / "audit_queue"
    b_img = np.full((64, 64, 3), 20, dtype=np.uint8)
    a_img = np.full((64, 64, 3), 40, dtype=np.uint8)
    github_sync.enqueue_audit_sample(audit_dir, b_img, a_img, np.zeros(64), 0.1, 0.7, {"action": "click/device"})
    blocked_aud = github_sync.upload_pending_audits(audit_dir, token="tok")
    assert blocked_aud["uploaded"] == 0 and blocked_aud["reason"] == "rate_limit_backoff"
    (tmp_path / "training" / "score_rl" / "github_sync_cache.json").unlink(missing_ok=True)
    aud_res = github_sync.upload_pending_audits(audit_dir, token="tok")
    assert aud_res["uploaded"] == 1
    assert not any(p.is_dir() for p in audit_dir.iterdir())


def test_v11485_waystone_default_allow_and_field_loot(monkeypatch):
    reader = SimpleNamespace(item_tier=lambda *_: 0, region=lambda *_: [{"text": "아이템 종류: 스택형 화폐"}])
    assert _inspected_item(reader, None, (700, 360)) == 0
    r = Reader()
    f = np.zeros((576, 960, 3), dtype=np.uint8)
    r.bind(f, f)
    monkeypatch.setattr("play_runtime.vision_io_core.flat_drop_plates", lambda *_: [(300, 200, 90, 22)])
    monkeypatch.setattr(r, "region", lambda *_: [{"text": "경로석 (2등급)"}])
    sc = r.field(f, False, False)
    assert any(t.name == "loot" for t in sc.targets)
