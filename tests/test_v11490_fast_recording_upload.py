import io
import json
import os
import threading
import time
import zipfile
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from play_runtime import demo_recording, github_sync


def _make_hunting_frame(seed=490):
    rng = np.random.default_rng(seed)
    frame = rng.integers(75, 135, size=(576, 960, 3), dtype=np.uint8)
    frame[494:549, 869:922] = (235, 25, 20)
    frame[-20::2, 448:652] = 240
    frame[430:560, 20:140] = (20, 30, 210)
    return frame


def test_v11490_zip_stored_for_jpg_and_deflated_for_text(tmp_path, monkeypatch):
    sess = tmp_path / "training" / "sessions" / "stored_sess_01"
    (sess / "frames").mkdir(parents=True)
    frame = _make_hunting_frame()
    jpg_path = sess / "frames" / "frame_00000000.jpg"
    cv2.imwrite(str(jpg_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    orig_bytes = jpg_path.read_bytes()
    (sess / "manifest.jsonl").write_text('{"frame":"frames/frame_00000000.jpg"}\n' * 10, encoding="utf-8")
    (sess / "events.jsonl").write_text('{"event":"down"}\n' * 10, encoding="utf-8")

    uploaded = {}

    def fake_request_bytes(url, *, method="GET", token="", data=None, accept="", content_type=None, timeout=30.0, extra_headers=None, return_meta=False):
        def ret(st, body):
            return (st, body, {}) if return_meta else (st, body)
        if "/releases/tags/recordings-inbox" in url:
            return ret(200, json.dumps({"upload_url": "https://uploads.github.com/r/1/assets{?name}", "assets": []}).encode())
        uploaded["zip"] = data
        return ret(201, b'{"id": 1}')

    monkeypatch.setattr(github_sync, "_request_bytes", fake_request_bytes)
    res = github_sync.upload_recording_session(sess, token="tok")
    assert res["uploaded"] is True
    with zipfile.ZipFile(io.BytesIO(uploaded["zip"]), "r") as zf:
        info_jpg = zf.getinfo("frames/frame_00000000.jpg")
        assert info_jpg.compress_type == zipfile.ZIP_STORED
        assert zf.read("frames/frame_00000000.jpg") == orig_bytes
        for text_name in ("meta.json", "manifest.jsonl", "events.jsonl"):
            assert zf.getinfo(text_name).compress_type == zipfile.ZIP_DEFLATED


def test_v11490_parallel_fast_probe_200_frames_speed_and_chat_masking(tmp_path):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir(parents=True)
    hunt = _make_hunting_frame()
    chat = _make_hunting_frame(seed=491)
    chat[320, 16:348] = 230
    chat[380, 16:348] = 20

    paths = []
    for i in range(198):
        p = frames_dir / f"frame_{i:08d}.jpg"
        cv2.imwrite(str(p), hunt, [cv2.IMWRITE_JPEG_QUALITY, 85])
        paths.append(p)
    chat_p = frames_dir / "frame_00000198.jpg"
    cv2.imwrite(str(chat_p), chat, [cv2.IMWRITE_JPEG_QUALITY, 92])
    paths.append(chat_p)
    hunt_raw = paths[0].read_bytes()

    panel = _make_hunting_frame(seed=492)
    panel[260:480, 30:400] = (90, 120, 145)
    panel[330, 16:348] = 220
    panel[51 - 6:51 + 7, 327 - 6:327 + 7] = (18, 22, 185)
    panel_p = frames_dir / "frame_00000199.jpg"
    cv2.imwrite(str(panel_p), panel, [cv2.IMWRITE_JPEG_QUALITY, 92])
    paths.append(panel_p)
    panel_raw = panel_p.read_bytes()

    t0 = time.perf_counter()
    prepared = github_sync._prepare_frames_parallel(paths)
    dt = time.perf_counter() - t0
    assert len(prepared) == 200
    assert dt < 10.0
    assert prepared[paths[0]] == hunt_raw
    assert prepared[panel_p] == panel_raw
    chat_img = cv2.imdecode(np.frombuffer(prepared[chat_p], np.uint8), cv2.IMREAD_COLOR)
    assert float(chat_img[255:402, 10:370].max()) < 15.0
    assert chat_img[430:560, 20:140, 2].mean() > 170


def test_v11490_upload_pending_newest_first_batch_zip_and_markers(tmp_path, monkeypatch):
    root = tmp_path / "training"
    sessions_dir = root / "sessions"
    sessions_dir.mkdir(parents=True)
    frame = _make_hunting_frame()
    names = ["sess_oldest", "sess_middle", "sess_newest"]
    base_t = 1_700_000_000.0
    for idx, name in enumerate(names):
        sdir = sessions_dir / name
        (sdir / "frames").mkdir(parents=True)
        fp = sdir / "frames" / "frame_00000000.jpg"
        cv2.imwrite(str(fp), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        mp = sdir / "manifest.jsonl"
        mp.write_text(json.dumps({"frame": "frames/frame_00000000.jpg", "segment": 0, "t": float(idx)}) + "\n", encoding="utf-8")
        (sdir / "events.jsonl").write_text('{"event":"down"}\n', encoding="utf-8")
        os.utime(mp, (base_t + idx * 100.0, base_t + idx * 100.0))

    uploaded_assets = []

    def fake_request_bytes(url, *, method="GET", token="", data=None, accept="", content_type=None, timeout=30.0, extra_headers=None, return_meta=False):
        def ret(st, body):
            return (st, body, {}) if return_meta else (st, body)
        if "/releases/tags/recordings-inbox" in url:
            return ret(200, json.dumps({"upload_url": "https://uploads.github.com/r/1/assets{?name}", "assets": []}).encode())
        asset_name = url.split("name=")[-1]
        uploaded_assets.append((asset_name, data))
        return ret(201, b'{"id": 1}')

    monkeypatch.setattr(github_sync, "_request_bytes", fake_request_bytes)
    events = []
    res = github_sync.upload_pending_recordings(root, token="tok", progress_cb=events.append)
    assert res["uploaded"] == 3 and res["errors"] == 0
    assert len(uploaded_assets) == 1
    zip_name, zip_bytes = uploaded_assets[0]
    assert "_batch_" in zip_name and zip_name.endswith(".zip")
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        meta = json.loads(zf.read("meta.json").decode("utf-8"))
        assert meta["schema"] == 2 and meta["kind"] == "manual_recording_batch"
        assert meta["session_ids"] == ["sess_newest", "sess_middle", "sess_oldest"]
        assert zf.getinfo("meta.json").compress_type == zipfile.ZIP_DEFLATED
        for sid in names:
            assert zf.getinfo(f"sessions/{sid}/manifest.jsonl").compress_type == zipfile.ZIP_DEFLATED
            assert zf.getinfo(f"sessions/{sid}/events.jsonl").compress_type == zipfile.ZIP_DEFLATED
            assert zf.getinfo(f"sessions/{sid}/frames/frame_00000000.jpg").compress_type == zipfile.ZIP_STORED
            marker = json.loads((sessions_dir / sid / ".uploaded_github.json").read_text(encoding="utf-8"))
            assert marker["assets"] == [zip_name]
            assert marker["batch_session_ids"] == ["sess_newest", "sess_middle", "sess_oldest"]
    assert any(e["phase"] == "packaging" for e in events)
    assert events[-1]["phase"] == "done" and events[-1]["percent"] == 100.0


def test_v11490_multithread_rescan_clears_stale_active_and_batch_partial_error_handling(tmp_path, monkeypatch):
    root = tmp_path / "training"
    s1 = root / "sessions" / "sess_a"
    s2 = root / "sessions" / "sess_b"
    frame = _make_hunting_frame()
    for sd in (s1, s2):
        (sd / "frames").mkdir(parents=True)
        cv2.imwrite(str(sd / "frames" / "frame_00000000.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        (sd / "manifest.jsonl").write_text('{"frame":"frames/frame_00000000.jpg"}\n', encoding="utf-8")

    monkeypatch.setattr(
        github_sync,
        "_get_or_create_release",
        lambda repo, tag, token, cache_path=None: {
            "upload_url": "https://uploads.github.com/r/1/assets{?name}",
            "assets": [],
        },
    )
    entered_upload = threading.Event()
    second_called = threading.Event()

    def slow_request_bytes(url, *, method="GET", token="", data=None, accept="", content_type=None, timeout=30.0, extra_headers=None, return_meta=False):
        if not entered_upload.is_set():
            entered_upload.set()
            second_called.wait(timeout=3.0)
        return (201, b'{"id": 1}', {}) if return_meta else (201, b'{"id": 1}')

    monkeypatch.setattr(github_sync, "_request_bytes", slow_request_bytes)
    t1_res = {}

    def run_t1():
        t1_res["out"] = github_sync.upload_pending_recordings(root, token="tok", active_sessions={"sess_b"})

    t1 = threading.Thread(target=run_t1)
    t1.start()
    assert entered_upload.wait(timeout=3.0)
    res_b = github_sync.upload_pending_recordings(root, token="tok", active_sessions=set())
    second_called.set()
    t1.join(timeout=5.0)
    assert res_b["reason"] == "upload_in_progress" and res_b["rescan_queued"] is True
    assert t1_res["out"]["uploaded"] == 2 and t1_res["out"]["errors"] == 0
    assert (s1 / ".uploaded_github.json").is_file()
    assert (s2 / ".uploaded_github.json").is_file()

    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"")
    assert github_sync._mask_jpeg_bytes_for_upload(corrupt) == b""

    chat = _make_hunting_frame(seed=495)
    chat[320, 16:348] = 230
    chat[380, 16:348] = 20
    chat_file = tmp_path / "chat_fail.jpg"
    cv2.imwrite(str(chat_file), chat, [cv2.IMWRITE_JPEG_QUALITY, 90])
    monkeypatch.setattr(cv2, "imencode", lambda *a, **kw: (False, None))
    with pytest.raises(RuntimeError):
        github_sync._mask_jpeg_bytes_for_upload(chat_file)

    monkeypatch.undo()
    root2 = tmp_path / "partial_root"
    for nm in ("p1", "p2"):
        sd = root2 / "sessions" / nm
        (sd / "frames").mkdir(parents=True)
        cv2.imwrite(str(sd / "frames" / "frame_00000000.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        (sd / "manifest.jsonl").write_text('{"frame":"frames/frame_00000000.jpg"}\n', encoding="utf-8")

    monkeypatch.setattr(
        github_sync,
        "_get_or_create_release",
        lambda repo, tag, token, cache_path=None: {
            "upload_url": "https://uploads.github.com/r/1/assets{?name}",
            "assets": [],
        },
    )
    up_calls = {"n": 0}

    def fail_second_batch(url, *, method="GET", token="", data=None, accept="", content_type=None, timeout=30.0, extra_headers=None, return_meta=False):
        up_calls["n"] += 1
        if up_calls["n"] >= 2:
            raise RuntimeError("network drop on second batch zip")
        return (201, b'{"id": 1}', {}) if return_meta else (201, b'{"id": 1}')

    monkeypatch.setattr(github_sync, "_request_bytes", fail_second_batch)
    p_events = []
    p_res = github_sync.upload_pending_recordings(root2, token="tok", progress_cb=p_events.append, batch_max_bytes=40_000)
    assert p_res["uploaded"] == 1 and p_res["errors"] == 1 and len(p_res["assets"]) == 1
    assert p_events[-1]["phase"] == "error"


def test_v11490_demo_recorder_focus_lost_keeps_single_folder(tmp_path):
    root = tmp_path / "training"
    root.mkdir()
    rec = demo_recording.DemoRecorder(root)
    rec._publish("capture", running=True)
    frame = _make_hunting_frame()
    step = {"n": 0}
    shots = [
        (dict(ok=True, gameHwnd=7, cropFallback=False, cropX=0, cropY=0, cropWidth=960, cropHeight=576, cursorX=480, cursorY=288, captureStart=1.0), frame.copy()),
        (dict(ok=True, gameHwnd=7, cropFallback=False, cropX=0, cropY=0, cropWidth=960, cropHeight=576, cursorX=485, cursorY=288, captureStart=2.0), frame.copy()),
        (dict(ok=True, gameHwnd=7, cropFallback=False, cropX=0, cropY=0, cropWidth=960, cropHeight=576, cursorX=490, cursorY=288, captureStart=5.0), frame.copy()),
        (dict(ok=True, gameHwnd=7, cropFallback=False, cropX=0, cropY=0, cropWidth=960, cropHeight=576, cursorX=495, cursorY=288, captureStart=6.0), frame.copy()),
    ]

    def read_frame(_after):
        idx = step["n"]
        step["n"] += 1
        if idx in (2, 3):
            raise demo_recording._End("focus_lost")
        if idx >= 6:
            raise demo_recording._End("stopped")
        shot_idx = idx if idx < 2 else idx - 2
        return shots[shot_idx]

    bot_stub = type("B", (), {"detect_any_ui_panel_open_bgr": staticmethod(lambda *_: False)})()
    with patch.object(demo_recording, "_client", return_value=(0, 0, 960, 576)), \
            patch.object(demo_recording, "_human_screen", return_value=[]), \
            patch.object(demo_recording, "_down", return_value=False):
        try:
            rec._record(read_frame, 7, bot_stub, {2: "attack"}, lambda: None, type("L", (), {"clear": lambda self: None})())
        except demo_recording._End as exc:
            assert str(exc) == "stopped"

    sessions = list((root / "sessions").iterdir())
    assert len(sessions) == 1
    assert not (sessions[0] / ".recording_active").exists()
    rows = [json.loads(line) for line in (sessions[0] / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["segment"] for r in rows] == [0, 0, 1, 1]
    assert len(rows) == 4


def test_v11490_immediate_packaging_session_index_and_lock_rescan(tmp_path, monkeypatch):
    root = tmp_path / "training"
    sdir1 = root / "sessions" / "sess_first"
    sdir2 = root / "sessions" / "sess_late"
    (sdir1 / "frames").mkdir(parents=True)
    frame = _make_hunting_frame()
    cv2.imwrite(str(sdir1 / "frames" / "frame_00000000.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    (sdir1 / "manifest.jsonl").write_text('{"frame":"frames/frame_00000000.jpg"}\n', encoding="utf-8")

    order = []

    def fake_get_release(repo, tag, token, cache_path=None):
        order.append("get_release")
        return {"upload_url": "https://uploads.github.com/r/1/assets{?name}", "assets": []}

    monkeypatch.setattr(github_sync, "_get_or_create_release", fake_get_release)

    def fake_request_bytes(url, *, method="GET", token="", data=None, accept="", content_type=None, timeout=30.0, extra_headers=None, return_meta=False):
        if not (sdir2 / ".created").exists():
            (sdir2 / "frames").mkdir(parents=True)
            cv2.imwrite(str(sdir2 / "frames" / "frame_00000000.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            (sdir2 / "manifest.jsonl").write_text('{"frame":"frames/frame_00000000.jpg"}\n', encoding="utf-8")
            (sdir2 / ".created").write_bytes(b"1")
            res2 = github_sync.upload_pending_recordings(root, token="tok")
            assert res2["reason"] == "upload_in_progress" and res2["rescan_queued"] is True
        return (201, b'{"id": 1}', {}) if return_meta else (201, b'{"id": 1}')

    monkeypatch.setattr(github_sync, "_request_bytes", fake_request_bytes)
    events = []

    def track_cb(info):
        events.append(info)
        if info["phase"] == "packaging":
            order.append(f"pack:{info['session_index']}")

    res = github_sync.upload_pending_recordings(root, token="tok", progress_cb=track_cb)
    assert res["uploaded"] == 2 and res["errors"] == 0
    assert order[0] == "pack:1" and order[1] == "pack:1" and "get_release" in order
    assert (sdir1 / ".uploaded_github.json").is_file()
    assert (sdir2 / ".uploaded_github.json").is_file()
    assert events[-1]["phase"] == "done" and events[-1]["percent"] == 100.0


def test_v11490_multithread_rescan_clears_stale_active_and_batch_partial_error_handling(tmp_path, monkeypatch):
    root = tmp_path / "training"
    s1 = root / "sessions" / "sess_a"
    s2 = root / "sessions" / "sess_b"
    frame = _make_hunting_frame()
    for sd in (s1, s2):
        (sd / "frames").mkdir(parents=True)
        cv2.imwrite(str(sd / "frames" / "frame_00000000.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        (sd / "manifest.jsonl").write_text('{"frame":"frames/frame_00000000.jpg"}\n', encoding="utf-8")

    monkeypatch.setattr(
        github_sync,
        "_get_or_create_release",
        lambda repo, tag, token, cache_path=None: {
            "upload_url": "https://uploads.github.com/r/1/assets{?name}",
            "assets": [],
        },
    )
    entered_upload = threading.Event()
    second_called = threading.Event()

    def slow_request_bytes(url, *, method="GET", token="", data=None, accept="", content_type=None, timeout=30.0, extra_headers=None, return_meta=False):
        if not entered_upload.is_set():
            entered_upload.set()
            second_called.wait(timeout=3.0)
        return (201, b'{"id": 1}', {}) if return_meta else (201, b'{"id": 1}')

    monkeypatch.setattr(github_sync, "_request_bytes", slow_request_bytes)
    t1_res = {}

    def run_t1():
        t1_res["out"] = github_sync.upload_pending_recordings(root, token="tok", active_sessions={"sess_b"})

    t1 = threading.Thread(target=run_t1)
    t1.start()
    assert entered_upload.wait(timeout=3.0)
    res_b = github_sync.upload_pending_recordings(root, token="tok", active_sessions=set())
    second_called.set()
    t1.join(timeout=5.0)
    assert res_b["reason"] == "upload_in_progress" and res_b["rescan_queued"] is True
    assert t1_res["out"]["uploaded"] == 2 and t1_res["out"]["errors"] == 0
    assert (s1 / ".uploaded_github.json").is_file()
    assert (s2 / ".uploaded_github.json").is_file()

    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"")
    assert github_sync._mask_jpeg_bytes_for_upload(corrupt) == b""

    chat = _make_hunting_frame(seed=495)
    chat[320, 16:348] = 230
    chat[380, 16:348] = 20
    chat_file = tmp_path / "chat_fail.jpg"
    cv2.imwrite(str(chat_file), chat, [cv2.IMWRITE_JPEG_QUALITY, 90])
    monkeypatch.setattr(cv2, "imencode", lambda *a, **kw: (False, None))
    with pytest.raises(RuntimeError):
        github_sync._mask_jpeg_bytes_for_upload(chat_file)

    monkeypatch.undo()
    root2 = tmp_path / "partial_root"
    for nm in ("p1", "p2"):
        sd = root2 / "sessions" / nm
        (sd / "frames").mkdir(parents=True)
        cv2.imwrite(str(sd / "frames" / "frame_00000000.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        (sd / "manifest.jsonl").write_text('{"frame":"frames/frame_00000000.jpg"}\n', encoding="utf-8")

    monkeypatch.setattr(
        github_sync,
        "_get_or_create_release",
        lambda repo, tag, token, cache_path=None: {
            "upload_url": "https://uploads.github.com/r/1/assets{?name}",
            "assets": [],
        },
    )
    up_calls = {"n": 0}

    def fail_second_batch(url, *, method="GET", token="", data=None, accept="", content_type=None, timeout=30.0, extra_headers=None, return_meta=False):
        up_calls["n"] += 1
        if up_calls["n"] >= 2:
            raise RuntimeError("network drop on second batch zip")
        return (201, b'{"id": 1}', {}) if return_meta else (201, b'{"id": 1}')

    monkeypatch.setattr(github_sync, "_request_bytes", fail_second_batch)
    p_events = []
    p_res = github_sync.upload_pending_recordings(root2, token="tok", progress_cb=p_events.append, batch_max_bytes=40_000)
    assert p_res["uploaded"] == 1 and p_res["errors"] == 1 and len(p_res["assets"]) == 1
    assert p_events[-1]["phase"] == "error"
