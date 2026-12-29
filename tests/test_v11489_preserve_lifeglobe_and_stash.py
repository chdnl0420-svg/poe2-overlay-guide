import io
import json
import zipfile
from unittest.mock import patch

import cv2
import numpy as np

from play_runtime import demo_recording, github_sync, vision_judge


def _make_base_hunting_frame():
    rng = np.random.default_rng(489)
    frame = rng.integers(75, 135, size=(576, 960, 3), dtype=np.uint8)
    frame[494:549, 869:922] = (235, 25, 20)
    frame[-20::2, 448:652] = 240
    frame[430:560, 20:140] = (20, 30, 210)
    return frame


def _draw_red_close(frame, cx, cy):
    frame[cy - 6:cy + 7, cx - 6:cx + 7] = (18, 22, 185)


def test_v11489_hunting_frame_without_chat_preserves_lifeglobe_and_left_area(tmp_path, monkeypatch):
    sess = tmp_path / "training" / "sessions" / "hunt_sess_01"
    (sess / "frames").mkdir(parents=True)
    frame = _make_base_hunting_frame()
    cv2.imwrite(str(sess / "frames" / "frame_00000000.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    (sess / "manifest.jsonl").write_text('{"frame":"frames/frame_00000000.jpg"}\n', encoding="utf-8")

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
        up = cv2.imdecode(np.frombuffer(zf.read("frames/frame_00000000.jpg"), np.uint8), cv2.IMREAD_COLOR)
    assert up[430:560, 20:140, 2].mean() > 170
    assert up[260:400, 30:360].mean() > 90

    with patch.object(vision_judge, "_panel", return_value=False):
        cleaned, _, _ = vision_judge._masked_image(frame, read_bar=lambda *_: None)
    assert cleaned[430:560, 20:140, 2].mean() > 170
    assert cleaned[260:400, 30:360].mean() > 90


def test_v11489_left_panel_vendor_stash_character_not_masked_even_if_chat_border_matches(tmp_path):
    for cx, cy in ((327, 51), (475, 105), (475, 120)):
        frame = _make_base_hunting_frame()
        frame[260:480, 30:400] = (90, 120, 145)
        frame[330, 16:348] = 220
        _draw_red_close(frame, cx, cy)
        fpath = tmp_path / f"panel_{cx}_{cy}.jpg"
        cv2.imwrite(str(fpath), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        raw_out = github_sync._mask_jpeg_bytes_for_upload(fpath)
        decoded = cv2.imdecode(np.frombuffer(raw_out, np.uint8), cv2.IMREAD_COLOR)
        assert decoded[430:560, 20:140, 2].mean() > 170
        assert decoded[260:480, 30:400].mean() > 95

    atlas_frame = _make_base_hunting_frame()
    atlas_frame[260:480, 30:400] = (88, 118, 140)
    atlas_frame[330, 16:348] = 220
    hsv_gold_banner = np.full((24, 120, 3), (22, 190, 220), dtype=np.uint8)
    atlas_frame[40:64, 115:235] = cv2.cvtColor(hsv_gold_banner, cv2.COLOR_HSV2BGR)
    fpath = tmp_path / "atlas_title_panel.jpg"
    cv2.imwrite(str(fpath), atlas_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    decoded_atlas = cv2.imdecode(np.frombuffer(github_sync._mask_jpeg_bytes_for_upload(fpath), np.uint8), cv2.IMREAD_COLOR)
    assert decoded_atlas[430:560, 20:140, 2].mean() > 170
    assert decoded_atlas[260:480, 30:400].mean() > 95


def test_v11489_open_chat_masks_only_chat_box_and_preserves_lifeglobe(tmp_path):
    chat_frame = _make_base_hunting_frame()
    chat_frame[320, 16:348] = 230
    chat_frame[380, 16:348] = 20
    fpath = tmp_path / "chat_open.jpg"
    cv2.imwrite(str(fpath), chat_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

    out_bytes = github_sync._mask_jpeg_bytes_for_upload(fpath)
    up = cv2.imdecode(np.frombuffer(out_bytes, np.uint8), cv2.IMREAD_COLOR)
    assert float(up[255:402, 10:370].max()) < 15.0
    assert up[430:560, 20:140, 2].mean() > 170

    with patch.object(vision_judge, "_panel", return_value=False):
        cleaned, _, _ = vision_judge._masked_image(chat_frame, read_bar=lambda *_: None)
    assert int(cleaned[250:408, :380].max()) == 0
    assert cleaned[430:560, 20:140, 2].mean() > 170

    hi = cv2.resize(chat_frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
    hi_path = tmp_path / "chat_open_720p.jpg"
    cv2.imwrite(str(hi_path), hi, [cv2.IMWRITE_JPEG_QUALITY, 95])
    hi_up = cv2.imdecode(np.frombuffer(github_sync._mask_jpeg_bytes_for_upload(hi_path), np.uint8), cv2.IMREAD_COLOR)
    assert float(hi_up[320:500, 10:490].max()) < 15.0
    assert hi_up[538:700, 25:185, 2].mean() > 170


def test_v11489_upload_session_masks_open_chat_and_fails_closed_on_detector_error(tmp_path, monkeypatch):
    sess = tmp_path / "training" / "sessions" / "chat_sess_01"
    (sess / "frames").mkdir(parents=True)
    chat_frame = _make_base_hunting_frame()
    chat_frame[320, 16:348] = 230
    chat_frame[380, 16:348] = 20
    cv2.imwrite(str(sess / "frames" / "frame_00000000.jpg"), chat_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    (sess / "manifest.jsonl").write_text('{"frame":"frames/frame_00000000.jpg"}\n', encoding="utf-8")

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
        up = cv2.imdecode(np.frombuffer(zf.read("frames/frame_00000000.jpg"), np.uint8), cv2.IMREAD_COLOR)
    assert float(up[255:402, 10:370].max()) < 15.0
    assert up[430:560, 20:140, 2].mean() > 170

    def boom(_frame):
        raise RuntimeError("detector error")

    monkeypatch.setattr(demo_recording, "_chat", boom)
    hunt = _make_base_hunting_frame()
    fpath = tmp_path / "fail_closed.jpg"
    cv2.imwrite(str(fpath), hunt, [cv2.IMWRITE_JPEG_QUALITY, 95])
    fc_up = cv2.imdecode(np.frombuffer(github_sync._mask_jpeg_bytes_for_upload(fpath), np.uint8), cv2.IMREAD_COLOR)
    assert float(fc_up[255:402, 10:370].max()) < 15.0
    assert fc_up[430:560, 20:140, 2].mean() > 170

    bgra = np.zeros((576, 960, 4), dtype=np.uint8)
    out_bgra, changed_bgra = demo_recording.mask_chat_only_bgr(bgra, copy=True)
    assert changed_bgra is False and out_bgra.shape == (576, 960, 4)

