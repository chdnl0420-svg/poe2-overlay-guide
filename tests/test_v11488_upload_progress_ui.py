import http.client
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from PySide6 import QtWidgets

from play_runtime import github_sync
from play_runtime import learning_page as lp


def _qt_app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_v11488_upload_progress_ui_states_and_reset_on_new_recording(tmp_path, monkeypatch):
    _qt_app()
    root = tmp_path / "training"
    root.mkdir(parents=True)
    page = lp.LearningPage(lambda: False, root)
    try:
        for attr in ("sync_connect_btn", "sync_upload_btn", "sync_download_btn", "_sync_state_pill"):
            assert not getattr(page, attr).isVisible()
        assert not page._upload_box.isVisible()
        assert page._upload_box.findChildren(QtWidgets.QPushButton) == []

        page._on_upload_progress({"phase": "idle", "sent_bytes": 0, "total_bytes": 0, "percent": 0.0})
        assert not page._upload_box.isVisible()

        page._on_upload_progress({
            "phase": "packaging",
            "session_index": 1,
            "session_total": 2,
            "sent_bytes": 0,
            "total_bytes": 20 * 1024 * 1024,
            "percent": 8.0,
        })
        assert page._upload_box.isVisibleTo(page)
        assert page._upload_state_pill.text() == "전송 준비 8%"
        assert page._upload_progress_bar.value() == 8

        page._on_upload_progress({
            "phase": "uploading",
            "session_index": 1,
            "session_total": 2,
            "sent_bytes": int(18.4 * 1024 * 1024),
            "total_bytes": int(34.2 * 1024 * 1024),
            "percent": 54.0,
        })
        assert page._upload_state_pill.text() == "전송 중 54%"
        assert "1/2 · 18.4 / 34.2 MB" in page._upload_status_label.text()
        assert page._upload_progress_bar.value() == 54

        page._on_upload_progress({
            "phase": "done",
            "session_index": 2,
            "session_total": 2,
            "sent_bytes": int(34.2 * 1024 * 1024),
            "total_bytes": int(34.2 * 1024 * 1024),
            "percent": 100.0,
        })
        assert page._upload_state_pill.text() == "✔ 전송 완료"
        assert "총 34.2 MB" in page._upload_status_label.text()
        assert "앱을 종료해도 됩니다" in page._upload_status_label.text()
        assert page._upload_progress_bar.value() == 100

        page._on_upload_progress({"phase": "idle", "sent_bytes": 0, "total_bytes": 0, "percent": 0.0})
        assert page._upload_box.isVisibleTo(page)
        assert page._upload_state_pill.text() == "✔ 전송 완료"

        page._on_upload_progress({"phase": "backoff", "sent_bytes": 0, "total_bytes": 0, "percent": 0.0})
        assert page._upload_state_pill.text() == "자동 재시도 대기"

        fake_rec = Mock()
        fake_rec.status.return_value = {"running": True, "stage": "focus", "frames": 0, "events": 0, "recorded_seconds": 0.0, "active_seconds": 0.0}
        monkeypatch.setattr(page, "_refresh_history", lambda *a, **kw: None)
        monkeypatch.setattr("play_runtime.demo_recording.DemoRecorder", Mock(return_value=fake_rec))
        old_seq = page._upload_job_seq
        page._start()
        assert not page._upload_box.isVisible()
        assert page._upload_progress_bar.value() == 0
        assert page._upload_job_seq > old_seq
        page._on_upload_progress({"phase": "uploading", "job_seq": old_seq, "sent_bytes": 100, "total_bytes": 100, "percent": 100.0})
        page._on_upload_progress({"phase": "done", "job_seq": old_seq, "sent_bytes": 100, "total_bytes": 100, "percent": 100.0})
        assert not page._upload_box.isVisible()
        page._recording = False
        page.timer.stop()
        page._on_upload_progress({"phase": "error", "job_seq": page._upload_job_seq, "reason": "no_token", "sent_bytes": 0, "total_bytes": 0, "percent": 0.0})
        assert page._upload_state_pill.text() == "동기화 인증 대기"
    finally:
        page.shutdown()
        page.deleteLater()
        _qt_app().processEvents()


def test_v11488_64kb_chunk_streaming_upload_monotonic_progress_and_resilience(tmp_path, monkeypatch):
    sess = tmp_path / "training" / "sessions" / "stream_sess_01"
    (sess / "frames").mkdir(parents=True)
    rng = np.random.default_rng(7)
    for i in range(6):
        (sess / "frames" / f"frame_{i:08d}.jpg").write_bytes(rng.bytes(45000))
    (sess / "manifest.jsonl").write_text('{"frame":"frames/frame_00000000.jpg"}\n', encoding="utf-8")

    monkeypatch.setattr(
        github_sync,
        "_get_or_create_release",
        lambda repo, tag, token, cache_path=None: {
            "upload_url": "https://uploads.github.com/repos/x/y/releases/1/assets{?name}",
            "assets": [],
        },
    )

    sent_chunks = []
    req_headers = {}

    class FakeResp:
        status = 201

        def getheaders(self):
            return [("Content-Type", "application/json")]

        def read(self):
            return b'{"id": 9, "name": "rec.zip"}'

    class FakeHTTPS:
        def __init__(self, host, timeout=30.0):
            self.host = host
            self.timeout = timeout

        def putrequest(self, method, path):
            req_headers["method"] = method
            req_headers["path"] = path

        def putheader(self, k, v):
            req_headers[k] = v

        def endheaders(self):
            pass

        def send(self, chunk):
            sent_chunks.append(bytes(chunk))

        def getresponse(self):
            return FakeResp()

        def close(self):
            pass

    monkeypatch.setattr(http.client, "HTTPSConnection", FakeHTTPS)

    events = []

    def noisy_cb(info):
        events.append(info)
        if len(events) == 3:
            raise RuntimeError("ui glitch should not abort upload")

    res = github_sync.upload_recording_session(sess, token="tok", progress_cb=noisy_cb)
    assert res["uploaded"] is True
    assert (sess / ".uploaded_github.json").is_file()
    total_streamed = sum(len(c) for c in sent_chunks)
    assert total_streamed == int(req_headers["Content-Length"])
    assert total_streamed == res["zip_bytes"]
    assert len(sent_chunks) >= 3
    assert all(len(c) == 65536 for c in sent_chunks[:-1])

    phases = [e["phase"] for e in events]
    assert phases[0] == "packaging"
    assert "uploading" in phases
    assert phases[-1] == "done" and events[-1]["percent"] == 100.0
    pcts = [e["percent"] for e in events]
    assert pcts == sorted(pcts)


def test_v11488_upload_pending_recordings_multi_session_and_idle_progress(tmp_path, monkeypatch):
    root = tmp_path / "training"
    (root / "sessions").mkdir(parents=True)

    idle_events = []
    empty_res = github_sync.upload_pending_recordings(root, token="tok", progress_cb=idle_events.append)
    assert empty_res["uploaded"] == 0
    assert idle_events and idle_events[-1]["phase"] == "idle"

    for sname in ("s1", "s2"):
        sdir = root / "sessions" / sname
        (sdir / "frames").mkdir(parents=True)
        (sdir / "frames" / "frame_00000000.jpg").write_bytes(b"fake_jpg_payload_" * 1000)
        (sdir / "manifest.jsonl").write_text('{"frame":"frames/frame_00000000.jpg"}\n', encoding="utf-8")

    def fake_request_bytes(url, *, method="GET", token="", data=None, accept="", content_type=None, timeout=30.0, extra_headers=None, return_meta=False):
        if "/releases/tags/recordings-inbox" in url:
            return (200, json.dumps({"upload_url": "https://uploads.github.com/r/1/assets{?name}", "assets": []}).encode(), {})
        return (201, b'{"id": 1}', {})

    monkeypatch.setattr(github_sync, "_request_bytes", fake_request_bytes)
    multi_events = []
    res = github_sync.upload_pending_recordings(root, token="tok", progress_cb=multi_events.append)
    assert res["uploaded"] == 2 and res["errors"] == 0
    assert multi_events[0]["phase"] == "packaging"
    assert multi_events[-1]["phase"] == "done" and multi_events[-1]["percent"] == 100.0
    assert any(e.get("session_index") == 2 and e.get("session_total") == 2 for e in multi_events)
    assert sum(1 for e in multi_events if e.get("phase") == "done") == 1
    pcts = [e["percent"] for e in multi_events]
    assert pcts == sorted(pcts)


def test_v11488_stream_https_security_headers_retry_and_multi_session_real_stream(tmp_path, monkeypatch):
    payload_zip = tmp_path / "dummy.zip"
    payload_zip.write_bytes(b"zipdata" * 20000)
    stream = github_sync._ChunkedUploadStream(payload_zip, payload_zip.stat().st_size)

    with pytest.raises(ValueError):
        github_sync._stream_https_upload(
            "http://uploads.github.com/repos/x/y/releases/1/assets?name=a.zip",
            method="POST",
            headers={"Authorization": "Bearer secret"},
            stream=stream,
            timeout=10.0,
        )

    class RedirectResp:
        def __init__(self, status, loc):
            self.status = status
            self._loc = loc

        def getheaders(self):
            return [("Location", self._loc), ("Retry-After", "12")]

        def read(self):
            return b"redirect"

    class FakeRedirectHTTPS:
        def __init__(self, host, timeout=30.0):
            pass

        def putrequest(self, method, path):
            pass

        def putheader(self, k, v):
            pass

        def endheaders(self):
            pass

        def send(self, chunk):
            pass

        def getresponse(self):
            return RedirectResp(307, "https://evil.example.com/steal")

        def close(self):
            pass

    monkeypatch.setattr(http.client, "HTTPSConnection", FakeRedirectHTTPS)
    with pytest.raises(RuntimeError) as exc_info:
        github_sync._stream_https_upload(
            "https://uploads.github.com/repos/x/y/releases/1/assets?name=a.zip",
            method="POST",
            headers={"Authorization": "Bearer secret"},
            stream=stream,
            timeout=10.0,
        )
    assert exc_info.value.headers.get("retry-after") == "12"
    assert exc_info.value.headers.get("Retry-After") == "12"

    attempts = {"n": 0}

    class RetryThenOkHTTPS:
        def __init__(self, host, timeout=30.0):
            pass

        def putrequest(self, method, path):
            pass

        def putheader(self, k, v):
            pass

        def endheaders(self):
            pass

        def send(self, chunk):
            pass

        def getresponse(self):
            attempts["n"] += 1

            class R:
                status = 502 if attempts["n"] == 1 else 201

                def getheaders(self):
                    return [("x-ratelimit-remaining", "500")]

                def read(self):
                    return b'{"id": 1}'

            return R()

        def close(self):
            pass

    monkeypatch.setattr(http.client, "HTTPSConnection", RetryThenOkHTTPS)
    seen_sent = []
    retry_stream = github_sync._ChunkedUploadStream(
        payload_zip,
        payload_zip.stat().st_size,
        on_chunk=lambda s, t: seen_sent.append((s, t)),
    )
    with pytest.raises(RuntimeError):
        github_sync._guarded_request(
            "https://uploads.github.com/repos/x/y/releases/1/assets?name=a.zip",
            method="POST",
            token="tok",
            data=retry_stream,
            timeout=10.0,
        )
    status, _, _ = github_sync._guarded_request(
        "https://uploads.github.com/repos/x/y/releases/1/assets?name=a.zip",
        method="POST",
        token="tok",
        data=retry_stream,
        timeout=10.0,
    )
    assert status == 201 and attempts["n"] == 2
    assert all(s <= t for s, t in seen_sent)
    assert seen_sent[-1][0] == seen_sent[-1][1]

    root = tmp_path / "batch_root"
    (root / "sessions").mkdir(parents=True)
    for i in range(9):
        sdir = root / "sessions" / f"s{i:02d}"
        (sdir / "frames").mkdir(parents=True)
        (sdir / "frames" / "frame_00000000.jpg").write_bytes(b"tiny")
        (sdir / "manifest.jsonl").write_text('{"frame":"frames/frame_00000000.jpg"}\n', encoding="utf-8")

    monkeypatch.setattr(
        github_sync,
        "_get_or_create_release",
        lambda repo, tag, token, cache_path=None: {
            "upload_url": "https://uploads.github.com/repos/x/y/releases/1/assets{?name}",
            "assets": [],
        },
    )

    class OkHTTPS:
        def __init__(self, host, timeout=30.0):
            pass

        def putrequest(self, method, path):
            pass

        def putheader(self, k, v):
            pass

        def endheaders(self):
            pass

        def send(self, chunk):
            pass

        def getresponse(self):
            class R:
                status = 201

                def getheaders(self):
                    return [("Content-Type", "application/json")]

                def read(self):
                    return b'{"id": 2}'

            return R()

        def close(self):
            pass

    monkeypatch.setattr(http.client, "HTTPSConnection", OkHTTPS)
    evts = []
    batch_res = github_sync.upload_pending_recordings(root, token="tok", progress_cb=evts.append)
    assert batch_res["uploaded"] == 9
    pcts = [e["percent"] for e in evts]
    assert pcts == sorted(pcts)
    assert all(e["sent_bytes"] <= e["total_bytes"] for e in evts)
    assert sum(1 for e in evts if e["phase"] == "done") == 1
