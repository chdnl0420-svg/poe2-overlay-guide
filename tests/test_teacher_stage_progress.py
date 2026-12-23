import json
import os
import threading
from unittest.mock import Mock, patch

from play_runtime import vision_exam_v2 as exam_v2
from play_runtime import vision_teacher as vt


def _make_teacher_session(root, name, mtime=100, frames=3, action_indices=(1,)):
    folder = root / "sessions" / str(name)
    (folder / "frames").mkdir(parents=True)
    manifest = folder / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as stream:
        for i in range(frames):
            rel = f"frames/frame_{i:08d}.jpg"
            (folder / rel).write_bytes(f"{name}-{i}".encode("ascii"))
            row = {
                "frame": rel,
                "t": i * 0.4,
                "cursor": [0.55, 0.5],
                "actions": ["mouse_left"] if i in action_indices else [],
            }
            stream.write(json.dumps(row) + "\n")
    os.utime(manifest, (mtime, mtime))
    return folder


def _make_exam_session(root, name, events=(2, 10, 20, 35)):
    folder = root / "sessions" / str(name)
    (folder / "frames").mkdir(parents=True)
    with (folder / "manifest.jsonl").open("w", encoding="utf-8") as stream:
        for i in range(40):
            rel = f"frames/{i}.jpg"
            (folder / rel).write_bytes(f"{name}-{i}".encode("ascii"))
            actions = ["dodge"] if i in events else []
            stream.write(json.dumps({"t": i / 10, "actions": actions, "frame": rel}) + "\n")
    return folder


def _ok_reply():
    row = {
        "hp_before": None,
        "hp_current": None,
        "hp_after": None,
        "enemy": "unknown",
        "event": "objective",
    }
    part = {"type": "output_text", "text": json.dumps(row)}
    return {
        "status": "completed",
        "usage": {"input_tokens": 10, "output_tokens": 5},
        "output": [{"status": "completed", "type": "message", "role": "assistant", "content": [part]}],
    }


def test_exam_v2_prepare_progress_start_bounded_rate_and_final(tmp_path):
    root = tmp_path.resolve()
    for i in range(12):
        _make_exam_session(root, f"s{i:02d}")
    messages = []
    ticks = iter([0.0] + [0.05 * i for i in range(1, 200)])
    with patch.object(exam_v2.time, "monotonic", side_effect=lambda: next(ticks)):
        exam_v2.prepare(root, on_status=messages.append)
    assert messages[0] == "시험 분리 0/12세션"
    assert messages[-1] == "시험 분리 12/12세션"
    assert len(messages) < 12
    assert all(m.startswith("시험 분리 ") and m.endswith("/12세션") for m in messages)
    assert all("%" not in m and "·" not in m for m in messages)
    status_file = json.loads((root / "vision_exam_v2" / "status.json").read_bytes())
    assert status_file["expected"] == 0
    assert status_file["ready"] is False


def test_exam_v2_prepare_stops_early_and_never_pretends_completed_m(tmp_path):
    root = tmp_path.resolve()
    exam_v2.prepare(root)
    for i in range(5):
        _make_exam_session(root, f"fresh_{i}")
    messages = []
    with patch.object(exam_v2, "REQUIRED", 2):
        held = exam_v2.prepare(root, on_status=messages.append)
    assert held
    assert messages[0] == "시험 분리 0/5세션"
    assert messages[-1] == "시험 분리 2/5세션"
    assert "시험 분리 5/5세션" not in messages
    assert all("%" not in m for m in messages)
    selection = json.loads((root / "vision_exam_v2" / "selection.json").read_bytes())["state"]
    assert len(selection["seen"]) == 2
    again = []
    with patch.object(exam_v2, "REQUIRED", 2):
        exam_v2.prepare(root, on_status=again.append)
    assert again == []


def test_exam_v2_prepare_one_arg_and_cancel_check(tmp_path):
    root = tmp_path.resolve()
    for i in range(4):
        _make_exam_session(root, f"c{i}")
    messages = []
    calls = {"n": 0}

    class _Cancel(Exception):
        pass

    def check():
        calls["n"] += 1
        if calls["n"] >= 3:
            raise _Cancel

    try:
        exam_v2.prepare(root, on_status=messages.append, check=check)
    except _Cancel:
        pass
    else:
        raise AssertionError("expected cancel")
    assert messages == ["시험 분리 0/4세션"]
    assert not (root / "vision_exam_v2" / "selection.json").exists()
    assert exam_v2.prepare(root) == set()
    assert (root / "vision_exam_v2" / "selection.json").exists()


def test_grade_stage_order_and_only_reports_completed_api_grade(tmp_path):
    root = tmp_path.resolve()
    for n in range(3):
        _make_teacher_session(root, n, mtime=100 + n)
    messages = []
    seen_during_request = []

    def fake_request(key, category, images):
        seen_during_request.append(list(messages))
        return _ok_reply()

    with patch.object(vt.demo_teacher, "api_key", return_value="sk-live-secret-999"), \
            patch.object(vt.demo_teacher, "_crop", side_effect=lambda r, s: s[2]), \
            patch.object(vt.demo_teacher, "_request", side_effect=fake_request):
        report = vt.grade(root, threading.Event(), messages.append)

    assert report["graded"] == 1
    assert not report.get("failed")
    assert len(seen_during_request) == 1
    assert "API 채점 1/100 (상한)" not in seen_during_request[0]
    assert "API 채점 1/100" not in seen_during_request[0]
    assert messages[0] == "학습 자료 확인 중"
    assert messages[1] == "시험 분리 준비 중"
    assert messages[2] == "시험 분리 0/3세션"
    assert "시험 분리 3/3세션" in messages
    assert "API 채점 준비 중" in messages
    assert "API 채점 1/100 (상한)" in messages
    assert "채점 가중치 저장 중" in messages
    assert "경제 보상 반영 중" in messages
    assert messages.index("학습 자료 확인 중") < messages.index("시험 분리 준비 중")
    assert messages.index("시험 분리 준비 중") < messages.index("시험 분리 0/3세션")
    assert messages.index("시험 분리 3/3세션") < messages.index("API 채점 준비 중")
    assert messages.index("API 채점 준비 중") < messages.index("API 채점 1/100 (상한)")
    assert messages.index("API 채점 1/100 (상한)") < messages.index("채점 가중치 저장 중")
    assert messages.index("채점 가중치 저장 중") < messages.index("경제 보상 반영 중")
    assert all("%" not in m and "·" not in m for m in messages)
    assert all("sk-live-secret-999" not in m for m in messages)


def test_grade_cached_items_excluded_from_graded_n_and_separated(tmp_path):
    root = tmp_path.resolve()
    _make_teacher_session(root, "s0", mtime=100, frames=5, action_indices=(1, 2))
    _make_teacher_session(root, "s1", mtime=101, frames=3, action_indices=(1,))
    first_messages = []
    with patch.object(vt.demo_teacher, "api_key", return_value="mock-key"), \
            patch.object(vt.demo_teacher, "_crop", side_effect=lambda r, s: s[2]), \
            patch.object(vt.demo_teacher, "_request", return_value=_ok_reply()) as req1:
        r1 = vt.grade(root, threading.Event(), first_messages.append)
    assert r1["graded"] == 2
    assert req1.call_count == 2
    assert "API 채점 1/100 (상한)" in first_messages
    assert "API 채점 2/100 (상한)" in first_messages

    cache_path = root / "demo_teacher_v1.json"
    cache = json.loads(cache_path.read_bytes())
    assert len(cache) == 2
    first_key = next(iter(cache))
    cache_path.write_text(json.dumps({first_key: cache[first_key]}), encoding="utf-8")

    mixed_messages = []
    with patch.object(vt.demo_teacher, "api_key", return_value="mock-key"), \
            patch.object(vt.demo_teacher, "_crop", side_effect=lambda r, s: s[2]), \
            patch.object(vt.demo_teacher, "_request", return_value=_ok_reply()) as req2:
        r2 = vt.grade(root, threading.Event(), mixed_messages.append)
    assert r2["cached"] == 1
    assert r2["graded"] == 1
    assert req2.call_count == 1
    assert "API 채점 1/100 (상한) 캐시 1" in mixed_messages
    assert not any(m.startswith("API 채점 2/100") for m in mixed_messages)

    cached_only_messages = []
    with patch.object(vt.demo_teacher, "api_key", return_value="mock-key"), \
            patch.object(vt.demo_teacher, "_crop", side_effect=lambda r, s: s[2]), \
            patch.object(vt.demo_teacher, "_request", return_value=_ok_reply()) as req3:
        r3 = vt.grade(root, threading.Event(), cached_only_messages.append)
    assert r3["cached"] == 2
    assert r3["graded"] == 0
    req3.assert_not_called()
    assert "API 채점 0/100 (상한) 캐시 2" in cached_only_messages
    assert not any(m.startswith("API 채점 1/100") or m.startswith("API 채점 2/100") for m in cached_only_messages)


def test_grade_failed_api_never_reports_success_and_no_secret_leak(tmp_path):
    root = tmp_path.resolve()
    _make_teacher_session(root, "s0", mtime=100, frames=5, action_indices=(1, 2))
    _make_teacher_session(root, "s1", mtime=101, frames=3, action_indices=(1,))
    messages = []

    def fail_on_first(key, category, images):
        raise RuntimeError("Authorization: Bearer sk-very-secret-12345")

    with patch.object(vt.demo_teacher, "api_key", return_value="sk-very-secret-12345"), \
            patch.object(vt.demo_teacher, "_crop", side_effect=lambda r, s: s[2]), \
            patch.object(vt.demo_teacher, "_request", side_effect=fail_on_first):
        report = vt.grade(root, threading.Event(), messages.append)
    assert report.get("failed") is True
    assert report["graded"] == 0
    assert "API 채점 0/100 (상한) 실패 1" in messages
    assert not any(m.startswith("API 채점 1/100") for m in messages)
    assert all("sk-very-secret-12345" not in m and "Bearer" not in m for m in messages)

    messages2 = []
    responses = iter([_ok_reply(), RuntimeError("Bearer sk-second-secret")])

    def second_fails(key, category, images):
        nxt = next(responses)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    with patch.object(vt.demo_teacher, "api_key", return_value="sk-second-secret"), \
            patch.object(vt.demo_teacher, "_crop", side_effect=lambda r, s: s[2]), \
            patch.object(vt.demo_teacher, "_request", side_effect=second_fails):
        report2 = vt.grade(root, threading.Event(), messages2.append)
    assert report2.get("failed") is True
    assert report2["graded"] == 1
    assert "API 채점 1/100 (상한)" in messages2
    assert "API 채점 1/100 (상한) 실패 1" in messages2
    assert not any(m.startswith("API 채점 2/100") for m in messages2)
    assert all("sk-second-secret" not in m and "Bearer" not in m for m in messages2)


def test_grade_emits_after_last_even_when_weights_skips_trailing_check(tmp_path):
    root = tmp_path.resolve()
    _make_teacher_session(root, "s0", mtime=100)
    messages = []

    def fake_weights(r, timelines, result, check, status):
        status("OpenAI 채점 · 9/100")
        result["teacher"] = dict(result["teacher"], graded=2, cached=0, attempts=2)
        yield ("mouse_left", "a" * 64, 1.2)

    with patch("runpy.run_path", return_value={"prepare": lambda r: set()}), \
            patch.object(vt.demo_teacher, "weights", side_effect=fake_weights):
        report = vt.grade(root, threading.Event(), messages.append)
    assert report["graded"] == 2
    assert "API 채점 2/100 (상한)" in messages
    assert not any("9/100" in m for m in messages)


def test_grade_no_key_no_callback_cancel_mock_prepare_and_fallback(tmp_path):
    root = tmp_path.resolve()
    _make_teacher_session(root, "s0", mtime=100)

    messages = []
    with patch.object(vt.demo_teacher, "api_key", return_value=""), \
            patch.object(vt.demo_teacher, "_request") as req:
        report = vt.grade(root, threading.Event(), messages.append)
    req.assert_not_called()
    assert not report.get("failed")
    assert "학습 자료 확인 중" in messages
    assert "시험 분리 준비 중" in messages
    assert "API 채점 준비 중" in messages
    assert "API 키 없음 로컬 학습만 진행" in messages
    assert "채점 가중치 저장 중" in messages
    assert "경제 보상 반영 중" in messages
    assert not any(m.startswith("API 채점 1/100") or m.startswith("API 채점 0/100") for m in messages)

    with patch.object(vt.demo_teacher, "api_key", return_value=""):
        report_no_cb = vt.grade(root, threading.Event(), None)
    assert not report_no_cb.get("failed")

    cancel = threading.Event()
    cancel.set()
    cancel_msgs = []
    with patch.object(vt.demo_teacher, "api_key", return_value="mock") as key_mock:
        report_cancel = vt.grade(root, cancel, cancel_msgs.append)
    assert report_cancel.get("cancelled") is True
    assert cancel_msgs == []
    key_mock.assert_not_called()

    root2 = (tmp_path / "cancel_in_prepare").resolve()
    for i in range(3):
        _make_exam_session(root2, f"p{i}")
    cancel2 = threading.Event()
    mid_msgs = []

    def cancel_on_split(msg):
        mid_msgs.append(msg)
        if msg == "시험 분리 0/3세션":
            cancel2.set()

    with patch.object(vt.demo_teacher, "api_key", return_value="mock") as key_mock2:
        report_mid = vt.grade(root2, cancel2, cancel_on_split)
    assert report_mid.get("cancelled") is True
    assert "시험 분리 0/3세션" in mid_msgs
    assert "API 채점 준비 중" not in mid_msgs
    assert "채점 가중치 저장 중" not in mid_msgs
    assert "경제 보상 반영 중" not in mid_msgs
    key_mock2.assert_not_called()

    mock_prepare = Mock(return_value=set())
    with patch("runpy.run_path", return_value={"prepare": mock_prepare}), \
            patch.object(vt.demo_teacher, "api_key", return_value=""):
        vt.grade(root, threading.Event(), lambda m: None)
    mock_prepare.assert_called_once_with(root)

    fail_msgs = []
    with patch("runpy.run_path", return_value={"prepare": Mock(side_effect=ValueError("sk-fail-secret"))}), \
            patch.object(vt.demo_teacher, "api_key", return_value="mock") as key_mock3:
        report_fail = vt.grade(root, threading.Event(), fail_msgs.append)
    assert report_fail.get("failed") is True
    key_mock3.assert_not_called()
    assert "채점 가중치 저장 중" not in fail_msgs
    assert "경제 보상 반영 중" not in fail_msgs
    assert all("sk-fail-secret" not in m for m in fail_msgs)
