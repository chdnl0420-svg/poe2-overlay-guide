import json
from threading import Event

import cv2
import numpy as np
import pytest

from play_runtime.demo_training import train


def record(root, name="one", count=60, constant=False):
    session = root / "sessions" / name
    (session / "frames").mkdir(parents=True)
    with (session / "manifest.jsonl").open("w", encoding="utf8") as stream:
        for i in reversed(range(count)):
            value = 20 + i // 2 + 170 * (i % 2)
            frame = f"frames/frame_{i}.jpg"
            assert cv2.imwrite(str(session / frame), np.full((24, 32), value, np.uint8))
            action = "move" if constant or i % 2 else "attack"
            print(json.dumps(dict(frame=frame, t=i, actions=[action])), file=stream)
    return session


def test_chronological_gap_and_global_duplicates(tmp_path):
    record(tmp_path)
    record(tmp_path, "copy")
    messages = []
    result = train(tmp_path, Event(), messages.append)
    assert messages and result["promoted"]
    assert (result["train_samples"], result["validation_samples"]) == (43, 12)
    assert result["accuracy"] == 1 and result["baseline_accuracy"] == .5
    models = tmp_path / "models"
    assert json.loads((models / "metrics.json").read_text()) == result
    with np.load(models / "demo_policy.npz", allow_pickle=False) as policy:
        assert policy["labels"].tolist() == ["attack", "move"]


def test_no_gain_preserves_both_files(tmp_path):
    record(tmp_path, constant=True)
    models = tmp_path / "models"
    models.mkdir()
    for name in ("demo_policy.npz", "metrics.json"):
        (models / name).write_bytes(b"old")
    result = train(tmp_path, Event(), lambda _: None)
    assert not result["promoted"]
    assert result["accuracy"] == result["baseline_accuracy"] == 1
    assert [p.read_bytes() for p in models.iterdir()] == [b"old"] * 2


def test_idle_and_escaping_paths_never_decoded(tmp_path, monkeypatch):
    session = record(tmp_path, count=1)
    frame = session / "frames/frame_0.jpg"
    (session.parent / "outside.jpg").write_bytes(frame.read_bytes())
    rows = [dict(t=0, frame="frames/frame_0.jpg", actions=[]),
            dict(t=1, frame="../outside.jpg", actions=["move"]),
            dict(t=2, frame=frame.as_posix(), actions=["move"])]
    (session / "manifest.jsonl").write_text("\n".join(map(json.dumps, rows)))
    monkeypatch.setattr(cv2, "imdecode", lambda *_: pytest.fail("unexpected decode"))
    result = train(tmp_path, Event(), lambda _: None)
    assert result["reason"] == "insufficient"
    assert not (tmp_path / "models").exists()


def test_cancel_from_callback(tmp_path):
    record(tmp_path)
    stop = Event()
    result = train(tmp_path, stop, lambda _: stop.set())
    assert result["reason"] == "cancelled"
    assert not (tmp_path / "models").exists()


def test_resume_without_recordings(tmp_path):
    import shutil
    first = record(tmp_path)
    run = lambda: train(tmp_path, Event(), lambda _: None)
    initial = run()
    assert initial["checkpoint_saved"] and initial["new_train_samples"] == 43
    shutil.rmtree(first)
    second = record(tmp_path, "two")
    for frame in (second / "frames").glob("*.jpg"):
        assert cv2.imwrite(str(frame), cv2.imread(str(frame), 0) + 35)
    resumed = run()
    assert resumed["train_samples"] == 86 and resumed["new_train_samples"] == 43
    assert resumed["validation_samples"] == 24 and resumed["promoted"]
    repeat = run()
    assert repeat["new_samples"] == 0
    assert repeat["validation_samples"] == resumed["validation_samples"]
    assert repeat["train_samples"] == resumed["train_samples"]


def test_failed_candidate_and_corrupt_checkpoint(tmp_path):
    record(tmp_path, constant=True)
    run = lambda: train(tmp_path, Event(), lambda _: None)
    result = run()
    assert result["checkpoint_saved"] and not result["promoted"]
    assert run()["new_samples"] == 0
    path = tmp_path / "demo_checkpoint.json"
    path.write_bytes(b"broken")
    assert run()["reason"] == "checkpoint_error"
    assert path.read_bytes() == b"broken"


def test_insufficient_and_legacy(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    policy = models / "demo_policy.npz"
    policy.write_bytes(b"legacy")
    record(tmp_path, count=15)
    result = train(tmp_path, Event(), lambda _: None)
    assert result["legacy_only"] and result["reason"] == "insufficient"
    assert result["checkpoint_saved"] and policy.read_bytes() == b"legacy"


def test_teacher_reaches_late_pickup_with_combat_context(tmp_path, monkeypatch):
    from play_runtime import demo_teacher, demo_training

    captured = []

    def examples(root, check, status, timelines, *args):
        for session in ("a", "b"):
            rows = []
            timelines.append(rows)
            for i in range(1000):
                label = "move_up"
                if session == "b":
                    label = {885: "mouse_right", 900: "mouse_left", 901: "mouse_left"}.get(i, label)
                x = np.zeros(192)
                rows.append((i / 10, root / session / str(i), b"digest", label, x, [.5, .5]))
                yield False, label, x

    def weights(root, timelines, *args):
        captured.extend(timelines)
        return []

    real_weights = demo_teacher.weights
    monkeypatch.setattr(demo_training, "_examples", examples)
    monkeypatch.setattr(demo_teacher, "weights", weights)
    result = train(tmp_path, Event(), lambda _: None, api_teacher=True)
    assert result["new_train_samples"] == 2000
    assert sum(len(rows) - 2 for rows in captured) <= 100
    paths = [row[1] for rows in captured for row in rows]
    assert len(paths) == len(set(paths))
    assert paths[0].parent.name == "a" and paths[-1].parent.name == "b"
    assert all(len({row[1].parent for row in rows}) == 1 for rows in captured)
    pickup, = [rows for rows in captured if any(row[3] == "mouse_left" for row in rows)]
    assert [row[0] for row in pickup] == [88.1, 88.5, 88.9, 89.6, 90, 90.4]

    def judge(run, category, images):
        run.last = dict(enemy="unknown", event="unknown", hp_before=None,
                        hp_current=None, hp_after=None)
        if category == "attack":
            run.last["enemy"] = "same_bar_lower"
        elif category == "left click":
            run.last.update(event="probable_pickup", kind="currency", ground="Exalted Orb",
                            clicked="Exalted Orb", received=None)
        return demo_teacher._weight(demo_teacher.score(run.last))

    monkeypatch.setattr("trade_price.TradePriceClient", object)
    monkeypatch.setattr(demo_teacher, "api_key", lambda: "mock")
    monkeypatch.setattr(demo_teacher.Run, "judge", judge)
    monkeypatch.setattr(demo_teacher, "_crop", lambda root, s: str(s[1]).encode())
    monkeypatch.setattr(demo_teacher, "_bonus", lambda client, item: 150)
    report = {}
    values = {label: w for label, _, w in real_weights(
        tmp_path, captured, report, lambda: None, str)}
    assert values["mouse_right"] == pytest.approx(1.4)
    assert values["mouse_left"] == pytest.approx(2.2)
    assert report["teacher"]["probable_pickups"] == 1
    assert not report["teacher"].get("pickups")


def test_teacher_mass_resumes_once(tmp_path, monkeypatch):
    from play_runtime import demo_teacher
    record(tmp_path)
    calls = []

    def weights(root, timelines, *args):
        calls.append(1)
        _, _, _, label, x, cursor = timelines[0][0]
        assert cursor is None
        yield label, x, 1.1

    monkeypatch.setattr(demo_teacher, "weights", weights)
    for _ in range(2):
        result = train(tmp_path, Event(), lambda _: None, api_teacher=True)
        assert result["train_samples"] == 43
        with np.load(tmp_path / "models" / "demo_policy.npz") as policy:
            expected = (sum(range(20, 42)) + 2) / 22.1 / 255
            np.testing.assert_allclose(policy["centroids"][0], expected)
    assert calls == [1]
