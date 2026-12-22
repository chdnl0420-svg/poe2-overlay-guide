import hashlib
import json

from play_runtime.learning_history import recordings, save_run, training


from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


class LearningHistoryTests(unittest.TestCase):
    def test_manifest_time_excludes_pauses_and_events(self):
        with TemporaryDirectory() as root:
            folder = Path(root) / "sessions" / "one"
            folder.mkdir(parents=True)
            (folder / "manifest.jsonl").write_text("".join(
                json.dumps(dict(segment=s, t=t)) + "\n"
                for s, t in [(0, 1), (0, 90001.75), (1, 91000), (1, 91000.5)]))
            (folder / "events.jsonl").write_text('{"t":999999}\n')
            durations = {}
            assert recordings(Path(root), durations=durations)[0][1] == "25:00:01"
            assert durations == {"one": 90001.25}

    def test_segments(self):
        folder_root = TemporaryDirectory()
        self.addCleanup(folder_root.cleanup)
        tmp_path = Path(folder_root.name)
        assert recordings(tmp_path) == []
        for name in ("old", "new"):
            folder = tmp_path / "sessions" / name
            folder.mkdir(parents=True)
            (folder / "manifest.jsonl").write_bytes(b'{"t":900}\ninvalid\n{"t":903}\n{"t":')
        (folder / "events.jsonl").write_bytes(b'{"t":901}\n')
        rows = recordings(tmp_path)
        assert len(rows) == 2
        assert {r[2:4] for r in rows} == {("2", "1"), ("2", "—")}
        assert all(r[1] == "00:00:03" for r in rows)


    def test_history(self):
        folder_root = TemporaryDirectory()
        self.addCleanup(folder_root.cleanup)
        tmp_path = Path(folder_root.name)
        assert training(tmp_path) == []
        metrics = tmp_path / "models" / "metrics.json"
        metrics.parent.mkdir()
        metrics.write_text('{"accuracy":0.75}')
        assert training(tmp_path)[0][5] == "75.0%"
        for reason in ("promoted", "insufficient", "cancelled", "checkpoint_error"):
            save_run(tmp_path, dict(reason=reason, new_samples=3, train_samples=25,
                                   validation_samples=7, accuracy=.8, teacher="private",
                                   promoted=reason == "promoted", checkpoint_saved=True))
        rows = training(tmp_path)
        assert [r[1] for r in rows] == ["실패", "취소", "자료 부족", "완료"]
        assert rows[-1][2:] == ("3", "25", "7", "80.0%", "예", "예")
        assert "private" not in (tmp_path / "training_history.jsonl").read_text()


    def test_checkpoint_summary(self):
        folder_root = TemporaryDirectory()
        self.addCleanup(folder_root.cleanup)
        tmp_path = Path(folder_root.name)
        payload = json.dumps(["gray16x12-v1", {}, {"a": 8}, {}, [[], []], [], [], {}]).encode()
        (tmp_path / "demo_checkpoint.json").write_bytes(hashlib.sha256(payload).hexdigest().encode() + b"\n" + payload)
        assert training(tmp_path)[0][3:5] == ("8", "2")
