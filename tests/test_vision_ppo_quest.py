import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from play_runtime.vision_ppo_quest import QuestEvidence


class QuestTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "client.txt"
        self.path.touch()
        self.reader = QuestEvidence(self.path, 42)
        self.start = self.line("Quest Started: Hidden Road")
        self.done = self.line("Quest Completed: Hidden Road")

    def line(self, body, header="INFO Client 42", delta=0):
        now = datetime.now() + timedelta(seconds=delta)
        return f"{now:%Y/%m/%d %H:%M:%S} 123 af [{header}] : {body}\r\n".encode()

    def feed(self, data, t=1):
        with self.path.open("ab") as stream:
            stream.write(data)
        return self.reader.poll(t)

    def test_pair_and_replay(self):
        self.assertIsNone(self.feed(self.start))
        event = self.feed(self.done, 2)
        self.assertEqual(set(event), {"verified", "completed", "quest_id", "event_id"})
        for key in ("verified", "completed"):
            self.assertIs(event[key], True)
        for key in ("quest_id", "event_id"):
            self.assertRegex(event[key], r"^[a-f0-9]{64}$")
        self.assertIsNone(self.feed(self.start + self.done, 3))
        self.assertIsNone(self.reader.poll(4))

    def test_split(self):
        pair = self.line("퀘스트 시작: 비밀   길", "INFO KakaoClient 42")
        pair += self.line("퀘스트 완료: 비밀 길", "INFO KakaoClient 42")
        self.assertIsNone(self.feed(pair[:-3]))
        self.assertNotIn("비밀", repr(vars(self.reader)))
        self.assertTrue(self.feed(pair[-3:], 2))

    def test_history(self):
        self.path.write_bytes(self.start)
        self.reader = QuestEvidence(self.path, 42)
        self.assertIsNone(self.feed(self.done))

    def test_missing_pid_and_partial_history(self):
        self.reader = QuestEvidence(self.path, None)
        self.assertIsNone(self.feed(self.start + self.done))
        self.path.write_bytes(b"old")
        self.reader = QuestEvidence(self.path, 42)
        self.assertIsNone(self.feed(self.start + self.done))
        self.assertTrue(self.feed(self.start + self.done, 2))

    def test_missing_file_and_recovery(self):
        self.path.unlink()
        self.reader = QuestEvidence(self.path, 42)
        self.assertIsNone(self.reader.poll(1))
        self.assertIsNone(self.feed(self.start + self.done, 2))
        self.assertTrue(self.feed(self.start + self.done, 3))

    def test_rejected(self):
        for data in (self.done + self.start, self.start + self.done.replace(b"Road", b"road"),
                     self.start + self.done * 2, self.start * 2 + self.done,
                     self.start + self.done.replace(b"42]", b"43]"),
                     self.start + self.done.replace(b" 42]", b"]"),
                     self.start + self.done.replace(b"INFO", b"DEBUG"),
                     self.start + self.line("NPC: Quest Completed: Hidden Road"),
                     self.start + self.line("@Player: Quest Completed: Hidden Road"),
                     self.start + self.line("You have entered Hidden Road."),
                     self.start + self.line("Quest Completed: Hidden Road", delta=-120),
                     self.start + self.line("Quest Completed: Hidden Road", delta=60)):
            self.reader = QuestEvidence(self.path, 42)
            self.assertIsNone(self.feed(data))

    def test_reset(self):
        self.assertIsNone(self.feed(self.start))
        self.path.write_bytes(b"x" * 200 + b"\n" + self.done)
        self.assertIsNone(self.reader.poll(2))
        self.assertIsNone(self.feed(self.start, 3))
        self.path.rename(self.path.with_suffix(".old"))
        self.path.write_bytes(self.done)
        self.assertIsNone(self.reader.poll(4))
        self.assertTrue(self.feed(self.start + self.done, 5))

    def test_clock_and_overflow(self):
        self.assertIsNone(self.feed(self.start, 2))
        self.assertIsNone(self.feed(self.done, 1))
        self.assertIsNone(self.feed(self.start + b"x" * 200000 + b"\n" + self.done, 3))
