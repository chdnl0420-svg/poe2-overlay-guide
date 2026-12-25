import math
import os
import re
import unicodedata
from datetime import datetime
from hashlib import sha256
from pathlib import Path


_LIMIT = 65536
_RECORD = re.compile(
    r"(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d) (?:[A-Fa-f0-9]+ ){0,3}"
    r"\[INFO (?:KakaoClient|Client) ([1-9]\d*)\][ \t]+(?::[ \t]*)?"
    r"(Quest Started|Quest Completed|퀘스트 시작|퀘스트 완료):[ \t]*"
    r"([^:\r\n\[\]]{1,192})", re.ASCII
)


class QuestEvidence:
    def __init__(self, path, pid):
        self._path = Path(path)
        self._pid = str(pid) if type(pid) is int and pid > 0 else None
        self._identity = None
        self._last_t = -math.inf
        self._seen = set()
        self._reset()
        self._tail()

    def _reset(self):
        self._active = None
        self._since = datetime.now().replace(microsecond=0)
        self._latest = self._since

    def _tail(self):
        try:
            with self._path.open("rb", buffering=0) as stream:
                stat = os.fstat(stream.fileno())
                identity = stat.st_dev, stat.st_ino
                end = stat.st_size
                reset = (identity != self._identity or end < self._end
                         or end - self._offset > _LIMIT)
                if not reset:
                    stream.seek(self._end - self._width)
                    reset = sha256(stream.read(self._width)).digest() != self._guard
                if reset:
                    self._reset()
                    self._offset = end
                self._identity = identity
                self._end = end
                self._width = min(end, 256)
                stream.seek(end - self._width)
                suffix = stream.read(self._width)
                self._guard = sha256(suffix).digest()
                if reset:
                    self._skip = bool(suffix and not suffix.endswith(b"\n"))
                    return []
                stream.seek(self._offset)
                data = stream.read(end - self._offset)
                if len(data) != end - self._offset:
                    raise OSError
                *lines, partial = data.split(b"\n")
                self._offset = end - len(partial)
                if self._skip and lines:
                    self._skip = False
                    lines.pop(0)
                return lines
        except OSError:
            self._identity = None
            self._reset()
            return []

    def poll(self, t: float) -> None | dict:
        if not math.isfinite(t) or t < self._last_t:
            self._identity = None
            self._reset()
            return None
        self._last_t = t
        lines = self._tail()
        now = datetime.now()
        result = None
        for raw in lines:
            try:
                match = _RECORD.fullmatch(raw.removesuffix(b"\r").decode("utf-8"))
                if not match or match[2] != self._pid:
                    continue
                stamp = datetime.strptime(match[1], "%Y/%m/%d %H:%M:%S")
            except ValueError:
                continue
            if stamp < self._since or not 0 <= (now - stamp).total_seconds() <= 10:
                continue
            name = " ".join(unicodedata.normalize("NFC", match[4]).split())
            if not name or not name.isprintable():
                continue
            quest = sha256(name.encode()).hexdigest()
            if result or stamp < self._latest:
                self._reset()
                return None
            self._latest = stamp
            if match[3] in ("Quest Started", "퀘스트 시작"):
                if self._active:
                    self._reset()
                    return None
                self._active = quest
                continue
            if self._active != quest or quest in self._seen:
                self._reset()
                return None
            self._active = None
            self._seen.add(quest)
            event = sha256(f"{self._pid}/{quest}/{stamp}".encode()).hexdigest()
            result = dict(verified=True, completed=True, quest_id=quest, event_id=event)
        return result
