import json
import os
from pathlib import Path
import shutil
import time
from uuid import uuid4


class DecisionJournal:
    def __init__(self, path):
        self.path = Path(path)
        self.waiting = self.path.with_suffix(".waiting.jsonl")
        self.draining = self.path.with_suffix(".draining.jsonl")
        self.pending = self.waiting.exists() or self.draining.exists()
        self.retry_at = 0.
        self.lock_events = 0
        self.flush()

    def _rotate(self):
        if self.path.exists() and self.path.stat().st_size >= 16 * 1024 * 1024:
            os.replace(self.path, self.path.with_suffix(".previous.jsonl"))

    def history_version(self):
        versions = []
        for path in (self.path, self.path.with_suffix(".previous.jsonl")):
            try:
                stat = path.stat()
            except FileNotFoundError:
                if path == self.path:
                    raise
                continue
            versions.append((path, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns))
        return versions

    @staticmethod
    def _read_snapshot(path):
        if os.name != "nt":
            return path.read_bytes()
        import _winapi
        import msvcrt
        share_read_write_delete = 1 | 2 | 4
        handle = _winapi.CreateFile(str(path), _winapi.GENERIC_READ, share_read_write_delete, 0,
                                    _winapi.OPEN_EXISTING, 0, 0)
        try:
            fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        except OSError:
            _winapi.CloseHandle(handle)
            raise
        with os.fdopen(fd, "rb") as source:
            return source.read()

    def newest_first(self, versions):
        for path, _, _, size, _ in versions:
            data = self._read_snapshot(path)
            if len(data) != size or (data and not data.endswith(b"\n")):
                raise ValueError("Incomplete decision journal")
            end = len(data) - 1
            while end > 0:
                start = data.rfind(b"\n", 0, end) + 1
                yield json.loads(data[start:end])
                end = start - 1

    def _defer(self):
        self.pending = True
        self.retry_at = time.monotonic() + .5
        self.lock_events += 1

    def append(self, record):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.pending:
            try:
                self._rotate()
                output = self.path.open("ab")
            except PermissionError:
                self._defer()
            else:
                with output:
                    output.write((json.dumps(record, allow_nan=False) + "\n").encode("utf8"))
                return
        with self.waiting.open("ab") as output:
            queued = dict(record, journal_row_id=uuid4().hex)
            output.write((json.dumps(queued, allow_nan=False) + "\n").encode("utf8"))
        self.flush()

    def replay(self, *consumers):
        seen = set()
        complete = True
        for path in (self.path.with_suffix(".previous.jsonl"), self.path, self.draining, self.waiting):
            try:
                with path.open("rb") as source:
                    for line in source:
                        try:
                            row = json.loads(line)
                        except ValueError:
                            continue
                        if not isinstance(row, dict):
                            continue
                        row_id = row.get("journal_row_id")
                        if isinstance(row_id, str):
                            if row_id in seen:
                                continue
                            seen.add(row_id)
                        for consume in consumers:
                            try:
                                consume(row)
                            except (KeyError, TypeError, ValueError, AttributeError):
                                continue
            except FileNotFoundError:
                continue
            except PermissionError:
                complete = False
        return complete

    def _commit_batch(self):
        with self.draining.open("rb") as batch, self.path.open("a+b") as source:
            length = os.fstat(batch.fileno()).st_size
            size = source.seek(0, os.SEEK_END)
            matches = size >= length
            if matches:
                source.seek(size - length)
                while chunk := batch.read(131072):
                    if source.read(len(chunk)) != chunk:
                        matches = False
                        break
        if not matches:
            self._rotate()
            temp = self.path.with_suffix(".merge.tmp")
            with temp.open("wb") as merged:
                if self.path.exists():
                    with self.path.open("rb") as source:
                        shutil.copyfileobj(source, merged)
                with self.draining.open("rb") as batch:
                    shutil.copyfileobj(batch, merged)
            os.replace(temp, self.path)
        self.draining.unlink()

    def flush(self, *, force=False):
        if not self.pending or (not force and time.monotonic() < self.retry_at):
            return
        try:
            while self.draining.exists() or self.waiting.exists():
                if not self.draining.exists():
                    os.replace(self.waiting, self.draining)
                self._commit_batch()
            self.pending = False
        except PermissionError:
            self._defer()
