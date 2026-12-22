"""Caller-side BGR preview publication with batched background eviction."""

import os
import re
import stat
import tempfile
import threading
import time
from collections import Counter
from contextlib import contextmanager
from itertools import cycle
from pathlib import Path

import cv2


_NAME = re.compile(r"live_([0-9]+)_([0-9]+)\.jpg")


def _plain(info, kind):
    return kind(info.st_mode) and not (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


_preview_slots = cycle(range(8))


def debug_game_frame(base, frame):
    """Expose cached JPEGs to older readers without changing capture metadata."""
    if not isinstance(frame, dict) or not frame.get("path"):
        return frame
    try:
        base = Path(base).absolute()
        source = Path(frame["path"])
        cache = base / "live_capture_cache"
        if source.parent != cache or not _NAME.fullmatch(source.name):
            return frame
        if ".." in base.parts:
            return frame
        # Rebuild from the trusted root even on case-insensitive platforms.
        source = cache / source.name
        for directory in (*reversed(cache.parents), cache):
            if not _plain(directory.lstat(), stat.S_ISDIR):
                return frame
        if not _plain(source.lstat(), stat.S_ISREG):
            return frame
        data = source.read_bytes()
        output = base / "reflex_live_frames"
        try:
            output.mkdir()
        except FileExistsError:
            pass
        if not _plain(output.lstat(), stat.S_ISDIR):
            return frame
        target = output / f"wgc_preview_{next(_preview_slots)}.jpg"
        try:
            if not _plain(target.lstat(), stat.S_ISREG):
                return frame
        except FileNotFoundError:
            pass
        temp = tempfile.NamedTemporaryFile(dir=output, delete=False)
        try:
            with temp:
                temp.write(data)
            os.replace(temp.name, target)
        except BaseException:
            Path(temp.name).unlink(missing_ok=True)
            raise
        return dict(frame, path=str(target))
    except (OSError, ValueError, TypeError):
        return frame


class FrameCache:
    def __init__(self, root, max_bytes=256*1024*1024):
        self.root = Path(root).absolute()
        if self.root.name != "live_capture_cache":
            raise ValueError("Expected a dedicated live_capture_cache directory")
        self.max_bytes = max_bytes
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._published = {}
        self._pins = Counter()
        self._latest = None
        self._dirty = True
        self._paused = False

    def stats(self):
        with self._lock:
            return {"cleanup_paused": self._paused, "published": len(self._published)}

    def _pause_cleanup_locked(self):
        # Only after root validation. Recheck on the cleaner's next 1s tick
        # even when idle, without scanning the growing training collection.
        try:
            info = (self.root.parent / "capture_keep.flag").lstat()
            self._paused = _plain(info, stat.S_ISREG)
        except FileNotFoundError:
            self._paused = False
        if self._paused:
            self._dirty = True
        return self._paused

    def _safe_root(self, create=False):
        for directory in (*reversed(self.root.parents), self.root):
            try:
                info = directory.lstat()
            except FileNotFoundError:
                if not create:
                    return False
                directory.mkdir(exist_ok=True)
                info = directory.lstat()
            if not _plain(info, stat.S_ISDIR):
                return False
        return True

    def start(self):
        with self._lock:
            if self._thread is None and not self._stop.is_set():
                self._thread = threading.Thread(target=self._run, daemon=True,
                                                name="FrameCache-cleaner")
                self._thread.start()

    def close(self):
        with self._lock:
            self._stop.set()
            thread = self._thread
        if thread is not None:
            thread.join()

    @contextmanager
    def pin(self, path):
        """Hold while consuming a preview beyond the two-frame grace period."""
        path = Path(path).absolute()
        with self._lock:
            self._pins[path] += 1
        try:
            yield path
        finally:
            with self._lock:
                self._pins[path] -= 1
                if not self._pins[path]:
                    del self._pins[path]
                    self._dirty = True

    def publish(self, shot, img):
        try:
            frame = int(shot["frameId"])
            if frame < 0 or img is None:
                return False
            with self._lock:
                if self._stop.is_set() or not self._safe_root(create=True):
                    return False
                path = self._published.get(frame)
                if path is not None:
                    if not _plain(path.lstat(), stat.S_ISREG):
                        return False
                else:
                    height, width = img.shape[:2]
                    if width > 960:
                        img = cv2.resize(img, (960, max(1, round(height*960/width))),
                                         interpolation=cv2.INTER_AREA)
                    ok, data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if not ok:
                        return False
                    path = self.root / f"live_{time.time_ns()}_{frame}.jpg"
                    if os.path.lexists(path):
                        return False
                    temp = tempfile.NamedTemporaryFile(dir=self.root, delete=False)
                    try:
                        with temp:
                            temp.write(data)
                        os.replace(temp.name, path)
                    except BaseException:
                        Path(temp.name).unlink(missing_ok=True)
                        raise
                    self._published[frame] = path
                    self._dirty = True
                self._latest = path
                shot["path"] = str(path)
                return True
        except (OSError, KeyError, ValueError, TypeError, cv2.error):
            return False

    def _run(self):
        while True:
            with self._lock:
                done, dirty = self._stop.is_set(), self._dirty
                self._dirty = False
            if dirty:
                try:
                    self._clean()
                except OSError:
                    with self._lock:
                        self._dirty = True
            if done:
                return
            self._stop.wait(1)

    def _clean(self):
        if not self._safe_root():
            return
        with self._lock:
            if self._pause_cleanup_locked():
                return
        files = []
        total = 0
        with os.scandir(self.root) as entries:
            for entry in entries:
                match = _NAME.fullmatch(entry.name)
                if not match:
                    continue
                info = entry.stat(follow_symlinks=False)
                if _plain(info, stat.S_ISREG):
                    total += info.st_size
                    files.append((int(match[1]), int(match[2]), Path(entry.path), info.st_size))
        if total <= self.max_bytes:
            return
        files.sort()
        for _, frame, path, size in files[:-2]:
            with self._lock:
                if path == self._latest or path in self._pins:
                    continue
                if not self._safe_root() or self._pause_cleanup_locked():
                    return
                info = path.lstat()
                if not _plain(info, stat.S_ISREG) or info.st_size != size:
                    self._dirty = True
                    return
                try:
                    path.unlink()
                except PermissionError:
                    self._dirty = True
                    continue
                if self._published.get(frame) == path:
                    del self._published[frame]
                total -= size
                if total <= self.max_bytes:
                    return
