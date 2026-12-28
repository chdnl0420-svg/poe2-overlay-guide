from collections import Counter
import json
from pathlib import Path
import stat
import threading
import time


def _bridge():
    from . import vision_bridge
    return vision_bridge


def _judge():
    from . import vision_judge
    return vision_judge


def _local_judge():
    try:
        from . import vision_local_judge
        return vision_local_judge
    except ImportError:
        return None


def _safe_file(path: Path) -> bool:
    try:
        info = path.lstat()
        return (
            path.resolve(strict=True) == path
            and not (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
            and stat.S_ISREG(info.st_mode)
            and info.st_nlink == 1
        )
    except (OSError, ValueError):
        return False


def _pair_state(folder: Path):
    state = []
    for name in ("candidate.pt", "metrics.json"):
        path = folder / name
        try:
            st = path.stat()
            state.append((st.st_ino, st.st_mtime_ns, st.st_size))
        except FileNotFoundError:
            state.append(None)
        except OSError:
            return None
    return tuple(state)


def _has_closed_pending(root: Path) -> bool:
    base = root / "vision_pending"
    try:
        if not base.is_dir():
            return False
        for flag in base.glob("*/closed.flag"):
            if _safe_file(flag):
                return True
        return False
    except OSError:
        return False


def _training_snapshot(root: Path, min_samples: int, cancel):
    attempt = root / "vision_attempt.json"
    try:
        previous = json.loads(attempt.read_text(encoding="utf8"))
    except (FileNotFoundError, ValueError, OSError):
        previous = {}
    if not isinstance(previous, dict):
        previous = {}
    current = {}
    added = 0
    for group in ("sessions", "vision_feedback"):
        group_dir = root / group
        if not group_dir.is_dir():
            continue
        for path in group_dir.glob("*/manifest.jsonl"):
            if cancel.is_set():
                return None
            feedback = group == "vision_feedback"
            if feedback and not path.parent.name.startswith(("api_", "local_")):
                continue
            try:
                st = path.stat()
                if (
                    not st.st_size
                    or not path.is_file()
                    or st.st_nlink != 1
                    or path.resolve() != path.absolute()
                ):
                    continue
            except OSError:
                continue
            key = path.relative_to(root).as_posix()
            value = [st.st_size, st.st_mtime_ns]
            current[key] = value
            old = previous.get(key)
            if feedback and old != value and added < min_samples:
                try:
                    with path.open("rb") as stream:
                        if (
                            isinstance(old, list)
                            and old
                            and isinstance(old[0], int)
                            and 0 < old[0] < st.st_size
                        ):
                            stream.seek(old[0])
                        for line in stream:
                            if line.strip():
                                added += 1
                            if added >= min_samples:
                                break
                except OSError:
                    continue
    if added < min_samples or not any(previous.get(k) != v for k, v in current.items()):
        return None
    return current


def _save_attempt(root: Path, snapshot: dict):
    attempt = root / "vision_attempt.json"
    tmp = attempt.with_suffix(".tmp")
    tmp.write_text(json.dumps(snapshot), encoding="utf8")
    tmp.replace(attempt)


class _JudgeCancel:
    def __init__(self, session_cancel: threading.Event):
        self._session_cancel = session_cancel
        self._explicit = threading.Event()

    def cancel(self):
        self._explicit.set()

    def is_set(self) -> bool:
        return self._explicit.is_set() or self._session_cancel.is_set()


class _TrainCancel:
    def __init__(self, session_cancel: threading.Event, lock: threading.Lock):
        self._session_cancel = session_cancel
        self._lock = lock
        self._explicit = threading.Event()
        self.publish_waiting = False

    def cancel(self):
        self._explicit.set()

    def is_set(self) -> bool:
        if self._explicit.is_set():
            return True
        with self._lock:
            return not self.publish_waiting and self._session_cancel.is_set()


class LiveTrainer:
    def __init__(
        self,
        root: Path,
        cancel: threading.Event,
        *,
        interval: float = 30.0,
        min_samples: int = 16,
        retry_delay: float = 300.0,
        keepalive_interval: float = 5.0,
        max_retries: int = 3,
        publish_join_timeout: float = 16.0,
        cancel_join_timeout: float = 2.0,
    ):
        self.root = Path(root)
        self._session_cancel = cancel
        self._interval = max(0.01, float(interval))
        self._min_samples = max(1, int(min_samples))
        self._retry_delay = max(0.0, float(retry_delay))
        self._keepalive_interval = max(0.05, float(keepalive_interval))
        self._max_retries = max(1, int(max_retries))
        self._publish_join_timeout = max(0.1, float(publish_join_timeout))
        self._cancel_join_timeout = max(0.1, float(cancel_join_timeout))
        self._state_lock = threading.Lock()
        self._session_ended = False
        self._wake = threading.Event()
        self._publish_event = threading.Event()
        self._judge_cancel = _JudgeCancel(cancel)
        self._train_cancel = _TrainCancel(cancel, self._state_lock)
        self._model_dir = self.root.parent / "vision-policy"
        self._model_baseline = _pair_state(self._model_dir)
        self._retry_at = 0.0
        self._retry_snapshot = None
        self._tries = 0
        self.last_status = ""
        self.last_result = None
        self.stats = Counter()
        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
            name="vision-live-training",
        )
        self._thread.start()

    def _stopped(self) -> bool:
        with self._state_lock:
            return self._session_ended or self._session_cancel.is_set()

    def _record_status(self, message: str):
        self.last_status = str(message)

    def _on_publish_wait(self):
        with self._state_lock:
            if self._session_ended or self._session_cancel.is_set():
                self._train_cancel.cancel()
                self._publish_event.set()
                return
            self._train_cancel.publish_waiting = True
            self.stats["deferred_waits"] += 1

    def _clear_publish_waiting(self):
        with self._state_lock:
            self._train_cancel.publish_waiting = False

    def _run(self):
        try:
            while not self._stopped():
                if self._wake.wait(self._interval):
                    break
                if self._stopped():
                    break
                self._step()
        except Exception:
            self.stats["fatal"] += 1

    def _step(self):
        self.stats["ticks"] += 1
        auto_marker = self.root / "vision_auto.enabled"
        judge_marker = self.root / "vision_judge.enabled"
        if not _safe_file(auto_marker):
            return
        if _has_closed_pending(self.root) and not self._stopped():
            run_local = not _safe_file(judge_marker)
            if not run_local:
                self.stats["judge_calls"] += 1
                try:
                    res = _judge().judge_pending(self.root, self._judge_cancel, self._record_status)
                    if (
                        isinstance(res, dict)
                        and int(res.get("accepted", 0)) == 0
                        and int(res.get("judged", 0)) == 0
                        and _has_closed_pending(self.root)
                    ):
                        run_local = True
                        self.stats["local_judge_fallback_calls"] += 1
                except Exception:
                    self.stats["judge_errors"] += 1
                    if _has_closed_pending(self.root):
                        run_local = True
                        self.stats["local_judge_fallback_calls"] += 1
            if run_local and not self._stopped():
                self.stats["local_judge_calls"] += 1
                try:
                    _local_judge().judge_pending_local(self.root, self._judge_cancel, self._record_status)
                except Exception:
                    self.stats["local_judge_errors"] += 1
        if self._stopped() or not _safe_file(auto_marker):
            return
        now = time.monotonic()
        if now < self._retry_at:
            return
        try:
            snapshot = _training_snapshot(self.root, self._min_samples, self._judge_cancel)
        except Exception:
            self.stats["snapshot_errors"] += 1
            return
        if snapshot is None or self._stopped():
            return
        if snapshot != self._retry_snapshot:
            self._retry_snapshot = snapshot
            self._tries = 0
        if self._tries >= self._max_retries:
            return
        bridge = _bridge()
        try:
            if not bridge.available():
                self._retry_at = now + self._retry_delay
                return
        except Exception:
            self.stats["train_errors"] += 1
            self._retry_at = now + self._retry_delay
            return
        train_lock = getattr(bridge, "_train_lock", None)
        if train_lock is not None and train_lock.locked():
            self.stats["lock_busy"] += 1
            return
        if self._model_baseline is None or _pair_state(self._model_dir) != self._model_baseline:
            return
        self._train_once(bridge, snapshot)

    def _train_once(self, bridge, snapshot: dict):
        self._tries += 1
        self.stats["train_calls"] += 1
        flag = self.root / "vision_background.flag"
        created_flag = False
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            if not flag.exists():
                flag.touch()
                created_flag = True
            result = bridge.train_vision(
                self.root,
                self._train_cancel,
                self._record_status,
                publish_event=self._publish_event,
                on_publish_wait=self._on_publish_wait,
                keepalive_interval=self._keepalive_interval,
            )
        except Exception:
            self.stats["train_errors"] += 1
            self._retry_at = time.monotonic() + self._retry_delay
            return
        finally:
            self._clear_publish_waiting()
            if created_flag:
                try:
                    flag.unlink(missing_ok=True)
                except OSError:
                    pass
        self.last_result = result
        if not isinstance(result, str):
            self.stats["train_errors"] += 1
            self._retry_at = time.monotonic() + self._retry_delay
            return
        if "이미 화면 학습 중" in result:
            self._tries = max(0, self._tries - 1)
            self.stats["lock_busy"] += 1
            return
        if "중지" in result:
            self.stats["cancelled"] += 1
            return
        if "학습 완료" in result or "유지했습니다" in result:
            try:
                _save_attempt(self.root, snapshot)
            except OSError:
                self.stats["attempt_save_errors"] += 1
            self._retry_at = 0.0
            self._tries = 0
            if "학습 완료" in result:
                self.stats["published"] += 1
            else:
                self.stats["kept"] += 1
            return
        self.stats["train_errors"] += 1
        self._retry_at = time.monotonic() + self._retry_delay

    def finish(self):
        wait_publish = False
        with self._state_lock:
            self._session_ended = True
            if self._train_cancel.publish_waiting:
                if (
                    self._model_baseline is not None
                    and _pair_state(self._model_dir) == self._model_baseline
                ):
                    self._publish_event.set()
                    wait_publish = True
                else:
                    self._train_cancel.cancel()
                    self._publish_event.set()
            else:
                self._train_cancel.cancel()
        self._judge_cancel.cancel()
        self._wake.set()
        if self._thread.is_alive():
            timeout = self._publish_join_timeout if wait_publish else self._cancel_join_timeout
            self._thread.join(timeout)
