"""100% local automatic reward judge for live AI play. No external API calls."""
import hashlib
import json
import math
import os
from pathlib import Path
import threading
from typing import Callable

import cv2
import numpy as np

from . import vision_judge as _vj
from .vision_reward_guard import guarded_reward

_LOCK = threading.Lock()
_LOCAL_LEDGER = "vision_local_judge.json"
_MIN_HP_DROP_PX = 4
_SHIELD_DROP_RATIO = 0.15
_STAGNANT_MAD = 1.5
_MOVED_MAD = 3.0
_CLOCK_RESET_DROP_SEC = 60.0


def _safe_bar(frame: np.ndarray):
    try:
        return _vj._bar(frame)
    except ValueError:
        return None


def _death_detected(frame: np.ndarray) -> bool:
    try:
        from .poe2_checkpoint import death_banner
        return bool(death_banner(frame))
    except Exception:
        return False


def _shield_ratio(frame: np.ndarray) -> float:
    # Right-bottom globe region (unmasked in vision_pending frames)
    globe = frame[494:549, 869:922].astype(np.int16)
    if globe.size == 0:
        return 0.0
    # Cyan/blue ES or mana fill pixels
    blue_dom = (globe[:, :, 0] - globe[:, :, 2]) >= 36
    return float(blue_dom.mean())


def _playfield_mad(before: np.ndarray, after: np.ndarray) -> float:
    a = before[96:448, 448:704].astype(np.int16)
    b = after[96:448, 448:704].astype(np.int16)
    return float(np.abs(a - b).mean())


def judge_pair_local(
    before_bgr: np.ndarray,
    after_bgr: np.ndarray,
    row: dict,
    guard_state: dict,
) -> dict:
    """Judge a single before/after frame pair locally without any external API.

    Returns dict(verdict, outcome, strength, evasion, reward, category).
    """
    category = _vj._category(row, before_bgr)
    before_bar = _safe_bar(before_bgr)
    after_bar = _safe_bar(after_bgr)
    expected_evasion = (
        "walk"
        if category.startswith("move ")
        else {"dodge": "roll", "escape_shot": "escape_shot"}.get(category, "none")
    )
    evasion = None if expected_evasion == "none" else expected_evasion

    outcome = "unknown"
    strength = 1

    died = _death_detected(after_bgr)
    shield_drop = _shield_ratio(before_bgr) - _shield_ratio(after_bgr)
    took_hit = died or shield_drop >= _SHIELD_DROP_RATIO

    if category in _vj._OPPORTUNITIES:
        # Never assign positive reward for inaction.
        evasion = None
        if category == "idle_evade" and took_hit:
            outcome = "failure"
            strength = 3 if died else 2
        elif category == "idle_attack" and before_bar is not None and after_bar is not None:
            if before_bar[0] == after_bar[0] and abs(before_bar[2] - after_bar[2]) < 2:
                outcome = "failure"
                strength = 1
        elif category == "idle_move":
            if _playfield_mad(before_bgr, after_bgr) < _STAGNANT_MAD:
                outcome = "failure"
                strength = 1
    elif category in ("attack", "skill"):
        if died:
            outcome = "failure"
            strength = 3
        elif (
            before_bar is not None
            and after_bar is not None
            and before_bar[0] == after_bar[0]
            and np.count_nonzero(before_bar[1] ^ after_bar[1]) <= 0.05 * before_bar[1].sum()
            and before_bar[2] - after_bar[2] >= _MIN_HP_DROP_PX
        ):
            drop = before_bar[2] - after_bar[2]
            outcome = "success"
            strength = 1 if drop < 12 else (2 if drop < 28 else 3)
    else:
        # Evasion / movement categories (never assign positive reward for plain movement)
        if took_hit:
            outcome = "failure"
            strength = 3 if died else 2
        elif category in ("dodge", "escape_shot") and _playfield_mad(before_bgr, after_bgr) >= _MOVED_MAD:
            outcome = "success"
            strength = 1

    if outcome == "unknown":
        return dict(
            verdict="uncertain",
            outcome="unknown",
            strength=strength,
            evasion=evasion,
            reward=None,
            category=category,
        )

    reward = guarded_reward(
        guard_state,
        category=category,
        outcome=outcome,
        strength=strength,
        t=row.get("t", 0.0),
        before_bar=before_bar,
        after_bar=after_bar,
        evasion=evasion,
    )
    if (
        reward is None
        or type(reward) not in (int, float)
        or not math.isfinite(reward)
        or not -1.0 <= reward <= 1.0
        or reward == 0.0
        or (category in _vj._OPPORTUNITIES and reward > 0.0)
    ):
        return dict(
            verdict="uncertain",
            outcome="unknown",
            strength=strength,
            evasion=evasion,
            reward=None,
            category=category,
        )
    return dict(
        verdict="accepted",
        outcome=outcome,
        strength=strength,
        evasion=evasion,
        reward=float(reward),
        category=category,
    )


def _publish_local(root: Path, batch: str, row: dict, before_bgr: np.ndarray, reward: float, evasion=None):
    folder = root
    for part in ("vision_feedback", "local_" + batch, "frames"):
        folder = folder / part
        folder.mkdir(exist_ok=True)
        _vj._safe(folder, True)
    manifest = folder.parent / "manifest.jsonl"
    old = _vj._safe(manifest).read_bytes() if os.path.lexists(manifest) else b""
    name = row["frame"]
    record = {k: row[k] for k in ("frame", "t", "segment", "actions", "cursor")}
    record["reward"] = reward
    if evasion:
        record["evasion"] = evasion
    target = folder / Path(name).name
    data = _vj._jpeg(before_bgr)
    if os.path.lexists(target) and _vj._safe(target).read_bytes() != data:
        raise ValueError("Conflicting local feedback frame")
    for line in old.splitlines():
        existing = json.loads(line)
        if existing["frame"] == name:
            if existing != record or not target.exists():
                raise ValueError("Conflicting local feedback manifest entry")
            return
    if not target.exists():
        _vj._atomic(target, data)
    _vj._atomic(manifest, old + json.dumps(record).encode() + b"\n")


def _load_frame_bgr(folder: Path, rel_name: str) -> np.ndarray:
    path = _vj._safe(_vj._safe(folder / "frames", True) / Path(rel_name).name)
    raw = np.fromfile(path, np.uint8)
    frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if frame is None or frame.shape != (576, 960, 3):
        raise ValueError("Invalid pending frame")
    return frame


def _local_enabled(root: Path, cancel: threading.Event) -> bool:
    if cancel.is_set():
        return False
    try:
        _vj._safe(root / "vision_auto.enabled")
        return True
    except (OSError, ValueError):
        return False


def judge_pending_local(
    root: Path,
    cancel: threading.Event,
    status: Callable[[str], None] | None = None,
) -> dict:
    """Process closed vision_pending batches using 100% local rules (0 external API calls)."""
    counts = dict(judged=0, accepted=0, uncertain=0, failed=0, pending=0)
    if not _local_enabled(root, cancel) or not _LOCK.acquire(False):
        return counts
    try:
        _vj._safe(root, True)
        ledger = root / _LOCAL_LEDGER
        state = {"done": {}, "reward_guard": {}}
        if os.path.lexists(ledger):
            state = json.loads(_vj._safe(ledger).read_bytes())
            if not isinstance(state, dict):
                state = {"done": {}, "reward_guard": {}}
        done = state.setdefault("done", {})
        reward_guard = state.setdefault("reward_guard", {})
        if not isinstance(done, dict):
            done = state["done"] = {}
        if not isinstance(reward_guard, dict):
            reward_guard = state["reward_guard"] = {}

        batches = {}
        queue = []
        for folder, line in _vj._pairs(root):
            if cancel.is_set():
                return counts
            token = hashlib.sha256(folder.name.encode() + b"\0" + line).hexdigest()
            batches.setdefault(folder, []).append((line, token))
            if token not in done:
                try:
                    t_val = float(json.loads(line).get("t", 0.0))
                except Exception:
                    t_val = 0.0
                queue.append((t_val, folder.name, folder, line, token))
        queue.sort(key=lambda item: (item[0], item[1]))
        counts["pending"] = len(queue)

        changed = False
        for t_val, _fname, folder, line, token in queue:
            if not _local_enabled(root, cancel):
                break
            if token in done:
                counts["pending"] -= 1
                continue
            try:
                last_t = reward_guard.get("last_t")
                if last_t is not None and float(last_t) - t_val > _CLOCK_RESET_DROP_SEC:
                    reward_guard["last_t"] = None
                    reward_guard["last_emitted_t"] = None
                    reward_guard["evade_ok_t"] = None
                    reward_guard["penalty_t"] = None
                row = json.loads(line)
                before_bgr = _load_frame_bgr(folder, row["frame"])
                after_bgr = _load_frame_bgr(folder, row["after"])
                result = judge_pair_local(before_bgr, after_bgr, row, reward_guard)
                counts["judged"] += 1
                if result["verdict"] == "accepted":
                    _publish_local(
                        root,
                        folder.name,
                        _vj._published_row(result["category"], row),
                        before_bgr,
                        result["reward"],
                        result["evasion"],
                    )
                    counts["accepted"] += 1
                else:
                    counts["uncertain"] += 1
                done[token] = True
                counts["pending"] -= 1
                changed = True
            except Exception:
                counts["failed"] += 1
                done[token] = True
                counts["pending"] -= 1
                changed = True

        if changed:
            _vj._atomic(ledger, json.dumps(state).encode())

        for folder, entries in batches.items():
            if cancel.is_set():
                break
            if all(done.get(token) is True for _, token in entries):
                _vj._retire(folder, [line for line, _ in entries])
    finally:
        _LOCK.release()

    if status is not None:
        status(
            f"로컬 자동 보상 판정 {counts['judged']}건 · 승인 {counts['accepted']} · "
            f"보류 {counts['uncertain']} · 실패 {counts['failed']} · 대기 {counts['pending']}"
        )
    return counts
