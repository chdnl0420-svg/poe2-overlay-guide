"""Offline anti-farming guard for verified visual feedback rewards."""
import hashlib
import math

import numpy as np

_SCHEMA_VERSION = 1
_MIN_HP_DROP_PX = 4
_MIN_REF_WIDTH = 100
_UNIT_SCALE = 65536
_MAX_MASK_XOR_RATIO = 0.05
_MIN_MASK_PIXELS = 4
_MAX_MASK_SIZE = 100_000
_SIG_BITS = 512
_SIG_HEX_LEN = _SIG_BITS // 4
_ANCHOR_HEX_LEN = 16
_MATCH_MAX_DIST = 44
_AMBIGUOUS_MAX_DIST = 80
_MAX_TARGETS = 24
_TARGET_TTL = 300.0
_EVADE_SUCCESS_COOLDOWN = 3.0
_PENALTY_COOLDOWN = 3.0

_DIRECTIONS = frozenset(("up", "down", "left", "right"))
_VALID_OUTCOMES = frozenset(("success", "failure", "unknown"))
_VALID_EVASIONS = frozenset((None, "none", "walk", "roll", "escape_shot"))
_IDLE_CATEGORIES = frozenset(("idle_attack", "idle_evade", "idle_move"))
_OFFENSE_CATEGORIES = frozenset(("attack", "skill"))


def _build_minhash_params():
    rng = np.random.default_rng(0x504F4532_52455741)
    max_u64 = np.iinfo(np.uint64).max
    a = rng.integers(1, max_u64, size=(_SIG_BITS, 1), dtype=np.uint64) | np.uint64(1)
    b = rng.integers(0, max_u64, size=(_SIG_BITS, 1), dtype=np.uint64)
    c = rng.integers(1, max_u64, size=_SIG_BITS, dtype=np.uint64) | np.uint64(1)
    d = rng.integers(0, max_u64, size=_SIG_BITS, dtype=np.uint64)
    return a, b, c, d


_HASH_A, _HASH_B, _BIT_C, _BIT_D = _build_minhash_params()


def _is_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _is_finite_nonneg(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return False
    if not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    num = float(value)
    return math.isfinite(num) and num >= 0.0


def _is_hex(value, length: int) -> bool:
    if type(value) is not str or len(value) != length:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _parse_category(category):
    if type(category) is not str:
        return None
    if category in _OFFENSE_CATEGORIES:
        return "offense", "none"
    if category == "dodge":
        return "evasion", "roll"
    if category == "escape_shot":
        return "evasion", "escape_shot"
    if category in _IDLE_CATEGORIES:
        return "idle", "none"
    if category.startswith("move "):
        rest = category[5:]
        if rest.endswith(" while attacking"):
            rest = rest[:-16]
        if not rest:
            return None
        dirs = rest.split(" ")
        if not 1 <= len(dirs) <= 2 or len(set(dirs)) != len(dirs):
            return None
        if not all(d in _DIRECTIONS for d in dirs):
            return None
        dset = set(dirs)
        if {"up", "down"} <= dset or {"left", "right"} <= dset:
            return None
        return "evasion", "walk"
    return None


def _parse_bar(bar):
    if not isinstance(bar, tuple) or len(bar) != 3:
        return None
    anchor, mask, width = bar
    if not isinstance(anchor, tuple) or len(anchor) != 3:
        return None
    if not all(_is_int(v) for v in anchor) or not _is_int(width):
        return None
    x, y, h = int(anchor[0]), int(anchor[1]), int(anchor[2])
    w = int(width)
    if not (0 <= x < 960 and 0 <= y < 576 and 1 <= h <= 100 and 1 <= w <= 960):
        return None
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.dtype != np.bool_:
        return None
    rows, cols = mask.shape
    if rows < 1 or cols < 1 or mask.size > _MAX_MASK_SIZE:
        return None
    pixel_count = int(np.count_nonzero(mask))
    if not (_MIN_MASK_PIXELS <= pixel_count < mask.size):
        return None
    return (x, y, h), mask, w, pixel_count


def _anchor_tag(anchor: tuple[int, int, int], shape: tuple[int, int]) -> str:
    payload = f"{anchor[0]}:{anchor[1]}:{anchor[2]}:{shape[0]}:{shape[1]}".encode("ascii")
    return hashlib.sha256(payload).hexdigest()[:_ANCHOR_HEX_LEN]


def _minhash_hex(mask: np.ndarray) -> str:
    idx = np.flatnonzero(mask).astype(np.uint64, copy=False)[None, :]
    with np.errstate(over="ignore"):
        h = _HASH_A * idx + _HASH_B
        h ^= h >> np.uint64(30)
        h *= np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(27)
        h *= np.uint64(0x94D049BB133111EB)
        h ^= h >> np.uint64(31)
        winners = idx[0, np.argmin(h, axis=1)]
        b = _BIT_C * winners + _BIT_D
        b ^= b >> np.uint64(30)
        b *= np.uint64(0xBF58476D1CE4E5B9)
        b ^= b >> np.uint64(27)
        bits = (b >> np.uint64(63)).astype(np.uint8)
    return np.packbits(bits).tobytes().hex()


def _hamming_hex(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def _validate_state(state: dict) -> bool:
    if not isinstance(state, dict):
        return False
    if "v" in state and (type(state["v"]) is not int or state["v"] != _SCHEMA_VERSION):
        return False
    for key in ("last_t", "last_emitted_t", "evade_ok_t", "penalty_t"):
        if key in state and state[key] is not None and not _is_finite_nonneg(state[key]):
            return False
    targets = state.get("targets")
    if targets is not None:
        if not isinstance(targets, list) or len(targets) > _MAX_TARGETS * 2:
            return False
        for entry in targets:
            if not isinstance(entry, dict):
                return False
            if not (_is_hex(entry.get("a"), _ANCHOR_HEX_LEN) and _is_hex(entry.get("s"), _SIG_HEX_LEN)):
                return False
            start = entry.get("start")
            ref = entry.get("ref")
            low = entry.get("low")
            credited = entry.get("credited")
            paid = entry.get("paid")
            seen_t = entry.get("t")
            if not (
                type(start) is int
                and type(ref) is int
                and type(low) is int
                and type(credited) is int
                and type(paid) is int
                and _is_finite_nonneg(seen_t)
            ):
                return False
            if not (
                1 <= start <= 960
                and _MIN_REF_WIDTH <= ref <= 960
                and 0 <= low <= start
                and 0 <= credited <= start
                and low + credited <= start
                and 0 <= paid <= _UNIT_SCALE
            ):
                return False
    return True


def _prune_targets(targets: list, now: float) -> list:
    active = [entry for entry in targets if now - entry["t"] <= _TARGET_TTL]
    if len(active) > _MAX_TARGETS:
        active.sort(key=lambda item: item["t"], reverse=True)
        active = active[:_MAX_TARGETS]
    return active


def _clamp_reward(value: float) -> float | None:
    if not math.isfinite(value) or value == 0.0:
        return None
    return max(-1.0, min(1.0, float(value)))


def guarded_reward(
    state: dict,
    *,
    category: str,
    outcome: str,
    strength: int,
    t: float,
    before_bar=None,
    after_bar=None,
    evasion=None,
):
    """Return a bounded anti-farming reward in [-1, 1], or None when rejected."""
    if not _validate_state(state):
        return None

    parsed_cat = _parse_category(category)
    if parsed_cat is None:
        return None
    kind, expected_evasion = parsed_cat

    if type(outcome) is not str or outcome not in _VALID_OUTCOMES:
        return None
    if type(strength) is not int or not 1 <= strength <= 3:
        return None
    if not _is_finite_nonneg(t):
        return None
    if evasion is not None and (type(evasion) is not str or evasion not in _VALID_EVASIONS):
        return None

    parsed_before = _parse_bar(before_bar) if before_bar is not None else None
    if before_bar is not None and parsed_before is None:
        return None
    parsed_after = _parse_bar(after_bar) if after_bar is not None else None
    if after_bar is not None and parsed_after is None:
        return None

    # Validate evasion subtype alignment before mutating state.
    if expected_evasion == "none":
        if evasion not in (None, "none"):
            return None
    elif outcome != "unknown" and evasion != expected_evasion:
        return None

    now = float(t)
    last_t = state.get("last_t")
    if last_t is not None and now < float(last_t):
        return None
    last_emitted_t = state.get("last_emitted_t")
    if last_emitted_t is not None and now <= float(last_emitted_t):
        return None

    state["v"] = _SCHEMA_VERSION
    state["last_t"] = now
    state.setdefault("last_emitted_t", None)
    state.setdefault("evade_ok_t", None)
    state.setdefault("penalty_t", None)
    targets = _prune_targets(state.get("targets", []), now)
    state["targets"] = targets

    if outcome == "unknown":
        return None

    if kind == "idle":
        if outcome != "failure":
            return None
        penalty_t = state.get("penalty_t")
        if penalty_t is not None and now - float(penalty_t) < _PENALTY_COOLDOWN:
            return None
        state["penalty_t"] = now
        state["last_emitted_t"] = now
        return _clamp_reward(-float(strength) / 3.0)

    if kind == "evasion":
        if outcome == "success":
            evade_ok_t = state.get("evade_ok_t")
            if evade_ok_t is not None and now - float(evade_ok_t) < _EVADE_SUCCESS_COOLDOWN:
                return None
            state["evade_ok_t"] = now
            state["last_emitted_t"] = now
            return _clamp_reward(float(strength) / 3.0)
        penalty_t = state.get("penalty_t")
        if penalty_t is not None and now - float(penalty_t) < _PENALTY_COOLDOWN:
            return None
        state["penalty_t"] = now
        state["last_emitted_t"] = now
        return _clamp_reward(-float(strength) / 3.0)

    # Offense ("attack" or "skill")
    if outcome == "failure":
        penalty_t = state.get("penalty_t")
        if penalty_t is not None and now - float(penalty_t) < _PENALTY_COOLDOWN:
            return None
        state["penalty_t"] = now
        state["last_emitted_t"] = now
        return _clamp_reward(-float(strength) / 3.0)

    # Offense success requires same stable target and >= 4px HP decrease.
    if parsed_before is None or parsed_after is None:
        return None
    a_anchor, a_mask, before_w, a_count = parsed_before
    b_anchor, b_mask, after_w, b_count = parsed_after
    if a_anchor != b_anchor or a_mask.shape != b_mask.shape:
        return None
    xor_count = int(np.count_nonzero(a_mask ^ b_mask))
    if xor_count > _MAX_MASK_XOR_RATIO * min(a_count, b_count):
        return None
    if before_w - after_w < _MIN_HP_DROP_PX:
        return None

    tag = _anchor_tag(a_anchor, a_mask.shape)
    sig_a = _minhash_hex(a_mask)
    sig_b = _minhash_hex(b_mask)
    if _hamming_hex(sig_a, sig_b) > _MATCH_MAX_DIST:
        return None

    matched = []
    ambiguous = False
    for entry in targets:
        if entry["a"] != tag:
            continue
        da = _hamming_hex(sig_a, entry["s"])
        db = _hamming_hex(sig_b, entry["s"])
        d_min = min(da, db)
        d_max = max(da, db)
        if d_min <= _MATCH_MAX_DIST and d_max <= _MATCH_MAX_DIST + 12:
            matched.append(entry)
        elif d_min <= _AMBIGUOUS_MAX_DIST:
            ambiguous = True

    if len(matched) > 1 or (not matched and ambiguous):
        return None

    if matched:
        entry = matched[0]
        entry["t"] = now
        effective_before = min(entry["low"], before_w)
        new_loss = effective_before - after_w
        if new_loss < _MIN_HP_DROP_PX:
            return None
        new_credited = entry["credited"] + new_loss
        target_units = min(_UNIT_SCALE, (new_credited * _UNIT_SCALE) // entry["ref"])
        delta_units = target_units - entry["paid"]
        if delta_units <= 0:
            return None
        entry["low"] = after_w
        entry["credited"] = new_credited
        entry["paid"] = target_units
        state["last_emitted_t"] = now
        return _clamp_reward(float(delta_units) / _UNIT_SCALE)

    ref_w = max(before_w, _MIN_REF_WIDTH)
    new_loss = before_w - after_w
    target_units = min(_UNIT_SCALE, (new_loss * _UNIT_SCALE) // ref_w)
    if target_units <= 0:
        return None
    targets.append(
        {
            "a": tag,
            "s": sig_a,
            "start": before_w,
            "ref": ref_w,
            "low": after_w,
            "credited": new_loss,
            "paid": target_units,
            "t": now,
        }
    )
    state["targets"] = _prune_targets(targets, now)
    state["last_emitted_t"] = now
    return _clamp_reward(float(target_units) / _UNIT_SCALE)
