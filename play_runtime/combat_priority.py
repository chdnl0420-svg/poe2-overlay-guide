"""Stable target ordering during boss encounters."""

from math import hypot


def _near_boss(box, current_boss):
    if current_boss is None:
        return False
    x, y = box.get("aimX"), box.get("aimY")
    if x is None or y is None:
        if "x" not in box or "y" not in box:
            return False
        x = box["x"] + box.get("w", 0) / 2
        y = box["y"] + box.get("h", 0) / 2
    return hypot(x - current_boss[0], y - current_boss[1]) <= 80


def adds_first(boxes, boss_bar, current_boss=None):
    """Return (ordered targets, has adds), preserving order within each group."""
    if isinstance(boss_bar, (tuple, list)):
        live = (len(boss_bar) > 0 and boss_bar[0] == "boss"
                and (len(boss_bar) == 1 or boss_bar[1] is None or boss_bar[1] > 0))
    else:
        live = boss_bar is True
    if not live:
        return list(boxes), False

    adds, others, bosses = [], [], []
    for box in boxes:
        kind = box.get("kind")
        hp = kind == "hp_bar" and (box.get("barPixels") or 0) > 0
        if (box.get("bossTitle") is not None or kind == "boss_hold"
                or any(box.get(k) for k in ("markLocked", "bossHold", "largeBody", "rollPrediction"))
                or (not hp and _near_boss(box, current_boss))):
            bosses.append(box)
        elif (box.get("misses") or box.get("missed") or box.get("dead")
              or box.get("state") in ("DEAD", "DEAD_CONFIRMED", "LOST", "MISSED")
              or not box.get("attackAllowed", True)):
            others.append(box)
        elif hp or kind == "hover" or (
                kind == "motion" and (box.get("outlineVerified") or box.get("damageConfirmed"))):
            adds.append(box)
        else:
            others.append(box)
    return adds + others + bosses, bool(adds)
