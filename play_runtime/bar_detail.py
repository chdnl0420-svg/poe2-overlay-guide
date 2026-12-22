import time
import cv2
import numpy as np


_CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
_OPEN_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 1))


def empty_bar_candidates(img):
    """Return non-actionable (x, y, width) candidates using track top-left coordinates."""
    h, w = img.shape[:2]
    x0, x1 = int(w * 0.09), int(w * 0.90)
    y0, y1 = int(h * 0.10), int(h * 0.73)

    roi = img[y0:y1, x0:x1]
    b, g, r = cv2.split(roi)
    rg = cv2.subtract(r, g, dtype=cv2.CV_16S)

    mask = cv2.inRange(g, 8, 44)
    cv2.bitwise_and(mask, cv2.inRange(rg, 4, 32), dst=mask)
    cv2.bitwise_and(mask, cv2.inRange(cv2.absdiff(b, g), 0, 16), dst=mask)

    cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _CLOSE_KERNEL, dst=mask)
    cv2.morphologyEx(mask, cv2.MORPH_OPEN, _OPEN_KERNEL, dst=mask)

    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    candidates = []

    for i in range(1, count):
        x, y, bw, bh, area = map(int, stats[i])

        if not (23 <= bw <= 32 and 2 <= bh <= 5):
            continue
        if y < 1 or y + bh >= roi.shape[0]:
            continue
        if x == 0 or x + bw >= roi.shape[1]:
            continue

        ax, ay = x + x0, y + y0

        # Exclude the upper-right quest tracker.
        if ax + bw > int(w * 0.75) and ay < int(h * 0.55):
            continue

        xs = slice(x, x + bw)
        ys = slice(y, y + bh)

        if g[ys, xs].std() > 11.0:
            continue

        track_rg = rg[ys, xs].mean()
        if track_rg - rg[y - 1, xs].mean() < 5.0:
            continue
        if track_rg - rg[y + bh, xs].mean() < 5.0:
            continue

        candidates.append((ax, ay, bw))

    return candidates


def native_sliver(crop, scale, expected):
    if crop is None or crop.size == 0 or scale <= 0:
        return None

    h, w = crop.shape[:2]
    ex, ey = expected
    min_width = int(np.ceil(0.026 * 960 * scale))
    max_width = int(np.floor(0.034 * 960 * scale))
    run = round(26 * scale)
    min_cover = int(np.ceil(0.8 * run))
    max_tip = max(3, round(scale * 2))
    min_rows = max(2, round(scale * 1.3))

    g = crop[:, :, 1].astype(np.int16)
    r = crop[:, :, 2].astype(np.int16)
    diff = r - g

    red = (diff >= 45) & (g < 72)
    tail = (diff >= 4) & (diff <= 36) & (g >= 5) & (g <= 46)

    count = np.pad(
        np.cumsum(tail, axis=1, dtype=np.int32),
        ((0, 0), (1, 0)),
    )

    n, _, stats, _ = cv2.connectedComponentsWithStats(
        red.astype(np.uint8), connectivity=8
    )

    best = None
    best_dist = float("inf")

    for x, y, bw, bh, _ in stats[1:n]:
        x, y, bw, bh = map(int, (x, y, bw, bh))

        if not 1 <= bw <= max_tip or bh < min_rows:
            continue
        if abs(x - ex) > 14 * scale or abs(y - ey) > 9 * scale:
            continue
        if x == 0 or x + min_width > w:
            continue
        if red[y:y + bh, x - 1].any():
            continue
        if np.any(red[y:y + bh, x:x + bw].sum(axis=0) < min_rows):
            continue

        start = x + bw
        end = min(w, start + run)
        if end - start < min_cover:
            continue

        covered = count[:, end] - count[:, start]
        aligned = red[y:y + bh, start - 1]
        valid = aligned & (covered[y:y + bh] >= min_cover)
        if valid.sum() < 2:
            continue

        rows = np.flatnonzero(valid) + y
        profile = tail[rows, start:min(w, x + max_width + 1)].sum(axis=0) >= 2
        if not profile.size or not profile[0]:
            continue

        indices = np.flatnonzero(profile)
        track_width = bw + int(indices[-1]) + 1
        if not min_width <= track_width <= max_width:
            continue

        above = y - 1
        below = y + bh
        if above < 0 or below >= h:
            continue
        if covered[above] >= min_cover and covered[below] >= min_cover:
            continue

        dist = (x - ex) ** 2 + (y - ey) ** 2
        if dist < best_dist:
            best_dist = dist
            best = (x, y, bw)

    return best


def read_sliver(worker, x, y, w, h):
    if w < 82 or h < 42:
        return None

    left = max(0, min(round(x) - 24, w - 82))
    top = max(0, min(round(y) - 20, h - 42))

    response = worker('screenshot', dict(
        portalRoi=[left, top, 82, 42, w, h],
        barDetail=True,
    ))
    if not response or not response.get('ok') or not response.get('path'):
        return None

    crop = cv2.imread(response['path'])
    if crop is None or not crop.size:
        return None

    scale = crop.shape[1] / 82
    result = native_sliver(
        crop, scale, ((x - left) * scale, (y - top) * scale)
    )
    if result is None:
        return None

    sx, sy, width = result
    return left + sx / scale, top + sy / scale, width, time.monotonic()


def matching_sliver(result, candidates, now):
    if result is None:
        return None

    x, y, width, timestamp = result
    if not 0 <= now - timestamp <= 0.32:
        return None

    matches = sum(
        abs(left - x) <= 5 and abs(top - y) <= 3
        for left, top, _ in candidates
    )
    return (x, y, width) if matches == 1 else None
