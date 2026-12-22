import cv2
import numpy as np
from .boss_motion import same_title


def boss_cursor_lock(frame, bar, box, aim):
    if not isinstance(box, dict) or not bar or len(bar) != 4:
        return False

    if bar[0] != "boss" or bar[2] is None or box.get("bossTitle") is None:
        return False

    if not isinstance(bar[1], (int, float, np.number)) or not bar[1] > 0:
        return False

    if not same_title(bar, box["bossTitle"]):
        return False

    if box.get("trackId") is None:
        return False

    if not all(box.get(k,True) for k in ("live", "eligible", "attackAllowed")) or not box.get("confirmed",box.get("hits",0)>=2):
        return False

    if box.get("misses",0) != 0:
        return False

    if any(box.get(k) for k in (
        "dead", "dying", "death", "isDead", "deathConfirmed",
        "deathPending", "deathState", "corpse", "lost"
    )):
        return False

    if str(box.get("state", "")).lower() in {
        "dead", "dying", "death", "corpse", "lost", "expired"
    }:
        return False

    if not isinstance(frame, np.ndarray) or frame.shape != (576, 960, 3):
        return False

    if frame.dtype != np.uint8:
        return False

    try:
        ax, ay = map(float, aim)
        x, y, w, h = (float(box[k]) for k in ("x", "y", "w", "h"))
    except (KeyError, TypeError, ValueError, OverflowError):
        return False

    if not np.isfinite((ax, ay, x, y, w, h)).all():
        return False

    if not (w > 0 and h > 0 and x <= ax < x + w and y <= ay < y + h):
        return False

    if not (0 <= ax < 960 and 0 <= ay < 576):
        return False

    if box.get("markLocked") and box.get("markPoint") is not None:
        try:
            mx, my = map(float, box["markPoint"])
            hits = float(box.get("hits", 0))
            if (
                np.isfinite((mx, my, hits)).all()
                and hits >= 2
                and 0 <= mx < 960
                and 0 <= my < 576
            ):
                return True
        except (TypeError, ValueError, OverflowError):
            pass

    return red_outline(frame,aim) or outline_center(frame,aim,True) is not None


def red_outline(frame,aim):
    cx, cy = map(int,aim)
    x0, x1 = max(0, cx - 55), min(960, cx + 56)
    y0, y1 = max(0, cy - 65), min(576, cy + 66)
    roi = frame[y0:y1, x0:x1]
    px, py = cx - x0, cy - y0

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 100, 100), (9, 255, 255)),
        cv2.inRange(hsv, (171, 100, 100), (179, 255, 255)),
    )

    red_count = cv2.countNonZero(red)
    if red_count < 20 or red_count > red.size * 0.35:
        return False

    kernel = np.ones((5, 5), np.uint8)
    thick = cv2.morphologyEx(red, cv2.MORPH_OPEN, kernel)
    thick_count = cv2.countNonZero(thick)

    if thick_count > red_count * 0.55:
        return False

    thin = cv2.subtract(red, thick)

    if cv2.countNonZero(thin) < 20:
        return False

    center = red[
        max(0, py - 7):py + 8,
        max(0, px - 7):px + 8,
    ]
    if cv2.countNonZero(center) > center.size * 0.45:
        return False

    rows = []
    widths = []

    for row_y in range(thin.shape[0]):
        xs = np.flatnonzero(thin[row_y])
        left = xs[xs <= px - 4]
        right = xs[xs >= px + 4]

        if not left.size or not right.size:
            continue

        lx, rx = int(left[-1]), int(right[0])
        width = rx - lx

        if width < 12:
            continue

        interior = red[row_y, lx + 2:rx - 1]
        if interior.size and np.count_nonzero(interior) > interior.size * 0.25:
            continue

        rows.append(row_y)
        widths.append(width)

    if len(rows) < 8:
        return False

    rows = np.asarray(rows)
    if rows[-1] - rows[0] < 20:
        return False

    if np.count_nonzero(rows <= py - 4) < 3:
        return False

    if np.count_nonzero(rows >= py + 4) < 3:
        return False

    if np.count_nonzero(np.abs(rows - py) <= 10) < 3:
        return False

    if np.median(widths) < 14:
        return False

    return True


def outline_center(frame, aim, large=False):
    ax, ay = map(int, aim)
    r = 160 if large else 85
    h, w = frame.shape[:2]
    x0, y0 = max(0, ax-r-64), max(0, ay-r-64)
    roi = frame[y0:min(h, ay+r+33), x0:min(w, ax+r+33)]
    if not roi.size:
        return None
    b, g, red = cv2.split(roi.astype(np.int16))
    mask = (((red >= 82) & (red-g >= 32) & (red-b >= 32) &
             (np.abs(g-b) <= 32)) |
            ((red >= 145) & (red-g >= 65) & (red-b >= 65))).astype(np.uint8)
    thick = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    thin = cv2.subtract(mask, thick)
    diameter = 25 if large else 15
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(thin, kernel))
    ax, ay = ax-x0, ay-y0
    hits = []
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        if not (x-3 <= ax < x+bw+3 and y-3 <= ay < y+bh+3):
            continue
        s = np.s_[y:y+bh, x:x+bw]
        yy, xx = np.nonzero((labels[s] == i) & (thin[s] != 0))
        if xx.size < 26:
            continue
        p = np.column_stack((xx+x, yy+y)).astype(np.float32)
        lo, hi = np.percentile(p, [3, 97], axis=0)
        dx, dy = hi-lo
        if min(dx, dy) < 12 or max(dx, dy) > 2*r or max(dx, dy) > 5*min(dx, dy):
            continue
        if np.any(np.array([ax, ay]) < p.min(0)-10) or np.any(np.array([ax, ay]) > p.max(0)+10):
            continue
        if p[:,0].min() >= ax-3 or p[:,0].max() <= ax+3:
            continue
        q = p[np.all((p >= lo) & (p <= hi), axis=1)]
        if len(q) < 16:
            continue
        c = 0.6*np.median(q, axis=0) + 0.4*(lo+hi)/2
        if np.linalg.norm(c-[ax, ay]) > r:
            continue
        hull = cv2.convexHull(p)
        area = cv2.contourArea(hull)
        if area < 0.32*dx*dy or len(p) > 0.55*area:
            continue
        if cv2.pointPolygonTest(hull, (float(ax), float(ay)), True) < (-18 if large else -6):
            continue
        if cv2.pointPolygonTest(hull, tuple(map(float, c)), True) < 0.12*min(dx, dy):
            continue
        z = (p-c)/[dx, dy]
        if np.linalg.eigvalsh(np.cov(z.T))[0] < 0.025:
            continue
        z = z[np.linalg.norm(z, axis=1) >= 0.24]
        sectors = (np.floor(np.arctan2(z[:, 1], z[:, 0])*4/np.pi + 0.5).astype(int) % 8)
        occupied = np.bincount(sectors, minlength=8) >= max(2, len(p)//50)
        if occupied.sum() < 5 or np.count_nonzero(occupied[:4] & occupied[4:]) < 2:
            continue
        hits.append(tuple(map(int, np.rint(c+[x0, y0]))))
        if len(hits) > 1:
            return None
    return hits[0] if hits else None
