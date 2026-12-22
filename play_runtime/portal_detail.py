import cv2
import numpy as np

from .state import log_event


def _orange_mask(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (6, 160, 150), (22, 255, 255))


def orange_markers(frame):
    height, width = frame.shape[:2]
    sx, sy = width / 960, height / 576
    mask = cv2.morphologyEx(
        _orange_mask(frame), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    )
    _, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    markers = []

    for (_, _, w, h, area), (cx, cy) in zip(stats[1:], centroids[1:]):
        if not (3 * sx <= w <= 30 * sx and 4 * sy <= h <= 28 * sy):
            continue
        if area < 4 * sx * sy or area / (w * h) < 0.30:
            continue
        if not 0.35 <= (w / sx) / (h / sy) <= 1.30:
            continue
        x, y = cx / width, cy / height
        if y < 0.08 or y >= 0.80:
            continue
        if (x > 0.72 and y < 0.38) or (x < 0.16 and y < 0.50):
            continue
        markers.append((round(float(cx)), round(float(cy))))

    return markers


def read_portal_detail(frame, reader, worker, *, index=0):
    marker = None
    native_size = None
    results = []

    def finish(reason=None):
        event = dict(
            marker=marker,
            nativeSize=native_size,
            texts=[row["text"] for row in results],
        )
        if reason:
            event["reason"] = reason
        log_event("agent", "portal_detail", **event)
        return [] if reason else results

    try:
        height, width = frame.shape[:2]
        markers = orange_markers(frame)
        if not markers:
            return []

        markers.sort(
            key=lambda p: (p[0] - width / 2) ** 2 + (p[1] - height / 2) ** 2
        )
        marker = markers[index % len(markers)]
        px, py = marker

        w = max(1, round(width * 0.23))
        h = max(1, round(height * 0.14))
        x = max(0, min(width - w, px - w // 2))
        y = max(0, min(height - h, py - h + round(height * 0.025)))

        response = worker(
            "screenshot",
            dict(portalRoi=[x, y, w, h, width, height]),
            timeout=1.1,
        )
        if not response or not response.get("ok"):
            return finish("capture_failed")

        native = cv2.imread(response["path"], cv2.IMREAD_COLOR)
        if native is None:
            return finish("image_unreadable")

        nh, nw = native.shape[:2]
        native_size = [nw, nh]
        resized = cv2.resize(native, (w, h), interpolation=cv2.INTER_AREA)
        mask = _orange_mask(resized)

        mx, my = px - x, py - y
        rx = max(2, round(8 * width / 960))
        ry = max(2, round(8 * height / 576))
        nearby = mask[
            max(0, my - ry):min(h, my + ry + 1),
            max(0, mx - rx):min(w, mx + rx + 1),
        ]
        if cv2.countNonZero(nearby) < max(2, round(4 * width * height / (960 * 576))):
            return finish("marker_missing")

        sx, sy = w / nw, h / nh
        for row in reader.recognize_bgr(native, upscale=3) or []:
            text = (row.get("text") or "").strip()
            if not text:
                continue

            left = x + row["x"] * sx
            top = y + row["y"] * sy
            rw, rh = row["w"] * sx, row["h"] * sy
            cx, cy = left + rw / 2, top + rh / 2

            if abs(cx - px) > width * 0.05:
                continue
            if not 0 < py - cy < height * 0.06:
                continue

            results.append(dict(
                x=round(left),
                y=round(top),
                w=max(1, round(rw)),
                h=max(1, round(rh)),
                text=text,
                portalX=px,
                portalY=py,
            ))

        return finish()
    except Exception as exc:
        return finish(f"{type(exc).__name__}: {exc}")


def verified_portal_points(frame, observations):
    import math

    if frame is None or not observations or getattr(frame, "size", 1) == 0:
        return []

    markers = list(orange_markers(frame))
    matches = []
    counts = [0] * len(markers)

    for x, y, _, _, label in observations:
        close = [
            i
            for i, (mx, my, *_) in enumerate(markers)
            if math.hypot(mx - x, my - y) <= 8
        ]
        for i in close:
            counts[i] += 1
        if len(close) == 1:
            matches.append((x, y, label, close[0]))

    return [
        (x, y, label)
        for x, y, label, i in matches
        if counts[i] == 1
    ]
