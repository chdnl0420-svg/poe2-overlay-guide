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


def read_pin_caption(native, reader, mx, my):
    if not isinstance(native, np.ndarray) or native.ndim != 3 or native.shape[2] != 3:
        return []
    if native.size == 0 or native.dtype != np.uint8:
        return []

    h, w = native.shape[:2]
    try:
        mx, my = int(round(mx)), int(round(my))
    except (TypeError, ValueError, OverflowError):
        return []

    if not (0 <= mx < w and 0 <= my < h):
        return []

    dx = max(1, round(w * 0.16))
    dy = max(1, round(h * 0.16))
    x0, x1 = max(0, mx - dx), min(w, mx + dx + 1)
    y0, y1 = max(0, my - dy), my
    if x1 <= x0 or y1 <= y0:
        return []

    strip = native[y0:y1, x0:x1]
    low = strip.min(axis=2)
    high = strip.max(axis=2)
    mask = ((low >= 155) & ((high - low) <= 59)).astype(np.uint8) * 255
    if not cv2.countNonZero(mask):
        return []

    dark = (high <= 90).astype(np.uint8) * 255
    radius = max(1, round(h * 0.009))
    outline_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
    )
    near_dark = cv2.dilate(dark, outline_kernel)

    kw = max(3, round(w * 0.014)) | 1
    kh = max(1, round(h * 0.009)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    grouped = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(grouped, 8)
    candidates = []

    for i in range(1, count):
        x, y, bw, bh, _ = map(int, stats[i])
        if bw <= w * 0.035 or bh < max(3, h * 0.015) or bh > h * 0.12:
            continue

        component = labels[y:y + bh, x:x + bw] == i
        glyphs = component & (mask[y:y + bh, x:x + bw] != 0)
        ys, xs = np.nonzero(glyphs)
        if xs.size == 0:
            continue

        left = x + int(xs.min())
        right = x + int(xs.max()) + 1
        top = y + int(ys.min())
        bottom = y + int(ys.max()) + 1
        tw, th = right - left, bottom - top

        if tw <= w * 0.035 or tw <= th:
            continue

        offset = abs(x0 + (left + right) / 2 - mx)
        if offset > w * 0.045:
            continue

        density = xs.size / (tw * th)
        if not 0.06 <= density <= 0.80:
            continue

        outlined = near_dark[y:y + bh, x:x + bw][glyphs]
        if np.count_nonzero(outlined) < xs.size * 0.45:
            continue

        gap = my - (y0 + bottom)
        candidates.append((gap, offset, left, top, right, bottom))

    if not candidates:
        return []

    _, _, left, top, right, bottom = min(candidates)
    text_height = bottom - top
    pad_x = max(2, round(text_height * 0.35))
    pad_y = max(1, round(text_height * 0.20))
    border = max(3, round(text_height * 0.40))

    left = max(0, left - pad_x)
    right = min(mask.shape[1], right + pad_x)
    top = max(0, top - pad_y)
    bottom = min(mask.shape[0], bottom + pad_y)

    band = mask[top:bottom, left:right]
    if band.size == 0:
        return []

    crop = cv2.copyMakeBorder(
        cv2.bitwise_not(band),
        border, border, border, border,
        cv2.BORDER_CONSTANT,
        value=255,
    )
    crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)

    try:
        rows = reader.recognize_bgr(crop, upscale=4)
    except Exception:
        return []

    if not isinstance(rows, (list, tuple)):
        return []

    origin_x = x0 + left - border
    origin_y = y0 + top - border
    result = []

    for row in rows:
        if not isinstance(row, dict):
            continue

        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            continue

        try:
            rx, ry, rw, rh = (
                int(round(float(row[key]))) for key in ("x", "y", "w", "h")
            )
        except (KeyError, TypeError, ValueError, OverflowError):
            continue

        if rw <= 0 or rh <= 0:
            continue

        ax = max(border, rx)
        ay = max(border, ry)
        bx = min(crop.shape[1] - border, rx + rw)
        by = min(crop.shape[0] - border, ry + rh)
        if bx <= ax or by <= ay:
            continue

        if not np.any(crop[ay:by, ax:bx, 0] == 0):
            continue

        result.append({
            **row,
            "text": text.strip(),
            "x": origin_x + ax,
            "y": origin_y + ay,
            "w": bx - ax,
            "h": by - ay,
        })

    return result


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
        rows = read_pin_caption(native,reader,mx/sx,my/sy)
        for row in rows or reader.recognize_bgr(native, upscale=3) or []:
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
