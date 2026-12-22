import cv2
import numpy as np


def anchored_scenery(before, current, box, shift):
    """Return True only when the candidate is confidently anchored to scenery.

    shift is the expected (dx, dy) displacement from before to current.
    aimX and aimY are coordinates in current.
    """
    if not isinstance(box, dict):
        return False

    if box.get("kind") not in ("motion", "boss_hold"):
        return False

    if box.get("frozen") or box.get("damageConfirmed"):
        return False

    if (
        not isinstance(before, np.ndarray)
        or not isinstance(current, np.ndarray)
        or before.shape != current.shape
        or before.ndim != 3
        or before.shape[2] != 3
        or before.dtype != np.uint8
        or current.dtype != np.uint8
    ):
        return False

    try:
        x = int(round(float(box["aimX"])))
        y = int(round(float(box["aimY"])))
        dx, dy = shift
        dx = int(round(float(dx)))
        dy = int(round(float(dy)))
    except (KeyError, TypeError, ValueError, OverflowError):
        return False

    h, w = current.shape[:2]

    if x < 16 or y < 18 or x + 16 > w or y + 18 > h:
        return False

    def blue_mask(bgr):
        b, g, r = cv2.split(bgr.astype(np.int16))
        return (b > g + 8) & (b >= 85) & (b > r + 5)

    def textured(gray, valid, minimum):
        if np.count_nonzero(valid) < minimum:
            return False

        values = gray[valid].astype(np.float32)
        if values.std() < 8.0:
            return False

        gray16 = gray.astype(np.int16)
        horizontal = valid[:, 1:] & valid[:, :-1]
        vertical = valid[1:, :] & valid[:-1, :]

        edges_x = np.abs(np.diff(gray16, axis=1)) >= 10
        edges_y = np.abs(np.diff(gray16, axis=0)) >= 10

        edge_count = (
            np.count_nonzero(edges_x & horizontal)
            + np.count_nonzero(edges_y & vertical)
        )
        return edge_count >= minimum * 0.12

    def prepare(bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        blue = blue_mask(bgr)

        if blue.any():
            gray = cv2.inpaint(
                gray,
                blue.astype(np.uint8) * 255,
                2,
                cv2.INPAINT_TELEA,
            )

        return gray, blue

    def match_patch(cx, cy, pw, ph, expected_x, expected_y, radius):
        left = cx - pw // 2
        top = cy - ph // 2

        if left < 0 or top < 0 or left + pw > w or top + ph > h:
            return None

        predicted_left = left - expected_x
        predicted_top = top - expected_y

        sx = max(0, predicted_left - radius)
        sy = max(0, predicted_top - radius)
        ex = min(w, predicted_left + pw + radius)
        ey = min(h, predicted_top + ph + radius)

        if ex - sx < pw or ey - sy < ph:
            return None

        template_bgr = current[top:top + ph, left:left + pw]
        search_bgr = before[sy:ey, sx:ex]

        template, template_blue = prepare(template_bgr)
        search, search_blue = prepare(search_bgr)

        minimum = int(pw * ph * 0.60)

        if not textured(template, ~template_blue, minimum):
            return None

        scores = cv2.matchTemplate(
            search, template, cv2.TM_CCOEFF_NORMED
        )

        if not np.isfinite(scores).all():
            return None

        _, score, _, (mx, my) = cv2.minMaxLoc(scores)

        matched = search[my:my + ph, mx:mx + pw]
        matched_blue = search_blue[my:my + ph, mx:mx + pw]
        valid = ~(template_blue | matched_blue)

        if not textured(matched, valid, minimum):
            return None

        if not textured(template, valid, minimum):
            return None

        return (
            left - (sx + mx),
            top - (sy + my),
            float(score),
            scores,
            mx,
            my,
        )

    references = []

    for ux, uy in ((0, -1), (0, 1), (1, 0), (-1, 0)):
        best = None

        for distance in (58, 48, 70):
            result = match_patch(
                x + ux * distance,
                y + uy * distance,
                18,
                18,
                dx,
                dy,
                9,
            )

            if result is None:
                continue

            rx, ry, score, scores, mx, my = result

            if score < 0.78:
                continue

            alternatives = scores.copy()
            alternatives[
                max(0, my - 2):my + 3,
                max(0, mx - 2):mx + 3,
            ] = -1.0

            if score - float(alternatives.max()) < 0.055:
                continue

            if best is None or score > best[2]:
                best = (rx, ry, score)

            if score >= 0.94:
                break

        if best is not None:
            references.append(best)

    if len(references) < 2:
        return False

    # Require pairwise agreement from distinct compass directions.
    clusters = []

    for bits in range(1, 1 << len(references)):
        group = [
            reference
            for i, reference in enumerate(references)
            if bits & (1 << i)
        ]

        if len(group) < 2:
            continue

        if all(
            (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 <= 4
            for i, a in enumerate(group)
            for b in group[i + 1:]
        ):
            clusters.append(group)

    if not clusters:
        return False

    clusters.sort(
        key=lambda group: (len(group), sum(p[2] for p in group)),
        reverse=True,
    )

    consensus = clusters[0]
    median = np.median(
        np.asarray([p[:2] for p in consensus], dtype=np.float32),
        axis=0,
    )

    for group in clusters[1:]:
        if len(group) != len(consensus):
            break

        other = np.median(
            np.asarray([p[:2] for p in group], dtype=np.float32),
            axis=0,
        )

        if np.linalg.norm(median - other) > 2.0:
            return False

    ref_dx, ref_dy = np.rint(median).astype(int)

    center = match_patch(
        x, y, 32, 36, int(ref_dx), int(ref_dy), 2
    )

    if center is None:
        return False

    local_dx, local_dy, score, _, _, _ = center

    if score < 0.65:
        return False

    left = x - 16
    top = y - 18
    old_left = left - local_dx
    old_top = top - local_dy

    old = before[old_top:old_top + 36, old_left:old_left + 32]
    new = current[top:top + 36, left:left + 32]

    if old.shape != (36, 32, 3) or new.shape != old.shape:
        return False

    valid = ~(blue_mask(old) | blue_mask(new))
    valid_count = int(np.count_nonzero(valid))

    if valid_count < 720:
        return False

    old_gray = cv2.cvtColor(old, cv2.COLOR_BGR2GRAY)
    new_gray = cv2.cvtColor(new, cv2.COLOR_BGR2GRAY)

    if not textured(old_gray, valid, 720):
        return False

    if not textured(new_gray, valid, 720):
        return False

    # Preserve color-only foreground changes.
    diff = cv2.absdiff(old, new).max(axis=2)

    if float(np.median(diff[valid])) >= 9.0:
        return False

    changed = valid & (diff > 22)

    if np.count_nonzero(changed) >= valid_count * 0.12:
        return False

    # Detect compact foreground movement even below the global 12% limit.
    def window_counts(mask):
        integral = cv2.integral(mask.astype(np.uint8))
        return (
            integral[8:, 8:]
            - integral[:-8, 8:]
            - integral[8:, :-8]
            + integral[:-8, :-8]
        )

    changed_counts = window_counts(changed)
    valid_counts = window_counts(valid)

    if np.any(
        (valid_counts >= 32)
        & (changed_counts >= 16)
        & (changed_counts >= valid_counts * 0.35)
    ):
        return False

    return True


def visible_motion(box, active_ids, rejected_ids, aligned):
    target_id = box.get("trackId")
    source = box.get("kind")

    if source != "motion":
        return not (source == "boss_hold" and target_id in rejected_ids)

    if target_id in rejected_ids:
        return False

    if target_id in active_ids:
        return True

    state = box.get("state")
    if state in {"LOST", "DEAD_CONFIRMED"}:
        return True

    return (
        state in {"DISCOVERED", "CANDIDATE"}
        and aligned
        and box.get("misses", 0) == 0
        and box.get("hits", 0) >= 2
        and box.get("flowMag", 0) >= 1.3
        and not box.get("motionFailShots", 0)
    )
