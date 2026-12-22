import cv2
import numpy as np

def appearance_score(current, patch):
    zero = np.zeros(current.shape[:2], np.float32)
    if not current.size or patch is None or not patch.size:
        return zero

    def features(img):
        b, g, r = cv2.split(img.astype(np.int16))
        hi = np.maximum(np.maximum(b, g), r)
        # Exclude saturated red overlays while retaining textured red sprites.
        red = (r > 180) & (g * 3 < r) & (b * 3 < r)
        blue = (b > 100) & (b - r > 40) & (b - g > 20)
        valid = (hi > 30) & (hi < 245) & ~red & ~blue
        x = np.clip((b - r) // 6 + 16, 0, 31)
        y = np.clip((g - b) // 6 + 16, 0, 31)
        return x * 32 + y, valid

    def histogram(idx, mask):
        h = np.bincount(idx[mask], minlength=1024).astype(np.float32)
        h = cv2.GaussianBlur(h.reshape(32, 32), (5, 5), 1.0)
        return h.ravel() / (h.sum() + 1e-8)

    p, pm = features(patch)
    c, cm = features(current)
    if pm.sum() < 200 or cm.sum() < 400:
        return zero
    if np.max(patch[pm].std(axis=0)) < 5:
        return zero
    fg, bg = histogram(p, pm), histogram(c, cm)
    posterior = fg / (fg + bg + 1e-6)
    score = posterior[c] * cm
    return cv2.boxFilter(score, cv2.CV_32F, (40, 40), normalize=True).clip(0, 1)

def track_after_roll(before, current, anchor, shift, patch=None):
    if before.shape != (576,960,3) or current.shape != before.shape or shift is None:
        return None
    ax, ay = map(round, anchor)
    dx, dy = map(round, shift)
    if abs(dx)>370 or abs(dy)>250:
        return None
    lx,rx=max(80,80+dx),min(880,880+dx)
    ty,by=max(65,65+dy),min(440,440+dy)
    def background(im):
        return cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(100,64),interpolation=cv2.INTER_AREA)
    first=background(before[ty-dy:by-dy,lx-dx:rx-dx])
    second=background(current[ty:by,lx:rx])
    if min(first.std(),second.std())<5 or cv2.matchTemplate(first,second,cv2.TM_CCOEFF_NORMED)[0,0]<.22:
        return None
    px, py = ax + dx, ay + dy
    x0, x1 = max(55, 55 + dx, px - 160), min(906, 906 + dx, px + 161)
    y0, y1 = max(55, 55 + dy, py - 160), min(456, 456 + dy, py + 161)
    if x1 - x0 < 40 or y1 - y0 < 40:
        return None
    if not (79 <= ax <= 882 and 79 <= ay <= 432):
        return None
    prev = before[y0-dy:y1-dy, x0-dx:x1-dx]
    curr = current[y0:y1, x0:x1]
    ref = before[ay-24:ay+24, ax-24:ax+24] if patch is None else patch
    def valid(im, x, y):
        b, g, r = cv2.split(im.astype(np.int16))
        blue = (b > 145) & (b - r > 45) & (b - g > 15)
        return ~blue & ((x - 480)**2 + (y - 288)**2 > 52**2)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = valid(curr, xx, yy) & valid(prev, xx-dx, yy-dy)
    if not mask.any():
        return None
    def gray(im):
        return cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    diff = cv2.absdiff(gray(curr), gray(prev)).astype(np.float32)
    m = mask.astype(np.float32)
    def box(a, k=40):
        return cv2.boxFilter(a, cv2.CV_32F, (k, k), normalize=False,
                             borderType=cv2.BORDER_CONSTANT)
    n = box(m)
    inv = 1.0 / np.maximum(n, 1)
    changed = (diff > 25) * m
    hits, total = box(changed), box(diff * m)
    cov, avg = hits * inv, total * inv
    ring = box(m, 100) - n
    rinv = 1.0 / np.maximum(ring, 1)
    bgcov = (box(changed, 100) - hits) * rinv
    ok = mask & (n >= 1320) & (ring >= 800) & (cov > 0.18)
    ok &= (avg > 13) & (cov > bgcov * .85)
    if not ok.any():
        return None
    appearance = appearance_score(curr,ref)
    dist = np.hypot(xx-px, yy-py)
    score = appearance**4 * np.exp(-dist/190) * np.minimum(cov,.65)
    ok &= appearance > .53
    ok &= ~((yy<105)&(xx>365)&(xx<595))
    score[~ok] = 0
    i, j = np.unravel_index(score.argmax(), score.shape)
    x, y = int(x0+j), int(y0+i)
    if np.any((score > 0.96*score[i, j]) & ((xx-x)**2 + (yy-y)**2 > 6400)):
        return None
    return (x, y) if score[i, j] > 0 else None
