import cv2
import numpy as np


def close_point(frame, x, y):
    h,w = frame.shape[:2]
    if not (8 < x < w-8 and 24 < y < h*.20):
        return False
    b,g,r = cv2.split(frame[y-6:y+7,x-6:x+7].astype(np.int16))
    if (r-b > 32).sum() < 40 or (r-g > 15).sum() < 40:
        return False
    for dy in (-2,2):
        for dx in (-2,2):
            if r[5+dy:8+dy,5+dx:8+dx].max() < 125:
                return False
    return r[5:8,5:8].max() >= 135


def bag_mask(frame):
    if frame is None or frame.shape[:2] != (576,960):
        return None
    squares = frame[320:455,622:946].reshape(5,27,12,27,3)
    return (squares[:,3:24,:,3:24].max(axis=4) > 26).mean(axis=(1,3)) > .11


def same_gear(before, after):
    if before is None or after is None or before.shape != after.shape or before.shape[:2] != (576,960):
        return False
    diff = cv2.absdiff(before[75:309,649:921],after[75:309,649:921])
    return cv2.boxFilter(diff,cv2.CV_32F,(14,14)).max() < 15


def marsh_camp(frame, zone):
    if zone != "모래에 휩쓸린 습지" or frame.shape[:2] != (576,960):
        return False
    b,g,r = cv2.split(frame.astype(np.int16))
    portal = (b[168:268,426:534] > 206) & (r[168:268,426:534] > 149)
    waypoint = (b[272:348,207:319]-r[272:348,207:319]) > 65
    return portal.sum() > 360 and waypoint.sum() > 740
