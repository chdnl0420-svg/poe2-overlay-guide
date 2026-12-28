import re
import threading
import cv2
import numpy as np


_MAP_TITLE_OCR_LOCK = threading.Lock()
_MAP_TITLE_OCR_REF = None
_MAP_TITLE_OCR_CLS = None


def _is_red_close_at(frame, x, y, *, min_y=24, max_y=None):
    h,w = frame.shape[:2]
    if not (8 < x < w-8 and min_y < y < (h*.20 if max_y is None else max_y)):
        return False
    if y - 6 < 0 or y + 7 > h or x - 6 < 0 or x + 7 > w:
        return False
    b,g,r = cv2.split(frame[y-6:y+7,x-6:x+7].astype(np.int16))
    if (r-b > 32).sum() < 40 or (r-g > 15).sum() < 40:
        return False
    for dy in (-2,2):
        for dx in (-2,2):
            if r[5+dy:8+dy,5+dx:8+dx].max() < 125:
                return False
    return bool(r[5:8,5:8].max() >= 135)


def close_point(frame, x, y, *, recap=False):
    h,w = frame.shape[:2]
    if (h,w)==(576,960) and ((x,y)==(475,120) or (recap and (x,y)==(643,206))):
        return bool(_is_red_close_at(frame, x, y, min_y=24)) if y < h*.20 else bool(
            (cv2.split(frame[y-6:y+7,x-6:x+7].astype(np.int16))[2] - cv2.split(frame[y-6:y+7,x-6:x+7].astype(np.int16))[0] > 32).sum() >= 40
            and (cv2.split(frame[y-6:y+7,x-6:x+7].astype(np.int16))[2] - cv2.split(frame[y-6:y+7,x-6:x+7].astype(np.int16))[1] > 15).sum() >= 40
            and all(cv2.split(frame[y-6:y+7,x-6:x+7].astype(np.int16))[2][5+dy:8+dy,5+dx:8+dx].max() >= 125 for dy in (-2,2) for dx in (-2,2))
            and cv2.split(frame[y-6:y+7,x-6:x+7].astype(np.int16))[2][5:8,5:8].max() >= 135
        )
    return bool(_is_red_close_at(frame, x, y, min_y=24))


def _has_7tab_waypoint_close(frame):
    if frame is None or frame.shape[:2] != (576, 960):
        return False
    # Actual GameFrames DPI-aware 960x576 close X around (600, 14..15)
    for cy in range(10, 35):
        for cx in range(595, 616):
            if _is_red_close_at(frame, cx, cy, min_y=6):
                return True
    # Secondary scaled range (746..754, 19..27)
    for cy in range(19, 28):
        for cx in range(746, 755):
            if _is_red_close_at(frame, cx, cy, min_y=16):
                return True
    return False


def bag_mask(frame):
    if frame is None or frame.shape[:2] != (576,960):
        return None
    squares = frame[320:455,622:946].reshape(5,27,12,27,3)
    return (squares[:,3:24,:,3:24].max(axis=4) > 26).mean(axis=(1,3)) > .11


def bag_fits(cells, width, height):
    return bool((~np.lib.stride_tricks.sliding_window_view(cells,(height,width)).any(axis=(-1,-2))).any())


def same_gear(before, after):
    if before is None or after is None or before.shape != after.shape or before.shape[:2] != (576,960):
        return False
    diff = cv2.absdiff(before[75:309,649:921],after[75:309,649:921])
    if cv2.boxFilter(diff,cv2.CV_32F,(14,14)).max() < 15:
        return True
    for x,channel in ((718,2),(851,0)):
        area=np.s_[269:306,x-9:x+9]
        fluid=np.zeros((37,18),bool)
        for frame in (before,after):
            bottle=frame[area].astype(np.int16)
            fluid|=(bottle[:,:,channel]>55)&(bottle[:,:,channel]>bottle[:,:,1]+30)
        diff[194:231,x-658:x-640][fluid]=0
    return cv2.boxFilter(diff,cv2.CV_32F,(14,14)).max() < 15


def marsh_camp(frame, zone):
    if zone != "모래에 휩쓸린 습지" or frame.shape[:2] != (576,960):
        return False
    b,g,r = cv2.split(frame.astype(np.int16))
    portal = (b[168:268,426:534] > 206) & (r[168:268,426:534] > 149)
    waypoint = (b[272:348,207:319]-r[272:348,207:319]) > 65
    return bool((portal.sum() > 360 and waypoint.sum() > 740) or portal_marker(frame,"return",zone))


def inventory_change(before,after):
    first,last = bag_mask(before),bag_mask(after)
    if first is None or last is None:
        return None
    return {"newCells":int((last & ~first).sum()), "free":int((~last).sum()),
            "gearUnchanged":bool(same_gear(before,after))}


def portal_marker(frame,action,origin):
    from .poe2_quest_goal_matcher import _label_features
    if frame.shape[:2]!=(576,960) or action not in ("enter_portal","return"):
        return None
    if action=="return" and origin!="모래에 휩쓸린 습지":
        return None
    tpl=_label_features()["towngate" if action=="enter_portal" else "marshreturn"]
    top=38 if action=="return" else 68
    area=cv2.cvtColor(frame[top:421,24:954],cv2.COLOR_BGR2GRAY)
    _,score,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(area,tpl,cv2.TM_CCOEFF_NORMED))
    x,y=x+24+tpl.shape[1]//2,y+top+tpl.shape[0]//2
    if score<.72 or not 68<x<915 or not top+10<y<410:
        return None
    halo=cv2.cvtColor(frame[y+9:y+140,x-64:x+64],cv2.COLOR_BGR2HSV)
    ring=cv2.inRange(halo,(88,20,175),(133,255,255))
    if cv2.countNonZero(ring)>900 and cv2.countNonZero(ring[:,:64])>200 and cv2.countNonZero(ring[:,64:])>200:
        return x,y
    return None


def private_label(frame,x,y):
    from .poe2_quest_goal_matcher import normalize_ko_text
    if not 40<x<frame.shape[1]-40 or not 20<y<frame.shape[0]-20:
        return None
    dark=cv2.cvtColor(frame[y-5:y+6,x-35:x+36],cv2.COLOR_BGR2GRAY).min(axis=0)<24
    if not dark[35]:
        return None
    left=right=35
    while left and dark[left-1]:
        left-=1
    while right<70 and dark[right+1]:
        right+=1
    if not 29<=right-left+1<=40:
        return None
    cx=x+(left+right+1)//2-35
    rows=passive_text(frame[y-11:y+11,cx-22:cx+22])
    if len(rows)==1 and normalize_ko_text(rows[0]["text"])=="보관함":
        return cx,y


def stash_marker(frame):
    from .poe2_quest_goal_matcher import _label_features
    if frame.shape[:2]!=(576,960):
        return None
    label=_label_features()["stash"]
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    scores=cv2.matchTemplate(gray[74:426,70:820],label,cv2.TM_CCOEFF_NORMED)
    guild=_label_features().get("guild")
    if guild is not None:
        guild_scores=cv2.matchTemplate(gray[74:426,70:820],guild,cv2.TM_CCOEFF_NORMED)
        confidence=guild_scores.max()
        if confidence>=.75:
            guild_pixels=guild_scores>=max(.65,confidence-.12)
            ys,xs=np.where(guild_pixels)
            for u,v in zip(xs,ys):
                scores[max(0,v-14):v+15,max(0,u-30):u+guild.shape[1]+1]=0
            _,best,_,(bx,by)=cv2.minMaxLoc(scores)
            if best>=.76:
                others=scores.copy()
                others[max(0,by-12):by+13,max(0,bx-24):bx+25]=0
                if others.max()>=.72:
                    return None
                return bx+70+label.shape[1]//2,by+74+label.shape[0]//2
    found=[]
    for _ in range(3):
        _,score,_,(x,y)=cv2.minMaxLoc(scores)
        if score<.7:
            break
        point=private_label(frame,x+70+label.shape[1]//2,y+74+label.shape[0]//2)
        if point:
            found.append(point)
        scores[max(0,y-10):y+11,max(0,x-24):x+25]=0
    return found[0] if len(found)==1 else None


def service_label(frame, action, origin):
    from .poe2_quest_goal_matcher import PersistentWinRtOcr, normalize_ko_text
    if action not in ("open_stash","enter_portal","return") or not origin:
        return None
    if action=="open_stash" and "은신처" in origin:
        return stash_marker(frame)
    engine=PersistentWinRtOcr("ko")
    try:
        if action!="open_stash":
            return portal_marker(frame,action,origin) or read_portal(frame,action,origin,engine)
        if origin=="모래에 휩쓸린 습지" and frame.shape[:2]==(576,960):
            from .poe2_quest_goal_matcher import stash_pair
            pair=stash_pair(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY))
            if pair:
                x,y=pair[1]
                for dy,scale in ((0,4),(-1,3),(1,3)):
                    lines=engine.recognize_bgr(frame[y-9+dy:y+9+dy,x-32:x+32],upscale=scale)
                    if len(lines)==1 and normalize_ko_text(lines[0]["text"]) in ("보관함","보간함","보한함"):
                        return x,y
                return None
            for x,y,gx,gy in ((164,126,164,100),(374,221,364,188)):
                stash=engine.recognize_bgr(frame[y-9:y+9,x-22:x+22],upscale=4)
                if not any(normalize_ko_text(r["text"])=="보관함" for r in stash):
                    continue
                guild=engine.recognize_bgr(frame[gy-9:gy+9,gx-34:gx+34],upscale=4)
                if any(normalize_ko_text(r["text"]).startswith("길드보") for r in guild):
                    return x,y
        lines=engine.recognize_bgr(frame[74:426,70:820],upscale=3.5)
    finally:
        engine.close()
    matches=[(int(70+r["x"]+r["w"]/2),int(74+r["y"]+r["h"]/2)) for r in lines
             if normalize_ko_text(r["text"])=="보관함" and 6<=r["h"]<=20]
    if not matches:
        for row in lines:
            title=normalize_ko_text(row["text"])
            if not title.endswith("보관함") or "길드" in title or not 6<=row["h"]<=20:
                continue
            x=70+row["x"]+row["w"]-12
            y=74+row["y"]+row["h"]//2
            point=private_label(frame,x,y)
            if point:
                matches.append(point)
    return matches[0] if len(matches)==1 else None


def storage_tab(frame):
    from .poe2_quest_goal_matcher import PersistentWinRtOcr, normalize_ko_text
    if frame is None or frame.shape[:2]!=(576,960):
        return None
    engine=PersistentWinRtOcr("ko")
    try:
        for y in range(203,61,-12):
            row=frame[y-7:y+7,368:466]
            grey=cv2.cvtColor(row,cv2.COLOR_BGR2GRAY)
            if grey[:,28:].max()>=110 or grey[:,:26].max()<130:
                continue
            for threshold in (109,110,111):
                patch=cv2.cvtColor((grey[:,:26]>threshold).astype(np.uint8)*255,cv2.COLOR_GRAY2BGR)
                lines=engine.recognize_bgr(patch,upscale=5)
                if len(lines)==1 and normalize_ko_text(lines[0]["text"])=="창고":
                    return 379,y
    finally:
        engine.close()
    return None


def personal_tab_selected(frame):
    tab=storage_tab(frame)
    if not tab:
        return False
    _,y=tab
    return bool(frame[y-4:y+6,346:357,2].max()>=94 and
                frame[y-3:y+4,450:466,1].mean()>87 and frame[85:406,14:335].std()>1.5)


def same_bag_item(before,after):
    if before.shape!=after.shape or not before.size:
        return False
    if cv2.absdiff(before,after).mean()<8:
        return True
    first=cv2.cvtColor(before,cv2.COLOR_BGR2GRAY)
    current=cv2.cvtColor(after,cv2.COLOR_BGR2GRAY)
    return bool(first.std()>6 and current.std()>6 and
                cv2.matchTemplate(current,first,cv2.TM_CCOEFF_NORMED)[0,0]>.93)


def _portal_origin_matches(ocr_name, origin, normalize_fn):
    target=normalize_fn(origin)
    if not ocr_name or not target:
        return False
    if ocr_name in ("마을포털","마을포탈","보관함","길드보관함","거점"):
        return False
    if ocr_name==target or (len(target)>=3 and target in ocr_name):
        return True
    if origin=="모래에 휩쓸린 습지" and "모래" in ocr_name and "습지" in ocr_name:
        return True
    ko_target=re.sub(r"[^가-힣]","",target)
    ko_name=re.sub(r"[^가-힣]","",ocr_name)
    if len(ko_target)>=4 and len(ko_name)>=max(3,len(ko_target)-2):
        if any(tok in ko_name for tok in ("마을","포탈","포털","보관함","거점","상인")):
            return False
        from difflib import SequenceMatcher
        return SequenceMatcher(None,ko_target,ko_name).ratio()>=0.65
    return False


def portal_boxes(frame):
    if frame.shape[:2]!=(576,960):
        return
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    ring=cv2.inRange(hsv,(88,20,175),(133,255,255))
    ring=cv2.morphologyEx(ring,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    for r in cv2.findContours(ring,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h=cv2.boundingRect(r)
        if not 56<=w<=185 or not 64<=h<=185 or y<60 or y>425:
            continue
        l=max(4,x-12)
        top=max(0,y-26)
        right=min(960,x+w+34)
        crop=gray[top:y+3,l:right]
        text=cv2.inRange(crop,78,255)
        text=cv2.morphologyEx(text,cv2.MORPH_CLOSE,np.ones((2,6),np.uint8))
        for b in cv2.findContours(text,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
            u,v,bw,bh=cv2.boundingRect(b)
            if 30<=bw<=93 and 5<=bh<=19:
                yield l+u+bw//2-1,top+v+bh//2-1
        yield x+w//2,y-6


def read_portal(frame, action, origin, engine):
    from .poe2_quest_goal_matcher import _load_zone_catalog, normalize_ko_text
    for x,y in portal_boxes(frame):
        if not 68<x<915 or not 78<y<410:
            continue
        if action=="enter_portal":
            # Fit the full destination above the ring, including OCR padding.
            radius = 52
            caption = frame[y-8:y+9,x-radius:x+radius]
            readings = {}
            for scale in (4,5,3):
                rows = engine.recognize_bgr(caption,upscale=scale)
                if len(rows)!=1:
                    continue
                name = normalize_ko_text(rows[0]["text"])
                catalog = _load_zone_catalog()
                zone = catalog.get(name, {})
                if (zone.get("is_town") is True and name==normalize_ko_text(zone["name_ko"])
                        and name!=normalize_ko_text(origin)):
                    return x,y
                if not zone and len(name)>=5 and all("가"<=c<="힣" for c in name):
                    readings.setdefault(name, set()).add(scale)

            # Only after exact checks, swap one ㄷ/ㅌ initial, preserving vowel and final.
            for name, scales in readings.items():
                if len(scales)<2 or name==normalize_ko_text(origin):
                    continue
                matches = set()
                for i, syllable in enumerate(name):
                    initial, remainder = divmod(ord(syllable)-ord("가"), 21*28)
                    alternate = {3:16, 16:3}.get(initial)
                    if alternate is None:
                        continue
                    replacement = chr(ord("가")+alternate*21*28+remainder)
                    candidate = name[:i]+replacement+name[i+1:]
                    zone = catalog.get(candidate, {})
                    if zone.get("is_town") is True and candidate==normalize_ko_text(zone["name_ko"]):
                        matches.add(candidate)
                if len(matches)==1 and normalize_ko_text(origin) not in matches:
                    return x,y
        radius = 43 if action=="return" else 29
        crop = frame[max(0,y-8):min(576,y+9),max(0,x-radius):min(960,x+radius)]
        for scale in (4,5,3):
            names = [normalize_ko_text(row["text"]) for row in engine.recognize_bgr(crop,upscale=scale)]
            if action=="enter_portal" and any(n in ("마을포털","마을포탈") for n in names):
                return x,y
            if action=="return":
                for name in names:
                    if _portal_origin_matches(name,origin,normalize_ko_text):
                        return x,y
    return None


def changed_stacks(before,after):
    first,last=bag_mask(before),bag_mask(after)
    if first is None or last is None:
        return []
    result=[]
    for row,col in zip(*np.where(first & last)):
        y,x=320+27*int(row),622+27*int(col)
        delta=cv2.absdiff(before[y:y+27,x:x+27],after[y:y+27,x:x+27])
        if (delta[:13,:16].max(axis=2)>38).sum()>=8 and delta[13:].mean()<4:
            result.append([int(col),int(row)])
    return result


def checkpoint_map(frame):
    return _map_title(frame,"체크포인트")


def waypoint_layout(frame):
    """Fixed controls only. Panning moves the map behind both control strips."""
    if getattr(frame, "shape", ()) != (576, 960, 3) or not close_point(frame, 612, 32):
        return False
    tabs = cv2.cvtColor(frame[47:59, 420:540], cv2.COLOR_BGR2GRAY)
    for x in (438, 480, 521):
        tab = tabs[:, x-420-16:x-420+17]
        top, bottom = tab[:3].mean(), tab[-3:].mean()
        if not (30 < top < 85 and bottom < 42 and top-bottom > 10):
            return False
        # Bright lettering confined to the middle of each dark beveled tab.
        if not 9 <= cv2.countNonZero(cv2.inRange(tab[3:10, 10:23], 71, 255)) <= 62:
            return False
    # Cyan third icon between warm icons. The background can be land or black.
    warm = 0
    for y in (166, 197, 228, 259, 291, 322, 353):
        b, g, r, _ = cv2.mean(frame[y-5:y+6, 930:941])
        if y == 228:
            if not (85 < g < 165 and b-r > 14 and g-r > 10):
                return False
        elif 75 < g < 175 and r-b > 8 and g-b > 4:
            warm += 1
    return warm >= 5


def waypoint_map(frame):
    from ui_header_detector import detect_ui_headers
    detected_panels = set(detect_ui_headers(frame).visible_panels)
    return (
        (
            waypoint_layout(frame)
            or _map_title(frame, "순간이동")
            or ("waypoint" in detected_panels and _has_7tab_waypoint_close(frame))
        )
        and not (detected_panels - {"waypoint"})
    )


def _map_title(frame,title):
    global _MAP_TITLE_OCR_REF, _MAP_TITLE_OCR_CLS
    from . import poe2_quest_goal_matcher as _pqm
    normalize_ko_text=_pqm.normalize_ko_text
    ocr_cls=_pqm.PersistentWinRtOcr
    if frame is None or frame.shape[:2]!=(576,960):
        return False
    has_legacy_close=close_point(frame,612,32)
    has_7tab_close=(title=="순간이동" and _has_7tab_waypoint_close(frame))
    if not (has_legacy_close or has_7tab_close):
        return False
    crops=[]
    if has_legacy_close:
        crops.extend([(25,42,415,546,scale) for scale in (4,5,3)])
        if title=="순간이동":
            crops.extend([(21,42,425,542,3),(24,40,443,512,4)])
    if has_7tab_close:
        crops.extend([(2,34,415,550,scale) for scale in (5,4,3)])
        crops.extend([(8,38,520,680,scale) for scale in (5,4,3)])
    use_cached = (
        getattr(ocr_cls, "__module__", "") == _pqm.__name__
        and getattr(ocr_cls, "__name__", "") == "PersistentWinRtOcr"
    )
    def _title_matches(lines):
        for ln in lines:
            norm = normalize_ko_text(ln.get("text", ""))
            if norm == title:
                return True
            if has_7tab_close and title == "순간이동" and len(norm) == 4 and norm.startswith("순간이"):
                return True
        return False

    if use_cached:
        with _MAP_TITLE_OCR_LOCK:
            if _MAP_TITLE_OCR_REF is None or _MAP_TITLE_OCR_CLS is not ocr_cls:
                _MAP_TITLE_OCR_REF = ocr_cls("ko")
                _MAP_TITLE_OCR_CLS = ocr_cls
            ocr = _MAP_TITLE_OCR_REF
            for top,bottom,left,right,scale in crops:
                lines=ocr.recognize_bgr(frame[top:bottom,left:right],upscale=scale)
                if _title_matches(lines):
                    return True
            return False
    ocr=ocr_cls("ko")
    try:
        for top,bottom,left,right,scale in crops:
            lines=ocr.recognize_bgr(frame[top:bottom,left:right],upscale=scale)
            if _title_matches(lines):
                return True
        return False
    finally:
        ocr.close()

def stash_title(frame):
    from ui_header_detector import detect_ui_headers
    from .poe2_quest_goal_matcher import PersistentWinRtOcr,normalize_ko_text
    if (frame is None or frame.shape[:2]!=(576,960) or
            not close_point(frame,327,51) or not close_point(frame,938,51)):
        return None
    panels=detect_ui_headers(frame).visible_panels
    if panels not in ({"inventory","social"},{"inventory","stash"},{"inventory"}):
        return None
    ocr=PersistentWinRtOcr("ko")
    try:
        lines=ocr.recognize_bgr(frame[41:65,106:245],upscale=4)
        title=normalize_ko_text(lines[0]["text"]) if len(lines)==1 else ""
        if title=="길드보관함":
            return "guild_stash"
        if title=="보관함" and "stash" in panels:
            return "stash"
    finally:
        ocr.close()
    return None

def passive_text(patch):
    global _MAP_TITLE_OCR_REF, _MAP_TITLE_OCR_CLS
    from . import poe2_quest_goal_matcher as _pqm
    ocr_cls = _pqm.PersistentWinRtOcr
    use_cached = (
        getattr(ocr_cls, "__module__", "") == _pqm.__name__
        and getattr(ocr_cls, "__name__", "") == "PersistentWinRtOcr"
    )
    if use_cached:
        with _MAP_TITLE_OCR_LOCK:
            if _MAP_TITLE_OCR_REF is None or _MAP_TITLE_OCR_CLS is not ocr_cls:
                _MAP_TITLE_OCR_REF = ocr_cls("ko")
                _MAP_TITLE_OCR_CLS = ocr_cls
            return _MAP_TITLE_OCR_REF.recognize_bgr(patch, upscale=4)
    ocr=ocr_cls("ko")
    try:
        return ocr.recognize_bgr(patch,upscale=4)
    finally:
        ocr.close()


def passive_points(frame):
    numbers=[int(r["text"]) for r in passive_text(frame[23:44,830:948])
             if r["x"]>=80 and r["text"].isdigit() and len(r["text"])<=2]
    return numbers[0] if len(numbers)==1 else None


def passive_text_matches(text, node):
    from .poe2_quest_goal_matcher import normalize_ko_text
    target = normalize_ko_text(node)
    norm = normalize_ko_text(text)
    if not target or not norm:
        return False
    stem = re.sub(r"\d+(?:증가|감소|추가|감폭|증폭)?$", "", norm)
    if norm == target or stem == target:
        return True
    if len(target) >= 3 and stem.endswith(target):
        prefix = stem[:-len(target)]
        if prefix.endswith(("시", "로", "의", "및")) or "및" not in prefix:
            return True
    return False


def passive_tooltip_detail(frame, x, y, node):
    from .poe2_quest_goal_matcher import _label_features, normalize_ko_text
    roi = frame[max(50, y - 205):min(470, y + 205), max(6, x - 180):min(950, x + 180)]
    if roi.size == 0:
        return False, []
    label = _label_features()["allocate"]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    tpl_score = (
        float(cv2.minMaxLoc(cv2.matchTemplate(gray, label, cv2.TM_CCOEFF_NORMED))[1])
        if (roi.shape[0] >= label.shape[0] and roi.shape[1] >= label.shape[1])
        else 0.0
    )
    lines = passive_text(roi)
    if tpl_score < 0.78 and not any("클릭하여할당" in normalize_ko_text(r["text"]) for r in lines):
        return False, lines
    target = normalize_ko_text(node)
    if not target:
        return False, lines
    matched = any(passive_text_matches(r["text"], target) for r in lines)
    return matched, lines


def passive_tooltip(frame, x, y, node):
    matched, _ = passive_tooltip_detail(frame, x, y, node)
    return matched


def passive_apply_point(frame):
    from .poe2_quest_goal_matcher import normalize_ko_text
    hits=[(380+int(r["x"]+r["w"]/2),480+int(r["y"]+r["h"]/2))
          for r in passive_text(frame[480:525,380:480]) if normalize_ko_text(r["text"])=="적용"]
    return hits[0] if len(hits)==1 else None
