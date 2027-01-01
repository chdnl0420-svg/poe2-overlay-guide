import hashlib
import time
from dataclasses import replace

import cv2
import numpy as np

from . import demo_recording as demo, game_frames, guide_control, input_options
from . import vision_score_scene as scene, vision_session as session


def follows(step, previous, target, tick):
    if tick is None:
        return False
    if step == "point_stash":
        return True
    required = {"open_stash": "point_stash", "point_close": "open_stash", "close_stash": "point_close"}
    return bool(previous and step in required and previous["step"] == required[step]
                and previous["target"] == target and previous["tick"] == tick
                and previous["until"] > time.monotonic())


def personal_label(rows, point):
    x, y = point
    same = [r for r in rows if abs(r["y"] + r["h"]/2 - y) <= 6]
    centered = [r for r in same if abs(r["x"] + r["w"]/2 - x) <= 5]
    if len(centered) != 1 or "".join(centered[0]["text"].split()) != "보관함":
        return False
    start = centered[0]["x"]
    return not any(r is not centered[0] and r["x"] < start and
                   start - r["x"] - r["w"] <= 10 and r["w"] > 3 for r in same)


def matching_label(prior, current, point):
    if prior.shape != current.shape:
        return False
    h,w = current.shape[:2]
    x,y = point
    if not (28 < x < 932 and 9 < y < 567):
        return False
    region = np.s_[round((y-8)*h/576):round((y+8)*h/576),round((x-28)*w/960):round((x+16)*w/960)]
    a,b = prior[region],current[region]
    if a.size == 0 or np.count_nonzero(a.min(2)>120) < 12:
        return False
    changed = cv2.absdiff(a,b).max(2)
    return bool(changed.max() < 80 and (changed > 30).mean() < .006)


def save_observation(folder, name, frame, stamp, cursor):
    pixels = demo.mask_chat_only_bgr(frame, copy=True, fail_closed=True)[0]
    h, w = pixels.shape[:2]
    pixels[round(.40*h):round(.86*h), :round(.40*w)] = 0
    ok, image = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("시연 화면 저장 실패")
    path = folder / (name + ".png")
    data = image.tobytes()
    path.write_bytes(data)
    return dict(file=path.name, captured=stamp, cursor=list(cursor), sha256=hashlib.sha256(data).hexdigest())


def observed(reader, raw, stamp, close):
    small = cv2.resize(raw, (960, 576), interpolation=cv2.INTER_AREA)
    if session._score_frame_safety(small) or demo._pause_menu(small) or scene._confirmation_visible(small):
        raise RuntimeError("다른 창이 열려 시연을 멈췄습니다.")
    reader.bind(small, raw, stamp)
    if close:
        point = scene._stash_close(small)
        if not point or not scene.personal_stash_visible(small):
            raise RuntimeError("개인 보관함과 닫기 표시를 확인하지 못했습니다.")
        view = scene.Scene("stash", (scene.Target("close", point),), frame=small, signals=("personal",))
        label = "close"
    else:
        if not input_options.can_open(raw):
            raise RuntimeError("다른 화면 위에서는 개인 보관함을 열 수 없습니다.")
        view = reader.read(small, "hideout", "", None, False, False, private_hub=True)
        if not view or view.screen != "hideout":
            raise RuntimeError("은신처 화면을 확인하지 못했습니다.")
        view = replace(view, frame=small)
        label = "stash"
    choices = [a for a in scene.guided_options(view, ()) if a.kind == "click" and a.label == label]
    if len(choices) != 1:
        raise RuntimeError("유일한 안전 시연 대상을 확인하지 못했습니다.")
    x, y = choices[0].point
    if not close:
        for left, right in ((43,86),(34,22)):
            box = max(0,x-left),y-14,min(960,x+right),y+13
            for scale in (2.,4.,7.):
                rows = [dict(r, x=r["x"]+box[0], y=r["y"]+box[1]) for r in reader.region(small,box,scale)]
                if personal_label(rows,(x,y)):
                    break
                if any("길드" in "".join(r["text"].split()) and r["x"] <= x+5 for r in rows):
                    raise RuntimeError("길드 보관함 표지와 겹쳐 시연하지 않았습니다.")
            else:
                raise RuntimeError("개인 보관함 표지와 주변 글씨를 구분하지 못했습니다.")
    return view, choices[0]


def validate_walk(reader, raw, stamp, step):
    if step not in guide_control.WALK_STEPS or not input_options.can_open(raw):
        raise RuntimeError("게임 화면에서 이동 시연을 할 수 없습니다.")
    small = cv2.resize(raw,(960,576),interpolation=cv2.INTER_AREA)
    reader.bind(small,raw,stamp)
    view = reader.read(small,"hideout","",None,False,False,private_hub=True)
    if view and view.screen == "hideout" and view.inventory_closed:
        for option in scene.guided_options(replace(view,frame=small),guide_control.WALK_STEPS):
            if option.kind == "play" and option.keys == (step,) and not option.point:
                return option
    raise RuntimeError("현재 화면의 가이드 선택지에 이 이동이 없습니다.")


def record_walk(step, folder, zone, key, capture, send, check):
    reader = scene.Reader()
    try:
        reader.warmup()
        first = capture()
        action = validate_walk(reader,*first[:2],step)
        before = save_observation(folder,"before",*first)
        current = capture()
        if (current[2] != first[2] or current[1] <= first[1]
                or validate_walk(reader,*current[:2],step) != action):
            raise RuntimeError("시연 도중 이동 선택지 또는 커서가 바뀌었습니다.")
    finally:
        reader.close()
    check()
    issued = time.monotonic()
    receipt = send("press_key",dict(keys=key,holdMs=180),current[1])
    completed = time.monotonic()
    after = capture()
    while after[1] < completed+.32:
        if after[2] != current[2] or not input_options.can_open(after[0]):
            raise RuntimeError("시연 중 다른 창이나 커서 이동을 감지했습니다.")
        after = capture()
    if after[2] != current[2] or not input_options.can_open(after[0]):
        raise RuntimeError("시연 후 화면을 확인하지 못했습니다.")
    proof = save_observation(folder,"observed",*current)
    end = save_observation(folder,"after",*after)
    check()
    item = dict(version=1,source="guide_computer_use_demo",autonomous=False,step=step,series=folder.name,
                request_id=folder.name,zone=zone,before=before,proof=proof,after=end,observed=current[1],
                input="press_key",key=receipt["keys"],holdMs=receipt["holdMs"],released=receipt["releasedAtTick"],
                issued=issued,completed=completed,created_at=time.time(),outcome="needs_review")
    guide_control._write(folder / "evidence.json",item)
    return None,dict(state="recorded",message="이동 시연 저장 완료",series=folder.name,outcome=item["outcome"])


def record(step, folder, previous, source, target, rect, signature, watch, send, *, walk_key=None):
    from . import controller
    tracker = session._build_zone_tracker(controller=controller)
    tracker.bind_target(*target[1:])
    tracker.poll(force=True)
    zone = tracker.instance_key
    if not zone.lower().startswith("hideout"):
        raise RuntimeError("현재 게임의 은신처 기록을 확인할 수 없습니다.")
    if step in guide_control.WALK_STEPS:
        if walk_key not in ("W","A","S","D"):
            raise RuntimeError("시연 이동 키 오류")
    elif step != "point_stash" and (not follows(step, previous, target, demo._last_input_tick())
            or previous["zone"] != zone or previous["rect"] != rect or previous["config"] != signature):
        raise RuntimeError("이전 시연과 같은 환경이 아닙니다.")
    def check():
        watch()
        if tracker.poll(force=True) != ("hideout",False) or tracker.instance_key != zone:
            raise RuntimeError("시연 중 구역이 변경되었습니다.")
    def capture():
        check()
        frame, bounds, stamp = game_frames.current_client_frame(source=source, target=target, after=time.monotonic())
        if bounds != rect:
            raise RuntimeError("게임 화면 크기가 변경되었습니다.")
        cursor = game_frames._cursor()
        return frame, stamp, (cursor[0]-rect[0],cursor[1]-rect[1])
    folder.mkdir(parents=True, exist_ok=False)
    if step in guide_control.WALK_STEPS:
        return record_walk(step,folder,zone,walk_key,capture,send,check)
    aim = step in ("point_stash", "point_close")
    close = step in ("point_close", "close_stash")
    reader = scene.Reader()
    try:
        reader.warmup()
        first = capture()
        view, action = observed(reader,*first[:2],close)
        point = round(action.point[0]*rect[2]/960),round(action.point[1]*rect[3]/576)
        if not aim and (point != previous["point"] or first[2] != point):
            raise RuntimeError("확인한 시연 표지 또는 커서가 이동했습니다.")
        before = save_observation(folder, "before", *first)
        current = capture()
        latest, choice = observed(reader,*current[:2],close)
        if (action != choice or current[2] != first[2] or not first[1] < current[1]
                or not scene.stable_target_patch(view,latest,action.point)):
            raise RuntimeError("시연 표지가 달라졌습니다.")
    finally:
        reader.close()
    verified = current
    current = capture()
    if current[2] != verified[2] or not 0 < current[1] - verified[1] <= .55:
        raise RuntimeError("입력 직전 화면 시각 또는 커서가 바뀌었습니다.")
    if close:
        small = cv2.resize(current[0],(960,576),interpolation=cv2.INTER_AREA)
        if (not scene.personal_stash_visible(small) or scene._stash_close(small) != action.point
                or session._score_frame_safety(small) or demo._pause_menu(small)):
            raise RuntimeError("닫기 직전 개인 보관함을 확인할 수 없습니다.")
    elif not input_options.can_open(current[0]) or not matching_label(verified[0],current[0],action.point):
        raise RuntimeError("입력 직전 개인 보관함 글자나 화면이 바뀌었습니다.")
    absolute = rect[0]+point[0],rect[1]+point[1]
    series = folder.name if step == "point_stash" else previous["series"]
    item = dict(version=1, source="guide_computer_use_demo", autonomous=False, step=step,
                series=series, request_id=folder.name, zone=zone, before=before, point=list(point),
                observed=current[1], issued=time.monotonic(), created_at=time.time(), outcome="unverified")
    check()
    if game_frames._cursor() != (rect[0]+current[2][0],rect[1]+current[2][1]):
        raise RuntimeError("입력 직전 커서가 바뀌었습니다.")
    if aim:
        send("mouse_curve",dict(x=absolute[0],y=absolute[1],duration=90),current[1])
        item["input"] = "mouse_curve"
    else:
        receipt = send("click",dict(x=absolute[0],y=absolute[1],button="left",aimed=True,holdMs=40),current[1])
        if receipt.get("button") != "left" or receipt.get("ctrl") is not False or receipt.get("holdMs") != 40:
            raise RuntimeError("시연 입력 기록이 요청과 다릅니다.")
        item.update(input="click", clicks=receipt["clicks"], released=receipt["releasedAtTick"],
                    button=receipt["button"], ctrl=receipt["ctrl"])
    item["completed"] = time.monotonic()
    manifest = folder / "evidence.json"
    guide_control._write(manifest,item)
    consecutive = 0
    while True:
        after = capture()
        if after[2] != point:
            raise RuntimeError("시연 후 커서 위치가 변경되었습니다.")
        if aim:
            item["outcome"] = "pointed"
            break
        result = cv2.resize(after[0],(960,576),interpolation=cv2.INTER_AREA)
        matches = (input_options.can_open(after[0]) and not scene.paired_storage_panels(result)
                   if close else scene.personal_stash_visible(result))
        consecutive = consecutive+1 if matches else 0
        if consecutive >= 2:
            item["outcome"] = "closed" if close else "personal_stash"
            break
        if time.monotonic() - item["completed"] >= 2.8:
            break
    item["proof"] = save_observation(folder, "observed", *current)
    item["after"] = save_observation(folder, "after", *after)
    check()
    guide_control._write(manifest,item)
    if item["outcome"] == "unverified":
        raise RuntimeError("결과가 미확정인 시연은 학습에서 제외했습니다.")
    flow = dict(step=step, target=target, rect=rect, point=point, zone=zone, series=series, config=signature,
                tick=demo._last_input_tick(), until=time.monotonic()+120.)
    return flow, dict(state="recorded", message="가이드 시연 녹화 완료", series=series, outcome=item["outcome"])
