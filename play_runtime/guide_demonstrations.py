import hashlib
import time
import uuid
from dataclasses import replace

import cv2
import numpy as np

from . import demo_recording as demo, game_frames, guide_control, input_options
from . import vision_score_scene as scene, vision_session as session
from .vision_score_scene import matching_label


def confirm_open(raw, small, *, titles=None):
    from ui_header_detector import detect_ui_headers
    if raw.shape == small.shape:
        return scene.personal_stash_visible(small)
    close = scene._stash_close(small)
    if (not close or not scene.paired_storage_panels(small) or not scene.stash_border_only(small,close)
            or scene._confirmation_visible(small) or session._score_frame_safety(small) or demo._pause_menu(small)):
        return False
    if titles:
        return same_titles(raw,titles,atlas=False)
    headers = detect_ui_headers(raw)
    if headers.visible_panels != {"stash","inventory"}:
        return False
    h,w = raw.shape[:2]
    areas = []
    for name in ("stash","inventory"):
        x,y,width,height = headers.boxes[name]
        if headers.scores.get(name,0.) < .8 or not y <= close[1]*h/576 < y+height:
            return False
        if name == "stash" and not 0 < x < x+width < close[0]*w/960:
            return False
        if name == "inventory" and not w/2 < x < x+width < w:
            return False
        areas.append(np.s_[y:y+height,x:x+width])
    if titles is not None:
        titles.extend((area,raw[area].copy()) for area in areas)
    return True


def follows(step, previous, target, tick):
    if tick is None:
        return False
    if step in ("point_stash","inspect_stash","point_device","inspect_atlas","observe_supply","inspect_inventory"):
        return True
    required = {"open_stash": "point_stash", "point_close": "inspect_stash", "close_stash": "point_close",
                "open_device":"point_device","point_atlas_close":"inspect_atlas","close_atlas":"point_atlas_close",
                "point_node":"inspect_atlas","select_node":"point_node",
                "point_inventory_close":"inspect_inventory","close_inventory":"point_inventory_close"}
    return bool(previous and step in required and previous["step"] == required[step]
                and previous["target"] == target and previous["tick"] == tick
                and previous["until"] > time.monotonic())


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


def clear_device(frame, point):
    ellipses, blue, mask = scene._portal_ellipses(frame)
    ellipses = ellipses + scene._portal_avoid_ellipses(frame,ellipses,blue,mask)
    return (not scene._inside_portal_ellipse(*point,ellipses,pad=18.)
            and scene._safe_device_point(*point,ellipses,blue,frame=frame,ring_pts=scene.rings(frame))==point)


def isolated_caption(prior,current,point,bounds):
    if prior.shape!=current.shape or prior.ndim!=3 or len(bounds)<2:
        return False
    h,w=prior.shape[:2]
    x,y=point
    if not 26<x<934 or not 7<y<569:
        return False
    area=np.s_[round((y-5)*h/576):round((y+5)*h/576),round((x-24)*w/960):round((x+24)*w/960)]
    a,b=prior[area],current[area]
    if not a.size:
        return False
    dark=np.maximum(a.max(axis=(0,2)),b.max(axis=(0,2)))<100
    center=len(dark)//2
    if not all(start<x<end for start,end in bounds):
        return False
    radius=max(max(x-start,end-x) for start,end in bounds)
    base=int(np.ceil(radius*w/960))
    gutter=max(2,round(3*w/960))
    edge=next((r for r in range(base,center-gutter+1)
               if dark[center-r-gutter:center-r].all() and dark[center+r:center+r+gutter].all()),None)
    if edge is None:
        return False
    a,b=a[:,center-edge:center+edge],b[:,center-edge:center+edge]
    ink=(a.min(axis=2)>120)|(b.min(axis=2)>120)
    if min(ink[:,:edge].sum(),ink[:,edge:].sum())<6:
        return False
    delta=cv2.absdiff(a,b).max(axis=2)
    return bool(delta[ink].max()<80 and np.mean((delta>30)&ink)<.006)


def device_caption(reader,frame,point,*,bounds=None):
    if not clear_device(frame,point):
        return False
    x,y = point
    for radius in (22,34):
        box = x-radius,y-11,x+radius,y+11
        for scale in range(2,6):
            rows = reader.region(frame,box,scale)
            words = [r for r in rows if abs(box[1]+r["y"]+r["h"]/2-y)<=6]
            if "".join("".join(r["text"].split()) for r in words) != "지도장치":
                continue
            start = min(r["x"] for r in words)+box[0]
            end = max(r["x"]+r["w"] for r in words)+box[0]
            if start<x<end and abs((start+end)/2-x)<=5:
                if bounds is not None:
                    bounds.append((start,end))
                break
        else:
            return False
    return True


def rechecked_device(reader,raw,stamp,point,bounds):
    small=cv2.resize(raw,(960,576),interpolation=cv2.INTER_AREA)
    reader.bind(small,raw,stamp)
    return device_caption(reader,small,point,bounds=bounds)


def atlas_close(frame, reference=None):
    from .vision_atlas_mapping import _detect_atlas_top_chrome
    if not _detect_atlas_top_chrome(frame,*frame.shape[:2]):
        return None
    found = scene._close_button(frame,(585,5,632,43),require_red_base=True)
    if not found or reference is None:
        return found
    if (max(abs(a-b) for a,b in zip(found,reference))<=1
            and scene.panels._is_red_close_at(frame,*reference,min_y=6)):
        return reference
    return None


def same_titles(raw, titles, *, atlas):
    if len(titles) != (1 if atlas else 2):
        return False
    for area, original in titles:
        current = raw[area]
        if current.shape != original.shape:
            return False
        if np.array_equal(current,original):
            continue
        if not atlas:
            return False
        delta = cv2.absdiff(current,original)
        left = round(.18*original.shape[1])
        right = round(.82*original.shape[1])
        top = round(.15*original.shape[0])
        bottom = round(.85*original.shape[0])
        if delta.max()>1 or delta[top:bottom,left:right].any() or np.count_nonzero(delta)>delta.size//600:
            if delta.max()>8 or delta[top:bottom,left:right].max()>3:
                return False
            glyphs=np.s_[top:bottom,left:right]
            base=cv2.cvtColor(original[glyphs],cv2.COLOR_BGR2GRAY)
            actual=cv2.cvtColor(current[glyphs],cv2.COLOR_BGR2GRAY)
            if (base.std()<12. or actual.std()<12.
                    or cv2.matchTemplate(actual,base,cv2.TM_CCOEFF_NORMED)[0,0]<.999):
                return False
    return True


def empty_node(atlas):
    return bool(atlas.atlas_ui_open and atlas.atlas_node_selected and atlas.inventory_open
                and atlas.waystone_slot_point and not atlas.waystone_inserted and not atlas.destroy_confirm_open
                and not atlas.activate_button_enabled and not atlas.activate_button_point)


def recorded_atlas_content(frame):
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    visible=np.ones(gray.shape,bool)
    h,w=gray.shape
    visible[round(.40*h):round(.86*h),:round(.40*w)]=False
    area=np.s_[90:440,135:612]
    y,x=np.nonzero(visible[area])
    tiles=[]
    for row in np.array_split(np.arange(len(x)),2):
        for indices in np.array_split(row[np.argsort(x[row])],2):
            tiles.append(gray[area][y[indices],x[indices]])
    return sum(tile.size>0 and np.mean(tile>=16)>=.12 and tile.std()>=5. for tile in tiles)>=3


def available_nodes(small,atlas,*,inventory_left=615,recorded=False):
    visible=recorded_atlas_content if recorded else scene.atlas_content_visible
    if (not atlas.atlas_ui_open or atlas.atlas_node_selected or atlas.waystone_inserted or atlas.inventory_open
            or atlas.destroy_confirm_open or atlas.activate_button_point or not visible(small)):
        return ()
    targets=tuple(scene.Target("node",scene._pixel((n.x,n.y))) for n in atlas.atlas_nodes
                  if n.reachable and not n.completed and .12<n.y<.79)
    view=scene.Scene("atlas",targets,signals=("atlas",),frame=small,inventory_left=inventory_left)
    return tuple(a.point for a in scene.guided_options(view,()) if a.kind=="click" and a.label=="node"
                 and (a.point[0]>=.40*960 or a.point[1]<.40*576))


def atlas_observation(small):
    return scene.build_atlas_observation_from_frame(small,zone_kind="hideout")


def same_node_scene(first,second,point,prior,current):
    def near(a,b):
        return max(abs(a[0]-b[0]),abs(a[1]-b[1]))<=1
    if any(sum(near(p,point) for p in points)!=1 for points in (prior,current)):
        return False
    if sum(any(near(p,q) for q in current) for p in prior)<3:
        return False
    def details(frame):
        gray=np.float32(cv2.cvtColor(frame[62:420,151:596],cv2.COLOR_BGR2GRAY))
        return gray-cv2.GaussianBlur(gray,(9,9),1.5)
    a,b=details(first),details(second)
    window=cv2.createHanningWindow((a.shape[1],a.shape[0]),cv2.CV_32F)
    (dx,dy),quality=cv2.phaseCorrelate(a,b,window)
    return quality>=.5 and max(abs(dx),abs(dy))<=1.


def stable_node(first,second,point):
    def points(view):
        return tuple(t.point for t in view.targets if t.name=="node")
    return same_node_scene(first.frame,second.frame,point,points(first),points(second))


def confirm_atlas(raw,small,*,titles=None,allow_selected=False):
    from ui_header_detector import detect_ui_headers
    from .vision_atlas_mapping import _detect_atlas_top_chrome
    point = atlas_close(small)
    if (not point or not _detect_atlas_top_chrome(small,576,960)
            or not scene.panels._is_red_close_at(small,*point,min_y=6)
            or scene._confirmation_visible(small) or session._score_frame_safety(small)
            or demo._pause_menu(small)):
        return False
    selected=scene._is_inventory_panel_open(small)
    if selected and (not allow_selected or not empty_node(atlas_observation(small))):
        return False
    if titles:
        return same_titles(raw,titles,atlas=True)
    headers=detect_ui_headers(raw)
    expected=({"world"},{"world","inventory"}) if selected else ({"world"},)
    if headers.visible_panels not in expected or headers.scores.get("world",0.)<.8:
        return False
    h,w=raw.shape[:2]
    x,y,width,height=headers.boxes["world"]
    if not (x<w/2<x+width<point[0]*w/960 and y<=point[1]*h/576<y+height):
        return False
    if titles is not None:
        area=np.s_[y:y+height,x:x+width]
        titles.append((area,raw[area].copy()))
    return True


def node_view(raw,small,reference,titles,*,recorded=False):
    if not reference or not confirm_atlas(raw,small,titles=titles):
        raise RuntimeError("선택 전 세계 지도 제목을 확인하지 못했습니다.")
    points=available_nodes(small,atlas_observation(small),inventory_left=scene.inventory_boundary(
        raw.shape[1],raw.shape[0]),recorded=recorded)
    matching=[p for p in points if max(abs(x-y) for x,y in zip(reference,p))<=1]
    if len(matching)!=1:
        raise RuntimeError("확인한 지도 지점이 이동했거나 가려졌습니다.")
    view=scene.Scene("atlas",tuple(scene.Target("node",p) for p in points),frame=small,signals=("atlas",))
    return view,scene.Option("click",point=reference,label="node")


def inventory_close(raw,small,titles=None):
    from ui_header_detector import detect_ui_headers
    if (scene._confirmation_visible(small) or demo._pause_menu(small) or session._score_frame_safety(small)
            or not scene._has_inventory_grid_frame(small) or not scene._is_inventory_panel_open(small)
            or scene._stash_close(small) or atlas_close(small)):
        return None
    if titles:
        if len(titles)!=1 or not np.array_equal(raw[titles[0][0]],titles[0][1]):
            return None
        rows,cols=titles[0][0]
        x,y,w,h=cols.start,rows.start,cols.stop-cols.start,rows.stop-rows.start
    else:
        headers=detect_ui_headers(raw)
        if headers.visible_panels!={"inventory"} or headers.scores.get("inventory",0.)<.8:
            return None
        x,y,w,h=headers.boxes["inventory"]
    height,width=raw.shape[:2]
    if not width/2<x<x+w<width or not 0<=y<y+h<height*.12:
        return None
    pt=scene._close_button(small,(929,23,953,54))
    if (not pt or not x+w<pt[0]*width/960<width or not y<=pt[1]*height/576<y+h
            or not scene.panels._is_red_close_at(small,*pt,min_y=6)):
        return None
    if titles is not None and not titles:
        area=np.s_[y:y+h,x:x+w]
        titles.append((area,raw[area].copy()))
    return pt


def observed(reader, raw, stamp, close, *, titles=None, device=False, reference=None, node=False, inventory=False,
             caption_bounds=None):
    small = cv2.resize(raw, (960, 576), interpolation=cv2.INTER_AREA)
    if session._score_frame_safety(small) or demo._pause_menu(small) or scene._confirmation_visible(small):
        raise RuntimeError("다른 창이 열려 시연을 멈췄습니다.")
    reader.bind(small, raw, stamp)
    if node:
        return node_view(raw,small,reference,titles)
    if close and inventory:
        point=inventory_close(raw,small,titles)
        if not point:
            raise RuntimeError("소지품 단독 화면과 제목 닫기 버튼이 필요합니다.")
        view=scene.Scene("stash",(scene.Target("close",point),),frame=small,signals=("inventory_only",))
        label="close"
    elif close and device:
        point=atlas_close(small,reference)
        if not point or not confirm_atlas(raw,small,titles=titles,allow_selected=True):
            raise RuntimeError("세계 지도 제목과 닫기 표시가 일치하지 않습니다.")
        view=scene.Scene("atlas",(scene.Target("close",point),),frame=small,signals=("atlas",))
        label="close"
    elif close:
        point = scene._stash_close(small)
        if not point or not confirm_open(raw,small,titles=titles):
            raise RuntimeError("개인 보관함과 닫기 표시를 확인하지 못했습니다.")
        view = scene.Scene("stash", (scene.Target("close", point),), frame=small, signals=("personal",))
        label = "close"
    else:
        if not input_options.can_open(raw):
            raise RuntimeError("다른 창 위에서는 은신처 시연을 시작할 수 없습니다.")
        view = reader.read(small, "hideout", "", None, False, False, private_hub=True)
        if not view or view.screen != "hideout":
            raise RuntimeError("은신처 화면을 확인하지 못했습니다.")
        view = replace(view, frame=small)
        label = "device" if device else "stash"
    choices = [a for a in scene.guided_options(view, ()) if a.kind == "click" and a.label == label]
    if len(choices) != 1:
        raise RuntimeError("유일한 안전 시연 대상을 확인하지 못했습니다.")
    x, y = choices[0].point
    if not close and not (device_caption(reader,small,(x,y),bounds=caption_bounds) if device
                          else scene.verified_stash_caption(reader,small,(x,y))):
        raise RuntimeError("시연 대상 표지와 주변 글씨를 구분하지 못했습니다.")
    return view, choices[0]


def validate_walk(reader, raw, stamp, step):
    if step not in guide_control.WALK_STEPS or not input_options.can_open(raw):
        raise RuntimeError("게임 화면에서 이동 시연을 할 수 없습니다.")
    small = cv2.resize(raw,(960,576),interpolation=cv2.INTER_AREA)
    reader.bind(small,raw,stamp)
    view = reader.read(small,"hideout","",None,False,False,private_hub=True,verify_movement=True)
    if view and view.screen == "hideout" and view.inventory_closed:
        for option in scene.guided_options(replace(view,frame=small),guide_control.WALK_STEPS):
            if option.kind == "play" and option.keys == (step,) and not option.point:
                return option
    raise RuntimeError("현재 화면의 가이드 선택지에 이 이동이 없습니다.")


def record_walk(step, folder, zone, key, capture, send, check, *, target):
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
    item = dict(version=1,source="guide_computer_use_demo",autonomous=False,step=step,series=folder.name,game=target,
                request_id=folder.name,zone=zone,before=before,proof=proof,after=end,observed=current[1],
                input="press_key",key=receipt["keys"],holdMs=receipt["holdMs"],released=receipt["releasedAtTick"],
                issued=issued,completed=completed,created_at=time.time(),outcome="needs_review")
    guide_control._write(folder / "evidence.json",item)
    return None,dict(state="recorded",message="이동 시연 저장 완료",series=folder.name,outcome=item["outcome"])


def observe_supply(root,zone,capture,check):
    from .vision_expedition import Expedition
    from .vision_waystone_supply import confirmed_empty_bag
    book=Expedition(root/"score_rl",inspection=True)
    titles=[]
    first=None
    for _ in range(2):
        raw,stamp,cursor=capture()
        frame=cv2.resize(raw,(960,576),interpolation=cv2.INTER_AREA)
        if (not confirm_open(raw,frame,titles=titles)
                or not confirmed_empty_bag(raw,frame,book.desired_tier)):
            raise RuntimeError("개인 보관함과 가방의 빈 60칸을 모두 확인하지 못했습니다.")
        if first and (first[1]!=cursor or not .3<=stamp-first[0]<=3.):
            raise RuntimeError("가방 상태를 독립된 두 화면에서 확인하지 못했습니다.")
        first=stamp,cursor
        check()
    changed=book.correct_empty_bag(zone)
    return None,dict(state="observed",message="가방 보급 상태 확인 완료",outcome="empty_inventory",
                     changed=changed,need_supply=book.need_supply)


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
    elif step not in ("point_stash","inspect_stash","point_device","inspect_atlas","observe_supply","inspect_inventory") and (not follows(step, previous, target, demo._last_input_tick())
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
    if step=="observe_supply":
        return observe_supply(folder.parent.parent,zone,capture,check)
    folder.mkdir(parents=True, exist_ok=False)
    if step in guide_control.WALK_STEPS:
        return record_walk(step,folder,zone,walk_key,capture,send,check,target=target)
    device = step in guide_control.DEVICE_STEPS
    node = step in ("point_node","select_node")
    inventory = step in guide_control.INVENTORY_STEPS
    inspecting = step in ("inspect_stash","inspect_atlas","inspect_inventory")
    aim = step in ("point_stash","point_close","point_device","point_atlas_close","point_node","point_inventory_close")
    close = inventory or inspecting or step in ("point_close","close_stash","point_atlas_close","close_atlas")
    confirm = confirm_atlas if device else confirm_open
    titles = []
    reader = scene.Reader()
    try:
        if device and not close and not node:
            from .vision_nameplates import LabelBank
            reader.device_appearance = LabelBank.load(folder.parent.parent)
        reader.warmup()
        first = capture()
        reference = previous["anchor"] if node or (device and close and not inspecting) else None
        bounds=[]
        extra=dict(caption_bounds=bounds) if device and not close and not node else {}
        view, action = observed(reader,*first[:2],close,device=device,reference=reference,node=node,inventory=inventory,**extra)
        point = round(action.point[0]*rect[2]/960),round(action.point[1]*rect[3]/576)
        if not aim and not inspecting and (point != previous["point"] or first[2] != point):
            raise RuntimeError("확인한 시연 표지 또는 커서가 이동했습니다.")
        before = save_observation(folder, "before", *first)
        current = capture()
        latest, choice = observed(reader,*current[:2],close,titles=titles,device=device,reference=action.point,node=node,inventory=inventory,**extra)
        def match_caption(first_frame,last_frame,point):
            if device:
                return len(bounds) in (4,6) and isolated_caption(first_frame,last_frame,point,bounds)
            return matching_label(first_frame,last_frame,point)
        stable = (stable_node(view,latest,action.point) if node else
                  scene.stable_target_patch(view,latest,action.point) if close
                  else match_caption(first[0],current[0],action.point))
        if action != choice or current[2] != first[2] or not first[1] < current[1] or not stable:
            raise RuntimeError("시연 표지가 달라졌습니다.")
        verified = current
        if extra:
            current = capture()
            if not rechecked_device(reader,*current[:2],action.point,bounds) or len(bounds)!=6:
                raise RuntimeError("입력 직전 장치 이름을 확인하지 못했습니다.")
    finally:
        reader.close()
    if not extra:
        current = capture()
    if current[2] != verified[2] or not 0 < current[1] - verified[1] <= .55:
        raise RuntimeError("입력 직전 화면 시각 또는 커서가 바뀌었습니다.")
    if node:
        small = cv2.resize(current[0],(960,576),interpolation=cv2.INTER_AREA)
        live,_ = node_view(current[0],small,action.point,previous["titles"])
        if (current[2]!=previous["cursor"] or not stable_node(latest,live,action.point)
                or not stable_node(previous["node_view"],live,action.point)):
            raise RuntimeError("시연 전 지도 지점이나 커서가 바뀌었습니다.")
    elif close:
        small = cv2.resize(current[0],(960,576),interpolation=cv2.INTER_AREA)
        if inventory:
            current_close=inventory_close(current[0],small,titles)
            matches=bool(current_close and scene.stable_target_patch(latest,replace(latest,frame=small),action.point))
        else:
            current_close = atlas_close(small,action.point) if device else scene._stash_close(small)
            matches=confirm_atlas(current[0],small,titles=titles,allow_selected=True) if device else confirm(current[0],small,titles=titles)
        if not matches or current_close != action.point:
            raise RuntimeError("닫기 직전 화면을 확인할 수 없습니다.")
        if inspecting:
            check()
            flow = dict(step=step,target=target,rect=rect,point=point,zone=zone,series=folder.name,config=signature,
                        tick=demo._last_input_tick(),until=time.monotonic()+60.,titles=titles,cursor=current[2],
                        anchor=action.point)
            result=dict(state="observed",message="시연 화면 확인 완료",series=folder.name,outcome="no_input")
            if device:
                points=available_nodes(small,atlas_observation(small),inventory_left=scene.inventory_boundary(rect[2],rect[3]))
                flow["nodes"]={uuid.uuid4().hex:p for p in points}
                flow["node_view"]=replace(latest,frame=small,targets=tuple(scene.Target("node",p) for p in points))
                result["nodes"]=flow["nodes"]
            check()
            return flow,result
        if (current[2] != previous["cursor"] or point != previous["point"] or len(previous["titles"])!=(1 if device or inventory else 2)
                or [area for area,_ in titles] != [area for area,_ in previous["titles"]]
                or (not np.array_equal(current[0][previous["titles"][0][0]],previous["titles"][0][1]) if inventory
                    else not same_titles(current[0],previous["titles"],atlas=device))):
            raise RuntimeError("확인한 창이나 커서가 바뀌었습니다.")
        titles = previous["titles"]
    elif not input_options.can_open(current[0]) or not match_caption(verified[0],current[0],action.point):
        raise RuntimeError("입력 직전 표지나 화면이 바뀌었습니다.")
    absolute = rect[0]+point[0],rect[1]+point[1]
    series = folder.name if step in ("point_stash","point_device") else previous["series"]
    item = dict(version=1, source="guide_computer_use_demo", autonomous=False, step=step, game=target,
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
    prior_result = None
    while True:
        after = capture()
        if after[2] != point:
            raise RuntimeError("시연 후 커서 위치가 변경되었습니다.")
        if aim:
            item["outcome"] = "pointed"
            break
        result = cv2.resize(after[0],(960,576),interpolation=cv2.INTER_AREA)
        remaining = False
        if node:
            matches=(empty_node(atlas_observation(result)) and
                     confirm_atlas(after[0],result,titles=titles,allow_selected=True))
        else:
            matches = (input_options.can_open(after[0]) and not scene.paired_storage_panels(result)
                       if close else confirm(after[0],result))
        if matches and device and not close and not node:
            matches = scene.atlas_content_visible(result)
        if close and not inventory and not matches:
            remaining = inventory_close(after[0],result) is not None
            matches = remaining
        if remaining!=prior_result:
            consecutive = 0
        prior_result = remaining
        consecutive = consecutive+1 if matches else 0
        if consecutive >= 2:
            item["outcome"] = ("inventory_remaining" if remaining else "node_selected" if node
                               else "closed" if close else "atlas" if device else "personal_stash")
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
                tick=demo._last_input_tick(), until=time.monotonic()+120.,titles=titles,cursor=after[2],anchor=action.point)
    if node and aim:
        flow["node_view"]=live
    return flow, dict(state="recorded", message="가이드 시연 녹화 완료", series=series, outcome=item["outcome"])
