import configparser
import hashlib
import itertools
import os
import queue
import re
import threading
import time
import uuid

import cv2
import numpy as np

from . import demo_recording as demo, game_frames, guide_control, skill_bar


def options_key(text):
    mode, _ = skill_bar.movement_bindings(text)
    if mode not in ("mouse", "wasd"):
        return None
    config = configparser.ConfigParser(interpolation=None, delimiters=("=",))
    try:
        config.read_string(text)
        section = config["WASD_ACTION_KEYS" if mode == "wasd" else "ACTION_KEYS"]
        if section["open_options"] == "79" and sum(bool(re.fullmatch(r"79(?:\s+0)?", v)) for v in section.values()) == 1:
            return "O"
    except (configparser.Error, KeyError):
        return None
    return None


def status(page):
    from .vision_session import _config_path
    config = _config_path(skill_bar).read_text(encoding="utf-8-sig")
    mode, keys = skill_bar.movement_bindings(config)
    return dict(mode=mode, movement=keys, running=page._job == "input_options",
                last=getattr(page, "_input_result", None))


def game_identity():
    from . import controller
    game = controller.game_target()
    if game:
        return (*game, controller.psutil.Process(game[1]).create_time())


def ensure_foreground(target, cancel, tick):
    from . import controller, vision_session as vs
    if (not target or cancel.is_set() or demo.physical_esc_triggered()
            or tick is None or demo._last_input_tick() != tick):
        return False
    current = demo._foreground_game()
    if current:
        return current == target
    if not vs._guide_foreground() or vs._desktop_idle_seconds() < 3 or controller.game_target() != target[:2]:
        return False
    if demo._last_input_tick() != tick or not vs._guide_foreground():
        return False
    vs._activate_game(controller, target, cancel=cancel)
    deadline = time.monotonic() + .55
    while not cancel.is_set() and time.monotonic() < deadline:
        if demo._last_input_tick() != tick or demo.physical_esc_triggered():
            return False
        current = demo._foreground_game()
        if current:
            return current == target
        cancel.wait(.025)
    return False


def _stop_flags():
    from . import vision_io_core as bot
    return bot.STOP_FLAG, bot.OVERLAY_STOP_FLAG, bot.STREAM_STOP_FLAG


def request(page, args, *, demonstration=False, walking=False, device=False):
    baseline = demo._flags(_stop_flags())
    tick = demo._last_input_tick()
    fields = {"confirmed", "request_id", "issued_at", "step"}
    if demonstration and device and isinstance(args,dict) and args.get("step")=="point_node":
        if not guide_control.valid_node_reference(args):
            return {"error": "지도에서 확인한 선택 번호가 필요합니다."}
        fields.add("choice")
    if not isinstance(args, dict) or set(args) != fields:
        return {"error": "잘못된 옵션 변경 요청입니다."}
    rid, issued, step = args["request_id"], args["issued_at"], args["step"]
    steps = guide_control.DEMO_STEPS if demonstration else guide_control.WASD_STEPS
    if demonstration and walking:
        steps = guide_control.WALK_STEPS
    elif demonstration and device:
        steps = guide_control.DEVICE_STEPS
    if (args["confirmed"] is not True or step not in steps
            or type(issued) not in (int, float) or not -.5 <= time.time() - issued <= 4.
            or not isinstance(rid, str) or not re.fullmatch("[a-f0-9]{32}", rid)):
        return {"error": "승인된 최신 설정 변경 요청만 허용합니다."}
    if page._closing or page._job or page._recording or page.block_play():
        return {"error": "다른 작업과 설정 변경을 동시에 진행할 수 없습니다."}
    if any(item and (item[2] or item[1] >= issued * 1.e9) for item in baseline):
        return {"error": "새 중지 요청이 있습니다."}
    if not page._consume_mcp_request(rid):
        return {"error": "이미 처리된 설정 변경 요청입니다."}
    target = game_identity()
    if target is None:
        return {"error": "게임 창을 찾지 못했습니다."}
    if demonstration:
        from .guide_demonstrations import follows
        previous = getattr(page, "_demo_flow", None)
        if demo._foreground_game() != target or tick is None:
            return {"error": "게임 창, 사용자 입력 또는 직전 시연 단계를 확인할 수 없습니다."}
        if not walking and not follows(step, previous, target, tick):
            return {"error": "같은 게임에서 진행한 직전 시연만 이어갈 수 있습니다."}
        if step=="point_node":
            point = previous.get("nodes",{}).get(args["choice"])
            if not point:
                return {"error": "유효한 지도 지점이 아닙니다."}
            previous = dict(previous,anchor=point)
        if step in ("point_node","select_node"):
            page._demo_flow = None
        if step in ("inspect_stash","point_stash","inspect_atlas","point_device","observe_supply","inspect_inventory") or walking:
            page._demo_flow = None
        page._reset_cancel()
        page._demo_result = dict(step=step, request_id=rid, state="checking", issued_at=issued)
        cancel = page._cancel
        destination = page.root / "guide_demos" / rid
        page._launch("interaction_demo", lambda: run_step(step, cancel, issued, tick, target, baseline,
                                                         previous, destination=destination))
        return {"accepted": True, "step": step, "request_id": rid}
    previous = getattr(page, "_wasd_flow", None)
    page._wasd_flow = None
    if step in ("point_wasd","check_wasd","wasd","apply","restore_mouse"):
        if not previous:
            return {"error": "완료된 이전 단계가 없습니다."}
        if previous["target"] != target or demo._foreground_game() != target:
            return {"error": "이전 단계의 게임 창이 맨 앞에 있지 않습니다."}
        if step != "check_wasd" and previous["tick"] != tick:
            return {"error": "이전 단계의 마우스 해제 이후 사용자의 입력 시각이 바뀌었습니다."}
        if not next_step(step, previous, target, tick, config_digest(), time.monotonic()):
            return {"error": "설정, 요청 순서 또는 이전 단계의 유효시간이 달라졌습니다."}
    page._reset_cancel()
    page._input_result = dict(step=step, request_id=rid, state="checking", issued_at=issued)
    cancel = page._cancel
    page._launch("input_options", lambda: run_step(step, cancel, issued, tick, target, baseline, previous))
    return {"accepted": True, "step": step, "request_id": rid}


def verified_worker(session, status, previous):
    current = status.get("userInputSeq"), status.get("userMouseTouchSeq")
    if (status.get("ok") is not True or status.get("emergencyStopped") is not False
            or status.get("pendingReleases") or status.get("nativeFatal") or status.get("error")
            or session.worker.poll() is not None or session.worker.pid != status.get("pid")
            or any(type(v) is not int or v < 0 for v in current)
            or (previous is not None and current != previous)):
        raise RuntimeError("사용자 입력 또는 입력 모듈 상태 변경을 감지했습니다.")
    return current


def prepare_flags(flags, baseline):
    if demo._flags(flags) != tuple(baseline) or any(item and item[2] for item in baseline):
        raise RuntimeError("중지 요청이 있어 옵션을 변경하지 않았습니다.")
    for path, old in zip(flags, baseline):
        if old is not None:
            retired = path.with_name(path.name + "." + uuid.uuid4().hex)
            path.rename(retired)
            if demo._flags((retired,))[0] != old:
                if not path.exists():
                    retired.rename(path)
                raise RuntimeError("중지 상태가 달라졌습니다.")
            retired.unlink()


def can_open(image):
    from .vision_score_scene import _covered_world, _confirmation_visible, _is_inventory_panel_open
    small = cv2.resize(image, (960, 576), interpolation=cv2.INTER_AREA)
    return (demo._panel_hud(small) and not demo._chat(small) and not demo._pause_menu(small)
            and not _confirmation_visible(small) and not _covered_world(small) and not _is_inventory_panel_open(small))


def input_tab(title, rows):
    if not title:
        return None
    x, y, w, h = title
    row = {}
    for item in rows:
        key = "".join(item["text"].split()).casefold()
        cx = item["x"] + item["w"] // 2
        cy = item["y"] + item["h"] // 2
        if x - w * .2 <= cx <= x+w and y+h < cy < y+h*1.5:
            if key in row:
                return None
            row[key] = (cx, cy)
    for lang in (("인터페이스", "사운드", "입력"), ("interface", "sound", "input")):
        if not all(key in row for key in lang):
            continue
        first, second, last = [row[key] for key in lang]
        if (x < first[0] < second[0] < last[0] and last[0] > x + w * .65
                and max(abs(p[1] - last[1]) for p in (first,second)) < h * .12):
            return last
    return None


def settings_header(frame):
    from ui_header_detector import detect_ui_headers
    panel = frame[:, :round(frame.shape[0] * .64)]
    info = detect_ui_headers(panel)
    if info.visible_panels != {"options"} or info.scores.get("options", 0.) < .8:
        return None
    return info.boxes["options"]


class OptionReader:
    def __init__(self, reader):
        self.reader = reader
        self.regions = {}
        self.banner = None
        self.title = None

    def recognize_bgr(self, image, scale):
        key = (image.shape, image.dtype, scale, image.tobytes())
        if key not in self.regions:
            result = self.reader.recognize_bgr(image, scale)
            if not result:
                return []
            self.regions[key] = result
        return self.regions[key]

    def header(self, frame):
        height = max(120, round(frame.shape[0] * .19))
        key = (frame.shape, frame.dtype, frame[:height].tobytes())
        if self.banner != key or self.title is None:
            self.title = settings_header(frame)
            self.banner = key
        return self.title

    def close(self):
        self.regions.clear()
        self.banner = None
        self.reader.close()


def locate_tab(frame, reader):
    title = reader.header(frame) if isinstance(reader, OptionReader) else settings_header(frame)
    if not title:
        return None
    x,y,w,h = title
    left = max(0, x - round(.1*w))
    top = y+h+round(.05*h)
    strip = frame[top:y+h+round(.39*h),left:x+w]
    if not strip.size:
        return None
    gray = cv2.cvtColor(strip,cv2.COLOR_BGR2GRAY)
    pad = round(.14*h)
    mask = cv2.threshold(gray,82,255,cv2.THRESH_BINARY)[1]
    view = cv2.copyMakeBorder(cv2.cvtColor(mask,cv2.COLOR_GRAY2BGR),pad,pad,pad,pad,cv2.BORDER_CONSTANT)
    words = reader.recognize_bgr(view,3.)
    return input_tab(title,[dict(r,x=r["x"]+left-pad,y=r["y"]+top-pad) for r in words])


def next_step(step, previous, target, tick, signature, now):
    needed = {"point_wasd":"selector", "check_wasd":"point_wasd", "wasd":"check_wasd",
              "apply":"wasd", "restore_mouse":"restore_selector"}.get(step)
    return (needed is None or bool(previous and previous["step"] == needed and previous["target"] == target
            and tick is not None and (step == "check_wasd" or previous["tick"] == tick) and previous["config"] == signature
            and now < previous["until"]))


def hover_verified(previous, pixels, point, cursor, idle):
    return (previous["step"]=="point_wasd" and point and point==cursor==previous["point"]
            and idle>=3. and np.array_equal(pixels,previous["surface"]))


def settled_hover(previous, first, latest, point, cursor, local, idle):
    if not hover_verified(dict(previous, surface=first), latest, point, cursor, idle):
        return False
    if first.shape != previous["surface"].shape:
        return False
    x,y,w,h = previous["field"]
    top, bottom = y+h-1, y+3*h
    if not local or local != previous["local"] or not (x < local[0] < x+w and top < local[1] < bottom):
        return False
    changed = cv2.absdiff(first,previous["surface"]).max(axis=2)
    field = np.s_[y:top,x:x+w]
    if np.any(changed[field]):
        before, after = previous["surface"][field], first[field]
        if (np.count_nonzero(changed[field]) < .5 * changed[field].size or before.std() < 8
                or after.std() < 8 or cv2.matchTemplate(before,after,cv2.TM_CCOEFF_NORMED)[0,0] < .98):
            return False
        changed[field] = 0
    changed[top:bottom,x:x+w] = 0
    return not np.any(changed)


def choose_pointed(observe, cursor, expected, send):
    point, stamp = observe()
    if not point or point != expected or point != cursor():
        raise RuntimeError("선택 직전에 커서 또는 입력 방식이 바뀌었습니다.")
    return send("click",dict(x=point[0],y=point[1],button="left",aimed=True,holdMs=40),stamp)


def config_digest():
    from .vision_session import _config_path
    config = _config_path(skill_bar).read_text(encoding="utf-8-sig")
    return hashlib.sha256(config.encode("utf-8")).hexdigest()


def _name(row):
    return "".join(row["text"].split()).casefold()


def _center(row):
    return row["x"] + row["w"] // 2, row["y"] + row["h"] // 2


def footer_controls(rows, boxes, *, dirty=False):
    if len(boxes) != 3:
        return None
    found = []
    end = {"취소", "cancel"} if dirty else {"닫기", "close"}
    for labels, box in zip(({"저장", "save"}, {"기본값", "defaults"}, end), boxes):
        matches = [_center(r) for r in rows if _name(r) in labels]
        if len(matches) != 1:
            return None
        x, y, w, h = box
        u,v = matches[0]
        if not (x + .25*w < u < x + .75*w and y < v < y+h):
            return None
        found.append((u,v))
    return found[0],found[2]


def dropdown_item(base, view, box, reader, *, restoring=False):
    x, y, w, h = box
    if view.shape != base.shape or view.shape[1] != w:
        return None
    nearby = view[:4*h]
    diff = cv2.absdiff(nearby, base[:4*h]).max(axis=2)
    expected = ("클릭하여이동", "clicktomove") if restoring else ("wasd", "wasd이동", "키보드이동(wasd)", "wasdmovement")
    rows = [r for r in reader.recognize_bgr(nearby, 3.) if _name(r) in expected]
    if len(rows) != 1:
        return None
    row = rows[0]
    u,v = _center(row)
    if not 0 < u < w or not h < v < len(nearby)-h//5:
        return None
    left, right = row["x"], row["x"] + row["w"]
    if not 0 <= left < right <= w:
        return None
    gray = cv2.cvtColor(nearby[:,left:right],cv2.COLOR_BGR2GRAY)
    ink = np.flatnonzero((gray > 118).mean(axis=1) > .05)
    bands = [b for b in np.split(ink,np.flatnonzero(np.diff(ink)>2)+1)
             if len(b) >= h*.14 and b[0] > h and abs((b[0]+b[-1])/2 - v) < h*.35]
    if len(bands) != 1:
        return None
    top, bottom = int(bands[0][0]),int(bands[0][-1])+1
    v = (top+bottom)//2
    window = diff[v-h//4:v+h//4, w//12:-w//12]
    glyph = diff[top:bottom,left:right]
    if window.size and glyph.size and (window > 6).mean() > .25 and (glyph > 22).mean() > .1:
        return x+u,y+v
    return None


def _footer_and_selector(frame, title, reader):
    x, y, w, h = title
    right = min(frame.shape[1], round(x + w*1.5))
    bottom = min(frame.shape[0],y+h*12)
    edges = cv2.Canny(frame[:bottom, :right], 30, 80)
    boxes = [cv2.boundingRect(c) for c in cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]]
    buttons = [q for q in boxes if q[1] > y+8*h and w*.46 < q[2] < w*.55 and .36*h <= q[3] < .65*h]
    groups = {tuple(sorted(b for b in buttons if abs(b[1]-q[1]) < h*.08)) for q in buttons}
    groups = [g for g in groups if len(g)==3 and all(.51*w < b[0]-a[0] < .64*w for a,b in zip(g,g[1:]))]
    if len(groups) != 1:
        return None
    buttons = groups[0]
    left = max(0,buttons[0][0]-round(.07*h))
    top = buttons[0][1]-round(.08*h)
    words = reader.recognize_bgr(frame[top:top+round(.72*h),left:buttons[2][0]+buttons[2][2]+round(.09*h)],2.)
    colors = []
    for u,v,a,b in buttons:
        patch = frame[v:v+b,u:u+a].astype(np.int16)
        colors.append(float(np.mean(patch[:,:,2]-patch[:,:,0] > 15)))
    if min(colors[1:]) < .12 or .025 < colors[0] < .12:
        return None
    footer = footer_controls([dict(r,x=r["x"]+left,y=r["y"]+top)for r in words],buttons,dirty=colors[0] >= .12)
    if not footer:
        return None
    fields = [q for q in boxes if x < q[0] < x+w and y+1.8*h < q[1] < y+3*h
              and w*.7 < q[2] < w*.84 and h*.38 < q[3] < h*.58 and q[0]+q[2] <= buttons[-1][0]+buttons[-1][2]]
    if not fields:
        return None
    field = max(fields, key=lambda q:q[2]*q[3])
    if any(abs(q[0]-field[0])>h*.1 or abs(q[1]-field[1])>h*.1 for q in fields):
        return None
    return field,footer,colors[0] >= .12


def _mode(frame, field, reader):
    x,y,w,h = field
    left = max(0,x-w-round(.09*w))
    top = y-round(.24*h)
    view = frame[top:y+h+round(.14*h), left:x+w]
    words = reader.recognize_bgr(view, 3.)
    names = [_name(r) for r in words if _center(r)[0]+left < x]
    if names != ["입력방식"] and names != ["inputmethod"]:
        return None
    value = frame[y+round(.08*h):y+h-round(.07*h),x+round(.113*w):x+round(.85*w)]
    pad = max(1,round(.03*w))
    value = cv2.copyMakeBorder(value,pad,pad,pad,pad,cv2.BORDER_CONSTANT)
    values = [_name(r) for r in reader.recognize_bgr(value,3.)]
    if len(values)!=1:
        return None
    if values[0] in ("클릭하여이동", "clicktomove"):
        return "mouse"
    if values[0] in ("wasd", "wasd이동", "키보드이동(wasd)", "wasdmovement"):
        return "wasd"
    return None


def setting_control(frame, reader, step, previous, pending):
    title = reader.header(frame) if isinstance(reader, OptionReader) else settings_header(frame)
    if not title:
        return None
    observed = _footer_and_selector(frame,title,reader)
    if not observed:
        return None
    field,footer,dirty = observed
    x,y,w,h = field
    below = frame[y:y+5*h,x:x+w]
    if step == "selector" and not dirty and _mode(frame,field,reader)=="mouse":
        pending.update(field=field,footer=footer,base=below.copy())
        return x+w//2,y+h//2
    if step == "restore_selector" and dirty and _mode(frame,field,reader)=="wasd":
        pending.update(field=field,footer=footer,base=below.copy())
        return x+w//2,y+h//2
    if step == "close" and not dirty and _mode(frame,field,reader)=="wasd":
        from .vision_score_scene import _close_button
        tx,ty,tw,th=title
        height,width=frame.shape[:2]
        small=cv2.resize(frame,(960,576),interpolation=cv2.INTER_AREA)
        bounds=(round((tx+tw)*960/width),round(ty*576/height),
                min(959,round((tx+tw*1.46)*960/width)),round((ty+th)*576/height))
        close=_close_button(small,bounds)
        if close:
            return round(close[0]*width/960),round(close[1]*height/576)
        return None
    if (not previous or max(abs(a-b) for a,b in zip(previous["field"],field))>2
            or np.max(np.abs(np.subtract(previous["footer"],footer)))>2):
        return None
    if step in ("wasd","point_wasd","check_wasd") and not dirty and _mode(frame,field,reader)=="mouse":
        pending.update(field=field,footer=footer)
        x,y,w,h=previous["field"]
        return dropdown_item(previous["base"],frame[y:y+5*h,x:x+w],previous["field"],reader)
    if step == "restore_mouse" and dirty and _mode(frame,field,reader)=="wasd":
        x,y,w,h=previous["field"]
        return dropdown_item(previous["base"],frame[y:y+5*h,x:x+w],previous["field"],reader,restoring=True)
    if step == "apply" and dirty and _mode(frame,field,reader)=="wasd":
        return footer[0]
    return None


def click_receipt(result):
    tick = result.get("releasedAtTick")
    if (type(tick) is not int or tick <= 0 or result.get("clicks") != 1
            or tick != demo._last_input_tick()):
        raise RuntimeError("클릭 완료 이후 입력이 바뀌어 저장을 중지했습니다.")
    return tick


def walk_receipt(result, key):
    tick = result.get("releasedAtTick")
    if (type(tick) is not int or tick <= 0 or tick != demo._last_input_tick()
            or result.get("keys") != key or result.get("holdMs") != 180):
        raise RuntimeError("이동 키 해제 또는 입력 시각을 확인하지 못했습니다.")
    return tick


def click_tab(observe, send):
    point, stamp = observe()
    if not point:
        raise RuntimeError("설정 창과 입력 탭을 확인할 수 없습니다.")
    x, y = point
    send("mouse_curve", dict(x=x, y=y, duration=90), stamp)
    current, observed = observe()
    if current != point or observed <= stamp:
        raise RuntimeError("마우스 이동 후 설정 항목 확인에 실패했습니다.")
    return send("click", dict(x=x, y=y, button="left", aimed=True, holdMs=40), observed)


def option_surface(frame):
    height = frame.shape[0]
    panel = frame[:, :round(height * .60)].copy()
    panel[round(height * .785):] = 0
    return panel


def same_control(old, new, point):
    if old.shape != new.shape:
        return False
    x, y = point
    height, width = old.shape[:2]
    margin = round(height * .014)
    if not margin < x < width - margin or not margin < y < height - margin:
        return False
    return y+margin < height*.785 and np.array_equal(old, new)


def input_error(command, reason, age):
    if not re.fullmatch("[a-zA-Z_]{1,48}", str(reason or "")):
        reason = "unknown_worker_error"
    return f"{command} {reason} ({round(age * 1000)}ms)"


def run_step(step, cancel, issued, tick, target, baseline, previous=None, *, destination=None):
    from . import controller, vision_session as vs
    from .vision_io_core import WORKER_FILE, PAUSE_FLAG
    if not vs._lock.acquire(blocking=False):
        raise RuntimeError("진행 중인 가이드 작업을 확인했습니다.")
    source = session = reader = None
    bot = controller.bot
    try:
        recording = destination is not None
        steps = (guide_control.DEMO_STEPS + guide_control.WALK_STEPS + guide_control.DEVICE_STEPS
                 if recording else guide_control.WASD_STEPS)
        if (demo._flags(_stop_flags()) != baseline or PAUSE_FLAG.exists()
                or game_frames.GameFrames.current or WORKER_FILE.exists() or step not in steps
                or not -.5 <= time.time() - issued < 4.
                or not (demo._target(target) if recording else ensure_foreground(target, cancel, tick))
                or demo._flags(_stop_flags()) != baseline):
            raise RuntimeError("가이드 입력이 없는 상태에서 게임 창이 맨 앞에 있어야 합니다.")
        if step == "focus":
            return "POE2가 맨 앞에 있습니다."
        rect = demo._client(target[0])
        config = vs._config_path(skill_bar)
        text = config.read_text(encoding="utf-8-sig")
        if not recording and options_key(text) != "O":
            raise RuntimeError("게임의 옵션 키를 확인하지 못했습니다.")
        signature = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if not recording and not next_step(step, previous, target, tick, signature, time.monotonic()):
            raise RuntimeError("이전 설정 변경과 이어지지 않습니다.")
        mode, keys = skill_bar.movement_bindings(text)
        walk_key = keys.get(step.removeprefix("move_")) if step in guide_control.WALK_STEPS else None
        if step in guide_control.WALK_STEPS and walk_key not in ("W","A","S","D"):
            raise RuntimeError("게임의 이동 키를 확인하지 못했습니다.")
        if recording and (mode != "wasd" or vs._desktop_idle_seconds() < 3):
            raise RuntimeError("WASD 설정과 3초간 입력 대기를 확인하지 못했습니다.")
        if step == "close" and mode != "wasd":
            raise RuntimeError("WASD 저장이 확인되지 않았습니다.")
        if step in ("selector","point_wasd","check_wasd","wasd","apply","restore_selector","restore_mouse") and mode != "mouse":
            raise RuntimeError("현재 입력 모드를 다시 확인해 주세요.")
        conflicts = (PAUSE_FLAG, controller.ROOT / "resume_play.flag", controller.ROOT / "panel_hold.flag",
                     controller.ROOT / "guided_release_failed.flag")
        def guard():
            if cancel.is_set() or demo.physical_esc_triggered() or any(path.exists() for path in conflicts):
                raise RuntimeError("중지 신호로 옵션 입력을 취소했습니다.")
            if not -.5 <= time.time() - issued < 6:
                raise RuntimeError("옵션 요청이 만료됐습니다.")
            if tick is None or demo._last_input_tick() != tick:
                raise RuntimeError("옵션 작업 도중 입력 시각이 바뀌었습니다.")
            if not demo._target(target) or demo._client(target[0]) != rect:
                raise RuntimeError("옵션 작업 도중 게임 창이 바뀌었습니다.")
            if config.read_text(encoding="utf-8-sig") != text:
                raise RuntimeError("옵션 작업 도중 게임 설정이 바뀌었습니다.")
            vs._hands_off()
            vs._require_idle_keyboard()
        guard()
        if recording and step in ("inspect_stash","inspect_atlas","observe_supply","inspect_inventory"):
            from .guide_demonstrations import record
            source = game_frames.GameFrames(lambda: target[0] if demo._target(target) else 0,
                                           itertools.count(1).__next__, True).start()
            def inspect_guard():
                guard()
                if demo._flags(_stop_flags()) != baseline:
                    raise RuntimeError("확인 중 중지 상태가 달라졌습니다.")
            return record(step, destination, previous, source, target, rect, signature, inspect_guard, None)
        if step == "check_wasd":
            from .poe2_quest_goal_matcher import PersistentWinRtOcr
            reader = OptionReader(PersistentWinRtOcr("ko"))
            source = game_frames.GameFrames(lambda: target[0] if demo._target(target) else 0,
                                           itertools.count(1).__next__, True).start()
            raw, _, stamp = game_frames.current_client_frame(source=source, target=target, after=time.monotonic())
            pixels = option_surface(raw)
            point = setting_control(pixels,reader,step,previous,{})
            absolute = (rect[0]+point[0],rect[1]+point[1]) if point else None
            fresh, _, latest = game_frames.current_client_frame(source=source, target=target, after=time.monotonic())
            cursor = game_frames._cursor()
            idle = vs._desktop_idle_seconds()
            if not point:
                raise RuntimeError("입력 방식 목록에서 현재 WASD 글자를 다시 확인하지 못했습니다.")
            if absolute != previous["point"] or cursor != absolute:
                raise RuntimeError("WASD 위치 또는 커서가 이동했습니다.")
            if idle < 3:
                raise RuntimeError("입력 장치가 3초간 정지하지 않았습니다.")
            if not stamp < latest or not settled_hover(previous,pixels,option_surface(fresh),absolute,cursor,point,idle):
                raise RuntimeError("입력 방식 이외의 화면이 달라졌거나 목록이 아직 바뀌고 있습니다.")
            guard()
            if demo._flags(_stop_flags()) != baseline:
                raise RuntimeError("중지 상태가 달라졌습니다.")
            return dict(previous, step=step, tick=tick, surface=pixels)
        session = controller.Session(queue.Queue())
        session.guided_only = True
        session.input_option_step = step
        session.approved_binding_hash = signature
        if demo._flags(session.flags) != baseline:
            raise RuntimeError("중지 신호가 변경되었습니다.")
        watcher = threading.Thread(target=session.watch_escape, daemon=True)
        watcher.start()
        if not session.start_worker(*target[:2]):
            raise RuntimeError("옵션용 입력 모듈을 준비하지 못했습니다.")
        seq = verified_worker(session, bot.call_worker("status"), None)
        source = game_frames.GameFrames(lambda: target[0] if demo._target(target) else 0,
                                        itertools.count(1).__next__, True).start()
        prepared = False
        pending = {}

        def observe():
            guard()
            raw, _, stamp = game_frames.current_client_frame(source=source, target=target, after=time.monotonic())
            if step == "open":
                return can_open(raw), stamp
            for _ in range(3):
                guard()
                pixels = option_surface(raw)
                point = (locate_tab(pixels, reader) if step == "input"
                         else setting_control(pixels, reader, step, previous, pending))
                raw, _, latest = game_frames.current_client_frame(source=source, target=target, after=time.monotonic())
                if (point and stamp < latest < stamp + .55
                        and same_control(pixels, option_surface(raw), point)):
                    if step == "wasd" and not np.array_equal(pixels,previous["surface"]):
                        raise RuntimeError("확인한 입력 방식 목록이 변경되었습니다.")
                    if step == "point_wasd":
                        pending["surface"] = pixels
                    return (rect[0]+point[0], rect[1]+point[1]), latest
                stamp = latest
            return None, stamp

        def send(command, params, stamp):
            nonlocal prepared, tick
            verified_worker(session, bot.call_worker("status"), seq)
            guard()
            if not prepared:
                prepare_flags(session.flags, baseline)
                prepared = True
            sample = dict(pid=os.getpid(), running=True, mode="input_options", ts=time.time())
            vs._write_atlas_worker_heartbeats(bot, sample, cancel, stop_label="옵션 변경 취소", mode_label="옵션")
            if not bot.write_json_safe(bot.OVERLAY_HEARTBEAT_FILE, sample):
                raise RuntimeError("화면 감시 상태를 확인하지 못했습니다.")
            guard()
            if (session.cancelled.is_set() or session.stop_event.is_set() or any(x.exists() for x in session.flags)
                    or not 0 <= time.monotonic() - stamp < .32):
                raise RuntimeError("입력 직전의 최신 화면이 필요합니다.")
            if command == "mouse_curve":
                params = dict(params, approvedAction=step)
            try:
                result = vs._dispatch(bot.call_worker, session.cancelled, command, params, observed_at=stamp,
                                      observed_client=rect, approved_key=walk_key or "O", approved_gesture="click",
                                      approved_action="open_options" if step=="open" else step)
            except vs._Stop as exc:
                raise RuntimeError(input_error(command, exc.detail or exc.code, time.monotonic()-stamp)) from exc
            if not vs._command_executed(result):
                raise RuntimeError(input_error(command, result.get("vetoed"), time.monotonic()-stamp))
            if command == "mouse_curve":
                guard()
                verified_worker(session, bot.call_worker("status"), seq)
            if recording and command == "click":
                tick = click_receipt(result)
                verified_worker(session, bot.call_worker("status"), seq)
            if walk_key and command == "press_key":
                tick = walk_receipt(result,walk_key)
                verified_worker(session, bot.call_worker("status"), seq)
            return result

        if recording:
            from .guide_demonstrations import record
            def watch():
                guard()
                if session.cancelled.is_set() or session.stop_event.is_set():
                    raise RuntimeError("시연 중지 요청을 확인했습니다.")
                if prepared and any(path.exists() for path in session.flags):
                    raise RuntimeError("시연 정지 상태가 변경됐습니다.")
            return record(step, destination, previous, source, target, rect, signature, watch, send, walk_key=walk_key)
        if step == "open":
            available, stamp = observe()
            if not available:
                raise RuntimeError("현재 화면에서는 옵션을 열 수 없습니다.")
            send("press_key", dict(keys="O", holdMs=40), stamp)
            return "옵션 열기 입력을 보냈습니다."
        if step in ("input", "selector", "point_wasd", "wasd", "apply", "close", "restore_selector", "restore_mouse"):
            from .poe2_quest_goal_matcher import PersistentWinRtOcr
            reader = OptionReader(PersistentWinRtOcr("ko"))
            reader.recognize_bgr(np.zeros((64, 96, 3), np.uint8), 1.)
            if step == "point_wasd":
                point, stamp = observe()
                if not point:
                    raise RuntimeError("목록에서 WASD를 찾지 못했습니다.")
                send("mouse_curve",dict(x=point[0], y=point[1],duration=90),stamp)
                again, _ = observe()
                guard()
                if point != again or point != game_frames._cursor():
                    raise RuntimeError("커서가 WASD 항목 위에 있지 않습니다.")
                return dict(previous,step=step,point=point,local=(point[0]-rect[0],point[1]-rect[1]),
                            surface=pending["surface"])
            if step == "wasd":
                receipt = choose_pointed(observe,game_frames._cursor,previous["point"],send)
            else:
                receipt = click_tab(observe, send)
            if step in ("selector", "wasd", "restore_selector"):
                sent_tick = click_receipt(receipt)
                verified_worker(session, bot.call_worker("status"), seq)
                if (sent_tick is None or cancel.is_set() or demo.physical_esc_triggered()
                        or not demo._target(target) or sent_tick != demo._last_input_tick()):
                    raise RuntimeError("설정 변경 중 사용자 개입을 확인했습니다.")
                return dict(pending,step=step,target=target,tick=sent_tick,config=signature,until=time.monotonic()+120.)
            return {"input":"입력 탭 선택 요청", "apply":"WASD 저장 요청", "close":"설정 창 닫기 요청",
                    "restore_mouse":"저장 전 입력 방식 선택만 원래 값으로 복원 요청"}[step]
        raise RuntimeError("지원하지 않는 설정 요청입니다.")
    finally:
        try:
            if session is not None and session.worker is not None:
                try:
                    vs._shutdown(session, bot, controller.read)
                finally:
                    for path in (bot.STREAM_STATUS_FILE, bot.STATUS_FILE, bot.OVERLAY_HEARTBEAT_FILE):
                        item = controller.read(path)
                        if item.get("pid") == os.getpid() and item.get("mode") == "input_options":
                            bot.write_json_safe(path, dict(item, running=False))
        finally:
            try:
                if session is not None:
                    session.cancelled.set()
                if source is not None:
                    source.close()
                if reader is not None:
                    reader.close()
            finally:
                vs._lock.release()
