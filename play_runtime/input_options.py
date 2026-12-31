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


def request(page, args):
    baseline = demo._flags(_stop_flags())
    tick = demo._last_input_tick()
    if not isinstance(args, dict) or set(args) != {"confirmed", "request_id", "issued_at", "step"}:
        return {"error": "잘못된 옵션 변경 요청입니다."}
    rid, issued, step = args["request_id"], args["issued_at"], args["step"]
    if (args["confirmed"] is not True or step not in guide_control.WASD_STEPS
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
    page._reset_cancel()
    page._input_result = dict(step=step, request_id=rid, state="checking", issued_at=issued)
    cancel = page._cancel
    page._launch("input_options", lambda: run_step(step, cancel, issued, tick, target, baseline))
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


def locate_tab(frame, reader):
    from ui_header_detector import detect_ui_headers
    panel = frame[:, :round(frame.shape[0] * .64)]
    info = detect_ui_headers(panel)
    if info.visible_panels != {"options"} or info.scores.get("options", 0.) < .8:
        return None
    title = info.boxes["options"]
    x,y,w,h = title
    left = max(0, x - round(.1*w))
    top = y+h+round(.05*h)
    strip = panel[top:y+h+round(.39*h),left:x+w]
    if not strip.size:
        return None
    gray = cv2.cvtColor(strip,cv2.COLOR_BGR2GRAY)
    pad = round(.14*h)
    mask = cv2.threshold(gray,82,255,cv2.THRESH_BINARY)[1]
    view = cv2.copyMakeBorder(cv2.cvtColor(mask,cv2.COLOR_GRAY2BGR),pad,pad,pad,pad,cv2.BORDER_CONSTANT)
    words = reader.recognize_bgr(view,3.)
    return input_tab(title,[dict(r,x=r["x"]+left-pad,y=r["y"]+top-pad) for r in words])


def click_tab(observe, send):
    point, stamp = observe()
    if not point:
        raise RuntimeError("설정 창과 입력 탭을 확인할 수 없습니다.")
    x, y = point
    send("mouse_curve", dict(x=x, y=y, duration=90), stamp)
    current, observed = observe()
    if current != point or observed <= stamp:
        raise RuntimeError("마우스 이동 후 설정 항목 확인에 실패했습니다.")
    send("click", dict(x=x, y=y, button="left", aimed=True, holdMs=40), observed)


def same_control(old, new, point):
    if old.shape != new.shape:
        return False
    x, y = point
    height, width = old.shape[:2]
    margin = round(height * .014)
    if not margin < x < width - margin or not margin < y < height - margin:
        return False
    header = np.s_[:round(height * .115), :round(height * .60)]
    around = np.s_[y-margin:y+margin, x-margin:x+margin]
    return np.array_equal(old[header], new[header]) and np.array_equal(old[around], new[around])


def input_error(command, reason, age):
    if not re.fullmatch("[a-zA-Z_]{1,48}", str(reason or "")):
        reason = "unknown_worker_error"
    return f"{command} {reason} ({round(age * 1000)}ms)"


def run_step(step, cancel, issued, tick, target, baseline):
    from . import controller, vision_session as vs
    from .vision_io_core import WORKER_FILE, PAUSE_FLAG
    if not vs._lock.acquire(blocking=False):
        raise RuntimeError("진행 중인 가이드 작업을 확인했습니다.")
    source = session = reader = None
    bot = controller.bot
    try:
        if (demo._flags(_stop_flags()) != baseline or PAUSE_FLAG.exists()
                or game_frames.GameFrames.current or WORKER_FILE.exists() or step not in guide_control.WASD_STEPS
                or not -.5 <= time.time() - issued < 4. or not ensure_foreground(target, cancel, tick)
                or demo._flags(_stop_flags()) != baseline):
            raise RuntimeError("가이드 입력이 없는 상태에서 게임 창이 맨 앞에 있어야 합니다.")
        if step == "focus":
            return "POE2가 맨 앞에 있습니다."
        rect = demo._client(target[0])
        config = vs._config_path(skill_bar)
        text = config.read_text(encoding="utf-8-sig")
        if options_key(text) != "O":
            raise RuntimeError("게임의 옵션 키를 확인하지 못했습니다.")
        conflicts = (PAUSE_FLAG, controller.ROOT / "resume_play.flag", controller.ROOT / "panel_hold.flag",
                     controller.ROOT / "guided_release_failed.flag")
        def guard():
            if (cancel.is_set() or demo.physical_esc_triggered() or not -.5 <= time.time() - issued < 6
                    or tick is None or demo._last_input_tick() != tick
                    or any(path.exists() for path in conflicts) or not demo._target(target)
                    or demo._client(target[0]) != rect or config.read_text(encoding="utf-8-sig") != text):
                raise RuntimeError("중지, 초점 또는 설정 변경으로 입력을 취소했습니다.")
            vs._hands_off()
            vs._require_idle_keyboard()
        guard()
        session = controller.Session(queue.Queue())
        session.guided_only = True
        session.input_option_step = step
        session.approved_binding_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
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

        def observe():
            guard()
            raw, _, stamp = game_frames.current_client_frame(source=source, target=target, after=time.monotonic())
            if step == "open":
                return can_open(raw), stamp
            point = locate_tab(raw, reader)
            if not point:
                return None, stamp
            fresh, _, _ = game_frames.current_client_frame(source=source, target=target, after=time.monotonic())
            if not same_control(raw, fresh, point):
                return None, stamp
            return (rect[0]+point[0], rect[1]+point[1]), stamp

        def send(command, params, stamp):
            nonlocal prepared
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
                                      observed_client=rect, approved_key="O", approved_gesture="click",
                                      approved_action="open_options" if step=="open" else step)
            except vs._Stop as exc:
                raise RuntimeError(input_error(command, exc.detail or exc.code, time.monotonic()-stamp)) from exc
            if not vs._command_executed(result):
                raise RuntimeError(input_error(command, result.get("vetoed"), time.monotonic()-stamp))
            if command == "mouse_curve":
                guard()
                verified_worker(session, bot.call_worker("status"), seq)

        if step == "open":
            available, stamp = observe()
            if not available:
                raise RuntimeError("현재 화면에서는 옵션을 열 수 없습니다.")
            send("press_key", dict(keys="O", holdMs=40), stamp)
            return "옵션 열기 입력을 보냈습니다."
        if step == "input":
            from .poe2_quest_goal_matcher import PersistentWinRtOcr
            reader = PersistentWinRtOcr("ko")
            reader.recognize_bgr(np.zeros((64, 96, 3), np.uint8), 1.)
            click_tab(observe, send)
            return "입력 탭 선택을 요청했습니다."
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
