import time
import cv2

from .skill_bar import CONFIG
from .state import read

TAB = {"입력", "입력설정", "input"}
SWITCH = {"키보드입력방식전환", "키보드입력방법전환", "togglekeyboardinputmethod"}
SAVE = {"저장", "적용", "save", "apply"}
MENU = (176, 133, 310, 213)
MOUSE = {"마우스및키보드", "마우스와키보드", "키보드및마우스", "마우스",
         "키보드와마우스", "mouse&keyboard", "mouseandkeyboard", "mouse",
         "keyboard&mouse", "keyboardandmouse", "마우스&키보드", "키보드&마우스"}
ARROW = (301, 122)


class Blocked(Exception):
    pass


def mode_of(text):
    fields = {}
    section = ""
    for line in text.splitlines():
        if line.strip().startswith("["):
            section = line.strip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if section == "[GENERAL]" and sep and key in ("user_input_mode", "last_selected_KBM_input_mode"):
            if key in fields:
                return None
            fields[key] = value.strip().lower()
    mode = fields.get("user_input_mode")
    selected = fields.get("last_selected_KBM_input_mode")
    if mode == selected == "wasd":
        return "wasd"
    mouse_modes = ("mouse", "keyboard", "kbm", "click_to_move", "mouse_and_keyboard")
    if mode in mouse_modes and selected in mouse_modes:
        return "mouse"


def current():
    return mode_of(CONFIG.read_text(encoding="utf-8-sig", errors="replace"))


def match(lines, labels):
    hits = [(row["x"] + row["w"] // 2, row["y"] + row["h"] // 2)
            for row in lines if "".join(row["text"].lower().split()) in labels]
    if len(hits) > 1:
        raise Blocked("동일한 설정 항목이 여러 개입니다.")
    return hits[0] if hits else None


CLOSE = {"닫기", "close"}
CONTEXT = {"키보드입력방식", "키보드입력방법", "keyboardinputmethod"}
TOGGLE = {"전환", "변경", "toggle", "switch"}


def target(labels):
    if labels == TAB:
        return 250, 72
    if labels == SAVE:
        return 76, 433
    if labels is None:
        return 272, 433


def layout(frame):
    if frame.shape != (576, 960, 3):
        return False
    gray = cv2.cvtColor(frame[:460, :343], cv2.COLOR_BGR2GRAY)
    # Five raised tabs above the inset pane, three separately framed footer buttons.
    for x in (102, 135, 175, 216, 250):
        tab = gray[67:78, x-10:x+11]
        if not 26 < tab.mean() < 165 or tab.std() < 3:
            return False
    for x in (76, 174, 272):
        button = gray[421:445, x-46:x+47]
        if button[5:18].mean() > 90 or button[6:18, 32:60].max() < 75:
            return False
        for edge in (button[:6, 7:-7], button[-6:, 7:-7],
                     button[3:-3, :8].T, button[3:-3, -8:].T):
            if (edge.max(axis=0) - edge.min(axis=0)).mean() < 12:
                return False
        if x != 76:
            b, _, r = cv2.split(frame[421:445, x-46:x+47].astype("int16"))
            if ((r-b > 10) & (r > 45)).sum() < 35:
                return False
    return (gray[95:400, 35:302].mean() < 85
            and all(gray[100:395, x-6:x+6].max(axis=1).mean() > 35 for x in (32, 316)))


def switch_point(lines):
    candidates = []
    for row in lines:
        text = "".join(row["text"].lower().split())
        if text in SWITCH:
            candidates.append(row)
        elif text in TOGGLE and any(
                "".join(label["text"].lower().split()) in CONTEXT
                and label["x"] + label["w"] <= row["x"]
                and abs(label["y"] + label["h"]/2 - row["y"] - row["h"]/2) <= 6
                for label in lines):
            candidates.append(row)
    return match(candidates, SWITCH | TOGGLE)


def crop_point(engine, frame, box, labels):
    left, top, right, bottom = box
    crop = frame[top:bottom, left:right]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    point = None
    for image, scale in ((crop, 6), (cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR), 8)):
        lines = engine.recognize_bgr(image, upscale=scale)
        hit = match([r for r in lines if 0 <= r["x"] < r["x"]+r["w"] <= right-left
                     and 0 <= r["y"] < r["y"]+r["h"] <= bottom-top], labels)
        if hit:
            if point and max(abs(a-b) for a, b in zip(point, hit)) > 5:
                raise Blocked("입력 방식 항목 위치가 불분명합니다.")
            point = hit
    if point:
        return int(left + point[0]), int(top + point[1])


def dropdown(engine, frame):
    if not layout(frame) or current() != "wasd" or frame[119:126, 297:305].max() < 45:
        return None
    value_box = (192, 114, 229, 131)
    if (crop_point(engine, frame, (36, 111, 107, 131), {"입력방식", "inputmethod"})
            and crop_point(engine, frame, value_box, {"wasd"})):
        return ARROW

    # Korean WinRT can lose the row label and read the final D as O.
    lines = engine.recognize_bgr(frame[90:165, 36:314], upscale=3)
    aim = match([r for r in lines if 0 <= r["x"] < r["x"] + r["w"] <= 140
                 and 0 <= r["y"] < r["y"] + r["h"] <= 75], {"조준모드"})
    if aim and abs(90 + aim[1] - 164) <= 8 and crop_point(
            engine, frame, value_box, {"wasd", "waso"}):
        return ARROW


def locate(frame, labels):
    from .poe2_quest_goal_matcher import PersistentWinRtOcr
    if labels == SWITCH:
        regions = [(34, 91, 310, 405, 3), (37, 92, 308, 404, 5),
                   (34, 91, 310, 270, 6), (34, 235, 310, 405, 6)]
    else:
        x, y = target(labels)
        dx = 15 if labels == TAB else 43
        regions = [(x-dx, y-9, x+dx, y+10, scale) for scale in (3, 5)]
    engine = PersistentWinRtOcr("ko")
    points = []
    try:
        if labels == MOUSE:
            return crop_point(engine, frame, MENU, MOUSE)
        if labels == SWITCH and dropdown(engine, frame):
            return ARROW
        for left, top, right, bottom, scale in regions:
            crop = frame[top:bottom, left:right]
            if scale >= 5:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                crop = cv2.cvtColor(cv2.equalizeHist(gray), cv2.COLOR_GRAY2BGR)
            lines = engine.recognize_bgr(crop, upscale=scale)
            lines = [r for r in lines if 0 <= r["x"] < r["x"]+r["w"] <= right-left
                     and 0 <= r["y"] < r["y"]+r["h"] <= bottom-top]
            point = switch_point(lines) if labels == SWITCH else match(lines, labels or CLOSE)
            if point:
                pos = int(point[0]+left), int(point[1]+top)
                if labels != SWITCH:
                    return pos
                if 176 <= pos[0] <= 310 and 113 <= pos[1] <= 132:
                    continue
                if points and any(abs(a-b) > 8 for a,b in zip(points[0], pos)):
                    raise Blocked("전환 버튼 위치가 일치하지 않습니다.")
                points.append(pos)
    finally:
        engine.close()
    return points[0] if points else target(labels)


def quiet(agent, opened=False):
    modes = ("MOVE", "UI_OPEN_SAFE_PAUSE") if opened else ("MOVE",)
    return (agent.get("mode") in modes
            and not any(agent.get(k) for k in ("detectedMonsters", "bossPattern", "bossFight",
                                               "deathFrame", "dead", "deathTravelBlocked")))


def safe(agent, opened=False):
    return quiet(agent, opened) and -.1 <= time.time()-agent.get("updatedAt", 0) < 1.25


def capture(app, opened):
    shot, frame = app.capture()
    if (frame is None or app.stop.is_set() or not app.manual or not app.ready()
            or not safe(read(app.root/"reflex_bot_status.json"), opened)):
        raise Blocked("게임 화면 또는 안전 상태를 확인하지 못했습니다.")
    if opened:
        from ui_header_detector import detect_ui_headers
        if detect_ui_headers(frame).visible_panels != {"options"} or not layout(frame):
            raise Blocked("설정창 단독 표시를 확인하지 못했습니다.")
    elif not app.safe_field(frame):
        raise Blocked("안전한 게임 화면이 필요합니다.")
    return shot, frame


def input_active(frame):
    gray = cv2.cvtColor(frame[67:78], cv2.COLOR_BGR2GRAY)
    return gray[:, 240:261].mean() > max(
        gray[:, x-10:x+11].mean() for x in (102, 135, 175, 216)) + 5


def click(app, labels, description):
    _, before = capture(app, True)
    before = before.copy()
    try:
        expanded = send_click(app, labels, description, before)
        if expanded:
            closed = before
            _, before = capture(app, True)
            before = before.copy()
            send_click(app, MOUSE, "마우스 입력 방식 선택", before, closed)
    except Exception:
        if labels == SWITCH and app.root.is_dir():
            path = app.root / "input_settings_failed.png"
            if not path.is_symlink():
                try:
                    path.write_bytes(cv2.imencode(".png", before)[1].tobytes())
                except (OSError, cv2.error):
                    pass
        raise


def send_click(app, labels, description, before, closed=None):
    switching = labels in (SWITCH, MOUSE)
    if switching and (not input_active(before) or current() != "wasd"):
        raise Blocked("입력 탭 선택을 확인하지 못했습니다.")
    point = locate(before, labels)
    if not point:
        raise Blocked(description + " 문구를 확대 인식하지 못했습니다.")
    shot, frame = capture(app, True)
    x, y = point
    opening = labels == SWITCH and point == ARROW
    def patch(image):
        return image[max(0,y-9):y+10, max(0,x-40):x+41]
    def unchanged(a, b, limit):
        if a.shape != b.shape or cv2.absdiff(patch(a), patch(b)).mean() > limit:
            return False
        if opening or labels == MOUSE:
            for left, right in ((36, 107), (176, 310)):
                if cv2.absdiff(a[113:132, left:right], b[113:132, left:right]).mean() > limit:
                    return False
        return True
    if labels == MOUSE and (closed is None or
            cv2.absdiff(patch(closed), patch(before)).mean() <= 6):
        raise Blocked("펼쳐진 입력 방식 목록을 확인하지 못했습니다.")
    if not unchanged(before, frame, 3):
        raise Blocked(description + " 위치의 화면이 바뀌었습니다.")
    if switching and (not input_active(frame) or current() != "wasd"):
        raise Blocked("전환 직전 WASD 상태가 바뀌었습니다.")
    def validate(fresh):
        return (app.manual and not app.stop.is_set() and layout(fresh)
                and safe(read(app.root/"reflex_bot_status.json"), True)
                and (not switching or (input_active(fresh) and current() == "wasd"
                     and unchanged(frame, fresh, 6))))

    if app.panel_action("filter_click", x, y, frame, shot, {"options"},
                        validate_click=validate).get("state") != "sent":
        raise Blocked(description + " 입력이 차단됐습니다.")
    app.stop.wait(.5)
    return opening


def change(app, agent):
    busy = app.busy()
    manual = app.manual is True
    if ((busy and not manual) or (agent and not quiet(agent, True)) or app.passive_open
            or getattr(app, "death_portal_wait", None)):
        return "다른 작업 중이거나 안전한 이동 상태가 아닙니다."
    agent = read(app.root / "reflex_bot_status.json")
    if not safe(agent, True) or app.stop.is_set():
        return "다른 작업 중이거나 안전한 이동 상태가 아닙니다."
    held = opened = False
    try:
        flag = app.root / "panel_hold.flag"
        if manual:
            if (app.storage or app.inventory_opened or not flag.is_file()
                    or max(app.until, app.review_until, getattr(app, "checkpoint_until", 0)) > time.monotonic()):
                raise Blocked("다른 수동 작업이 진행 중입니다.")
        else:
            if flag.exists() or app.control("hold").get("state") != "held":
                raise Blocked("자동 조작 정지 실패")
            held = True
        for _ in range(30):
            if app.ready() or app.stop.wait(.05):
                break
        from . import poe2_local_reflex_bot as bot
        mode = current()
        existing = manual or agent.get("mode") == "UI_OPEN_SAFE_PAUSE"
        shot, _ = capture(app, existing)
        if mode == "mouse":
            return "이미 마우스 이동입니다."
        if mode != "wasd":
            raise Blocked("현재 이동 방식이 불분명합니다.")
        if not shot or not app.ready() or not bot.game_window_matches(shot) or app.stop.is_set():
            raise Blocked("게임 창 또는 실행 상태가 바뀌었습니다.")
        opened = True
        if not existing:
            if not bot.call_worker("game_panel", {"panel": "options"}).get("ok"):
                raise Blocked("설정창 열기 요청을 확인하지 못했습니다.")
            app.stop.wait(.5)
        click(app, TAB, "입력 탭")
        click(app, SWITCH, "키보드 입력 방식 전환")
        if current() != "mouse":
            click(app, SAVE, "저장 또는 적용")
        for _ in range(12):
            if current() == "mouse" or app.stop.wait(.15):
                break
        if current() != "mouse":
            raise Blocked("전환 후 마우스 이동 설정이 확인되지 않았습니다.")
        click(app, None, "닫기")
        capture(app, False)
        if current() != "mouse":
            raise Blocked("닫은 뒤 이동 설정이 유지되지 않았습니다.")
        opened = False
        return "마우스 이동으로 변경했습니다." + (" 기존 수동 정지를 유지합니다." if manual else "")
    except Blocked as exc:
        reason = str(exc)
    except Exception as exc:
        reason = "이동 설정 확인 실패 " + type(exc).__name__
    finally:
        if held and not opened and not app.stop.is_set():
            app.control("resume")
    return reason + (" 자동 조작을 정지한 채로 유지합니다." if opened else "")
