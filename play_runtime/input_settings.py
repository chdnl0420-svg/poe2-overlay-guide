import time
import cv2

from .skill_bar import CONFIG
from .state import read

TAB = {"입력", "입력설정", "input"}
SWITCH = {"키보드입력방식전환", "키보드입력방법전환", "togglekeyboardinputmethod"}
SAVE = {"저장", "적용", "save", "apply"}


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
    mouse_modes = ("mouse", "keyboard", "kbm", "click_to_move")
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


def locate(frame, labels):
    from .poe2_quest_goal_matcher import PersistentWinRtOcr
    h, w = frame.shape[:2]
    top, bottom = (0, h//3) if labels == TAB else ((2*h//3, h) if labels == SAVE else (h//9, h))
    engine = PersistentWinRtOcr("ko")
    try:
        for scale, margin in ((2, 0), (3, w//8), (4, w//5)):
            lines = engine.recognize_bgr(frame[top:bottom, margin:w-margin], upscale=scale)
            point = match(lines, labels)
            if point:
                return point[0]+margin, point[1]+top
    finally:
        engine.close()


def close_button(frame):
    from .panels import close_point
    h, w = frame.shape[:2]
    b, g, r = cv2.split(frame[:h//5, w//2:].astype("int16"))
    mask = ((r-b > 32) & (r-g > 15)).astype("uint8")
    stats = cv2.connectedComponentsWithStats(mask)[2]
    points = []
    for x, y, width, height, area in stats[1:]:
        point = int(x+width//2+w//2), int(y+height//2)
        if 8 <= width <= 24 and 8 <= height <= 24 and area >= 40 and close_point(frame, *point):
            points.append(point)
    if len(points) != 1:
        raise Blocked("설정창 상단 닫기 버튼을 확인하지 못했습니다.")
    return points[0]


def quiet(agent, opened=False):
    modes = ("MOVE", "UI_OPEN_SAFE_PAUSE") if opened else ("MOVE",)
    return (agent.get("mode") in modes
            and not any(agent.get(k) for k in ("detectedMonsters", "bossPattern", "bossFight",
                                               "deathFrame", "dead", "deathTravelBlocked")))


def safe(agent, opened=False):
    return quiet(agent, opened) and -.1 <= time.time()-agent.get("updatedAt", 0) < 1.25


def capture(app, opened):
    shot, frame = app.capture()
    if (frame is None or not app.manual or not app.ready()
            or not safe(read(app.root/"reflex_bot_status.json"), opened)):
        raise Blocked("게임 화면 또는 안전 상태를 확인하지 못했습니다.")
    if opened:
        from ui_header_detector import detect_ui_headers
        if detect_ui_headers(frame).visible_panels != {"options"}:
            raise Blocked("설정창 단독 표시를 확인하지 못했습니다.")
    elif not app.safe_field(frame):
        raise Blocked("안전한 게임 화면이 필요합니다.")
    return shot, frame


def click(app, labels, description):
    _, before = capture(app, True)
    point = locate(before, labels) if labels else close_button(before)
    if not point:
        raise Blocked(description + " 문구를 확대 인식하지 못했습니다.")
    shot, frame = capture(app, True)
    x, y = point
    def patch(image):
        return image[max(0,y-9):y+10, max(0,x-40):x+41]
    if before.shape != frame.shape or cv2.absdiff(patch(before), patch(frame)).mean() > 3:
        raise Blocked(description + " 위치의 화면이 바뀌었습니다.")
    if labels == SWITCH and current() != "wasd":
        raise Blocked("전환 직전 WASD 상태가 바뀌었습니다.")
    action = "filter_click" if labels else "close_panel"
    if app.panel_action(action, x, y, frame, shot, {"options"}).get("state") != "sent":
        raise Blocked(description + " 입력이 차단됐습니다.")
    app.stop.wait(.5)


def change(app, agent):
    if (app.busy() or (agent and not quiet(agent)) or app.passive_open
            or getattr(app, "death_portal_wait", None)):
        return "다른 작업 중이거나 안전한 이동 상태가 아닙니다."
    agent = read(app.root / "reflex_bot_status.json")
    if not safe(agent):
        return "다른 작업 중이거나 안전한 이동 상태가 아닙니다."
    held = opened = False
    try:
        if app.control("hold").get("state") != "held":
            raise Blocked("자동 조작 정지 실패")
        held = True
        for _ in range(30):
            if app.ready() or app.stop.wait(.05):
                break
        from . import poe2_local_reflex_bot as bot
        mode = current()
        shot, _ = capture(app, False)
        if mode == "mouse":
            return "이미 마우스 이동입니다."
        if mode != "wasd":
            raise Blocked("현재 이동 방식이 불분명합니다.")
        if not shot or not app.ready() or not bot.game_window_matches(shot) or app.stop.is_set():
            raise Blocked("게임 창 또는 실행 상태가 바뀌었습니다.")
        opened = True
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
        return "마우스 이동으로 변경했습니다."
    except Blocked as exc:
        reason = str(exc)
    except Exception as exc:
        reason = "이동 설정 확인 실패 " + type(exc).__name__
    finally:
        if held and not opened and not app.stop.is_set():
            app.control("resume")
    return reason + (" 자동 조작을 정지한 채로 유지합니다." if opened else "")
