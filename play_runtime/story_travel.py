"""Bounded story map inspection. Only the controller owns tool enablement."""
import time
from functools import lru_cache

import cv2
from ui_header_detector import detect_ui_headers
from . import panels, poe2_quest_goal_matcher as goals
from .state import read, log_event


@lru_cache(maxsize=1)
def catalog():
    return goals._load_zone_catalog()


def zone(text):
    entry = catalog().get(goals.normalize_ko_text(text), {})
    return goals._place(text) or entry.get("name_ko", "")


def route(origin, goal):
    start, target = zone(origin), zone(goal) or goals._destination(goal)
    if not start or not target or start == target:
        return []
    queue = [(start, [])]
    seen = {start}
    for node, path in queue:
        entry = catalog().get(goals.normalize_ko_text(node), {})
        links = goals._LINKS.get(node, entry.get("connected_zones") or ())
        for raw in links:
            nxt = zone(raw)
            if not nxt or nxt in seen:
                continue
            if nxt == target:
                return path + [nxt]
            seen.add(nxt)
            queue.append((nxt, path + [nxt]))
    return []


def choose(path, confirmed):
    return next((name for name in reversed(path) if name in confirmed), None)


def story_goal(agent):
    # The matcher publishes the final destination as goalText for routed goals.
    goal = agent.get("goalText") or ""
    profile = agent.get("goalProfile") or {}
    objective = agent.get("questObjective") or profile.get("questObjective") or ""
    if not objective:
        return goal
    target = goals._destination(objective) or zone(objective)
    if target and target != goal:
        path = route(agent.get("currentZone"), target)
        if path and zone(goal) == path[0]:
            return target
    return goal


def story_frame(shot, frame):
    """Keep detector pixels and img_to_screen_xy in the same coordinate space."""
    if not shot or frame is None or frame.shape not in ((520,960,3),(576,960,3)):
        return None, None
    h,w = frame.shape[:2]
    if (shot.get("imageWidth"),shot.get("imageHeight")) != (w,h):
        return None, None
    cw,ch = shot.get("cropWidth"),shot.get("cropHeight")
    if (not shot.get("gameHwnd") or shot.get("cropFallback")
            or not isinstance(cw,int) or not isinstance(ch,int) or cw<=0 or ch<=0
            or abs(ch*w-cw*h)>cw):
        return None, None
    if h != 576:
        # Require native evidence as well as the resized detector result.
        native_close = tuple(x for x in (612,round(480+132*h/576))
                             if panels.close_point(frame,x,round(32*h/576)))
        shot = dict(shot,storyClose=native_close)
        frame = cv2.resize(frame,(960,576))
    return dict(shot,imageHeight=576,storyHeight=h), frame


def same_view(a,b):
    return bool(a and b and a.get("gameHwnd") and all(a.get(k)==b.get(k) for k in
                ("gameHwnd","cropX","cropY","cropWidth","cropHeight",
                 "imageWidth","imageHeight","storyHeight")))


def map_header(frame):
    # At wider aspect ratios the top controls may scale around screen center.
    # Only rectify the header for recognition. Marker coordinates stay unchanged.
    if frame is None:
        return None, None
    scale = 520/576
    centered = round(480+(612-480)*scale)
    points = [x for x in (612,centered) if panels.close_point(frame,x,32)]
    if len(points) != 1:
        return None, None
    x = points[0]
    if x != 612:
        frame = frame.copy()
        margin = round(480*(1-scale))
        frame[:64] = cv2.resize(frame[:64,margin:-margin],(960,64))
    return frame, (x,32)


def label(lines, before):
    if any(word in goals.normalize_ko_text(line) for line in lines
           for word in ("잠김","잠겨","미발견","비활성","불가","해제필요","사용할수없")):
        return None
    names = set(filter(None, map(zone, lines)))
    if len(names) == 1 and not names.intersection(map(zone, before)):
        return names.pop()


def tooltip(frame, point):
    x,y = point
    left = max(0,x-130)
    rows = panels.passive_text(frame[max(0,y-100):y+60,left:x+130])
    return [row["text"] for row in rows
            if not zone(row["text"]) or abs(left+row["x"]+row["w"]/2-x)<=24]


_last_title = (None, None)


def map_title(frame):
    global _last_title
    header, point = map_header(frame)
    if not point or set(detect_ui_headers(frame).visible_panels)-{"waypoint"}:
        return None
    if header is not frame and set(detect_ui_headers(header).visible_panels)-{"waypoint"}:
        return None
    # Cover every OCR crop in panels._map_title. Never cache X or panel checks.
    key = (panels._map_title, header[21:42,415:546].tobytes())
    previous, title = _last_title
    if key != previous:
        title = next((s for s in ("세계","순간이동","세계지도")
                      if panels._map_title(header,s)), None)
        _last_title = key, title
    return title


def world_map(frame):
    return map_title(frame) in ("세계","세계지도")


def waypoint_menu(frame):
    return map_title(frame) == "순간이동"


class StoryTravel:
    def __init__(self):
        self.phase = ""
        self.field_checked = False
        self.attempted = set()
        self.arrival = None

    def poll(self, app):
        if self.arrival:
            path, offset, target, deadline = self.arrival
            actual = goals.read_latest_zone_from_log(path, since_byte=offset)
            if actual or time.monotonic() >= deadline:
                log_event("session","story_arrival",target=target,actual=actual,
                          verified=zone(actual)==target)
                self.arrival = None
                self.finish(app,"arrival_checked" if actual else "arrival_timeout")
        elif self.phase and time.monotonic() >= app.story_until:
            self.finish(app,"pause_expired")

    def finish(self, app, reason):
        log_event("session","story_travel",reason=reason,phase=self.phase,
                  route=self.path,confirmed=sorted(self.confirmed))
        self.phase = ""
        app.story_until = 0
        return True

    def safe(self, live, agent, *, waiting=False, guarded=False):
        app = live.computer
        info = read(live.root/"continuous_stream_status.json")
        mode = agent.get("mode")
        return (info and agent.get("running")
                and (not guarded or (info.get("live") or {}).get("guard"))
                and (mode in ("MOVE","UI_OPEN_SAFE_PAUSE") or
                     (waiting and mode in ("LOADING_SAFE_PAUSE","TOWN_SAFE_PAUSE","PAUSED_FOR_SUPERVISOR")))
                and not (live.gold_target or live.order.stage or live.protected or live.stop.is_set()
                         or app.manual or app.storage or app.inventory_opened or app.passive_open
                         or app.cards or app.farm_hover or getattr(app,"death_portal_wait",None))
                and live.messages.empty()
                and not any(source.get(k) for source in (agent,info) for k in (
                    "detectedMonsters","bossPattern","bossFight","deathTravelBlocked","deathFrame",
                    "farmDestination","farmReturning","farmingFallback","instanceResetNeeded",
                    "pendingTownTask","pendingTrade","manual","waypoint","travel","resting",
                    "menu","menuOpen","interrupted","interruption","storage")))

    def adopt_world(self, live, agent, message, shot, frame):
        """Use the existing checkpoint guard before taking over an open map."""
        from .computer import bot, town
        app = live.computer
        origin = agent.get("currentZone")
        if (message or self.phase or agent.get("mode") != "UI_OPEN_SAFE_PAUSE"
                or not zone(origin) or origin in self.attempted or agent.get("moveHeld")
                or (agent.get("lastHpRatio") or 0)<.8 or not self.safe(live,agent,guarded=True)
                or not app.ready() or not bot.game_window_matches(shot)):
            return False
        goal = story_goal(agent)
        path = route(origin,goal)
        normalized, image = story_frame(shot,frame)
        if not path or image is None or (self.field_checked and not town(origin)):
            return False
        # U replaces the skill strip. Check both visible globes on the map itself.
        hp, mp = bot.estimate_hp_mp_ratio_bgr(frame)
        if hp < .8 or mp <= 0:
            return False
        try:
            if not world_map(image):
                return False
        except (OSError, ValueError, RuntimeError):
            return False
        self.origin, self.goal, self.path, self.hub = origin, goal, path, town(origin)
        self.view, self.scan_phase = normalized, ""
        self.phase, self.confirmed = "world", set()
        self.attempted.add(origin)
        self.field_checked |= not self.hub
        now = time.monotonic()
        self.deadline, app.story_until = now+3, now+5
        return True

    def tick(self, live, agent, message):
        from .computer import town
        app = live.computer
        now = time.monotonic()
        if self.arrival:
            if message or not self.safe(live,agent):
                app.story_until = 0
                return False
            return True
        # A transitional pause may retain ownership, never authorize input.
        waiting = self.phase in ("world","menu","approach") and agent.get("mode") not in ("MOVE","UI_OPEN_SAFE_PAUSE")
        if message or not self.safe(live,agent,waiting=waiting):
            return self.finish(app,"interrupted") if self.phase else False
        origin, goal = agent.get("currentZone"), story_goal(agent)
        if not self.phase:
            hub = town(origin)
            if (not origin or agent.get("mode")!="MOVE" or app.busy()
                    or (not hub and self.field_checked) or origin in self.attempted
                    or (agent.get("lastHpRatio") or 0)<.8):
                return False
            path = route(origin,goal)
            if hub and not path:
                return False
            self.origin, self.goal, self.path, self.hub = origin, goal, path, hub
            self.scan_phase = ""
            self.view = None
            self.phase, self.confirmed = "open", set()
            self.deadline = now+3
            app.story_until = now+5
            return True

        def eligible():
            latest = read(live.root/"reflex_bot_status.json")
            return (time.monotonic()<app.story_until and self.safe(live,latest,guarded=True)
                    and latest.get("currentZone")==self.origin
                    and story_goal(latest)==self.goal
                    and not latest.get("moveHeld") and (latest.get("lastHpRatio") or 0)>=.8)

        if now >= app.story_until or origin != self.origin or goal != self.goal:
            return self.finish(app,"context_changed")
        app.story_until = now+5
        if waiting or not app.ready() or not eligible():
            return self.finish(app,"guard_timeout") if now>=self.deadline else True
        shot, frame = story_frame(*app.capture())
        if frame is None or (self.view and not same_view(self.view,shot)):
            return self.finish(app,"capture_failed")
        self.view = shot
        try:
            return self.advance(app,shot,frame,eligible,now)
        except (OSError, ValueError, RuntimeError) as exc:
            return self.finish(app,"map_unclear_"+type(exc).__name__)

    def advance(self, app, shot, frame, eligible, now):
        from .computer import bot
        from .farm_travel import same_waypoint
        def clear(v):
            return app.safe_field(v) and not detect_ui_headers(v).visible_panels
        if self.phase == "open":
            if not clear(frame) or not eligible() or not app.ready() or not bot.game_window_matches(shot):
                return self.finish(app,"unsafe_start")
            if self.hub:
                self.attempted.add(self.origin)
            else:
                self.field_checked = True
            if not bot.call_worker("game_panel",{"panel":"world"}).get("ok"):
                return self.finish(app,"world_denied")
            self.phase, self.deadline = "world", now+3
            return True
        if self.phase == "approach":
            if now >= self.deadline:
                return self.finish(app,"waypoint_not_visible")
            if not clear(frame):
                return True
            if point:=app._find_waypoint(frame):
                if not app.story_pointer(shot,point,eligible,lambda v: clear(v) and same_waypoint(v,point)
                                         and time.monotonic()<self.deadline):
                    return self.finish(app,"waypoint_changed")
                self.phase, self.deadline = "menu", now+7
                return True
            if now < self.next_step or self.steps >= 3:
                return True
            point = app._next_portal_approach_point(frame,self.origin,start=self.steps,story=True)
            if not point:
                return self.finish(app,"no_safe_step")
            def walkable(v):
                return (clear(v) and not app._find_waypoint(v)
                        and app._next_portal_approach_point(v,self.origin,start=self.steps,story=True)==point
                        and time.monotonic()<self.deadline)
            if not app.story_pointer(shot,point,eligible,walkable):
                return self.finish(app,"step_changed")
            self.steps += 1
            self.next_step = time.monotonic()+1.2
            return True

        world = self.phase == "world"
        matches = world_map if world else waypoint_menu
        if not matches(frame):
            return self.finish(app,"map_unclear") if now>=self.deadline else True
        if self.scan_phase != self.phase:
            self.points = app._waypoint_markers(frame)
            # The title can render before the destination layer.
            if self.path and not self.points and now < self.deadline:
                return True
            self.scan_phase = self.phase
            self.deadline = now+18
        if self.points and now<self.deadline and self.path:
            point = self.points.pop(0)
            if point not in app._waypoint_markers(frame):
                return True
            before = tooltip(frame,point)
            if not app.story_pointer(shot,point,eligible) or app.stop.wait(.33):
                return self.finish(app,"hover_interrupted")
            fresh, image = story_frame(*app.capture())
            if (not same_view(shot,fresh) or not matches(image)
                    or point not in app._waypoint_markers(image) or not eligible()):
                return True
            name = label(tooltip(image,point),before)
            if name not in self.path:
                return True
            if world:
                self.confirmed.add(name)
                if name == self.path[-1]:
                    self.points.clear()
                return True
            if name != self.target:
                return True
            path = goals.find_poe2_log_path()
            offset = None
            def verify(v):
                nonlocal offset
                if (not waypoint_menu(v) or point not in app._waypoint_markers(v)
                        or label(tooltip(v,point),before)!=name):
                    return False
                offset = path.stat().st_size
                return zone(goals.read_latest_zone_from_log(path)) == zone(self.origin)
            if path and app.story_pointer(fresh,point,eligible,verify) and offset is not None:
                self.phase = "arrival"
                app.story_until = time.monotonic()+15
                self.arrival = path,offset,name,app.story_until
                return True
            self.points.clear()
            return True

        self.scan_phase = ""
        if world:
            closed = app.close_accidental_waypoint(shot,frame,eligible,world=True,story_match=matches)
        else:
            point = map_header(frame)[1]
            def same_menu(v):
                return map_header(v)[1] == point and waypoint_menu(v)
            closed = (point and (point == (612,32) or shot.get("storyHeight")==520)
                      and eligible() and app.story_pointer(shot,point,eligible,same_menu,close=True))
        if not closed:
            return self.finish(app,"verified_close_failed")
        self.target = choose(self.path,self.confirmed)
        if not world or not self.target:
            return self.finish(app,"map_unclear_no_verified_destination")
        if not self.hub:
            return self.finish(app,"field_resume")
        log_event("session","story_world",route=self.path,confirmed=sorted(self.confirmed),target=self.target)
        self.steps, self.next_step = 0, time.monotonic()+.8
        self.phase, self.deadline = "approach", time.monotonic()+8
        return True
