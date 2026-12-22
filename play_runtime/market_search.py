"""Search-only market interaction, owned by the local live loop."""
import re
import time

from . import boot_purchase as market
from .state import read


def valid_name(value):
    return bool(isinstance(value, str) and value.strip()
                and re.fullmatch(r"[가-힣A-Za-z0-9 ]{1,64}", value))


def bound():
    config = market.CONFIG.read_text(encoding="utf-8-sig")
    return [line.strip() for line in config.splitlines()
            if re.match(r"\s*open_market_panel\b", line, re.I)] == ["open_market_panel=191"]


class Blocked(Exception):
    pass


def require(ok, message):
    if not ok:
        raise Blocked(message)


class MarketSearch:
    pending = held = False
    status = ""
    window = None

    def __init__(self, live):
        self.live = live
        self.app = live.computer
        self.flag = self.app.root / "panel_hold.flag"

    def request(self, query):
        if self.pending:
            return "이미 처리 중입니다."
        if query is None and not self.held:
            return "검색으로 정지한 상태가 아닙니다."
        if query is not None and not valid_name(query):
            return "아이템 이름만 입력하세요. 한글·영문·숫자·공백 최대 64자입니다."
        self.query = query.strip() if query is not None else None
        self.pending = True

    def step(self):
        if not self.pending:
            return self.held
        try:
            self.status = self.run()
        except Blocked as exc:
            self.status = str(exc)
        except Exception:
            self.status = "거래소 상태를 확인하지 못해 입력을 중단했습니다."
        finally:
            if self.held:
                self.status += " 자동 정지 유지 중입니다. 닫고 재개 버튼을 사용하세요."
            self.pending = False
        return True

    def safe(self, before_focus=False):
        app = self.app
        agent = read(app.root / "reflex_bot_status.json")
        modes = {"MOVE", "TOWN_SAFE_PAUSE"}
        if before_focus:
            modes.add("LOADING_SAFE_PAUSE")
        if self.held:
            modes.add("UI_OPEN_SAFE_PAUSE")
        return (self.live.connected and app.local_only and not app.stop.is_set()
                and not app.in_combat and not app.storage and not app.passive_open
                and not self.live.order.stage and not self.live.review_requested
                and self.live.decisions.pending is None
                and read(app.root / "boot_order.json").get("stage") not in
                    ("buy_sent", "bought", "swap_sent", "equipped", "storage_pending")
                and agent.get("running") and agent.get("mode") in modes
                and -.1 <= time.time() - agent.get("updatedAt", 0) < 1.25
                and not any(agent.get(k) for k in ("detectedMonsters", "bossPattern",
                    "bossFight", "deathFrame", "dead", "deathTravelBlocked"))
                and market.trade_zone())

    # guarded_click receives this scoped adapter. The real manual hold stays
    # set throughout, including during cursor motion and the final recapture.
    @property
    def manual(self):
        return not (self.held and self.app.manual and self.flag.is_file())

    def ready(self):
        return (not self.manual and self.app.ready() and self.safe()
                and (self.window is None or market.bot.game_window_matches(self.window)))

    def capture(self):
        shot, frame = self.app.capture()
        require(shot and frame is not None and frame.shape[:2] == (576, 960)
                and self.ready() and market.bot.game_window_matches(shot),
                "게임 창 또는 안전 상태가 바뀌었습니다.")
        if self.window is None:
            self.window = shot
        return shot, frame

    def click(self, action, shot, frame):
        def verify(current):
            return (market.market_visible(current)
                    and (action != "submit" or
                         market.words(current[82:105, 20:329]).strip() == self.query)
                    and self.ready())
        require(verify(frame) and market.guarded_click(self, shot, frame, market.market_control(action, None),
                                     verify, stable=False),
                "거래소 화면 또는 검색어를 확인하지 못했습니다.")

    def clear(self, frame):
        return (not market.market_visible(frame)
                and not market.detect_ui_headers(frame).visible_panels
                and not market.bot.detect_any_ui_panel_open_bgr(frame)
                and market.bot.is_active_ingame_hud_bgr(frame))

    def run(self):
        from win_utils import focus_poe2_window
        app = self.app
        require(self.safe(before_focus=True), "전투나 다른 작업이 없는 마을·은신처에서만 가능합니다.")
        if self.query is not None:
            require(bound(), "거래소 단축키 / 설정을 확인하세요.")
        if not self.held:
            require(not app.busy() and not self.flag.exists()
                    and app.control("hold").get("state") == "held", "자동 조작을 정지할 수 없습니다.")
            self.held = True
        focus_poe2_window()
        for _ in range(35):
            if self.ready() or app.stop.wait(.06):
                break
        shot, frame = self.capture()
        if self.query is None:
            if market.market_visible(frame):
                self.click("close", shot, frame)
                app.stop.wait(.45)
            for _ in range(2):
                app.stop.wait(.15)
                require(self.clear(self.capture()[1]), "열린 메뉴를 직접 닫아 주세요.")
            require(self.ready() and app.control("resume").get("state") == "resuming",
                    "재개할 수 없습니다.")
            self.held = False
            self.window = None
            return "거래소 닫힘 확인 후 자동 진행을 재개했습니다."
        if not market.market_visible(frame):
            require(self.clear(frame) and bound() and self.ready()
                    and market.bot.call_worker("game_panel", {"panel": "market"}).get("ok"),
                    "안전하게 거래소를 열 수 없습니다.")
            for _ in range(12):
                app.stop.wait(.15)
                shot, frame = self.capture()
                if market.market_visible(frame):
                    break
        self.click("type", shot, frame)
        app.stop.wait(.12)
        require(market.market_visible(self.capture()[1]) and self.ready()
                and market.bot.call_worker("market_text", {"text": self.query}).get("ok"),
                "거래소 검색란 입력을 확인하지 못했습니다.")
        app.stop.wait(.3)
        self.click("submit", *self.capture())
        return f"‘{self.query}’ 검색을 요청했습니다. 게임에서 결과를 확인하세요. 구매하지 않습니다."
