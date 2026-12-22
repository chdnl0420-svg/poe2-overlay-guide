import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from play_runtime import market_search as ms


@pytest.mark.parametrize("text", ["", "  ", "/invite user", "@buyer", "abc\n", "a"*65, "a|b", "a\tb"])
def test_invalid_query(text):
    assert not ms.valid_name(text)


def test_names():
    assert ms.valid_name("구울의 유지 Ring 32")
    assert ms.valid_name("a"*64)


@pytest.fixture
def job():
    live = MagicMock(connected=True, review_requested=False)
    live.order.stage = live.decisions.pending = None
    app = live.computer
    app.local_only = True
    app.in_combat = app.storage = app.passive_open = app.manual = False
    app.busy.return_value = app.stop.is_set.return_value = app.stop.wait.return_value = False
    task = ms.MarketSearch(live)
    task.flag.exists.return_value = False
    task.flag.is_file.return_value = True
    frame = np.zeros((576, 960, 3), dtype=np.uint8)
    app.capture.return_value = ({"gameHwnd": 7}, frame)
    def control(action):
        app.manual = action == "hold"
        return {"state": "held" if app.manual else "resuming"}
    app.control.side_effect = control
    with (patch.object(ms, "market") as market, patch.object(ms, "read") as read,
          patch("win_utils.focus_poe2_window")):
        read.return_value = dict(mode="MOVE", running=True, updatedAt=time.time())
        market.CONFIG.read_text.return_value = "open_market_panel=191"
        market.market_visible.return_value = False
        market.detect_ui_headers.return_value.visible_panels = set()
        market.bot.detect_any_ui_panel_open_bgr.return_value = False
        market.words.return_value = "반지"
        def worker(name, args):
            assert app.manual
            if name == "game_panel":
                assert args == {"panel": "market"}
                market.market_visible.return_value = True
            return {"ok": True}
        market.bot.call_worker.side_effect = worker
        market.guarded_click.side_effect = lambda ctx, shot, image, point, verify, stable: verify(image)
        yield task


def test_search_and_explicit_resume(job):
    assert job.request("반지") is None
    assert job.step() and job.held
    assert [c.args[0] for c in ms.market.bot.call_worker.call_args_list] == ["game_panel", "market_text"]
    assert [c.args[0] for c in ms.market.market_control.call_args_list] == ["type", "submit"]
    assert "검색을 요청" in job.status
    job.request(None)
    job.step()
    assert job.held
    ms.market.market_visible.return_value = False
    job.request(None)
    job.step()
    assert not job.held


@pytest.mark.parametrize("reason", ["combat", "busy", "zone", "binding"])
def test_block_before_input(job, reason):
    if reason == "combat":
        job.app.in_combat = True
    elif reason == "busy":
        job.app.busy.return_value = True
    elif reason == "zone":
        ms.market.trade_zone.return_value = False
    else:
        ms.market.CONFIG.read_text.return_value = "open_market_panel=191\nopen_market_panel=192"
    job.request("반지")
    job.step()
    job.app.control.assert_not_called()
    ms.market.bot.call_worker.assert_not_called()


def test_changed_window(job):
    ms.market.bot.game_window_matches.return_value = False
    job.request("반지")
    job.step()
    assert job.held
    ms.market.bot.call_worker.assert_not_called()


def test_wrong_ocr(job):
    ms.market.words.return_value = "다른 반지"
    job.request("반지")
    job.step()
    assert job.held and "확인하지 못했습니다" in job.status
    assert ms.market.guarded_click.call_count == 1
