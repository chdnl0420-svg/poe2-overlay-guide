import numpy as np
import pytest

from play_runtime import poe2_local_reflex_bot as bot


def make_title(seed):
    rng = np.random.default_rng(seed)
    mask = np.zeros((11, 352), dtype=np.uint8)
    x = 48

    for word_length in (7, 3, 9, 5):
        for _ in range(word_length):
            width = int(rng.integers(5, 9))
            glyph = np.zeros((9, width), dtype=np.uint8)

            glyph[:, 0] = 255
            glyph[0, :] = 255
            glyph[4, :] = 255

            if rng.random() < 0.7:
                glyph[:5, -1] = 255
            if rng.random() < 0.5:
                glyph[4:, -1] = 255
            if rng.random() < 0.5:
                glyph[-1, :] = 255

            col = int(rng.integers(1, width - 1))
            glyph[2:8, col] = 255

            mask[1:10, x:x + width] = glyph
            x += width + 2

        x += 6

    return mask


@pytest.fixture
def volley():
    obj = bot.IceVolley.__new__(bot.IceVolley)
    obj.active = True
    obj.boss_lock = True
    obj.rmb_state = "HELD"
    obj.worker_confirmed = True
    obj.locked = True
    obj.state = "COMBAT"
    obj.death_state = "ALIVE"
    obj.dying = False
    obj.last_boss_bar = 100.0
    obj.last_box = {"bossTitle": make_title(42)}
    return obj


def boss_bar(volley, hp):
    return ("boss", hp, volley.last_box["bossTitle"].copy())


def test_boss_holds_for_60_seconds_until_death(volley):
    for tick in range(600):
        now = 100.0 + tick / 10
        hp = 100.0 * (600 - tick) / 600
        bar = boss_bar(volley, hp)

        assert volley.sustain_boss(bar, now) is True
        assert volley.locked is True
        assert volley.last_boss_bar == now

    assert volley.sustain_boss(boss_bar(volley, 0.0), 160.0) is False
    assert volley.locked is False


def test_boss_identity_switch_releases_immediately(volley):
    assert volley.sustain_boss(boss_bar(volley, 95), 100.1) is True

    other = ("boss", 90.0, make_title(9876))
    assert not bot.same_title(other, volley.last_box["bossTitle"])
    assert volley.sustain_boss(other, 100.2) is False
    assert volley.locked is False
    assert volley.last_boss_bar == 100.1


def test_boss_dropout_from_start(volley):
    assert volley.sustain_boss(None, 100.0) is True
    assert volley.sustain_boss(None, 100.2) is True
    assert volley.sustain_boss(None, 100.35) is True
    assert volley.last_boss_bar == 100.0
    assert volley.sustain_boss(None, 100.351) is False
    assert volley.locked is False


def test_boss_dropout_recovery_refreshes_timestamp(volley):
    assert volley.sustain_boss(None, 100.3) is True
    assert volley.sustain_boss(boss_bar(volley, 75), 100.32) is True
    assert volley.last_boss_bar == 100.32
    assert volley.sustain_boss(None, 100.6) is True
    assert volley.sustain_boss(None, 100.68) is False
    assert volley.locked is False


@pytest.mark.parametrize("missing", [False, True])
def test_worker_loss_releases_immediately(volley, missing):
    assert volley.sustain_boss(boss_bar(volley, 80), 100.1) is True

    volley.worker_confirmed = False
    bar = None if missing else boss_bar(volley, 79)

    assert volley.sustain_boss(bar, 100.11) is False
    assert volley.locked is False


@pytest.mark.parametrize(
    ("attribute", "value"),
    [
        ("active", False),
        ("boss_lock", False),
        ("rmb_state", "RELEASED"),
        ("rmb_state", "PENDING"),
        ("state", "DEAD_CONFIRMED"),
        ("death_state", "DEAD_CONFIRMED"),
        ("dying", True),
    ],
)
@pytest.mark.parametrize("missing", [False, True])
def test_invalid_state_releases(volley, attribute, value, missing):
    setattr(volley, attribute, value)
    bar = None if missing else boss_bar(volley, 50)

    assert volley.sustain_boss(bar, 100.1) is False
    assert volley.locked is False


@pytest.mark.parametrize(
    "hp",
    [0, 0.0, -1, np.float32(0), np.nan, np.inf, None],
)
def test_invalid_hp_bypasses_dropout_grace(volley, hp):
    assert volley.sustain_boss(boss_bar(volley, hp), 100.01) is False
    assert volley.locked is False
    assert volley.last_boss_bar == 100.0


@pytest.mark.parametrize("kind", ["rare", "unique", "normal", ""])
def test_changed_bar_releases_immediately(volley, kind):
    bar = (kind, 85.0, volley.last_box["bossTitle"].copy())

    assert volley.sustain_boss(bar, 100.01) is False
    assert volley.locked is False


@pytest.mark.parametrize(
    "title",
    [
        None,
        [],
        np.zeros((10, 352), dtype=np.uint8),
        np.zeros((11, 351), dtype=np.uint8),
        np.zeros((11, 352, 3), dtype=np.uint8),
    ],
)
def test_invalid_stored_title_releases(volley, title):
    bar = boss_bar(volley, 50)
    volley.last_box["bossTitle"] = title

    assert volley.sustain_boss(bar, 100.1) is False
    assert volley.locked is False
    assert volley.sustain_boss(None, 100.2) is False


def test_no_track_id_or_outline_required(volley):
    assert set(volley.last_box) == {"bossTitle"}

    for tick in range(100):
        bar = boss_bar(volley, 90 - tick * 0.5)
        assert volley.sustain_boss(bar, 100.0 + tick * 0.1) is True
        assert volley.locked is True


def test_boss_click_move_keeps_lock_without_cursor_or_damage(volley,monkeypatch):
    bar=boss_bar(volley,93)
    monkeypatch.setattr(bot,"special_bar",lambda frame:bar)
    monkeypatch.setattr(bot,"red_outline",lambda *a:pytest.fail("cursor check during active lock"))
    for tick in range(200):
        volley.aim=(100+tick,400)
        assert volley.update(None,None,100+tick*.1)
        assert volley.locked
    bar=boss_bar(volley,0)
    assert not volley.update(None,None,121)
