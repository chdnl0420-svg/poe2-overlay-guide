import ast
import ctypes.wintypes as wt
import inspect
import queue
import textwrap
import time
from types import SimpleNamespace
from unittest.mock import Mock

from play_runtime import controller as c
from play_runtime.controller import FocusRecovery


UNSAFE_APIS = (
    "AttachThreadInput",
    "GetWindowThreadProcessId",
    "AllowSetForegroundWindow",
    "BringWindowToTop",
    "keybd_event",
    "SendInput",
    "ShowWindow",
    "SetWindowPos",
    "SwitchToThisWindow",
    "SetActiveWindow",
    "SetFocus",
    "SendMessageW",
    "SendMessageTimeoutW",
)


def _assert_no_unsafe_calls(user):
    for api in UNSAFE_APIS:
        getattr(user, api).assert_not_called()


def _make_user(*, fg=12, hung=False, iconic=False, set_fg_ok=True, switch_fg_on_set=True, show_async_ok=True):
    user = Mock()
    state = {"fg": fg, "iconic": iconic}
    user.IsHungAppWindow.return_value = hung
    user.GetForegroundWindow.side_effect = lambda: state["fg"]
    user.IsIconic.side_effect = lambda w: state["iconic"]

    def show_async(w, cmd):
        if show_async_ok:
            state["iconic"] = False
        return show_async_ok

    def set_fg(w):
        if set_fg_ok and switch_fg_on_set:
            state["fg"] = getattr(w, "value", w)
        return set_fg_ok

    user.ShowWindowAsync.side_effect = show_async
    user.SetForegroundWindow.side_effect = set_fg
    return user, state


def test_already_foreground_returns_true_without_extra_calls():
    user, _ = _make_user(fg=99, hung=False, iconic=False)
    assert FocusRecovery.restore(user, 7, 99) is True
    user.IsHungAppWindow.assert_called_once_with(99)
    user.GetForegroundWindow.assert_called_once_with()
    user.IsIconic.assert_not_called()
    user.ShowWindowAsync.assert_not_called()
    user.SetForegroundWindow.assert_not_called()
    _assert_no_unsafe_calls(user)


def test_hung_target_rejected_nonblocking_whether_background_or_foreground():
    for fg in (12, 99):
        for hung_value in (True, 1, wt.BOOL(1)):
            user, _ = _make_user(fg=fg, hung=hung_value, iconic=True)
            assert FocusRecovery.restore(user, 7, 99) is False
            user.IsHungAppWindow.assert_called_once_with(99)
            user.GetForegroundWindow.assert_not_called()
            user.IsIconic.assert_not_called()
            user.ShowWindowAsync.assert_not_called()
            user.SetForegroundWindow.assert_not_called()
            _assert_no_unsafe_calls(user)


def test_is_hung_exception_fails_closed():
    user, _ = _make_user(fg=12, hung=False)
    user.IsHungAppWindow.side_effect = OSError("hung check failed")
    assert FocusRecovery.restore(user, 7, 99) is False
    user.GetForegroundWindow.assert_not_called()
    user.IsIconic.assert_not_called()
    user.ShowWindowAsync.assert_not_called()
    user.SetForegroundWindow.assert_not_called()
    _assert_no_unsafe_calls(user)


def test_missing_is_hung_app_window_proceeds_safely():
    state = {"fg": 12}
    calls = []

    def set_fg(w):
        calls.append(("SetForegroundWindow", w))
        state["fg"] = getattr(w, "value", w)
        return True

    user = SimpleNamespace(
        GetForegroundWindow=lambda: state["fg"],
        IsIconic=lambda w: False,
        ShowWindowAsync=lambda w, cmd: calls.append(("ShowWindowAsync", w, cmd)),
        SetForegroundWindow=set_fg,
    )
    assert FocusRecovery.restore(user, 7, 99) is True
    assert calls == [("SetForegroundWindow", 99)]

    calls.clear()
    assert FocusRecovery.restore(user, 7, 99) is True
    assert calls == []


def test_minimized_target_uses_show_window_async_only_and_single_foreground_request():
    user, _ = _make_user(fg=12, hung=False, iconic=True, set_fg_ok=True, switch_fg_on_set=True)
    assert FocusRecovery.restore(user, 7, 99) is True
    user.IsHungAppWindow.assert_called_once_with(99)
    user.IsIconic.assert_called_once_with(99)
    user.ShowWindowAsync.assert_called_once_with(99, 9)
    user.SetForegroundWindow.assert_called_once_with(99)
    _assert_no_unsafe_calls(user)


def test_minimized_show_window_async_failure_fails_closed():
    user, _ = _make_user(fg=12, hung=False, iconic=True, show_async_ok=False)
    assert FocusRecovery.restore(user, 7, 99) is False
    user.ShowWindowAsync.assert_called_once_with(99, 9)
    user.SetForegroundWindow.assert_not_called()
    _assert_no_unsafe_calls(user)


def test_non_minimized_target_skips_show_window_async():
    user, _ = _make_user(fg=12, hung=False, iconic=False, set_fg_ok=True, switch_fg_on_set=True)
    assert FocusRecovery.restore(user, 7, 99) is True
    user.IsIconic.assert_called_once_with(99)
    user.ShowWindowAsync.assert_not_called()
    user.SetForegroundWindow.assert_called_once_with(99)
    _assert_no_unsafe_calls(user)


def test_os_refused_foreground_fails_closed_without_retries_or_unsafe_fallbacks():
    user, _ = _make_user(fg=12, hung=False, iconic=False, set_fg_ok=False, switch_fg_on_set=False)
    assert FocusRecovery.restore(user, 7, 99) is False
    user.SetForegroundWindow.assert_called_once_with(99)
    user.ShowWindowAsync.assert_not_called()
    _assert_no_unsafe_calls(user)


def test_unverified_immediate_foreground_fails_closed():
    user, _ = _make_user(fg=12, hung=False, iconic=False, set_fg_ok=True, switch_fg_on_set=False)
    assert FocusRecovery.restore(user, 7, 99) is False
    user.SetForegroundWindow.assert_called_once_with(99)
    assert user.GetForegroundWindow.call_count == 2
    _assert_no_unsafe_calls(user)


def test_invalid_window_or_user_fails_closed_without_calls():
    assert FocusRecovery.restore(None, 7, 99) is False
    for invalid in (0, None, wt.HWND(0)):
        user, _ = _make_user(fg=12)
        assert FocusRecovery.restore(user, 7, invalid) is False
        user.IsHungAppWindow.assert_not_called()
        user.GetForegroundWindow.assert_not_called()
        user.IsIconic.assert_not_called()
        user.ShowWindowAsync.assert_not_called()
        user.SetForegroundWindow.assert_not_called()
        _assert_no_unsafe_calls(user)


def test_hwnd_wrapper_and_raw_int_interop():
    user, _ = _make_user(fg=99, hung=0, iconic=0)
    assert FocusRecovery.restore(user, 7, wt.HWND(99)) is True
    user.SetForegroundWindow.assert_not_called()

    user2, state2 = _make_user(fg=wt.HWND(12), hung=0, iconic=0)
    user2.SetForegroundWindow.side_effect = lambda w: (state2.__setitem__("fg", wt.HWND(99)), True)[1]
    assert FocusRecovery.restore(user2, 7, 99) is True
    user2.SetForegroundWindow.assert_called_once_with(99)
    _assert_no_unsafe_calls(user2)


def test_win32_exceptions_fail_closed_without_unsafe_calls():
    for method in ("GetForegroundWindow", "IsIconic", "SetForegroundWindow"):
        user, _ = _make_user(fg=12, hung=False, iconic=False)
        getattr(user, method).side_effect = OSError("win32 error")
        assert FocusRecovery.restore(user, 7, 99) is False
        _assert_no_unsafe_calls(user)


def test_restore_source_contains_no_unsafe_win32_apis():
    source = textwrap.dedent(inspect.getsource(FocusRecovery.restore))
    tree = ast.parse(source)
    accessed = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    constants = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    for api in UNSAFE_APIS:
        assert api not in accessed
        assert api not in constants


def test_session_waits_after_refused_activation_without_repeated_focus_stealing(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "log_event", Mock())
    monkeypatch.setattr(c, "ROOT", tmp_path)
    monkeypatch.setattr(c, "game_target", lambda: (7, 3))
    monkeypatch.setattr(c.psutil, "pid_exists", lambda pid: True)
    monkeypatch.setattr(c.bot, "write_json_safe", lambda *a: True)
    monkeypatch.setattr(c.bot, "load_tuning", lambda: c.bot.DEFAULT_TUNING)
    monkeypatch.setattr(c.bot, "call_worker", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(c.bot, "foreground_game_hwnd", lambda: 0)
    ticks = iter([1.0, 1.2, 1.5, 3.1])
    clock = [0.0]

    def next_wait(_timeout):
        try:
            clock[0] = next(ticks)
            return False
        except StopIteration:
            return True

    monkeypatch.setattr(c.time, "monotonic", lambda: clock[0])

    sess = c.Session(queue.Queue(), resuming=False)
    sess.flags = [tmp_path / "stop"]
    sess.worker = Mock(poll=lambda: None)
    sess.spawn = Mock(side_effect=[Mock(pid=1, poll=lambda: None), Mock(pid=2, poll=lambda: None)])
    sess.tools = Mock()
    sess.stop_event.wait = Mock(side_effect=next_wait)
    monkeypatch.setattr(
        c,
        "read",
        lambda path: (
            dict(pid=2, running=True, updatedAt=time.time(), currentZone="습지", mode="MOVE")
            if path == c.bot.STATUS_FILE
            else dict(pid=1, running=True, captureExcluded=True, ts=time.time())
        ),
    )

    attempts = []

    def refused_activate(hwnd, pid):
        attempts.append((hwnd, pid))
        return False

    monkeypatch.setattr(sess, "_activate_game_window", refused_activate)
    assert sess.cycle(7, 3) is False
    assert attempts == [(7, 3), (7, 3)]
