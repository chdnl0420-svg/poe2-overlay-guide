from threading import Event
from unittest.mock import Mock

from play_runtime.vision_session import FocusRetry


def test_current_user_input_and_stop_block_reactivation():
    retry = FocusRetry()
    attempt = Mock()
    check = Mock(return_value=False)
    cancel = Event()
    for i in range(12):
        assert not retry.recover(i, .3, cancel, attempt, check)
    cancel.set()
    assert not retry.recover(15., 30., cancel, attempt, check)
    attempt.assert_not_called()


def test_focus_retries_after_refusal_uses_actual_window_not_return_flag():
    retry = FocusRetry()
    attempt = Mock(return_value=True)
    check = Mock(return_value=False)
    cancel = Event()
    assert not retry.recover(1., 4., cancel, attempt, check)
    assert attempt.call_count == 1
    assert not retry.recover(1.1, 4.1, cancel, attempt, check)
    assert attempt.call_count == 1
    check.side_effect = [False, True]
    attempt.return_value = False
    assert retry.recover(5., 8., cancel, attempt, check)
    assert attempt.call_count == 2
    assert retry.attempts == 0


def test_switch_to_game_after_failed_attempt_resumes_without_extra_activation():
    retry = FocusRetry()
    attempt = Mock(return_value=False)
    check = Mock(return_value=False)
    cancel = Event()
    assert not retry.recover(1., 4., cancel, attempt, check)
    check.return_value = True
    assert retry.recover(1.3, .2, cancel, attempt, check)
    assert attempt.call_count == 1
    assert retry.attempts == 0
