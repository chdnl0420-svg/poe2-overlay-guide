from threading import Event
from unittest.mock import Mock

from play_runtime.vision_session import FocusRetry


def test_key_gate_diagnoses_without_storing_pressed_text(monkeypatch):
    import pytest
    from play_runtime import vision_session as session
    for key,group in ((87,"movement"),(65,"movement"),(67,"other"),(17,"modifier"),(0x72,"function")):
        monkeypatch.setattr(session.demo,"_down",lambda k:k==key)
        with pytest.raises(session._Stop) as exc:
            session._require_idle_keyboard()
        assert exc.value.code=="hands_off"
        assert exc.value.detail=="keyboard_"+group
    monkeypatch.setattr(session.demo,"_down",lambda k:False)
    session._require_idle_keyboard()


def test_idle_guide_may_hand_focus_to_game_without_permitting_input(monkeypatch):
    from play_runtime import vision_session as session
    monkeypatch.setattr(session,"_desktop_idle_seconds",lambda:18.)
    monkeypatch.setattr(session,"_guide_foreground",lambda:True)
    assert session._can_return_focus()
    monkeypatch.setattr(session,"_guide_foreground",lambda:False)
    assert not session._can_return_focus()
    monkeypatch.setattr(session,"_guide_foreground",lambda:True)
    monkeypatch.setattr(session,"_desktop_idle_seconds",lambda:.4)
    assert not session._can_return_focus()


def test_only_acknowledged_directions_from_the_interrupted_game_can_be_released(tmp_path):
    import json
    from play_runtime.vision_session import _interrupted_movement
    log=tmp_path/"decisions.jsonl"
    p=dict(event="decision",action="move_up+move_right+mouse_right",source="score_policy",
           ack=True,screen="field",instance="MapA:3",session="run",captured=172.,t=500.)
    gap=dict(p,event="frame_gap",ack=False,t=500.7,reason="focus_lost")
    keys={87:"move_up",68:"move_right",65:"move_left"}
    def write(*rows):
        log.write_text("".join(json.dumps(r)+"\n" for r in rows))
    write(p,gap)
    assert _interrupted_movement(log,"MapA:3",keys,100)=={87,68}
    assert not _interrupted_movement(log,"MapA:4",keys,100)
    assert not _interrupted_movement(log,"MapA:3",keys,510)
    for rows in [(dict(p,ack=False),gap),(p,dict(gap,reason="user_input")),
                 (p,dict(gap,session="other")),(p,dict(gap,t=505.)),(p,gap,dict(p,event="result"))]:
        write(*rows)
        assert not _interrupted_movement(log,"MapA:3",keys,100)


def test_recovery_refuses_any_unrelated_or_recent_input(monkeypatch):
    from types import SimpleNamespace
    import pytest
    from play_runtime import vision_session as session
    monkeypatch.setattr(session,"_desktop_idle_seconds",lambda:10.)
    monkeypatch.setattr(session,"_interrupted_movement",lambda *args:{87,68})
    down={87,68}
    monkeypatch.setattr(session.demo,"_down",lambda vk:vk in down)
    run=SimpleNamespace(log_path=None)
    assert session._movement_cleanup(run,"MapA",{},12.)==(68,87)
    down.add(65)
    with pytest.raises(session._Stop):
        session._movement_cleanup(run,"MapA",{},12.)
    down.remove(65)
    monkeypatch.setattr(session,"_desktop_idle_seconds",lambda:.01)
    with pytest.raises(session._Stop):
        session._movement_cleanup(run,"MapA",{},12.)
    down.clear()
    assert session._movement_cleanup(run,"MapA",{},12.)==()


def test_explicit_play_recovers_immediately_without_an_idle_delay_and_respects_esc():
    attempt=Mock()
    retry=FocusRetry()
    cancel=Event()
    foreground=Mock(side_effect=[False,True])
    assert retry.recover(20.,.1,cancel,attempt,foreground,immediate=True)
    attempt.assert_called_once()
    cancel.set()
    assert not retry.recover(21.,30.,cancel,attempt,foreground,immediate=True)
    attempt.assert_called_once()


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
