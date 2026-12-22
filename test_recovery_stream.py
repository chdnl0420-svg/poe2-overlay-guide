import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from play_runtime import controller as c


class RecoveryStreamTests(unittest.TestCase):
    def setUp(self):
        self.session = s = object.__new__(c.Session)
        s.worker = Mock(pid=12)
        s.children = [Mock(pid=11), Mock(pid=13)]
        for process in [s.worker, *s.children]:
            process.poll.return_value = None
        s.stop_event = Mock()
        s.stop_event.is_set.return_value = False
        s.stop_event.wait.return_value = False
        s.cancelled = c.threading.Event()
        s.flags = [Mock()]
        s.flags[0].exists.return_value = False
        s.tools, s.stop = Mock(), Mock()
        self.stream = dict(pid=os.getpid(), running=True, goldTarget=42,
                           live=dict(guard=False, frames=17, sessions=3))
        self.bot = SimpleNamespace(STREAM_STATUS_FILE="stream", write_json_safe=Mock(),
                                   call_worker=Mock(return_value=dict(ok=True, pid=12)))
        for p in (patch.object(c, "bot", self.bot), patch.object(c, "read", return_value=self.stream),
                  patch.object(c.psutil, "pid_exists", return_value=True)):
            p.start()
            self.addCleanup(p.stop)

    def attempt(self):
        def recover(call, hwnd, processes, recap):
            for action in ("status", "screenshot", "mouse_curve", "click"):
                if not call(action).get("ok"):
                    return False
            return True
        with patch.object(c, "recover", recover):
            return self.session._recover_checkpoint(1, 2, *self.session.children, None, self.stream)

    def test_progress_and_interruptible_settle(self):
        self.assertTrue(self.attempt())
        writes = [args[1] for args, _ in self.bot.write_json_safe.call_args_list]
        self.assertEqual({w["live"]["phase"] for w in writes}, {"recover", "post_revive"})
        for w in writes:
            self.assertTrue(w["live"]["guard"])
            self.assertEqual((w["goldTarget"], w["live"]["frames"], w["live"]["sessions"]), (42, 17, 3))
        waits = [args[0] for args, _ in self.session.stop_event.wait.call_args_list]
        self.assertAlmostEqual(sum(waits), 1)
        self.assertLessEqual(max(waits), .5)
        self.session.tools.assert_called_once_with(True, False)

    def test_stop_during_delay(self):
        self.session.stop_event.wait.return_value = True
        self.assertIsNone(self.attempt())
        self.session.tools.assert_not_called()

    def test_worker_emergency(self):
        self.bot.call_worker.return_value = dict(ok=True, emergencyStopped=True)
        self.assertIsNone(self.attempt())
        self.session.stop.assert_called_once_with(reason="emergency_stop")
        self.bot.write_json_safe.assert_not_called()
        self.session.tools.assert_not_called()

    def test_exit_during_call(self):
        def exit_worker(*args):
            self.session.worker.poll.return_value = 1
            return dict(ok=True, pid=12)
        self.bot.call_worker.side_effect = exit_worker
        self.assertIsNone(self.attempt())
        self.bot.write_json_safe.assert_not_called()
        self.session.tools.assert_not_called()

    def test_stop_flag(self):
        self.session.flags[0].exists.return_value = True
        self.assertIsNone(self.attempt())
        self.bot.call_worker.assert_not_called()
        self.bot.write_json_safe.assert_not_called()
        self.session.tools.assert_not_called()

    def test_replaced_session(self):
        def replace(*args):
            self.session.stop_event = c.threading.Event()
            return dict(ok=True, pid=12)
        self.bot.call_worker.side_effect = replace
        self.assertIsNone(self.attempt())
        self.bot.write_json_safe.assert_not_called()
        self.session.tools.assert_not_called()

    def test_failed_capture_does_not_publish(self):
        self.bot.call_worker.side_effect = [dict(ok=True, pid=12), dict(ok=False)]
        self.assertFalse(self.attempt())
        self.bot.write_json_safe.assert_called_once()
        self.session.tools.assert_called_once_with(True, False)
