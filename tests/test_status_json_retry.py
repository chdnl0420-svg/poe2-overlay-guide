import errno
import json
import logging
import os
from pathlib import Path

import pytest

from play_runtime import poe2_local_reflex_bot as bot


def _make_replace_error(kind: str) -> OSError:
    if kind == "permission":
        err = PermissionError(errno.EACCES, "access denied")
        err.winerror = 5
        return err
    if kind == "winerror_32":
        return OSError(errno.EACCES, "sharing violation", None, 32)
    if kind == "winerror_33":
        return OSError(errno.EACCES, "lock violation", None, 33)
    if kind == "oserror_winerror_32":
        err = OSError(errno.EBUSY, "sharing lock")
        err.winerror = 32
        return err
    if kind == "oserror_winerror_33":
        err = OSError(errno.EBUSY, "range lock")
        err.winerror = 33
        return err
    raise ValueError(kind)


def test_preexisting_normal_writes_and_status_updated_at(tmp_path, monkeypatch, caplog):
    status_file = tmp_path / "reflex_bot_status.json"
    stream_file = tmp_path / "continuous_stream_status.json"
    debug_file = tmp_path / "reflex_debug_boxes.json"
    other_file = tmp_path / "other.json"
    monkeypatch.setattr(bot, "STATUS_FILE", status_file)
    monkeypatch.setattr(bot, "STREAM_STATUS_FILE", stream_file)
    monkeypatch.setattr(bot, "DEBUG_BOXES_FILE", debug_file)
    monkeypatch.setattr(bot.time, "time", lambda: 1234.5)

    payload = {"running": True}
    with caplog.at_level(logging.WARNING, logger=bot.__name__):
        assert bot.write_json_safe(status_file, payload) is True
        assert bot.write_json_safe(stream_file, {"running": True}) is True
        assert bot.write_json_safe(debug_file, {"boxes": []}) is True
        assert bot.write_json_safe(other_file, {"k": "v"}) is True

    assert payload == {"running": True}
    assert json.loads(status_file.read_text(encoding="utf-8")) == {"running": True, "updatedAt": 1234.5}
    assert json.loads(stream_file.read_text(encoding="utf-8")) == {"running": True}
    assert json.loads(debug_file.read_text(encoding="utf-8")) == {"boxes": []}
    assert json.loads(other_file.read_text(encoding="utf-8")) == {"k": "v"}
    assert not list(tmp_path.glob("*.tmp"))
    assert caplog.records == []


@pytest.mark.parametrize("persistent", [False, True])
def test_preexisting_debug_boxes_retries_once_on_permission_error(tmp_path, monkeypatch, persistent):
    dest = tmp_path / "reflex_debug_boxes.json"
    dest.write_text(json.dumps({"old": True}), encoding="utf-8")
    monkeypatch.setattr(bot, "DEBUG_BOXES_FILE", dest)
    real_replace = os.replace
    calls = []
    sleeps = []

    def flaky_replace(src, dst):
        calls.append(dst)
        if persistent or len(calls) == 1:
            raise PermissionError(errno.EACCES, "busy")
        real_replace(src, dst)

    monkeypatch.setattr(bot.os, "replace", flaky_replace)
    monkeypatch.setattr(bot.time, "sleep", sleeps.append)

    result = bot.write_json_safe(dest, {"iceLocked": True})

    assert result is (not persistent)
    assert calls == [dest, dest]
    assert sleeps == [0.003]
    assert not dest.with_suffix(f".{os.getpid()}.tmp").exists()
    expected = {"old": True} if persistent else {"iceLocked": True}
    assert json.loads(dest.read_text(encoding="utf-8")) == expected


@pytest.mark.parametrize("kind", ["permission", "winerror_32", "oserror_winerror_33"])
def test_preexisting_other_files_do_not_retry_or_sleep(tmp_path, monkeypatch, kind):
    dest = tmp_path / "reflex_tools_state.json"
    dest.write_text(json.dumps({"keep": 1}), encoding="utf-8")
    calls = []
    sleeps = []

    def fail_replace(src, dst):
        calls.append(dst)
        raise _make_replace_error(kind)

    monkeypatch.setattr(bot.os, "replace", fail_replace)
    monkeypatch.setattr(bot.time, "sleep", sleeps.append)

    assert bot.write_json_safe(dest, {"keep": 2}) is False
    assert calls == [dest]
    assert sleeps == []
    assert not dest.with_suffix(f".{os.getpid()}.tmp").exists()
    assert json.loads(dest.read_text(encoding="utf-8")) == {"keep": 1}


@pytest.mark.parametrize("attr", ["STREAM_STATUS_FILE", "STATUS_FILE"])
@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: FileNotFoundError(errno.ENOENT, "missing"),
        lambda: OSError(errno.ENOSPC, "disk full"),
    ],
)
def test_preexisting_non_retryable_replace_error_no_delay(tmp_path, monkeypatch, attr, exc_factory):
    dest = tmp_path / f"{attr.lower()}.json"
    dest.write_text(json.dumps({"prev": "ok"}), encoding="utf-8")
    monkeypatch.setattr(bot, attr, dest)
    calls = []
    sleeps = []

    def fail_replace(src, dst):
        calls.append(dst)
        raise exc_factory()

    monkeypatch.setattr(bot.os, "replace", fail_replace)
    monkeypatch.setattr(bot.time, "sleep", sleeps.append)

    assert bot.write_json_safe(dest, {"prev": "new"}) is False
    assert calls == [dest]
    assert sleeps == []
    assert not dest.with_suffix(f".{os.getpid()}.tmp").exists()
    assert json.loads(dest.read_text(encoding="utf-8")) == {"prev": "ok"}


@pytest.mark.parametrize("attr", ["STREAM_STATUS_FILE", "STATUS_FILE"])
def test_preexisting_write_failure_not_retried_no_delay(tmp_path, monkeypatch, attr):
    dest = tmp_path / f"{attr.lower()}.json"
    dest.write_text(json.dumps({"prev": "ok"}), encoding="utf-8")
    monkeypatch.setattr(bot, attr, dest)
    replace_calls = []
    sleeps = []
    real_write_text = Path.write_text

    def fail_tmp_write(self, *args, **kwargs):
        if self.suffix == ".tmp":
            raise _make_replace_error("winerror_32")
        return real_write_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_tmp_write)
    monkeypatch.setattr(bot.os, "replace", lambda src, dst: replace_calls.append(dst))
    monkeypatch.setattr(bot.time, "sleep", sleeps.append)

    assert bot.write_json_safe(dest, {"prev": "new"}) is False
    assert replace_calls == []
    assert sleeps == []
    assert json.loads(dest.read_text(encoding="utf-8")) == {"prev": "ok"}


@pytest.mark.parametrize("attr", ["STREAM_STATUS_FILE", "STATUS_FILE"])
@pytest.mark.parametrize("fail_count", [1, 2])
@pytest.mark.parametrize(
    "kind",
    ["permission", "winerror_32", "winerror_33", "oserror_winerror_32", "oserror_winerror_33"],
)
def test_status_and_stream_retry_transient_replace_lock(
    tmp_path, monkeypatch, caplog, attr, fail_count, kind
):
    dest = tmp_path / f"{attr.lower()}.json"
    dest.write_text(json.dumps({"frameId": 1}), encoding="utf-8")
    monkeypatch.setattr(bot, attr, dest)
    real_replace = os.replace
    calls = []
    sleeps = []

    def flaky_replace(src, dst):
        calls.append(dst)
        if len(calls) <= fail_count:
            raise _make_replace_error(kind)
        real_replace(src, dst)

    monkeypatch.setattr(bot.os, "replace", flaky_replace)
    monkeypatch.setattr(bot.time, "sleep", sleeps.append)

    with caplog.at_level(logging.WARNING, logger=bot.__name__):
        ok = bot.write_json_safe(dest, {"frameId": 2})

    assert ok is True
    assert len(calls) == fail_count + 1
    assert sleeps == [0.003] * fail_count
    assert not dest.with_suffix(f".{os.getpid()}.tmp").exists()
    written = json.loads(dest.read_text(encoding="utf-8"))
    assert written["frameId"] == 2
    if attr == "STATUS_FILE":
        assert "updatedAt" in written
    assert caplog.records == []


@pytest.mark.parametrize("attr", ["STREAM_STATUS_FILE", "STATUS_FILE"])
@pytest.mark.parametrize(
    ("kind", "expected_winerror"),
    [
        ("permission", "5"),
        ("winerror_32", "32"),
        ("winerror_33", "33"),
        ("oserror_winerror_32", "32"),
        ("oserror_winerror_33", "33"),
    ],
)
def test_status_and_stream_permanent_replace_failure_cleans_preserves_and_logs(
    tmp_path, monkeypatch, caplog, attr, kind, expected_winerror
):
    secret_dir = tmp_path / "secret_parent_dir_xyz"
    secret_dir.mkdir()
    dest = secret_dir / f"{attr.lower()}.json"
    dest.write_text(json.dumps({"old": 1}), encoding="utf-8")
    monkeypatch.setattr(bot, attr, dest)
    calls = []
    sleeps = []

    def always_fail(src, dst):
        calls.append(dst)
        raise _make_replace_error(kind)

    monkeypatch.setattr(bot.os, "replace", always_fail)
    monkeypatch.setattr(bot.time, "sleep", sleeps.append)

    secret_payload = {"token": "SUPER_SECRET_TOKEN_98765", "mode": "vision"}
    with caplog.at_level(logging.WARNING, logger=bot.__name__):
        ok = bot.write_json_safe(dest, secret_payload)

    assert ok is False
    assert calls == [dest, dest, dest]
    assert sleeps == [0.003, 0.003]
    assert not dest.with_suffix(f".{os.getpid()}.tmp").exists()
    assert json.loads(dest.read_text(encoding="utf-8")) == {"old": 1}

    assert len(caplog.records) == 1
    rec = caplog.records[0]
    msg = rec.getMessage()
    assert rec.levelno == logging.WARNING
    assert dest.name in msg
    assert "replace" in msg
    assert f"winerror={expected_winerror}" in msg
    assert "errno=" in msg
    assert "attempts=3" in msg
    assert "SUPER_SECRET_TOKEN_98765" not in msg
    assert "secret_parent_dir_xyz" not in msg
    assert "token" not in msg


def test_final_warning_on_write_and_non_retryable_replace_without_secrets(
    tmp_path, monkeypatch, caplog
):
    secret_dir = tmp_path / "hidden_dir_abc"
    secret_dir.mkdir()
    dest = secret_dir / "continuous_stream_status.json"
    dest.write_text(json.dumps({"old": True}), encoding="utf-8")
    monkeypatch.setattr(bot, "STREAM_STATUS_FILE", dest)
    sleeps = []
    monkeypatch.setattr(bot.time, "sleep", sleeps.append)
    real_write_text = Path.write_text

    def fail_tmp_write(self, *args, **kwargs):
        if self.suffix == ".tmp":
            err = OSError(errno.ENOSPC, "no space")
            err.winerror = 112
            raise err
        return real_write_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_tmp_write)
    with caplog.at_level(logging.WARNING, logger=bot.__name__):
        assert bot.write_json_safe(dest, {"apiKey": "SECRET_KEY_1"}) is False

    assert sleeps == []
    assert len(caplog.records) == 1
    write_msg = caplog.records[0].getMessage()
    assert dest.name in write_msg
    assert "write" in write_msg
    assert "winerror=112" in write_msg
    assert f"errno={errno.ENOSPC}" in write_msg
    assert "attempts=1" in write_msg
    assert "SECRET_KEY_1" not in write_msg
    assert "hidden_dir_abc" not in write_msg

    caplog.clear()
    monkeypatch.setattr(Path, "write_text", real_write_text)

    def fail_replace_non_retryable(src, dst):
        err = OSError(errno.EIO, "io error")
        err.winerror = 21
        raise err

    monkeypatch.setattr(bot.os, "replace", fail_replace_non_retryable)
    with caplog.at_level(logging.WARNING, logger=bot.__name__):
        assert bot.write_json_safe(dest, {"apiKey": "SECRET_KEY_2"}) is False

    assert sleeps == []
    assert len(caplog.records) == 1
    replace_msg = caplog.records[0].getMessage()
    assert dest.name in replace_msg
    assert "replace" in replace_msg
    assert "winerror=21" in replace_msg
    assert f"errno={errno.EIO}" in replace_msg
    assert "attempts=1" in replace_msg
    assert "SECRET_KEY_2" not in replace_msg
    assert "hidden_dir_abc" not in replace_msg


def test_safe_temp_cleanup_and_best_effort_logger_errors_return_false(tmp_path, monkeypatch):
    dest = tmp_path / "reflex_bot_status.json"
    dest.write_text(json.dumps({"safe": True}), encoding="utf-8")
    monkeypatch.setattr(bot, "STATUS_FILE", dest)
    monkeypatch.setattr(bot.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        bot.os,
        "replace",
        lambda src, dst: (_ for _ in ()).throw(_make_replace_error("winerror_32")),
    )
    real_unlink = Path.unlink

    def fail_unlink(self, *args, **kwargs):
        if self.suffix == ".tmp":
            raise PermissionError(errno.EACCES, "locked tmp")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_unlink)
    monkeypatch.setattr(
        logging.Logger,
        "warning",
        lambda self, *args, **kwargs: (_ for _ in ()).throw(RuntimeError("logger broken")),
    )

    assert bot.write_json_safe(dest, {"safe": False}) is False
    assert json.loads(dest.read_text(encoding="utf-8")) == {"safe": True}
