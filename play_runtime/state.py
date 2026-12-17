from datetime import datetime
from functools import lru_cache
import logging
from logging.handlers import RotatingFileHandler
import json
import os
from pathlib import Path

from data_loader import STATE_FILE

ROOT = STATE_FILE.parent / "play"
ASSETS = Path(__file__).resolve().parent


def read(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def api_key():
    key = read(STATE_FILE).get("dubbing_api_key") or os.environ.get("GEMINI_API_KEY")
    if not key:
        path = Path.home() / ".gemini" / "antigravity" / "computer-use" / "settings.json"
        key = read(path).get("geminiApiKey")
    return key.strip() if isinstance(key, str) else ""


def initialize(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / "screenshots").mkdir(exist_ok=True)
    for name in ("reflex_tuning.json", "poe2_play_lessons.txt"):
        if not (root / name).exists():
            (root / name).write_bytes((ASSETS / name).read_bytes())


@lru_cache(maxsize=4)
def _event_logger(path):
    logger = logging.Logger(str(path), logging.INFO)
    logger.addHandler(RotatingFileHandler(path, maxBytes=2*1024*1024, backupCount=3, encoding="utf-8", delay=True))
    return logger


def log_event(source, event, **data):
    entry = dict(time=datetime.now().astimezone().isoformat(timespec="milliseconds"),
                 pid=os.getpid(), event=event, **data)
    try:
        _event_logger(ROOT / (source + ".jsonl")).info(json.dumps(entry, ensure_ascii=False))
    except (OSError, TypeError, ValueError):
        return
