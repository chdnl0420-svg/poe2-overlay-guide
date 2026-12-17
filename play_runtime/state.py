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
