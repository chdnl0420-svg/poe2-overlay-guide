"""Persistent free-text AI play goal storage (%LOCALAPPDATA%/Poe2Guide/ai_play_goal.json)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any, Dict, Optional

GOAL_FILENAME = "ai_play_goal.json"
DEFAULT_AI_PLAY_GOAL = (
    "아틀라스 지도 매핑 및 사냥 "
    "(은신처나 마을에서는 지도장치를 열고 보관함이나 인벤토리의 지도를 넣어 맵을 열어 진행)"
)


def default_base_dir() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", "")) / "Poe2Guide"


def goal_path(base_dir: Optional[Path] = None) -> Path:
    root = Path(base_dir) if base_dir is not None else default_base_dir()
    return root / GOAL_FILENAME


def load_play_goal_record(base_dir: Optional[Path] = None) -> Dict[str, Any]:
    path = goal_path(base_dir)
    if not path.is_file():
        return {"goal": "", "updated_at": None}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {
                "goal": str(data.get("goal") or "").strip(),
                "updated_at": data.get("updated_at"),
            }
    except Exception:
        pass
    return {"goal": "", "updated_at": None}


def load_play_goal(base_dir: Optional[Path] = None) -> str:
    return str(load_play_goal_record(base_dir).get("goal") or "")


def save_play_goal(goal: str, base_dir: Optional[Path] = None) -> Dict[str, Any]:
    path = goal_path(base_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "goal": str(goal or "").strip(),
        "updated_at": time.time(),
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return record
