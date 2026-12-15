"""POE2 1.0 전체 패시브 스킬트리 데이터(4,481+ 노드 · 곡선 아크 · 스프라이트 UV) 로더."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

_FULL_TREE_CACHE: Optional[Dict[str, Any]] = None

FRAME_KEYS_BY_KIND: Dict[str, Dict[str, str]] = {
    "normal": {
        "unalloc": "PSSkillFrame",
        "path": "PSSkillFrameHighlighted",
        "alloc": "PSSkillFrameActive",
    },
    "small": {
        "unalloc": "PSSkillFrame",
        "path": "PSSkillFrameHighlighted",
        "alloc": "PSSkillFrameActive",
    },
    "notable": {
        "unalloc": "NotableFrameUnallocated",
        "path": "NotableFrameCanAllocate",
        "alloc": "NotableFrameAllocated",
    },
    "keystone": {
        "unalloc": "KeystoneFrameUnallocated",
        "path": "KeystoneFrameCanAllocate",
        "alloc": "KeystoneFrameAllocated",
    },
    "socket": {
        "unalloc": "JewelFrameUnallocated",
        "path": "JewelFrameCanAllocate",
        "alloc": "JewelFrameAllocated",
    },
    "jewel": {
        "unalloc": "JewelFrameUnallocated",
        "path": "JewelFrameCanAllocate",
        "alloc": "JewelFrameAllocated",
    },
}


def _candidate_data_dirs() -> List[Path]:
    dirs = [
        Path(__file__).resolve().parent / "data",
        Path(sys.executable).resolve().parent / "data",
    ]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        dirs.append(Path(meipass) / "data")
    return dirs


def resolve_tree_asset_path(filename: str) -> Path:
    """`data/poe2_tree/<filename>` 에셋 경로를 개발/PyInstaller 배포 환경 모두에서 안전하게 찾습니다."""
    for d in _candidate_data_dirs():
        p = d / "poe2_tree" / filename
        if p.is_file():
            return p
    return _candidate_data_dirs()[0] / "poe2_tree" / filename


def resolve_full_tree_json_path() -> Path:
    """`data/poe2_full_tree.json` 경로를 개발/PyInstaller 배포 환경 모두에서 안전하게 찾습니다."""
    for d in _candidate_data_dirs():
        p = d / "poe2_full_tree.json"
        if p.is_file():
            return p
    return _candidate_data_dirs()[0] / "poe2_full_tree.json"


def load_full_passive_tree(force_reload: bool = False) -> Dict[str, Any]:
    """POE2 1.0 전체 패시브 트리(4,481+ 노드, 5,181 엣지, 곡선 아크, 스프라이트 UV)를 로드합니다."""
    global _FULL_TREE_CACHE
    if _FULL_TREE_CACHE is not None and not force_reload:
        return _FULL_TREE_CACHE

    json_path = resolve_full_tree_json_path()
    raw = json.loads(json_path.read_text(encoding="utf-8-sig"))

    nodes_expanded: Dict[str, Dict[str, Any]] = {}
    for nid, compact in (raw.get("nodes") or {}).items():
        sid = str(nid)
        kind = str(compact.get("k", "normal"))
        name_en = str(compact.get("n", ""))
        name_ko = str(compact.get("ko") or name_en)
        nodes_expanded[sid] = {
            "id": sid,
            "x": float(compact.get("x", 0.0)),
            "y": float(compact.get("y", 0.0)),
            "group": int(compact.get("g", 0)),
            "orbit": int(compact.get("o", 0)),
            "orbitIndex": int(compact.get("oi", 0)),
            "kind": kind,
            "name": name_en,
            "name_en": name_en,
            "name_ko": name_ko,
            "icon": str(compact.get("ic", "")),
            "stats": list(compact.get("st") or ()),
            "stage_id": str(compact.get("stg", "")),
        }

    edges_out: List[Dict[str, Any]] = []
    for e in raw.get("edges") or ():
        if isinstance(e, dict):
            if e.get("arc"):
                edges_out.append(
                    {
                        "u": str(e["u"]),
                        "v": str(e["v"]),
                        "arc": True,
                        "cx": float(e["cx"]),
                        "cy": float(e["cy"]),
                        "r": float(e["r"]),
                        "start_deg": float(e["sd"]),
                        "span_deg": float(e["sp"]),
                    }
                )
            else:
                edges_out.append({"u": str(e["u"]), "v": str(e["v"]), "arc": False})

    result: Dict[str, Any] = {
        "origin_node_id": str(raw.get("origin_node_id", "50459")),
        "ranger_build_ids": [str(x) for x in (raw.get("ranger_build_ids") or ())],
        "nodes": nodes_expanded,
        "edges": edges_out,
        "group_circles": list(raw.get("group_circles") or ()),
        "sprites": dict(raw.get("sprites") or {}),
    }
    _FULL_TREE_CACHE = result
    return result
