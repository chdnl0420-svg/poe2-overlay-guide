"""Offline local training and separate fixed exam for Korean POE2 quest tracking."""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch import nn
import torch.nn.functional as F

from play_runtime import poe2_quest_goal_matcher as goals
from play_runtime import vision_exam, vision_exam_v2
from quest_tracker_ocr import (
    crop_quest_tracker_region,
    extract_active_quests,
    quest_tracker_signature,
)


VOCAB_PAD = 0
VOCAB_UNK = 1
VOCAB_SPACE = 2
VOCAB_DIGIT = 3
VOCAB_LATIN = 4
VOCAB_PUNCT = 5
CHO_OFFSET = 6
JUNG_OFFSET = 25
JONG_OFFSET = 46
VOCAB_SIZE = 76
MAX_SEQ_LEN = 128
NUM_NGRAM_BUCKETS = 4096
TEXT_STAT_DIM = 7
DIST_STAT_DIM = 6

_EXTRA_ZONES: Tuple[Dict[str, Any], ...] = (
    {
        "name_ko": "데샤르",
        "act": 2,
        "aliases_ko": [],
        "targets": ["가루칸", "데샤르의 첨탑", "마지막 편지"],
        "is_town": False,
        "connected": ["아르듀라 카라반", "통곡의 길"],
    },
    {
        "name_ko": "통곡의 길",
        "act": 2,
        "aliases_ko": [],
        "targets": ["데샤르의 첨탑"],
        "is_town": False,
        "connected": ["데샤르", "데샤르의 첨탑"],
    },
    {
        "name_ko": "데샤르의 첨탑",
        "act": 2,
        "aliases_ko": [],
        "targets": ["자만라", "흉물 자만라", "가루칸의 자매들"],
        "is_town": False,
        "connected": ["통곡의 길"],
    },
    {
        "name_ko": "들끓는 불모지",
        "act": 3,
        "aliases_ko": [],
        "targets": ["아자크 습지대", "마틀란 수로", "키메랄 습지대"],
        "is_town": False,
        "connected": [],
    },
    {
        "name_ko": "아자크 습지대",
        "act": 3,
        "aliases_ko": [],
        "targets": ["이그나그둑", "습지 마녀"],
        "is_town": False,
        "connected": [],
    },
    {
        "name_ko": "물에 잠긴 도시",
        "act": 3,
        "aliases_ko": ["침수된 도시"],
        "targets": ["오물의 정점", "녹아내린 금고"],
        "is_town": False,
        "connected": [],
    },
    {
        "name_ko": "오물의 정점",
        "act": 3,
        "aliases_ko": [],
        "targets": ["오물의 여왕"],
        "is_town": False,
        "connected": [],
    },
    {
        "name_ko": "녹아내린 금고",
        "act": 3,
        "aliases_ko": [],
        "targets": ["멕툴", "대장장이 멕툴"],
        "is_town": False,
        "connected": [],
    },
    {
        "name_ko": "마틀란 수로",
        "act": 3,
        "aliases_ko": [],
        "targets": ["수로 레버"],
        "is_town": False,
        "connected": [],
    },
    {
        "name_ko": "키메랄 습지대",
        "act": 3,
        "aliases_ko": ["키메라 습지대"],
        "targets": ["키메라", "혼돈의 사원"],
        "is_town": False,
        "connected": ["혼돈의 사원"],
    },
)

_UNIQUE_TARGETS_BY_ZONE: Dict[str, Tuple[str, ...]] = {
    "강둑": ("부풀어 오른 방앗간 주인",),
    "클리어펠": ("부패한 무리 베이라", "베이라"),
    "진흙 토굴": ("포식자",),
    "붉은 골짜기": ("부식된 제단",),
    "영원한 자의 공동묘지": ("라클란",),
    "영묘": ("드래븐",),
    "집정관의 무덤": ("아시니아",),
    "사냥터": ("까마귀 종", "크로우벨"),
    "프레이쏜": ("안개 속의 왕", "의식 제단"),
    "오검 농지": ("우나의 류트",),
    "오검 마을": ("처형자", "대장장이 도구"),
    "오검 저택": ("지오노르 백작", "양초의 대가", "캔들마스"),
    "배반자의 통로": ("발발라",),
    "케스": ("카발라",),
    "드레드노트": ("자만라",),
    "데샤르의 첨탑": ("흉물 자만라",),
    "밀림 유적": ("실버피스트",),
    "독액 지하실": ("시체 약병",),
    "아자크 습지대": ("이그나그둑", "습지 마녀"),
    "녹아내린 금고": ("멕툴",),
    "혼돈의 사원": ("혼돈의 시련",),
    "검은 내실": ("도리아니",),
}

_QUEST_TITLES: Tuple[str, ...] = (
    "부족의 복수",
    "바알의 유산",
    "수수께끼의 그늘",
    "고대인의 유산",
    "관례의 대가",
    "타락의 흔적",
    "사막의 피",
    "영원한 제국",
    "소집",
    "고대 등대",
    "슬픔의 그림자",
    "독액의 대가",
)

_CHO_CONFUSIONS: Dict[int, Tuple[int, ...]] = {
    0: (15, 11),
    2: (3, 5),
    3: (16, 12),
    5: (2, 11),
    6: (7, 11),
    7: (6, 17),
    9: (12, 14),
    11: (18, 0, 6),
    12: (14, 9, 3),
    14: (12, 16),
    15: (0, 18),
    16: (3, 14),
    17: (7, 18),
    18: (11, 15),
}

_JUNG_CONFUSIONS: Dict[int, Tuple[int, ...]] = {
    0: (4, 1, 2),
    1: (5, 0),
    2: (6, 0),
    4: (0, 6, 8),
    5: (1, 4),
    6: (4, 2),
    8: (13, 4),
    13: (8, 18),
    18: (20, 13),
    20: (18, 0),
}

_JONG_CONFUSIONS: Dict[int, Tuple[int, ...]] = {
    0: (4, 8, 21),
    1: (0, 17),
    4: (0, 8, 16),
    8: (4, 0),
    16: (0, 21, 4),
    17: (0, 1),
    21: (16, 0, 4),
}

_VERB_OCR_NOISE: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("이동하기", ("이등하기", "이들하기", "이동화기", "이듬하기", "이등라기", "이통하기")),
    ("(으)로", ("(으〉로", "으)로", "(o)로", "!!)로", "으로", "로")),
    ("습지대", ("습지다", "졸지다", "會지다", "亡지다", "습지데")),
    ("정점", ("정침", "정비", "성비", "정점")),
    ("찾기", ("찾가", "찻기", "찾기")),
    ("들어가기", ("를어가기", "들어가서", "들어가4")),
)

_FONT_CANDIDATES: Tuple[str, ...] = (
    r"C:\Windows\Fonts\malgun.ttf",
    r"C:\Windows\Fonts\malgunbd.ttf",
    r"C:\Windows\Fonts\gulim.ttc",
    r"C:\Windows\Fonts\NGULIM.TTF",
    r"C:\Windows\Fonts\batang.ttc",
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _bucket_hash(token: str, num_buckets: int = NUM_NGRAM_BUCKETS) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little") % num_buckets


def _canonical_alias_map(raw_zones: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for z in raw_zones:
        name = str(z.get("name_ko") or "").strip()
        if not name:
            continue
        mapping[goals.normalize_ko_text(name)] = name
        for alias in z.get("aliases_ko") or []:
            a = str(alias or "").strip()
            if a:
                mapping[goals.normalize_ko_text(a)] = name
    for k, v in goals._NAMES.items():
        mapping[goals.normalize_ko_text(k)] = v
        mapping[goals.normalize_ko_text(v)] = v
    return mapping


def load_zone_knowledge(acts_path: Optional[Path] = None) -> Dict[str, Any]:
    path = Path(acts_path) if acts_path is not None else (_repo_root() / "data" / "acts_zones.json")
    raw_data = json.loads(path.read_text(encoding="utf-8-sig"))
    raw_zones = [z for z in (raw_data.get("zones") or []) if isinstance(z, dict)]

    by_name: Dict[str, Dict[str, Any]] = {}
    for z in raw_zones:
        name = str(z.get("name_ko") or "").strip()
        if not name:
            continue
        canon = goals._place(name) or name
        entry = by_name.setdefault(
            canon,
            {
                "name_ko": canon,
                "act": int(z.get("act") or 0),
                "aliases": [],
                "targets": [],
                "todos": [],
                "is_town": bool(z.get("is_town", False)),
                "layout_hint": str(z.get("layout_hint") or "").strip(),
                "permanent_reward": str(z.get("permanent_reward") or "").strip(),
                "connected_raw": [],
            },
        )
        for alias in (name, *(z.get("aliases_ko") or [])):
            a = str(alias or "").strip()
            if a and a != canon and a not in entry["aliases"]:
                entry["aliases"].append(a)
        dft = str(z.get("default_goal_target") or "").strip()
        if dft and dft not in entry["targets"]:
            entry["targets"].append(dft)
        for todo in z.get("todo") or []:
            ts = str(todo or "").strip()
            if ts and ts not in entry["todos"]:
                entry["todos"].append(ts)
        for nb in z.get("connected_zones") or []:
            nbs = str(nb or "").strip()
            if nbs and nbs not in entry["connected_raw"]:
                entry["connected_raw"].append(nbs)

    for extra in _EXTRA_ZONES:
        canon = extra["name_ko"]
        entry = by_name.setdefault(
            canon,
            {
                "name_ko": canon,
                "act": int(extra["act"]),
                "aliases": [],
                "targets": [],
                "todos": [],
                "is_town": bool(extra.get("is_town", False)),
                "layout_hint": "",
                "permanent_reward": "",
                "connected_raw": [],
            },
        )
        for alias in extra.get("aliases_ko") or []:
            if alias and alias != canon and alias not in entry["aliases"]:
                entry["aliases"].append(alias)
        for target in extra.get("targets") or []:
            if target and target not in entry["targets"]:
                entry["targets"].append(target)
        for nb in extra.get("connected") or []:
            if nb and nb not in entry["connected_raw"]:
                entry["connected_raw"].append(nb)

    for zone_name, targets in _UNIQUE_TARGETS_BY_ZONE.items():
        if zone_name in by_name:
            for t in targets:
                if t not in by_name[zone_name]["targets"]:
                    by_name[zone_name]["targets"].append(t)

    alias_to_canon = _canonical_alias_map(raw_zones)
    for canon, entry in by_name.items():
        alias_to_canon[goals.normalize_ko_text(canon)] = canon
        for alias in entry["aliases"]:
            alias_to_canon[goals.normalize_ko_text(alias)] = canon

    walk_nodes = set(goals._LINKS.keys())
    graph: Dict[str, Set[str]] = {name: set() for name in by_name}
    for src, neighbors in goals._LINKS.items():
        if src not in graph:
            continue
        for nb in neighbors:
            if nb in graph and nb != src:
                graph[src].add(nb)
                graph[nb].add(src)

    for canon, entry in by_name.items():
        for raw_nb in entry["connected_raw"]:
            nb = alias_to_canon.get(goals.normalize_ko_text(raw_nb), "")
            if not nb or nb == canon or nb not in graph:
                continue
            if canon in walk_nodes and nb in walk_nodes:
                continue
            graph[canon].add(nb)
            graph[nb].add(canon)

    for a, b in (
        ("모래에 휩쓸린 습지", "지구라트 야영지"),
        ("키메랄 습지대", "혼돈의 사원"),
        ("혼돈의 사원", "검은 내실"),
    ):
        if a in graph and b in graph:
            graph[a].add(b)
            graph[b].add(a)

    zones_ordered = sorted(by_name.keys(), key=lambda n: (by_name[n]["act"], n))
    descriptors: List[str] = []
    for name in zones_ordered:
        entry = by_name[name]
        parts = [name] + entry["aliases"] + list(_UNIQUE_TARGETS_BY_ZONE.get(name, ()))
        entry["descriptor"] = " ".join(parts)
        descriptors.append(entry["descriptor"])

    return {
        "zones": zones_ordered,
        "zone_to_idx": {name: i + 1 for i, name in enumerate(zones_ordered)},
        "idx_to_zone": {i + 1: name for i, name in enumerate(zones_ordered)},
        "by_name": by_name,
        "alias_to_canon": alias_to_canon,
        "graph": {k: sorted(v) for k, v in graph.items()},
        "descriptors": descriptors,
    }


def resolve_area(name: str, knowledge: Dict[str, Any]) -> str:
    norm = goals.normalize_ko_text(name or "")
    if not norm:
        return ""
    if norm in knowledge["alias_to_canon"]:
        return knowledge["alias_to_canon"][norm]
    placed = goals._place(name)
    if placed and placed in knowledge["by_name"]:
        return placed
    return ""


def compute_next_hop(
    current_area: str,
    destination: Optional[str],
    knowledge: Dict[str, Any],
) -> Dict[str, Any]:
    if not destination:
        return {
            "current_area": resolve_area(current_area, knowledge) or str(current_area or "").strip(),
            "destination": None,
            "reachable": False,
            "on_target": False,
            "next_hop": None,
            "shortest_path": [],
            "hops": None,
        }
    start = resolve_area(current_area, knowledge)
    goal = resolve_area(destination, knowledge)
    if not start or not goal:
        return {
            "current_area": start or str(current_area or "").strip(),
            "destination": goal or destination,
            "reachable": False,
            "on_target": False,
            "next_hop": None,
            "shortest_path": [],
            "hops": None,
        }
    if start == goal:
        return {
            "current_area": start,
            "destination": goal,
            "reachable": True,
            "on_target": True,
            "next_hop": None,
            "shortest_path": [start],
            "hops": 0,
        }
    graph = knowledge["graph"]
    queue: deque[List[str]] = deque([[start]])
    seen: Set[str] = {start}
    while queue:
        path = queue.popleft()
        node = path[-1]
        for nb in graph.get(node, ()):
            if nb == goal:
                full = path + [nb]
                return {
                    "current_area": start,
                    "destination": goal,
                    "reachable": True,
                    "on_target": False,
                    "next_hop": full[1],
                    "shortest_path": full,
                    "hops": len(full) - 1,
                }
            if nb not in seen:
                seen.add(nb)
                queue.append(path + [nb])
    return {
        "current_area": start,
        "destination": goal,
        "reachable": False,
        "on_target": False,
        "next_hop": None,
        "shortest_path": [],
        "hops": None,
    }


def decompose_hangul_jamo(text: str) -> List[int]:
    ids: List[int] = []
    for ch in str(text or ""):
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            idx = code - 0xAC00
            cho = idx // 588
            jung = (idx % 588) // 28
            jong = idx % 28
            ids.append(CHO_OFFSET + cho)
            ids.append(JUNG_OFFSET + jung)
            if jong:
                ids.append(JONG_OFFSET + jong)
        elif ch.isspace():
            if not ids or ids[-1] != VOCAB_SPACE:
                ids.append(VOCAB_SPACE)
        elif ch.isdigit():
            ids.append(VOCAB_DIGIT)
        elif ("a" <= ch.lower() <= "z"):
            ids.append(VOCAB_LATIN)
        else:
            ids.append(VOCAB_PUNCT)
        if len(ids) >= MAX_SEQ_LEN:
            break
    return ids[:MAX_SEQ_LEN] or [VOCAB_PAD]


def _jamo_string(text: str) -> str:
    out: List[str] = []
    for ch in str(text or ""):
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            idx = code - 0xAC00
            cho = idx // 588
            jung = (idx % 588) // 28
            jong = idx % 28
            out.append(chr(0x1100 + cho))
            out.append(chr(0x1161 + jung))
            if jong:
                out.append(chr(0x11A7 + jong))
        elif ch.isalnum():
            out.append(ch.lower())
    return "".join(out)


def extract_hashed_ngrams(text: str, num_buckets: int = NUM_NGRAM_BUCKETS) -> List[int]:
    norm = goals.normalize_ko_text(text)
    jamo = _jamo_string(text)
    buckets: List[int] = []
    if norm:
        padded = f"^{norm}$"
        for ch in norm:
            if "가" <= ch <= "힣":
                buckets.append(_bucket_hash(f"c1:{ch}", num_buckets))
        for n in (2, 3):
            for i in range(max(0, len(padded) - n + 1)):
                buckets.append(_bucket_hash(f"c{n}:{padded[i:i + n]}", num_buckets))
    if jamo:
        jp = f"^{jamo}$"
        for n in (2, 3, 4):
            for i in range(max(0, len(jp) - n + 1)):
                buckets.append(_bucket_hash(f"j{n}:{jp[i:i + n]}", num_buckets))
    for tok in re.split(r"\s+", str(text or "").strip()):
        nt = goals.normalize_ko_text(tok)
        if len(nt) >= 2:
            buckets.append(_bucket_hash(f"w:{nt}", num_buckets))
    return buckets or [0]


def extract_tail_ngrams(text: str, num_buckets: int = NUM_NGRAM_BUCKETS) -> List[int]:
    raw = str(text or "").strip()
    if not raw:
        return [0]
    cut = int(len(raw) * 0.35)
    tail = raw[cut:].strip() or raw
    return extract_hashed_ngrams(tail, num_buckets=num_buckets)


def extract_text_stats(text: str) -> List[float]:
    raw = str(text or "").strip()
    non_space = re.sub(r"\s+", "", raw)
    denom = float(max(1, len(non_space)))
    ko = re.sub(r"[^가-힣]", "", raw)
    clean_chars = re.sub(r"[^가-힣A-Za-z0-9·•:,()/'\-]", "", non_space)
    bad_chars = len(non_space) - len(clean_chars)
    cjk_or_weird = len(re.findall(r"[\u4e00-\u9fff§ß』」『「\|~`]", non_space))
    digits = len(re.findall(r"[0-9]", non_space))
    inline_glitches = len(re.findall(r"(?:[가-힣][0-9A-Za-z]|[0-9A-Za-z][가-힣])", non_space))
    hangul_ratio = len(ko) / denom
    glitch_ratio = min(1.0, (bad_chars + inline_glitches * 1.5) / denom)
    weird_ratio = min(1.0, cjk_or_weird / denom)
    length_norm = min(1.0, len(ko) / 24.0)
    digit_ratio = digits / denom
    action_kind, _ = goals._classify_action_kind(raw)
    has_action = 1.0 if action_kind != "unknown" else 0.0
    title_only = 1.0 if goals._is_quest_title_only_line(raw) else 0.0
    return [hangul_ratio, glitch_ratio, weird_ratio, length_norm, digit_ratio, has_action, title_only]


def _preencode_text(text: str) -> Tuple[List[int], List[int], List[int], List[float]]:
    return (
        decompose_hangul_jamo(text),
        extract_hashed_ngrams(text),
        extract_tail_ngrams(text),
        extract_text_stats(text),
    )


def _collate_preencoded(
    encoded: Sequence[Tuple[List[int], List[int], List[int], List[float]]],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(max(len(s[0]) for s in encoded), 4)
    seq_tensor = torch.zeros((len(encoded), max_len), dtype=torch.long)
    mask_tensor = torch.zeros((len(encoded), max_len), dtype=torch.float32)
    flat_ngrams: List[int] = []
    offsets: List[int] = []
    flat_tail: List[int] = []
    tail_offsets: List[int] = []
    stats_rows: List[List[float]] = []
    for i, (seq, ngrams, tail_ngrams, stats) in enumerate(encoded):
        seq_tensor[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        mask_tensor[i, : len(seq)] = 1.0
        offsets.append(len(flat_ngrams))
        flat_ngrams.extend(ngrams)
        tail_offsets.append(len(flat_tail))
        flat_tail.extend(tail_ngrams)
        stats_rows.append(stats)
    return (
        seq_tensor.to(device),
        mask_tensor.to(device),
        torch.tensor(flat_ngrams, dtype=torch.long, device=device),
        torch.tensor(offsets, dtype=torch.long, device=device),
        torch.tensor(flat_tail, dtype=torch.long, device=device),
        torch.tensor(tail_offsets, dtype=torch.long, device=device),
        torch.tensor(stats_rows, dtype=torch.float32, device=device),
    )


def encode_batch(
    texts: Sequence[str],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _collate_preencoded([_preencode_text(t) for t in texts], device)


class TextEncoder(nn.Module):
    def __init__(self, embed_dim: int = 128, dropout: float = 0.15) -> None:
        super().__init__()
        self.seq_emb = nn.Embedding(VOCAB_SIZE, 48, padding_idx=VOCAB_PAD)
        self.conv3 = nn.Conv1d(48, 32, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(48, 32, kernel_size=5, padding=2)
        self.conv7 = nn.Conv1d(48, 32, kernel_size=7, padding=3)
        self.conv_mix = nn.Conv1d(96, 96, kernel_size=3, padding=1)
        self.attn = nn.Linear(96, 1)

        self.ngram_bag = nn.EmbeddingBag(NUM_NGRAM_BUCKETS, 96, mode="mean")
        self.ngram_norm = nn.LayerNorm(96)
        self.ngram_proj = nn.Linear(96, 96)

        self.tail_norm = nn.LayerNorm(96)
        self.tail_proj = nn.Linear(96, 64)

        self.fusion = nn.Sequential(
            nn.Linear(256, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(
        self,
        seq: torch.Tensor,
        mask: torch.Tensor,
        ngrams: torch.Tensor,
        offsets: torch.Tensor,
        tail_ngrams: torch.Tensor,
        tail_offsets: torch.Tensor,
    ) -> torch.Tensor:
        x = self.seq_emb(seq).transpose(1, 2)
        c = torch.cat(
            [F.gelu(self.conv3(x)), F.gelu(self.conv5(x)), F.gelu(self.conv7(x))],
            dim=1,
        )
        c = F.gelu(self.conv_mix(c)).transpose(1, 2)
        weights = self.attn(c).squeeze(-1)
        weights = weights.masked_fill(mask <= 0.0, -1e4)
        attn = torch.softmax(weights, dim=1).unsqueeze(-1)
        seq_vec = (c * attn).sum(dim=1)

        ng_vec = F.gelu(self.ngram_proj(self.ngram_norm(self.ngram_bag(ngrams, offsets))))
        tail_vec = F.gelu(self.tail_proj(self.tail_norm(self.ngram_bag(tail_ngrams, tail_offsets))))
        fused = self.fusion(torch.cat([seq_vec, ng_vec, tail_vec], dim=1))
        return F.normalize(fused, p=2, dim=-1)


class QuestRetrievalNet(nn.Module):
    def __init__(self, num_destinations: int, embed_dim: int = 128, dropout: float = 0.15) -> None:
        super().__init__()
        self.num_destinations = int(num_destinations)
        self.embed_dim = int(embed_dim)
        self.encoder = TextEncoder(embed_dim=embed_dim, dropout=dropout)
        self.cand_delta = nn.Parameter(torch.zeros(num_destinations, embed_dim))
        self.cand_bias = nn.Parameter(torch.zeros(num_destinations))
        self.log_temp = nn.Parameter(torch.tensor(math.log(12.0), dtype=torch.float32))
        self.abstain_head = nn.Sequential(
            nn.Linear(embed_dim + DIST_STAT_DIM + TEXT_STAT_DIM, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.6),
            nn.Linear(64, 1),
        )

    def encode_candidates(
        self,
        cand_seq: torch.Tensor,
        cand_mask: torch.Tensor,
        cand_ngrams: torch.Tensor,
        cand_offsets: torch.Tensor,
        cand_tail: torch.Tensor,
        cand_tail_offsets: torch.Tensor,
    ) -> torch.Tensor:
        base = self.encoder(cand_seq, cand_mask, cand_ngrams, cand_offsets, cand_tail, cand_tail_offsets)
        return F.normalize(base + 0.35 * self.cand_delta, p=2, dim=-1)

    def forward(
        self,
        q_seq: torch.Tensor,
        q_mask: torch.Tensor,
        q_ngrams: torch.Tensor,
        q_offsets: torch.Tensor,
        q_tail: torch.Tensor,
        q_tail_offsets: torch.Tensor,
        q_stats: torch.Tensor,
        cand_vecs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q_vec = self.encoder(q_seq, q_mask, q_ngrams, q_offsets, q_tail, q_tail_offsets)
        scale = torch.exp(self.log_temp).clamp(1.0, 30.0)
        dest_logits = scale * (q_vec @ cand_vecs.T) + self.cand_bias.unsqueeze(0)

        top2 = torch.topk(dest_logits, k=min(2, dest_logits.shape[1]), dim=1).values
        top1 = top2[:, 0:1]
        second = top2[:, 1:2] if top2.shape[1] > 1 else torch.zeros_like(top1)
        margin = top1 - second
        probs = torch.softmax(dest_logits, dim=1)
        entropy = -(probs * torch.log(probs.clamp_min(1e-7))).sum(dim=1, keepdim=True) / math.log(
            max(2, dest_logits.shape[1])
        )
        mean_l = dest_logits.mean(dim=1, keepdim=True)
        std_l = dest_logits.std(dim=1, keepdim=True, unbiased=False)
        dist_stats = torch.cat([top1 / 10.0, second / 10.0, margin / 10.0, entropy, mean_l / 10.0, std_l / 10.0], dim=1)

        abstain_logit = self.abstain_head(torch.cat([q_vec, dist_stats, q_stats], dim=1))
        full_logits = torch.cat([abstain_logit, dest_logits], dim=1)
        return full_logits, dest_logits


def _corrupt_korean_ocr(text: str, rng: random.Random, severity: float = 0.22) -> str:
    s = str(text)
    if rng.random() < 0.45:
        s = rng.choice(("• ", "- ", "· ", "")) + s
    for src, replacements in _VERB_OCR_NOISE:
        if src in s and rng.random() < severity * 1.4:
            s = s.replace(src, rng.choice(replacements), 1)

    chars = list(s)
    for i, ch in enumerate(chars):
        code = ord(ch)
        if not (0xAC00 <= code <= 0xD7A3):
            continue
        if rng.random() >= severity:
            continue
        idx = code - 0xAC00
        cho = idx // 588
        jung = (idx % 588) // 28
        jong = idx % 28
        op = rng.random()
        if op < 0.36 and cho in _CHO_CONFUSIONS:
            cho = rng.choice(_CHO_CONFUSIONS[cho])
        elif op < 0.68 and jung in _JUNG_CONFUSIONS:
            jung = rng.choice(_JUNG_CONFUSIONS[jung])
        elif op < 0.90 and jong in _JONG_CONFUSIONS:
            jong = rng.choice(_JONG_CONFUSIONS[jong])
        else:
            chars[i] = rng.choice(("」", "|", "9", "l", "s", ""))
            continue
        chars[i] = chr(0xAC00 + cho * 588 + jung * 28 + jong)
    result = "".join(chars).strip()
    if len(result) < 3:
        return s
    return result


def _sample_current_areas(zone: str, knowledge: Dict[str, Any], rng: random.Random) -> List[str]:
    graph = knowledge["graph"]
    same_act = [
        z for z in knowledge["zones"]
        if knowledge["by_name"][z]["act"] == knowledge["by_name"][zone]["act"] and z != zone
    ]
    neighbors = list(graph.get(zone, ()))
    distant: List[str] = []
    for candidate in same_act:
        r = compute_next_hop(candidate, zone, knowledge)
        if r["reachable"] and (r["hops"] or 0) >= 2:
            distant.append(candidate)
    chosen: List[str] = [zone]
    if neighbors:
        chosen.append(rng.choice(neighbors))
    if distant:
        chosen.append(rng.choice(distant))
    elif same_act:
        chosen.append(rng.choice(same_act))
    return chosen


def _make_record(
    text: str,
    destination: Optional[str],
    current_area: str,
    subset: str,
    knowledge: Dict[str, Any],
) -> Dict[str, Any]:
    abstain = destination is None
    route = compute_next_hop(current_area, destination, knowledge) if not abstain else {
        "next_hop": None,
        "on_target": False,
        "reachable": False,
        "shortest_path": [],
        "hops": None,
    }
    return {
        "text": text.strip(),
        "destination": destination,
        "label": 0 if abstain else knowledge["zone_to_idx"][destination],
        "abstain": abstain,
        "current_area": current_area,
        "expected_next_hop": route["next_hop"],
        "expected_on_target": route["on_target"],
        "expected_hops": route["hops"],
        "subset": subset,
    }


def _build_heldout_exam_items(knowledge: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(20261223)
    zones = knowledge["zones"]
    graph = knowledge["graph"]

    exam: List[Dict[str, Any]] = []
    seen_norm: Set[str] = set()

    def add_item(
        text: str,
        dest: Optional[str],
        area: str,
        subset: str,
    ) -> None:
        tn = goals.normalize_ko_text(text)
        if not tn or tn in seen_norm:
            return
        seen_norm.add(tn)
        exam.append(_make_record(text, dest, area, subset, knowledge))

    paraphrase_templates = (
        "{z} 구역으로 향해 다음 단계 진행",
        "{z} 방면 통로 끝까지 전진하기",
        "{src} 지나 {z} 방향 출구 찾아가기",
        "{src} 돌파 후 {z} 구역 진입하기",
    )
    for idx, z in enumerate(zones):
        nbs = graph.get(z, [])
        src = nbs[0] if nbs else zones[(idx + 1) % len(zones)]
        areas = _sample_current_areas(z, knowledge, rng)
        area_far = areas[-1] if len(areas) > 1 else z
        tmpl = paraphrase_templates[idx % len(paraphrase_templates)]
        add_item(tmpl.format(z=z, src=src), z, area_far, "clean_paraphrase")

        targets = _UNIQUE_TARGETS_BY_ZONE.get(z, ())
        if targets:
            t = targets[0]
            add_item(f"{t} 목표를 해결하러 {z} 쪽으로 향하기", z, area_far, "clean_paraphrase")

    curated_ocr_cases: Tuple[Tuple[str, str, str], ...] = (
        ("• 이자그 습지다(으)로 이동화기", "아자크 습지대", "지구라트 야영지"),
        ("• 이자」 졸지다(으)로 이동하기", "아자크 습지대", "밀림 유적"),
        ("• 오물에 정침(으)로 이들하기", "오물의 정점", "지구라트 야영지"),
        ("• 모믈9| 정비!!)로 이동하기", "오물의 정점", "독액 지하실"),
        ("• 모래 습지 건너 지구리드 찾기", "지구라트 야영지", "모래에 휩쓸린 습지"),
        ("황렁 유적 너여 탕험해이 다젤란 수로 찾기", "마틀란 수로", "밀림 유적"),
        ("유적 너하 탕험하이 다s란 수로 찾기", "마틀란 수로", "지구라트 야영지"),
        ("• 그렐우드 안 으스스한 덩굴 입구 찾기", "으스스한 덩굴", "클리어펠 야영지"),
        ("• 붉은 계곡 부식된 제단 룬 회수", "붉은 골짜기", "그렐우드"),
        ("• 영원한 자의 공등묘지 라클란 처치", "영원한 자의 공동묘지", "그렐우드"),
        ("• 오감 농지 우나의 류트 챙기기", "오검 농지", "사냥터"),
        ("• 독액 지하실 시체 약병 회수", "독액 지하실", "지구라트 야영지"),
        ("• 침수된 도시 통해 녹아내린 금고 입장", "녹아내린 금고", "지구라트 야영지"),
        ("• 키메라 습지대 거쳐 혼돈의 사원 이동", "혼돈의 사원", "밀림 유적"),
        ("• 통곡의 길 끝 데샤르의 첨탑 진입", "데샤르의 첨탑", "데샤르"),
        ("• 배반자의 통로 발발라 격파하기", "배반자의 통로", "아르듀라 카라반"),
        ("• 검은 내실 도리아니 쓰러뜨리기", "검은 내실", "지구라트 야영지"),
        ("• 프레이손 의식 제단 정화하기", "프레이쏜", "영원한 자의 공동묘지"),
    )
    for text, dest, area in curated_ocr_cases:
        if dest in knowledge["by_name"]:
            add_item(text, dest, area, "ocr_corrupted")

    abstain_cases: Tuple[Tuple[str, str], ...] = (
        ("바알의 유산", "밀림 유적"),
        ("수수께끼의 그늘", "그렐우드"),
        ("부족의 복수", "지구라트 야영지"),
        ("관례의 대가", "데샤르"),
        ("고대 등대", "밀림 유적"),
        ("비말의 유산", "지구라트 야영지"),
        ("부특되 특수", "밀림 유적"),
        ("골드 8,500 / 15,000", "밀림 유적"),
        ("몬스터 레벨 38", "들끓는 불모지"),
        ("리그: Conquerors of Wraeclast", "지구라트 야영지"),
        ("93 하디가", "지구라트 야영지"),
        ("월림 및에", "밀림 유적"),
        (".…,!에44가%릮", "지구라트 야영지"),
        ("0! 수전e,수일", "밀림 유적"),
        ("붉은 골짜기 또는 으스스한 덩굴 중 선택", "그렐우드"),
        ("아자크 습지대 / 마틀란 수로 / 녹아내린 금고", "들끓는 불모지"),
        ("영묘 혹은 집정관의 무덤 중 이동", "영원한 자의 공동묘지"),
        ("오검 농지 및 오검 마을 확인", "사냥터"),
        ("주변 몬스터 10마리 처치하기", "밀림 유적"),
        ("보상 수령 후 마을 정비", "지구라트 야영지"),
        ("상점에서 장비 정리하기", "클리어펠 야영지"),
        ("길드 보관함 확인하기", "지구라트 야영지"),
    )
    for text, area in abstain_cases:
        add_item(text, None, area, "ambiguous_abstain")

    rendered_specs: Tuple[Tuple[str, str, Optional[str], str, str], ...] = (
        ("부족의 복수", "아자크 습지대(으)로 이동하기", "아자크 습지대", "지구라트 야영지", "rendered_dest"),
        ("바알의 유산", "오물의 정점(으)로 이동하기", "오물의 정점", "지구라트 야영지", "rendered_dest"),
        ("바알의 유산", "마틀란 수로 찾기", "마틀란 수로", "밀림 유적", "rendered_dest"),
        ("고대인의 유산", "독액 지하실 입구 찾기", "독액 지하실", "지구라트 야영지", "rendered_dest"),
        ("바알의 유산", "녹아내린 금고 들어가기", "녹아내린 금고", "지구라트 야영지", "rendered_dest"),
        ("수수께끼의 그늘", "그렐우드에 있는 으스스한 덩굴 입구 찾기", "으스스한 덩굴", "클리어펠 야영지", "rendered_dest"),
        ("수수께끼의 그늘", "붉은 골짜기에서 부식된 제단 찾기", "붉은 골짜기", "그렐우드", "rendered_dest"),
        ("슬픔의 그림자", "영원한 자의 공동묘지에서 라클란 처치", "영원한 자의 공동묘지", "그렐우드", "rendered_dest"),
        ("관례의 대가", "데샤르의 첨탑으로 이동하기", "데샤르의 첨탑", "데샤르", "rendered_dest"),
        ("타락의 흔적", "오검 저택에서 지오노르 백작 처치", "오검 저택", "오검 농지", "rendered_dest"),
        ("사막의 피", "배반자의 통로에서 발발라 처치", "배반자의 통로", "아르듀라 카라반", "rendered_dest"),
        ("영원한 제국", "검은 내실로 이동하기", "검은 내실", "지구라트 야영지", "rendered_dest"),
        ("독액의 대가", "밀림 유적에서 실버피스트 처치", "밀림 유적", "지구라트 야영지", "rendered_dest"),
        ("사냥의 부름", "프레이쏜에서 안개 속의 왕 처치", "프레이쏜", "사냥터", "rendered_dest"),
        ("바알의 유산", "", None, "지구라트 야영지", "rendered_abstain"),
        ("고대 등대", "", None, "밀림 유적", "rendered_abstain"),
        ("소집", "골드 9,200 / 15,000 마련", None, "밀림 유적", "rendered_abstain"),
        ("탐험", "붉은 골짜기 또는 으스스한 덩굴 선택", None, "그렐우드", "rendered_abstain"),
        ("정비", "주변 몬스터 처치 후 정비하기", None, "클리어펠", "rendered_abstain"),
        ("전초기지", "상점에서 물약 정리하기", None, "지구라트 야영지", "rendered_abstain"),
    )
    rendered_exam: List[Dict[str, Any]] = []
    for idx, (title, obj, dest, area, subset) in enumerate(rendered_specs):
        text = obj if obj else title
        rec = _make_record(text, dest, area, subset, knowledge)
        rec["title"] = title
        rec["objective"] = obj
        rec["render_seed"] = 700 + idx
        rec["resolution"] = (1280, 720) if idx % 3 != 2 else (960, 576)
        rendered_exam.append(rec)

    return exam, rendered_exam


def build_datasets(knowledge: Dict[str, Any], seed: int = 42) -> Dict[str, List[Dict[str, Any]]]:
    rng = random.Random(seed)
    heldout_exam, rendered_exam = _build_heldout_exam_items(knowledge)
    forbidden_exact = {ex["text"] for ex in heldout_exam} | {ex["text"] for ex in rendered_exam}
    forbidden_norm = {goals.normalize_ko_text(t) for t in forbidden_exact if t}

    zones = knowledge["zones"]
    graph = knowledge["graph"]
    by_name = knowledge["by_name"]

    train_templates = (
        "{z}(으)로 이동하기",
        "{z}로 이동하기",
        "{z} 이동",
        "{z} 진입하기",
        "{z} 들어가기",
        "{z} 입장하기",
        "{z} 입구 찾기",
        "{z} 찾기",
        "• {z}(으)로 이동하기",
        "- {z} 입구 찾기",
        "{src}에서 {z} 입구 찾기",
        "{src}에 있는 {z} 입구 찾기",
        "{src} 너머 탐험하여 {z} 찾기",
        "{src} 통과해 {z} 이동하기",
        "{src} 건너 {z} 찾기",
        "{src} 외곽에서 {z} 들어가기",
        "{src}에서 {z} 방면 이동",
        "{title}: {z}(으)로 이동하기",
    )
    val_templates = (
        "{z} 쪽으로 이동",
        "{z} 내부로 들어가기",
        "{src} 거쳐 {z} 도착하기",
        "• {z} 출구 찾기",
    )

    train: List[Dict[str, Any]] = []
    val: List[Dict[str, Any]] = []

    def can_use(text: str) -> bool:
        s = text.strip()
        if not s or s in forbidden_exact:
            return False
        if goals.normalize_ko_text(s) in forbidden_norm:
            return False
        return True

    for z in zones:
        entry = by_name[z]
        nbs = list(graph.get(z, ()))
        other_zones = [o for o in zones if o != z]
        aliases = list(entry["aliases"])
        targets = list(_UNIQUE_TARGETS_BY_ZONE.get(z, ()))

        for tmpl in train_templates:
            src = rng.choice(nbs) if nbs else rng.choice(other_zones)
            title = rng.choice(_QUEST_TITLES)
            text = tmpl.format(z=z, src=src, title=title)
            if can_use(text):
                train.append(_make_record(text, z, src, "train_clean", knowledge))
            for sev in (0.16, 0.28):
                noisy = _corrupt_korean_ocr(text, rng, severity=sev)
                if can_use(noisy):
                    train.append(_make_record(noisy, z, src, "train_ocr_aug", knowledge))

        for alias in aliases:
            for fmt in ("{a}(으)로 이동하기", "{a} 입구 찾기", "{a} 들어가기", "• {a} 찾기"):
                text = fmt.format(a=alias)
                src = rng.choice(nbs) if nbs else z
                if can_use(text):
                    train.append(_make_record(text, z, src, "train_alias", knowledge))
                noisy = _corrupt_korean_ocr(text, rng, severity=0.22)
                if can_use(noisy):
                    train.append(_make_record(noisy, z, src, "train_alias_ocr", knowledge))

        for target in targets:
            for fmt in (
                "{z}에서 {t} 처치하기",
                "{z}에서 {t} 회수하기",
                "{z} {t} 찾기",
                "{t} 처치하기",
                "{t} 회수하기",
                "• {t} 찾기",
            ):
                text = fmt.format(z=z, t=target)
                src = rng.choice(nbs) if nbs else z
                if can_use(text):
                    train.append(_make_record(text, z, src, "train_target", knowledge))
                noisy = _corrupt_korean_ocr(text, rng, severity=0.18)
                if can_use(noisy):
                    train.append(_make_record(noisy, z, src, "train_target_ocr", knowledge))

        for tmpl in val_templates:
            src = rng.choice(nbs) if nbs else rng.choice(other_zones)
            text = tmpl.format(z=z, src=src)
            if can_use(text):
                val.append(_make_record(text, z, src, "val_clean", knowledge))
            noisy = _corrupt_korean_ocr(text, rng, severity=0.24)
            if can_use(noisy):
                val.append(_make_record(noisy, z, src, "val_ocr", knowledge))

    abstain_train_texts: List[str] = []
    for title in _QUEST_TITLES:
        abstain_train_texts.append(title)
        for _ in range(8):
            abstain_train_texts.append(_corrupt_korean_ocr(title, rng, severity=0.25))

    generic_abstain = [
        "골드 5,000 / 12,000",
        "골드 3,200 / 8,000 마련하기",
        "골드 마련하기",
        "몬스터 레벨 25",
        "몬스터 레벨 31",
        "몬스터 레벨 42",
        "서버: 서울 게이트웨이",
        "리그: Standard",
        "마을에서 정비하기",
        "마을 NPC에게 보고하기",
        "스킬 젬 각인하기",
        "장비 업그레이드 확인",
        "상인과 대화하기",
        "보관함 정리하기",
        "보상 선택하기",
        "주변 적 15마리 처치하기",
        "보물 상자 열기",
        "우물에서 플라스크 채우기",
        "거점 활성화하기",
        "체크포인트 도달하기",
        "패시브 포인트 할당하기",
        "귀환 포탈 열기",
        "유니크 아이템 감정하기",
        "보급품 회수하기 (12/20)",
    ]
    abstain_train_texts.extend(generic_abstain)

    garble_syllables = list("월림유것비달하디가일류바말최한정침수산및에그대구격소한초연들서")
    garble_symbols = list(".,!|;9347`~•-()sF§ß』」惢衾奩彎岑畺")
    for _ in range(200):
        n_tok = rng.randint(2, 6)
        toks = []
        for _ in range(n_tok):
            if rng.random() < 0.45:
                toks.append("".join(rng.choices(garble_symbols, k=rng.randint(1, 3))))
            else:
                toks.append("".join(rng.choices(garble_syllables, k=rng.randint(1, 3))))
        abstain_train_texts.append(" ".join(toks))

    conflict_connectors = (" 또는 ", " 혹은 ", " / ", " 및 ", " 중 ")
    for _ in range(150):
        z1, z2 = rng.sample(zones, 2)
        conn = rng.choice(conflict_connectors)
        suffix = rng.choice((" 선택", " 탐색", " 확인", " 중 이동", ""))
        abstain_train_texts.append(f"{z1}{conn}{z2}{suffix}")

    for idx, text in enumerate(abstain_train_texts):
        if not can_use(text):
            continue
        area = zones[idx % len(zones)]
        if idx % 7 == 0:
            val.append(_make_record(text, None, area, "val_abstain", knowledge))
        else:
            train.append(_make_record(text, None, area, "train_abstain", knowledge))

    val_exact = {ex["text"] for ex in val}
    train = [ex for ex in train if ex["text"] not in val_exact]

    return {
        "train": train,
        "val": val,
        "heldout_exam": heldout_exam,
        "rendered_ocr_exam": rendered_exam,
    }


def compute_exam_id(
    heldout_exam: Sequence[Dict[str, Any]],
    rendered_ocr_exam: Sequence[Dict[str, Any]],
) -> str:
    payload = json.dumps(
        {"heldout_exam": list(heldout_exam), "rendered_ocr_exam": list(rendered_ocr_exam)},
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")
    return _sha256_bytes(payload)


def _select_korean_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    ordered = list(_FONT_CANDIDATES)
    if bold:
        ordered = [r"C:\Windows\Fonts\malgunbd.ttf"] + [p for p in ordered if "malgunbd" not in p.lower()]
    for path in ordered:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def render_quest_tracker_frame(
    title: str,
    objective: str,
    seed: int = 0,
    resolution: Tuple[int, int] = (1280, 720),
    include_header: bool = True,
) -> np.ndarray:
    width, height = int(resolution[0]), int(resolution[1])
    rng = np.random.default_rng(seed)

    base = rng.integers(14, 42, size=(height // 8, width // 8, 3), dtype=np.uint8)
    bg = cv2.resize(base, (width, height), interpolation=cv2.INTER_CUBIC)
    bg[:, :, 0] = np.clip(bg[:, :, 0].astype(np.int16) + 4, 0, 255).astype(np.uint8)
    bg[:, :, 1] = np.clip(bg[:, :, 1].astype(np.int16) + 8, 0, 255).astype(np.uint8)

    x0 = int(width * 0.66)
    y0 = int(height * 0.18)
    y1 = int(height * 0.66)
    overlay = bg.copy()
    cv2.rectangle(overlay, (x0 + 8, y0), (width - 6, y1), (12, 14, 16), -1)
    bg = cv2.addWeighted(overlay, 0.72, bg, 0.28, 0.0)

    rgb = cv2.cvtColor(bg, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)

    scale = height / 720.0
    title_font = _select_korean_font(max(15, int(round(20 * scale))), bold=True)
    obj_font = _select_korean_font(max(14, int(round(18 * scale))), bold=False)
    hdr_font = _select_korean_font(max(12, int(round(14 * scale))), bold=False)

    right_x = width - max(14, int(round(20 * scale)))
    cursor_y = y0 + max(18, int(round(24 * scale)))

    if include_header:
        hdr_text = f"몬스터 레벨 {30 + (seed % 15)}"
        bbox = draw.textbbox((0, 0), hdr_text, font=hdr_font)
        tw = bbox[2] - bbox[0]
        draw.text((max(x0 + 12, right_x - tw), max(8, int(height * 0.06))), hdr_text, fill=(185, 180, 165), font=hdr_font)

    if title:
        bbox = draw.textbbox((0, 0), title, font=title_font)
        tw = bbox[2] - bbox[0]
        tx = max(x0 + 14, right_x - tw)
        draw.text((tx + 1, cursor_y + 1), title, fill=(10, 10, 10), font=title_font)
        draw.text((tx, cursor_y), title, fill=(232, 194, 88), font=title_font)
        cursor_y += int(round((bbox[3] - bbox[1]) + 10 * scale))

    if objective:
        line = f"• {objective}"
        bbox = draw.textbbox((0, 0), line, font=obj_font)
        tw = bbox[2] - bbox[0]
        if tw > (width - x0 - 24):
            words = objective.split(" ")
            mid = max(1, len(words) // 2)
            lines = [f"• {' '.join(words[:mid])}", " ".join(words[mid:])]
        else:
            lines = [line]
        for ln in lines:
            if not ln.strip():
                continue
            lb = draw.textbbox((0, 0), ln, font=obj_font)
            lw = lb[2] - lb[0]
            lx = max(x0 + 14, right_x - lw)
            draw.text((lx + 1, cursor_y + 1), ln, fill=(8, 8, 8), font=obj_font)
            draw.text((lx, cursor_y), ln, fill=(238, 235, 224), font=obj_font)
            cursor_y += int(round((lb[3] - lb[1]) + 8 * scale))

    bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if ok:
        decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if decoded is not None:
            return decoded
    return bgr


def _extract_gold_grouped_quests(
    crop_bgr: np.ndarray,
    rows: Sequence[Dict[str, Any]],
) -> List[Dict[str, str]]:
    result: List[Dict[str, str]] = []
    orphan_lines: List[str] = []
    for row in sorted(rows, key=lambda r: int(r.get("y", 0))):
        text = str(row.get("text") or "").strip()
        if not text or any(k in text for k in ("몬스터 레벨", "서버", "리그")):
            continue
        x = max(0, int(row.get("x", 0)))
        y = max(0, int(row.get("y", 0)))
        w = max(1, int(row.get("w", 1)))
        h = max(1, int(row.get("h", 1)))
        patch = crop_bgr[y : y + h, x : x + w]
        is_gold = False
        if patch.size:
            gold = cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV), (10, 55, 100), (39, 255, 255))
            is_gold = cv2.countNonZero(gold) > gold.size * 0.03
        if is_gold:
            result.append({"title": text, "objective": ""})
        elif result:
            result[-1]["objective"] = (result[-1]["objective"] + " " + text).strip()
        else:
            orphan_lines.append(text)
    if orphan_lines:
        result.insert(0, {"title": "", "objective": " ".join(orphan_lines).strip()})
    return result


def read_quest_tracker_frame(
    frame_bgr: np.ndarray,
    ocr_engine: Optional[goals.PersistentWinRtOcr] = None,
    ocr_fn: Optional[Callable[[np.ndarray], List[Dict[str, Any]]]] = None,
    use_tracker_extractor: bool = False,
) -> Dict[str, Any]:
    crop = crop_quest_tracker_region(frame_bgr)
    if crop is None or crop.size == 0:
        return {
            "signature": "",
            "quests": [],
            "ocr_lines": [],
            "top_zone": "",
            "top_quest": "",
            "selected_text": "",
        }
    sig = quest_tracker_signature(crop)
    if ocr_fn is not None:
        rows = list(ocr_fn(crop) or [])
        quests = _extract_gold_grouped_quests(crop, rows)
    elif use_tracker_extractor:
        quests = extract_active_quests(crop)
        rows = []
        for q in quests:
            if q.get("title"):
                rows.append({"text": q["title"]})
            if q.get("objective"):
                rows.append({"text": q["objective"]})
    else:
        own = ocr_engine is None
        engine = ocr_engine or goals.PersistentWinRtOcr("ko")
        try:
            scale = 2.0 if crop.shape[0] >= 320 else 3.0
            rows = engine.recognize_bgr(crop, upscale=scale)
            quests = _extract_gold_grouped_quests(crop, rows)
        finally:
            if own:
                engine.close()

    h, w = frame_bgr.shape[:2]
    top_zone, top_quest = "", ""
    if ocr_fn is None and ocr_engine is not None:
        top_crop = frame_bgr[int(h * 0.03) : int(h * 0.36), int(w * 0.72) :]
        if top_crop.size:
            top_rows = ocr_engine.recognize_bgr(top_crop, upscale=2.5 if h >= 700 else 3.0)
            top_zone, top_quest = goals.parse_quest_and_zone_from_ocr_lines(top_rows, top_crop.shape[0])

    candidates: List[str] = []
    if top_quest:
        candidates.append(top_quest)
    for q in quests:
        obj = str(q.get("objective") or "").strip()
        title = str(q.get("title") or "").strip()
        if obj:
            candidates.append(obj)
        elif title:
            candidates.append(title)
    if not candidates:
        for r in rows:
            t = str(r.get("text") or "").strip()
            if t and not any(k in t for k in ("몬스터 레벨", "서버", "리그")):
                candidates.append(t)

    non_title = [c for c in candidates if not goals._is_quest_title_only_line(c)]
    selected = non_title[0] if non_title else (candidates[0] if candidates else "")
    return {
        "signature": sig,
        "quests": quests,
        "ocr_lines": [str(r.get("text") or "").strip() for r in rows if str(r.get("text") or "").strip()],
        "top_zone": top_zone,
        "top_quest": top_quest,
        "selected_text": selected,
    }


def _collect_excluded_heldouts(root: Path) -> Tuple[Set[str], Set[str], Dict[str, int]]:
    excluded_hashes: Set[str] = set()
    excluded_sessions: Set[str] = set()
    counts = {"vision_exam_hashes": 0, "vision_exam_v2_hashes": 0, "excluded_sessions": 0}
    try:
        if (root / "vision_exam").is_dir():
            h1 = vision_exam.excluded(root)
            excluded_hashes.update(h1)
            counts["vision_exam_hashes"] = len(h1)
            idx_path = root / "vision_exam" / "index.json"
            if idx_path.is_file():
                idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
                for name in idx_data.get("validation_sessions") or []:
                    excluded_sessions.add(str(name).casefold())
    except Exception:
        pass
    try:
        if (root / "vision_exam_v2").is_dir():
            h2 = vision_exam_v2.excluded(root)
            excluded_hashes.update(h2)
            counts["vision_exam_v2_hashes"] = len(h2)
            sel_path = root / "vision_exam_v2" / "selection.json"
            if sel_path.is_file():
                sel_data = json.loads(sel_path.read_text(encoding="utf-8"))
                for part in (sel_data.get("state") or {}).get("parts") or []:
                    sess = str(part.get("session") or "").strip()
                    if sess:
                        excluded_sessions.add(sess.casefold())
    except Exception:
        pass
    counts["excluded_sessions"] = len(excluded_sessions)
    return excluded_hashes, excluded_sessions, counts


def _is_quest_roi_unmasked(path: Path) -> bool:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return False
    crop = crop_quest_tracker_region(img)
    if crop is None or crop.size == 0:
        return False
    return bool(float(crop.std()) > 5.0 and float((crop > 5).mean()) > 0.15)


def _iter_root_sources(root: Path, extra_roots: Optional[Sequence[Path]] = None) -> List[Path]:
    roots: List[Path] = []
    seen: Set[str] = set()

    def add_path(p: Path) -> None:
        try:
            rp = p.resolve()
        except OSError:
            return
        key = str(rp).casefold()
        if key not in seen and rp.exists():
            seen.add(key)
            roots.append(rp)

    add_path(Path(root))
    if extra_roots is not None:
        for er in extra_roots:
            add_path(Path(er))
    else:
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        roaming_app = os.environ.get("APPDATA", "").strip()
        if local_app and roaming_app:
            default_training = (Path(local_app) / "Poe2Guide" / "training").resolve()
            if Path(root).resolve() == default_training:
                add_path(Path(roaming_app) / "Poe2Guide" / "play")
    return roots


def discover_real_recordings(
    root: Path,
    extra_roots: Optional[Sequence[Path]] = None,
    max_scan_per_source: int = 80,
) -> Dict[str, Any]:
    roots = _iter_root_sources(root, extra_roots=extra_roots)
    excluded_hashes: Set[str] = set()
    excluded_sessions: Set[str] = set()
    heldout_breakdown: Dict[str, int] = {
        "vision_exam_hashes": 0,
        "vision_exam_v2_hashes": 0,
        "excluded_sessions": 0,
    }
    for r in roots:
        eh, es, hc = _collect_excluded_heldouts(r)
        excluded_hashes.update(eh)
        excluded_sessions.update(es)
        for k, v in hc.items():
            heldout_breakdown[k] += v

    eligible_frames: List[Dict[str, Any]] = []
    excluded_frame_count = 0
    labeled_frames: List[Dict[str, Any]] = []
    source_counts: Dict[str, int] = {
        "flight_recorder": 0,
        "sessions": 0,
        "ui_recordings": 0,
        "screenshots": 0,
    }

    def inspect_candidate(
        img_path: Path,
        source_kind: str,
        source_name: str,
        zone: str = "",
        quest_label: Optional[str] = None,
    ) -> None:
        nonlocal excluded_frame_count
        if not img_path.is_file() or img_path.is_symlink():
            return
        if source_kind == "sessions" and source_name.casefold() in excluded_sessions:
            excluded_frame_count += 1
            return
        raw = img_path.read_bytes()
        digest = _sha256_bytes(raw)
        if digest in excluded_hashes:
            excluded_frame_count += 1
            return
        item = {
            "path": str(img_path),
            "sha256": digest,
            "source_kind": source_kind,
            "source_name": source_name,
            "zone": str(zone or "").strip(),
            "quest_label": quest_label,
        }
        eligible_frames.append(item)
        source_counts[source_kind] = source_counts.get(source_kind, 0) + 1
        if quest_label:
            labeled_frames.append(item)

    for r in roots:
        fr_dirs: List[Path] = []
        if r.name.casefold() == "flight_recorder":
            fr_dirs.append(r)
        elif (r / "flight_recorder").is_dir():
            fr_dirs.append(r / "flight_recorder")

        for fr in fr_dirs:
            clips = sorted(p for p in fr.iterdir() if p.is_dir() and not p.is_symlink())
            for clip in clips[:max_scan_per_source]:
                zone_hint = ""
                fjl = clip / "frames.jsonl"
                raw_files: List[Tuple[Path, str, Optional[str]]] = []
                if fjl.is_file():
                    for line in fjl.read_text(encoding="utf-8", errors="ignore").splitlines():
                        try:
                            row = json.loads(line)
                        except ValueError:
                            continue
                        if not isinstance(row, dict):
                            continue
                        z = str(row.get("zone") or row.get("currentZone") or zone_hint).strip()
                        if z:
                            zone_hint = z
                        rf = row.get("rawFile")
                        ql = row.get("quest_label")
                        if isinstance(rf, str) and rf and Path(rf).name == rf:
                            p = clip / rf
                            if p.is_file():
                                raw_files.append((p, z, str(ql).strip() if isinstance(ql, str) and ql.strip() else None))
                                break
                if not raw_files:
                    jpgs = sorted(clip.glob("*_raw.jpg"))
                    if jpgs:
                        raw_files.append((jpgs[0], zone_hint, None))
                for p, z, ql in raw_files[:1]:
                    inspect_candidate(p, "flight_recorder", clip.name, zone=z, quest_label=ql)

        sess_root = r / "sessions"
        if sess_root.is_dir():
            sess_dirs = sorted(p for p in sess_root.iterdir() if p.is_dir() and not p.is_symlink())
            stride = max(1, len(sess_dirs) // max(1, max_scan_per_source))
            sampled_sess = sess_dirs[::stride][:max_scan_per_source]
            for sdir in sampled_sess:
                if sdir.name.casefold() in excluded_sessions:
                    excluded_frame_count += 1
                    continue
                frames_dir = sdir / "frames"
                if not frames_dir.is_dir():
                    continue
                mf = sdir / "manifest.jsonl"
                checked = 0
                if mf.is_file():
                    for line in mf.read_text(encoding="utf-8", errors="ignore").splitlines():
                        try:
                            row = json.loads(line)
                        except ValueError:
                            continue
                        if not isinstance(row, dict):
                            continue
                        frame_rel = str(row.get("frame") or "").replace("\\", "/")
                        parts = frame_rel.split("/")
                        if len(parts) == 2 and parts[0] == "frames":
                            img_p = frames_dir / parts[1]
                            if img_p.is_file():
                                ql = row.get("quest_label")
                                inspect_candidate(
                                    img_p,
                                    "sessions",
                                    sdir.name,
                                    zone=str(row.get("zone") or ""),
                                    quest_label=str(ql).strip() if isinstance(ql, str) and ql.strip() else None,
                                )
                                checked += 1
                                if checked >= 2:
                                    break
                if checked == 0:
                    jpgs = sorted(frames_dir.glob("*.jpg"))
                    if jpgs:
                        inspect_candidate(jpgs[0], "sessions", sdir.name)

        ui_root = r / "ui_recordings"
        if ui_root.is_dir():
            ui_dirs = sorted(p for p in ui_root.iterdir() if p.is_dir() and not p.is_symlink())
            stride = max(1, len(ui_dirs) // max(1, max_scan_per_source // 2))
            for udir in ui_dirs[::stride][: max(1, max_scan_per_source // 2)]:
                frames_dir = udir / "frames"
                if frames_dir.is_dir():
                    jpgs = sorted(frames_dir.glob("*.jpg"))
                    if jpgs:
                        inspect_candidate(jpgs[0], "ui_recordings", udir.name)

        shots_root = r / "screenshots"
        if shots_root.is_dir():
            shots = sorted(shots_root.glob("*.jpg"))
            stride = max(1, len(shots) // max(1, max_scan_per_source // 2))
            for sp in shots[::stride][: max(1, max_scan_per_source // 2)]:
                inspect_candidate(sp, "screenshots", sp.stem)

    return {
        "scanned_roots": [str(r) for r in roots],
        "excluded_hashes": excluded_hashes,
        "excluded_sessions": excluded_sessions,
        "heldout_breakdown": heldout_breakdown,
        "excluded_frame_count": excluded_frame_count,
        "eligible_frames": eligible_frames,
        "labeled_frame_count": len(labeled_frames),
        "labeled_frames": labeled_frames,
        "source_counts": source_counts,
    }


def _compute_abstain_f1(y_true_abstain: Sequence[bool], y_pred_abstain: Sequence[bool]) -> Dict[str, float]:
    tp = sum(1 for t, p in zip(y_true_abstain, y_pred_abstain) if t and p)
    fp = sum(1 for t, p in zip(y_true_abstain, y_pred_abstain) if not t and p)
    fn = sum(1 for t, p in zip(y_true_abstain, y_pred_abstain) if t and not p)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "abstain_precision": round(precision, 4),
        "abstain_recall": round(recall, 4),
        "abstain_f1": round(f1, 4),
        "abstain_tp": tp,
        "abstain_fp": fp,
        "abstain_fn": fn,
    }


def _score_predictions(
    items: Sequence[Dict[str, Any]],
    preds: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    total = len(items)
    if total == 0:
        return {"total": 0}
    pos_total = 0
    top1_hits = 0
    top3_hits = 0
    mrr_sum = 0.0
    hop_total = 0
    hop_hits = 0
    overall_hits = 0
    y_true_abs: List[bool] = []
    y_pred_abs: List[bool] = []
    by_subset: Dict[str, Dict[str, int]] = {}

    for item, pred in zip(items, preds):
        sub = by_subset.setdefault(item.get("subset", "unknown"), {"total": 0, "correct": 0})
        sub["total"] += 1
        true_abs = bool(item["abstain"])
        pred_abs = bool(pred["abstained"])
        y_true_abs.append(true_abs)
        y_pred_abs.append(pred_abs)

        if true_abs:
            if pred_abs:
                overall_hits += 1
                sub["correct"] += 1
        else:
            pos_total += 1
            true_dest = item["destination"]
            ranked = [r["destination"] for r in pred.get("top_candidates", [])]
            if not pred_abs and pred["predicted_destination"] == true_dest:
                top1_hits += 1
                overall_hits += 1
                sub["correct"] += 1
            if true_dest in ranked[:3]:
                top3_hits += 1
            if true_dest in ranked:
                mrr_sum += 1.0 / float(ranked.index(true_dest) + 1)

            if item.get("expected_hops") is not None:
                hop_total += 1
                if (
                    not pred_abs
                    and pred["predicted_destination"] == true_dest
                    and pred["next_hop"] == item["expected_next_hop"]
                    and bool(pred["on_target"]) == bool(item["expected_on_target"])
                ):
                    hop_hits += 1

    abstain_stats = _compute_abstain_f1(y_true_abs, y_pred_abs)
    subset_acc = {
        k: {
            "total": v["total"],
            "correct": v["correct"],
            "accuracy": round(v["correct"] / max(1, v["total"]), 4),
        }
        for k, v in sorted(by_subset.items())
    }
    return {
        "total": total,
        "destination_items": pos_total,
        "abstain_items": total - pos_total,
        "overall_acc": round(overall_hits / total, 4),
        "destination_top1_acc": round(top1_hits / max(1, pos_total), 4),
        "destination_top3_acc": round(top3_hits / max(1, pos_total), 4),
        "destination_mrr": round(mrr_sum / max(1, pos_total), 4),
        "next_hop_acc": round(hop_hits / max(1, hop_total), 4),
        **abstain_stats,
        "by_subset": subset_acc,
    }


def predict_rule_baseline(
    text: str,
    current_area: str,
    knowledge: Dict[str, Any],
) -> Dict[str, Any]:
    raw = str(text or "").strip()
    if not raw or goals._is_quest_title_only_line(raw):
        return {
            "abstained": True,
            "predicted_destination": None,
            "next_hop": None,
            "on_target": False,
            "top_candidates": [],
            "reason": "title_or_empty",
        }
    if any(sep in raw for sep in (" 또는 ", " 혹은 ", " / ")):
        return {
            "abstained": True,
            "predicted_destination": None,
            "next_hop": None,
            "on_target": False,
            "top_candidates": [],
            "reason": "ambiguous_separator",
        }
    dest = goals._destination(raw)
    if not dest:
        obs = goals._extract_quest_observation(raw, current_area)
        if obs["is_valid"]:
            cand = resolve_area(obs["target_norm"], knowledge)
            if cand:
                dest = cand
    if not dest:
        return {
            "abstained": True,
            "predicted_destination": None,
            "next_hop": None,
            "on_target": False,
            "top_candidates": [],
            "reason": "no_rule_match",
        }
    canon = resolve_area(dest, knowledge)
    if not canon:
        return {
            "abstained": True,
            "predicted_destination": None,
            "next_hop": None,
            "on_target": False,
            "top_candidates": [],
            "reason": "unknown_zone",
        }
    route = compute_next_hop(current_area, canon, knowledge)
    return {
        "abstained": False,
        "predicted_destination": canon,
        "next_hop": route["next_hop"],
        "on_target": route["on_target"],
        "shortest_path": route["shortest_path"],
        "top_candidates": [{"destination": canon, "score": 1.0}],
        "reason": "rule_match",
    }


def _evaluate_model_raw(
    model: QuestRetrievalNet,
    items: Sequence[Dict[str, Any]],
    knowledge: Dict[str, Any],
    device: torch.device,
    batch_size: int = 64,
    preencoded: Optional[Sequence[Tuple[List[int], List[int], List[int], List[float]]]] = None,
) -> List[Dict[str, Any]]:
    model.eval()
    c_seq, c_mask, c_ng, c_off, c_tail, c_toff, _ = encode_batch(knowledge["descriptors"], device)
    encoded_all = preencoded if preencoded is not None else [_preencode_text(b["text"]) for b in items]
    outputs: List[Dict[str, Any]] = []
    with torch.no_grad():
        cand_vecs = model.encode_candidates(c_seq, c_mask, c_ng, c_off, c_tail, c_toff)
        for i in range(0, len(items), batch_size):
            batch_enc = encoded_all[i : i + batch_size]
            q_seq, q_mask, q_ng, q_off, q_tail, q_toff, q_stats = _collate_preencoded(batch_enc, device)
            full_logits, dest_logits = model(q_seq, q_mask, q_ng, q_off, q_tail, q_toff, q_stats, cand_vecs)
            full_probs = torch.softmax(full_logits, dim=1).cpu().numpy()
            dest_np = dest_logits.cpu().numpy()
            full_np = full_logits.cpu().numpy()
            for j in range(len(batch_enc)):
                abstain_prob = float(full_probs[j, 0])
                order = np.argsort(-dest_np[j])
                top_idx = int(order[0])
                second_idx = int(order[1]) if len(order) > 1 else top_idx
                top_prob = float(full_probs[j, top_idx + 1])
                margin = float(dest_np[j, top_idx] - dest_np[j, second_idx])
                abstain_gap = float(dest_np[j, top_idx] - full_np[j, 0])
                ranked = [
                    {
                        "destination": knowledge["zones"][int(k)],
                        "score": round(float(full_probs[j, int(k) + 1]), 4),
                        "logit": round(float(dest_np[j, int(k)]), 4),
                    }
                    for k in order[:5]
                ]
                outputs.append(
                    {
                        "top_destination": knowledge["zones"][top_idx],
                        "top_prob": top_prob,
                        "abstain_prob": abstain_prob,
                        "margin": margin,
                        "abstain_gap": abstain_gap,
                        "argmax_class": int(np.argmax(full_np[j])),
                        "top_candidates": ranked,
                    }
                )
    return outputs


def _apply_thresholds(
    raw_preds: Sequence[Dict[str, Any]],
    items: Sequence[Dict[str, Any]],
    knowledge: Dict[str, Any],
    min_prob: float,
    min_margin: float,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for raw, item in zip(raw_preds, items):
        abstained = bool(
            raw["argmax_class"] == 0
            or raw["top_prob"] < min_prob
            or raw["margin"] < min_margin
        )
        if abstained:
            results.append(
                {
                    "abstained": True,
                    "predicted_destination": None,
                    "next_hop": None,
                    "on_target": False,
                    "shortest_path": [],
                    "confidence": round(float(raw["abstain_prob"]), 4),
                    "top_prob": round(float(raw["top_prob"]), 4),
                    "margin": round(float(raw["margin"]), 4),
                    "top_candidates": raw["top_candidates"][:3],
                }
            )
        else:
            dest = raw["top_destination"]
            route = compute_next_hop(item.get("current_area", ""), dest, knowledge)
            results.append(
                {
                    "abstained": False,
                    "predicted_destination": dest,
                    "next_hop": route["next_hop"],
                    "on_target": route["on_target"],
                    "shortest_path": route["shortest_path"],
                    "confidence": round(float(raw["top_prob"]), 4),
                    "top_prob": round(float(raw["top_prob"]), 4),
                    "margin": round(float(raw["margin"]), 4),
                    "top_candidates": raw["top_candidates"][:3],
                }
            )
    return results


def _calibrate_thresholds(
    raw_val: Sequence[Dict[str, Any]],
    val_items: Sequence[Dict[str, Any]],
    knowledge: Dict[str, Any],
) -> Tuple[float, float, Dict[str, Any]]:
    best_score = -1.0
    best_pair = (0.45, 0.5)
    best_metrics: Dict[str, Any] = {}
    for min_prob in (0.35, 0.45, 0.55, 0.65):
        for min_margin in (0.2, 0.6, 1.0, 1.4):
            preds = _apply_thresholds(raw_val, val_items, knowledge, min_prob, min_margin)
            metrics = _score_predictions(val_items, preds)
            score = 0.55 * metrics["overall_acc"] + 0.45 * metrics["abstain_f1"]
            if score > best_score:
                best_score = score
                best_pair = (min_prob, min_margin)
                best_metrics = metrics
    return best_pair[0], best_pair[1], best_metrics


def train_quest_model(
    train_items: Sequence[Dict[str, Any]],
    val_items: Sequence[Dict[str, Any]],
    knowledge: Dict[str, Any],
    device: str = "cpu",
    epochs: int = 24,
    batch_size: int = 48,
    lr: float = 2.5e-3,
    seed: int = 42,
) -> Dict[str, Any]:
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    torch_device = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model = QuestRetrievalNet(num_destinations=len(knowledge["zones"]), embed_dim=128, dropout=0.15).to(torch_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    c_seq, c_mask, c_ng, c_off, c_tail, c_toff, _ = encode_batch(knowledge["descriptors"], torch_device)
    best_state = None
    best_val_score = -1.0
    history: List[Dict[str, float]] = []

    train_encoded = [_preencode_text(b["text"]) for b in train_items]
    train_labels = [int(b["label"]) for b in train_items]
    val_encoded = [_preencode_text(b["text"]) for b in val_items]
    indices = list(range(len(train_items)))
    rng = random.Random(seed)

    for epoch in range(1, epochs + 1):
        model.train()
        rng.shuffle(indices)
        total_loss = 0.0
        steps = 0
        for i in range(0, len(indices), batch_size):
            batch_idx = indices[i : i + batch_size]
            batch_enc = [train_encoded[k] for k in batch_idx]
            labels = torch.tensor([train_labels[k] for k in batch_idx], dtype=torch.long, device=torch_device)
            q_seq, q_mask, q_ng, q_off, q_tail, q_toff, q_stats = _collate_preencoded(batch_enc, torch_device)

            optimizer.zero_grad(set_to_none=True)
            cand_vecs = model.encode_candidates(c_seq, c_mask, c_ng, c_off, c_tail, c_toff)
            full_logits, dest_logits = model(q_seq, q_mask, q_ng, q_off, q_tail, q_toff, q_stats, cand_vecs)
            ce_loss = F.cross_entropy(full_logits, labels, label_smoothing=0.03)

            pos_mask = labels > 0
            rank_loss = torch.tensor(0.0, device=torch_device)
            if pos_mask.any():
                pos_dest_logits = dest_logits[pos_mask]
                pos_targets = labels[pos_mask] - 1
                pos_scores = pos_dest_logits.gather(1, pos_targets.unsqueeze(1)).squeeze(1)
                masked_neg = pos_dest_logits.clone()
                masked_neg.scatter_(1, pos_targets.unsqueeze(1), -1e4)
                hard_neg = masked_neg.max(dim=1).values
                abstain_pos = full_logits[pos_mask, 0]
                rank_loss = (
                    F.relu(1.5 - (pos_scores - hard_neg)).mean()
                    + 0.7 * F.relu(1.0 - (pos_scores - abstain_pos)).mean()
                )

            abs_mask = labels == 0
            abs_loss = torch.tensor(0.0, device=torch_device)
            if abs_mask.any():
                max_dest = dest_logits[abs_mask].max(dim=1).values
                abs_scores = full_logits[abs_mask, 0]
                abs_loss = F.relu(1.2 - (abs_scores - max_dest)).mean()

            loss = ce_loss + 0.5 * rank_loss + 0.35 * abs_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1

        scheduler.step()
        avg_loss = total_loss / max(1, steps)
        raw_val = _evaluate_model_raw(model, val_items, knowledge, torch_device, preencoded=val_encoded)
        val_preds = _apply_thresholds(raw_val, val_items, knowledge, min_prob=0.40, min_margin=0.4)
        val_metrics = _score_predictions(val_items, val_preds)
        val_score = 0.6 * val_metrics["overall_acc"] + 0.4 * val_metrics["abstain_f1"]
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": round(avg_loss, 4),
                "val_overall_acc": val_metrics["overall_acc"],
                "val_abstain_f1": val_metrics["abstain_f1"],
            }
        )
        if val_score >= best_val_score:
            best_val_score = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(torch_device)
    raw_val_best = _evaluate_model_raw(model, val_items, knowledge, torch_device, preencoded=val_encoded)
    min_prob, min_margin, cal_metrics = _calibrate_thresholds(raw_val_best, val_items, knowledge)

    return {
        "model": model,
        "min_prob": float(min_prob),
        "min_margin": float(min_margin),
        "val_metrics": cal_metrics,
        "history": history,
    }


def save_checkpoint(
    path: Path,
    model: QuestRetrievalNet,
    knowledge: Dict[str, Any],
    min_prob: float,
    min_margin: float,
    exam_id: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "exam_id": exam_id,
        "zones": list(knowledge["zones"]),
        "descriptors": list(knowledge["descriptors"]),
        "embed_dim": model.embed_dim,
        "min_prob": float(min_prob),
        "min_margin": float(min_margin),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(payload, str(path))


def load_checkpoint(path: Path, device: str = "cpu") -> Dict[str, Any]:
    torch_device = torch.device(device)
    payload = torch.load(str(path), map_location=torch_device, weights_only=True)
    knowledge = load_zone_knowledge()
    model = QuestRetrievalNet(
        num_destinations=len(payload["zones"]),
        embed_dim=int(payload.get("embed_dim", 128)),
    ).to(torch_device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return {
        "model": model,
        "zones": list(payload["zones"]),
        "descriptors": list(payload["descriptors"]),
        "min_prob": float(payload["min_prob"]),
        "min_margin": float(payload["min_margin"]),
        "exam_id": str(payload.get("exam_id", "")),
        "knowledge": knowledge,
        "device": torch_device,
    }


def predict_objective(
    bundle: Dict[str, Any],
    objective_text: str,
    current_area: str = "",
) -> Dict[str, Any]:
    item = {"text": str(objective_text or "").strip(), "current_area": str(current_area or "").strip()}
    raw = _evaluate_model_raw(bundle["model"], [item], bundle["knowledge"], bundle["device"], batch_size=1)
    pred = _apply_thresholds(raw, [item], bundle["knowledge"], bundle["min_prob"], bundle["min_margin"])[0]
    pred["input_text"] = item["text"]
    pred["current_area"] = resolve_area(current_area, bundle["knowledge"]) or item["current_area"]
    return pred


def _char_error_rate(reference: str, hypothesis: str) -> float:
    ref = goals.normalize_ko_text(reference)
    hyp = goals.normalize_ko_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    m, n = len(ref), len(hyp)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return min(1.0, dp[n] / float(m))


def evaluate_rendered_ocr_exam(
    bundle: Dict[str, Any],
    rendered_items: Sequence[Dict[str, Any]],
    ocr_engine: Optional[goals.PersistentWinRtOcr] = None,
    ocr_fn: Optional[Callable[[np.ndarray], List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    own = ocr_engine is None and ocr_fn is None
    engine = ocr_engine or (goals.PersistentWinRtOcr("ko") if ocr_fn is None else None)
    try:
        preds: List[Dict[str, Any]] = []
        samples: List[Dict[str, Any]] = []
        cer_list: List[float] = []
        non_empty_ocr = 0
        for idx, item in enumerate(rendered_items):
            frame = render_quest_tracker_frame(
                title=item.get("title", ""),
                objective=item.get("objective", ""),
                seed=int(item.get("render_seed", idx)),
                resolution=tuple(item.get("resolution", (1280, 720))),
            )
            read = read_quest_tracker_frame(
                frame,
                ocr_engine=engine,
                ocr_fn=ocr_fn,
                use_tracker_extractor=(ocr_fn is None and idx == 0),
            )
            ocr_text = read["selected_text"]
            if ocr_text:
                non_empty_ocr += 1
            cer = _char_error_rate(item["text"], ocr_text)
            cer_list.append(cer)
            pred = predict_objective(bundle, ocr_text, current_area=item.get("current_area", ""))
            preds.append(pred)
            samples.append(
                {
                    "expected_text": item["text"],
                    "ocr_text": ocr_text,
                    "ocr_cer": round(cer, 4),
                    "expected_destination": item["destination"],
                    "expected_abstain": bool(item["abstain"]),
                    "predicted_destination": pred["predicted_destination"],
                    "abstained": bool(pred["abstained"]),
                    "current_area": item.get("current_area", ""),
                    "expected_next_hop": item.get("expected_next_hop"),
                    "predicted_next_hop": pred["next_hop"],
                    "confidence": pred["confidence"],
                }
            )
    finally:
        if own and engine is not None:
            engine.close()

    metrics = _score_predictions(rendered_items, preds)
    metrics["source"] = "synthetic_rendered_ocr"
    metrics["ocr_non_empty_rate"] = round(non_empty_ocr / max(1, len(rendered_items)), 4)
    metrics["mean_ocr_cer"] = round(float(np.mean(cer_list)) if cer_list else 0.0, 4)
    metrics["samples"] = samples[:12]
    return metrics


def evaluate_real_recordings(
    bundle: Dict[str, Any],
    inventory: Dict[str, Any],
    ocr_engine: Optional[goals.PersistentWinRtOcr] = None,
    ocr_fn: Optional[Callable[[np.ndarray], List[Dict[str, Any]]]] = None,
    real_ocr_limit: int = 12,
) -> Dict[str, Any]:
    eligible = list(inventory["eligible_frames"])
    by_kind: Dict[str, List[Dict[str, Any]]] = {}
    for item in eligible:
        by_kind.setdefault(item["source_kind"], []).append(item)

    selected: List[Dict[str, Any]] = []
    if real_ocr_limit > 0:
        priority = ("flight_recorder", "screenshots", "sessions", "ui_recordings")
        per_bucket = max(1, math.ceil(real_ocr_limit / max(1, sum(1 for k in priority if by_kind.get(k)))))
        for kind in priority:
            items = by_kind.get(kind, [])
            if not items:
                continue
            stride = max(1, len(items) // per_bucket)
            for cand in items[::stride]:
                if len(selected) >= real_ocr_limit:
                    break
                if _is_quest_roi_unmasked(Path(cand["path"])):
                    selected.append(cand)
            if len(selected) >= real_ocr_limit:
                break

    own = ocr_engine is None and ocr_fn is None and bool(selected)
    engine = ocr_engine or (goals.PersistentWinRtOcr("ko") if (ocr_fn is None and selected) else None)
    unlabeled_samples: List[Dict[str, Any]] = []
    labeled_items: List[Dict[str, Any]] = []
    labeled_preds: List[Dict[str, Any]] = []
    unmasked_checked = 0
    ocr_with_text = 0
    predicted_dest_count = 0
    abstained_count = 0

    try:
        for cand in selected:
            img = cv2.imread(cand["path"], cv2.IMREAD_COLOR)
            if img is None:
                continue
            unmasked_checked += 1
            read = read_quest_tracker_frame(img, ocr_engine=engine, ocr_fn=ocr_fn)
            ocr_text = read["selected_text"]
            if ocr_text:
                ocr_with_text += 1
            area = cand.get("zone") or read.get("top_zone") or ""
            pred = predict_objective(bundle, ocr_text, current_area=area)
            if pred["abstained"]:
                abstained_count += 1
            else:
                predicted_dest_count += 1
            sample_row = {
                "source_kind": cand["source_kind"],
                "source_name": cand["source_name"],
                "file": Path(cand["path"]).name,
                "ocr_lines": read["ocr_lines"][:6],
                "selected_text": ocr_text,
                "current_area": pred["current_area"],
                "predicted_destination": pred["predicted_destination"],
                "abstained": pred["abstained"],
                "next_hop": pred["next_hop"],
                "confidence": pred["confidence"],
                "top3": pred["top_candidates"][:3],
            }
            unlabeled_samples.append(sample_row)
            if cand.get("quest_label"):
                dest = resolve_area(cand["quest_label"], bundle["knowledge"]) or None
                rec = _make_record(ocr_text, dest, area, "real_labeled", bundle["knowledge"])
                labeled_items.append(rec)
                labeled_preds.append(pred)
    finally:
        if own and engine is not None:
            engine.close()

    labeled_metrics = _score_predictions(labeled_items, labeled_preds) if labeled_items else None
    return {
        "source": "real_unlabeled_ocr_inference" if not labeled_items else "real_labeled_and_unlabeled_ocr",
        "scanned_roots": inventory["scanned_roots"],
        "source_counts": inventory["source_counts"],
        "eligible_frame_count": len(eligible),
        "excluded_fixed_heldout_frame_count": inventory["excluded_frame_count"],
        "excluded_fixed_heldout_breakdown": inventory["heldout_breakdown"],
        "labeled_frame_count": inventory["labeled_frame_count"],
        "labeled_eval_available": bool(labeled_items),
        "real_labeled_metrics": labeled_metrics,
        "unmasked_frames_inspected": unmasked_checked,
        "real_ocr_non_empty_count": ocr_with_text,
        "real_predicted_destination_count": predicted_dest_count,
        "real_abstained_count": abstained_count,
        "unlabeled_inference_samples": unlabeled_samples,
    }


def _assert_json_safe(obj: Any) -> Any:
    encoded = json.dumps(obj, ensure_ascii=False, allow_nan=False)
    return json.loads(encoded)


def run(
    root: Path,
    out: Path,
    device: str = "cpu",
    *,
    extra_roots: Optional[Sequence[Path]] = None,
    epochs: int = 26,
    seed: int = 42,
    ocr_fn: Optional[Callable[[np.ndarray], List[Dict[str, Any]]]] = None,
    rendered_exam_limit: Optional[int] = None,
    real_ocr_limit: int = 12,
) -> Dict[str, Any]:
    root = Path(root)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    knowledge = load_zone_knowledge()
    splits = build_datasets(knowledge, seed=seed)
    train_items = splits["train"]
    val_items = splits["val"]
    heldout_exam = splits["heldout_exam"]
    rendered_exam = splits["rendered_ocr_exam"]
    if rendered_exam_limit is not None:
        rendered_exam = rendered_exam[: max(0, int(rendered_exam_limit))]

    train_texts = {ex["text"] for ex in train_items}
    val_texts = {ex["text"] for ex in val_items}
    exam_texts = {ex["text"] for ex in heldout_exam}
    rendered_texts = {ex["text"] for ex in rendered_exam}
    overlap = len(train_texts & (exam_texts | rendered_texts))
    if overlap != 0:
        raise RuntimeError(f"Detected train/exam text leakage: {overlap}")

    exam_id = compute_exam_id(heldout_exam, rendered_exam)
    exam_manifest_path = out / "exam_manifest.json"
    exam_manifest = {
        "version": 1,
        "exam_id": exam_id,
        "heldout_text_count": len(heldout_exam),
        "rendered_ocr_count": len(rendered_exam),
        "heldout_exam": heldout_exam,
        "rendered_ocr_exam": rendered_exam,
    }
    exam_manifest_path.write_text(
        json.dumps(exam_manifest, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    inventory = discover_real_recordings(root, extra_roots=extra_roots)
    trained = train_quest_model(
        train_items=train_items,
        val_items=val_items,
        knowledge=knowledge,
        device=device,
        epochs=epochs,
        seed=seed,
    )

    model_path = out / "model.pt"
    save_checkpoint(
        path=model_path,
        model=trained["model"],
        knowledge=knowledge,
        min_prob=trained["min_prob"],
        min_margin=trained["min_margin"],
        exam_id=exam_id,
    )
    bundle = load_checkpoint(model_path, device=device)

    raw_exam = _evaluate_model_raw(bundle["model"], heldout_exam, knowledge, bundle["device"])
    neural_exam_preds = _apply_thresholds(raw_exam, heldout_exam, knowledge, bundle["min_prob"], bundle["min_margin"])
    neural_exam_metrics = _score_predictions(heldout_exam, neural_exam_preds)
    rule_exam_preds = [predict_rule_baseline(ex["text"], ex["current_area"], knowledge) for ex in heldout_exam]
    rule_exam_metrics = _score_predictions(heldout_exam, rule_exam_preds)

    shared_ocr = goals.PersistentWinRtOcr("ko") if (ocr_fn is None and (rendered_exam or real_ocr_limit > 0)) else None
    try:
        rendered_metrics = evaluate_rendered_ocr_exam(
            bundle=bundle,
            rendered_items=rendered_exam,
            ocr_engine=shared_ocr,
            ocr_fn=ocr_fn,
        )
        real_report = evaluate_real_recordings(
            bundle=bundle,
            inventory=inventory,
            ocr_engine=shared_ocr,
            ocr_fn=ocr_fn,
            real_ocr_limit=real_ocr_limit,
        )
    finally:
        if shared_ocr is not None:
            shared_ocr.close()

    summary = _assert_json_safe(
        {
            "status": "ok",
            "device": str(bundle["device"]),
            "exam_id": exam_id,
            "artifacts": {
                "model": str(model_path),
                "report": str(out / "report.json"),
                "exam_manifest": str(exam_manifest_path),
            },
            "knowledge": {
                "zone_count": len(knowledge["zones"]),
                "graph_edge_count": sum(len(v) for v in knowledge["graph"].values()) // 2,
            },
            "training": {
                "source": "synthetic_guide_and_ocr_augmented",
                "train_samples": len(train_items),
                "val_samples": len(val_items),
                "epochs": epochs,
                "final_train_loss": trained["history"][-1]["train_loss"] if trained["history"] else None,
                "calibrated_min_prob": trained["min_prob"],
                "calibrated_min_margin": trained["min_margin"],
                "val_metrics": trained["val_metrics"],
            },
            "leakage_check": {
                "train_exam_overlap": overlap,
                "train_val_overlap": len(train_texts & val_texts),
                "excluded_fixed_vision_exam_hashes": inventory["heldout_breakdown"]["vision_exam_hashes"],
                "excluded_fixed_vision_exam_v2_hashes": inventory["heldout_breakdown"]["vision_exam_v2_hashes"],
                "excluded_fixed_heldout_frames_skipped": inventory["excluded_frame_count"],
                "used_fixed_heldouts_for_training": False,
            },
            "heldout_text_exam": {
                "source": "synthetic_guide_and_ocr_text_heldout",
                "neural": neural_exam_metrics,
                "rule_baseline": rule_exam_metrics,
            },
            "synthetic_rendered_ocr_exam": rendered_metrics,
            "real_recordings": real_report,
            "limitations": (
                "Real game recordings in flight_recorder and training/sessions currently have no ground-truth "
                "Korean quest-objective labels, so supervised training and quantitative accuracy exams use "
                "guide-derived Korean objectives, heldout OCR-corrupted texts, and locally rendered Korean "
                "quest tracker crops with local WinRT OCR. Real unmasked recordings are verified separately "
                "via local WinRT OCR + neural inference without fabricating ground-truth labels."
            ),
        }
    )

    (out / "report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--extra-root", type=Path, action="append", default=None)
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--rendered-limit", type=int, default=None)
    parser.add_argument("--real-limit", type=int, default=12)
    args = parser.parse_args(argv)

    summary = run(
        root=args.root,
        out=args.out,
        device=args.device,
        extra_roots=args.extra_root,
        epochs=args.epochs,
        rendered_exam_limit=args.rendered_limit,
        real_ocr_limit=args.real_limit,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
