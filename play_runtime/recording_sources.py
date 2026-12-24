"""Unified adapter to stage ui_recordings, town_recordings, and activity_recordings
into standard vision_policy sessions/ format without duplicating image bytes.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence

EXTRA_RECORDING_SOURCES: tuple[str, ...] = (
    "ui_recordings",
    "town_recordings",
    "activity_recordings",
)

DEFAULT_MAX_FRAMES_PER_SESSION = 500


def normalize_manifest_row(row: Mapping[str, Any], *, source_kind: str) -> dict[str, Any] | None:
    if not isinstance(row, Mapping):
        return None
    frame = row.get("frame")
    if not isinstance(frame, str) or not frame.strip():
        return None
    t_val = row.get("t")
    if isinstance(t_val, bool) or not isinstance(t_val, (int, float)):
        t_val = 0.0
    cursor = row.get("cursor")
    if isinstance(cursor, (list, tuple)) and len(cursor) == 2:
        try:
            cursor = [float(cursor[0]), float(cursor[1])]
        except Exception:
            cursor = None
    else:
        cursor = None

    raw_actions = row.get("actions")
    if raw_actions is None and source_kind == "ui_recordings":
        raw_actions = row.get("buttons")
    actions: list[str] = []
    if isinstance(raw_actions, (list, tuple)):
        for item in raw_actions:
            if isinstance(item, str) and item.strip():
                actions.append(item.strip())

    out: dict[str, Any] = {
        "frame": frame.replace("\\", "/"),
        "t": float(t_val),
        "actions": actions,
        "cursor": cursor,
        "source_kind": source_kind,
    }
    if "segment" in row:
        out["segment"] = row["segment"]
    if "zone" in row and row["zone"] is not None:
        out["zone"] = row["zone"]
    if "context" in row and row["context"] is not None:
        out["context"] = row["context"]
    return out


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def stage_extra_recordings(
    training_root: Path,
    out_sessions_dir: Path,
    *,
    sources: Sequence[str] = EXTRA_RECORDING_SOURCES,
    max_frames_per_session: int = DEFAULT_MAX_FRAMES_PER_SESSION,
) -> dict[str, Any]:
    """Convert ui/town/activity recordings into standard sessions/ folders (hardlinked frames)."""
    training_root = Path(training_root)
    out_sessions_dir = Path(out_sessions_dir)
    out_sessions_dir.mkdir(parents=True, exist_ok=True)
    chunk_limit = max(1, int(max_frames_per_session))

    by_source: dict[str, dict[str, int]] = {}
    total_frames = 0
    total_staged = 0

    for source in sources:
        src_root = training_root / source
        stats = {"raw_dirs": 0, "staged_sessions": 0, "frames": 0, "skipped_frames": 0}
        by_source[source] = stats
        if not src_root.is_dir():
            continue

        for rec_dir in sorted(src_root.iterdir()):
            if not rec_dir.is_dir():
                continue
            manifest_path = rec_dir / "manifest.jsonl"
            if not manifest_path.is_file():
                continue
            stats["raw_dirs"] += 1

            valid_rows: list[tuple[dict[str, Any], Path]] = []
            with manifest_path.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        raw = json.loads(line)
                    except Exception:
                        stats["skipped_frames"] += 1
                        continue
                    norm = normalize_manifest_row(raw, source_kind=source)
                    if norm is None:
                        stats["skipped_frames"] += 1
                        continue
                    src_img = rec_dir / norm["frame"]
                    if not src_img.is_file():
                        stats["skipped_frames"] += 1
                        continue
                    valid_rows.append((norm, src_img))

            if not valid_rows:
                continue

            prefix = source.split("_")[0]
            for chunk_idx in range(0, len(valid_rows), chunk_limit):
                chunk = valid_rows[chunk_idx : chunk_idx + chunk_limit]
                part_no = chunk_idx // chunk_limit
                session_name = (
                    f"{prefix}_{rec_dir.name}"
                    if len(valid_rows) <= chunk_limit
                    else f"{prefix}_{rec_dir.name}_p{part_no:03d}"
                )
                dst_dir = out_sessions_dir / session_name
                dst_dir.mkdir(parents=True, exist_ok=True)

                manifest_lines: list[str] = []
                for norm, src_img in chunk:
                    dst_img = dst_dir / norm["frame"]
                    _link_or_copy(src_img, dst_img)
                    manifest_lines.append(json.dumps(norm, ensure_ascii=False))

                manifest_file = dst_dir / "manifest.jsonl"
                manifest_text = "\n".join(manifest_lines) + "\n"
                if not manifest_file.is_file() or manifest_file.read_text("utf-8", errors="replace") != manifest_text:
                    manifest_file.write_text(manifest_text, encoding="utf-8")
                stats["staged_sessions"] += 1
                stats["frames"] += len(chunk)
                total_staged += 1
                total_frames += len(chunk)

    return {
        "training_root": str(training_root),
        "out_sessions_dir": str(out_sessions_dir),
        "total_staged_sessions": total_staged,
        "total_frames": total_frames,
        "by_source": by_source,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage ui/town/activity recordings into sessions/ format.")
    parser.add_argument(
        "--root",
        default=os.path.expandvars(r"%LOCALAPPDATA%\Poe2Guide\training"),
        help="Training root containing ui_recordings, town_recordings, activity_recordings",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output sessions directory (e.g. %%TEMP%%\\poe2_unified_train\\sessions)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=DEFAULT_MAX_FRAMES_PER_SESSION,
        help="Max frames per staged session chunk (splits huge activity_recordings)",
    )
    args = parser.parse_args(argv)
    summary = stage_extra_recordings(
        Path(args.root),
        Path(args.out),
        max_frames_per_session=args.max_frames,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
