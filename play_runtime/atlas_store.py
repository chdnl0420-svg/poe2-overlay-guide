import hashlib
import json
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np


class AtlasStore:
    VERSION = 1
    MAX_SIZE = 8192
    ARRAYS = ("walls", "baked_walls", "trail", "fog", "bridge_corridors")

    def __init__(self, root):
        self.root = Path(root) / "atlas_cache"

    def _path(self, zone, key):
        if not isinstance(zone, str) or not zone.strip():
            raise ValueError
        if not isinstance(key, str):
            raise ValueError
        area, separator, seed = key.rpartition("__")
        if not separator or not area.strip() or not seed.strip():
            raise ValueError
        identity = json.dumps(
            [zone, key], ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        return self.root / (hashlib.sha256(identity).hexdigest() + ".npz")

    @staticmethod
    def _json_default(value):
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        raise TypeError

    @staticmethod
    def _point(value, width, height):
        return (
            isinstance(value, (list, tuple))
            and len(value) == 2
            and all(type(v) in (int, float) for v in value)
            and 0 <= value[0] < width
            and 0 <= value[1] < height
        )

    def _validate(self, meta, zone, key):
        if not isinstance(meta, dict):
            raise ValueError
        if type(meta["version"]) is not int or meta["version"] != self.VERSION:
            raise ValueError
        if meta["zone"] != zone or meta["key"] != key:
            raise ValueError

        shape = meta["shape"]
        bounds = meta["bounds"]
        if not isinstance(shape, list) or len(shape) != 2:
            raise ValueError
        if not isinstance(bounds, list) or len(bounds) != 4:
            raise ValueError
        if any(type(v) is not int for v in shape + bounds):
            raise ValueError

        height, width = shape
        l, t, r, b = bounds
        if not (0 < width <= self.MAX_SIZE and 0 < height <= self.MAX_SIZE):
            raise ValueError
        if not (0 <= l < r <= width and 0 <= t < b <= height):
            raise ValueError
        if not self._point(meta["position"], width, height):
            raise ValueError
        if type(meta["frames"]) is not int or meta["frames"] < 0:
            raise ValueError
        if meta["goal"] is not None and not self._point(
            meta["goal"], width, height
        ):
            raise ValueError
        if meta["confirmed_stage_id"] is not None and type(
            meta["confirmed_stage_id"]
        ) not in (str, int):
            raise ValueError
        if not isinstance(meta["branches"], list):
            raise ValueError

        return height, width, l, t, r, b

    def _visited(self, atlas, point):
        if not self._point(point, *atlas.trail.shape[::-1]) or atlas.frames < 3:
            return False
        x, y = point
        l, t, r, b = atlas.bounds
        return (type(x) is int and type(y) is int and
                l+3 <= x < r-3 and t+3 <= y < b-3 and
                bool(np.all(atlas.trail[y-3:y+4, x-3:x+4] == 255)))

    def _audit_rows(self):
        # The logger retains three rotations. A malformed newer record makes
        # the resolution history ambiguous, so let the caller reject it.
        for suffix in ("", ".1", ".2", ".3"):
            path = self.root.parent / ("audit.jsonl" + suffix)
            if not path.exists():
                break
            for line in reversed(path.read_text(encoding="utf-8").splitlines()):
                if "boss" in line or "atlas_" in line:
                    yield json.loads(line)

    def audit_boss(self, zone, key, atlas, saved):
        from .tab_atlas import log_event

        def reject(reason):
            log_event("audit", "boss_recovery_skipped", zone=zone, instance=key, reason=reason)

        try:
            for row in self._audit_rows():
                event = row["event"]
                if event == "atlas_loaded" and (row.get("zone"), row.get("key")) != (zone, key):
                    return reject("atlas_changed")
                if event in ("boss_return_result", "boss_return_discarded", "boss_killed",
                             "atlas_expanded", "atlas_reset", "atlas_page_changed"):
                    return reject(event)
                if event == "shot_result" and row.get("bossFocus") and (
                        row.get("killLikely") or row.get("stage") == "kill_confirmed"):
                    return reject("kill")
                if event != "boss_return_saved":
                    continue
                if (row.get("zone"), row.get("instance")) != (zone, key):
                    return reject("instance_changed")
                stamp = datetime.fromisoformat(row["time"])
                seen = stamp.timestamp()
                if not stamp.tzinfo or not 0 <= time.time()-seen <= 3600:
                    return reject("expired")
                if not seen - 6 <= saved <= time.time() or not self._visited(atlas, row["point"]):
                    return reject("unverified_map")
                log_event("audit", "boss_recovery_pending", zone=zone, instance=key, point=row["point"])
                return zone, key, seen, tuple(row["point"])
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            return reject("invalid_audit")

    def save(self, zone, key, atlas):
        temporary = None
        try:
            path = self._path(zone, key)
            meta = {
                "version": self.VERSION,
                "zone": zone,
                "key": key,
                "bounds": list(atlas.bounds),
                "shape": list(atlas.walls.shape),
                "position": list(atlas.position),
                "frames": atlas.frames,
                "goal": list(atlas.goal) if atlas.goal is not None and not atlas.retrying else None,
                "boss": (atlas.encounter[2:] if atlas.encounter and
                         atlas.encounter[:2] == (zone, key) and not atlas.boss_search_until else None),
                "bossOutcome": "arrived" if atlas.boss_search_until else atlas.boss_outcome,
                "confirmed_stage_id": atlas.confirmed_stage_id,
                "branches": list(atlas.branches.stack),
            }
            encoded = json.dumps(
                meta,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
                default=self._json_default,
            )
            height, width, l, t, r, b = self._validate(
                json.loads(encoded), zone, key
            )

            arrays = {}
            for name in self.ARRAYS:
                array = getattr(atlas, name)
                if (
                    not isinstance(array, np.ndarray)
                    or array.dtype != np.uint8
                    or array.ndim != 2
                    or array.shape != (height, width)
                ):
                    return False
                arrays[name] = array[t:b, l:r].copy(order="C")

            self.root.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.root,
                prefix=path.stem + ".",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary = stream.name
                np.savez_compressed(
                    stream, metadata=np.array(encoded), **arrays
                )
                stream.flush()
                os.fsync(stream.fileno())

            os.replace(temporary, path)
            temporary = None
            return True
        except Exception:
            return False
        finally:
            if temporary is not None:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass

    def load(self, zone, key):
        try:
            from .tab_atlas import TabAtlas

            path = self._path(zone, key)
            with np.load(path, allow_pickle=False) as archive:
                expected = {"metadata", *self.ARRAYS}
                if len(archive.files) != len(expected) or set(archive.files) != expected:
                    return None

                metadata = archive["metadata"]
                if metadata.shape != () or metadata.dtype.kind != "U":
                    return None

                meta = json.loads(metadata.item())
                height, width, l, t, r, b = self._validate(meta, zone, key)
                crop_shape = (b - t, r - l)

                arrays = {}
                for name in self.ARRAYS:
                    array = archive[name]
                    if (
                        array.dtype != np.uint8
                        or array.ndim != 2
                        or array.shape != crop_shape
                    ):
                        return None
                    arrays[name] = array

            atlas = TabAtlas()
            for name in self.ARRAYS:
                target = np.zeros((height,width),np.uint8)
                setattr(atlas,name,target)
                if (
                    not isinstance(target, np.ndarray)
                    or target.dtype != np.uint8
                    or target.ndim != 2
                    or target.shape != (height, width)
                ):
                    return None

            for name, array in arrays.items():
                getattr(atlas, name)[t:b, l:r] = array

            atlas.bounds = (l, t, r, b)
            atlas.position = tuple(meta["position"])
            atlas.frames = meta["frames"]
            if "boss" not in meta:
                atlas.encounter = self.audit_boss(zone, key, atlas, path.stat().st_mtime)
            else:
                atlas.boss_outcome = meta.get("bossOutcome")
                boss = meta["boss"]
                if (isinstance(boss, list) and len(boss) == 2 and
                        type(boss[0]) in (int, float) and 0 <= time.time()-boss[0] <= 3600
                        and self._visited(atlas, boss[1]) and not atlas.boss_outcome):
                    atlas.encounter = zone, key, boss[0], tuple(boss[1])
            atlas.confirmed_stage_id = meta["confirmed_stage_id"]

            if meta["goal"] is not None and not (
                    atlas.encounter and tuple(meta["goal"]) == atlas.encounter[3]):
                atlas.set_destination(tuple(meta["goal"]), time.time(), "restored")

            if len(meta["branches"])>300 or not all(self._point(pt,width,height) for pt in meta["branches"]):
                return None
            atlas.branches.stack = [tuple(pt) for pt in meta["branches"]]
            atlas.proposal = None
            atlas.cache_restore = True
            atlas.aligned = False
            atlas.relocating = True
            return atlas
        except Exception:
            return None
