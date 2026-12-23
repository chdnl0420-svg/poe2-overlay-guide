import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from play_runtime import vision_exam_v2 as exam


def _record_session(root, name, *, count=40, events=(2, 10, 20, 35), evasion=None, cursor=None, segment=None):
    folder = root / "sessions" / name
    (folder / "frames").mkdir(parents=True, exist_ok=True)
    hashes = []
    with (folder / "manifest.jsonl").open("wb") as stream:
        for i in range(count):
            raw = f"{name}-frame-{i}".encode()
            hashes.append(hashlib.sha256(raw).hexdigest())
            frame = f"frames/{i}.jpg"
            (folder / frame).write_bytes(raw)
            actions = ["dodge"] if i in events else []
            row = dict(t=i / 10.0, actions=actions, frame=frame)
            if evasion and i in evasion:
                kind, action = evasion[i]
                row["actions"] = sorted(set(actions + [action]))
                row["evasion"] = dict(kind=kind, action=action)
            if cursor is not None:
                row["cursor"] = list(cursor)
            if segment is not None:
                row["segment"] = segment(i) if callable(segment) else segment
            stream.write(json.dumps(row, sort_keys=True).encode() + b"\n")
    return hashes


def _deny_reads(blocked_paths):
    blocked = {Path(p).resolve() for p in blocked_paths}
    orig_read_bytes = Path.read_bytes
    orig_open = Path.open

    def guarded_read_bytes(self, *args, **kwargs):
        if self.resolve() in blocked:
            raise PermissionError(13, "Permission denied", str(self))
        return orig_read_bytes(self, *args, **kwargs)

    def guarded_open(self, *args, **kwargs):
        if self.resolve() in blocked:
            raise PermissionError(13, "Permission denied", str(self))
        return orig_open(self, *args, **kwargs)

    return patch.object(Path, "read_bytes", guarded_read_bytes), patch.object(Path, "open", guarded_open)


class _DummyEncoder:
    device = "cpu"

    def parameters(self):
        yield self


class VisionExamV2RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.base = self.root / "vision_exam_v2"

    def _prepare_parts(self, count=2, *, evasion=None, cursor=(0.25, 0.75)):
        _record_session(self.root, "seed")
        exam.prepare(self.root)
        all_hashes = {}
        for idx in range(count):
            name = f"sess_{idx}"
            all_hashes[name] = _record_session(
                self.root,
                name,
                events=(2, 10, 20, 35) if not evasion else (2, 10, 20),
                evasion=evasion,
                cursor=cursor,
            )
        held = exam.prepare(self.root)
        sel = json.loads((self.base / "selection.json").read_bytes())
        return sel, held, all_hashes

    def test_future_staging_avoids_temporary_directory_and_preserves_atomic_selection(self):
        _record_session(self.root, "seed")
        exam.prepare(self.root)
        hashes = _record_session(self.root, "fresh")
        with patch.object(tempfile, "TemporaryDirectory", side_effect=AssertionError("must not use TemporaryDirectory")):
            held = exam.prepare(self.root)
        self.assertEqual(held, set(hashes[25:]))
        self.assertEqual(exam.excluded(self.root), set(hashes[25:]))
        leftovers = [p for p in self.base.iterdir() if p.name.startswith(".stage-")]
        self.assertEqual(leftovers, [])
        sel = json.loads((self.base / "selection.json").read_bytes())
        self.assertEqual(len(sel["state"]["parts"]), 1)
        part = sel["state"]["parts"][0]
        self.assertEqual(exam._scan(self.base, [part["name"]]), part["index"])

    def test_permission_error_read_only_excluded_and_load_in_memory_without_writes(self):
        sel, held, _ = self._prepare_parts(2, evasion={35: ("escape_shot", "skill_6")})
        blocked = [self.base / sel["state"]["parts"][0]["name"] / "manifest.jsonl"]
        p1, p2 = _deny_reads(blocked)
        with p1, p2:
            self.assertEqual(exam.excluded(self.root), held)
            loaded = exam._load(self.base)
        self.assertEqual(loaded, sel["state"])
        self.assertFalse((self.base / "recovered").exists())
        self.assertTrue((self.base / sel["state"]["parts"][0]["name"] / "manifest.jsonl").exists())

    def test_permission_error_prepare_and_evaluate_materialize_isolated_recovery_and_emit_status(self):
        sel, held, _ = self._prepare_parts(7)
        parts = sel["state"]["parts"]
        self.assertEqual(len(parts), 7)
        inaccessible = parts[:5]
        readable = parts[5:]
        blocked = [self.base / p["name"] / "manifest.jsonl" for p in inaccessible]
        original_selection = (self.base / "selection.json").read_bytes()
        original_status = json.loads((self.base / "status.json").read_bytes())

        statuses = []
        checks = []
        p1, p2 = _deny_reads(blocked)
        with p1, p2:
            got_held = exam.prepare(self.root, on_status=statuses.append, check=lambda: checks.append(1))
        self.assertEqual(got_held, held)
        self.assertIn("검증 자료 복구 중", statuses)
        self.assertGreater(len(checks), 0)
        self.assertEqual((self.base / "selection.json").read_bytes(), original_selection)
        self.assertEqual(json.loads((self.base / "status.json").read_bytes())["exam_id"], original_status["exam_id"])

        recovered_root = self.base / "recovered"
        self.assertTrue(recovered_root.is_dir())
        for p in inaccessible:
            rec = recovered_root / p["name"]
            self.assertTrue(rec.is_dir())
            self.assertEqual(exam._scan(recovered_root, [p["name"]]), p["index"])
            self.assertTrue((self.base / p["name"]).is_dir())
        for p in readable:
            self.assertFalse((recovered_root / p["name"]).exists())

        seen_folders = []

        def extract(folders, *_):
            seen_folders.extend(folders)
            return [(list((f / "frames").glob("*.jpg")), [], []) for f in folders]

        def grade(*_):
            return dict(
                active_accuracy=1.0,
                attack_precision=1.0,
                attack_recall=1.0,
                cursor_error=0.0,
                dodge_events=dict(expected=7, matched=7, predicted=7),
            )

        policy = dict(_extract=extract, _evaluate=grade)
        with p1, p2, patch.object(exam, "REQUIRED", 7):
            result = exam.evaluate(self.root, None, [], _DummyEncoder(), policy)
        self.assertEqual(result["exam_id"], original_status["exam_id"])
        self.assertEqual(result["score"], 100.0)
        expected_folders = [recovered_root / p["name"] for p in inaccessible] + [self.base / p["name"] for p in readable]
        self.assertEqual(seen_folders, expected_folders)

        statuses_second = []
        with p1, p2:
            exam.prepare(self.root, on_status=statuses_second.append)
        self.assertNotIn("검증 자료 복구 중", statuses_second)

    def test_evaluate_directly_materializes_and_grades_mixed_evasion_on_permission_error(self):
        sel, _, _ = self._prepare_parts(1, evasion={35: ("escape_shot", "skill_6")})
        part = sel["state"]["parts"][0]
        frame_names = sorted(k for k in part["index"]["files"] if k.endswith(".jpg"))
        blocked = [self.base / frame_names[0]]
        statuses = []

        def extract(folders, *_):
            return [(list((f / "frames").glob("*.jpg")), [], []) for f in folders]

        def grade(*args, predictions):
            predictions.extend([["move_left"]] * 5 + [["skill_6"]] * 5)
            return dict(
                active_accuracy=1.0,
                attack_precision=1.0,
                attack_recall=1.0,
                cursor_error=0.0,
                dodge_events=dict(expected=0, matched=0, predicted=0),
            )

        policy = dict(_extract=extract, _evaluate=grade)
        p1, p2 = _deny_reads(blocked)
        with p1, p2, patch.object(exam, "REQUIRED", 1):
            result = exam.evaluate(self.root, None, [], _DummyEncoder(), policy, on_status=statuses.append)
        self.assertIn("검증 자료 복구 중", statuses)
        self.assertEqual(result["methods"]["escape_shot"]["matched"], 1)
        self.assertEqual(result["score"], 100.0)
        self.assertTrue((self.base / "recovered" / part["name"]).is_dir())

    def test_normal_readable_tamper_and_missing_files_never_reconstruct(self):
        sel, _, _ = self._prepare_parts(1)
        part = sel["state"]["parts"][0]
        jpg = next((self.base / part["name"] / "frames").glob("*.jpg"))
        original = jpg.read_bytes()
        jpg.write_bytes(original + b"x")
        with self.assertRaises(ValueError):
            exam.prepare(self.root)
        self.assertFalse((self.base / "recovered").exists())
        jpg.write_bytes(original)

        manifest = self.base / part["name"] / "manifest.jsonl"
        saved_manifest = manifest.read_bytes()
        manifest.unlink()
        with self.assertRaises(FileNotFoundError):
            exam.prepare(self.root)
        self.assertFalse((self.base / "recovered").exists())
        manifest.write_bytes(saved_manifest)

    def test_tampering_and_fallback_absent_fail_closed_and_preserve_original(self):
        sel, _, _ = self._prepare_parts(1)
        part = sel["state"]["parts"][0]
        blocked = [self.base / part["name"] / "manifest.jsonl"]
        session_dir = self.root / "sessions" / part["session"]
        p1, p2 = _deny_reads(blocked)

        exam_jpg = session_dir / "frames" / "35.jpg"
        orig_exam_jpg = exam_jpg.read_bytes()
        exam_jpg.write_bytes(orig_exam_jpg + b"!")
        with p1, p2:
            with self.assertRaises(ValueError):
                exam.excluded(self.root)
            with self.assertRaises(ValueError):
                exam.prepare(self.root)
        self.assertFalse((self.base / "recovered").exists())
        exam_jpg.write_bytes(orig_exam_jpg)

        lookback_jpg = session_dir / "frames" / "27.jpg"
        orig_lookback_jpg = lookback_jpg.read_bytes()
        lookback_jpg.write_bytes(orig_lookback_jpg + b"!")
        with p1, p2:
            with self.assertRaises(ValueError):
                exam.excluded(self.root)
            with self.assertRaises(ValueError):
                exam.prepare(self.root)
        self.assertFalse((self.base / "recovered").exists())
        lookback_jpg.write_bytes(orig_lookback_jpg)

        pre_jpg = session_dir / "frames" / "3.jpg"
        orig_pre_jpg = pre_jpg.read_bytes()
        pre_jpg.write_bytes(orig_pre_jpg + b"!")
        with p1, p2:
            with self.assertRaises(ValueError):
                exam.excluded(self.root)
        pre_jpg.write_bytes(orig_pre_jpg)

        src_manifest = session_dir / "manifest.jsonl"
        orig_manifest = src_manifest.read_bytes()
        rows = [json.loads(line) for line in orig_manifest.splitlines()]
        rows[35]["actions"] = ["move_up"]
        src_manifest.write_bytes(b"\n".join(json.dumps(r).encode() for r in rows) + b"\n")
        with p1, p2:
            with self.assertRaises(ValueError):
                exam.prepare(self.root)
        self.assertFalse((self.base / "recovered").exists())

        src_manifest.unlink()
        with p1, p2:
            with self.assertRaises(ValueError):
                exam.prepare(self.root)
        self.assertFalse((self.base / "recovered").exists())
        src_manifest.write_bytes(orig_manifest)

        with p1, p2:
            exam.prepare(self.root)
        rec_manifest = self.base / "recovered" / part["name"] / "manifest.jsonl"
        tampered_bytes = rec_manifest.read_bytes() + b" "
        rec_manifest.write_bytes(tampered_bytes)
        with p1, p2:
            with self.assertRaises(ValueError):
                exam.prepare(self.root)
            with self.assertRaises(ValueError):
                exam.excluded(self.root)
        self.assertEqual(rec_manifest.read_bytes(), tampered_bytes)

    def test_malformed_selection_and_path_traversal_fail_closed(self):
        sel, _, _ = self._prepare_parts(1)
        part = sel["state"]["parts"][0]
        blocked = [self.base / part["name"] / "manifest.jsonl"]
        p1, p2 = _deny_reads(blocked)
        sel_path = self.base / "selection.json"
        orig_sel = sel_path.read_bytes()

        cases = [
            dict(part, session="../sessions/sess_0"),
            dict(part, offset=2),
            dict(part, excluded=part["excluded"][:-1]),
            dict(part, index=dict(part["index"], exam_id="0" * 64)),
            dict(part, name="recovered"),
        ]
        for bad_part in cases:
            bad_state = dict(sel["state"], parts=[bad_part])
            sel_path.write_bytes(exam._encode(dict(state=bad_state, sha256=exam._digest(exam._encode(bad_state)))))
            with p1, p2:
                with self.assertRaises(ValueError):
                    exam.prepare(self.root)
            self.assertFalse((self.base / "recovered").exists())
        sel_path.write_bytes(orig_sel)

        bad_record = json.loads(orig_sel)
        bad_record["sha256"] = "f" * 64
        sel_path.write_bytes(exam._encode(bad_record))
        with p1, p2:
            with self.assertRaises(ValueError):
                exam.excluded(self.root)

    def test_hardlinks_and_symlinks_disallowed_during_recovery(self):
        sel, _, _ = self._prepare_parts(1)
        part = sel["state"]["parts"][0]
        blocked = [self.base / part["name"] / "manifest.jsonl"]
        session_dir = self.root / "sessions" / part["session"]
        p1, p2 = _deny_reads(blocked)

        orig_lstat = Path.lstat
        exam_jpg = (session_dir / "frames" / "35.jpg").resolve()
        lookback_jpg = (session_dir / "frames" / "26.jpg").resolve()

        def fake_hardlink(target_path):
            def _lstat(self, *args, **kwargs):
                info = orig_lstat(self, *args, **kwargs)
                if self.resolve(strict=False) == target_path:
                    return SimpleNamespace(
                        st_mode=info.st_mode,
                        st_nlink=2,
                        st_file_attributes=getattr(info, "st_file_attributes", 0),
                    )
                return info

            return patch.object(Path, "lstat", _lstat)

        alias = self.root / "hardlink_alias.jpg"
        try:
            os.link(exam_jpg, alias)
        except PermissionError:
            with p1, p2, fake_hardlink(exam_jpg):
                with self.assertRaises(ValueError):
                    exam.excluded(self.root)
                with self.assertRaises(ValueError):
                    exam.prepare(self.root)
            self.assertFalse((self.base / "recovered").exists())
            with p1, p2, fake_hardlink(lookback_jpg):
                with self.assertRaises(ValueError):
                    exam.excluded(self.root)
        else:
            try:
                with p1, p2:
                    with self.assertRaises(ValueError):
                        exam.excluded(self.root)
                    with self.assertRaises(ValueError):
                        exam.prepare(self.root)
                self.assertFalse((self.base / "recovered").exists())
            finally:
                alias.unlink(missing_ok=True)
            os.link(lookback_jpg, alias)
            try:
                with p1, p2:
                    with self.assertRaises(ValueError):
                        exam.excluded(self.root)
            finally:
                alias.unlink(missing_ok=True)

        def fake_reparse_lstat(self, *args, **kwargs):
            info = orig_lstat(self, *args, **kwargs)
            if self.resolve(strict=False) == session_dir.resolve(strict=False):
                return SimpleNamespace(
                    st_mode=info.st_mode,
                    st_nlink=info.st_nlink,
                    st_file_attributes=getattr(info, "st_file_attributes", 0) | 1024,
                )
            return info

        with p1, p2, patch.object(Path, "lstat", fake_reparse_lstat):
            with self.assertRaises(ValueError):
                exam.prepare(self.root)

        original_part_dir = self.base / part["name"]

        def fake_symlink_original(self, *args, **kwargs):
            info = orig_lstat(self, *args, **kwargs)
            if self == original_part_dir:
                return SimpleNamespace(
                    st_mode=(info.st_mode & ~0o170000) | stat.S_IFLNK,
                    st_nlink=1,
                    st_file_attributes=0,
                )
            return info

        with p1, p2, patch.object(Path, "lstat", fake_symlink_original):
            with self.assertRaises(ValueError):
                exam.prepare(self.root)

    def test_no_leakage_of_exam_or_five_excluded_frames_and_multispan_indices(self):
        _record_session(self.root, "seed")
        exam.prepare(self.root)
        hashes = _record_session(
            self.root,
            "multi",
            count=80,
            events=(2, 10, 20, 35, 42, 50, 60, 75),
            segment=lambda i: "a" if i < 40 else "b",
        )
        held = exam.prepare(self.root)
        sel = json.loads((self.base / "selection.json").read_bytes())
        self.assertEqual(len(sel["state"]["parts"]), 2)
        blocked = [self.base / p["name"] / "manifest.jsonl" for p in sel["state"]["parts"]]
        p1, p2 = _deny_reads(blocked)
        with p1, p2:
            self.assertEqual(exam.excluded(self.root), held)
            self.assertEqual(exam.prepare(self.root), held)
        for p in sel["state"]["parts"]:
            rec = self.base / "recovered" / p["name"]
            rows = [json.loads(line) for line in (rec / "manifest.jsonl").read_bytes().splitlines()]
            frame_digests = {
                hashlib.sha256((rec / r["frame"]).read_bytes()).hexdigest()
                for r in rows
            }
            self.assertEqual(len(frame_digests), p["index"]["frames"])
            self.assertEqual(len(p["excluded"]), p["index"]["frames"] + 5)
            self.assertTrue(frame_digests < set(p["excluded"]))
            lookback_only = set(p["excluded"]) - frame_digests
            self.assertEqual(len(lookback_only), 5)
            self.assertTrue(set(p["excluded"]) <= held)
        self.assertTrue(set(hashes[25:40]) <= held)
        self.assertTrue(set(hashes[65:80]) <= held)

    def test_recovery_preserves_prepare_progress_and_check_cancellation(self):
        sel, _, _ = self._prepare_parts(1)
        part = sel["state"]["parts"][0]
        blocked = [self.base / part["name"] / "manifest.jsonl"]
        p1, p2 = _deny_reads(blocked)

        class _Cancel(Exception):
            pass

        calls = 0

        def cancel_soon():
            nonlocal calls
            calls += 1
            if calls >= 2:
                raise _Cancel()

        with p1, p2:
            with self.assertRaises(_Cancel):
                exam.prepare(self.root, on_status=lambda _s: None, check=cancel_soon)
        self.assertFalse((self.base / "recovered" / part["name"]).exists())

        _record_session(self.root, "extra_new")
        statuses = []
        with p1, p2:
            exam.prepare(self.root, on_status=statuses.append)
        self.assertIn("검증 자료 복구 중", statuses)
        self.assertTrue(any(s.startswith("시험 분리 ") for s in statuses))
