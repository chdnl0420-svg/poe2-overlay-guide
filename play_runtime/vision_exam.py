"""Fixed human validation recordings and comparable policy scores."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import stat
import tempfile
import time


def _child(parent, name):
    if (not isinstance(name, str) or not name or name.endswith((" ", "."))
            or any(c in name for c in '/\\:<>"|?*\0') or PureWindowsPath(name).is_reserved()):
        raise ValueError("Unsafe exam path")
    path = parent / name
    try:
        info = path.lstat()
    except FileNotFoundError:
        return path
    if (stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024
            or path.resolve(strict=True) != path
            or not (stat.S_ISDIR(info.st_mode) or
                    (stat.S_ISREG(info.st_mode) and info.st_nlink == 1))):
        raise ValueError("Redirected or shared exam path")
    return path


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _scan(base, names, dest=None):
    if (not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names)
            or len(set(n.casefold() for n in names)) != len(names)):
        raise ValueError("Invalid exam split")
    files = {}
    frames = 0

    def read(path):
        raw = path.read_bytes()
        rel = path.relative_to(base)
        files[rel.as_posix()] = _digest(raw)
        if dest is not None:
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(raw)
        return raw

    for name in names:
        folder = _child(base, name)
        lines = read(_child(folder, "manifest.jsonl")).splitlines()
        if not lines:
            raise ValueError("Empty exam session")
        images = _child(folder, "frames")
        for line in lines:
            row = json.loads(line)
            parts = row["frame"].replace("\\", "/").split("/")
            if (len(parts) != 2 or parts[0] != "frames" or not parts[1].lower().endswith(".jpg")
                    or "reward" in row or not isinstance(row["actions"], list)
                    or not math.isfinite(float(row["t"]))):
                raise ValueError("Invalid human exam row")
            image = _child(images, parts[1])
            if image.relative_to(base).as_posix() not in files:
                read(image)
            frames += 1
    index = dict(version=1, validation_sessions=names, frames=frames, files=files)
    index["exam_id"] = _digest(json.dumps(index, sort_keys=True).encode())
    return index


def _snapshot(root, prior=None):
    root = Path(root).resolve(strict=True)
    exam = _child(root, "vision_exam")
    if not exam.exists():
        metrics = _child(_child(root.parent, "vision-policy"), "metrics.json")
        if metrics.exists():
            prior = json.loads(metrics.read_bytes())
        if prior is None:
            return None
        if "exam" in prior:
            raise ValueError("Missing previously pinned exam")
        training = {n.casefold() for n in prior.get("train_sessions", [])}
        if any(n.casefold() in training for n in prior["validation_sessions"]):
            raise ValueError("Overlapping original split")
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp) / "vision_exam"
            index = _scan(_child(root, "sessions"), prior["validation_sessions"], stage / "sessions")
            if prior.get("validation_frames", index["frames"]) != index["frames"]:
                raise ValueError("Original validation count mismatch")
            (stage / "index.json").write_text(json.dumps(index), encoding="utf8")
            stage.rename(exam)
    index = json.loads(_child(exam, "index.json").read_bytes())
    base = _child(exam, "sessions")
    names = index["validation_sessions"]
    if _scan(base, names) != index:
        raise ValueError("Frozen exam checksum mismatch")
    if prior is not None:
        train = {n.casefold() for n in prior.get("train_sessions", [])}
        if any(n.casefold() in train for n in names):
            raise ValueError("Exam session in training split")
        if "exam" in prior and prior["exam"]["exam_id"] != index["exam_id"]:
            raise ValueError("Exam identity changed")
    history = _child(exam, "results.jsonl")
    if history.exists():
        with history.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n") or json.loads(line)["exam_id"] != index["exam_id"]:
                    raise ValueError("Invalid exam history")
    return index, [base / name for name in names], history


def ensure(root, prior):
    """On a new installation the first validation report supplies the split."""
    snapshot = _snapshot(root, prior)
    return set(snapshot[0]["validation_sessions"]) if snapshot else set()


def excluded(root):
    snapshot = _snapshot(root)
    if not snapshot:
        return set()
    return {digest for path, digest in snapshot[0]["files"].items() if path.lower().endswith(".jpg")}


def _score(metrics):
    action, p, r, dodge = (float(metrics[k]) for k in
                          ("active_accuracy", "attack_precision", "attack_recall", "dodge_recall"))
    error = metrics["cursor_error"]
    error = 1.0 if error is None else float(error)
    if (not all(0 <= x <= 1 for x in (action, p, r, dodge))
            or not math.isfinite(error) or error < 0):
        raise ValueError("Invalid exam metrics")
    attack = 2 * p * r / (p + r) if p + r else 0.
    aim = max(0., 1 - error)
    score = 40 * action + 25 * attack + 20 * dodge + 15 * aim
    return dict(score=round(score, 2), action=round(action * 100, 2),
                attack=round(attack * 100, 2), dodge=round(dodge * 100, 2),
                aim=round(aim * 100, 2))


def evaluate(root, report, candidate, previous, keys, net, policy):
    return _attempt(root, report, candidate, previous, keys, net, policy, False)


@contextmanager
def _fixed_inference(net):
    # Lightweight scoring adapters can supply precomputed features without Torch.
    if not hasattr(net, "state_dict"):
        yield lambda model: model
        return
    import cv2
    import torch
    threads, cv_threads = torch.get_num_threads(), cv2.getNumThreads()
    try:
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        with torch.inference_mode(), torch.autocast("cpu", enabled=False):
            yield lambda model: deepcopy(model).cpu().float().eval()
    finally:
        cv2.setNumThreads(cv_threads)
        torch.set_num_threads(threads)


def _attempt(root, report, candidate, previous, keys, net, policy, baseline):
    index, folders, history = _snapshot(root, report)
    with _fixed_inference(net) as prepare:
        encoder = prepare(net)
        data = policy["_extract"](folders, encoder, next(encoder.parameters()).device)
        if sum(len(x) for x, _, _ in data) != index["frames"]:
            raise ValueError("Incomplete exam extraction")

        def grade(head, actions):
            return _score(policy["_evaluate"](prepare(head), actions, data,
                                              report.get("baseline_keys", ())))

        result = grade(candidate, keys)
        old = grade(previous.head, previous.keys)["score"] if previous is not None else None
    dropped = old is not None and result["score"] < old
    result.update(previous_score=old, regressed=dropped, exam_id=index["exam_id"],
                  frames=index["frames"])
    outcome = ("기준 점수" if baseline else "성능 하락" if dropped else
               "동점" if old == result["score"] else "성능 향상" if old is not None else "첫 평가")
    row = dict(result, time=time.time(), outcome=outcome)
    with _child(history.parent, history.name).open("ab") as stream:
        stream.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--baseline", action="store_true", required=True)
    args = parser.parse_args()
    from . import vision_policy
    model, report = vision_policy._prior(args.root)
    if model is None:
        parser.error("Missing existing vision policy")
    result = _attempt(args.root, report, model.head, None, model.keys, model.net,
                      vars(vision_policy), True)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
