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


def _eval_with_predictions(evaluate_fn, head, actions, data, baseline_keys):
    preds = []
    try:
        metrics = evaluate_fn(head, actions, data, baseline_keys, predictions=preds)
    except TypeError:
        metrics = evaluate_fn(head, actions, data, baseline_keys)
        preds = None
    return metrics, preds


def _frame_diagnostics(truth_labels, pred_labels):
    tp = {}
    fp = {}
    fn = {}
    all_keys = set()
    extra_key_only = 0
    missing_key_only = 0
    extra_key_breakdown = {}
    for truth_row, pred_row in zip(truth_labels, pred_labels):
        t_set = set(truth_row)
        p_set = set(pred_row)
        all_keys.update(t_set)
        all_keys.update(p_set)
        for k in t_set & p_set:
            tp[k] = tp.get(k, 0) + 1
        for k in p_set - t_set:
            fp[k] = fp.get(k, 0) + 1
        for k in t_set - p_set:
            fn[k] = fn.get(k, 0) + 1
        if t_set:
            extra = p_set - t_set
            missing = t_set - p_set
            if extra and not missing:
                extra_key_only += 1
                for k in extra:
                    extra_key_breakdown[k] = extra_key_breakdown.get(k, 0) + 1
            elif missing and not extra:
                missing_key_only += 1
    per_key = {}
    for k in sorted(all_keys):
        tp_k = tp.get(k, 0)
        fp_k = fp.get(k, 0)
        fn_k = fn.get(k, 0)
        pred_frames = tp_k + fp_k
        true_frames = tp_k + fn_k
        precision = round(tp_k / pred_frames, 4) if pred_frames else 0.0
        recall = round(tp_k / true_frames, 4) if true_frames else 0.0
        denom = 2 * tp_k + fp_k + fn_k
        f1 = round(2 * tp_k / denom, 4) if denom else 0.0
        per_key[k] = dict(
            tp=tp_k,
            fp=fp_k,
            fn=fn_k,
            precision=precision,
            recall=recall,
            f1=f1,
            pred_frames=pred_frames,
            true_frames=true_frames,
        )
    return dict(
        extra_key_only=extra_key_only,
        missing_key_only=missing_key_only,
        per_key=per_key,
        extra_key_breakdown=dict(sorted(extra_key_breakdown.items())),
    )


def _compare_exam_predictions(truth_labels, prev_preds, cand_preds, prev_keys, cand_keys):
    new_keys = sorted(set(cand_keys) - set(prev_keys))
    new_key_set = set(new_keys)
    active_frames = 0
    exact_prev = 0
    exact_cand = 0
    extra_only_prev = 0
    extra_only_cand = 0
    improved_frames = 0
    regressed_frames = 0
    new_key_only_fp = 0
    new_key_fp_frames = 0
    for truth_row, prev_row, cand_row in zip(truth_labels, prev_preds, cand_preds):
        t_set = set(truth_row)
        p_prev = set(prev_row)
        p_cand = set(cand_row)
        if new_key_set and (p_cand - t_set) & new_key_set:
            new_key_fp_frames += 1
        if not t_set:
            continue
        active_frames += 1
        prev_ok = p_prev == t_set
        cand_ok = p_cand == t_set
        if prev_ok:
            exact_prev += 1
        if cand_ok:
            exact_cand += 1
        if not prev_ok and cand_ok:
            improved_frames += 1
        elif prev_ok and not cand_ok:
            regressed_frames += 1
        if t_set.issubset(p_prev) and (p_prev - t_set):
            extra_only_prev += 1
        cand_extra = p_cand - t_set
        cand_missing = t_set - p_cand
        if cand_extra and not cand_missing:
            extra_only_cand += 1
            if new_key_set and cand_extra.issubset(new_key_set):
                new_key_only_fp += 1
    return dict(
        active_frames=active_frames,
        exact_match_prev=exact_prev,
        exact_match_cand=exact_cand,
        exact_match_delta=exact_cand - exact_prev,
        extra_key_only_prev=extra_only_prev,
        extra_key_only_cand=extra_only_cand,
        extra_key_only_delta=extra_only_cand - extra_only_prev,
        improved_frames=improved_frames,
        regressed_frames=regressed_frames,
        new_keys=new_keys,
        new_key_only_false_positives=new_key_only_fp,
        new_key_false_positive_frames=new_key_fp_frames,
    )


def _attempt(root, report, candidate, previous, keys, net, policy, baseline):
    index, folders, history = _snapshot(root, report)
    with _fixed_inference(net) as prepare:
        encoder = prepare(net)
        data = policy["_extract"](folders, encoder, next(encoder.parameters()).device)
        if sum(len(x) for x, _, _ in data) != index["frames"]:
            raise ValueError("Incomplete exam extraction")
        truth_labels = [list(row) for _, rows, _ in data for row in rows]
        baseline_keys = report.get("baseline_keys", ())

        def grade(head, actions):
            metrics, preds = _eval_with_predictions(
                policy["_evaluate"], prepare(head), actions, data, baseline_keys
            )
            return _score(metrics), preds

        result, cand_preds = grade(candidate, keys)
        old_score = None
        prev_preds = None
        if previous is not None:
            old_res, prev_preds = grade(previous.head, previous.keys)
            old_score = old_res["score"]
    if cand_preds is not None and len(cand_preds) == len(truth_labels):
        result.update(_frame_diagnostics(truth_labels, cand_preds))
        if (previous is not None and prev_preds is not None
                and len(prev_preds) == len(truth_labels)):
            result["exam_diff"] = _compare_exam_predictions(
                truth_labels, prev_preds, cand_preds, previous.keys, keys
            )
    dropped = old_score is not None and result["score"] < old_score
    result.update(previous_score=old_score, regressed=dropped, exam_id=index["exam_id"],
                  frames=index["frames"])
    outcome = ("기준 점수" if baseline else "성능 하락" if dropped else
               "동점" if old_score == result["score"] else "성능 향상" if old_score is not None else "첫 평가")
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
