import argparse
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from play_runtime.vision_reward_net import VisionRewardNet
from play_runtime.vision_policy_evidence import open_shared
from play_runtime.vision_score_policy import ScorePolicy
from play_runtime.vision_score_scene import (
    ACTION_DIM,
    STATE_DIM,
    encode_visual_state,
    normalize_zone_kind,
    pure_action_groups,
    pure_features,
    pure_options,
    reward_net_action_vec,
)

_ALL_BOUND = (
    "move_up",
    "move_down",
    "move_left",
    "move_right",
    "mouse_right",
    "dodge",
    "flask",
    "skill_1",
    "skill_2",
    "skill_3",
    "skill_4",
    "skill_5",
    "skill_6",
    "skill_7",
    "skill_8",
)


def _to_960_point(cursor):
    if not isinstance(cursor, (list, tuple)) or len(cursor) < 2:
        return (480.0, 288.0)
    try:
        x, y = float(cursor[0]), float(cursor[1])
    except (TypeError, ValueError):
        return (480.0, 288.0)
    if not (math.isfinite(x) and math.isfinite(y)):
        return (480.0, 288.0)
    if 0.0 <= x <= 1.5 and 0.0 <= y <= 1.5:
        return (x * 960.0, y * 576.0)
    return (x, y)


def _safe_float(val, default=0.5):
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _match_pure_option(all_opts, actions, cursor, dt=0.5):
    acts = [str(a).strip() for a in (actions or []) if str(a).strip()]
    lower_acts = [a.lower() for a in acts]
    px, py = _to_960_point(cursor)
    if any(a in ("open_market", "panel/open_market", "/") for a in lower_acts):
        for o in all_opts:
            if o.kind == "panel" and o.label == "open_market":
                return o
    if any("market_text" in a or "waystone_search" in a for a in lower_acts):
        for o in all_opts:
            if o.kind == "market_text":
                return o
    if any(a in ("open_tab_map", "panel/open_tab_map", "tab") for a in lower_acts):
        for o in all_opts:
            if o.kind == "panel" and o.label == "open_tab_map":
                return o
    is_ctrl = any(a in ("ctrl", "control") or a.startswith("transfer") for a in lower_acts)
    is_left_click = any(a == "mouse_left" or a.startswith("click") for a in lower_acts)
    if is_ctrl and (is_left_click or any(a.startswith("transfer") for a in lower_acts)):
        cands = [o for o in all_opts if o.kind == "transfer" and o.point]
        if cands:
            return min(cands, key=lambda o: math.hypot(o.point[0] - px, o.point[1] - py))
    if is_left_click:
        cands = [o for o in all_opts if o.kind == "click" and o.point]
        if cands:
            return min(cands, key=lambda o: math.hypot(o.point[0] - px, o.point[1] - py))
    if any(a in ("dodge", "space") for a in lower_acts):
        cands = [o for o in all_opts if o.kind == "play" and o.keys == ("dodge",) and o.point]
        if cands:
            return min(cands, key=lambda o: math.hypot(o.point[0] - px, o.point[1] - py))
    if any(a in ("flask", "1") for a in lower_acts):
        for o in all_opts:
            if o.kind == "play" and o.keys == ("flask",):
                return o
    for k in acts:
        if k == "mouse_right" or k.startswith("skill_"):
            cands = [o for o in all_opts if o.kind == "play" and o.keys == (k,) and o.point]
            if cands:
                return min(cands, key=lambda o: math.hypot(o.point[0] - px, o.point[1] - py))
    moves = [k for k in ("move_up", "move_down", "move_left", "move_right") if k in acts]
    if moves:
        cands = [o for o in all_opts if o.kind == "play" and set(o.keys) == set(moves)]
        if cands:
            prefer_long = _safe_float(dt, 0.5) >= 0.9
            return min(cands, key=lambda o: abs((1.45 if prefer_long else 0.58) - o.duration))
    return all_opts[0]


def checked_panel_action(actions, cursor, dt, before, after, score):
    from play_runtime.vision_score_scene import Option, verified_panel_score
    from tools.demonstration_inputs import verified_socket_source
    if (not isinstance(actions,(list,tuple)) or not actions
            or not isinstance(cursor,(list,tuple)) or len(cursor)!=2
            or any(type(v) not in (float,int) or not math.isfinite(v) for v in cursor)):
        return None
    x,y=map(round,_to_960_point(cursor))
    if not (0<=x<960 and 0<=y<576 and 0<dt<=3.):
        return None
    names=[str(value).strip().lower() for value in actions]
    labels=[a for a in names if a.startswith(("click/","transfer/"))]
    if len(labels)>1:
        return None
    if labels:
        kind,label=labels[0].split("/",1)
        if not label or len(names)!=1:
            return None
    else:
        kind="transfer" if any(a in ("ctrl","control") or a.startswith("transfer") for a in names) else "click"
        label=""
    candidate=Option(kind,point=(x,y),duration=dt,label=label)
    if kind=="transfer" and (label!="stone" or not verified_socket_source(before,(x,y))):
        return None
    if not label and score is not None and score>0:
        return None
    if verified_panel_score(candidate,before,after,score):
        return None
    return candidate


def _load_image_960(path_str):
    p = Path(path_str)
    if not p.is_file():
        return None
    with open_shared(p) as stream:
        image = stream.read()
    if not image:
        return None
    img = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.ndim != 3:
        return None
    if img.shape[:2] != (576, 960):
        img = cv2.resize(img, (960, 576), interpolation=cv2.INTER_AREA)
    return img


def _collect_scored_rows(scored_files, max_samples):
    pos_rows = []
    neg_rows = []
    neu_rows = []
    for fpath in scored_files:
        p = Path(fpath)
        if not p.is_file():
            continue
        with open_shared(p) as source:
            snapshot=source.read()
        with io.StringIO(snapshot.decode("utf-8",errors="ignore")) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                score = row.get("api_score")
                if not isinstance(score, (int, float)) or not math.isfinite(score):
                    continue
                bp = row.get("before_path")
                ap = row.get("after_path")
                if not bp or not ap:
                    continue
                item = (
                    str(bp),
                    str(ap),
                    None,
                    row.get("actions") or [],
                    row.get("cursor"),
                    _safe_float(row.get("dt"), 0.5),
                    normalize_zone_kind(row.get("kind")),
                    float(score),
                    bool(row.get("is_fresh_demo")),
                )
                if score > 0.05:
                    pos_rows.append(item)
                elif score < -0.05:
                    neg_rows.append(item)
                else:
                    neu_rows.append(item)
    half = max(1, max_samples // 2)
    pos_rows.sort(key=lambda r: (r[8], abs(r[7])), reverse=True)
    neg_rows.sort(key=lambda r: (r[8], abs(r[7])), reverse=True)
    picked = pos_rows[:half] + neg_rows[:half]
    if len(picked) < max_samples:
        rem = max_samples - len(picked)
        rest = pos_rows[half:] + neg_rows[half:] + neu_rows
        picked.extend(rest[:rem])
    return picked[:max_samples]


def _resolve_safe_recording_frame(base_resolved, rel):
    rel_s = str(rel or "").strip()
    if not rel_s:
        return None
    rel_path = Path(rel_s)
    if rel_path.is_absolute():
        return None
    try:
        resolved = (base_resolved / rel_path).resolve()
        if not resolved.is_relative_to(base_resolved):
            return None
    except OSError:
        return None
    return resolved if resolved.is_file() else None


def _collect_recording_rows(recording_dirs, max_per_dir=120):
    collected = []
    for rec_dir in recording_dirs:
        d = Path(rec_dir)
        if not d.is_dir():
            continue
        base_resolved = d.resolve()
        manifest_path = d / "manifest.jsonl"
        if not manifest_path.is_file():
            continue
        entries = []
        with open_shared(manifest_path) as source:
            snapshot=source.read()
        with io.StringIO(snapshot.decode("utf-8",errors="ignore")) as fh:
            for line in fh:
                try:
                    entries.append(json.loads(line))
                except Exception:
                    continue
        if len(entries) < 2:
            continue
        events = []
        events_path = d / "events.jsonl"
        if events_path.is_file():
            with events_path.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    try:
                        ev = json.loads(line)
                        if ev.get("event") in ("down", "click", "press", "text", "panel"):
                            ev_t = _safe_float(ev.get("t"), None)
                            if ev_t is not None:
                                ev["_t"] = ev_t
                                events.append(ev)
                    except Exception:
                        continue
        step = max(1, len(entries) // max_per_dir)
        ev_idx = 0
        for i in range(0, len(entries) - 1, step):
            b_ent = entries[i]
            a_ent = entries[min(len(entries) - 1, i + 1)]
            bp = _resolve_safe_recording_frame(base_resolved, b_ent.get("frame"))
            ap = _resolve_safe_recording_frame(base_resolved, a_ent.get("frame"))
            if bp is None or ap is None:
                continue
            prev_p = _resolve_safe_recording_frame(base_resolved, entries[i - 1].get("frame")) if i > 0 else None
            t0 = _safe_float(b_ent.get("t"), 0.0)
            t1 = _safe_float(a_ent.get("t"), t0 + 0.5)
            acts = list(b_ent.get("actions") or [])
            cur = b_ent.get("cursor")
            while ev_idx < len(events) and events[ev_idx]["_t"] < t0:
                ev_idx += 1
            k = ev_idx
            while k < len(events) and events[k]["_t"] <= t1:
                ev_act = str(events[k].get("action") or "").strip()
                if ev_act and ev_act not in acts:
                    acts.append(ev_act)
                if events[k].get("cursor") is not None:
                    cur = events[k].get("cursor")
                k += 1
            collected.append((
                str(bp),
                str(ap),
                str(prev_p) if prev_p is not None else None,
                acts,
                cur,
                max(0.1, min(2.0, t1 - t0)),
                normalize_zone_kind(b_ent.get("kind")),
                None,
                True,
            ))
    return collected


def bootstrap_pure_policy(
    out_dir,
    *,
    scored_files=None,
    recording_dirs=None,
    reward_net_path=None,
    epochs=4,
    max_samples=4000,
    seed=7,
    fresh=True,
):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    target_npz = out_path / "score_policy_v1.npz"
    all_opts = pure_options(_ALL_BOUND, atlas_bound=True)
    rep_opts = [
        all_opts[0],
        next(o for o in all_opts if o.kind == "panel" and o.label == "open_market"),
        next(o for o in all_opts if o.kind == "market_text"),
        next(o for o in all_opts if o.kind == "panel" and o.label == "open_tab_map"),
        next(o for o in all_opts if o.kind == "play" and o.keys == ("flask",)),
        next(o for o in all_opts if o.kind == "play" and o.keys == ("move_up",)),
        next(o for o in all_opts if o.kind == "play" and o.keys == ("move_down",)),
        next(o for o in all_opts if o.kind == "play" and o.keys == ("mouse_right",)),
        *[o for o in all_opts if o.kind == "click"][::12],
        *[o for o in all_opts if o.kind == "transfer"][::16],
        *[o for o in all_opts if o.kind == "play" and o.keys == ("dodge",)][::3],
    ]
    net = None
    if reward_net_path is not None and Path(reward_net_path).is_file():
        net = VisionRewardNet.load(Path(reward_net_path))
    raw_rows = _collect_scored_rows(scored_files or [], max_samples)
    if recording_dirs:
        raw_rows.extend(_collect_recording_rows(recording_dirs))
    prepared = []
    for bp, ap, prev_bp, acts, cur, dt, zk, score, is_fresh in raw_rows:
        f_b = _load_image_960(bp)
        f_a = _load_image_960(ap)
        if f_b is None or f_a is None:
            continue
        f_prev = _load_image_960(prev_bp) if prev_bp else None
        opt = _match_pure_option(all_opts, acts, cur, dt=dt)
        if opt.kind in ("click","transfer"):
            opt=checked_panel_action(acts,cur,dt,f_b,f_a,score)
            if opt is None:
                continue
        if score is None:
            if net is None:
                continue
            rn_vec = reward_net_action_vec(f_b, opt)
            score, _, _ = net.predict(f_b, f_a, opt.point, rn_vec, zk)
            if not math.isfinite(score):
                continue
            if opt.kind in ("click","transfer") and checked_panel_action(acts,cur,dt,f_b,f_a,score) is None:
                continue
        st = encode_visual_state(f_b, f_prev, zone_kind=zk, prev_cursor=_to_960_point(cur))
        vec = pure_features(f_b, [opt], prev_frame=f_prev)[0]
        next_st = encode_visual_state(f_a, f_b, zone_kind=zk, prev_cursor=opt.point, prev_action_vec=vec)
        next_vecs = pure_features(f_a, rep_opts, prev_frame=f_b)
        prepared.append((st, vec, float(score), next_st, next_vecs, 2 if is_fresh else 1))
    if not prepared:
        raise ValueError("no verified samples for pretraining")
    with tempfile.TemporaryDirectory(dir=out_path) as staging:
        policy = ScorePolicy(staging if fresh else out_path, STATE_DIM, ACTION_DIM, seed=seed, group_by=pure_action_groups)
    policy.path = target_npz
    rng = random.Random(seed)
    for _ in range(max(1, int(epochs))):
        rng.shuffle(prepared)
        for st, vec, score, next_st, next_vecs, repeat in prepared:
            for _r in range(repeat):
                policy.update(st, vec, score, next_st, next_vecs)
    policy.save()
    return policy


def main():
    parser = argparse.ArgumentParser()
    local_reward = Path(os.environ.get("LOCALAPPDATA", "")) / "Poe2Guide" / "training" / "reward_ai"
    default_out = REPO_ROOT / "data"
    parser.add_argument("--reward-dir", type=Path, default=local_reward)
    parser.add_argument("--out-dir", type=Path, default=default_out)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-samples", type=int, default=4000)
    parser.add_argument("--recent-recordings", type=int, default=6)
    args = parser.parse_args()
    scored = [args.reward_dir / "audited_transitions.jsonl", args.reward_dir / "scored_transitions.jsonl"]
    inbox = args.reward_dir / "inbox_recordings"
    rec_dirs = []
    if inbox.is_dir() and args.recent_recordings > 0:
        rec_dirs = sorted(
            [d for d in inbox.iterdir() if d.is_dir()],
            key=lambda d: d.stat().st_mtime,
            reverse=True,
        )[:args.recent_recordings]
    net_path = VisionRewardNet.latest_path(args.reward_dir.parent)
    policy = bootstrap_pure_policy(
        args.out_dir,
        scored_files=scored,
        recording_dirs=rec_dirs,
        reward_net_path=net_path,
        epochs=args.epochs,
        max_samples=args.max_samples,
    )
    print(json.dumps({
        "out": str(args.out_dir / "score_policy_v1.npz"),
        "shape": [policy.state_dim, policy.action_dim],
        "updates": policy.updates,
        "recordings": len(rec_dirs),
    }))


if __name__ == "__main__":
    main()
