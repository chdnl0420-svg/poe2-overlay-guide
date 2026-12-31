from collections import Counter, defaultdict
from bisect import bisect_right
from dataclasses import replace
import hashlib
import json
from itertools import product
from pathlib import Path
import re

from play_runtime.vision_reward_net import ZONE_KINDS, build_img_in, build_vec_in
from play_runtime.demo_observation import PROGRESS_FIELDS, policy_context
from play_runtime import vision_score_scene
from play_runtime.vision_score_scene import Option, _KEYS, encode_visual_state, pure_features, reward_net_action_vec
from tools.align_v265_outcomes import frame_snapshot, possible_policy_context, reward_interval, shared_snapshot


def _point(row):
    cursor = row.get("cursor")
    if (not isinstance(cursor, list) or len(cursor) != 2
            or not all(type(value) in (int, float) and 0 <= value < 1 for value in cursor)):
        return None
    return (min(959, round(cursor[0] * 960)), min(575, round(cursor[1] * 576)))


def verified_socket_source(frame,point):
    from ui_header_detector import detect_ui_headers
    if (not point or "world" not in detect_ui_headers(frame).visible_panels or
            not vision_score_scene._is_inventory_panel_open(frame)):
        return False
    reader=vision_score_scene.Reader()
    try:
        reader.bind(frame,frame,0.)
        scene=reader.read(frame,"hideout","",point,False,False,private_hub=True)
        if scene is None or scene.screen!="atlas":
            return False
        scene=replace(scene,frame=frame,transfer_points=reader.transfer_permits(scene,point),
                      inventory_left=vision_score_scene.inventory_boundary(frame.shape[1],frame.shape[0]))
        allowed=[option for option in vision_score_scene.guided_options(scene,()) if option.kind=="transfer"
                 and option.label=="stone" and max(abs(a-b)for a,b in zip(option.point,point))<8]
        return len(allowed)==1
    finally:
        reader.close()


def _observed_input(window, event_rows, event_times):
    segment = window[0]["segment"]
    times = event_times.get(segment, ())
    left_edge = bisect_right(times, window[0]["t"])
    right_edge = bisect_right(times, window[-1]["t"])
    sampled_times = {row["t"] for row in window[1:]}
    if any(t not in sampled_times for t in times[left_edge:right_edge]):
        return None
    previous = set(window[0]["actions"])
    if previous - {"ctrl"}:
        return None
    start = end = names = point = None
    for left, right in zip(window, window[1:]):
        t = right["t"]
        if right["segment"] != segment or not 0 < t - left["t"] <= .75:
            return None
        current = set(right["actions"])
        actual_edges = event_rows.get((segment, t), ())
        observed = [(edge.get("action"), edge.get("event")) for edge in actual_edges]
        expected = [(key, "down") for key in current - previous] + [(key, "up") for key in previous - current]
        if Counter(observed) != Counter(expected) or any(edge.get("cursor") != right.get("cursor") for edge in actual_edges):
            return None
        previous = current
        if start is not None and end is None and any(
                key not in ("ctrl", "tab", "flask") and not key.startswith("move_") for key in names
        ) and _point(right) != point:
            return None
        if current - {"ctrl"}:
            if end is not None:
                return None
            if start is None:
                start, names, point = t, current, _point(right)
            elif names != current:
                return None
        elif start is not None and end is None:
            end = t
    if end is None:
        return None
    duration = end - start
    if names in ({"mouse_left"}, {"ctrl", "mouse_left"}) and point is not None:
        opt = Option("transfer" if "ctrl" in names else "click", point=point, duration=duration)
    elif names == {"tab"}:
        opt = Option("panel", label="open_tab_map", duration=duration)
    else:
        keys = tuple(k for k in _KEYS if k in names)
        if not keys or len(keys) != len(names):
            return None
        aiming = any(not k.startswith("move_") and k != "flask" for k in keys)
        if aiming and point is None:
            return None
        opt = Option("play", keys=keys, point=point if aiming else (), duration=duration)
    return (segment, start), opt


def reviewed_demonstrations(session, reviews, net):
    session = Path(session).resolve()
    if (session / ".recording_active").exists():
        raise ValueError("active recording cannot be used for training")

    def read_rows(raw):
        return [json.loads(line) for line in raw.splitlines() if line.strip()]

    manifest_raw = shared_snapshot(session / "manifest.jsonl")
    events_raw = shared_snapshot(session / "events.jsonl")
    manifest_digest = hashlib.sha256(manifest_raw).hexdigest()
    events_digest = hashlib.sha256(events_raw).hexdigest()
    manifest = read_rows(manifest_raw)
    index = {row["frame"]: i for i, row in enumerate(manifest)}
    if len(index) != len(manifest) or not all(re.fullmatch(r"frames/frame_[0-9]{8}\.jpg", frame) for frame in index):
        raise ValueError("invalid demonstration frame index")
    events = defaultdict(list)
    for edge in read_rows(events_raw):
        events[edge["segment"], edge["t"]].append(edge)
    event_times = defaultdict(list)
    for segment, timestamp in events:
        event_times[segment].append(timestamp)
    for times in event_times.values():
        times.sort()
    counts = Counter(accepted=0, frames=len(manifest), events=sum(len(edges) for edges in events.values()))
    results = {}
    decisions = {}
    reaudit = []
    for review in read_rows(shared_snapshot(Path(reviews))):
        counts["reviewed"] += 1
        outcome = review.get("outcome")
        if (review.get("session_id") != session.name or outcome not in ("success", "failure")
                or not isinstance(review.get("evidence"), str) or not review["evidence"].strip()
                or "reward" in review):
            counts["unconfirmed"] += 1
            continue
        first, last = index.get(review.get("before")), index.get(review.get("after"))
        if (first is None or last is None or not first < last
                or review.get("manifest_sha256") != manifest_digest or review.get("events_sha256") != events_digest):
            counts["unbound"] += 1
            continue
        window = manifest[first:last + 1]
        observed = _observed_input(window, events, event_times)
        if observed is None:
            counts["ambiguous_input"] += 1
            continue
        event_id, opt = observed
        before, before_pixels, before_bytes = frame_snapshot(session / window[0]["frame"], session)
        after, after_pixels, after_bytes = frame_snapshot(session / window[-1]["frame"], session)
        if (before_bytes.hex() != review.get("before_sha256") or after_bytes.hex() != review.get("after_sha256")
                or before_pixels == after_pixels):
            counts["unbound"] += 1
            continue
        decision = (before_bytes, after_bytes, outcome)
        if event_id in decisions:
            if decisions[event_id] != decision:
                decisions[event_id] = None
                results.pop(event_id, None)
            counts["duplicate_input"] += 1
            continue
        decisions[event_id] = decision
        if opt.kind=="transfer":
            if not verified_socket_source(before,opt.point):
                counts["unverified_storage"] += 1
                continue
            opt=replace(opt,label="stone")
        if vision_score_scene.verified_panel_score(opt,before,after,None):
            counts["unverified_storage"] += 1
            continue
        zone_kind, recorded = policy_context(window[0], session.name, before_bytes)
        possible_zones = (zone_kind,) if zone_kind else ZONE_KINDS
        possible = [(recorded[field],) if field in recorded else (False, True) for field in PROGRESS_FIELDS]
        base = reward_net_action_vec(before, opt, **recorded)
        vectors = []
        for context in product(*possible):
            vector = base.copy()
            vector[52:56] = context
            vectors.extend(build_vec_in(vector, zone) for zone in possible_zones)
        bounds = reward_interval(net, build_img_in(before, after, opt.point or None), vectors, require_consistent_sign=False)
        if bounds is None or (outcome == "success" and bounds[0] <= 0) or (outcome == "failure" and bounds[1] >= 0):
            counts["reward_reaudit"] += 1
            reaudit.append(dict(before=review["before"], after=review["after"], before_sha256=before_bytes.hex(),
                                after_sha256=after_bytes.hex(), outcome=outcome, reward_bounds=bounds))
            continue
        previous = prev_cursor = None
        fingerprints = (before_pixels, after_pixels, before_bytes, after_bytes)
        if (first and manifest[first - 1]["segment"] == window[0]["segment"]
                and 0 < window[0]["t"] - manifest[first - 1]["t"] <= .75):
            previous, prev_pixels, prev_bytes = frame_snapshot(session / manifest[first - 1]["frame"], session)
            prev_cursor = _point(manifest[first - 1])
            fingerprints += (prev_pixels, prev_bytes)
        state = encode_visual_state(before, previous, zone_kind=zone_kind, prev_cursor=prev_cursor, **recorded)
        action = pure_features(before, (opt,), prev_frame=previous)[0]
        results[event_id] = (("demo:" + session.name, *fingerprints), state, action, bounds,
                             "demonstration_reconstructed", "reviewed_demonstration", possible_policy_context(vectors))
    examples = list(results.values())
    counts["accepted"] = len(examples)
    return examples, dict(counts, reaudit=reaudit)
