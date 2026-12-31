from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from play_runtime.vision_reward_net import VisionRewardNet, build_img_in, build_vec_in
from play_runtime.vision_policy_evidence import open_shared, private_observation, load_policy_input
from play_runtime.vision_score_policy import ScorePolicy
from play_runtime.vision_score_scene import ACTION_DIM, STATE_DIM, Option, _KEYS, _TYPES, _TARGETS, encode_visual_state, normalize_zone_kind, pure_features, reward_net_action_vec


def shared_snapshot(path):
    with open_shared(path) as source:
        return source.read()


def validation_session(session):
    return int.from_bytes(hashlib.sha256(session.encode()).digest()[:4], "little") % 5 == 0


def observed_option(row):
    actions = row.get("actions")
    vec = row.get("action_56")
    if not isinstance(actions,list) or len(actions) != 1 or not isinstance(actions[0], str) or vec is None or len(vec) != 56:
        return None
    duration = round(2. * float(vec[38]), 3)
    if not 0. < duration <= 3.:
        return None
    kind, _, label = actions[0].partition("/")
    cursor = row.get("cursor")
    point = ()
    if isinstance(cursor,(list, tuple)) and len(cursor) == 2:
        if all(isinstance(v,(float,int)) and 0 <= v <= 1 for v in cursor):
            point = (round(cursor[0]*960), round(cursor[1]*576))
    if kind in ("click","transfer"):
        return Option(kind, point=point, label=label, duration=duration) if point else None
    if kind == "hover" and label == "unread" and point:
        return Option(kind, point=point, label=label, duration=duration)
    if kind == "wait":
        return Option(kind,duration=duration)
    if (kind, label) in (("panel","open_tab_map"),("panel","open_market"),("market_text","waystone_search")):
        return Option(kind,label=label,duration=duration)
    keys = tuple(kind.split("+"))
    if all(k in _KEYS for k in keys):
        if all(k.startswith("move_") for k in keys) or keys == ("flask",):
            return Option("play",keys=keys,duration=duration)
        if point:
            return Option("play",keys=keys,point=point,duration=duration)
    return None


def frame_snapshot(name, root):
    path = Path(name).resolve()
    if root not in path.parents or path.suffix.lower() not in (".png",".jpeg",".jpg"):
        raise ValueError("image outside the training library")
    raw = shared_snapshot(path)
    frame = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if frame is None or frame.shape != (576,960,3):
        raise ValueError("native audit frame dimensions required")
    frame = private_observation(frame)
    return frame, hashlib.sha256(memoryview(np.ascontiguousarray(frame))).digest(), hashlib.sha256(raw).digest()


def independent_split(keys, holdout=validation_session):
    private = {image for session, *frames in keys if holdout(session) for image in frames}
    retained = [i for i, (session, *frames) in enumerate(keys)
                if holdout(session) or private.isdisjoint(frames)]
    return retained, np.array([holdout(keys[i][0]) for i in retained],bool)


def validated_reward_vector(row, frame, opt):
    actual = np.asarray(row.get("action_56"),np.float32)
    vec = np.asarray(row.get("vec_64"),np.float32)
    if (actual.shape != (56,) or vec.shape != (64,) or not np.isfinite(vec).all()
            or not np.allclose(vec,build_vec_in(actual,row.get("kind")),atol=1.e-5)):
        return None
    context_fields = ("need_waystone_supply", "dead_hideout_portal", "map_cleared", "map_overtime")
    if any(type(row.get(field)) is not bool for field in context_fields):
        return None
    expected = reward_net_action_vec(frame, opt, **{field: row[field] for field in context_fields})
    color_start = len(_TYPES) + len(_KEYS) + len(_TARGETS) + 3
    color_end = color_start + 3
    if not (np.allclose(actual[:color_start], expected[:color_start], rtol=0, atol=.003)
            and np.array_equal(actual[color_end:], expected[color_end:])
            and np.allclose(actual[color_start:color_end], expected[color_start:color_end], rtol=0, atol=5./510.)):
        return None
    return build_vec_in(expected, row["kind"])


def reward_interval(net, image, vectors, *, require_consistent_sign=True):
    lower = math.inf
    upper = -math.inf
    for vector in vectors:
        score, uncertainty = net.forward(image, vector)
        if not math.isfinite(score) or not math.isfinite(uncertainty):
            return None
        lower = min(lower, float(score))
        upper = max(upper, float(score))
        if require_consistent_sign and lower < 0. < upper:
            return None
    return (lower, upper) if lower <= upper else None


def prepare(audits, root, reward_path, directory, *, demonstrations=()):
    from tools.archived_outcomes import verified_archived_vectors
    from tools.demonstration_inputs import verified_socket_source
    from play_runtime.vision_score_scene import verified_panel_score
    reward_copy = directory / "reward_net_snapshot.npz"
    reward_copy.write_bytes(shared_snapshot(reward_path))
    net = VisionRewardNet.load(reward_copy)
    if net is None:
        raise ValueError("invalid visual reward model")
    examples = []
    seen = set()
    skipped = 0
    contexts = {}
    sources = {}
    ambiguous = 0
    history = {}
    rows = [json.loads(line) for line in shared_snapshot(audits).splitlines()]
    rows.sort(key=lambda row:(str(row.get("session_id")), float(row.get("captured") or 0.)))
    for row in rows:
        sid = row.get("session_id")
        key = row.get("transition_id")
        if not sid or not key or key in seen or row.get("source_kind") != "online_audit":
            skipped += 1
            continue
        opt = observed_option(row)
        vec = np.asarray(row.get("vec_64"),np.float32)
        if opt is None or vec.shape != (64,) or not np.isfinite(vec).all():
            skipped += 1
            continue
        try:
            before, fingerprint, before_bytes = frame_snapshot(row["before_path"],root)
            after, end_fingerprint, after_bytes = frame_snapshot(row["after_path"],root)
        except (OSError, ValueError):
            skipped += 1
            continue
        try:
            sample_path = Path(row["before_path"]).resolve().with_name("sample.json")
            if sample_path.resolve().parent != sample_path.parent:
                raise ValueError("invalid capture metadata path")
            sample_record = json.loads(shared_snapshot(sample_path))
            original_meta = sample_record["action_meta"]
            if not isinstance(original_meta, dict):
                raise ValueError("invalid capture metadata")
            source_mode = original_meta.get("selection_mode", "legacy")
            exact = load_policy_input(root, row.get("sample_id"), before_sha256=before_bytes,
                                      after_sha256=after_bytes, vec64=np.asarray(row["vec_64"],np.float32),
                                      session_id=sid, transition_id=key, observed_action=opt, source_mode=source_mode)
        except (ValueError, OSError, KeyError, TypeError):
            skipped += 1
            continue
        archive = verified_archived_vectors(root, row, before, opt,
                                             exact_input_verified=exact is not None and source_mode == "observed_choices")
        if archive is None:
            skipped += 1
            continue
        if (opt.kind == "click" and not opt.label) or (
                opt.kind == "transfer" and (opt.label != "stone" or not verified_socket_source(before,opt.point))):
            skipped += 1
            continue
        vec, alternatives = archive
        if len(alternatives) > 1:
            source = "archived_unknown_telemetry"
        elif validated_reward_vector(row, before, opt) is None:
            source = "archived_observation"
        else:
            source = "explicit_telemetry"
        inputs = build_img_in(before, after, opt.point or None)
        bounds = reward_interval(net, inputs, alternatives)
        if bounds is None:
            skipped += 1
            ambiguous += 1
            continue
        if verified_panel_score(opt, before, after, bounds[0]):
            skipped += 1
            continue
        seen.add(key)
        sources[source] = sources.get(source, 0) + 1
        previous_fingerprints = ()
        prev_image = prev_cursor = prev_vec = None
        captured = float(row.get("captured") or 0.)
        prior = history.get(sid)
        context = "historical_missing"
        if prior is not None and captured and abs(prior[0]-captured) <= .2 and prior[1] == fingerprint:
            prev_image, prev_pixels, prev_bytes = frame_snapshot(prior[2],root)
            previous_fingerprints = (prev_pixels, prev_bytes)
            prev_cursor, prev_vec = prior[3:5]
            context = "matched_predecessor"
        state = encode_visual_state(before,prev_image,zone_kind=normalize_zone_kind(row.get("kind")),
                                    prev_cursor=prev_cursor,prev_action_vec=prev_vec,
                                    dead_hideout_portal=bool(vec[53]),need_waystone_supply=bool(vec[52]),
                                    map_cleared=bool(vec[54]),map_overtime=bool(vec[55]))
        action = pure_features(before,(opt,),prev_frame=prev_image)[0].copy()
        if exact is not None:
            saved_state, saved_action, previous_fingerprints = exact
            if not np.allclose(saved_action[:190],action[:190],atol=1.e-5):
                skipped += 1
                continue
            state,action = saved_state,saved_action
            context = "exact"
        contexts[context] = contexts.get(context,0)+1
        history[sid] = (captured+float(row.get("dt") or 0.),end_fingerprint,row["before_path"],opt.point or None,action)
        provenance = (sid, fingerprint, end_fingerprint, before_bytes, after_bytes, *previous_fingerprints)
        possible = (state[list(POLICY_CONTEXT_COLUMNS)][None, :] if exact is not None
                    else possible_policy_context(alternatives))
        examples.append((provenance, state, action, bounds, context, source, possible))
        if len(examples) % 500 == 0:
            print("prepared",len(examples),flush=True)
    demonstrations_summary = {}
    audit_sessions = {e[0][0] for e in examples}
    demo_sessions = set()
    for session, reviews in demonstrations:
        from tools.demonstration_inputs import reviewed_demonstrations
        session_name = Path(session).resolve().name
        demo_id = "demo:" + session_name
        if session_name in audit_sessions or demo_id in audit_sessions or demo_id in demo_sessions:
            raise ValueError("demonstration session overlaps with another source")
        demo_sessions.add(demo_id)
        rows, counts = reviewed_demonstrations(session, reviews, net)
        demonstrations_summary[session_name] = counts
        examples.extend(rows)
        if rows:
            contexts["demonstration_reconstructed"] = contexts.get("demonstration_reconstructed", 0) + len(rows)
            sources["reviewed_demonstration"] = sources.get("reviewed_demonstration", 0) + len(rows)
    indices, validation = independent_split([e[0] for e in examples],
                                            lambda sid: sid not in demo_sessions and validation_session(sid))
    retained = [examples[i] for i in indices]
    if not retained:
        raise ValueError("no independent audit evidence")
    if validation.all() or not validation.any():
        raise ValueError("both training and held-out sessions are required")
    np.savez(directory/"observations.npz",states=np.stack([e[1] for e in retained]),
             actions=np.stack([e[2] for e in retained]), reward_bounds=np.array([e[3] for e in retained],np.float32),
             explicit_telemetry=np.array([e[5] == "explicit_telemetry" for e in retained],bool),
             demonstration=np.array([e[0][0] in demo_sessions for e in retained], bool),
             context_sizes=np.array([len(e[6]) for e in retained], dtype=np.int32),
             possible_contexts=np.concatenate([e[6] for e in retained]), validation=validation)
    return {"training":int((~validation).sum()),"validation":int(validation.sum()),"skipped":skipped,
            "sources_before_split":sources,"ambiguous":ambiguous,
            "history_before_split":contexts, "demonstration_sessions":demonstrations_summary,
            "demonstration_training":sum(e[0][0] in demo_sessions for e in retained),
            "history_training":{c:sum(1 for e, held in zip(retained, validation) if not held and e[4] == c) for c in contexts},
            "history_validation":{c:sum(1 for e, held in zip(retained, validation) if held and e[4] == c) for c in contexts},
            "overlap_removed":len(examples)-len(retained),"reward_sha256":hashlib.sha256(reward_copy.read_bytes()).hexdigest()}


POLICY_CONTEXT_COLUMNS = (*range(1416, 1424), 1437, 1426, 1438, 1439)


def possible_policy_context(vectors):
    vectors = np.asarray(vectors, np.float32)
    return np.concatenate((vectors[:, 56:64], vectors[:, 52:56]), axis=1)


def context_loss(predictions, owners, lower, upper):
    import torch
    from torch.nn import functional as F
    target = predictions.detach().clamp(min=lower[owners], max=upper[owners])
    violations = F.smooth_l1_loss(predictions, target, reduction="none")
    worst = torch.zeros_like(lower).scatter_reduce(0, owners, violations, reduce="amax", include_self=False)
    return worst.mean()


def train(directory, epochs, seed):
    import torch
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folder = directory / "candidate"
    folder.mkdir(exist_ok=True)
    if (folder/"score_policy_v1.npz").exists():
        raise FileExistsError("choose a new run directory to preserve the previous candidate")
    policy = ScorePolicy(folder,STATE_DIM,ACTION_DIM,seed=seed)
    policy.pretrained = True
    encoder = torch.nn.Parameter(torch.as_tensor(policy.encoder.copy(),device=device))
    weights = torch.nn.Parameter(torch.as_tensor(policy.weights.copy(),device=device))
    optimizer = torch.optim.AdamW((encoder,weights), lr=.001, weight_decay=.01)
    with np.load(directory/"observations.npz",allow_pickle=False) as data:
        x, a = [torch.as_tensor(data[k], device=device) for k in ("states","actions")]
        if "reward_bounds" in data:
            lower, upper = torch.as_tensor(data["reward_bounds"], device=device).T
            explicit = torch.as_tensor(data["explicit_telemetry"], device=device)
        else:
            lower = upper = torch.as_tensor(data["rewards"], device=device)
            explicit = torch.ones_like(lower, dtype=torch.bool)
        a[:,21:23] = 0.
        held = torch.as_tensor(data["validation"],device=device)
        columns = list(POLICY_CONTEXT_COLUMNS)
        if "context_sizes" in data:
            sizes = torch.as_tensor(data["context_sizes"], dtype=torch.long, device=device)
            contexts = torch.as_tensor(data["possible_contexts"], device=device)
            if sizes.shape != held.shape or (sizes < 1).any() or contexts.shape != (int(sizes.sum()),12):
                raise ValueError("invalid stored context alternatives")
        elif explicit.all():
            contexts = x[:, columns]
            sizes = torch.ones_like(held, dtype=torch.long)
        else:
            raise ValueError("regenerate observations to retain unknown context alternatives")
    starts = sizes.cumsum(0) - sizes
    training = torch.where(~held)[0]
    validation = torch.where(held & explicit & (lower == upper))[0]
    if not len(validation):
        raise ValueError("no fully specified independent reward outcomes for validation")
    baseline = float(lower[validation].abs().mean().item())
    best = math.inf
    def values(indices):
        h = torch.tanh(x[indices] @ encoder)*.25
        return ((h @ weights[:-1] + weights[-1])*a[indices]).sum(dim=1)
    for epoch in range(epochs):
        for batch in training[torch.randperm(len(training),device=device)].split(128):
            optimizer.zero_grad(set_to_none=True)
            counts = sizes[batch]
            owners = torch.arange(len(batch), device=device).repeat_interleave(counts)
            offsets = torch.arange(len(owners), device=device) - (counts.cumsum(0) - counts)[owners]
            indices = batch[owners]
            possible = contexts[starts[indices] + offsets]
            delta = possible - x[indices[:, None], columns]
            hidden = torch.tanh((x[batch] @ encoder)[owners] + delta @ encoder[columns]) * .25
            predicted = ((hidden @ weights[:-1] + weights[-1]) * a[indices]).sum(dim=1)
            loss = context_loss(predicted, owners, lower[batch], upper[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_((encoder, weights),2.)
            optimizer.step()
            policy.updates += 1
        with torch.no_grad():
            val = float((values(validation)-lower[validation]).abs().mean().item())
        if val < best:
            best = val
            policy.encoder[:] = encoder.detach().cpu().numpy()
            policy.weights[:] = weights.detach().cpu().numpy()
            policy.slow_encoder[:] = policy.encoder
            policy.slow_weights[:] = policy.weights
            policy.save()
        print("epoch",epoch+1,"held_out_mae",round(val,4),flush=True)
    return {"device":str(device),"fully_specified_validation":len(validation),
            "zero_prediction_mae":baseline,"best_mae":best}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audits", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--reward-net", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--demonstration", type=Path, nargs=2, action="append", default=[],
                        metavar=("SESSION", "REVIEW_JSONL"), help="Completed local recording and verified frame-pair outcomes")
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    stats = prepare(args.audits,args.library.resolve(),args.reward_net,args.output, demonstrations=args.demonstration)
    stats.update(train(args.output,args.epochs,265))
    (args.output/"report.json").write_text(json.dumps(stats,indent=2),encoding="utf8")
    print(json.dumps(stats),flush=True)


if __name__ == "__main__":
    main()
