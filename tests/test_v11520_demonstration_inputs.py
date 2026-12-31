import hashlib
import json

import cv2
import numpy as np
import pytest

from tools.demonstration_inputs import reviewed_demonstrations


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def input_identity(session):
    return {name + "_sha256": hashlib.sha256((session / (name + ".jsonl")).read_bytes()).hexdigest()
            for name in ("manifest", "events")}


@pytest.mark.parametrize("actions", [("mouse_left",),("ctrl","mouse_left")])
def test_reviewed_examples_do_not_trust_a_positive_note_for_unverified_storage(tmp_path,monkeypatch,actions):
    from play_runtime import vision_score_scene
    session, records, _, review=demo(tmp_path,actions)
    reviewed=tmp_path/"review.jsonl"
    write_rows(reviewed,[review])
    monkeypatch.setattr(vision_score_scene,"paired_storage_panels",lambda f:True)
    monkeypatch.setattr(vision_score_scene,"personal_stash_visible",lambda f:False)
    examples, counts=reviewed_demonstrations(session,reviewed,FixedRewardNet())
    assert not examples and counts["unverified_storage"]==1


class FixedRewardNet:
    def __init__(self, base=.37):
        self.base = base
        self.calls = 0

    def forward(self, image, vector):
        self.calls += 1
        return self.base + .1 * float(vector[52]), .05


def demo(tmp_path, actions=("mouse_left",), same=False):
    session = tmp_path / "sessions" / "demo1"
    (session / "frames").mkdir(parents=True)
    rows = []
    for i in range(6):
        frame = f"frames/frame_{i:08d}.jpg"
        held = list(actions) if i in (2, 3) else []
        fill = 40 if same else 20 + i * 10
        assert cv2.imwrite(str(session / frame), np.full((576, 960, 3), fill, np.uint8))
        rows.append(dict(frame=frame, t=10. + i * .125, segment=0, kind="hideout",
                         actions=held, cursor=[.341, .456]))
    events = [dict(segment=0, t=rows[i]["t"], event=event, action=key, cursor=[.341, .456])
              for i, event in ((2, "down"), (4, "up")) for key in actions]
    write_rows(session / "manifest.jsonl", rows)
    write_rows(session / "events.jsonl", events)
    before, after = rows[1]["frame"], rows[5]["frame"]
    review = dict(session_id=session.name, before=before, after=after,
                  before_sha256=hashlib.sha256((session / before).read_bytes()).hexdigest(),
                  after_sha256=hashlib.sha256((session / after).read_bytes()).hexdigest(),
                  outcome="success", evidence="The zone changed and the character was visible in the new zone.")
    review.update(input_identity(session))
    return session, rows, events, review


@pytest.mark.parametrize("actions,kind", [(("mouse_left",), "click"), (("ctrl", "mouse_left"), "transfer"),
                                          (("move_up", "move_left"), "play")])
def test_verified_outcome_preserves_input_duration_position_and_source(tmp_path, actions, kind, monkeypatch):
    from play_runtime.vision_score_scene import Option, pure_features
    if kind=="transfer":
        monkeypatch.setattr("tools.demonstration_inputs.verified_socket_source",lambda frame,point:point==(327,263))
        monkeypatch.setattr("play_runtime.vision_score_scene.verified_socket_change",lambda a,b:True)
    session, rows, _, review = demo(tmp_path, actions)
    reviewed = tmp_path / "review.jsonl"
    write_rows(reviewed, [review])
    net = FixedRewardNet()
    examples, counts = reviewed_demonstrations(session, reviewed, net)
    assert len(examples) == 1 and counts["accepted"] == 1
    provenance, state, action, reward, context, source, alternatives = examples[0]
    assert alternatives.shape == (16, 12)
    assert context == "demonstration_reconstructed" and source == "reviewed_demonstration"
    assert provenance[0] == "demo:" + session.name and len(provenance) >= 7
    prev = cv2.imread(str(session / rows[0]["frame"]))
    before = cv2.imread(str(session / rows[1]["frame"]))
    opt = Option(kind, duration=.25, point=(327, 263)) if kind != "play" else Option(kind, actions, duration=.25)
    np.testing.assert_array_equal(action, pure_features(before, (opt,), prev_frame=prev)[0])
    assert state.shape == (1440,) and reward == pytest.approx((.37, .47))
    assert net.calls == 16


@pytest.mark.parametrize("source,changed", [(False,False),(False,True),(True,False)])
def test_demo_transfer_needs_a_valid_source_and_slot_change_even_without_stash(tmp_path,monkeypatch,source,changed):
    session,_,_,review=demo(tmp_path,actions=("ctrl","mouse_left"))
    reviewed=tmp_path/"review.jsonl"
    write_rows(reviewed,[review])
    monkeypatch.setattr("play_runtime.vision_score_scene.paired_storage_panels",lambda f:False)
    monkeypatch.setattr("play_runtime.vision_score_scene.verified_socket_change",lambda a,b:changed)
    monkeypatch.setattr("tools.demonstration_inputs.verified_socket_source",lambda a,b:source,raising=False)
    net=FixedRewardNet()
    examples,counts=reviewed_demonstrations(session,reviewed,net)
    assert examples==[] and counts["unverified_storage"]==1 and net.calls==0


@pytest.mark.parametrize("cause", ["unreviewed", "unknown", "stale_frame", "missing_edge", "second_input",
                                   "interrupted", "unchanged", "unsupported", "wrong_session", "duplicate",
                                   "manual_reward", "model_conflict", "ambiguous_score", "no_input"])
def test_unknown_or_misaligned_demonstrations_cannot_receive_training_credit(tmp_path, cause):
    session, rows, events, review = demo(tmp_path, actions=("inventory_toggle",) if cause == "unsupported" else ("mouse_left",),
                                         same=cause == "unchanged")
    if cause == "unknown":
        review.update(outcome="unknown")
    if cause == "manual_reward":
        review["reward"] = 100.
    if cause == "stale_frame":
        review["after_sha256"] = review["before_sha256"]
    if cause == "missing_edge":
        write_rows(session / "events.jsonl", events[:-1])
    if cause == "second_input":
        rows[3]["actions"].append("tab")
        write_rows(session / "manifest.jsonl", rows)
    if cause == "interrupted":
        rows[4]["segment"] += 1
        write_rows(session / "manifest.jsonl", rows)
    if cause == "wrong_session":
        review["session_id"] = "other"
    if cause == "no_input":
        for row in rows:
            row["actions"] = []
        write_rows(session / "manifest.jsonl", rows)
        write_rows(session / "events.jsonl", [])
    reviews = [] if cause == "unreviewed" else [review]
    if cause == "duplicate":
        reviews.append(dict(review, outcome="failure"))
    path = tmp_path / "reviews.jsonl"
    write_rows(path, reviews)
    net = FixedRewardNet({"model_conflict": -.7, "ambiguous_score": -.05}.get(cause, .37))
    examples, counts = reviewed_demonstrations(session, path, net)
    assert not examples and counts["accepted"] == 0
    if cause in ("model_conflict", "ambiguous_score"):
        assert counts["reward_reaudit"] == 1


@pytest.mark.parametrize("interference", ["between_frames", "changed_aim", "release_aim"])
def test_one_review_cannot_label_two_distinct_inputs(tmp_path, interference):
    session, rows, events, review = demo(tmp_path, actions=("skill_2",))
    if interference == "between_frames":
        for offset, event in ((.02, "down"), (.04, "up")):
            events.append(dict(segment=0, t=rows[2]["t"] + offset, event=event,
                               action="move_up", cursor=rows[2]["cursor"]))
        write_rows(session / "events.jsonl", events)
    elif interference == "release_aim":
        rows[4]["cursor"] = [.55, .55]
        events[-1]["cursor"] = rows[4]["cursor"]
        write_rows(session / "manifest.jsonl", rows)
        write_rows(session / "events.jsonl", events)
    else:
        rows[3]["cursor"] = [.55, .55]
        write_rows(session / "manifest.jsonl", rows)
    path = tmp_path / "review.jsonl"
    review.update(input_identity(session))
    write_rows(path, [review])
    examples, counts = reviewed_demonstrations(session, path, FixedRewardNet())
    assert not examples and counts["ambiguous_input"] == 1


def test_consistently_replaced_input_logs_do_not_inherit_prior_review(tmp_path):
    session, rows, events, review = demo(tmp_path, actions=("move_up",))
    for row in rows:
        if row["actions"]:
            row["actions"] = ["move_left"]
    for edge in events:
        edge["action"] = "move_left"
    write_rows(session / "manifest.jsonl", rows)
    write_rows(session / "events.jsonl", events)
    path = tmp_path / "review.jsonl"
    write_rows(path, [review])
    examples, counts = reviewed_demonstrations(session, path, FixedRewardNet())
    assert not examples and counts["unbound"] == 1


def test_active_recording_refused_and_same_pixels_never_cross_holdout(tmp_path):
    from tools.align_v265_outcomes import independent_split
    session, _, _, review = demo(tmp_path)
    reviewed = tmp_path / "review.jsonl"
    write_rows(reviewed, [review])
    examples, _ = reviewed_demonstrations(session, reviewed, FixedRewardNet())
    key = examples[0][0]
    kept, validation = independent_split([key, ("held-session", key[-1])], lambda sid: sid == "held-session")
    assert kept == [1] and validation.tolist() == [True]
    (session / ".recording_active").touch()
    with pytest.raises(ValueError, match="active"):
        reviewed_demonstrations(session, reviewed, FixedRewardNet())


def test_missing_recorded_zone_cannot_hide_reward_sign_disagreement(tmp_path):
    session, rows, _, review = demo(tmp_path)
    for row in rows:
        row.pop("kind")
    write_rows(session / "manifest.jsonl", rows)
    review.update(input_identity(session))
    reviewed = tmp_path / "review.jsonl"
    write_rows(reviewed, [review])

    class ZoneSensitiveNet:
        def forward(self, image, vector):
            return (-.8 if vector[56] else .6), .2

    examples, counts = reviewed_demonstrations(session, reviewed, ZoneSensitiveNet())
    assert not examples and counts["reaudit"][0]["reward_bounds"] == (-.8, .6)


def test_prepare_trains_reviewed_input_separately_from_audit_validation(tmp_path, monkeypatch):
    from tools import align_v265_outcomes as alignment
    from play_runtime.vision_reward_net import build_vec_in
    from play_runtime.vision_score_scene import Option, reward_net_action_vec

    session, _, _, review = demo(tmp_path)
    reviewed = tmp_path / "review.jsonl"
    write_rows(reviewed, [review])
    rows = []
    for i, sid in enumerate(("audit-train", "audit-test")):
        sample = f"item{i}"
        folder = tmp_path / sid / sample
        folder.mkdir(parents=True)
        frame = np.full((576, 960, 3), 160 + i, np.uint8)
        for fn in ("before.jpg", "after.jpg"):
            assert cv2.imwrite(str(folder / fn), frame)
        opt = Option("wait", duration=.5)
        conditions = dict(need_waystone_supply=False, dead_hideout_portal=False, map_cleared=False, map_overtime=False)
        vec = reward_net_action_vec(frame, opt, **conditions)
        vec64 = build_vec_in(vec, "field").tolist()
        meta = dict(action="wait", screen="field", zone="field", point=None, **conditions)
        (folder / "sample.json").write_text(json.dumps(dict(sample_id=sample, action_meta=meta, vec_64=vec64)))
        rows.append(dict(session_id=sid, source_kind="online_audit", transition_id=sample, sample_id=sample,
                         before_path=str(folder / "before.jpg"), after_path=str(folder / "after.jpg"),
                         zone="field", kind="field", actions=["wait"], action_56=vec.tolist(), vec_64=vec64, **conditions))
    audits = tmp_path / "audits.jsonl"
    write_rows(audits, rows)
    snapshot = tmp_path / "reward_model.npz"
    snapshot.write_bytes(b"test fixture")
    monkeypatch.setattr(alignment.VisionRewardNet, "load", lambda _: FixedRewardNet())
    monkeypatch.setattr(alignment, "validation_session", lambda sid: sid == "audit-test" or sid.startswith("demo:"))
    stats = alignment.prepare(audits, tmp_path, snapshot, tmp_path, demonstrations=[(session, reviewed)])
    assert (stats["training"], stats["validation"], stats["demonstration_training"]) == (2, 1, 1)
    with np.load(tmp_path / "observations.npz", allow_pickle=False) as data:
        assert not (data["demonstration"] & data["validation"]).any()
        np.testing.assert_allclose(data["reward_bounds"][data["demonstration"]], [[.37, .47]])
