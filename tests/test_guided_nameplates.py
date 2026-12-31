import json
import cv2
import numpy as np
import pytest

from play_runtime.vision_score_scene import Reader, guided_options


def samples():
    rng = np.random.default_rng(54)
    glyph = (rng.random((11, 36)) > .65).astype(np.uint8) * 155
    return [glyph + rng.integers(0, 18, glyph.shape, dtype=np.uint8) for _ in range(4)]


def place(patch, point):
    frame = np.zeros((576, 960, 3), np.uint8)
    x, y = point
    frame[y-5:y+6, x-18:x+18] = patch[:, :, None]
    return frame


def test_visual_recognition_matches_recordings_across_location_without_learning_coordinates():
    from play_runtime.vision_nameplates import LabelBank
    patches = samples()
    restored = LabelBank.fit([(i, patch) for i, patch in enumerate(patches[:3])])
    assert restored.locate(place(patches[-1], (360, 143))) == (360, 143)
    assert restored.locate(place(patches[-1], (538, 362))) == (538, 362)
    assert restored.locate(place(np.rot90(patches[0], 2), (360, 143))) is None
    assert restored.locate(place(patches[2], (360, 143)) + place(patches[1], (275, 302))) is None


def test_profile_requires_independent_examples_and_rejects_invalid_content(tmp_path):
    from play_runtime.vision_nameplates import LabelBank
    patches = samples()
    for examples in ([(1, x) for x in patches], [(1, patches[0]), (2, patches[0])]):
        with pytest.raises(ValueError):
            LabelBank.fit(examples)
    assert LabelBank.load(tmp_path) is None
    forged = LabelBank.fit(list(enumerate(patches)))
    profile = dict(version=1, groups=forged.groups.tolist(), features=np.rint(forged.features * 10000).astype(int).tolist())
    (tmp_path / "map_device_appearance_v1.json").write_text(json.dumps(profile))
    assert LabelBank.load(tmp_path) is None


def test_observations_must_match_saved_input_and_opening_outcome(tmp_path, monkeypatch):
    from play_runtime.vision_nameplates import LabelBank
    from play_runtime import vision_atlas_mapping
    monkeypatch.setattr(vision_atlas_mapping, "_detect_atlas_top_chrome", lambda image, h, w: image[0,0,0] > 100)
    root = tmp_path / "reward_ai"
    index = root / "audited_transitions.jsonl"
    entries = []
    opened = np.full((576,960,3), 155, np.uint8)
    for i, patch in enumerate(samples()[:2]):
        session, name = f"audit_session_{i}_p01", f"sample_{i}"
        folder = root / "inbox_audits" / session / name
        folder.mkdir(parents=True)
        meta = dict(zone="hideout", screen="hideout", action="click/device", coord_space="960x576", point=[360,144])
        (folder / "sample.json").write_text(json.dumps(dict(sample_id=name, action_meta=meta)))
        cv2.imencode(".jpg", place(patch, (360,144)))[1].tofile(str(folder / "before.jpg"))
        cv2.imencode(".jpg", opened)[1].tofile(str(folder / "after.jpg"))
        entries.append(dict(session_id=session, sample_id=name, source_kind="online_audit", zone="hideout", kind="hideout",
                            cursor=[.375,.25], actions=["click/device"], api_category="device", api_score=1, api_confidence=2))
    def load_entries(last):
        index.write_text(json.dumps(entries[0]) + "\n" + json.dumps(last))
        return LabelBank.load(tmp_path)
    assert load_entries(entries[1]) is not None
    for changes in (dict(api_score=-1), dict(is_hard_negative=True), dict(cursor=[.36,.25]), dict(actions=["click/stash"]),
                    dict(session_id="../elsewhere"), dict(api_confidence=0), dict(api_category="unknown")):
        assert load_entries(dict(entries[1], **changes)) is None
    (folder / "after.jpg").write_bytes((folder / "before.jpg").read_bytes())
    assert load_entries(entries[1]) is None
    cv2.imencode(".jpg", opened)[1].tofile(str(folder / "after.jpg"))
    (folder / "sample.json").write_text(json.dumps(dict(sample_id=name, action_meta=dict(meta, action="click/stash"))))
    assert load_entries(entries[1]) is None


@pytest.mark.parametrize("width, height", [(960, 576), (1920, 1080), (1024, 768), (3440, 1440)])
def test_world_interaction_footprint_cannot_straddle_equipment_boundary(width, height):
    from play_runtime.vision_score_scene import Scene, Target, inventory_boundary
    from play_runtime.vision_nameplates import LabelBank
    edge = inventory_boundary(width, height)
    for label in ("device", "waypoint", "stash"):
        for delta, eligible in ((1, False), (LabelBank.SHAPE[1] // 2 - 1, False), (30, True)):
            scene = Scene("hideout", (Target(label, (edge - delta, 180)),),
                          inventory_left=edge, inventory_closed=True)
            assert any(q.label == label for q in guided_options(scene, {})) == eligible


def test_learned_observation_cannot_make_an_equipped_slot_clickable(tmp_path, monkeypatch):
    from play_runtime.vision_nameplates import LabelBank
    from play_runtime import vision_score_scene as scene
    from play_runtime.vision_score_run import ScoreRun
    from dataclasses import replace
    patches = samples()
    run = ScoreRun(tmp_path)
    assert run.reader.device_appearance is None
    run.reader.device_appearance = LabelBank.fit(list(enumerate(patches[:3])))
    monkeypatch.setattr(Reader, "_landmark_targets", lambda *a, **k: ())
    monkeypatch.setattr(scene, "_waypoint", lambda *a: None)
    monkeypatch.setattr(scene, "rings", lambda *a: ())
    try:
        for point, eligible in (((390, 133), True), ((735, 212), False)):
            frame = place(patches[-1], point)
            view = replace(run.reader.hub(frame, "hideout"), frame=frame, inventory_closed=True)
            assert any(c.label == "device" for c in guided_options(view, {})) == eligible
            assert not run.reader.hub(frame, "town").targets
        point = (412, 232)
        frame = place(patches[-1], point)
        monkeypatch.setattr(scene, "_safe_device_point", lambda *a, **kw: (495, 141))
        assert not run.reader.hub(frame, "hideout").targets
        monkeypatch.setattr(scene, "_safe_device_point", lambda *a, **kw: point)
        monkeypatch.setattr(scene, "_waypoint", lambda *a: point)
        assert not any(t.name == "device" for t in run.reader.hub(frame, "hideout").targets)
        monkeypatch.setattr(scene, "_waypoint", lambda *a: None)
        monkeypatch.setattr(Reader, "_landmark_targets", lambda *a, **k: (scene.Target("device", (220, 244)),))
        assert not run.reader.hub(frame, "hideout").targets
    finally:
        run.close()
