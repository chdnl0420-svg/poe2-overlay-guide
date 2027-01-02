import hashlib
import json

import cv2
import numpy as np
import pytest

from play_runtime.github_sync import enqueue_audit_sample
from play_runtime.vision_policy_evidence import export_inference_weights, load_policy_input, store_policy_input
from play_runtime.vision_score_policy import ScorePolicy
from play_runtime.vision_score_scene import STATE_DIM,ACTION_DIM


def test_inference_export(tmp_path):
    st = np.linspace(-1.,1.,STATE_DIM,dtype=np.float32)
    a = np.linspace(0.,1.,ACTION_DIM,dtype=np.float32)
    p=ScorePolicy(tmp_path/"local",STATE_DIM,ACTION_DIM)
    p.update(st,a,1.,None,None)
    p.save()
    dst=tmp_path/"export"/"score_policy_v1.npz"
    export_inference_weights(p.path,dst)
    with np.load(dst,allow_pickle=False) as pack:
        assert set(pack.files)=={"arr_0","arr_1","arr_2","arr_3","updates","pretrained"}
    restored=ScorePolicy(dst.parent,STATE_DIM,ACTION_DIM)
    np.testing.assert_allclose(restored.values(st,[a]),p.values(st,[a]))
    assert restored.pretrained and not restored.replay


def evidence_fixture(root):
    rng = np.random.default_rng(7)
    before, after = rng.integers(0, 256, (2, 144, 240, 3), np.uint8)
    vec = np.linspace(-1, 1, 64, dtype=np.float32)
    state = rng.random(STATE_DIM, dtype=np.float32)
    action = rng.random(ACTION_DIM, dtype=np.float32)
    session = "play_session"
    sample = enqueue_audit_sample(root / "audit_queue", before, after, vec, .2, .1, {"session_id": session})
    read = dict(before_sha256=hashlib.sha256((sample / "before.jpg").read_bytes()).digest(),
                after_sha256=hashlib.sha256((sample / "after.jpg").read_bytes()).digest(),
                vec64=vec, session_id=session,
                transition_id=hashlib.sha1(f"online_audit:{sample.name}".encode()).hexdigest()[:16])
    write = dict(before_frame=before, after_frame=after, previous_frame=None, vec64=vec, session_id=session)
    return sample, state, action, read, write


def test_exact_sample_roundtrip_and_identical_audit_image_fingerprints(tmp_path):
    from play_runtime.vision_policy_evidence import private_observation
    sample, state, action, read, write = evidence_fixture(tmp_path)
    assert json.loads((sample / "sample.json").read_bytes())["session_id"] == read["session_id"]
    store_policy_input(tmp_path, sample, state, action, **write)
    x, y, fingerprints = load_policy_input(tmp_path, sample.name, **read)
    np.testing.assert_array_equal(x, state)
    np.testing.assert_array_equal(y, action)
    assert fingerprints == ()
    previous = write["before_frame"]
    write["previous_frame"] = previous
    store_policy_input(tmp_path, sample, state, action, **write)
    fingerprints = load_policy_input(tmp_path, sample.name, **read)[2]
    decoded = cv2.imdecode(np.frombuffer((sample / "before.jpg").read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert set(fingerprints) == {read["before_sha256"], hashlib.sha256(previous).digest(),
                                 hashlib.sha256(private_observation(decoded)).digest()}
    assert load_policy_input(tmp_path, "../" + sample.name, **read) is None


@pytest.mark.parametrize("key", ["before_sha256", "after_sha256", "vec64", "session_id", "transition_id", "sample_id"])
def test_exact_evidence_from_another_transition_is_rejected(tmp_path, key):
    sample, state, action, read, write = evidence_fixture(tmp_path)
    store_policy_input(tmp_path, sample, state, action, **write)
    if key == "sample_id":
        path = tmp_path / "audit_policy_inputs" / (sample.name + ".npz")
        path.rename(path.with_name("other.npz"))
        sample_id = "other"
    else:
        sample_id = sample.name
        read[key] = {"before_sha256": read["after_sha256"], "after_sha256": read["before_sha256"],
                     "vec64": -read["vec64"], "session_id": "another", "transition_id": "another"}[key]
    with pytest.raises(ValueError):
        load_policy_input(tmp_path, sample_id, **read)


@pytest.mark.parametrize("field", ["before_frame", "after_frame", "vec64", "session_id", "state", "action"])
def test_writer_refuses_input_inconsistent_with_saved_audit(tmp_path, field):
    sample, state, action, _, write = evidence_fixture(tmp_path)
    if field == "state":
        state[3] = np.nan
    elif field == "action":
        action = action[:-1]
    elif field in ("before_frame", "after_frame"):
        write[field] = np.zeros_like(write[field])
    elif field == "vec64":
        write[field] = -write[field]
    else:
        write[field] = "other"
    with pytest.raises(ValueError):
        store_policy_input(tmp_path, sample, state, action, **write)
    assert not (tmp_path / "audit_policy_inputs" / (sample.name + ".npz")).exists()


def test_legacy_input_is_historical_and_changed_state_fails_validation(tmp_path):
    sample, state, action, read, write = evidence_fixture(tmp_path)
    directory = tmp_path / "audit_policy_inputs"
    directory.mkdir()
    sidecar = directory / (sample.name + ".npz")
    np.savez(sidecar, state=state, action=action)
    assert load_policy_input(tmp_path, sample.name, **read) is None
    store_policy_input(tmp_path, sample, state, action, **write)
    with np.load(sidecar) as data:
        arrays = dict(data)
    arrays["state"][0] += 1
    np.savez(sidecar, **arrays)
    with pytest.raises(ValueError):
        load_policy_input(tmp_path, sample.name, **read)
    with sidecar.open("wb") as out:
        np.save(out, state)
    with pytest.raises(ValueError):
        load_policy_input(tmp_path, sample.name, **read)


@pytest.mark.parametrize("kind,label", [("click", "device"), ("transfer", "stone"), ("hover", "unread")])
def test_guided_input_never_accepts_unbound_pointer_evidence(tmp_path, kind, label):
    from play_runtime.vision_score_scene import Option
    sample, state, action, read, write = evidence_fixture(tmp_path)
    selected = Option(kind, point=(410, 240), label=label)
    store_policy_input(tmp_path, sample, state, action, **write)
    with pytest.raises(ValueError):
        load_policy_input(tmp_path, sample.name, observed_action=selected, **read)
    record = json.loads((sample / "sample.json").read_bytes())
    record["action_meta"].update(selection_mode="observed_choices", action=f"{kind}/{label}", point=[410, 240])
    (sample / "sample.json").write_text(json.dumps(record))
    with pytest.raises(ValueError):
        store_policy_input(tmp_path, sample, state, action, **write)


@pytest.mark.parametrize("kind,label", [("click", "device"), ("transfer", "stone")])
def test_legacy_pointer_requires_explicit_legacy_source_and_target_vector(tmp_path, kind, label):
    from play_runtime.vision_score_scene import Option, _TARGETS, _KEYS, _TYPES
    sample, state, action, read, write = evidence_fixture(tmp_path)
    opt = Option(kind, point=(440, 280), label=label)
    vector = np.zeros(64, dtype=np.float32)
    vector[_TYPES.index(kind)] = 1.
    vector[len(_TYPES) + len(_KEYS) + _TARGETS.index(label)] = 1.
    write["vec64"] = read["vec64"] = vector
    path = sample / "sample.json"
    original = json.loads(path.read_bytes())
    original["vec_64"] = vector.tolist()
    path.write_text(json.dumps(original))
    store_policy_input(tmp_path, sample, state, action, **write)
    restored = load_policy_input(tmp_path, sample.name, observed_action=opt, source_mode="legacy", **read)
    np.testing.assert_array_equal(restored[0], state)
    with pytest.raises(ValueError):
        load_policy_input(tmp_path, sample.name, observed_action=opt, source_mode="observed_choices", **read)


def test_run_binds_input_predecessor_across_rejection_and_interrupt(tmp_path, monkeypatch):
    from play_runtime import vision_score_run
    from play_runtime.vision_policy_evidence import private_observation
    run = vision_score_run.ScoreRun(tmp_path, None, "test-session")
    run.reward_net = None
    monkeypatch.setattr(run, "_maybe_hot_reload_reward_net", lambda: None)
    monkeypatch.setattr(run, "_poll_map_complete_banner", lambda *_: False)
    frames = [np.full((576, 960, 3), grey, dtype=np.uint8) for grey in (20, 45, 68, 90, 103, 116)]

    from play_runtime.vision_score_scene import Scene
    observed=Scene("field",inventory_closed=True,life=1.,signals=("life_confirmed",))
    def offer(i, approved):
        at = 1. + 4 * i
        proposal = run.offer(frames[i], captured=at, zone="field", kind="combat", scene=observed, bound=("move_up",))
        assert proposal is not None and proposal.offered>1
        assert proposal is not None
        run.ack(proposal, approved, at + .01)
        return proposal

    try:
        offer(0, True)
        offer(1, False)
        selected = offer(2, True)
        run._audit_counter = 24
        offer(3, True)
        run.wait_audits()
        sample = next(p for p in run._audit_dir.iterdir()
                      if json.loads((p / "sample.json").read_bytes())["action_meta"]["captured"] == 9.)
        raw = json.loads((sample / "sample.json").read_bytes())
        assert raw["session_id"] == "test-session"
        args = dict(before_sha256=hashlib.sha256((sample / "before.jpg").read_bytes()).digest(),
                    after_sha256=hashlib.sha256((sample / "after.jpg").read_bytes()).digest(),
                    vec64=raw["vec_64"], session_id=raw["session_id"],
                    transition_id=hashlib.sha1(f"online_audit:{sample.name}".encode()).hexdigest()[:16])
        x, a, previous = load_policy_input(tmp_path, sample.name, **args)
        np.testing.assert_array_equal(x, selected.state)
        np.testing.assert_array_equal(a, selected.vector)
        assert hashlib.sha256(private_observation(frames[0])).digest() in previous
        assert hashlib.sha256(private_observation(frames[1])).digest() not in previous
        run.interrupt()
        offer(4, True)
        run._audit_counter = 24
        offer(5, True)
        run.wait_audits()
        second = next(p for p in run._audit_dir.iterdir()
                      if json.loads((p / "sample.json").read_bytes())["action_meta"]["captured"] == 17.)
        raw = json.loads((second / "sample.json").read_bytes())
        _, _, previous = load_policy_input(
            tmp_path, second.name, before_sha256=hashlib.sha256((second / "before.jpg").read_bytes()).digest(),
            after_sha256=hashlib.sha256((second / "after.jpg").read_bytes()).digest(),
            vec64=raw["vec_64"], session_id=raw["session_id"],
            transition_id=hashlib.sha1(f"online_audit:{second.name}".encode()).hexdigest()[:16])
        assert previous == ()
        counts = run.snapshot()
        def invalid_sidecar(*args, **kwargs):
            raise ValueError("inconsistent sample")
        monkeypatch.setattr(vision_score_run, "store_policy_input", invalid_sidecar)
        run._audit_counter = 24
        assert run.offer(frames[0], captured=31., zone="field", kind="combat", scene=observed, bound=("move_up",)) is not None
        run.wait_audits()
        failed = run.snapshot()
        assert failed["audit_input_save_errors"] == 1
        assert failed["audit_saved"] == counts["audit_saved"] + 1
        assert failed["audit_exact_saved"] == counts["audit_exact_saved"]
    finally:
        run.close()


def test_audit_io_never_blocks_offers_and_close_drains_bounded_queue(tmp_path, monkeypatch):
    import threading
    from play_runtime import vision_score_run

    run = vision_score_run.ScoreRun(tmp_path, None, "evidence-queue")
    run.reward_net = None
    monkeypatch.setattr(run, "_maybe_hot_reload_reward_net", lambda: None)
    monkeypatch.setattr(run, "_poll_map_complete_banner", lambda *_: False)
    monkeypatch.setattr(run, "_update_stagnation_clock", lambda *_: 0.)
    started, release = threading.Event(), threading.Event()
    writer_threads = []
    jpeg_threads = []
    enqueue = vision_score_run.enqueue_audit_sample
    def track_jpeg(*args, **kwargs):
        jpeg_threads.append(threading.current_thread())
        return enqueue(*args, **kwargs)
    monkeypatch.setattr(vision_score_run, "enqueue_audit_sample", track_jpeg)
    original = vision_score_run.store_policy_input
    def paused_writer(*args, **kwargs):
        writer_threads.append(threading.current_thread())
        started.set()
        if threading.current_thread() is not threading.main_thread():
            assert release.wait(5.)
        return original(*args, **kwargs)
    monkeypatch.setattr(vision_score_run, "store_policy_input", paused_writer)
    frame = np.full((576, 960, 3), 42, np.uint8)
    from play_runtime.vision_score_scene import Scene
    observed=Scene("field",inventory_closed=True,life=1.,signals=("life_confirmed",))
    def propose(i):
        run._audit_counter = 24
        at = 1. + 4 * i
        p = run.offer(frame, captured=at, zone="map", kind="combat", scene=observed, bound=("move_up",))
        assert p is not None and p.offered>1
        run.ack(p, True, at + .01)
        return p
    try:
        previous = propose(0)
        expected = previous.state.copy()
        propose(1)
        assert started.wait(1.)
        assert writer_threads[0] is not threading.main_thread()
        assert jpeg_threads[0] is writer_threads[0]
        assert not any(p.is_dir() and not p.name.startswith(".") for p in run._audit_dir.iterdir())
        previous.state[:] = 0
        for i in range(2, 8):
            propose(i)
        busy = run.snapshot()
        assert busy["audit_pending"] == 4 and busy["audit_dropped"] == 3
    finally:
        release.set()
        run.close()
    done = run.snapshot()
    assert done["audit_pending"] == 0 and done["audit_saved"] == done["audit_exact_saved"] == 4
    assert done["audit_input_save_errors"] == 0 and done["audit_dropped"] == 3
    sample = next(p for p in run._audit_dir.iterdir() if json.loads((p / "sample.json").read_bytes())["action_meta"]["captured"] == 1.)
    with np.load(tmp_path / "audit_policy_inputs" / (sample.name + ".npz")) as written:
        np.testing.assert_array_equal(written["state"], expected)
