import io
import os
import tracemalloc
import zipfile

import numpy as np
import pytest

from play_runtime.vision_score_policy import ScorePolicy
from play_runtime.vision_score_scene import STATE_DIM, ACTION_DIM


def test_highres_replay_shares_geometry_and_roundtrips_under_a_byte_budget(tmp_path):
    policy = ScorePolicy(tmp_path, STATE_DIM, ACTION_DIM, seed=9)
    policy.replay_byte_limit = 4_000_000
    state = np.zeros(STATE_DIM,np.float32)
    opts = np.zeros((2000,ACTION_DIM),np.float32)
    opts[:,2] = 1.
    opts[:,27:135] = np.random.default_rng(3).random((2000,108))
    for i in range(14):
        frame_options = opts.copy()
        frame_options[:,190] = i/20.
        policy.update(state,frame_options[0],.2,state,frame_options,online=True)
    assert 1 < len(policy.replay) < 14
    assert policy.replay_nbytes() <= policy.replay_byte_limit
    assert policy.replay[-1][4].geometry is policy.replay[-2][4].geometry
    np.testing.assert_array_equal(np.asarray(policy.replay[-1][4]),frame_options)
    policy.save()
    with np.load(policy.path) as checkpoint:
        assert len(checkpoint["geometry_sizes"]) == 1
        assert "choices" not in checkpoint
    restored = ScorePolicy(tmp_path,STATE_DIM,ACTION_DIM)
    assert restored.updates == 14 and len(restored.replay) == len(policy.replay)
    np.testing.assert_array_equal(np.asarray(restored.replay[-1][4]),frame_options)
    np.testing.assert_allclose(restored.values(state,frame_options),policy.values(state,frame_options))


def test_short_pretraining_checkpoint_uses_slow_online_learning_immediately(tmp_path):
    state = np.ones(STATE_DIM,np.float32)
    options = np.eye(ACTION_DIM,dtype=np.float32)[:2]
    original = ScorePolicy(tmp_path,STATE_DIM,ACTION_DIM)
    original.update(state,options[0],2.,None,None)
    original.pretrained = True
    original.save()
    restored = ScorePolicy(tmp_path,STATE_DIM,ACTION_DIM)
    assert restored.pretrained and restored.updates == 1
    before = restored.encoder.copy()
    restored.update(state,options[1],-2.,None,None,online=True)
    np.testing.assert_array_equal(restored.encoder,before)


def replay_checkpoint(policy, layout, count=3, candidates=16):
    state = np.arange(count * STATE_DIM, dtype=np.float32).reshape(count, STATE_DIM)
    values = np.arange(candidates * ACTION_DIM, dtype=np.float32).reshape(candidates, ACTION_DIM)
    payload = dict(states=state, following=state + 1, actions=state[:, :ACTION_DIM],
                   rewards=np.arange(count, dtype=np.float64), sizes=np.full(count, candidates),
                   updates=count)
    if layout == "dense":
        payload["choices"] = np.tile(values, (count, 1))
    else:
        payload.update(geometry=values[:, :190], geometry_sizes=[candidates],
                       geometry_ids=np.zeros(count, np.int64),
                       pixel_choices=np.tile(values[:, 190:], (count, 1)))
    for index, value in enumerate(policy._parameters()):
        payload[f"arr_{index}"] = value
    return payload


@pytest.mark.parametrize("layout", ("dense", "packed"))
def test_rejects_total_uncompressed_replay_before_loading_payload(tmp_path, monkeypatch, layout):
    policy = ScorePolicy(tmp_path, STATE_DIM, ACTION_DIM, hidden_dim=4)
    payload = replay_checkpoint(policy, layout, candidates=200)
    for key in ("states", "actions", "following", "choices", "geometry", "pixel_choices"):
        if key in payload:
            payload[key] = np.zeros_like(payload[key])
    np.savez_compressed(policy.path, **payload)
    policy.replay_byte_limit = sum(np.asarray(a).nbytes for k, a in payload.items()
                                   if k in ("choices", "geometry", "pixel_choices")) + 1
    assert policy.path.stat().st_size < policy.replay_byte_limit
    guard_large_array_reads(monkeypatch)
    with pytest.raises(ValueError):
        policy._restore(None, None)


def guard_large_array_reads(monkeypatch):
    read_array = np.lib.format.read_array
    def small_fields_only(stream, *args, **kwargs):
        assert stream.name not in {"states.npy", "following.npy", "actions.npy", "choices.npy",
                                   "geometry.npy", "pixel_choices.npy", "rewards.npy"}, stream.name
        return read_array(stream, *args, **kwargs)
    monkeypatch.setattr(np.lib.format, "read_array", small_fields_only)


@pytest.mark.parametrize("layout", ("dense", "packed"))
def test_candidate_count_mismatch_is_rejected_before_feature_array_load(tmp_path, monkeypatch, layout):
    policy = ScorePolicy(tmp_path, STATE_DIM, ACTION_DIM, hidden_dim=4)
    payload = replay_checkpoint(policy, layout)
    key = "choices" if layout == "dense" else "pixel_choices"
    payload[key] = payload[key][:-1]
    np.savez_compressed(policy.path, **payload)
    guard_large_array_reads(monkeypatch)
    with pytest.raises(ValueError):
        policy._restore(None, None)


def test_npy_header_must_match_zip_member_size_before_allocation(tmp_path, monkeypatch):
    policy = ScorePolicy(tmp_path, STATE_DIM, ACTION_DIM, hidden_dim=4)
    payload = replay_checkpoint(policy, "dense")
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, dict(descr="<f4", fortran_order=False,
                                                     shape=payload["choices"].shape))
    with zipfile.ZipFile(policy.path, "w", zipfile.ZIP_DEFLATED) as archive:
        for key, array in payload.items():
            output = io.BytesIO()
            np.save(output, array)
            archive.writestr(key + ".npy", header.getvalue() if key == "choices" else output.getvalue())
    guard_large_array_reads(monkeypatch)
    with pytest.raises(ValueError):
        policy._restore(None, None)


def test_raw_array_with_checkpoint_filename_is_rejected_before_loading(tmp_path, monkeypatch):
    policy = ScorePolicy(tmp_path, STATE_DIM, ACTION_DIM, hidden_dim=4)
    with policy.path.open("wb") as stream:
        np.save(stream, np.zeros(10, dtype=np.float32))
    monkeypatch.setattr(np.lib.format, "read_array", lambda *a, **kw: pytest.fail("raw array loaded"))
    with pytest.raises((ValueError, zipfile.BadZipFile)):
        policy._restore(None, None)


@pytest.mark.parametrize("layout", ("dense", "packed"))
@pytest.mark.parametrize("order", ("C", "F"))
def test_restore_streams_candidates_into_independent_replay_rows(tmp_path, layout, order, monkeypatch):
    policy = ScorePolicy(tmp_path, STATE_DIM, ACTION_DIM, hidden_dim=4)
    payload = replay_checkpoint(policy, layout, candidates=1000)
    for key in ("states", "following", "actions", "geometry", "pixel_choices", "choices"):
        if key in payload:
            payload[key] = np.array(payload[key], order=order)
    np.savez_compressed(policy.path, **payload)
    guard_large_array_reads(monkeypatch)
    restored = ScorePolicy(tmp_path, STATE_DIM, ACTION_DIM, hidden_dim=4)
    for i, (state, action, reward, following, options) in enumerate(restored.replay):
        np.testing.assert_array_equal(state, payload["states"][i])
        np.testing.assert_array_equal(action, payload["actions"][i])
        np.testing.assert_array_equal(following, payload["following"][i])
        assert reward == payload["rewards"][i]
        assert options.geometry is restored.replay[0][4].geometry
        assert options.pixels.flags.owndata and options.geometry.flags.owndata
        np.testing.assert_array_equal(np.asarray(options), np.arange(1000 * ACTION_DIM).reshape(1000, ACTION_DIM))


@pytest.mark.parametrize("layout", ("dense", "packed"))
def test_restore_peak_allocations_fit_payload_plus_bounded_workspace(tmp_path, layout):
    policy = ScorePolicy(tmp_path, STATE_DIM, ACTION_DIM, hidden_dim=4)
    payload = replay_checkpoint(policy, layout, candidates=8000)
    np.savez_compressed(policy.path, **payload)
    replay_bytes = sum(np.asarray(value).nbytes for key, value in payload.items()
                       if key != "updates" and not key.startswith("arr_"))
    del payload
    tracemalloc.start()
    try:
        policy._restore(None, None)
        current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert current >= policy.replay_nbytes() - 1024
    assert peak <= replay_bytes + 1024 * 1024


def test_legacy_padding_counts_toward_restore_budget_before_allocation(tmp_path, monkeypatch):
    old = ScorePolicy(tmp_path, 3, 3, hidden_dim=4)
    state = np.ones(3, np.float32)
    options = np.eye(3, dtype=np.float32)
    old.update(state, options[0], 1., state, options)
    old.save()
    larger = ScorePolicy(tmp_path / "new", STATE_DIM, ACTION_DIM, hidden_dim=4)
    larger.path = old.path
    larger.replay_byte_limit = 4096
    guard_large_array_reads(monkeypatch)
    with pytest.raises(ValueError):
        larger._restore(3, 3)


@pytest.mark.parametrize("entry", ("migration", "sync"))
def test_application_rejects_wrong_parameter_shapes_without_loading_them(tmp_path, monkeypatch, entry):
    from play_runtime.github_sync import _validate_policy_npz
    from play_runtime.vision_score_run import ScoreRun

    path = tmp_path / "score_policy_v1.npz"
    wrong = np.zeros((3, 4), dtype=np.float32)
    np.savez_compressed(path, wrong, wrong, wrong, wrong)
    monkeypatch.setattr(np.lib.format, "read_array", lambda *a, **kw: pytest.fail("wrong weights loaded"))
    if entry == "sync":
        with pytest.raises(ValueError):
            _validate_policy_npz(path)
    else:
        monkeypatch.setattr(ScoreRun, "_bundled_seed_policy_path", lambda self: None)
        fresh = ScoreRun._load_or_migrate_policy(object.__new__(ScoreRun), tmp_path)
        assert not fresh.updates
        assert (tmp_path / "score_policy_v1.legacy.npz").exists()


@pytest.mark.parametrize("invalid_field", ("incomplete_replay", "integer_weights"))
def test_migration_requires_valid_v519_checkpoint(tmp_path, monkeypatch, invalid_field):
    from play_runtime.vision_score_run import ScoreRun

    old = ScorePolicy(tmp_path, 384, 48, hidden_dim=64)
    if invalid_field == "incomplete_replay":
        np.savez_compressed(old.path, *old._parameters(), states=np.zeros((1, 384), np.float32))
    else:
        np.savez_compressed(old.path, *(a.astype(np.int32) for a in old._parameters()))
    monkeypatch.setattr(ScoreRun, "_bundled_seed_policy_path", lambda self: None)
    ScoreRun._load_or_migrate_policy(object.__new__(ScoreRun), tmp_path)
    assert (tmp_path / "score_policy_v1.legacy.npz").exists()
    assert not list(tmp_path.glob("score_policy_v1.legacy_384x48*.bak"))


def test_sync_update_count_comes_from_the_original_shared_checkpoint(tmp_path, monkeypatch):
    from play_runtime.github_sync import _read_policy_updates
    import play_runtime.vision_score_policy as policy_module

    policy = ScorePolicy(tmp_path, STATE_DIM, ACTION_DIM)
    path = tmp_path / "downloaded-policy.npz"
    np.savez_compressed(path, *policy._parameters(), updates=7)
    replacement = tmp_path / "replacement.npz"
    np.savez_compressed(replacement, *policy._parameters(), updates=99)
    read_header = policy_module._checkpoint_header
    def replace_while_reading(archive, key):
        if replacement.exists():
            path.rename(path.with_suffix(".previous"))
            os.replace(replacement, path)
        return read_header(archive, key)
    monkeypatch.setattr(policy_module, "_checkpoint_header", replace_while_reading)
    assert _read_policy_updates(path) == 7
    assert not replacement.exists()
    assert _read_policy_updates(path) == 99


def test_migration_preserves_original_on_temporary_read_error(tmp_path, monkeypatch):
    from play_runtime.vision_score_run import ScoreRun
    import play_runtime.vision_score_policy as policy_module

    policy = ScorePolicy(tmp_path, STATE_DIM, ACTION_DIM)
    policy.save()
    def denied(*args, **kwargs):
        raise PermissionError("temporary access failure")
    monkeypatch.setattr(policy_module, "_checkpoint_header", denied)
    with pytest.raises(PermissionError):
        ScoreRun._load_or_migrate_policy(object.__new__(ScoreRun), tmp_path)
    assert policy.path.is_file()
    assert not list(tmp_path.glob("*legacy*"))


def test_migration_preserves_policy_when_zip_translates_an_io_error(tmp_path, monkeypatch):
    from play_runtime.vision_score_run import ScoreRun

    policy = ScorePolicy(tmp_path, STATE_DIM, ACTION_DIM)
    policy.save()
    def denied(source):
        raise PermissionError("temporary directory read failure")
    monkeypatch.setattr(zipfile, "_EndRecData", denied)
    monkeypatch.setattr(ScoreRun, "_bundled_seed_policy_path", lambda self: None)
    with pytest.raises(PermissionError):
        ScoreRun._load_or_migrate_policy(object.__new__(ScoreRun), tmp_path)
    assert policy.path.is_file()
    assert not list(tmp_path.glob("*legacy*"))


def test_sync_does_not_treat_temporary_io_as_a_missing_model(tmp_path, monkeypatch):
    from play_runtime.github_sync import _read_policy_updates
    import play_runtime.vision_score_policy as policy_module

    policy = ScorePolicy(tmp_path, STATE_DIM, ACTION_DIM)
    policy.save()
    def denied(*args, **kwargs):
        raise PermissionError("temporary read failure")
    monkeypatch.setattr(policy_module, "_checkpoint_header", denied)
    with pytest.raises(PermissionError):
        _read_policy_updates(policy.path)


def test_migration_keeps_replacement_that_arrives_during_validation(tmp_path, monkeypatch):
    from play_runtime.vision_score_run import ScoreRun
    import play_runtime.vision_score_policy as policy_module

    policy = ScorePolicy(tmp_path, STATE_DIM, ACTION_DIM)
    replacement = tmp_path / "replacement.npz"
    np.savez_compressed(replacement, *policy._parameters(), updates=7)
    wrong = np.zeros((3, 4), dtype=np.float32)
    np.savez_compressed(policy.path, wrong, wrong, wrong, wrong)
    read_header = policy_module._checkpoint_header
    def replace_while_reading(archive, key):
        if replacement.exists():
            policy.path.rename(policy.path.with_suffix(".previous"))
            os.replace(replacement, policy.path)
        return read_header(archive, key)
    monkeypatch.setattr(policy_module, "_checkpoint_header", replace_while_reading)
    with pytest.raises(OSError, match="changed during validation"):
        ScoreRun._load_or_migrate_policy(object.__new__(ScoreRun), tmp_path)
    assert not list(tmp_path.glob("*legacy*"))
    assert ScorePolicy(tmp_path, STATE_DIM, ACTION_DIM).updates == 7


@pytest.mark.skipif(os.name != "nt", reason="Windows handle-based migration")
def test_legacy_backup_uses_verified_file_after_identity_check(tmp_path, monkeypatch):
    from play_runtime.vision_score_run import ScoreRun

    legacy = ScorePolicy(tmp_path, 384, 48, hidden_dim=64)
    legacy.save()
    original = legacy.path.read_bytes()
    replacement = ScorePolicy(tmp_path / "replacement", STATE_DIM, ACTION_DIM)
    replacement.updates = 11
    replacement.save()
    same = os.path.samestat
    def replace_after_check(a, b):
        result = same(a, b)
        if result and replacement.path.is_file():
            legacy.path.rename(legacy.path.with_suffix(".previous"))
            os.replace(replacement.path, legacy.path)
        return result
    monkeypatch.setattr(os.path, "samestat", replace_after_check)
    monkeypatch.setattr(ScoreRun, "_bundled_seed_policy_path", lambda self: None)
    restored = ScoreRun._load_or_migrate_policy(object.__new__(ScoreRun), tmp_path)
    assert restored.updates == 11
    assert ScorePolicy(tmp_path, STATE_DIM, ACTION_DIM).updates == 11
    assert (tmp_path / "score_policy_v1.legacy_384x48.bak").read_bytes() == original


@pytest.mark.parametrize("case", ("member_count", "directory_size", "unexpected_name"))
def test_container_limits_are_checked_before_numpy_opens_archive(tmp_path, monkeypatch, case):
    import play_runtime.vision_score_policy as policy_module

    model = ScorePolicy(tmp_path, STATE_DIM, ACTION_DIM, hidden_dim=4)
    extra = {"unexpected": np.zeros(1, np.float32)} if case == "unexpected_name" else {}
    np.savez(model.path, *model._parameters(), **extra)
    if case == "member_count":
        monkeypatch.setattr(policy_module, "_MAX_POLICY_MEMBERS", 3, raising=False)
    if case == "directory_size":
        monkeypatch.setattr(policy_module, "_MAX_POLICY_DIRECTORY_BYTES", 50, raising=False)
    monkeypatch.setattr(np.lib.npyio, "NpzFile", lambda *a, **kw: pytest.fail("NumPy opened archive"))
    with pytest.raises(ValueError):
        model._restore(None, None)


def test_container_limits_accept_a_checkpoint_on_the_boundary(tmp_path, monkeypatch):
    import play_runtime.vision_score_policy as policy_module

    policy = ScorePolicy(tmp_path, STATE_DIM, ACTION_DIM, hidden_dim=4)
    np.savez(policy.path, *policy._parameters())
    with policy.path.open("rb") as source:
        directory_size = zipfile._EndRecData(source)[zipfile._ECD_SIZE]
    monkeypatch.setattr(policy_module, "_MAX_POLICY_MEMBERS", 4, raising=False)
    monkeypatch.setattr(policy_module, "_MAX_POLICY_DIRECTORY_BYTES", directory_size, raising=False)
    restored = ScorePolicy(tmp_path, STATE_DIM, ACTION_DIM, hidden_dim=4)
    np.testing.assert_array_equal(restored.encoder, policy.encoder)


def test_seed_copy_preserves_checkpoint_created_during_seed_lookup(tmp_path, monkeypatch):
    from play_runtime.vision_score_run import ScoreRun

    seed = ScorePolicy(tmp_path / "seed", STATE_DIM, ACTION_DIM)
    seed.updates = 2
    seed.save()
    concurrent = ScorePolicy(tmp_path, STATE_DIM, ACTION_DIM)
    concurrent.updates = 17
    def seed_after_new_checkpoint(self):
        concurrent.save()
        return seed.path
    monkeypatch.setattr(ScoreRun, "_bundled_seed_policy_path", seed_after_new_checkpoint)
    ScoreRun._copy_seed_if_missing(object.__new__(ScoreRun), tmp_path)
    assert ScorePolicy(tmp_path, STATE_DIM, ACTION_DIM).updates == 17


@pytest.mark.skipif(os.name != "nt", reason="Windows handle-based migration")
def test_backup_collision_keeps_source_and_existing_backup(tmp_path):
    from play_runtime.vision_policy_evidence import open_shared
    from play_runtime.vision_score_run import _backup_open_checkpoint

    policy = ScorePolicy(tmp_path, 384, 48, hidden_dim=64)
    policy.save()
    backup = tmp_path / "score_policy_v1.legacy_384x48.bak"
    backup.write_bytes(b"prior backup")
    with open_shared(policy.path) as source, pytest.raises(OSError):
        _backup_open_checkpoint(source, backup)
    assert backup.read_bytes() == b"prior backup"
    assert ScorePolicy(tmp_path, 384, 48, hidden_dim=64).encoder.shape == (384, 64)


def test_unsupported_handle_migration_preserves_original(tmp_path, monkeypatch):
    from play_runtime.vision_policy_evidence import open_shared
    from play_runtime.vision_score_run import _backup_open_checkpoint

    policy = ScorePolicy(tmp_path, 384, 48, hidden_dim=64)
    policy.save()
    backup = tmp_path / "score_policy_v1.legacy_384x48.bak"
    with open_shared(policy.path) as source, monkeypatch.context() as patch:
        patch.setattr(os, "name", "posix")
        with pytest.raises(OSError, match="requires Windows"):
            _backup_open_checkpoint(source, backup)
    assert not backup.exists() and policy.path.is_file()
