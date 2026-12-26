from __future__ import annotations

import ast
from pathlib import Path
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from play_runtime import vision_session as vs
from play_runtime.vision_hideout_rl import VisionHideoutPolicyRL
from play_runtime.vision_loot_rl import GroundLootLabel, VisionLootPolicyRL
from play_runtime.vision_portal_rl import PortalDetection, VisionPortalPolicyRL


def _contains_name(node: ast.AST, target: str) -> bool:
    return any(isinstance(n, ast.Name) and n.id == target for n in ast.walk(node))


def _contains_attr(node: ast.AST, target: str) -> bool:
    return any(isinstance(n, ast.Attribute) and n.attr == target for n in ast.walk(node))


def _load_live_aux_harness():
    src = Path(vs.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(vs.__file__))
    target_block = None
    for node in ast.walk(tree):
        for body_attr in ("body", "orelse", "finalbody"):
            stmts = getattr(node, body_attr, None)
            if not isinstance(stmts, list):
                continue
            has_portal_obs = any(
                isinstance(s, ast.If)
                and _contains_name(s.test, "vision_portal_rl")
                and _contains_attr(s, "observe_outcome")
                for s in stmts
            )
            has_worker = any(isinstance(s, ast.FunctionDef) and s.name == "worker" for s in stmts)
            if has_portal_obs and has_worker:
                target_block = stmts
                break
        if target_block is not None:
            break
    assert target_block is not None

    start_idx = next(
        i
        for i, s in enumerate(target_block)
        if isinstance(s, ast.If)
        and _contains_name(s.test, "vision_portal_rl")
        and _contains_attr(s, "observe_outcome")
    )
    end_idx = next(
        i
        for i, s in enumerate(target_block)
        if i > start_idx
        and isinstance(s, ast.If)
        and _contains_name(s.test, "vision_loot_rl")
        and _contains_attr(s, "decide")
    )
    worker_def = next(s for s in target_block if isinstance(s, ast.FunctionDef) and s.name == "worker")

    aux_stmts = [
        s
        for s in target_block[start_idx : end_idx + 1]
        if not (isinstance(s, ast.If) and _contains_name(s.test, "vision_move_rl"))
    ]

    wrapper_src = """
def _run_aux_turn(ctx):
    pure_vision_ai = ctx["pure_vision_ai"]
    vision_portal_rl = ctx["vision_portal_rl"]
    vision_hideout_rl = ctx["vision_hideout_rl"]
    vision_loot_rl = ctx["vision_loot_rl"]
    atlas_controller = ctx["atlas_controller"]
    _AtlasState = ctx["_AtlasState"]
    screen_check_exc = ctx["screen_check_exc"]
    zone_kind = ctx["zone_kind"]
    after = ctx["after"]
    frame = ctx["frame"]
    shot = ctx["shot"]
    rect = ctx["rect"]
    bot = ctx["bot"]
    lost = ctx["lost"]
    diag = ctx["diag"]
    combat_rl_engaged_now = ctx["combat_rl_engaged_now"]
    ranged = ctx["ranged"]
    bindings = ctx["bindings"]
    clicks = ctx["clicks"]
    reset_opportunity = ctx["reset_opportunity"]
    _point = ctx["_point"]
    _plan = ctx["_plan"]
    prediction = ctx["prediction"]
    keys = ctx["keys"]
    target_pixel = ctx["target_pixel"]
    drop = ctx["drop"]
    has_left = ctx["has_left"]
    has_right = ctx["has_right"]
    has_click = ctx["has_click"]
    has_move = ctx["has_move"]
    left_only_click_streak = ctx["left_only_click_streak"]
    worker_cooldown_until = ctx["worker_cooldown_until"]
    perf_hideout_portal_acked = ctx.get("perf_hideout_portal_acked", False)
    before = None
    completed = 0.0
    veto_hit = False
    cooldown_hit = False
    mouse_curve_dispatched = ctx["mouse_curve_dispatched"]
    aim_checked = True
    last_screen = (frame, after + 0.01)
    aim = None
    decision = None
    ppo_active = False
    eff_keys = []
    slots = {}
    verified_roles = {}
    demo = ctx["demo"]
    hwnd = 1
    guard = ctx["guard"]
    liveness = ctx["liveness"]
    raise_liveness_block = ctx["raise_liveness_block"]
    actions = ctx["actions"]
    route_decision_active = False
    route_runtime = None
    release_held_inputs = ctx["release_held_inputs"]
    clear_transient_lost = ctx["clear_transient_lost"]
    record_sticky = ctx["record_sticky"]
    record_lost = ctx["record_lost"]
    session = ctx["session"]
    executed = ctx["executed"]
    followups = []
    sent = []
    use_sustained = False
    _move_rl_candidate = None
    _move_rl_hold_acked = False
    _move_rl_nonmove_hit = False
    _move_rl_ack_seq = None
    __AUX_PLACEHOLDER__
    eff_prediction = prediction
    eff_target_pixel = target_pixel
    eff_keys = list(eff_prediction.get("keys", [])) if isinstance(eff_prediction, dict) else []
    redirect = ctx.get("redirect")
    if redirect is not None:
        eff_prediction, eff_target_pixel = redirect(eff_prediction, eff_target_pixel)
        eff_keys = list(eff_prediction.get("keys", [])) if isinstance(eff_prediction, dict) else []
    __WORKER_PLACEHOLDER__
    worker_calls = ctx.get("worker_calls") or []
    worker_results = []
    for act, prm in worker_calls:
        worker_results.append(worker(act, prm))
    ctx["prediction"] = prediction
    ctx["target_pixel"] = target_pixel
    ctx["eff_prediction"] = eff_prediction
    ctx["eff_target_pixel"] = eff_target_pixel
    ctx["worker_cooldown_until"] = worker_cooldown_until
    ctx["perf_hideout_portal_acked"] = perf_hideout_portal_acked
    ctx["worker_results"] = worker_results
    ctx["portal_rl_handled"] = _portal_rl_handled
    ctx["loot_rl_handled"] = _loot_rl_handled
    ctx["cooldown_hit"] = cooldown_hit
    ctx["veto_hit"] = veto_hit
    ctx["sent"] = sent
    return ctx
"""
    wrapper_mod = ast.parse(wrapper_src)
    wrapper_fn = wrapper_mod.body[0]
    new_body = []
    for stmt in wrapper_fn.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Name):
            if stmt.value.id == "__AUX_PLACEHOLDER__":
                new_body.extend(aux_stmts)
                continue
            if stmt.value.id == "__WORKER_PLACEHOLDER__":
                new_body.append(worker_def)
                continue
        new_body.append(stmt)
    wrapper_fn.body = new_body
    ast.fix_missing_locations(wrapper_mod)

    ns = dict(vs.__dict__)
    exec(compile(wrapper_mod, str(vs.__file__), "exec"), ns)
    return ns["_run_aux_turn"], ns


class FakeDiag:
    def __init__(self) -> None:
        self.inputs = []
        self.gates = []
        self.drops = []
        self.vetos = []
        self.predictions = []
        self.loot_snaps = []
        self.portal_snaps = []
        self.hideout_snaps = []

    def record_input(self, action, *, labels=None, duration_ms=0.0):
        self.inputs.append((action, labels, duration_ms))

    def record_gate(self, name):
        self.gates.append(name)

    def record_drop(self, name):
        self.drops.append(name)

    def record_veto(self, code, msg, detail=""):
        self.vetos.append((code, msg, detail))

    def record_prediction(self, pred):
        self.predictions.append(pred)

    def record_vision_loot_rl(self, snap):
        self.loot_snaps.append(dict(snap))

    def record_vision_portal_rl(self, snap):
        self.portal_snaps.append(dict(snap))

    def record_vision_hideout_rl(self, snap):
        self.hideout_snaps.append(dict(snap))

    def record_liveness(self, snap):
        pass

    def record_attack_response(self, *args, **kwargs):
        pass


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now


def _base_ctx(
    *,
    zone_kind: str = "field",
    after: float = 100.0,
    vision_loot_rl=None,
    vision_portal_rl=None,
    vision_hideout_rl=None,
    call_worker=None,
    rect=(10, 20, 960, 576),
    worker_calls=None,
    redirect=None,
    worker_cooldown_until: float = 0.0,
    mouse_curve_dispatched: bool = False,
):
    frame = np.zeros((576, 960, 3), dtype=np.uint8)
    diag = FakeDiag()
    lost = threading.Event()
    bot = SimpleNamespace(call_worker=call_worker or (lambda action, params: {"ok": True}))
    demo = SimpleNamespace(_client=lambda hwnd: rect)
    liveness = SimpleNamespace(preflight=lambda: SimpleNamespace(allow_play=True))
    actions = SimpleNamespace(last_hold_was_keep=False)
    clicks = SimpleNamespace(reset_pair=lambda: None)

    def _point(pred, shot, frame_bgr):
        cx, cy = pred["cursor"]
        return {"x": int(round(rect[0] + cx * rect[2])), "y": int(round(rect[1] + cy * rect[3]))}

    def _plan(keys_arg, bindings_arg, pt):
        return [("click", pt)] if pt else None

    return {
        "pure_vision_ai": True,
        "vision_portal_rl": vision_portal_rl,
        "vision_hideout_rl": vision_hideout_rl,
        "vision_loot_rl": vision_loot_rl,
        "atlas_controller": None,
        "_AtlasState": None,
        "screen_check_exc": None,
        "zone_kind": zone_kind,
        "after": after,
        "frame": frame,
        "shot": {"rect": rect},
        "rect": rect,
        "bot": bot,
        "lost": lost,
        "diag": diag,
        "combat_rl_engaged_now": False,
        "ranged": SimpleNamespace(permit=None),
        "bindings": {"mouse_left": "mouse_left"},
        "clicks": clicks,
        "reset_opportunity": lambda: None,
        "_point": _point,
        "_plan": _plan,
        "prediction": {"keys": [], "cursor": [0.5, 0.5], "confidence": 0.0},
        "keys": [],
        "target_pixel": None,
        "drop": "",
        "has_left": False,
        "has_right": False,
        "has_click": False,
        "has_move": False,
        "left_only_click_streak": 0,
        "worker_cooldown_until": worker_cooldown_until,
        "mouse_curve_dispatched": mouse_curve_dispatched,
        "demo": demo,
        "guard": lambda: None,
        "liveness": liveness,
        "raise_liveness_block": lambda snap: (_ for _ in ()).throw(AssertionError("blocked")),
        "actions": actions,
        "release_held_inputs": lambda: None,
        "clear_transient_lost": lambda: None,
        "record_sticky": lambda *a, **k: None,
        "record_lost": lambda *a, **k: None,
        "session": SimpleNamespace(worker=None),
        "executed": lambda action, params, bindings: [],
        "worker_calls": worker_calls or [],
        "redirect": redirect,
    }


def _make_loot_policy(tmp_path: Path, cx: float = 0.50, cy: float = 0.50) -> VisionLootPolicyRL:
    rl = VisionLootPolicyRL(tmp_path, model_hash="loot_t")
    lbl = GroundLootLabel(
        cx=cx,
        cy=cy,
        bw=80,
        bh=20,
        confidence=0.92,
        dist_from_center=0.05,
        border_cov=0.9,
        edge_strength=200.0,
    )
    orig_decide = rl.decide

    def _patched_decide(frame_bgr, **kwargs):
        kwargs.setdefault("detected_labels", [lbl])
        kwargs.setdefault("deterministic", True)
        return orig_decide(frame_bgr, **kwargs)

    rl.decide = _patched_decide
    return rl


def _make_portal_policy(tmp_path: Path, *, portal: PortalDetection | None = None, map_completed: bool = True) -> VisionPortalPolicyRL:
    rl = VisionPortalPolicyRL(tmp_path, model_hash="portal_t")
    orig_decide = rl.decide

    def _patched_decide(frame_bgr, **kwargs):
        kwargs["map_completed"] = map_completed
        kwargs["deterministic"] = True
        if portal is not None:
            kwargs["detected_portal"] = portal
        return orig_decide(frame_bgr, **kwargs)

    rl.decide = _patched_decide
    return rl


def _make_hideout_policy(
    tmp_path: Path,
    *,
    stash_open: bool = False,
    depositable_slots=None,
    activate_button_pt=None,
    detected_portal=None,
) -> VisionHideoutPolicyRL:
    rl = VisionHideoutPolicyRL(tmp_path, model_hash="hideout_t")
    orig_decide = rl.decide

    def _patched_decide(frame_bgr, **kwargs):
        kwargs["stash_open"] = stash_open
        kwargs["depositable_slots"] = depositable_slots
        kwargs["activate_button_pt"] = activate_button_pt
        kwargs["detected_portal"] = detected_portal
        kwargs["deterministic"] = True
        return orig_decide(frame_bgr, **kwargs)

    rl.decide = _patched_decide
    return rl


def _patch_harness_env(monkeypatch, ns, clock, cursor_xy):
    monkeypatch.setattr(vs.time, "monotonic", clock)
    monkeypatch.setattr("play_runtime.vision_loot_rl.time.monotonic", clock)
    monkeypatch.setattr("play_runtime.vision_portal_rl.time.monotonic", clock)
    monkeypatch.setattr("play_runtime.vision_hideout_rl.time.monotonic", clock)
    monkeypatch.setattr(vs, "_hands_off", lambda **kwargs: None)
    monkeypatch.setattr(vs, "_cursor_position", lambda: cursor_xy())
    ns["_hands_off"] = lambda **kwargs: None
    ns["_cursor_position"] = lambda: cursor_xy()


def test_loot_pickup_ack_only_on_accepted_matching_click_once(tmp_path, monkeypatch):
    run_turn, ns = _load_live_aux_harness()
    clock = FakeClock(100.0)
    cur = [0, 0]
    _patch_harness_env(monkeypatch, ns, clock, lambda: (cur[0], cur[1]))
    rl = _make_loot_policy(tmp_path, cx=0.50, cy=0.50)
    expected_x, expected_y = 490, 308

    calls = []

    def fake_worker(action, params):
        calls.append((action, dict(params)))
        if action == "mouse_curve":
            cur[0], cur[1] = params["x"], params["y"]
        return {"ok": True}

    clock.now = 100.05
    ctx = _base_ctx(
        after=100.0,
        vision_loot_rl=rl,
        call_worker=fake_worker,
        worker_calls=[
            ("mouse_curve", {"x": expected_x, "y": expected_y, "duration": 55}),
            ("click", {"button": "left", "x": expected_x, "y": expected_y, "aimed": True, "holdMs": 40}),
            ("click", {"button": "left", "x": expected_x, "y": expected_y, "aimed": True, "holdMs": 40}),
        ],
    )
    run_turn(ctx)

    assert rl.decisions == 1
    assert rl.attempts == 1
    assert ctx["diag"].loot_snaps[-1]["decisions"] == 1
    assert len(calls) == 3

    clock.now = 101.0
    ctx2 = _base_ctx(after=100.95, vision_loot_rl=rl, call_worker=fake_worker)
    rl.decide = lambda frame_bgr, **kwargs: None
    run_turn(ctx2)
    assert rl.pickups == 0
    assert rl.learns == 0
    assert rl._pending is None


def test_loot_pickup_not_acked_on_prediction_only_redirect_cooldown_stale_or_next_frame(tmp_path, monkeypatch):
    run_turn, ns = _load_live_aux_harness()
    clock = FakeClock(100.0)
    cur = [490, 308]
    _patch_harness_env(monkeypatch, ns, clock, lambda: (cur[0], cur[1]))

    rl_pred_only = _make_loot_policy(tmp_path / "p1")
    ctx = _base_ctx(after=100.0, vision_loot_rl=rl_pred_only, worker_calls=[])
    run_turn(ctx)
    assert rl_pred_only.decisions == 0
    assert rl_pred_only.attempts == 0

    rl_pred_only.decide = lambda frame_bgr, **kwargs: None
    ctx_next = _base_ctx(
        after=100.1,
        vision_loot_rl=rl_pred_only,
        worker_calls=[("click", {"button": "left", "x": 490, "y": 308, "aimed": True, "holdMs": 40})],
    )
    clock.now = 100.12
    run_turn(ctx_next)
    assert rl_pred_only.decisions == 0
    assert rl_pred_only.attempts == 0

    rl_redir = _make_loot_policy(tmp_path / "p2")
    cur[0], cur[1] = 500, 308
    clock.now = 100.05
    ctx_redir = _base_ctx(
        after=100.0,
        vision_loot_rl=rl_redir,
        redirect=lambda pred, pt: ({"keys": ["mouse_left"], "cursor": [0.51, 0.50], "confidence": 0.9}, {"x": 500, "y": 308}),
        worker_calls=[("click", {"button": "left", "x": 500, "y": 308, "aimed": True, "holdMs": 40})],
    )
    run_turn(ctx_redir)
    assert rl_redir.decisions == 0

    rl_res_mismatch = _make_loot_policy(tmp_path / "p2b")
    cur[0], cur[1] = 490, 308
    ctx_res_mismatch = _base_ctx(
        after=100.0,
        vision_loot_rl=rl_res_mismatch,
        call_worker=lambda action, params: {"ok": True, "x": 491, "y": 308},
        worker_calls=[("click", {"button": "left", "x": 490, "y": 308, "aimed": True, "holdMs": 40})],
    )
    run_turn(ctx_res_mismatch)
    assert rl_res_mismatch.decisions == 0

    rl_cd = _make_loot_policy(tmp_path / "p3")
    ctx_cd = _base_ctx(
        after=100.0,
        vision_loot_rl=rl_cd,
        call_worker=lambda action, params: {"ok": True, "cooldown": True},
        worker_calls=[("click", {"button": "left", "x": 490, "y": 308, "aimed": True, "holdMs": 40})],
    )
    run_turn(ctx_cd)
    assert rl_cd.decisions == 0
    assert ctx_cd["cooldown_hit"] is True

    rl_stale = _make_loot_policy(tmp_path / "p4")
    def _advance_to_stale(pred, pt):
        clock.now = 100.55
        return pred, pt

    clock.now = 100.05
    ctx_stale = _base_ctx(
        after=100.0,
        vision_loot_rl=rl_stale,
        redirect=_advance_to_stale,
        worker_calls=[("click", {"button": "left", "x": 490, "y": 308, "aimed": True, "holdMs": 40})],
    )
    run_turn(ctx_stale)
    assert rl_stale.decisions == 0


def test_portal_open_portal_ack_and_rejection_and_bounded_cooldown(tmp_path, monkeypatch):
    run_turn, ns = _load_live_aux_harness()
    clock = FakeClock(200.0)
    _patch_harness_env(monkeypatch, ns, clock, lambda: (0, 0))

    rl_ok = _make_portal_policy(tmp_path / "ok", portal=None, map_completed=True)
    calls = []
    ctx = _base_ctx(
        after=200.0,
        vision_portal_rl=rl_ok,
        call_worker=lambda action, params: (calls.append((action, dict(params))), {"ok": True})[1],
    )
    clock.now = 200.05
    run_turn(ctx)
    assert rl_ok.decisions == 1
    assert rl_ok.portal_opens == 0
    assert ctx["portal_rl_handled"] is True
    assert len(calls) == 1

    clock.now = 205.0
    ctx_repeat = _base_ctx(
        after=204.95,
        vision_portal_rl=rl_ok,
        call_worker=lambda action, params: (calls.append((action, dict(params))), {"ok": True})[1],
    )
    run_turn(ctx_repeat)
    assert len(calls) == 1
    assert rl_ok.decisions == 1
    assert rl_ok.portal_opens == 0
    assert rl_ok._offer is None

    rl_cd = _make_portal_policy(tmp_path / "cd", portal=None, map_completed=True)
    clock.now = 200.05
    ctx_cd = _base_ctx(
        after=200.0,
        vision_portal_rl=rl_cd,
        call_worker=lambda action, params: {"ok": True, "cooldown": True},
    )
    run_turn(ctx_cd)
    assert rl_cd.decisions == 0
    assert ctx_cd["portal_rl_handled"] is False
    assert ctx_cd["worker_cooldown_until"] >= 200.55
    assert ctx_cd["diag"].inputs == []

    rl_err = _make_portal_policy(tmp_path / "err", portal=None, map_completed=True)
    ctx_err = _base_ctx(
        after=200.0,
        vision_portal_rl=rl_err,
        call_worker=lambda action, params: {"ok": False, "error": "FAIL"},
    )
    run_turn(ctx_err)
    assert rl_err.decisions == 0
    assert ctx_err["portal_rl_handled"] is False
    assert ctx_err["diag"].inputs == []


def test_portal_click_portal_ack_and_hub_return_and_unacked_no_learn(tmp_path, monkeypatch):
    run_turn, ns = _load_live_aux_harness()
    clock = FakeClock(300.0)
    portal = PortalDetection(cx=0.40, cy=0.40, confidence=0.95, area=900)
    expected_x, expected_y = 394, 250
    cur = [expected_x, expected_y]
    _patch_harness_env(monkeypatch, ns, clock, lambda: (cur[0], cur[1]))

    rl_ok = _make_portal_policy(tmp_path / "ok", portal=portal, map_completed=True)
    clock.now = 300.05
    ctx = _base_ctx(
        after=300.0,
        vision_portal_rl=rl_ok,
        worker_calls=[("click", {"button": "left", "x": expected_x, "y": expected_y, "aimed": True, "holdMs": 40})],
    )
    run_turn(ctx)
    assert rl_ok.decisions == 1

    clock.now = 301.2
    ctx_hub = _base_ctx(after=301.15, zone_kind="hideout", vision_portal_rl=rl_ok)
    run_turn(ctx_hub)
    assert rl_ok.returns == 1
    assert rl_ok.learns == 1

    rl_unacked = _make_portal_policy(tmp_path / "unacked", portal=portal, map_completed=True)
    clock.now = 310.05
    ctx_drop = _base_ctx(
        after=310.0,
        vision_portal_rl=rl_unacked,
        call_worker=lambda action, params: {"ok": True, "cooldown": True},
        worker_calls=[("click", {"button": "left", "x": expected_x, "y": expected_y, "aimed": True, "holdMs": 40})],
    )
    run_turn(ctx_drop)
    assert rl_unacked.decisions == 0

    clock.now = 311.2
    ctx_hub2 = _base_ctx(after=311.15, zone_kind="hideout", vision_portal_rl=rl_unacked)
    run_turn(ctx_hub2)
    assert rl_unacked.returns == 0
    assert rl_unacked.learns == 0


def test_hideout_actions_ack_only_on_accepted_matching_dispatch_atlas_click(tmp_path, monkeypatch):
    run_turn, ns = _load_live_aux_harness()
    clock = FakeClock(400.0)
    cur = [0, 0]
    _patch_harness_env(monkeypatch, ns, clock, lambda: (cur[0], cur[1]))

    def ok_worker(action, params):
        if action == "mouse_curve":
            cur[0], cur[1] = params["x"], params["y"]
        return {"ok": True}

    rl_stash = _make_hideout_policy(tmp_path / "stash", stash_open=True, depositable_slots=[(0.70, 0.55)])
    clock.now = 400.05
    ctx_stash = _base_ctx(after=400.0, zone_kind="hideout", vision_hideout_rl=rl_stash, call_worker=ok_worker)
    run_turn(ctx_stash)
    assert rl_stash.decisions == 1
    assert rl_stash.stash_deposits == 0

    clock.now = 401.5
    rl_stash.decide = lambda frame_bgr, **kwargs: None
    ctx_stash_obs = _base_ctx(after=401.45, zone_kind="hideout", vision_hideout_rl=rl_stash, call_worker=ok_worker)
    run_turn(ctx_stash_obs)
    assert rl_stash.stash_deposits == 0
    assert rl_stash.learns == 0

    rl_act = _make_hideout_policy(tmp_path / "act", stash_open=False, activate_button_pt=(0.45, 0.65))
    clock.now = 410.05
    ctx_act = _base_ctx(after=410.0, zone_kind="hideout", vision_hideout_rl=rl_act, call_worker=ok_worker)
    run_turn(ctx_act)
    assert rl_act.decisions == 1
    assert rl_act.maps_opened == 0

    portal = PortalDetection(cx=0.35, cy=0.45, confidence=0.95, area=900)
    rl_enter = _make_hideout_policy(tmp_path / "enter", stash_open=False, detected_portal=portal)
    clock.now = 420.05
    ctx_enter = _base_ctx(after=420.0, zone_kind="hideout", vision_hideout_rl=rl_enter, call_worker=ok_worker)
    run_turn(ctx_enter)
    assert rl_enter.decisions == 1

    clock.now = 421.5
    ctx_field = _base_ctx(after=421.45, zone_kind="field", vision_hideout_rl=rl_enter, call_worker=ok_worker)
    run_turn(ctx_field)
    assert rl_enter.reentries == 1
    assert rl_enter.learns == 1


def test_hideout_rejected_cooldown_coord_mismatch_and_stop_never_ack(tmp_path, monkeypatch):
    run_turn, ns = _load_live_aux_harness()
    clock = FakeClock(500.0)
    cur = [0, 0]
    _patch_harness_env(monkeypatch, ns, clock, lambda: (cur[0], cur[1]))

    def cd_worker(action, params):
        if action == "mouse_curve":
            cur[0], cur[1] = params["x"], params["y"]
            return {"ok": True}
        return {"ok": True, "cooldown": True}

    portal = PortalDetection(cx=0.35, cy=0.45, confidence=0.95, area=900)
    rl_cd = _make_hideout_policy(tmp_path / "h_cd", detected_portal=portal)
    clock.now = 500.05
    ctx_cd = _base_ctx(after=500.0, zone_kind="hideout", vision_hideout_rl=rl_cd, call_worker=cd_worker)
    run_turn(ctx_cd)
    assert rl_cd.decisions == 0
    assert ctx_cd["worker_cooldown_until"] >= 500.55
    assert ctx_cd["diag"].inputs == []

    clock.now = 501.2
    ctx_field = _base_ctx(after=501.15, zone_kind="field", vision_hideout_rl=rl_cd)
    run_turn(ctx_field)
    assert rl_cd.reentries == 0
    assert rl_cd.learns == 0

    def bad_xy_worker(action, params):
        if action == "mouse_curve":
            cur[0], cur[1] = params["x"], params["y"]
            return {"ok": True}
        return {"ok": True, "x": params["x"] + 5, "y": params["y"]}

    rl_xy = _make_hideout_policy(tmp_path / "h_xy", stash_open=True, depositable_slots=[(0.70, 0.55)])
    clock.now = 510.05
    ctx_xy = _base_ctx(after=510.0, zone_kind="hideout", vision_hideout_rl=rl_xy, call_worker=bad_xy_worker)
    run_turn(ctx_xy)
    assert rl_xy.decisions == 0
    assert ctx_xy["diag"].inputs == []

    def bad_ctrl_worker(action, params):
        if action == "mouse_curve":
            cur[0], cur[1] = params["x"], params["y"]
            return {"ok": True}
        return {"ok": True, "ctrl": False}

    rl_ctrl = _make_hideout_policy(tmp_path / "h_ctrl", stash_open=True, depositable_slots=[(0.70, 0.55)])
    clock.now = 520.05
    ctx_ctrl = _base_ctx(after=520.0, zone_kind="hideout", vision_hideout_rl=rl_ctrl, call_worker=bad_ctrl_worker)
    run_turn(ctx_ctrl)
    assert rl_ctrl.decisions == 0

    rl_mismatch = _make_hideout_policy(tmp_path / "h_mis", detected_portal=portal)
    cur[0], cur[1] = 0, 0
    ctx_mis = _base_ctx(
        after=530.0,
        zone_kind="hideout",
        vision_hideout_rl=rl_mismatch,
        call_worker=lambda action, params: {"ok": True},
    )
    clock.now = 530.05
    run_turn(ctx_mis)
    assert rl_mismatch.decisions == 0
    assert ctx_mis["lost"].is_set() is True


def test_dispatch_atlas_click_contract_success_cooldown_and_cursor_mismatch(monkeypatch):
    cur = [0, 0]
    monkeypatch.setattr(vs, "_hands_off", lambda **kwargs: None)
    monkeypatch.setattr(vs, "_cursor_position", lambda: (cur[0], cur[1]))

    def ok_call(action, params):
        if action == "mouse_curve":
            cur[0], cur[1] = params["x"], params["y"]
        return {"ok": True}

    lost = threading.Event()
    res = vs._dispatch_atlas_click(ok_call, lost, 120, 240, button="left", duration=55, ctrl=True)
    assert res == {"ok": True}
    assert not lost.is_set()

    def cd_call(action, params):
        if action == "mouse_curve":
            cur[0], cur[1] = params["x"], params["y"]
            return {"ok": True}
        return {"ok": True, "cooldown": True}

    res_cd = vs._dispatch_atlas_click(cd_call, lost, 120, 240, button="left", duration=55, ctrl=False)
    assert vs._is_cooldown_result(res_cd) is True

    cur[0], cur[1] = 0, 0
    with pytest.raises(vs._Stop) as exc_info:
        vs._dispatch_atlas_click(lambda action, params: {"ok": True}, lost, 120, 240, button="left", duration=55)
    assert exc_info.value.code == "cursor_mismatch"
    assert lost.is_set() is True


def test_loot_and_portal_reject_right_click_veto_lost_and_bounded_uncertainty(tmp_path, monkeypatch):
    run_turn, ns = _load_live_aux_harness()
    clock = FakeClock(600.0)
    portal = PortalDetection(cx=0.40, cy=0.40, confidence=0.95, area=900)
    expected_x, expected_y = 394, 250
    cur = [expected_x, expected_y]
    _patch_harness_env(monkeypatch, ns, clock, lambda: (cur[0], cur[1]))

    rl_right = _make_loot_policy(tmp_path / "right")
    cur[0], cur[1] = 490, 308
    clock.now = 600.05
    ctx_right = _base_ctx(
        after=600.0,
        vision_loot_rl=rl_right,
        worker_calls=[("click", {"button": "right", "x": 490, "y": 308, "aimed": True, "holdMs": 40})],
    )
    run_turn(ctx_right)
    assert rl_right.decisions == 0

    rl_veto = _make_loot_policy(tmp_path / "veto")
    ctx_veto = _base_ctx(
        after=600.0,
        vision_loot_rl=rl_veto,
        call_worker=lambda action, params: {"ok": False, "error": "AIM_CHANGED"},
        worker_calls=[("click", {"button": "left", "x": 490, "y": 308, "aimed": True, "holdMs": 40})],
    )
    run_turn(ctx_veto)
    assert rl_veto.decisions == 0
    assert ctx_veto["veto_hit"] is True

    rl_portal_redir = _make_portal_policy(tmp_path / "predir", portal=portal, map_completed=True)
    cur[0], cur[1] = expected_x + 20, expected_y
    ctx_predir = _base_ctx(
        after=600.0,
        vision_portal_rl=rl_portal_redir,
        redirect=lambda pred, pt: (
            {"keys": ["mouse_left"], "cursor": [0.42, 0.40], "confidence": 0.9},
            {"x": expected_x + 20, "y": expected_y},
        ),
        worker_calls=[("click", {"button": "left", "x": expected_x + 20, "y": expected_y, "aimed": True, "holdMs": 40})],
    )
    run_turn(ctx_predir)
    assert rl_portal_redir.decisions == 0

    rl_bound = _make_portal_policy(tmp_path / "bound", portal=portal, map_completed=True)
    cur[0], cur[1] = expected_x, expected_y
    for idx in range(3):
        base_t = 700.0 + idx * 6.0
        clock.now = base_t + 0.05
        ctx_try = _base_ctx(
            after=base_t,
            vision_portal_rl=rl_bound,
            worker_calls=[("click", {"button": "left", "x": expected_x, "y": expected_y, "aimed": True, "holdMs": 40})],
        )
        run_turn(ctx_try)
        assert rl_bound.decisions == idx + 1

        clock.now = base_t + 1.0
        ctx_wait = _base_ctx(after=base_t + 0.95, vision_portal_rl=rl_bound)
        run_turn(ctx_wait)
        assert ctx_wait["portal_rl_handled"] is False

        clock.now = base_t + 5.0
        ctx_timeout = _base_ctx(after=base_t + 4.95, vision_portal_rl=rl_bound)
        ctx_timeout["combat_rl_engaged_now"] = True
        run_turn(ctx_timeout)

    clock.now = 720.0
    ctx_backoff = _base_ctx(after=719.95, vision_portal_rl=rl_bound)
    run_turn(ctx_backoff)
    assert ctx_backoff["portal_rl_handled"] is False
    assert rl_bound.decisions == 3


def test_hideout_non_ack_actions_and_perf_flag_and_no_duplicate_portal_click_hook(tmp_path, monkeypatch):
    run_turn, ns = _load_live_aux_harness()
    clock = FakeClock(800.0)
    cur = [0, 0]
    _patch_harness_env(monkeypatch, ns, clock, lambda: (cur[0], cur[1]))

    def ok_worker(action, params):
        if action == "mouse_curve":
            cur[0], cur[1] = params["x"], params["y"]
        return {"ok": True}

    rl_close = _make_hideout_policy(tmp_path / "close", stash_open=True, depositable_slots=[])
    ack_spy = Mock(wraps=rl_close.acknowledge)
    rl_close.acknowledge = ack_spy
    clock.now = 800.05
    ctx_close = _base_ctx(after=800.0, zone_kind="hideout", vision_hideout_rl=rl_close, call_worker=ok_worker)
    run_turn(ctx_close)
    ack_spy.assert_not_called()
    assert ctx_close["perf_hideout_portal_acked"] is False

    portal = PortalDetection(cx=0.35, cy=0.45, confidence=0.95, area=900)
    rl_enter_cd = _make_hideout_policy(tmp_path / "enter_cd", detected_portal=portal)
    ctx_enter_cd = _base_ctx(
        after=810.0,
        zone_kind="hideout",
        vision_hideout_rl=rl_enter_cd,
        call_worker=lambda a, p: (cur.__setitem__(0, p["x"]) or cur.__setitem__(1, p["y"]) or {"ok": True}) if a == "mouse_curve" else {"ok": True, "cooldown": True},
    )
    clock.now = 810.05
    run_turn(ctx_enter_cd)
    assert rl_enter_cd.decisions == 0
    assert ctx_enter_cd["perf_hideout_portal_acked"] is False

    rl_enter_ok = _make_hideout_policy(tmp_path / "enter_ok", detected_portal=portal)
    ctx_enter_ok = _base_ctx(after=820.0, zone_kind="hideout", vision_hideout_rl=rl_enter_ok, call_worker=ok_worker)
    clock.now = 820.05
    run_turn(ctx_enter_ok)
    assert rl_enter_ok.decisions == 1
    assert ctx_enter_ok["perf_hideout_portal_acked"] is True

    src = Path(vs.__file__).read_text(encoding="utf-8")
    assert src.count('vision_portal_rl.acknowledge("click_portal"') == 0
    assert src.count('vision_portal_rl.acknowledge(\n') == 1
    assert src.count('vision_hideout_rl.acknowledge(') == 1
    assert src.count('_ack_policy.acknowledge(') == 1
