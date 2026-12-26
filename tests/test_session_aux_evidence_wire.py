from __future__ import annotations

import ast
import math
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


def _load_aux_evidence_harness(*, include_evidence_locals: bool = True, strip_evidence_globals: bool = False):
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

    ev_locals_block = ""
    if include_evidence_locals:
        ev_locals_block = (
            '    vision_loot_evidence = ctx.get("vision_loot_evidence")\n'
            '    vision_portal_evidence = ctx.get("vision_portal_evidence")\n'
            '    vision_hideout_evidence = ctx.get("vision_hideout_evidence")\n'
        )

    wrapper_src = f"""
def _run_aux_turn(ctx):
    pure_vision_ai = ctx["pure_vision_ai"]
    vision_portal_rl = ctx["vision_portal_rl"]
    vision_hideout_rl = ctx["vision_hideout_rl"]
    vision_loot_rl = ctx["vision_loot_rl"]
{ev_locals_block}    atlas_controller = ctx["atlas_controller"]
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
    last_screen = ctx.get("last_screen", (frame, after + 0.01))
    aim = None
    decision = None
    ppo_active = False
    eff_keys = []
    slots = {{}}
    verified_roles = {{}}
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
    ctx["worker_results"] = worker_results
    ctx["portal_rl_handled"] = _portal_rl_handled
    ctx["loot_rl_handled"] = _loot_rl_handled
    ctx["cooldown_hit"] = cooldown_hit
    ctx["veto_hit"] = veto_hit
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
    if strip_evidence_globals:
        for key in (
            "_AuxEvidence",
            "_aux_evidence_acknowledge",
            "_aux_evidence_observe_kwargs",
            "_reset_aux_evidence_instances",
            "_validate_aux_evidence_kwargs",
        ):
            ns.pop(key, None)
    exec(compile(wrapper_mod, str(vs.__file__), "exec"), ns)
    return ns["_run_aux_turn"], ns


class FakeAuxEvidence:
    def __init__(self, *, observe_result=None, observe_raises: bool = False, ack_raises: bool = False):
        self.ack_calls = []
        self.observe_calls = []
        self.reset_count = 0
        self.observe_result = observe_result
        self.observe_raises = observe_raises
        self.ack_raises = ack_raises

    def acknowledge(self, action, frame_bgr, *, now_mono, slot=None):
        self.ack_calls.append((action, frame_bgr, now_mono, slot))
        if self.ack_raises:
            raise RuntimeError("ack_boom")

    def observe(self, frame_bgr, *, now_mono, zone_kind):
        self.observe_calls.append((frame_bgr, now_mono, zone_kind))
        if self.observe_raises:
            raise RuntimeError("obs_boom")
        if callable(self.observe_result):
            return self.observe_result(frame_bgr, now_mono=now_mono, zone_kind=zone_kind)
        return self.observe_result

    def reset(self):
        self.reset_count += 1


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
    vision_loot_evidence=None,
    vision_portal_evidence=None,
    vision_hideout_evidence=None,
    call_worker=None,
    rect=(10, 20, 960, 576),
    worker_calls=None,
    redirect=None,
    screen_check_exc=None,
    lost=None,
):
    frame = np.zeros((576, 960, 3), dtype=np.uint8)
    diag = FakeDiag()
    lost_evt = lost if lost is not None else threading.Event()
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
        "vision_loot_evidence": vision_loot_evidence,
        "vision_portal_evidence": vision_portal_evidence,
        "vision_hideout_evidence": vision_hideout_evidence,
        "atlas_controller": None,
        "_AtlasState": None,
        "screen_check_exc": screen_check_exc,
        "zone_kind": zone_kind,
        "after": after,
        "frame": frame,
        "shot": {"rect": rect},
        "rect": rect,
        "bot": bot,
        "lost": lost_evt,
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
        "worker_cooldown_until": 0.0,
        "mouse_curve_dispatched": False,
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


def _patch_env(monkeypatch, ns, clock, cursor_xy):
    monkeypatch.setattr(vs.time, "monotonic", clock)
    monkeypatch.setattr("play_runtime.vision_loot_rl.time.monotonic", clock)
    monkeypatch.setattr("play_runtime.vision_portal_rl.time.monotonic", clock)
    monkeypatch.setattr("play_runtime.vision_hideout_rl.time.monotonic", clock)
    monkeypatch.setattr(vs, "_hands_off", lambda **kwargs: None)
    monkeypatch.setattr(vs, "_cursor_position", lambda: cursor_xy())
    ns["_hands_off"] = lambda **kwargs: None
    ns["_cursor_position"] = lambda: cursor_xy()


def _make_loot_policy(tmp_path: Path, cx: float = 0.50, cy: float = 0.50) -> VisionLootPolicyRL:
    rl = VisionLootPolicyRL(tmp_path, model_hash="loot_ev")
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
    rl = VisionPortalPolicyRL(tmp_path, model_hash="portal_ev")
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
    rl = VisionHideoutPolicyRL(tmp_path, model_hash="hideout_ev")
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


def test_loot_evidence_handoff_ack_once_and_validated_observe_kwargs(tmp_path, monkeypatch):
    run_turn, ns = _load_aux_evidence_harness()
    clock = FakeClock(100.0)
    cur = [490, 308]
    _patch_env(monkeypatch, ns, clock, lambda: (cur[0], cur[1]))

    rl = _make_loot_policy(tmp_path / "loot", cx=0.50, cy=0.50)
    loot_ev = FakeAuxEvidence(observe_result={"camera_stable": True, "inventory_delta": 1, "new_portal_confirmed": True, "extra": 7})
    portal_ev = FakeAuxEvidence()
    hideout_ev = FakeAuxEvidence()

    clock.now = 100.05
    ctx = _base_ctx(
        after=100.0,
        vision_loot_rl=rl,
        vision_loot_evidence=loot_ev,
        vision_portal_evidence=portal_ev,
        vision_hideout_evidence=hideout_ev,
        worker_calls=[
            ("mouse_curve", {"x": 490, "y": 308, "duration": 55}),
            ("click", {"button": "left", "x": 490, "y": 308, "aimed": True, "holdMs": 40}),
            ("click", {"button": "left", "x": 490, "y": 308, "aimed": True, "holdMs": 40}),
        ],
    )
    run_turn(ctx)

    assert len(loot_ev.ack_calls) == 1
    act, ack_frame, ack_ts, ack_slot = loot_ev.ack_calls[0]
    assert act == "pickup"
    assert ack_frame is ctx["frame"]
    assert ack_ts == pytest.approx(100.05)
    assert ack_slot is None
    assert loot_ev.reset_count == 0
    assert portal_ev.ack_calls == []
    assert hideout_ev.ack_calls == []

    clock.now = 100.20
    rl.decide = lambda frame_bgr, **kwargs: None
    ctx_early = _base_ctx(
        after=100.15,
        vision_loot_rl=rl,
        vision_loot_evidence=loot_ev,
        vision_portal_evidence=portal_ev,
        vision_hideout_evidence=hideout_ev,
    )
    run_turn(ctx_early)
    assert rl.pickups == 0
    assert loot_ev.reset_count == 0

    clock.now = 100.80
    ctx_obs = _base_ctx(
        after=100.75,
        vision_loot_rl=rl,
        vision_loot_evidence=loot_ev,
        vision_portal_evidence=portal_ev,
        vision_hideout_evidence=hideout_ev,
    )
    run_turn(ctx_obs)
    assert rl.pickups == 1
    assert rl.learns == 1
    assert len(loot_ev.observe_calls) >= 2
    assert loot_ev.observe_calls[-1][2] == "field"


def test_hideout_evidence_exact_normalized_slot_and_portal_activate(tmp_path, monkeypatch):
    run_turn, ns = _load_aux_evidence_harness()
    clock = FakeClock(200.0)
    cur = [0, 0]
    _patch_env(monkeypatch, ns, clock, lambda: (cur[0], cur[1]))

    def ok_worker(action, params):
        if action == "mouse_curve":
            cur[0], cur[1] = params["x"], params["y"]
        return {"ok": True}

    slot_norm = (0.70, 0.55)
    rl_stash = _make_hideout_policy(tmp_path / "stash", stash_open=True, depositable_slots=[slot_norm])
    hideout_ev = FakeAuxEvidence(observe_result={"deposited_slot": slot_norm, "camera_stable": True})

    clock.now = 200.05
    ctx = _base_ctx(
        after=200.0,
        zone_kind="hideout",
        vision_hideout_rl=rl_stash,
        vision_hideout_evidence=hideout_ev,
        call_worker=ok_worker,
    )
    run_turn(ctx)

    assert len(hideout_ev.ack_calls) == 1
    act, ack_frame, ack_ts, ack_slot = hideout_ev.ack_calls[0]
    assert act == "ctrl_click_stash"
    assert ack_frame is ctx["frame"]
    assert ack_ts == pytest.approx(200.05)
    assert ack_slot == slot_norm
    assert type(ack_slot) is tuple

    clock.now = 201.0
    rl_stash.decide = lambda frame_bgr, **kwargs: None
    ctx_obs = _base_ctx(
        after=200.95,
        zone_kind="hideout",
        vision_hideout_rl=rl_stash,
        vision_hideout_evidence=hideout_ev,
        call_worker=ok_worker,
    )
    run_turn(ctx_obs)
    assert rl_stash.stash_deposits == 1
    assert rl_stash.learns == 1

    rl_act = _make_hideout_policy(tmp_path / "act", stash_open=False, activate_button_pt=(0.45, 0.65))
    act_ev = FakeAuxEvidence(observe_result={"new_portal_confirmed": True})
    clock.now = 210.05
    ctx_act = _base_ctx(
        after=210.0,
        zone_kind="hideout",
        vision_hideout_rl=rl_act,
        vision_hideout_evidence=act_ev,
        call_worker=ok_worker,
    )
    run_turn(ctx_act)
    assert len(act_ev.ack_calls) == 1
    assert act_ev.ack_calls[0][0] == "click_activate"
    assert act_ev.ack_calls[0][3] is None

    clock.now = 211.0
    rl_act.decide = lambda frame_bgr, **kwargs: None
    ctx_act_obs = _base_ctx(
        after=210.95,
        zone_kind="hideout",
        vision_hideout_rl=rl_act,
        vision_hideout_evidence=act_ev,
        call_worker=ok_worker,
    )
    run_turn(ctx_act_obs)
    assert rl_act.maps_opened == 1

    rl_close = _make_hideout_policy(tmp_path / "close", stash_open=True, depositable_slots=[])
    close_ev = FakeAuxEvidence()
    clock.now = 220.05
    ctx_close = _base_ctx(
        after=220.0,
        zone_kind="hideout",
        vision_hideout_rl=rl_close,
        vision_hideout_evidence=close_ev,
        call_worker=ok_worker,
    )
    run_turn(ctx_close)
    assert close_ev.ack_calls == []

    portal = PortalDetection(cx=0.35, cy=0.45, confidence=0.95, area=900)
    rl_enter = _make_hideout_policy(tmp_path / "enter", stash_open=False, detected_portal=portal)
    enter_ev = FakeAuxEvidence()
    clock.now = 230.05
    ctx_enter = _base_ctx(
        after=230.0,
        zone_kind="hideout",
        vision_hideout_rl=rl_enter,
        vision_hideout_evidence=enter_ev,
        call_worker=ok_worker,
    )
    run_turn(ctx_enter)
    assert len(enter_ev.ack_calls) == 1
    assert enter_ev.ack_calls[0][0] == "enter_portal"
    assert enter_ev.ack_calls[0][3] is None


def test_portal_evidence_open_and_click_handoff_and_policy_ack_false_gate(tmp_path, monkeypatch):
    run_turn, ns = _load_aux_evidence_harness()
    clock = FakeClock(300.0)
    portal = PortalDetection(cx=0.40, cy=0.40, confidence=0.95, area=900)
    cur = [394, 250]
    _patch_env(monkeypatch, ns, clock, lambda: (cur[0], cur[1]))

    rl_open = _make_portal_policy(tmp_path / "open", portal=None, map_completed=True)
    portal_ev = FakeAuxEvidence(observe_result={"new_portal_confirmed": True, "deposited_slot": (0.1, 0.2)})

    clock.now = 300.05
    ctx_open = _base_ctx(
        after=300.0,
        vision_portal_rl=rl_open,
        vision_portal_evidence=portal_ev,
    )
    run_turn(ctx_open)
    assert len(portal_ev.ack_calls) == 1
    assert portal_ev.ack_calls[0][0] == "open_portal"
    assert portal_ev.ack_calls[0][3] is None

    clock.now = 301.0
    rl_open.decide = lambda frame_bgr, **kwargs: None
    ctx_obs = _base_ctx(
        after=300.95,
        vision_portal_rl=rl_open,
        vision_portal_evidence=portal_ev,
    )
    run_turn(ctx_obs)
    assert rl_open.portal_opens == 1

    rl_click = _make_portal_policy(tmp_path / "click", portal=portal, map_completed=True)
    click_ev = FakeAuxEvidence()
    clock.now = 310.05
    ctx_click = _base_ctx(
        after=310.0,
        vision_portal_rl=rl_click,
        vision_portal_evidence=click_ev,
        worker_calls=[("click", {"button": "left", "x": 394, "y": 250, "aimed": True, "holdMs": 40})],
    )
    run_turn(ctx_click)
    assert len(click_ev.ack_calls) == 1
    assert click_ev.ack_calls[0][0] == "click_portal"
    assert click_ev.ack_calls[0][3] is None

    rl_false = _make_portal_policy(tmp_path / "ack_false", portal=portal, map_completed=True)
    rl_false.acknowledge = Mock(return_value=False)
    false_ev = FakeAuxEvidence()
    clock.now = 320.05
    ctx_false = _base_ctx(
        after=320.0,
        vision_portal_rl=rl_false,
        vision_portal_evidence=false_ev,
        worker_calls=[("click", {"button": "left", "x": 394, "y": 250, "aimed": True, "holdMs": 40})],
    )
    run_turn(ctx_false)
    assert rl_false.acknowledge.call_count == 1
    assert false_ev.ack_calls == []


def test_ambiguous_invalid_unsafe_stale_and_exception_never_invent_evidence(tmp_path, monkeypatch):
    run_turn, ns = _load_aux_evidence_harness()
    clock = FakeClock(400.0)
    cur = [490, 308]
    _patch_env(monkeypatch, ns, clock, lambda: (cur[0], cur[1]))

    bad_payloads = [
        None,
        "invalid",
        {},
        {"ambiguous": True, "camera_stable": True, "inventory_delta": 1},
        {"unsafe": True, "camera_stable": True, "inventory_delta": 1},
        {"camera_stable": True},
        {"camera_stable": 1, "inventory_delta": 1},
        {"camera_stable": True, "inventory_delta": True},
        {"camera_stable": True, "inventory_delta": -1},
        {"camera_stable": True, "inventory_delta": 1.0},
    ]

    for idx, payload in enumerate(bad_payloads):
        rl = _make_loot_policy(tmp_path / f"bad_{idx}")
        ev = FakeAuxEvidence(observe_result=payload)
        base_t = 400.0 + idx * 10.0
        clock.now = base_t + 0.05
        ctx = _base_ctx(
            after=base_t,
            vision_loot_rl=rl,
            vision_loot_evidence=ev,
            worker_calls=[("click", {"button": "left", "x": 490, "y": 308, "aimed": True, "holdMs": 40})],
        )
        run_turn(ctx)
        assert len(ev.ack_calls) == 1

        clock.now = base_t + 0.80
        rl.decide = lambda frame_bgr, **kwargs: None
        ctx_obs = _base_ctx(after=base_t + 0.75, vision_loot_rl=rl, vision_loot_evidence=ev)
        run_turn(ctx_obs)
        assert rl.pickups == 0
        assert rl.learns == 0

    rl_exc = _make_loot_policy(tmp_path / "exc")
    ev_exc = FakeAuxEvidence(observe_raises=True, ack_raises=True)
    clock.now = 600.05
    ctx_exc = _base_ctx(
        after=600.0,
        vision_loot_rl=rl_exc,
        vision_loot_evidence=ev_exc,
        worker_calls=[("click", {"button": "left", "x": 490, "y": 308, "aimed": True, "holdMs": 40})],
    )
    run_turn(ctx_exc)
    assert rl_exc.decisions == 1
    clock.now = 600.80
    rl_exc.decide = lambda frame_bgr, **kwargs: None
    run_turn(_base_ctx(after=600.75, vision_loot_rl=rl_exc, vision_loot_evidence=ev_exc))
    assert rl_exc.pickups == 0

    rl_stale = _make_loot_policy(tmp_path / "stale")
    ev_stale = FakeAuxEvidence(observe_result={"camera_stable": True, "inventory_delta": 1})
    clock.now = 700.05
    run_turn(
        _base_ctx(
            after=700.0,
            vision_loot_rl=rl_stale,
            vision_loot_evidence=ev_stale,
            worker_calls=[("click", {"button": "left", "x": 490, "y": 308, "aimed": True, "holdMs": 40})],
        )
    )
    ev_stale.observe_calls.clear()
    clock.now = 700.90
    rl_stale.decide = lambda frame_bgr, **kwargs: None
    run_turn(_base_ctx(after=700.20, vision_loot_rl=rl_stale, vision_loot_evidence=ev_stale))
    assert ev_stale.observe_calls == []
    assert rl_stale.pickups == 0

    for bad_slot in (
        [0.70, 0.55],
        (0.70,),
        (1.2, 0.5),
        (-0.1, 0.5),
        (math.nan, 0.5),
        (True, 0.5),
    ):
        assert vs._validate_aux_evidence_kwargs("hideout", {"deposited_slot": bad_slot}) == {}


def test_reset_on_unsafe_interruption_and_veto_without_erasing_legit_dispatch(tmp_path, monkeypatch):
    run_turn, ns = _load_aux_evidence_harness()
    clock = FakeClock(800.0)
    cur = [490, 308]
    _patch_env(monkeypatch, ns, clock, lambda: (cur[0], cur[1]))

    loot_ev = FakeAuxEvidence(observe_result={"camera_stable": True, "inventory_delta": 1})
    portal_ev = FakeAuxEvidence(observe_result={"new_portal_confirmed": True})
    hideout_ev = FakeAuxEvidence(observe_result={"deposited_slot": (0.70, 0.55)})

    rl_loot = _make_loot_policy(tmp_path / "legit")
    clock.now = 800.05
    run_turn(
        _base_ctx(
            after=800.0,
            vision_loot_rl=rl_loot,
            vision_loot_evidence=loot_ev,
            vision_portal_evidence=portal_ev,
            vision_hideout_evidence=hideout_ev,
            worker_calls=[("click", {"button": "left", "x": 490, "y": 308, "aimed": True, "holdMs": 40})],
        )
    )
    assert len(loot_ev.ack_calls) == 1
    assert loot_ev.reset_count == 0
    assert portal_ev.reset_count == 0
    assert hideout_ev.reset_count == 0

    rl_cd = _make_loot_policy(tmp_path / "cd")
    clock.now = 801.05
    run_turn(
        _base_ctx(
            after=801.0,
            vision_loot_rl=rl_cd,
            vision_loot_evidence=loot_ev,
            vision_portal_evidence=portal_ev,
            vision_hideout_evidence=hideout_ev,
            call_worker=lambda a, p: {"ok": True, "cooldown": True},
            worker_calls=[("click", {"button": "left", "x": 490, "y": 308, "aimed": True, "holdMs": 40})],
        )
    )
    assert loot_ev.reset_count == 0
    assert portal_ev.reset_count == 0
    assert hideout_ev.reset_count == 0

    clock.now = 802.05
    run_turn(
        _base_ctx(
            after=802.0,
            vision_loot_rl=rl_cd,
            vision_loot_evidence=loot_ev,
            vision_portal_evidence=portal_ev,
            vision_hideout_evidence=hideout_ev,
            call_worker=lambda a, p: {"ok": False, "error": "AIM_CHANGED"},
            worker_calls=[("click", {"button": "left", "x": 490, "y": 308, "aimed": True, "holdMs": 40})],
        )
    )
    assert loot_ev.reset_count == 1
    assert portal_ev.reset_count == 1
    assert hideout_ev.reset_count == 1

    loot_ev.observe_calls.clear()
    portal_ev.observe_calls.clear()
    hideout_ev.observe_calls.clear()
    clock.now = 803.05
    run_turn(
        _base_ctx(
            after=803.0,
            vision_loot_rl=rl_cd,
            vision_portal_rl=_make_portal_policy(tmp_path / "p_unsafe"),
            vision_hideout_rl=_make_hideout_policy(tmp_path / "h_unsafe"),
            vision_loot_evidence=loot_ev,
            vision_portal_evidence=portal_ev,
            vision_hideout_evidence=hideout_ev,
            screen_check_exc=RuntimeError("unsafe_screen"),
        )
    )
    assert loot_ev.observe_calls == []
    assert portal_ev.observe_calls == []
    assert hideout_ev.observe_calls == []
    assert loot_ev.reset_count == 2
    assert portal_ev.reset_count == 2
    assert hideout_ev.reset_count == 2

    clock.now = 804.05
    lost_evt = threading.Event()
    lost_evt.set()
    run_turn(
        _base_ctx(
            after=804.0,
            vision_loot_rl=rl_cd,
            vision_loot_evidence=loot_ev,
            vision_portal_evidence=portal_ev,
            vision_hideout_evidence=hideout_ev,
            lost=lost_evt,
        )
    )
    assert loot_ev.reset_count == 3
    assert portal_ev.reset_count == 3
    assert hideout_ev.reset_count == 3

    cur[0], cur[1] = 0, 0
    portal = PortalDetection(cx=0.35, cy=0.45, confidence=0.95, area=900)
    rl_mis = _make_hideout_policy(tmp_path / "h_mis", detected_portal=portal)
    clock.now = 805.05
    run_turn(
        _base_ctx(
            after=805.0,
            zone_kind="hideout",
            vision_hideout_rl=rl_mis,
            vision_loot_evidence=loot_ev,
            vision_portal_evidence=portal_ev,
            vision_hideout_evidence=hideout_ev,
            call_worker=lambda a, p: {"ok": True},
        )
    )
    assert loot_ev.reset_count == 4
    assert portal_ev.reset_count == 4
    assert hideout_ev.reset_count == 4
    assert hideout_ev.ack_calls == []

    cur[0], cur[1] = 490, 308
    rl_veto_dict = _make_loot_policy(tmp_path / "veto_dict")
    clock.now = 806.05
    run_turn(
        _base_ctx(
            after=806.0,
            vision_loot_rl=rl_veto_dict,
            vision_loot_evidence=loot_ev,
            vision_portal_evidence=portal_ev,
            vision_hideout_evidence=hideout_ev,
            call_worker=lambda a, p: {"ok": True, "vetoed": "panel_veto"},
            worker_calls=[("click", {"button": "left", "x": 490, "y": 308, "aimed": True, "holdMs": 40})],
        )
    )
    assert rl_veto_dict.decisions == 0
    assert loot_ev.reset_count == 5
    assert portal_ev.reset_count == 5
    assert hideout_ev.reset_count == 5

    rl_p_veto = _make_portal_policy(tmp_path / "p_veto", portal=None, map_completed=True)
    clock.now = 807.05
    run_turn(
        _base_ctx(
            after=807.0,
            vision_portal_rl=rl_p_veto,
            vision_loot_evidence=loot_ev,
            vision_portal_evidence=portal_ev,
            vision_hideout_evidence=hideout_ev,
            call_worker=lambda a, p: {"ok": True, "vetoed": "panel_veto"},
        )
    )
    assert rl_p_veto.decisions == 0
    assert portal_ev.ack_calls == []
    assert loot_ev.reset_count == 6
    assert portal_ev.reset_count == 6
    assert hideout_ev.reset_count == 6


def test_observe_outcome_forwards_only_allowed_optional_kwargs_and_none_when_absent(monkeypatch):
    run_turn, ns = _load_aux_evidence_harness()
    clock = FakeClock(950.0)
    _patch_env(monkeypatch, ns, clock, lambda: (0, 0))

    loot_spy = SimpleNamespace(observe_outcome=Mock(return_value=None), decide=Mock(return_value=None), snapshot=Mock(return_value={}))
    portal_spy = SimpleNamespace(observe_outcome=Mock(return_value=None), decide=Mock(return_value=None), snapshot=Mock(return_value={}))
    hideout_spy = SimpleNamespace(observe_outcome=Mock(return_value=None), decide=Mock(return_value=None), snapshot=Mock(return_value={}))

    clock.now = 950.05
    run_turn(
        _base_ctx(
            after=950.0,
            zone_kind="field",
            vision_loot_rl=loot_spy,
            vision_portal_rl=portal_spy,
            vision_hideout_rl=hideout_spy,
        )
    )
    assert loot_spy.observe_outcome.call_args.kwargs == {}
    assert portal_spy.observe_outcome.call_args.kwargs == {"zone_kind": "field"}
    assert hideout_spy.observe_outcome.call_args.kwargs == {"zone_kind": "field"}

    loot_spy.observe_outcome.reset_mock()
    portal_spy.observe_outcome.reset_mock()
    hideout_spy.observe_outcome.reset_mock()

    loot_ev = FakeAuxEvidence(observe_result={"camera_stable": True, "inventory_delta": 0, "deposited_slot": (0.1, 0.2), "new_portal_confirmed": True})
    portal_ev = FakeAuxEvidence(observe_result={"new_portal_confirmed": False, "camera_stable": True, "deposited_slot": (0.1, 0.2)})
    hideout_ev = FakeAuxEvidence(observe_result={"deposited_slot": (0.25, 0.75), "new_portal_confirmed": True, "camera_stable": True, "inventory_delta": 1})

    clock.now = 951.05
    run_turn(
        _base_ctx(
            after=951.0,
            zone_kind="field",
            vision_loot_rl=loot_spy,
            vision_portal_rl=portal_spy,
            vision_hideout_rl=hideout_spy,
            vision_loot_evidence=loot_ev,
            vision_portal_evidence=portal_ev,
            vision_hideout_evidence=hideout_ev,
        )
    )
    assert loot_spy.observe_outcome.call_args.kwargs == {"camera_stable": True, "inventory_delta": 0}
    assert portal_spy.observe_outcome.call_args.kwargs == {"zone_kind": "field", "new_portal_confirmed": False}
    assert hideout_spy.observe_outcome.call_args.kwargs == {
        "zone_kind": "field",
        "deposited_slot": (0.25, 0.75),
        "new_portal_confirmed": True,
    }


def test_missing_globals_and_locals_harness_isolated_and_three_session_instances(tmp_path, monkeypatch):
    run_turn, ns = _load_aux_evidence_harness(include_evidence_locals=False, strip_evidence_globals=True)
    clock = FakeClock(900.0)
    cur = [490, 308]
    _patch_env(monkeypatch, ns, clock, lambda: (cur[0], cur[1]))

    rl = _make_loot_policy(tmp_path / "iso")
    clock.now = 900.05
    ctx = _base_ctx(
        after=900.0,
        vision_loot_rl=rl,
        worker_calls=[("click", {"button": "left", "x": 490, "y": 308, "aimed": True, "holdMs": 40})],
    )
    run_turn(ctx)
    assert rl.decisions == 1

    src = Path(vs.__file__).read_text(encoding="utf-8")
    assert "from .vision_aux_evidence import AuxEvidence as _AuxEvidence" in src
    assert "vision_loot_evidence = _AuxEvidence()" in src
    assert "vision_portal_evidence = _AuxEvidence()" in src
    assert "vision_hideout_evidence = _AuxEvidence()" in src
    assert "reset_aux_evidence()" in src
