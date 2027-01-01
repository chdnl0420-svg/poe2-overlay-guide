import json
import re
import time
import uuid

from .state import read


WASD_STEPS = ("focus", "open", "input", "selector", "point_wasd", "check_wasd", "wasd", "apply", "close", "restore_selector", "restore_mouse")
INVENTORY_STEPS = ("inspect_inventory","point_inventory_close","close_inventory")
DEMO_STEPS = ("point_stash", "open_stash", "inspect_stash", "point_close", "close_stash","observe_supply",*INVENTORY_STEPS)
WALK_STEPS = ("move_up", "move_down", "move_left", "move_right")
DEVICE_STEPS = ("point_device","open_device","inspect_atlas","point_atlas_close","close_atlas","point_node","select_node")
INPUT_STEPS = {"configure_wasd": WASD_STEPS, "record_stash_demo": DEMO_STEPS,
               "record_device_demo": DEVICE_STEPS, "record_hub_move": WALK_STEPS}
ACTIONS = ("update_guide", "get_play_screenshot", "get_input_settings", "configure_wasd", "review_guide_policy",
           "record_stash_demo", "record_device_demo", "record_hub_move", "get_stash_demo_status",
           "get_vision_practice_status", "start_vision_practice", "stop_vision_practice",
           "get_learning_status", "stop_learning", "get_recording_status", "start_recording", "stop_recording",
           "get_pending_exalted_observations", "confirm_exalted_change")
ARGS_ACTIONS = (*INPUT_STEPS, "start_vision_practice", "stop_learning", "review_guide_policy",
                "start_recording", "stop_recording",
                "get_pending_exalted_observations", "confirm_exalted_change")


def valid_node_reference(args):
    return bool(isinstance(args,dict) and args.get("step")=="point_node"
                and isinstance(args.get("choice"),str) and re.fullmatch(r"[0-9a-f]{32}",args["choice"]))


def valid_review(args, *, internal=False):
    keys = {"study", "review_sha256", "confirmed"}
    if internal:
        keys.update(("issued_at", "request_id"))
    return (isinstance(args, dict) and set(args) == keys and args["confirmed"] is True
            and isinstance(args["study"], str) and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args["study"]))
            and isinstance(args["review_sha256"], str) and bool(re.fullmatch(r"[0-9a-f]{64}", args["review_sha256"]))
            and (not internal or (isinstance(args["request_id"], str)
                                  and bool(re.fullmatch(r"[a-f0-9]{32}", args["request_id"]))
                                  and type(args["issued_at"]) in (float, int)
                                  and -0.5 <= time.time() - args["issued_at"] <= 4.0)))


def _write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def request(root, action, timeout=4.0, args=None):
    if action not in ACTIONS:
        raise ValueError("지원하지 않는 명령입니다.")
    folder = root / "mcp_control"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (str(time.time_ns()) + "-" + uuid.uuid4().hex + ".request")
    reply = path.with_suffix(".reply")
    deadline = time.monotonic() + timeout
    _write(path, dict(action=action, expires=time.time()+timeout, args=args))
    try:
        while time.monotonic() < deadline:
            result = read(reply)
            if result:
                if "error" in result and (set(result) == {"error"} or result.get("ok") is False):
                    raise RuntimeError(result["error"])
                return result
            time.sleep(.05)
        raise TimeoutError("가이드의 응답을 확인하지 못했습니다. 실행 상태를 확인하세요.")
    finally:
        path.unlink(missing_ok=True)
        reply.unlink(missing_ok=True)


def dispatch(root, handle):
    folder = root / "mcp_control"
    if not folder.is_dir():
        return
    for path in sorted(folder.glob("*.request")):
        data = read(path)
        try:
            path.unlink()
        except OSError:
            continue
        expires = data.get("expires")
        if (data.get("action") not in ACTIONS or not isinstance(expires, (int, float))
                or not 0 < expires-time.time() <= 4):
            continue
        try:
            result = handle(data["action"], data.get("args")) if data["action"] in ARGS_ACTIONS else handle(data["action"])
        except Exception as exc:
            result = {"error": type(exc).__name__}
        if time.time() < expires:
            try:
                _write(path.with_suffix(".reply"), result)
            except OSError:
                continue
