from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import pytest


WORKER_PATH = Path(__file__).resolve().parents[1] / "play_runtime" / "game_worker.ps1"
OWNER_A = "0123456789abcdef0123456789abcdef"
OWNER_B = "fedcba9876543210fedcba9876543210"


def _read_worker_source() -> str:
    return WORKER_PATH.read_text(encoding="utf-8-sig")


def _extract_cs_code(source: str) -> str:
    match = re.search(r"(?s)\$csCode\s*=\s*@'\r?\n(.*?)\r?\n'@", source)
    assert match is not None
    return match.group(1)


def _run_cs_harness(tmp_path: Path, body_cs: str) -> dict:
    cs_code = _extract_cs_code(_read_worker_source())
    runner_cs = (
        "\npublic static class VisionHoldTestRunner {\n"
        "    public static object Run() {\n"
        + body_cs
        + "\n    }\n"
        "}\n"
    )
    script = tmp_path / "vision_hold_harness.ps1"
    script.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        "$combinedCode = @'\n"
        + cs_code
        + runner_cs
        + "\n'@\n"
        "Add-Type -TypeDefinition $combinedCode -ReferencedAssemblies System.Drawing, System.Windows.Forms\n"
        "$result = [VisionHoldTestRunner]::Run()\n"
        "$result | ConvertTo-Json -Depth 8 -Compress\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert lines, "empty harness output"
    return json.loads(lines[-1])


def _run_ps_function_harness(tmp_path: Path, body_ps: str) -> dict:
    source = _read_worker_source()
    walk_fn_match = re.search(r"(?s)(function Get-WalkCombo\b.*?\r?\n\})", source)
    skill_fn_match = re.search(r"(?s)(function Test-VisionSkillKey\b.*?\r?\n\})", source)
    assert walk_fn_match is not None
    assert skill_fn_match is not None
    script = tmp_path / "ps_helper_harness.ps1"
    script.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        + walk_fn_match.group(1)
        + "\n"
        + skill_fn_match.group(1)
        + "\n"
        + body_ps
        + "\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert lines
    return json.loads(lines[-1])


def test_interrupted_movement_request_reaches_native_handler_in_windows_powershell(tmp_path):
    source=_read_worker_source()
    parts=[line for line in source.splitlines() if line.startswith("$MUTATING_ACTIONS =")]
    for name in ("Test-StrictInt","Handle-Action"):
        parts.append(re.search(r"(?s)(function "+name+r"\b.*?\r?\n\})",source).group(1))
    script=tmp_path/"isolated_release.ps1"
    script.write_text("""$ErrorActionPreference='Stop'
Add-Type -TypeDefinition 'public class AgComputerUseNative {
    public static bool IsGame(long hwnd,uint pid) { return true; }
    public static bool ReleaseInterruptedMovement(long hwnd,uint pid,ushort[] keys,int inputSeq,int mouseSeq)
    {
        return keys.Length == 2 && keys[0] == 68 && keys[1] == 87 && inputSeq == 2 && mouseSeq == 3;
    }
}'
$GameHwnd=1
$GamePid=2
$StateDir=$PSScriptRoot
"""+"\n".join(parts)+"""
$request='{"action":"release_interrupted_movement","params":{"keys":[68,87],"inputSeq":2,"mouseSeq":3}}'|ConvertFrom-Json
Handle-Action $request.action $request.params|ConvertTo-Json
""",encoding="utf-8-sig")
    proc=subprocess.run(["powershell","-NoProfile","-File",str(script)],
                        capture_output=True,timeout=20,creationflags=subprocess.CREATE_NO_WINDOW)
    assert proc.returncode==0,proc.stderr
    assert json.loads(proc.stdout)=={"ok":True}


def test_recovery_only_releases_interrupted_directions():
    body=_extract_cs_code(_read_worker_source()).split("public static bool ReleaseInterruptedMovement(",1)[1].split("public static bool VisionHold(",1)[0]
    assert "IsGame(" in body and "IsVisionEmergencyStopped()" in body
    assert "visionActive" in body and "UserInputSeq" in body and "UserMouseTouchSeq" in body
    assert "DispatchVisionKey(vk, true)" in body and "DispatchVisionKey(vk, false)" not in body
    assert "DispatchVisionMouseRight" not in body
    assert "vk != 65" in body and "vk != 68" in body and "vk != 83" in body and "vk != 87" in body


def test_worker_ps1_parses_cleanly_and_preserves_legacy_contracts(tmp_path: Path) -> None:
    source = _read_worker_source()
    stats_field = "visionAttackStats = [AgComputerUseNative]::VisionAttackStats"
    for marker in ("'status' {", "'vision_hold' {", "if ($action -eq 'vision_release') {"):
        block = source.split(marker, 1)[1].split("\n  }", 1)[0]
        assert stats_field in block.split("\n    }\n    '", 1)[0]
    parse_script = tmp_path / "parse_worker.ps1"
    parse_script.write_text(
        "$tokens = $null; $errors = $null\n"
        f"$null = [System.Management.Automation.Language.Parser]::ParseFile('{WORKER_PATH}', [ref]$tokens, [ref]$errors)\n"
        "@{ errorCount = $errors.Count; errors = @($errors | ForEach-Object { $_.Message }) } | ConvertTo-Json -Compress\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(parse_script)],
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    parsed = json.loads(proc.stdout.strip().splitlines()[-1])
    assert parsed["errorCount"] == 0, parsed["errors"]

    mutating_line = source.split("$MUTATING_ACTIONS =", 1)[1].splitlines()[0]
    assert "'vision_hold'" in mutating_line
    assert "'vision_release'" not in mutating_line

    handle_src = source.split("function Handle-Action", 1)[1]
    assert handle_src.index("vision_release") < handle_src.index("EMERGENCY_STOPPED")
    assert handle_src.index("vision_release") < handle_src.index("GAME_NOT_FOREGROUND")
    assert handle_src.index("ReleaseVisionHold()") < handle_src.index("GAME_NOT_FOREGROUND")

    release_guard_block = handle_src.split("function Handle-Action", 1)[0] if "function Handle-Action" in handle_src else handle_src
    conflict_match = re.search(
        r"if\s*\([^\n]*-in\s+\$MUTATING_ACTIONS[^\n]*-notin\s+'vision_hold'\s*,\s*'mouse_curve'[^\n]*\)\s*\{\s*\[AgComputerUseNative\]::ReleaseVisionHold\(\)",
        release_guard_block,
    )
    assert conflict_match is not None

    assert "'vision_release'" in source.split("Complete-WorkerCaptures -Wait", 1)[0].splitlines()[-1]
    assert "'vision_hold'" in source.split("Complete-WorkerCaptures -Wait", 1)[0].splitlines()[-1]

    finally_block = source.rsplit("} finally {", 1)[1]
    assert "[AgComputerUseNative]::ReleaseVisionHold()" in finally_block

    shutdown_block = source.split("if ($act -eq 'shutdown') {", 1)[1].split("break", 1)[0]
    assert "[AgComputerUseNative]::ReleaseVisionHold()" in shutdown_block

    poll_block = source.split("public static void PollUserInput()", 1)[1].split("public static void StopMonitor()", 1)[0]
    assert "ReleaseVisionHold();" in poll_block

    init_block = source.split("public static void Init()", 1)[1].split("private static readonly object inputLock", 1)[0]
    assert "WatchVisionHold();" in init_block
    assert "ReleaseVisionHold();" in init_block

    mouse_btn_block = source.split("private static bool IsPhysicalUserMouseButtonDown()", 1)[1].split("private static bool DetectRisingUserKeyEdge()", 1)[0]
    assert "IsVisionRightHeld()" in mouse_btn_block

    key_edge_block = source.split("private static bool DetectRisingUserKeyEdge()", 1)[1].split("public static int[] SnapshotUserInputState", 1)[0]
    assert "IsVisionHeldKey(vk)" in key_edge_block

    assert "'move_start'" in source and "'move_keep'" in source and "'move_release'" in source
    assert "'ice_start'" in source and "'ice_keep'" in source and "'ice_step'" in source and "'ice_release'" in source
    assert "'channel_start'" in source and "'channel_keep'" in source and "'channel_release'" in source
    assert "public static bool MoveSteer" in source
    assert "public static bool IceAttackGen" in source
    assert "public static bool ChannelSkill" in source
    assert "panel_hold.flag" in source
    assert "SetOwnerPid($OwnerPid)" in source


def test_combined_idempotent_diff_ordering_and_shared_key_preservation(tmp_path: Path) -> None:
    res = _run_cs_harness(
        tmp_path,
        f"""
        var events = new List<string>();
        long nowMs = 1000;
        var hooks = new AgComputerUseNative.VisionHoldHooks {{
            SendKey = (vk, up) => {{ events.Add((up ? "KU:" : "KD:") + (char)vk); return true; }},
            SendMouseRight = (down) => {{ events.Add(down ? "MD:R" : "MU:R"); return true; }},
            IsKeyDown = (vk) => false,
            CanHold = (h, p, d) => true,
            IsCursorInCombatArea = (h) => true,
            GetTimestamp = () => nowMs * 1000L,
            TimestampFrequency = 1000000L,
            IsEmergencyStopped = () => false,
            IsOwnerAlive = () => true,
        }};
        AgComputerUseNative.ConfigureVisionHoldHooks(hooks);
        string err;

        bool ok1 = AgComputerUseNative.VisionHold("{OWNER_A}", 1, "up", new ushort[] {{ (ushort)'W' }}, "right", true, 0, 350, 100, 200, "dir", out err);
        var after1 = new List<string>(events);
        events.Clear();

        nowMs += 100;
        bool ok2 = AgComputerUseNative.VisionHold("{OWNER_A}", 2, "up", new ushort[] {{ (ushort)'W' }}, "right", true, 0, 350, 100, 200, "dir", out err);
        var after2 = new List<string>(events);
        events.Clear();

        nowMs += 100;
        bool ok3 = AgComputerUseNative.VisionHold("{OWNER_A}", 3, "up+right", new ushort[] {{ (ushort)'W', (ushort)'D' }}, "right", true, 0, 350, 100, 200, "dir", out err);
        var after3 = new List<string>(events);
        events.Clear();

        nowMs += 100;
        bool ok4 = AgComputerUseNative.VisionHold("{OWNER_A}", 4, "up+left", new ushort[] {{ (ushort)'W', (ushort)'A' }}, "channel:Q", false, (ushort)'Q', 350, 100, 200, "dir", out err);
        var after4 = new List<string>(events);
        events.Clear();

        nowMs += 100;
        bool ok5 = AgComputerUseNative.VisionHold("{OWNER_A}", 5, "down", new ushort[] {{ (ushort)'S' }}, "channel:E", false, (ushort)'E', 350, 100, 200, "dir", out err);
        var after5 = new List<string>(events);
        events.Clear();

        nowMs += 100;
        bool renewed = AgComputerUseNative.VisionHold("{OWNER_A}", 6, "down", new ushort[] {{ (ushort)'S' }}, "channel:E", false, (ushort)'E', 350, 100, 200, "dir", out err);
        if (!renewed || events.Count != 0) throw new Exception();
        bool ok6 = AgComputerUseNative.VisionHold("{OWNER_A}", 7, "", new ushort[0], "", false, 0, 350, 100, 200, "dir", out err);
        var after6 = new List<string>(events);

        return new {{
            stats = AgComputerUseNative.VisionAttackStats,
            ok1, after1,
            ok2, after2,
            ok3, after3,
            ok4, after4,
            ok5, after5,
            ok6, after6,
            heldEnd = AgComputerUseNative.VisionHeld
        }};
        """,
    )
    assert res["stats"] == {"down": 3, "keep": 3, "up": 3}
    assert res["ok1"] is True
    assert res["after1"] == ["KD:W", "MD:R"]
    assert res["ok2"] is True
    assert res["after2"] == []
    assert res["ok3"] is True
    assert res["after3"] == ["KD:D"]
    assert res["ok4"] is True
    assert res["after4"] == ["MU:R", "KU:D", "KD:A", "KD:Q"]
    assert res["ok5"] is True
    assert res["after5"] == ["KU:Q", "KU:W", "KU:A", "KD:S", "KD:E"]
    assert res["ok6"] is True
    assert res["after6"] == ["KU:E", "KU:S"]
    assert res["heldEnd"] is False


def test_release_immediate_idempotent_when_unsafe_and_rejects_stale_and_cross_owner(tmp_path: Path) -> None:
    res = _run_cs_harness(
        tmp_path,
        f"""
        var events = new List<string>();
        long nowMs = 1000;
        bool safe = true;
        bool esc = false;
        var hooks = new AgComputerUseNative.VisionHoldHooks {{
            SendKey = (vk, up) => {{ events.Add((up ? "KU:" : "KD:") + (char)vk); return true; }},
            SendMouseRight = (down) => {{ events.Add(down ? "MD:R" : "MU:R"); return true; }},
            IsKeyDown = (vk) => false,
            CanHold = (h, p, d) => safe,
            IsCursorInCombatArea = (h) => true,
            GetTimestamp = () => nowMs * 1000L,
            TimestampFrequency = 1000000L,
            IsEmergencyStopped = () => esc,
            IsOwnerAlive = () => true,
        }};
        AgComputerUseNative.ConfigureVisionHoldHooks(hooks);
        string err;

        bool okStart = AgComputerUseNative.VisionHold("{OWNER_A}", 10, "up", new ushort[] {{ (ushort)'W' }}, "right", true, 0, 350, 100, 200, "dir", out err);

        bool crossHold = AgComputerUseNative.VisionHold("{OWNER_B}", 1, "down", new ushort[] {{ (ushort)'S' }}, "", false, 0, 350, 100, 200, "dir", out err);
        string crossHoldErr = err;

        bool crossRel = AgComputerUseNative.VisionRelease("{OWNER_B}", 1, out err);
        string crossRelErr = err;

        bool staleHold = AgComputerUseNative.VisionHold("{OWNER_A}", 10, "down", new ushort[] {{ (ushort)'S' }}, "", false, 0, 350, 100, 200, "dir", out err);
        string staleHoldErr = err;

        bool staleRel = AgComputerUseNative.VisionRelease("{OWNER_A}", 9, out err);
        string staleRelErr = err;

        bool stillHeldBeforeUnsafeRel = AgComputerUseNative.VisionHeld;
        events.Clear();

        safe = false;
        esc = true;
        bool unsafeRel = AgComputerUseNative.VisionRelease("{OWNER_A}", 11, out err);
        var relEvents1 = new List<string>(events);
        events.Clear();

        bool idemRel = AgComputerUseNative.VisionRelease("{OWNER_A}", 12, out err);
        var relEvents2 = new List<string>(events);

        safe = true;
        esc = false;
        bool lateHold = AgComputerUseNative.VisionHold("{OWNER_A}", 11, "up", new ushort[] {{ (ushort)'W' }}, "", false, 0, 350, 100, 200, "dir", out err);
        string lateHoldErr = err;

        bool ownerBTakeover = AgComputerUseNative.VisionHold("{OWNER_B}", 1, "left", new ushort[] {{ (ushort)'A' }}, "", false, 0, 200, 100, 200, "dir", out err);
        string ownerBTakeoverErr = err;

        return new {{
            stats = AgComputerUseNative.VisionAttackStats,
            okStart,
            crossHold, crossHoldErr,
            crossRel, crossRelErr,
            staleHold, staleHoldErr,
            staleRel, staleRelErr,
            stillHeldBeforeUnsafeRel,
            unsafeRel, relEvents1,
            idemRel, relEvents2,
            lateHold, lateHoldErr,
            ownerBTakeover, ownerBTakeoverErr,
            heldFinal = AgComputerUseNative.VisionHeld
        }};
        """,
    )
    assert res["stats"] == {"down": 1, "keep": 0, "up": 1}
    assert res["okStart"] is True
    assert res["crossHold"] is False and res["crossHoldErr"] == "OWNER_CONFLICT"
    assert res["crossRel"] is False and res["crossRelErr"] == "OWNER_CONFLICT"
    assert res["staleHold"] is False and res["staleHoldErr"] == "STALE_SEQ"
    assert res["staleRel"] is False and res["staleRelErr"] == "STALE_SEQ"
    assert res["stillHeldBeforeUnsafeRel"] is True
    assert res["unsafeRel"] is True
    assert res["relEvents1"] == ["MU:R", "KU:W"]
    assert res["idemRel"] is True
    assert res["relEvents2"] == []
    assert res["lateHold"] is False and res["lateHoldErr"] == "STALE_SEQ"
    assert res["ownerBTakeover"] is True and res["heldFinal"] is True


def test_watchdog_hard_lease_350ms_and_proactive_releases(tmp_path: Path) -> None:
    res = _run_cs_harness(
        tmp_path,
        f"""
        var events = new List<string>();
        long nowMs = 1000;
        bool safe = true;
        bool esc = false;
        bool ownerAlive = true;
        var hooks = new AgComputerUseNative.VisionHoldHooks {{
            SendKey = (vk, up) => {{ events.Add((up ? "KU:" : "KD:") + (char)vk); return true; }},
            SendMouseRight = (down) => {{ events.Add(down ? "MD:R" : "MU:R"); return true; }},
            IsKeyDown = (vk) => false,
            CanHold = (h, p, d) => safe,
            IsCursorInCombatArea = (h) => true,
            GetTimestamp = () => nowMs * 1000L,
            TimestampFrequency = 1000000L,
            IsEmergencyStopped = () => esc,
            IsOwnerAlive = () => ownerAlive,
        }};
        AgComputerUseNative.ConfigureVisionHoldHooks(hooks);
        string err;

        bool rejectOverLease = AgComputerUseNative.VisionHold("{OWNER_A}", 1, "up", new ushort[] {{ (ushort)'W' }}, "", false, 0, 351, 100, 200, "dir", out err);
        string overLeaseErr = err;
        bool rejectZeroLease = AgComputerUseNative.VisionHold("{OWNER_A}", 1, "up", new ushort[] {{ (ushort)'W' }}, "", false, 0, 0, 100, 200, "dir", out err);
        string zeroLeaseErr = err;

        bool ok1 = AgComputerUseNative.VisionHold("{OWNER_A}", 1, "up", new ushort[] {{ (ushort)'W' }}, "right", true, 0, 350, 100, 200, "dir", out err);
        nowMs = 1349;
        AgComputerUseNative.WatchVisionHold();
        bool heldAt349 = AgComputerUseNative.VisionHeld;
        events.Clear();
        nowMs = 1350;
        AgComputerUseNative.WatchVisionHold();
        bool heldAt350 = AgComputerUseNative.VisionHeld;
        var leaseEvents = new List<string>(events);

        events.Clear();
        nowMs = 2000;
        AgComputerUseNative.VisionHold("{OWNER_A}", 2, "left", new ushort[] {{ (ushort)'A' }}, "", false, 0, 350, 100, 200, "dir", out err);
        events.Clear();
        esc = true;
        AgComputerUseNative.WatchVisionHold();
        bool heldAfterEsc = AgComputerUseNative.VisionHeld;
        var escEvents = new List<string>(events);
        esc = false;

        nowMs = 3000;
        AgComputerUseNative.VisionHold("{OWNER_A}", 3, "right", new ushort[] {{ (ushort)'D' }}, "", false, 0, 350, 100, 200, "dir", out err);
        events.Clear();
        safe = false;
        AgComputerUseNative.WatchVisionHold();
        bool heldAfterUnsafe = AgComputerUseNative.VisionHeld;
        var unsafeEvents = new List<string>(events);
        safe = true;

        nowMs = 4000;
        AgComputerUseNative.VisionHold("{OWNER_A}", 4, "down", new ushort[] {{ (ushort)'S' }}, "", false, 0, 350, 100, 200, "dir", out err);
        events.Clear();
        ownerAlive = false;
        AgComputerUseNative.WatchVisionHold();
        bool heldAfterOwnerDead = AgComputerUseNative.VisionHeld;
        var ownerDeadEvents = new List<string>(events);

        return new {{
            stats = AgComputerUseNative.VisionAttackStats,
            rejectOverLease, overLeaseErr,
            rejectZeroLease, zeroLeaseErr,
            ok1, heldAt349, heldAt350, leaseEvents,
            heldAfterEsc, escEvents,
            heldAfterUnsafe, unsafeEvents,
            heldAfterOwnerDead, ownerDeadEvents
        }};
        """,
    )
    assert res["stats"] == {"down": 1, "keep": 0, "up": 1}
    assert res["rejectOverLease"] is False and res["overLeaseErr"] == "INVALID_LEASE"
    assert res["rejectZeroLease"] is False and res["zeroLeaseErr"] == "INVALID_LEASE"
    assert res["ok1"] is True
    assert res["heldAt349"] is True
    assert res["heldAt350"] is False
    assert res["leaseEvents"] == ["MU:R", "KU:W"]
    assert res["heldAfterEsc"] is False and res["escEvents"] == ["KU:A"]
    assert res["heldAfterUnsafe"] is False and res["unsafeEvents"] == ["KU:D"]
    assert res["heldAfterOwnerDead"] is False and res["ownerDeadEvents"] == ["KU:S"]


def test_dispatch_failure_rolls_back_all_held_inputs_and_user_clash_prevented(tmp_path: Path) -> None:
    res = _run_cs_harness(
        tmp_path,
        f"""
        var events = new List<string>();
        long nowMs = 1000;
        bool failNextRightDown = true;
        int physicallyHeldVk = 0;
        var hooks = new AgComputerUseNative.VisionHoldHooks {{
            SendKey = (vk, up) => {{ events.Add((up ? "KU:" : "KD:") + (char)vk); return true; }},
            SendMouseRight = (down) => {{
                events.Add(down ? "MD:R" : "MU:R");
                if (down && failNextRightDown) {{ failNextRightDown = false; return false; }}
                return true;
            }},
            IsKeyDown = (vk) => vk == physicallyHeldVk,
            CanHold = (h, p, d) => true,
            IsCursorInCombatArea = (h) => true,
            GetTimestamp = () => nowMs * 1000L,
            TimestampFrequency = 1000000L,
            IsEmergencyStopped = () => false,
            IsOwnerAlive = () => true,
        }};
        AgComputerUseNative.ConfigureVisionHoldHooks(hooks);
        string err;

        bool okDispatchFail = AgComputerUseNative.VisionHold("{OWNER_A}", 1, "up", new ushort[] {{ (ushort)'W' }}, "right", true, 0, 350, 100, 200, "dir", out err);
        string dispatchErr = err;
        var rollbackEvents = new List<string>(events);
        bool heldAfterFail = AgComputerUseNative.VisionHeld;

        events.Clear();
        physicallyHeldVk = (int)'W';
        bool okUserClash = AgComputerUseNative.VisionHold("{OWNER_A}", 2, "up", new ushort[] {{ (ushort)'W' }}, "", false, 0, 350, 100, 200, "dir", out err);
        string userClashErr = err;
        var clashEvents = new List<string>(events);

        physicallyHeldVk = 0;
        events.Clear();
        bool okHold = AgComputerUseNative.VisionHold("{OWNER_A}", 3, "up+right", new ushort[] {{ (ushort)'W', (ushort)'D' }}, "channel:Q", false, (ushort)'Q', 350, 100, 200, "dir", out err);
        bool tracksW = AgComputerUseNative.IsVisionHeldKey((int)'W');
        bool tracksD = AgComputerUseNative.IsVisionHeldKey((int)'D');
        bool tracksQ = AgComputerUseNative.IsVisionHeldKey((int)'Q');
        bool tracksE = AgComputerUseNative.IsVisionHeldKey((int)'E');
        bool tracksRightOff = AgComputerUseNative.IsVisionRightHeld();

        bool okRight = AgComputerUseNative.VisionHold("{OWNER_A}", 4, "up", new ushort[] {{ (ushort)'W' }}, "right", true, 0, 350, 100, 200, "dir", out err);
        bool tracksRightOn = AgComputerUseNative.IsVisionRightHeld();
        bool tracksQAfter = AgComputerUseNative.IsVisionHeldKey((int)'Q');

        hooks.SendMouseRight = down => {{ events.Add("failed-up"); return false; }};
        AgComputerUseNative.ReleaseVisionHold();
        AgComputerUseNative.ReleaseVisionHold();
        if (events.FindAll(e => e == "failed-up").Count != 1) throw new Exception();
        return new {{
            stats = AgComputerUseNative.VisionAttackStats,
            okDispatchFail, dispatchErr, rollbackEvents, heldAfterFail,
            okUserClash, userClashErr, clashEvents,
            okHold, tracksW, tracksD, tracksQ, tracksE, tracksRightOff,
            okRight, tracksRightOn, tracksQAfter
        }};
        """,
    )
    assert res["stats"] == {"down": 2, "keep": 0, "up": 1}
    assert res["okDispatchFail"] is False
    assert res["dispatchErr"] == "DISPATCH_FAILED"
    assert res["rollbackEvents"] == ["KD:W", "MD:R", "KU:W"]
    assert res["heldAfterFail"] is False
    assert res["okUserClash"] is False
    assert res["userClashErr"] == "USER_INPUT_CONFLICT"
    assert res["clashEvents"] == []
    assert res["okHold"] is True
    assert res["tracksW"] is True and res["tracksD"] is True and res["tracksQ"] is True
    assert res["tracksE"] is False and res["tracksRightOff"] is False
    assert res["okRight"] is True and res["tracksRightOn"] is True and res["tracksQAfter"] is False


def test_guided_worker_rejects_equipped_points_independent_of_inventory_detection(tmp_path: Path):
    result = _run_cs_harness(tmp_path, """
        int wrong = 0;
        int checkedPoints = 0;
        foreach (int width in new int[] { 960, 1280, 1920, 2560, 3440 }) {
            int height = width == 960 ? 576 : width <= 1280 ? 960 : 1080;
            foreach (int y in new int[] {80, 135, 192, 270, 300}) {
                foreach (int x in new int[] {665, 715, 742, 803, 910}) {
                    int px = (int)Math.Round((double)x * width / 960);
                    int py = (int)Math.Round((double)y * height / 576);
                    foreach (bool transfer in new bool[] {false, true}) {
                        if (AgComputerUseNative.GuidedPointAllowed(px, py, width, height, transfer)) wrong++;
                        checkedPoints++;
                    }
                }
            }
        }
        return new {
            wrong, checkedPoints,
            world = AgComputerUseNative.GuidedPointAllowed(481, 240, 960, 576, false),
            stash = AgComputerUseNative.GuidedPointAllowed(198, 235, 960, 576, true),
            inventory = AgComputerUseNative.GuidedPointAllowed(720, 350, 960, 576, true),
            unmodified = AgComputerUseNative.GuidedPointAllowed(720, 350, 960, 576, false),
            worldTransfer = AgComputerUseNative.GuidedPointAllowed(481, 240, 960, 576, true)
        };
    """)
    assert result["wrong"] == 0 and result["checkedPoints"] == 250
    assert result["world"] and result["stash"] and result["inventory"]
    assert not result["unmodified"] and not result["worldTransfer"]


def test_guided_click_release_failure_stops_input_and_retries_release(tmp_path: Path):
    result = _run_cs_harness(tmp_path, """
        var trials = new List<object>();
        foreach (string fail in new[] {"none", "button", "ctrl"}) {
            AgComputerUseNative.EmergencyStopped = false;
            var releasedCtrl = 0;
            var releasedButton = 0;
            var ok = AgComputerUseNative.RunGuidedClick(
                () => true,
                down => down || ++releasedButton > 1 || fail != "button",
                down => down || ++releasedCtrl > 1 || fail != "ctrl",
                5);
            trials.Add(new { ok, releasedCtrl, releasedButton, stopped = AgComputerUseNative.EmergencyStopped });
        }
        return new { trials };
    """)
    normal, button, ctrl = result["trials"]
    assert normal == {"ok": True, "releasedCtrl": 1, "releasedButton": 1, "stopped": False}
    assert button == {"ok": False, "releasedCtrl": 1, "releasedButton": 2, "stopped": True}
    assert ctrl == {"ok": False, "releasedCtrl": 2, "releasedButton": 1, "stopped": True}


def test_stop_during_final_preflight_prevents_new_button_or_modifier_down(tmp_path: Path):
    data = _run_cs_harness(tmp_path, """
        var log = new List<string>();
        for (var stopOn = 1; stopOn <= 2; stopOn++) {
            AgComputerUseNative.EmergencyStopped = false;
            var checks = 0;
            var ok = AgComputerUseNative.RunGuidedClick(
                () => { if (++checks == stopOn) AgComputerUseNative.EmergencyStopped = true; return true; },
                down => { log.Add(down ? "click" : "button_up"); return true; },
                down => { log.Add(down ? "ctrl" : "ctrl_up"); return true; }, 5);
            if (ok) log.Add("accepted");
            log.Add("end");
        }
        return new { log };
    """)
    assert data["log"] == ["end", "ctrl", "ctrl_up", "end"]


def test_guided_hold_is_bound_to_observed_point_for_down_keep_and_watchdog(tmp_path: Path):
    result = _run_cs_harness(tmp_path, """
        const string owner = "abcdabcdabcdabcdabcdabcdabcdabcd";
        var x = 470;
        var events = new List<string>();
        var hooks = new AgComputerUseNative.VisionHoldHooks {
            SendKey = (vk, up) => true,
            SendMouseRight = down => { events.Add(down ? "down" : "up"); return true; },
            IsKeyDown = vk => false,
            CanHold = (h, p, d) => true,
            IsCursorInCombatArea = h => true,
            CursorMatches = (h, aimX, aimY) => aimX == x && aimY == 250,
            ClientBounds = h => new int[] {0, 0, 960, 576},
            GetTimestamp = () => 1000000L,
            TimestampFrequency = 1000000L,
            IsEmergencyStopped = () => false,
            IsOwnerAlive = () => true
        };
        AgComputerUseNative.ConfigureVisionHoldHooks(hooks);
        AgComputerUseNative.GuidedOnly = true;
        AgComputerUseNative.Observe(1, 1000, new int[] {0, 0, 960, 576});
        string error;
        var stale = AgComputerUseNative.VisionHold(owner, 1, "", new ushort[0], "right", true, 0, 350, 1, 2, "", out error, 475, 250);
        var first = AgComputerUseNative.VisionHold(owner, 2, "", new ushort[0], "right", true, 0, 350, 1, 2, "", out error, 470, 250);
        x = 495;
        var keep = AgComputerUseNative.VisionHold(owner, 3, "", new ushort[0], "right", true, 0, 350, 1, 2, "", out error, 470, 250);
        var held = AgComputerUseNative.VisionHeld;
        var next = AgComputerUseNative.VisionHold(owner, 4, "", new ushort[0], "right", true, 0, 350, 1, 2, "", out error, 495, 250);
        x = 478;
        AgComputerUseNative.WatchVisionHold();
        return new { stale, first, keep, held, next, events, final = AgComputerUseNative.VisionHeld };
    """)
    assert not result["stale"] and result["first"] and not result["keep"]
    assert not result["held"] and result["next"] and not result["final"]
    assert result["events"] == ["down", "up", "down", "up"]


def test_guided_releases_stay_pending_until_confirmed_and_reject_new_down(tmp_path: Path):
    result = _run_cs_harness(tmp_path, """
        var ups = 0;
        var ctrlUps = 0;
        var downs = 0;
        var ok = AgComputerUseNative.RunGuidedClick(
            () => true, down => down || ++ups >= 4, down => down || ++ctrlUps >= 3, 5);
        var pending = AgComputerUseNative.PendingGuidedReleases;
        var again = AgComputerUseNative.RunGuidedClick(() => true,
            down => { if (down) downs++; return true; }, null, 5);
        AgComputerUseNative.WatchVisionHold();
        var remaining = AgComputerUseNative.PendingGuidedReleases;
        AgComputerUseNative.WatchVisionHold();
        var ctrlPending = AgComputerUseNative.PendingGuidedReleases;
        AgComputerUseNative.DrainGuidedReleases(120);
        return new { ok, pending, again, downs, remaining, ctrlPending, ups, ctrlUps,
            final = AgComputerUseNative.PendingGuidedReleases,
            stopped = AgComputerUseNative.EmergencyStopped };
    """)
    assert not result["ok"] and not result["again"] and result["downs"] == 0
    assert (result["pending"], result["remaining"], result["ctrlPending"], result["final"]) == (2, 2, 1, 0)
    assert result["ups"] == 4 and result["ctrlUps"] == 3 and result["stopped"]


def test_guided_deadline_expires_during_modifier_delay_and_preserves_key_release(tmp_path: Path):
    result = _run_cs_harness(tmp_path, """
        long ticks = 1000;
        var log = new List<string>();
        var hooks = new AgComputerUseNative.VisionHoldHooks {
            GetTimestamp = () => ticks,
            ClientBounds = h => new int[] {0, 0, 960, 576},
            TimestampFrequency = 1000
        };
        AgComputerUseNative.ConfigureVisionHoldHooks(hooks);
        AgComputerUseNative.GuidedOnly = true;
        AgComputerUseNative.Observe(1, 800, new int[] {0, 0, 960, 576});
        var ok = AgComputerUseNative.RunGuidedClick(
            () => true, down => { log.Add("mouse"); return true; },
            down => { log.Add(down ? "ctrl_down" : "ctrl_up"); ticks += 210; return true; }, 5);
        var stale = AgComputerUseNative.ObservationCurrent();
        AgComputerUseNative.Observe(1, ticks + 100, new int[] {0, 0, 960, 576});
        var future = AgComputerUseNative.ObservationCurrent();
        return new { ok, stale, future, log };
    """)
    assert not result["ok"] and not result["stale"] and not result["future"]
    assert result["log"] == ["ctrl_down", "ctrl_up"]


def test_authorized_transfer_loses_permission_after_window_moves_or_resizes(tmp_path: Path):
    result = _run_cs_harness(tmp_path, """
        int[] bounds = {0, 0, 960, 576};
        var events = new List<string>();
        var hooks = new AgComputerUseNative.VisionHoldHooks {
            GetTimestamp = () => 1000,
            TimestampFrequency = 1000,
            ClientBounds = h => bounds
        };
        AgComputerUseNative.ConfigureVisionHoldHooks(hooks);
        AgComputerUseNative.GuidedOnly = true;
        AgComputerUseNative.Observe(1, 990, new int[] {0, 0, 960, 576});
        var click = AgComputerUseNative.RunGuidedClick(
            () => true, down => { events.Add("mouse"); return true; },
            down => { events.Add(down ? "ctrl_down" : "ctrl_up"); bounds[0] = 500; return true; }, 5);
        var moved = AgComputerUseNative.ObservationCurrent();
        bounds[0] = 0;
        bounds[2] = 1280;
        var resized = AgComputerUseNative.ObservationCurrent();
        return new { click, moved, resized, events };
    """)
    assert not result["click"] and not result["moved"] and not result["resized"]
    assert result["events"] == ["ctrl_down", "ctrl_up"]


def test_worker_reports_unresolved_release_after_shutdown_budget(tmp_path: Path):
    result = _run_cs_harness(tmp_path, """
        var canRelease = false;
        var clicked = AgComputerUseNative.RunGuidedClick(
            () => true, down => down || canRelease, down => down || canRelease, 5);
        var drained = AgComputerUseNative.DrainGuidedReleases(20);
        var count = AgComputerUseNative.PendingGuidedReleases;
        var pending = AgComputerUseNative.PendingGuidedKeys;
        canRelease = true;
        var final = AgComputerUseNative.DrainGuidedReleases(100);
        return new { clicked, drained, count, pending, final, stopped = AgComputerUseNative.EmergencyStopped };
    """)
    assert not result["clicked"] and not result["drained"] and result["count"] == 2
    assert result["final"] and result["stopped"]
    assert sorted(result["pending"]) == [1, 17]


def test_control_release_waits_for_pending_mouse_up(tmp_path: Path):
    data = _run_cs_harness(tmp_path, """
        var events = new List<string>();
        var ready = false;
        var ok = AgComputerUseNative.RunGuidedClick(
            () => true,
            down => { if (down || ready) events.Add(down ? "button_down" : "button_up"); return down || ready; },
            down => { events.Add(down ? "ctrl_down" : "ctrl_up"); return true; }, 5);
        AgComputerUseNative.RetryGuidedReleases();
        var pending = AgComputerUseNative.PendingGuidedReleases;
        ready = true;
        var drained = AgComputerUseNative.DrainGuidedReleases(120);
        return new { ok, pending, drained, events };
    """)
    assert not data["ok"] and data["pending"] == 2 and data["drained"]
    assert data["events"] == ["ctrl_down", "button_down", "button_up", "ctrl_up"]


def test_final_mouse_dispatch_preserves_aim_and_transfer_purpose():
    source = _read_worker_source()
    assert "SendMouseFlagVerified(pressed ? down : up, data, x, y, transfer)" in source
    assert "SendVerifiedInput(inp, release, aimX, aimY, transfer)" in source
    assert "GuidedDownAllowed(aimX, aimY, transfer)" in source
    assert "DispatchVisionAttackLocked(0, true, aimX, aimY)" in source
    assert "DispatchVisionAttackLocked(pressAttackVk, true, aimX, aimY)" in source


def test_final_physical_checks_run_inside_dispatch_lock(tmp_path, monkeypatch):
    import sys

    source = _read_worker_source()
    original = "return SendInput(1, input, size);"
    assert source.count(original) == 1
    source = source.replace(original, "return 1;")
    source = source.replace("public static bool GuidedOnly { get; set; }", """
        public static bool GuidedOnly { get; set; }
        public static bool InGate() { return Monitor.IsEntered(inputGate); }
        public static uint MockDown() {
            var input = new INPUT[1];
            input[0].type = INPUT_MOUSE;
            return SendVerifiedInput(input, false, 410, 220, true);
        }
    """)
    monkeypatch.setattr(sys.modules[__name__], "_read_worker_source", lambda: source)
    result = _run_cs_harness(tmp_path, """
        var change = "";
        var hooks = new AgComputerUseNative.VisionHoldHooks {
            GetTimestamp = () => AgComputerUseNative.InGate() && change == "time" ? 2000 : 1000,
            TimestampFrequency = 1000,
            ClientBounds = h => new int[] {0, 0, 960, 576},
            IsCursorInCombatArea = h => true,
            CursorMatches = (h,x,y) => !(AgComputerUseNative.InGate() && change == "cursor"),
            IsKeyDown = key => key == 17 && !(AgComputerUseNative.InGate() && change == "ctrl")
        };
        AgComputerUseNative.ConfigureVisionHoldHooks(hooks);
        AgComputerUseNative.GuidedOnly = true;
        AgComputerUseNative.Observe(1, 999, new int[] {0, 0, 960, 576});
        var eligible = AgComputerUseNative.MockDown();
        change = "cursor";
        var cursor = AgComputerUseNative.MockDown();
        change = "ctrl";
        var ctrl = AgComputerUseNative.MockDown();
        change = "time";
        var time = AgComputerUseNative.MockDown();
        return new { eligible, cursor, ctrl, time };
    """)
    assert result == {"eligible": 1, "cursor": 0, "ctrl": 0, "time": 0}


def test_guided_click_losing_control_does_not_fall_back_to_left_click(tmp_path):
    data = _run_cs_harness(tmp_path, """
        var ctrl = true;
        var hooks = new AgComputerUseNative.VisionHoldHooks { IsKeyDown = vk => vk == 17 && ctrl };
        AgComputerUseNative.ConfigureVisionHoldHooks(hooks);
        AgComputerUseNative.GuidedOnly = true;
        var expected = AgComputerUseNative.ModifiersMatch(true);
        var plain = AgComputerUseNative.ModifiersMatch(false);
        ctrl = false;
        return new { expected, plain, lost = AgComputerUseNative.ModifiersMatch(true) };
    """)
    assert data == {"expected": True, "plain": False, "lost": False}


def test_running_hold_keeps_its_own_window_geometry_after_new_observation(tmp_path: Path):
    result = _run_cs_harness(tmp_path, """
        var bounds = new int[] { 0, 0, 960, 576 };
        var events = new List<string>();
        var hooks = new AgComputerUseNative.VisionHoldHooks {
            SendKey = (vk, up) => { events.Add(up ? "KU" : "KD"); return true; },
            SendMouseRight = down => { events.Add(down ? "MD" : "MU"); return true; },
            IsKeyDown = vk => false,
            CanHold = (h, p, d) => true,
            IsCursorInCombatArea = h => true,
            ClientBounds = h => bounds,
            CursorMatches = (h, x, y) => true,
            GetTimestamp = () => 1000000L,
            TimestampFrequency = 1000000L,
            IsEmergencyStopped = () => false,
            IsOwnerAlive = () => true
        };
        AgComputerUseNative.ConfigureVisionHoldHooks(hooks);
        AgComputerUseNative.GuidedOnly = true;
        string error;
        const string owner = "0123456789abcdef0123456789abcdef";
        AgComputerUseNative.Observe(1, 1000, bounds);
        var moving = AgComputerUseNative.VisionHold(owner, 1, "up", new ushort[] {87}, "", false, 0, 350, 1, 2, "", out error);
        bounds[0] += 50;
        AgComputerUseNative.Observe(1, 1000, bounds);
        AgComputerUseNative.WatchVisionHold();
        var afterMove = AgComputerUseNative.VisionHeld;
        var attacking = AgComputerUseNative.VisionHold(owner, 2, "", new ushort[0], "right", true, 0, 350, 1, 2, "", out error, 300, 300);
        bounds[3] += 100;
        AgComputerUseNative.WatchVisionHold();
        return new { moving, attacking, afterMove, afterAttack = AgComputerUseNative.VisionHeld, events };
    """)
    assert result["moving"] and result["attacking"]
    assert not result["afterMove"] and not result["afterAttack"]
    assert result["events"] == ["KD", "KU", "MD", "MU"]


def test_guided_hold_releases_when_modifier_changes_without_a_new_down(tmp_path: Path):
    result = _run_cs_harness(tmp_path, """
        var modifier = -1;
        var events = new List<string>();
        var hooks = new AgComputerUseNative.VisionHoldHooks {
            SendKey = (vk, up) => true,
            SendMouseRight = down => { events.Add(down ? "down" : "up"); return true; },
            IsKeyDown = vk => vk == modifier,
            CanHold = (h, p, d) => true,
            IsCursorInCombatArea = h => true,
            ClientBounds = h => new int[] {0, 0, 960, 576},
            CursorMatches = (h, x, y) => true,
            GetTimestamp = () => 1000000L, TimestampFrequency = 1000000L,
            IsEmergencyStopped = () => false, IsOwnerAlive = () => true
        };
        AgComputerUseNative.ConfigureVisionHoldHooks(hooks);
        AgComputerUseNative.GuidedOnly = true;
        AgComputerUseNative.Observe(1, 1000, new int[] {0, 0, 960, 576});
        string error;
        var prevented = 0;
        foreach (var key in new int[] {16, 17, 18}) {
            modifier = -1;
            AgComputerUseNative.VisionHold("0123456789abcdef0123456789abcdef", key, "", new ushort[0],
                "right", true, 0, 350, 1, 2, "", out error, 300, 300);
            modifier = key;
            AgComputerUseNative.WatchVisionHold();
            if (!AgComputerUseNative.VisionHeld) prevented++;
        }
        return new { prevented, events };
    """)
    assert result == {"prevented": 3, "events": ["down", "up"] * 3}


def test_settings_worker_rejects_gameplay_modified_clicks_and_unrelated_keys(tmp_path):
    source = _read_worker_source()
    fn = re.search(r"(?s)(function Test-InputOptionCommand\b.*?\r?\n\})", source)
    assert fn and "Test-InputOptionCommand $InputOptionStep" in source
    result = _run_ps_function_harness(tmp_path, fn.group(1) + """
    $open=@{keys='O';approvedAction='open_options';approvedKey='O';holdMs=40}
    $click=@{button='left';approvedAction='input';approvedGesture='click';aimed=$true;holdMs=40}
    $valid=@(
        (Test-InputOptionCommand 'open' 'press_key' $open)
        (Test-InputOptionCommand 'open' 'status' @{})
        (Test-InputOptionCommand 'input' 'click' $click)
        (Test-InputOptionCommand 'input' 'mouse_curve' @{approvedAction='input';duration=90})
        (Test-InputOptionCommand 'point_wasd' 'mouse_curve' @{approvedAction='point_wasd';duration=90})
        (Test-InputOptionCommand 'point_stash' 'mouse_curve' @{approvedAction='point_stash';duration=90})
        (Test-InputOptionCommand 'close_stash' 'click' @{approvedAction='close_stash';button='left';approvedGesture='click';aimed=$true;holdMs=40})
        (Test-InputOptionCommand 'move_up' 'press_key' @{approvedAction='move_up';keys='W';approvedKey='W';holdMs=180})
        (Test-InputOptionCommand 'point_device' 'mouse_curve' @{approvedAction='point_device';duration=90})
        (Test-InputOptionCommand 'close_atlas' 'click' @{approvedAction='close_atlas';button='left';approvedGesture='click';aimed=$true;holdMs=40})
    )
    $bad=@(
        (Test-InputOptionCommand 'open' 'click' $click)
        (Test-InputOptionCommand 'input' 'press_key' $open)
        (Test-InputOptionCommand 'input' 'vision_hold' @{})
        (Test-InputOptionCommand 'input' 'game_panel' @{})
        (Test-InputOptionCommand 'input' 'click' ($click + @{ctrl=$true}))
        (Test-InputOptionCommand 'wasd' 'click' $click)
        (Test-InputOptionCommand 'input' 'mouse_move' @{})
        (Test-InputOptionCommand 'point_wasd' 'click' @{approvedAction='point_wasd';button='left';approvedGesture='click';aimed=$true;holdMs=40})
        (Test-InputOptionCommand 'wasd' 'mouse_curve' @{approvedAction='wasd';duration=90})
        (Test-InputOptionCommand 'check_wasd' 'click' @{approvedAction='check_wasd';button='left';approvedGesture='click';aimed=$true;holdMs=40})
        (Test-InputOptionCommand 'open_stash' 'mouse_curve' @{approvedAction='open_stash';duration=90})
        (Test-InputOptionCommand 'point_stash' 'click' @{approvedAction='point_stash';button='left';approvedGesture='click';aimed=$true;holdMs=40})
        (Test-InputOptionCommand 'open_stash' 'click' @{approvedAction='open_stash';button='left';approvedGesture='click';aimed=$true;holdMs=40;ctrl=$true})
        (Test-InputOptionCommand 'close_stash' 'game_panel' @{})
        (Test-InputOptionCommand 'move_up' 'press_key' @{approvedAction='move_down';keys='W';approvedKey='W';holdMs=180})
        (Test-InputOptionCommand 'move_right' 'press_key' @{approvedAction='move_right';keys='Q';approvedKey='Q';holdMs=180})
        (Test-InputOptionCommand 'move_left' 'press_key' @{approvedAction='move_left';keys='A';approvedKey='A';holdMs=180;ctrl=$true})
        (Test-InputOptionCommand 'move_up' 'click' $click)
        (Test-InputOptionCommand 'point_device' 'click' @{approvedAction='point_device';button='left';approvedGesture='click';aimed=$true;holdMs=40})
        (Test-InputOptionCommand 'open_device' 'click' @{approvedAction='open_device';button='left';approvedGesture='transfer';aimed=$true;holdMs=40;ctrl=$true})
        (Test-InputOptionCommand 'point_atlas_close' 'press_key' $open)
        (Test-InputOptionCommand 'close_atlas' 'mouse_curve' @{approvedAction='close_atlas';duration=90})
    )
    $open.keys='P'
    $bad+=Test-InputOptionCommand 'open' 'press_key' $open
    @{valid=$valid;bad=$bad} | ConvertTo-Json -Compress
    """)
    assert result == {"valid":[True]*10,"bad":[False]*23}


def test_worker_checks_the_selected_action_in_the_active_keymap(tmp_path: Path):
    source = _read_worker_source()
    validator = re.search(r"(?s)(function Test-GuidedBinding\b.*?\r?\n\})", source)
    assert validator
    config = tmp_path / "test.ini"
    config.write_text("[GENERAL]\nlast_selected_KBM_input_mode=wasd\nuser_input_mode=wasd\n"
                      "[ACTION_KEYS]\nuse_flask_in_slot1=49\n"
                      "[WASD_ACTION_KEYS]\nuse_flask_in_slot1=51\nopen_map=9\nuse_bound_skill4=81\n"
                      "use_bound_skill3=2\nuse_dodge_roll=32\nclose_panels=32\nmove_up=87\n", encoding="utf-8")
    script = tmp_path / "test_binding.ps1"
    script.write_text(validator[1] + f"\n$path = '{config}'\n" + """
@(
    (Test-GuidedBinding '3' 'flask' $path)
    (Test-GuidedBinding '1' 'flask' $path)
    (Test-GuidedBinding 'Q' 'flask' $path)
    (Test-GuidedBinding 'Q' 'skill_4' $path)
    (Test-GuidedBinding 'tab' 'open_tab_map' $path)
    (Test-GuidedBinding 'Space' 'dodge' $path)
    (Test-GuidedBinding 'Q' 'skill_5' $path)
    (Test-GuidedBinding 'right' 'skill_3' $path)
    (Test-GuidedBinding 'right' 'skill_4' $path)
    (Test-GuidedBinding 'W' 'move_up' $path)
    $InputOptionStep='move_up'
    (Test-GuidedBinding 'W' 'move_up' $path)
    (Test-GuidedBinding 'A' 'move_up' $path)
    (Test-GuidedBinding 'W' 'move_down' $path)
) | ConvertTo-Json -Compress
""", encoding="utf-8-sig")
    result = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden",
                             "-File", str(script)], capture_output=True, check=True, timeout=20)
    assert json.loads(result.stdout) == [True, False, False, True, True, True, False, True, False, False, True, False, False]


def test_final_check_blocks_moved_key_aim_and_stop_during_geometry_read(tmp_path: Path):
    result = _run_cs_harness(tmp_path, """
        var currentX = 520;
        var stopping = false;
        var hooks = new AgComputerUseNative.VisionHoldHooks {
            GetTimestamp = () => 1000,
            TimestampFrequency = 1000,
            IsCursorInCombatArea = h => currentX < 600,
            CursorMatches = (h, x, y) => x == currentX && y == 205,
            ClientBounds = h => {
                if (stopping) AgComputerUseNative.EmergencyStopped = true;
                return new int[] {0, 0, 960, 576};
            }
        };
        AgComputerUseNative.ConfigureVisionHoldHooks(hooks);
        AgComputerUseNative.GuidedOnly = true;
        AgComputerUseNative.Observe(1, 999, new int[] {0, 0, 960, 576});
        var eligible = AgComputerUseNative.GuidedDownAllowed(520, 205);
        currentX = 523;
        var drifted = AgComputerUseNative.GuidedDownAllowed(520, 205);
        currentX = 721;
        var equipment = AgComputerUseNative.GuidedDownAllowed(721, 205);
        stopping = true;
        var late = AgComputerUseNative.GuidedDownAllowed();
        return new { eligible, drifted, equipment, late };
    """)
    assert result == {"eligible": True, "drifted": False, "equipment": False, "late": False}


def test_cursor_emergency_stop_and_position_change_share_one_gate(tmp_path, monkeypatch):
    import sys
    source = _read_worker_source()
    assert source.count("return SetCursorPos(x, y);") == 1
    source = source.replace("return SetCursorPos(x, y);", "return Monitor.IsEntered(inputGate);")
    source = source.replace("private static bool BotSetCursorPos", "public static bool BotSetCursorPos")
    monkeypatch.setattr(sys.modules[__name__], "_read_worker_source", lambda: source)
    result = _run_cs_harness(tmp_path, """
        var running = AgComputerUseNative.BotSetCursorPos(420, 240);
        AgComputerUseNative.EmergencyStopped = true;
        var stopped = AgComputerUseNative.BotSetCursorPos(420, 240);
        return new { running, stopped };
    """)
    assert result == {"running": True, "stopped": False}


def test_emergency_request_is_visible_during_a_locked_preflight(tmp_path, monkeypatch):
    import sys
    source = _read_worker_source().replace("public static bool GuidedOnly { get; set; }", """
        public static bool GuidedOnly { get; set; }
        public static bool CheckStopFromAnotherThread() {
            var ready = new ManualResetEvent(false);
            var watcher = new Thread(() => { ready.Set(); EmergencyStopped = true; });
            bool published;
            lock (inputGate) {
                watcher.Start();
                ready.WaitOne(1000);
                published = SpinWait.SpinUntil(() => EmergencyStopped, 500);
            }
            watcher.Join(1000);
            return published;
        }
    """)
    monkeypatch.setattr(sys.modules[__name__], "_read_worker_source", lambda: source)
    result = _run_cs_harness(tmp_path, "return new { published = AgComputerUseNative.CheckStopFromAnotherThread() };")
    assert result["published"]


def test_guided_snapshot_rejects_changes_to_mouse_and_movement_in_same_session(tmp_path):
    source = _read_worker_source()
    verifier = re.search(r"(?s)(function Test-GuidedSnapshot\b.*?\r?\n\})", source)
    assert verifier
    import hashlib
    initial = "[GENERAL]\nuser_input_mode=wasd\nlast_selected_KBM_input_mode=wasd\n[WASD_ACTION_KEYS]\nmove_up=87\nuse_bound_skill2=5\n"
    expected = hashlib.sha256(initial.encode()).hexdigest()
    paths = []
    for i, value in enumerate((initial, initial.replace("move_up=87","move_up=70"),
                                initial.replace("skill2=5","skill3=5"), initial.replace("=wasd", "=mouse"))):
        path = tmp_path / f"layout-{i}.ini"
        path.write_bytes(value.replace("\n", "\r\n").encode("utf-8-sig"))
        paths.append(path)
    script = tmp_path / "test_snapshot.ps1"
    calls = "\n".join(f"  (Test-GuidedSnapshot '{expected}' '{path}')" for path in paths)
    script.write_text(verifier[1] + "\n@(\n" + calls + "\n) | ConvertTo-Json -Compress\n", encoding="utf-8-sig")
    out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden",
                          "-File", str(script)], capture_output=True, check=True, timeout=20)
    assert json.loads(out.stdout) == [True, False, False, False]


def test_attack_cursor_allowed_combat_play_area_and_validation(tmp_path: Path) -> None:
    res = _run_cs_harness(
        tmp_path,
        f"""
        int left = 100, top = 50, width = 960, height = 576;
        bool centerOk = AgComputerUseNative.IsAttackCursorInAllowedCombatArea(left + 480, top + 288, left, top, width, height);
        bool rightFieldOk = AgComputerUseNative.IsAttackCursorInAllowedCombatArea(left + 700, top + 280, left, top, width, height);
        bool titleBarBlocked = AgComputerUseNative.IsAttackCursorInAllowedCombatArea(left + 480, top + 20, left, top, width, height);
        bool outsideBlocked = AgComputerUseNative.IsAttackCursorInAllowedCombatArea(left - 10, top + 288, left, top, width, height);
        bool chatBlocked = AgComputerUseNative.IsAttackCursorInAllowedCombatArea(left + 200, top + 340, left, top, width, height);
        bool bottomHudBlocked = AgComputerUseNative.IsAttackCursorInAllowedCombatArea(left + 480, top + 520, left, top, width, height);
        bool topRightHudBlocked = AgComputerUseNative.IsAttackCursorInAllowedCombatArea(left + 840, top + 120, left, top, width, height);
        bool bottomRightHudBlocked = AgComputerUseNative.IsAttackCursorInAllowedCombatArea(left + 830, top + 430, left, top, width, height);
        bool farLeftBlocked = AgComputerUseNative.IsAttackCursorInAllowedCombatArea(left + 50, top + 288, left, top, width, height);
        bool farRightBlocked = AgComputerUseNative.IsAttackCursorInAllowedCombatArea(left + 920, top + 288, left, top, width, height);

        var events = new List<string>();
        bool cursorAllowed = false;
        var hooks = new AgComputerUseNative.VisionHoldHooks {{
            SendKey = (vk, up) => {{ events.Add((up ? "KU:" : "KD:") + (char)vk); return true; }},
            SendMouseRight = (down) => {{ events.Add(down ? "MD:R" : "MU:R"); return true; }},
            IsKeyDown = (vk) => false,
            CanHold = (h, p, d) => true,
            IsCursorInCombatArea = (h) => cursorAllowed,
            GetTimestamp = () => 1000000L,
            TimestampFrequency = 1000000L,
            IsEmergencyStopped = () => false,
            IsOwnerAlive = () => true,
        }};
        AgComputerUseNative.ConfigureVisionHoldHooks(hooks);
        string err;

        bool walkOnlyAllowedWithBlockedCursor = AgComputerUseNative.VisionHold("{OWNER_A}", 1, "up", new ushort[] {{ (ushort)'W' }}, "", false, 0, 350, 100, 200, "dir", out err);
        events.Clear();

        bool attackBlockedWhenCursorOutside = AgComputerUseNative.VisionHold("{OWNER_A}", 2, "up", new ushort[] {{ (ushort)'W' }}, "right", true, 0, 350, 100, 200, "dir", out err);
        string attackBlockedErr = err;
        var blockedAttackEvents = new List<string>(events);

        bool badOwner = AgComputerUseNative.VisionHold("NOTHEX", 1, "up", new ushort[] {{ (ushort)'W' }}, "", false, 0, 350, 100, 200, "dir", out err);
        string badOwnerErr = err;

        bool badDir = AgComputerUseNative.VisionHold("{OWNER_A}", 3, "right+up", new ushort[] {{ (ushort)'D', (ushort)'W' }}, "", false, 0, 350, 100, 200, "dir", out err);
        string badDirErr = err;

        bool opposingDir = AgComputerUseNative.VisionHold("{OWNER_A}", 3, "up+down", new ushort[] {{ (ushort)'W', (ushort)'S' }}, "", false, 0, 350, 100, 200, "dir", out err);
        string opposingDirErr = err;

        bool dupKey = AgComputerUseNative.VisionHold("{OWNER_A}", 3, "up", new ushort[] {{ (ushort)'W' }}, "channel:W", false, (ushort)'W', 350, 100, 200, "dir", out err);
        string dupKeyErr = err;

        bool escKey = AgComputerUseNative.VisionHold("{OWNER_A}", 3, "", new ushort[0], "channel:Q", false, 0x1B, 350, 100, 200, "dir", out err);
        string escKeyErr = err;

        return new {{
            centerOk, rightFieldOk, titleBarBlocked, outsideBlocked, chatBlocked,
            bottomHudBlocked, topRightHudBlocked, bottomRightHudBlocked, farLeftBlocked, farRightBlocked,
            walkOnlyAllowedWithBlockedCursor,
            attackBlockedWhenCursorOutside, attackBlockedErr, blockedAttackEvents,
            badOwner, badOwnerErr,
            badDir, badDirErr,
            opposingDir, opposingDirErr,
            dupKey, dupKeyErr,
            escKey, escKeyErr
        }};
        """,
    )
    assert res["centerOk"] is True
    assert res["rightFieldOk"] is True
    assert res["titleBarBlocked"] is False
    assert res["outsideBlocked"] is False
    assert res["chatBlocked"] is True
    assert res["bottomHudBlocked"] is True
    assert res["topRightHudBlocked"] is True
    assert res["bottomRightHudBlocked"] is True
    assert res["farLeftBlocked"] is True
    assert res["farRightBlocked"] is True
    assert res["walkOnlyAllowedWithBlockedCursor"] is True
    assert res["attackBlockedWhenCursorOutside"] is False
    assert res["attackBlockedErr"] == "ATTACK_CURSOR_BLOCKED"
    assert "MD:R" not in res["blockedAttackEvents"]
    assert res["badOwner"] is False and res["badOwnerErr"] == "INVALID_OWNER"
    assert res["badDir"] is False and res["badDirErr"] == "INVALID_DIRECTION"
    assert res["opposingDir"] is False and res["opposingDirErr"] == "INVALID_DIRECTION"
    assert res["dupKey"] is False and res["dupKeyErr"] == "INVALID_ATTACK"
    assert res["escKey"] is False and res["escKeyErr"] == "INVALID_ATTACK"


def test_ps_vision_skill_key_protection_with_mock_ini(tmp_path: Path) -> None:
    ini = tmp_path / "poe2_production_Config.ini"
    ini.write_text(
        "[GENERAL]\n"
        "last_selected_KBM_input_mode=wasd\n"
        "user_input_mode=wasd\n"
        "[WASD_ACTION_KEYS]\n"
        "move_up=87\n"
        "move_down=83\n"
        "move_left=65\n"
        "move_right=68\n"
        "use_bound_skill1=81\n"
        "use_bound_skill2=53\n"
        "use_bound_skill3=69 2\n"
        "use_bound_skill4=87\n",
        encoding="utf-8",
    )
    res = _run_ps_function_harness(
        tmp_path,
        f"""
        $cfg = '{ini}'
        @{{
            qAllowed = Test-VisionSkillKey 'Q' $cfg
            fiveAllowed = Test-VisionSkillKey '5' $cfg
            flask1Blocked = Test-VisionSkillKey '1' $cfg
            flask2Blocked = Test-VisionSkillKey '2' $cfg
            modifiedEBlocked = Test-VisionSkillKey 'E' $cfg
            moveWBlocked = Test-VisionSkillKey 'W' $cfg
            panelIBlocked = Test-VisionSkillKey 'I' $cfg
            panelCBlocked = Test-VisionSkillKey 'C' $cfg
            escBlocked = Test-VisionSkillKey 'Esc' $cfg
            lowerQBlocked = Test-VisionSkillKey 'q' $cfg
            unboundRBlocked = Test-VisionSkillKey 'R' $cfg
            ctrlQBlocked = Test-VisionSkillKey 'Ctrl+Q' $cfg
        }} | ConvertTo-Json -Compress
        """,
    )
    assert res["qAllowed"] is True
    assert res["fiveAllowed"] is True
    assert res["flask1Blocked"] is False
    assert res["flask2Blocked"] is False
    assert res["modifiedEBlocked"] is False
    assert res["moveWBlocked"] is False
    assert res["panelIBlocked"] is False
    assert res["panelCBlocked"] is False
    assert res["escBlocked"] is False
    assert res["lowerQBlocked"] is False
    assert res["unboundRBlocked"] is False
    assert res["ctrlQBlocked"] is False


def test_health_guards_flags_and_stale_or_missing_heartbeats(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    for name in ("reflex_bot_status.json", "overlay_heartbeat.json", "continuous_stream_status.json"):
        (state_dir / name).write_text("{}", encoding="utf-8")

    res = _run_cs_harness(
        tmp_path,
        f"""
        string dir = @"{state_dir}";
        bool healthyBase = AgComputerUseNative.IsVisionStateDirHealthy(dir);

        var flagResults = new Dictionary<string, bool>();
        foreach (string f in new[] {{ "reflex_stop.flag", "reflex_pause.flag", "continuous_stream_stop.flag", "debug_overlay_stop.flag", "panel_hold.flag" }}) {{
            string p = System.IO.Path.Combine(dir, f);
            System.IO.File.WriteAllText(p, "1");
            flagResults[f] = AgComputerUseNative.IsVisionStateDirHealthy(dir);
            System.IO.File.Delete(p);
        }}

        string hb = System.IO.Path.Combine(dir, "overlay_heartbeat.json");
        System.IO.File.SetLastWriteTimeUtc(hb, DateTime.UtcNow.AddSeconds(-2.0));
        bool staleHb = AgComputerUseNative.IsVisionStateDirHealthy(dir);
        System.IO.File.Delete(hb);
        bool missingHb = AgComputerUseNative.IsVisionStateDirHealthy(dir);

        return new {{ healthyBase, flagResults, staleHb, missingHb }};
        """,
    )
    assert res["healthyBase"] is True
    for flag_name, allowed in res["flagResults"].items():
        assert allowed is False, f"{flag_name} should block vision hold"
    assert res["staleHb"] is False
    assert res["missingHb"] is False


def test_handle_action_vision_hold_and_release_api_contract(tmp_path: Path) -> None:
    source = _read_worker_source()
    cs_code = _extract_cs_code(source)
    mutating_line = [ln for ln in source.splitlines() if ln.startswith("$MUTATING_ACTIONS =")][0]
    strict_int_fn = re.search(r"(?s)(function Test-StrictInt\b.*?\r?\n\})", source).group(1)
    hold_snap_fn = re.search(r"(?s)(function Get-HoldStateSnapshot\b.*?\r?\n\})", source).group(1)
    handle_fn = re.search(r"(?s)(function Handle-Action\b.*?\r?\n\})\r?\n\r?\ntry \{", source).group(1)

    state_dir = tmp_path / "worker_state"
    state_dir.mkdir()
    script = tmp_path / "handle_action_harness.ps1"
    script.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        "[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)\n"
        "$cs = @'\n"
        + cs_code
        + "\n'@\n"
        "Add-Type -TypeDefinition $cs -ReferencedAssemblies System.Drawing, System.Windows.Forms\n"
        + mutating_line
        + "\n"
        + strict_int_fn
        + "\n"
        + hold_snap_fn
        + "\n"
        "function Get-WalkCombo([string]$direction) {\n"
        "  $map = @{ up='W'; down='S'; left='A'; right='D' }\n"
        "  return (($direction.Split('+') | ForEach-Object { $map[$_] }) -join '+')\n"
        "}\n"
        "function Test-VisionSkillKey([string]$Key, [string]$ConfigPath = '') {\n"
        "  return $Key -ceq 'Q'\n"
        "}\n"
        "$GameHwnd = [long]1234\n"
        "$GamePid = [int]5678\n"
        f"$StateDir = '{state_dir}'\n"
        + handle_fn
        + "\n"
        "$events = New-Object System.Collections.Generic.List[string]\n"
        "$hooks = New-Object AgComputerUseNative+VisionHoldHooks\n"
        "$hooks.SendKey = [Func[uint16,bool,bool]]{ param($vk,$up) $p = if ($up) { 'KU:' } else { 'KD:' }; $events.Add($p + [char]$vk); return $true }\n"
        "$hooks.SendMouseRight = [Func[bool,bool]]{ param($down) $m = if ($down) { 'MD:R' } else { 'MU:R' }; $events.Add($m); return $true }\n"
        "$hooks.IsKeyDown = [Func[int,bool]]{ param($vk) return $false }\n"
        "$hooks.CanHold = [Func[long,uint32,string,bool]]{ param($h,$p,$d) return $true }\n"
        "$hooks.IsCursorInCombatArea = [Func[long,bool]]{ param($h) return $true }\n"
        "$hooks.GetTimestamp = [Func[long]]{ return 1000000L }\n"
        "$hooks.TimestampFrequency = 1000000L\n"
        "$hooks.IsEmergencyStopped = [Func[bool]]{ return $false }\n"
        "$hooks.IsOwnerAlive = [Func[bool]]{ return $true }\n"
        "[AgComputerUseNative]::ConfigureVisionHoldHooks($hooks)\n"
        "[AgComputerUseNative]::EmergencyStopped = $true\n"
        "$relUnsafe = Handle-Action 'vision_release' ([pscustomobject]@{ owner = '" + OWNER_A + "'; seq = 1 })\n"
        "$relBadSeqType = Handle-Action 'vision_release' ([pscustomobject]@{ owner = '" + OWNER_A + "'; seq = '2' })\n"
        "$relBadSeqBool = Handle-Action 'vision_release' ([pscustomobject]@{ owner = '" + OWNER_A + "'; seq = $true })\n"
        "$holdWhenEsc = Handle-Action 'vision_hold' ([pscustomobject]@{ owner = '" + OWNER_A + "'; seq = 2; direction = 'up'; attack = ''; leaseMs = 350 })\n"
        "[AgComputerUseNative]::EmergencyStopped = $false\n"
        "$errRef = ''\n"
        "$null = [AgComputerUseNative]::VisionHold('" + OWNER_A + "', 5, 'up', [uint16[]]@([uint16][char]'W'), 'right', $true, [uint16]0, 350, $GameHwnd, $GamePid, $StateDir, [ref]$errRef)\n"
        "$heldBeforeConflict = [AgComputerUseNative]::VisionHeld\n"
        "$events.Clear()\n"
        "try { $null = Handle-Action 'click' ([pscustomobject]@{ x = 100; y = 100 }) } catch {}\n"
        "$heldAfterClickConflict = [AgComputerUseNative]::VisionHeld\n"
        "$conflictReleaseEvents = @($events)\n"
        "$null = [AgComputerUseNative]::VisionHold('" + OWNER_A + "', 6, 'up', [uint16[]]@([uint16][char]'W'), 'right', $true, [uint16]0, 350, $GameHwnd, $GamePid, $StateDir, [ref]$errRef)\n"
        "$events.Clear()\n"
        "try { $null = Handle-Action 'mouse_curve' ([pscustomobject]@{ x = 100; y = 100; duration = 50 }) } catch {}\n"
        "$curveThrewReleased = [AgComputerUseNative]::VisionHeld\n"
        "$null = [AgComputerUseNative]::VisionRelease('" + OWNER_A + "', 7, [ref]$errRef)\n"
        "@{\n"
        "  relUnsafe = $relUnsafe\n"
        "  relBadSeqType = $relBadSeqType\n"
        "  relBadSeqBool = $relBadSeqBool\n"
        "  holdWhenEsc = $holdWhenEsc\n"
        "  heldBeforeConflict = $heldBeforeConflict\n"
        "  heldAfterClickConflict = $heldAfterClickConflict\n"
        "  conflictReleaseEvents = $conflictReleaseEvents\n"
        "  curveThrewReleased = $curveThrewReleased\n"
        "} | ConvertTo-Json -Depth 6 -Compress\n",
        encoding="utf-8-sig",
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
        capture_output=True,
        encoding="utf-8",
        timeout=30,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data["relUnsafe"] == {
        "ok": True,
        "direction": "",
        "attack": "",
        "seq": 1,
        "visionAttackStats": {"down": 0, "keep": 0, "up": 0},
    }
    assert data["relBadSeqType"] == {"ok": False, "error": "INVALID_SEQ"}
    assert data["relBadSeqBool"] == {"ok": False, "error": "INVALID_SEQ"}
    assert data["holdWhenEsc"]["ok"] is False and data["holdWhenEsc"]["error"] == "EMERGENCY_STOPPED"
    assert data["heldBeforeConflict"] is True
    assert data["heldAfterClickConflict"] is False
    assert data["conflictReleaseEvents"] == ["MU:R", "KU:W"]
    assert data["curveThrewReleased"] is False
