"""Full vision-policy retrain runner (from_scratch / resume) with binary-split batching and live progress."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

PROGRESS_FILENAME = "retrain_progress.json"
DEFAULT_BATCH_SIZE = 32
DEFAULT_MIN_BISECT = 16


def default_policy_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", "")) / "Poe2Guide"
    return base / "vision-policy"


def progress_path(policy_dir: Path) -> Path:
    return Path(policy_dir) / PROGRESS_FILENAME


def _pid_alive(pid: Any) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        import psutil  # type: ignore

        return psutil.pid_exists(pid)
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            kernel32.GetExitCodeProcess.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return ctypes.get_last_error() == 5  # ERROR_ACCESS_DENIED => alive
            try:
                code = wintypes.DWORD()
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return int(code.value) == STILL_ACTIVE
                return False
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def write_retrain_progress(policy_dir: Path, data: Dict[str, Any]) -> Path:
    target = progress_path(policy_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(data)
    payload["updated_at"] = time.time()
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(target)
    return target


def detect_external_retrain() -> Optional[Dict[str, Any]]:
    """Detect an externally launched bisect/full retrain Python process."""
    try:
        import psutil  # type: ignore
    except Exception:
        return None
    my_pid = os.getpid()
    markers = ("run_bisect_retrain", "full_retrain.py", "vision_policy.py")
    try:
        for proc in psutil.process_iter(["pid", "name"]):
            pid = proc.info.get("pid")
            if not pid or pid == my_pid:
                continue
            name = str(proc.info.get("name") or "").lower()
            if "python" not in name:
                continue
            try:
                cmdline_parts = proc.cmdline() or []
            except Exception:
                continue
            cmdline = " ".join(cmdline_parts)
            if any(m in cmdline for m in markers):
                return {
                    "status": "running",
                    "mode": "external",
                    "pid": int(pid),
                    "external": True,
                    "progress_pct": None,
                    "processed_sessions": 0,
                    "total_sessions": 0,
                    "adopted_sessions": 0,
                    "discarded_sessions": 0,
                    "fixed_score": None,
                    "composite_score": None,
                    "message": f"외부 전체 재학습 진행 중 (PID {pid})",
                    "updated_at": time.time(),
                }
    except Exception:
        return None
    return None


def read_retrain_progress(
    policy_dir: Path,
    *,
    check_external: bool = True,
) -> Optional[Dict[str, Any]]:
    target = progress_path(policy_dir)
    data: Optional[Dict[str, Any]] = None
    if target.is_file():
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                data = raw
        except Exception:
            data = None

    if data is not None and data.get("status") == "running":
        pid = data.get("pid")
        if pid and not _pid_alive(pid):
            data = dict(data)
            data["status"] = "stopped"
            data["message"] = data.get("message") or "이전 재학습 프로세스가 종료되었습니다."

    if (data is None or data.get("status") != "running") and check_external:
        ext = detect_external_retrain()
        if ext is not None:
            return ext
    return data


def is_retrain_running(policy_dir: Path, *, check_external: bool = True) -> bool:
    info = read_retrain_progress(policy_dir, check_external=check_external)
    return bool(info and info.get("status") == "running")


def format_retrain_status(info: Optional[Dict[str, Any]]) -> Tuple[str, Optional[int], bool]:
    """Return (display_text, percent_or_None, is_active)."""
    if not info:
        return "", None, False
    status = str(info.get("status") or "idle")
    mode = str(info.get("mode") or "")
    mode_ko = {
        "from_scratch": "처음부터",
        "resume": "이어서",
        "external": "외부 실행",
    }.get(mode, mode or "재학습")

    proc_n = int(info.get("processed_sessions") or 0)
    total_n = int(info.get("total_sessions") or 0)
    adopted = int(info.get("adopted_sessions") or 0)
    discarded = int(info.get("discarded_sessions") or 0)
    pct = info.get("progress_pct")
    if pct is None and total_n > 0:
        pct = int(round(100.0 * proc_n / total_n))
    if isinstance(pct, (int, float)):
        pct = max(0, min(100, int(round(pct))))
    else:
        pct = None

    parts: List[str] = []
    if status == "running":
        parts.append(f"전체 재학습 진행 중 ({mode_ko})")
    elif status == "completed":
        parts.append(f"전체 재학습 완료 ({mode_ko})")
    elif status == "failed":
        parts.append(f"전체 재학습 실패 ({mode_ko})")
    else:
        parts.append(f"전체 재학습 중단 ({mode_ko})")

    if total_n > 0:
        parts.append(f"{proc_n}/{total_n}판 (채택 {adopted} · 폐기 {discarded})")

    fixed = info.get("fixed_score")
    comp = info.get("composite_score")
    score_bits: List[str] = []
    if isinstance(fixed, (int, float)):
        score_bits.append(f"고정 {fixed:.3f}")
    if isinstance(comp, (int, float)):
        score_bits.append(f"종합 {comp:.3f}")
    if score_bits:
        parts.append(" / ".join(score_bits))

    msg = str(info.get("message") or "").strip()
    if msg and total_n == 0:
        parts.append(msg)

    return " · ".join(parts), pct, (status == "running")


def backup_candidate_model(policy_dir: Path) -> Optional[Path]:
    policy_dir = Path(policy_dir)
    cand = policy_dir / "candidate.pt"
    if not cand.is_file():
        return None
    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup = policy_dir / f"candidate.backup.{stamp}.pt"
    shutil.copy2(cand, backup)
    metrics = policy_dir / "metrics.json"
    if metrics.is_file():
        shutil.copy2(metrics, policy_dir / f"metrics.backup.{stamp}.json")
    return backup


def collect_session_dirs(root: Path) -> List[Path]:
    """Collect all recording session directories containing manifest.jsonl."""
    root = Path(root)
    if not root.exists():
        return []
    found: List[Path] = []
    seen = set()
    for manifest in sorted(root.rglob("manifest.jsonl")):
        sdir = manifest.parent
        key = str(sdir.resolve()).casefold()
        if key not in seen:
            seen.add(key)
            found.append(sdir)
    return found


def _default_train_batch(
    batch: Sequence[Path],
    policy_dir: Path,
) -> Dict[str, Any]:
    """Run vision_policy training on a batch of sessions using Option B balanced criteria."""
    from . import vision_policy  # type: ignore

    # Delegate to vision_policy incremental training if available
    train_fn = getattr(vision_policy, "train_sessions", None)
    if callable(train_fn):
        res = train_fn(list(batch), policy_dir)
        return res if isinstance(res, dict) else {"promoted": bool(res)}
    raise RuntimeError("vision_policy.train_sessions is not available")


def run_full_retrain(
    root: Path,
    policy_dir: Path,
    *,
    mode: str = "resume",
    batch_size: int = DEFAULT_BATCH_SIZE,
    min_bisect: int = DEFAULT_MIN_BISECT,
    train_fn: Optional[Callable[[Sequence[Path], Path], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    if mode not in ("from_scratch", "resume"):
        raise ValueError(f"Unsupported retrain mode: {mode}")

    root = Path(root)
    policy_dir = Path(policy_dir)
    policy_dir.mkdir(parents=True, exist_ok=True)
    runner = train_fn or _default_train_batch

    # Stage additional recordings (UI / town / activity) via recording_sources if present
    try:
        from . import recording_sources  # type: ignore

        stage_fn = getattr(recording_sources, "stage_additional_recordings", None)
        if callable(stage_fn):
            stage_fn(root)
    except Exception:
        pass

    all_sessions = collect_session_dirs(root)
    processed_names: List[str] = []
    adopted_count = 0
    discarded_count = 0
    fixed_score: Optional[float] = None
    composite_score: Optional[float] = None

    if mode == "from_scratch":
        backup_candidate_model(policy_dir)
        cand = policy_dir / "candidate.pt"
        if cand.is_file():
            cand.unlink()
    else:
        prev = read_retrain_progress(policy_dir, check_external=False)
        if prev and isinstance(prev.get("processed_session_names"), list):
            processed_names = [str(x) for x in prev["processed_session_names"]]
            adopted_count = int(prev.get("adopted_sessions") or 0)
            discarded_count = int(prev.get("discarded_sessions") or 0)
            fixed_score = prev.get("fixed_score")
            composite_score = prev.get("composite_score")

    done_set = {x.casefold() for x in processed_names}
    remaining = [s for s in all_sessions if s.name.casefold() not in done_set]
    total_sessions = len(all_sessions)

    def _emit(status: str, message: str) -> Dict[str, Any]:
        proc_n = len(processed_names)
        pct = int(round(100.0 * proc_n / total_sessions)) if total_sessions > 0 else 100
        state = {
            "status": status,
            "mode": mode,
            "pid": os.getpid(),
            "progress_pct": max(0, min(100, pct)),
            "processed_sessions": proc_n,
            "total_sessions": total_sessions,
            "adopted_sessions": adopted_count,
            "discarded_sessions": discarded_count,
            "fixed_score": fixed_score,
            "composite_score": composite_score,
            "processed_session_names": list(processed_names),
            "message": message,
        }
        write_retrain_progress(policy_dir, state)
        return state

    _emit("running", f"총 {total_sessions}판 중 {len(remaining)}판 학습 준비")

    def _process_chunk(chunk: List[Path]) -> None:
        nonlocal adopted_count, discarded_count, fixed_score, composite_score
        if not chunk:
            return
        try:
            res = runner(chunk, policy_dir) or {}
            promoted = bool(res.get("promoted", False)) and not bool(res.get("regressed", False))
        except Exception:
            res = {}
            promoted = False

        if promoted:
            adopted_count += len(chunk)
            if isinstance(res.get("fixed_score"), (int, float)):
                fixed_score = float(res["fixed_score"])
            if isinstance(res.get("composite_score"), (int, float)):
                composite_score = float(res["composite_score"])
            processed_names.extend(s.name for s in chunk)
            _emit("running", f"{len(chunk)}판 묶음 채택 완료")
            return

        if len(chunk) > max(1, int(min_bisect)):
            mid = len(chunk) // 2
            _emit("running", f"{len(chunk)}판 묶음 보류 → {mid}판/{len(chunk) - mid}판 이진 분할")
            _process_chunk(chunk[:mid])
            _process_chunk(chunk[mid:])
            return

        discarded_count += len(chunk)
        processed_names.extend(s.name for s in chunk)
        _emit("running", f"{len(chunk)}판 묶음 폐기")

    step = max(1, int(batch_size))
    for i in range(0, len(remaining), step):
        _process_chunk(remaining[i : i + step])

    return _emit("completed", "전체 재학습 완료")


def launch_full_retrain_background(
    root: Path,
    policy_dir: Path,
    *,
    mode: str = "resume",
) -> int:
    """Spawn full_retrain.py in a detached background Python process."""
    if mode not in ("from_scratch", "resume"):
        raise ValueError(f"Unsupported retrain mode: {mode}")

    script = (
        Path(sys._MEIPASS) / "play_runtime/full_retrain.py"
        if hasattr(sys, "_MEIPASS")
        else Path(__file__).resolve()
    )
    py_exe = Path(os.environ.get("LOCALAPPDATA", "")) / "Poe2Guide/detector-lab/.venv/Scripts/pythonw.exe"
    if not py_exe.is_file():
        py_exe = Path(sys.executable)

    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    creationflags = 0x00004000 | 0x08000000 if sys.platform == "win32" else 0
    proc = subprocess.Popen(
        [
            str(py_exe),
            str(script),
            "--root",
            str(root),
            "--policy-dir",
            str(policy_dir),
            "--mode",
            mode,
        ],
        env=env,
        creationflags=creationflags,
        close_fds=True,
    )
    write_retrain_progress(
        policy_dir,
        {
            "status": "running",
            "mode": mode,
            "pid": proc.pid,
            "progress_pct": 0,
            "processed_sessions": 0,
            "total_sessions": 0,
            "adopted_sessions": 0,
            "discarded_sessions": 0,
            "fixed_score": None,
            "composite_score": None,
            "message": "전체 재학습 프로세스 시작 중...",
        },
    )
    return int(proc.pid)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="POE2 시각 AI 전체 재학습 실행기")
    parser.add_argument("--root", type=str, required=True, help="녹화 루트 폴더")
    parser.add_argument("--policy-dir", type=str, default=str(default_policy_dir()))
    parser.add_argument("--mode", choices=("from_scratch", "resume"), default="resume")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--min-bisect", type=int, default=DEFAULT_MIN_BISECT)
    args = parser.parse_args(argv)
    try:
        run_full_retrain(
            Path(args.root),
            Path(args.policy_dir),
            mode=args.mode,
            batch_size=args.batch_size,
            min_bisect=args.min_bisect,
        )
        return 0
    except Exception as exc:
        write_retrain_progress(
            Path(args.policy_dir),
            {
                "status": "failed",
                "mode": args.mode,
                "pid": os.getpid(),
                "message": f"오류: {exc}",
            },
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
