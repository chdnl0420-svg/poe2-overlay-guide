"""비블로킹 동일 frame_id 원본+디버그 쌍 순환 기록기 (Combat Flight Recorder)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import json
import os
import queue
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .state import ROOT as BASE_DIR

VALID_TRIGGERS = (
    "first_motion_candidate",
    "attack_approved",
    "target_lost_or_dead",
    "ice_release",
    "reattack_after_release",
    "worker_error",
    "empty_or_boss_sample",
)


@dataclass
class FrameRecord:
    frame_id: int
    frame_ts: float
    raw_jpeg: Optional[bytes]
    raw_shape: Tuple[int, int]
    meta: Dict[str, Any]


def _draw_dashed_rect(
    canvas: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 1,
    dash_len: int = 6,
) -> None:
    x0, y0 = int(pt1[0]), int(pt1[1])
    x1, y1 = int(pt2[0]), int(pt2[1])
    for start, end in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = int(max(abs(dx), abs(dy)))
        if length <= 0:
            continue
        step = max(2, dash_len * 2)
        for off in range(0, length, step):
            t0 = off / float(length)
            t1 = min(length, off + dash_len) / float(length)
            p_a = (int(round(start[0] + dx * t0)), int(round(start[1] + dy * t0)))
            p_b = (int(round(start[0] + dx * t1)), int(round(start[1] + dy * t1)))
            cv2.line(canvas, p_a, p_b, color, thickness, cv2.LINE_AA)


def render_debug_pair_frame_bgr(raw_bgr: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    """원본 게임 프레임 사본 위에 미확정 후보·확정 표적·소실 표적·공격 허용 대상·조준점·워커 상태를 그립니다."""
    dbg = raw_bgr.copy()
    h, w = dbg.shape[:2]
    allowed_id = meta.get("allowedTargetId")

    # 1. 미확정 후보 (회색 점선)
    for c in meta.get("candidates") or ():
        if not isinstance(c, dict):
            continue
        x, y = int(c.get("x", 0)), int(c.get("y", 0))
        bw, bh = max(4, int(c.get("w", 0))), max(4, int(c.get("h", 0)))
        tid = c.get("trackId", c.get("id", "?"))
        hits = c.get("hits", 1)
        _draw_dashed_rect(dbg, (x, y), (x + bw, y + bh), (175, 175, 175), thickness=1, dash_len=5)
        cv2.putText(
            dbg,
            f"CAND#{tid} h={hits}",
            (max(2, x), max(12, y - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (195, 195, 195),
            1,
            cv2.LINE_AA,
        )

    # 2. 최신 프레임에서 사라진/가려진 보류 표적 (주황 점선 — 공격 금지 명시)
    for lt in meta.get("lostTargets") or ():
        if not isinstance(lt, dict):
            continue
        x, y = int(lt.get("x", 0)), int(lt.get("y", 0))
        bw, bh = max(4, int(lt.get("w", 0))), max(4, int(lt.get("h", 0)))
        tid = lt.get("trackId", lt.get("id", "?"))
        misses = lt.get("misses", 1)
        why = str(lt.get("holdReason") or "LOST")[:10]
        _draw_dashed_rect(dbg, (x, y), (x + bw, y + bh), (0, 145, 255), thickness=1, dash_len=6)
        cv2.putText(
            dbg,
            f"{why}#{tid} m={misses}",
            (max(2, x), max(12, y - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (30, 165, 255),
            1,
            cv2.LINE_AA,
        )

    # 3. 확정 표적 및 공격 허용 대상 (노랑/빨강 실선 + 허용 대상은 초록 이중 테두리)
    for b in meta.get("boxes") or ():
        if not isinstance(b, dict):
            continue
        x, y = int(b.get("x", 0)), int(b.get("y", 0))
        bw, bh = max(4, int(b.get("w", 0))), max(4, int(b.get("h", 0)))
        tid = b.get("trackId", b.get("id", "?"))
        kind = str(b.get("kind") or "motion")
        is_allowed = bool(b.get("attackAllowed")) or (allowed_id is not None and tid == allowed_id)
        if kind == "hp_bar":
            color = (48, 59, 255)
            tag = f"HP#{tid} b={b.get('barPixels')}"
        elif kind == "boss_hold":
            color = (230, 120, 50)
            tag = f"HOLD#{tid}"
        else:
            color = (10, 214, 255)
            tag = f"MOV#{tid} h={b.get('hits', 0)}"
        if b.get("frozen"):
            tag += " FRZ"
        cv2.rectangle(dbg, (x, y), (x + bw, y + bh), color, 1, cv2.LINE_AA)
        if is_allowed:
            cv2.rectangle(dbg, (max(0, x - 2), max(0, y - 2)), (min(w - 1, x + bw + 2), min(h - 1, y + bh + 2)), (88, 225, 48), 2, cv2.LINE_AA)
            tag = "ALLOW " + tag
        cv2.putText(
            dbg,
            tag,
            (max(2, x), max(12, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (88, 235, 68) if is_allowed else color,
            1,
            cv2.LINE_AA,
        )

    # 4. 실제 조준점
    aim = meta.get("aim")
    if isinstance(aim, (list, tuple)) and len(aim) >= 2:
        ax, ay = int(aim[0]), int(aim[1])
        cv2.drawMarker(dbg, (ax, ay), (88, 235, 68), cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA)
    elif isinstance(aim, dict) and "x" in aim and "y" in aim:
        ax, ay = int(aim["x"]), int(aim["y"])
        cv2.drawMarker(dbg, (ax, ay), (88, 235, 68), cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA)

    # 5. 상단 진단 상태 배너 (frame_id, 워커 iceHeld/releasePending, 배경 이동, 명령 일련번호)
    fid = meta.get("frame_id", 0)
    mode = meta.get("mode", "")
    w_state = meta.get("worker") or {}
    ice_str = "REL_WAIT" if meta.get("releasePending") else ("HELD" if w_state.get("iceHeld") else "FREE")
    bg_dx = meta.get("bg_dx", 0.0)
    bg_dy = meta.get("bg_dy", 0.0)
    cmd = meta.get("command") or {}
    cmd_txt = f"{cmd.get('action') or '-'}#{cmd.get('cmdSeq') or '-'}:{cmd.get('result') or '-'}"
    banner = f"F#{fid} {mode} ICE={ice_str}(ep={w_state.get('iceEpoch', 0)}) bg=({bg_dx:.1f},{bg_dy:.1f}) cmd={cmd_txt}"
    cv2.rectangle(dbg, (0, 0), (min(w, 640), 20), (14, 16, 20), -1)
    cv2.putText(dbg, banner, (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (235, 240, 245), 1, cv2.LINE_AA)
    return dbg


class CombatFlightRecorder:
    """전투 스레드 블로킹 없이 최근 프레임을 보관하고 트리거 발생 시 원본+디버그 쌍과 JSONL을 저장합니다."""

    def __init__(
        self,
        output_dir: Optional[Path] = None,
        *,
        buffer_size: int = 40,
        post_frames: int = 10,
        max_incidents: int = 24,
        jpeg_quality: int = 86,
        min_trigger_gap_sec: float = 1.5,
        enabled: bool = True,
    ) -> None:
        self.output_dir = Path(output_dir) if output_dir is not None else (BASE_DIR / "flight_recorder")
        self.buffer_size = max(8, int(buffer_size))
        self.post_frames = max(0, min(self.buffer_size // 2, int(post_frames)))
        self.max_incidents = max(4, int(max_incidents))
        self.jpeg_quality = max(55, min(96, int(jpeg_quality)))
        self.min_trigger_gap_sec = max(0.0, float(min_trigger_gap_sec))
        self.enabled = bool(enabled)

        self._lock = threading.Lock()
        self._frame_seq = 0
        self._incident_seq = 0
        self._ring: Deque[FrameRecord] = deque(maxlen=self.buffer_size)
        self._active_capture: Optional[Dict[str, Any]] = None
        self._last_trigger_ts: Dict[str, float] = {}

        self._queue: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue(maxsize=16)
        self._closed = False
        self._worker = threading.Thread(target=self._writer_loop, name="CombatFlightRecorderWriter", daemon=True)
        self._worker.start()

    def next_frame_id(self) -> int:
        with self._lock:
            self._frame_seq += 1
            return self._frame_seq

    def record_frame(
        self,
        raw_bgr: Optional[np.ndarray],
        meta: Optional[Dict[str, Any]] = None,
        *,
        frame_id: Optional[int] = None,
        frame_ts: Optional[float] = None,
        raw_jpeg_bytes: Optional[bytes] = None,
    ) -> int:
        """현재 원본 프레임과 관측/추적/명령 메타데이터를 링 버퍼에 비블로킹 등록합니다."""
        ts = time.time() if frame_ts is None else float(frame_ts)
        fid = int(frame_id) if frame_id is not None else self.next_frame_id()
        if not self.enabled:
            return fid

        jpeg_bytes = raw_jpeg_bytes
        shape = (0, 0)
        if raw_bgr is not None and getattr(raw_bgr, "ndim", 0) == 3:
            shape = (int(raw_bgr.shape[0]), int(raw_bgr.shape[1]))
            if jpeg_bytes is None:
                ok, enc = cv2.imencode(".jpg", raw_bgr, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
                if ok:
                    jpeg_bytes = enc.tobytes()

        payload_meta = dict(meta or {})
        payload_meta["frame_id"] = fid
        payload_meta["frame_ts"] = round(ts, 4)
        rec = FrameRecord(frame_id=fid, frame_ts=ts, raw_jpeg=jpeg_bytes, raw_shape=shape, meta=payload_meta)

        flush_job: Optional[Dict[str, Any]] = None
        with self._lock:
            if fid > self._frame_seq:
                self._frame_seq = fid
            self._ring.append(rec)
            if self._active_capture is not None:
                self._active_capture["frames"].append(rec)
                self._active_capture["remaining"] -= 1
                if self._active_capture["remaining"] <= 0:
                    flush_job = self._active_capture
                    self._active_capture = None

        if flush_job is not None:
            self._enqueue_job(flush_job)
        return fid

    def attach_command(
        self,
        frame_id: int,
        *,
        action: Optional[str],
        cmd_seq: Optional[int] = None,
        target_id: Optional[int] = None,
        issued_ts: Optional[float] = None,
        reply_ts: Optional[float] = None,
        result: Optional[str] = None,
        worker_state: Optional[Dict[str, Any]] = None,
    ) -> None:
        """동일 frame_id 레코드에 발행된 입력 명령·워커 응답·실제 iceHeld 상태를 사후 연결합니다."""
        if not self.enabled:
            return
        with self._lock:
            for rec in reversed(self._ring):
                if rec.frame_id == int(frame_id):
                    rec.meta["command"] = {
                        "action": action,
                        "cmdSeq": cmd_seq,
                        "targetId": target_id,
                        "issuedTs": round(float(issued_ts), 4) if issued_ts is not None else None,
                        "replyTs": round(float(reply_ts), 4) if reply_ts is not None else None,
                        "rttMs": (
                            round((float(reply_ts) - float(issued_ts)) * 1000.0, 1)
                            if (issued_ts is not None and reply_ts is not None)
                            else None
                        ),
                        "result": result,
                    }
                    if isinstance(worker_state, dict):
                        rec.meta["worker"] = {
                            k: worker_state.get(k)
                            for k in ("workerPid", "pid", "iceHeld", "channelHeld", "moveHeld", "iceEpoch", "releaseSeq", "lastIceKeepAgeMs")
                            if k in worker_state
                        }
                    break

    def trigger(
        self,
        reason: str,
        *,
        now: Optional[float] = None,
        extra: Optional[Dict[str, Any]] = None,
        immediate: bool = False,
    ) -> Optional[str]:
        """사건 트리거를 발동해 앞뒤 프레임을 백그라운드 저장 큐에 예약합니다."""
        if not self.enabled:
            return None
        cur_ts = time.time() if now is None else float(now)
        tag = str(reason or "manual").strip() or "manual"
        flush_job: Optional[Dict[str, Any]] = None
        incident_id: Optional[str] = None

        with self._lock:
            last_ts = self._last_trigger_ts.get(tag, -1e9)
            if not immediate and (cur_ts - last_ts) < self.min_trigger_gap_sec:
                if self._active_capture is not None:
                    self._active_capture["triggers"].append({"reason": tag, "ts": round(cur_ts, 4), "extra": dict(extra or {})})
                    self._active_capture["remaining"] = max(self._active_capture["remaining"], self.post_frames)
                    return str(self._active_capture["incident_id"])
                return None
            self._last_trigger_ts[tag] = cur_ts

            if self._active_capture is not None and not immediate:
                self._active_capture["triggers"].append({"reason": tag, "ts": round(cur_ts, 4), "extra": dict(extra or {})})
                self._active_capture["remaining"] = max(self._active_capture["remaining"], self.post_frames)
                return str(self._active_capture["incident_id"])

            self._incident_seq += 1
            stamp = datetime.fromtimestamp(cur_ts).strftime("%Y%m%d_%H%M%S_%f")[:-3]
            safe_tag = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in tag)[:28]
            incident_id = f"{stamp}_{self._incident_seq:03d}_{safe_tag}"
            pre_frames = list(self._ring)
            job = {
                "incident_id": incident_id,
                "created_ts": cur_ts,
                "triggers": [{"reason": tag, "ts": round(cur_ts, 4), "extra": dict(extra or {})}],
                "frames": pre_frames,
                "remaining": 0 if immediate else self.post_frames,
            }
            if job["remaining"] <= 0:
                flush_job = job
            else:
                self._active_capture = job

        if flush_job is not None:
            self._enqueue_job(flush_job)
        return incident_id

    def flush(self, timeout: float = 3.0) -> None:
        """대기 중인 캡처 묶음을 즉시 큐로 넘기고 디스크 기록 완료를 대기합니다 (테스트·종료용)."""
        pending: Optional[Dict[str, Any]] = None
        with self._lock:
            if self._active_capture is not None:
                pending = self._active_capture
                self._active_capture = None
        if pending is not None:
            self._enqueue_job(pending)
        deadline = time.monotonic() + max(0.1, float(timeout))
        while time.monotonic() < deadline:
            if self._queue.unfinished_tasks == 0:
                break
            time.sleep(0.02)

    def close(self, timeout: float = 3.0) -> None:
        if self._closed:
            return
        self.flush(timeout=timeout)
        self._closed = True
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._worker.join(timeout=max(0.2, float(timeout)))

    def _enqueue_job(self, job: Dict[str, Any]) -> None:
        if self._closed:
            return
        try:
            self._queue.put_nowait(job)
        except queue.Full:
            # 큐가 가득 찼을 때도 전투 루프를 절대 블로킹하지 않음 (가장 오래된 미처리 1건 버리고 최신 보존)
            try:
                dropped = self._queue.get_nowait()
                self._queue.task_done()
                if dropped is None:
                    return
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(job)
            except queue.Full:
                pass

    def _writer_loop(self) -> None:
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                self._write_incident(job)
            except Exception:
                pass
            finally:
                self._queue.task_done()

    def _write_incident(self, job: Dict[str, Any]) -> None:
        frames: Sequence[FrameRecord] = job.get("frames") or ()
        if not frames:
            return
        inc_dir = self.output_dir / str(job["incident_id"])
        inc_dir.mkdir(parents=True, exist_ok=True)
        jsonl_lines: List[str] = []
        seen_ids: set[int] = set()

        for rec in frames:
            if rec.frame_id in seen_ids:
                continue
            seen_ids.add(rec.frame_id)
            raw_name = f"{rec.frame_id:06d}_raw.jpg"
            dbg_name = f"{rec.frame_id:06d}_dbg.jpg"
            if rec.raw_jpeg:
                (inc_dir / raw_name).write_bytes(rec.raw_jpeg)
                arr = np.frombuffer(rec.raw_jpeg, dtype=np.uint8)
                decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if decoded is not None:
                    dbg_img = render_debug_pair_frame_bgr(decoded, rec.meta)
                    ok, enc_dbg = cv2.imencode(".jpg", dbg_img, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
                    if ok:
                        (inc_dir / dbg_name).write_bytes(enc_dbg.tobytes())
            row = dict(rec.meta)
            row["rawFile"] = raw_name if rec.raw_jpeg else None
            row["debugFile"] = dbg_name if rec.raw_jpeg else None
            row["triggers"] = job.get("triggers")
            jsonl_lines.append(json.dumps(row, ensure_ascii=False, default=str))

        (inc_dir / "frames.jsonl").write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")
        self._prune_old_incidents()

    def _prune_old_incidents(self) -> None:
        if not self.output_dir.is_dir():
            return
        dirs = sorted(
            [p for p in self.output_dir.iterdir() if p.is_dir()],
            key=lambda p: p.name,
        )
        excess = len(dirs) - self.max_incidents
        for old_dir in dirs[:max(0, excess)]:
            shutil.rmtree(old_dir, ignore_errors=True)
