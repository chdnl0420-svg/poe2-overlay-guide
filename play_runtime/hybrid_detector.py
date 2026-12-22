"""Optional asynchronous CUDA hints for OpenCV detections."""
import json
import os
from pathlib import Path
import struct
import subprocess
from threading import Condition, Thread
from time import monotonic


def _near(p, others):
    x, y = p
    return any((x-u)**2 + (y-v)**2 <= 36**2 for u, v in others)


def _world(x, y):
    return (44 <= x < 960 and 62 <= y < 461
            and not (y <= 81 and (x < 116 or 268 <= x <= 692))
            and not (x >= 805 and y < 173)
            and not (y >= 409 and (x < 212 or x >= 787))
            and (x-480)**2 + (y-288)**2 > 72**2)


class HybridDetector:
    def __init__(self):
        self._cv = Condition()
        self._closed = False
        self._proc = None
        self._epoch = 0
        self._stats = dict(aiSubmitted=0, aiDropped=0, aiStale=0, aiFrames=0,
                           aiErrors=0, aiMatches=0, aiProbes=0, aiRejected=0,
                           aiAccepted=0, aiMs=0., aiDevice="", aiModel="", learningErrors=0)
        self.reset()
        self._thread = Thread(target=self._run, daemon=True, name="hybrid-detector")
        self._thread.start()

    def reset(self):
        with self._cv:
            self._epoch += 1
            self._pending = self._zone = None
            self._stamp = float("-inf")
            self._points = self._repeat = ()
            self._offered = set()
            self._labels = {}
            self._blocked = []

    def submit(self, frame, points, zone):
        with self._cv:
            if self._closed:
                return
            if zone != self._zone:
                self.reset()
                self._zone = zone
            if frame.shape != (576, 960, 3) or frame.dtype != "uint8":
                self._stats["aiErrors"] += 1
                return
            self._stats["aiSubmitted"] += 1
            self._stats["aiDropped"] += int(self._pending is not None)
            self._pending = (self._epoch, monotonic(), frame.copy(),
                             dict(zone=zone, epoch=self._epoch,
                                  points=[(int(x), int(y)) for x, y in points]))
            self._cv.notify()

    def _publish(self, epoch, stamp, reply):
        with self._cv:
            self._stats["learningErrors"] += int(reply.get("learningErrors", 0))
            if epoch != self._epoch:
                return
            if monotonic()-stamp > .3:
                self._stats["aiStale"] += 1
                return
            points = [(int(x), int(y)) for x, y in reply["points"][:5]
                      if _world(int(x), int(y))]
            self._stats.update(aiMs=float(reply["ms"]), aiDevice=str(reply["device"]),
                               aiModel=str(reply["model"]))
            self._stats["aiFrames"] += 1
            self._repeat = [p for p in points if stamp-self._stamp <= .3
                            and _near(p, self._points)]
            self._points, self._stamp = points, stamp
            self._offered.clear()
            self._labels = {}

    def fuse(self, boxes, forbidden):
        result = [dict(b) for b in boxes]
        with self._cv:
            now = monotonic()
            if now-self._stamp > .3:
                return result, []
            valid = [p for p in self._points if not forbidden[p[1], p[0]]]
            aims = [(b["aimX"], b["aimY"]) for b in result]
            for b, aim in zip(result, aims):
                if _near(aim, valid):
                    b["aiMatch"] = True
                    self._stats["aiMatches"] += 1
            self._blocked = [(p, t) for p, t in self._blocked if t > now]
            blocked = [p for p, _ in self._blocked]
            probes = [p for p in self._repeat if p in valid and not _near(p, aims)
                      and not _near(p, blocked)][:1]
            self._stats["aiProbes"] += len(probes)
            self._offered.update(probes)
            return result, probes

    def feedback(self, point, accepted):
        p = tuple(map(int, point))
        with self._cv:
            now = monotonic()
            if p not in self._offered or now-self._stamp > .3:
                return
            self._offered.remove(p)
            if self._labels is not None:
                self._labels[p] = bool(accepted)
            self._stats["aiAccepted" if accepted else "aiRejected"] += 1
            if not accepted:
                self._blocked = self._blocked[-31:] + [(p, now+3)]

    def stats(self):
        with self._cv:
            return self._stats.copy()

    def _take(self, deadline):
        with self._cv:
            while not self._closed:
                delay = deadline-monotonic()
                if self._pending is None or delay > 0:
                    self._cv.wait(None if self._pending is None else delay)
                    continue
                job, self._pending = self._pending, None
                if monotonic()-job[1] > .3:
                    self._stats["aiStale"] += 1
                    continue
                # Only the immediately preceding wire request owns these labels.
                job[-1]["feedback"] = [[x, y, v] for (x, y), v in
                                       (self._labels or {}).items()]
                self._labels = None
                return job

    def _start(self):
        repo = Path(__file__).resolve().parents[1]
        python = Path(os.environ["LOCALAPPDATA"])/"Poe2Guide"/"detector-lab"/".venv"/"Scripts"/"python.exe"
        proc = subprocess.Popen([str(python), "tools/hybrid_worker.py"], cwd=repo,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        with self._cv:
            self._proc = proc
            if self._closed:
                proc.kill()
        return proc

    def _run(self):
        deadline = 0
        while (job := self._take(deadline)) is not None:
            epoch, stamp, frame, meta = job
            deadline = monotonic()+.2
            try:
                proc = self._proc or self._start()
                header = json.dumps(meta).encode()
                proc.stdin.write(struct.pack("<I", len(header))+header)
                proc.stdin.write(memoryview(frame).cast("B"))
                proc.stdin.flush()
                reply = json.loads(proc.stdout.readline(8192))
                if "error" in reply:
                    with self._cv:
                        self._stats["learningErrors"] += int(reply.get("learningErrors", 0))
                        self._stats["aiErrors"] += 1
                    continue
                self._publish(epoch, stamp, reply)
            except Exception:
                with self._cv:
                    self._stats["aiErrors"] += 1
                self._stop()
                deadline = monotonic()+5
        self._stop()

    def _stop(self):
        with self._cv:
            proc, self._proc = self._proc, None
        if proc:
            proc.kill()
            proc.wait()
            proc.stdin.close()
            proc.stdout.close()

    def close(self):
        with self._cv:
            self._closed = True
            self.reset()
            self._cv.notify_all()
            if self._proc:
                self._proc.kill()
        self._thread.join(timeout=1)
