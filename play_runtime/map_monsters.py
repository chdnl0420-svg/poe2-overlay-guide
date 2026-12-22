"""Instance-local hover suggestions. Always verify the cursor again before attacking."""
import base64
from concurrent.futures import ThreadPoolExecutor
import re
import subprocess
import threading
import unicodedata

import cv2
import numpy as np


def _reader():
    from .poe2_quest_goal_matcher import PersistentWinRtOcr

    # The stock recognize_bgr writes a temporary PNG. Keep its process lifecycle
    # but use a memory stream and base64 lines in both directions.
    class MemoryReader(PersistentWinRtOcr):
        def recognize_bgr(self, image, upscale):
            if self._closed:
                return []
            if self._proc is None or self._proc.poll() is not None:
                command = base64.b64encode(_OCR.encode("utf-16le")).decode()
                self._proc = subprocess.Popen(
                    ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", command],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW)
                if self._closed:
                    self.close()
                    return []
            proc = self._proc
            large = cv2.resize(image, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
            ok, data = cv2.imencode(".png", large)
            if not ok:
                return []
            proc.stdin.write(base64.b64encode(data) + b"\n")
            proc.stdin.flush()
            return [{"text": base64.b64decode(proc.stdout.readline()).decode()}]

    return MemoryReader("ko")


_OCR = """
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Storage.Streams.InMemoryRandomAccessStream,Windows.Storage.Streams,ContentType=WindowsRuntime] | Out-Null
[Windows.Storage.Streams.DataWriter,Windows.Storage.Streams,ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime] | Out-Null
[Windows.Globalization.Language,Windows.Globalization,ContentType=WindowsRuntime] | Out-Null
$method = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
  $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and
  $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1
function Await($op,$type) {
  $method.MakeGenericMethod($type).Invoke($null,@($op)).GetAwaiter().GetResult()
}
$engine=[Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new('ko'))
while ($line=[Console]::ReadLine()) {
  $stream=[Windows.Storage.Streams.InMemoryRandomAccessStream]::new()
  $writer=[Windows.Storage.Streams.DataWriter]::new($stream)
  $bitmap=$null
  try {
    $writer.WriteBytes([Convert]::FromBase64String($line))
    $null=Await ($writer.StoreAsync()) ([uint32])
    $stream.Seek(0)
    $decoder=Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bitmap=Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $result=Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
    [Console]::WriteLine([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($result.Text)))
  } catch { [Console]::WriteLine('') }
  finally {
    if ($bitmap) { $bitmap.Dispose() }
    $writer.Dispose()
    $stream.Dispose()
  }
}
"""


def _header(frame, bar):
    if bar is not None and not (
            isinstance(bar, (tuple, list)) and len(bar) >= 2
            and bar[0] == "rare" and bar[1] > 0):
        return None
    b, g, r = cv2.split(frame[28:43, 300:660].astype(np.int16))
    red = (r > 65) & (r > g * 1.5) & (r > b * 1.4)
    if red[:, :78].sum(1).max() > 16 or red[:, 282:].sum(1).max() > 16:
        return None
    if red[:, 86:274].sum(1).max() < 12:
        return None
    title = frame[28:41, 399:561].copy()
    title[red[:13, 99:261]] = 0
    ink = title.max(2) >= 135
    ink[ink.sum(1) > 100] = False
    if not 12 <= ink.sum() <= 740 or ink.any(1).sum() < 4:
        return None
    if np.count_nonzero(np.diff(ink, axis=1)) < 16:
        return None
    return title, cv2.cvtColor(ink.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)


class MapMonsters:
    def __init__(self, reader_factory=_reader):
        self._factory = reader_factory
        self._reader = self._pending = self._scope = None
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._lock = threading.Lock()
        self._generation = self._index = 0
        self._next = float("-inf")
        self._track = -5000
        self._samples = {}
        self._closed = False

    @property
    def count(self):
        with self._lock:
            return len(self._samples)

    def scope(self, zone, instance_key, changed=False):
        key = (zone, instance_key)
        if any(v is None or str(v).strip().lower() in ("", "unknown", "?", "미상") for v in key):
            key = None
        with self._lock:
            if changed or key is None or key != self._scope:
                self._generation += 1
                self._scope = key
                self._samples.clear()
                self._index = 0
                self._next = float("-inf")

    def offer(self, frame, aim, bar, now):
        """Caller must have independently confirmed a fresh red cursor at aim."""
        with self._lock:
            if (self._closed or not self._scope or len(self._samples) >= 16
                    or (self._pending and not self._pending.done())):
                return False
            if frame is None or frame.shape != (576, 960, 3) or aim is None:
                return False
            x, y = map(int, aim)
            if not (24 <= x <= 936 and 90 <= y <= 460):
                return False
            header = _header(frame, bar)
            if header is None:
                return False
            # Discard the outer contour and mask saturated red hover strokes.
            crop = frame[y-28:y+28, x-24:x+24]
            body = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            b, g, r = cv2.split(crop)
            outline = ((r > 140) & (r > 1.7*g) & (r > 1.7*b)).astype(np.uint8)
            body = cv2.inpaint(body, outline, 2, cv2.INPAINT_TELEA)[5:-5, 5:-5].copy()
            if body.std() < 9 or cv2.Laplacian(body, cv2.CV_32F).std() < 8:
                return False
            self._pending = self._pool.submit(self._learn, self._generation, header, body)
            return True

    def _learn(self, generation, header, body):
        try:
            if self._reader is None:
                reader = self._factory()
                with self._lock:
                    if self._closed:
                        reader.close()
                        return
                    self._reader = reader
            for image, scale in ((header[0], 4), (header[1], 5), (255-header[1], 6)):
                with self._lock:
                    if generation != self._generation:
                        return
                lines = self._reader.recognize_bgr(image, upscale=scale)
                raw = "".join(line["text"] for line in lines)
                name = re.sub(r"\s+", "", unicodedata.normalize("NFC", raw))
                if re.fullmatch("[가-힣]{2,20}", name) and name not in ("미상", "알수없음"):
                    with self._lock:
                        if generation == self._generation:
                            self._samples.setdefault(name, body)
                    return
        except Exception:
            # OCR failure is a missed sample. Never log title data.
            return

    def candidates(self, frame, now, forbidden):
        with self._lock:
            if not self._samples or now < self._next or frame is None or frame.shape != (576, 960, 3):
                return []
            generation = self._generation
            body = tuple(self._samples.values())[self._index % len(self._samples)]
            self._index += 1
            self._next = now + .12
        field = cv2.cvtColor(frame[62:488], cv2.COLOR_BGR2GRAY)
        scores = cv2.matchTemplate(field, body, cv2.TM_CCOEFF_NORMED)
        blocked = np.zeros(field.shape, np.uint8)
        if forbidden is not None:
            blocked[:] = forbidden[62:488] != 0
        cv2.ellipse(blocked, (480, 226), (46, 58), 0, 0, 360, 1, -1)
        blocked[330:, :180] = blocked[330:, -180:] = 1
        blocked[:140, -190:] = 1
        blocked = cv2.dilate(blocked, np.ones((56, 48), np.uint8))
        scores[blocked[23:-22, 19:-18] != 0] = -1
        points = []
        for _ in range(3):
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if score < .84:
                break
            points.append((x + 19, y + 85))
            scores[max(0,y-48):y+49, max(0,x-40):x+41] = -1
        with self._lock:
            if generation != self._generation:
                return []
            boxes = []
            for x, y in points:
                boxes.append(dict(kind="motion", x=x-24, y=y-28, w=48, h=56,
                                  aimX=x, aimY=y, trackId=self._track, hits=2,
                                  confirmed=True, misses=0, attackAllowed=True,
                                  state="ALIVE_CONFIRMED", marked=False, frozen=False,
                                  mapTemplate=True))
                self._track -= 1
            return boxes

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._generation += 1
            self._samples.clear()
            reader = self._reader
        self._pool.shutdown(wait=False, cancel_futures=True)
        if reader is not None:
            reader.close()
