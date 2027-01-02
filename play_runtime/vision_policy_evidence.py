import ctypes
from ctypes import wintypes
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import zipfile

import cv2
import numpy as np


def open_shared(path):
    if os.name != "nt":
        return Path(path).open("rb")
    import msvcrt
    win = ctypes.WinDLL("kernel32", use_last_error=True)
    win.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    win.CreateFileW.restype = wintypes.HANDLE
    handle = win.CreateFileW(str(path), 0x80000000, 7, None, 3, 0, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except OSError:
        win.CloseHandle.argtypes = (wintypes.HANDLE,)
        win.CloseHandle(handle)
        raise
    return os.fdopen(fd, "rb")


def private_observation(frame):
    from .demo_recording import mask_chat_only_bgr
    return mask_chat_only_bgr(frame, copy=True, fail_closed=True)[0]


def _atomic_npz(target, arrays):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
        name = Path(out.name)
    try:
        with name.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(name, target)
    finally:
        name.unlink(missing_ok=True)


def _jpeg_bytes(frame):
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("invalid audit observation")
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise ValueError("failed to encode audit observation")
    return encoded


def _audit_identity(sample_id, session_id, transition_id, before_sha256, after_sha256, vec64):
    if not isinstance(session_id, str) or not session_id:
        raise ValueError("invalid audit session")
    if not all(isinstance(value, bytes) and len(value) == 32 for value in (before_sha256, after_sha256)):
        raise ValueError("invalid audit image fingerprint")
    vec = np.asarray(vec64, dtype="<f4")
    if vec.shape != (64,) or not np.isfinite(vec).all():
        raise ValueError("invalid reward vector")
    return dict(schema="v11520-policy-input-2", sample_id=sample_id, session_id=session_id,
                transition_id=transition_id, before_sha256=before_sha256.hex(),
                after_sha256=after_sha256.hex(), vec64_sha256=hashlib.sha256(vec.tobytes()).hexdigest())


def _check_policy_vectors(state, action):
    from .vision_score_scene import STATE_DIM, ACTION_DIM
    for value, size in ((state, STATE_DIM), (action, ACTION_DIM)):
        if value.shape != (size,) or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError("incompatible recorded policy input")


def _input_checksum(manifest_text, state, action):
    digest = hashlib.sha256(manifest_text.encode("utf-8"))
    digest.update(state.tobytes())
    digest.update(action.tobytes())
    return digest.hexdigest()


class TravelMemory:
    def __init__(self,folder,model,journal):
        self.path=Path(folder)/"field_experience.npz"
        self.model=model
        self.samples={}
        self.confirmed={}
        self.motion={}
        if not self.path.is_file():
            return
        try:
            with open_shared(self.path) as stream:
                raw=stream.read((4<<20)+1)
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                if sum(p.file_size for p in archive.infolist())>4<<20:
                    return
            with np.load(io.BytesIO(raw),allow_pickle=False) as data:
                if str(data["model"])!=model:
                    return
                ids,x,a=data["identities"],data["states"],data["actions"]
                if (ids.ndim!=1 or not 0<len(ids)<=512 or x.shape!=(len(ids),1440)
                        or a.shape!=(len(ids),256) or len(set(ids))!=len(ids)):
                    return
                pairs={str(i):(s,b) for i,s,b in zip(ids,x,a)}
            self._verify(journal,pairs)
        except (OSError,EOFError,KeyError,TypeError,ValueError,zipfile.BadZipFile):
            self.samples.clear()
            self.confirmed.clear()
            self.motion.clear()

    def _id(self,row,x,a):
        data={k:v for k,v in row.items() if k not in ("travel_sample","journal_row_id")}
        return _input_checksum(self.model+json.dumps(data,sort_keys=True,allow_nan=False),x,a)

    def _verify(self,journal,pairs):
        pending={}
        invalid=set()
        for row in journal.newest_first(journal.history_version()):
            key=row.get("session"),row.get("captured")
            event=row.get("event")
            if event in ("correction","unverified") or (event=="result" and key in pending):
                invalid.add(key)
            if (key in invalid or row.get("screen")!="field" or row.get("ack") is not True
                    or row.get("reason") or row.get("source")!="score_policy"
                    or row.get("selection_mode")!="observed_choices"):
                continue
            if event=="result" and row.get("travel_sample") in pairs:
                pending[key]=row
            if event!="decision" or key not in pending:
                continue
            result=pending.pop(key)
            ident=result["travel_sample"]
            x,a=pairs[ident]
            _check_policy_vectors(x,a)
            if (any(row.get(k)!=result.get(k) for k in ("instance","action","duration","point","visual"))
                    or ident!=self._id(result,x,a) or result.get("deaths_delta")!=0):
                continue
            estimate=result.get("travel_estimate")
            if estimate!=row.get("travel_estimate") or not isinstance(estimate,(type(None),dict)):
                continue
            reward=result["scores"]["reward_net"]
            self.samples[ident]=x,a
            self.confirmed[ident]=result["instance"],reward
            displacement=result.get("map_displacement")
            if (not result.get("delayed_observation") and isinstance(displacement,list) and len(displacement)==2
                    and all(type(v) is int and -219<=v<=219 for v in displacement)):
                origin=(estimate or {}).get("origin")
                self.motion[ident]=result["action"],result["duration"],displacement,result["travel_result"],origin,key
        self.samples=dict(reversed(self.samples.items()))

    def append(self,row,x,a):
        _check_policy_vectors(x,a)
        ident=self._id(row,x,a)
        row["travel_sample"]=ident
        self.samples[ident]=x.copy(),a.copy()
        if len(self.samples)>512:
            self.samples.pop(next(iter(self.samples)))

    def recall(self,zone):
        return [(x,a,"",self.confirmed[i][1],False) for i,(x,a) in self.samples.items()
                if i in self.confirmed and self.confirmed[i][0]==zone]

    def restore_motion(self,zone,model):
        from .vision_score_scene import Option
        model.begin(zone)
        for i in self.samples:
            if i in self.motion and self.confirmed[i][0]==zone:
                action,t,delta,outcome,origin,receipt=self.motion[i]
                model.record(zone,Option("play",tuple(action.split("+")),duration=t),
                             delta,outcome,self.confirmed[i][1],origin=origin,receipt=receipt)

    def save(self):
        if self.samples:
            states,actions=zip(*self.samples.values())
            _atomic_npz(self.path,dict(model=self.model,identities=list(self.samples),
                                      states=np.stack(states),actions=np.stack(actions)))


def store_policy_input(root, sample, state, action, *, before_frame, after_frame, previous_frame, vec64, session_id):
    sample = Path(sample)
    sample_id = sample.name
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", sample_id):
        raise ValueError("invalid sample identifier")
    state, action = np.asarray(state), np.asarray(action)
    _check_policy_vectors(state, action)
    with open_shared(sample / "sample.json") as audit:
        record = json.load(audit)
    if not isinstance(record, dict) or record.get("sample_id") != sample_id or record.get("session_id") != session_id:
        raise ValueError("audit sample identity mismatch")
    transition_id = hashlib.sha1(f"online_audit:{sample_id}".encode("utf-8")).hexdigest()[:16]
    digests = []
    for file_name, frame in (("before.jpg", before_frame), ("after.jpg", after_frame)):
        with open_shared(sample / file_name) as image:
            saved = hashlib.sha256(image.read()).digest()
        if saved != hashlib.sha256(_jpeg_bytes(frame)).digest():
            raise ValueError("audit image does not match policy observation")
        digests.append(saved)
    identity = _audit_identity(sample_id, session_id, transition_id, *digests, vec64)
    meta = record.get("action_meta", {})
    if meta.get("selection_mode") == "observed_choices":
        identity.update(schema="v11521-observed-input-1", selection_mode="observed_choices")
        kind, _, label = str(meta.get("action", "")).partition("/")
        if kind in ("click", "transfer", "hover"):
            point = meta.get("point")
            if (not label or not isinstance(point, list) or len(point) != 2
                    or meta.get("observed_target") != [label, *point]):
                raise ValueError("missing or differing observed target")
            identity.update(gesture=kind, observed_target=[label, *point])
    if not np.array_equal(np.asarray(record.get("vec_64"), dtype="<f4"), np.asarray(vec64, dtype="<f4")):
        raise ValueError("audit reward vector mismatch")
    previous = []
    if previous_frame is not None:
        if previous_frame.shape != before_frame.shape:
            raise ValueError("incompatible predecessor observation")
        encoded = _jpeg_bytes(previous_frame)
        decoded = private_observation(cv2.imdecode(encoded, cv2.IMREAD_COLOR))
        previous = [hashlib.sha256(np.ascontiguousarray(previous_frame)).hexdigest(),
                    hashlib.sha256(encoded).hexdigest(), hashlib.sha256(np.ascontiguousarray(decoded)).hexdigest()]
    manifest = json.dumps(dict(identity, previous_fingerprints=previous), sort_keys=True)
    _atomic_npz(Path(root) / "audit_policy_inputs" / (sample_id + ".npz"),
                dict(state=state, action=action, manifest=manifest, checksum=_input_checksum(manifest, state, action)))


def load_policy_input(root, sample_id, *, before_sha256, after_sha256, vec64, session_id, transition_id,
                      observed_action=None, source_mode=None):
    if not isinstance(sample_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", sample_id):
        return None
    path = Path(root) / "audit_policy_inputs" / (sample_id + ".npz")
    if not path.is_file():
        return None
    try:
        with open_shared(path) as source, np.load(source, allow_pickle=False) as data:
            if set(data.files) == {"state", "action"}:
                return None
            state, action = data["state"], data["action"]
            manifest, checksum = data["manifest"].item(), data["checksum"].item()
    except (TypeError, KeyError, EOFError, zipfile.BadZipFile) as exc:
        raise ValueError("damaged policy input sidecar") from exc
    _check_policy_vectors(state, action)
    if not isinstance(manifest, str) or _input_checksum(manifest, state, action) != checksum:
        raise ValueError("policy input checksum mismatch")
    binding = json.loads(manifest)
    if not isinstance(binding, dict):
        raise ValueError("invalid policy input identity")
    previous = binding.pop("previous_fingerprints", None)
    if (not isinstance(previous, list) or len(previous) not in (0, 3)
            or not all(isinstance(item, str) and re.fullmatch(r"[a-f0-9]{64}", item) for item in previous)):
        raise ValueError("invalid policy predecessor fingerprints")
    expected = _audit_identity(sample_id, session_id, transition_id, before_sha256, after_sha256, vec64)
    guided = binding.get("schema") == "v11521-observed-input-1"
    if source_mode is not None and source_mode != ("observed_choices" if guided else "legacy"):
        raise ValueError("capture and policy input modes differ")
    if guided:
        expected.update(schema="v11521-observed-input-1", selection_mode="observed_choices")
    if observed_action is not None and observed_action.kind in ("click", "transfer", "hover"):
        if source_mode == "legacy" and observed_action.label:
            from .vision_score_scene import _KEYS, _TARGETS, _TYPES
            offset = len(_TYPES) + len(_KEYS)
            targets = np.asarray(vec64)[offset:offset + len(_TARGETS)]
            if (vec64[_TYPES.index(observed_action.kind)] != 1
                    or targets[_TARGETS.index(observed_action.label)] != 1 or np.count_nonzero(targets) != 1):
                raise ValueError("unverified legacy target identity")
        elif observed_action.label or guided:
            if not observed_action.label or len(observed_action.point) != 2:
                raise ValueError("missing observed target")
            expected.update(gesture=observed_action.kind,
                            observed_target=[observed_action.label, *observed_action.point])
    if binding != expected:
        raise ValueError("policy input belongs to a different audit transition")
    return state, action, tuple(bytes.fromhex(item) for item in previous)


def export_inference_weights(source, destination):
    with open_shared(source) as stream, np.load(stream,allow_pickle=False) as data:
        arrays = {f"arr_{i}":data[f"arr_{i}"] for i in range(4)}
        arrays["updates"] = int(data.get("updates",0))
        arrays["pretrained"] = bool(data.get("pretrained",False) or arrays["updates"] > 0)
    if not all(np.isfinite(arrays[f"arr_{i}"]).all() for i in range(4)):
        raise ValueError("invalid export weights")
    _atomic_npz(destination, arrays)
