from collections import Counter, deque
from contextlib import nullcontext
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
import tempfile
import threading
from typing import NamedTuple
import zipfile

import numpy as np

from .vision_policy_evidence import open_shared


def _matrix(value, width):
    x = np.asarray(value, dtype=np.float32)
    if x.ndim != 2 or not len(x) or x.shape[1] != width or not np.isfinite(x).all():
        raise ValueError("invalid policy input")
    return x


_HIDEOUT_INTERFACE_SIGNALS = frozenset((
    "stale_portal", "atlas_checked", "bag_unmarked", "supplied",
    "supply_check_device", "supply_seek_vendor", "supply_empty_tier",
    "supply_empty_t1", "workbench_modal",
))
_STALE_HIDEOUT_SIGNALS = _HIDEOUT_INTERFACE_SIGNALS - {"bag_unmarked"}


class InterfaceValue:
    screens = ("stash","atlas","waypoint","vendor","vendor_dialog","hideout","atlas_tree","town")

    def __init__(self,path):
        self.pending = {}
        self.values = {}
        if path is None:
            return
        tokens = tuple(f'"{screen}"'.encode() for screen in (*self.screens,"field"))
        for file in (path.with_suffix(".previous.jsonl"),path):
            if not file.is_file():
                continue
            with file.open("rb") as rows:
                for line in rows:
                    if not any(token in line for token in tokens):
                        continue
                    try:
                        self.observe(json.loads(line))
                    except (KeyError,TypeError,ValueError,AttributeError):
                        continue

    @staticmethod
    def _state_key(screen, signals, labels):
        label_set = frozenset(labels)
        if screen == "field":
            if "map_cleared" in signals:
                return screen, frozenset(("map_cleared",)), label_set
            if "map_overtime" in signals:
                return screen, frozenset(("map_overtime",)), label_set
            portal_labels = label_set & frozenset(("button", "ring", "loot"))
            return screen, frozenset(), portal_labels or label_set
        if screen == "hideout":
            allowed = _STALE_HIDEOUT_SIGNALS if "stale_portal" in signals else _HIDEOUT_INTERFACE_SIGNALS
            return screen, frozenset(signals) & allowed, label_set
        return screen, frozenset(signals), label_set

    @staticmethod
    def _is_pure_move_action(action_name):
        parts = [p for p in str(action_name or "").split("+") if p]
        return bool(parts) and all(p in ("move_up", "move_down", "move_left", "move_right") for p in parts)

    def observe(self,row):
        if self._is_pure_move_action(row.get("action")):
            return
        field=row.get("screen")=="field"
        signals = row.get("signals", ())
        portal_click = row.get("action") in ("click/button", "click/ring")
        if field and ((not row.get("labels") and not ({"map_cleared", "map_overtime"} & set(signals)))
                      or (not portal_click and (row.get("bars") or "boss_visible" in signals))):
            return
        if ((not field and row.get("screen") not in self.screens) or row.get("source")!="score_policy"
                or row.get("ack") is not True):
            return
        key = row["session"],row["captured"]
        state = self._state_key(row["screen"], row.get("signals", ()), row["labels"])
        duration=row.get("duration")
        if field and (type(duration) not in (int,float) or not np.isfinite(duration) or duration<=0):
            return
        life = row.get("life")
        if field and row["action"] == "flask" and isinstance(life, (int, float)) and np.isfinite(life):
            action = (row["action"], duration, life >= .92)
        else:
            action = (row["action"],duration) if field else row["action"]
        event = row["event"]
        if event=="decision":
            if len(self.pending)>=64:
                self.pending.pop(next(iter(self.pending)))
            self.pending[key] = state,action,set()
            return
        if event not in ("result","delayed_result") or key not in self.pending:
            return
        prior,name,seen = self.pending[key]
        token = event,tuple(sorted(row["scores"]))
        score = sum(row["scores"].values())
        if state!=prior or name!=action or token in seen or not np.isfinite(score):
            return
        values = self.values.setdefault(state,{})
        count,total = values.get(action,(0,0.))
        values[action] = count+int(not seen),total+score
        seen.add(token)

    def estimate(self,screen,signals,labels,names,life=None):
        data = self.values.get(self._state_key(screen, signals, labels))
        if not data:
            return ()
        samples = sum(n for n,_ in data.values())
        mean = {name:score/(n+2.) for name,(n,score) in data.items()}
        def lookup(key):
            if (screen == "field" and isinstance(key, tuple) and len(key) == 2 and key[0] == "flask"
                    and life is not None and np.isfinite(life)):
                return mean.get((key[0], key[1], life >= .92), 0.)
            return mean.get(key, 0.)
        values = np.array([0. if self._is_pure_move_action(k[0] if isinstance(k, tuple) else k) else lookup(k)
                           for k in names], np.float32)
        return np.clip(values,-1.,1.), .5*samples/(samples+8.)


class SteeringValue:
    _DIR_MAP = {
        "move_up": (0., -1.),
        "move_down": (0., 1.),
        "move_left": (-1., 0.),
        "move_right": (1., 0.),
    }

    def __init__(self, path):
        self.results = {}
        self.counts = Counter()
        self.sums = Counter()
        if path is None:
            return
        for file in (path.with_suffix(".previous.jsonl"), path):
            if not file.is_file():
                continue
            with file.open("rb") as stream:
                for line in stream:
                    if b'"move_' not in line:
                        continue
                    try:
                        self.observe(json.loads(line))
                    except (KeyError, TypeError, ValueError, AttributeError):
                        continue

    @property
    def samples(self):
        return len(self.results)

    @classmethod
    def move_vector(cls, action):
        parts = str(action or "").split("+") if not isinstance(action, (tuple, list)) else list(action)
        if not parts or any(p not in cls._DIR_MAP for p in parts):
            return None
        dx = sum(cls._DIR_MAP[p][0] for p in parts)
        dy = sum(cls._DIR_MAP[p][1] for p in parts)
        norm = float(np.hypot(dx, dy))
        return (dx / norm, dy / norm) if norm > 0. else None

    @staticmethod
    def _alignment_bucket(dot):
        return "toward" if dot >= .5 else "away" if dot <= -.5 else "ortho"

    def observe(self, row):
        if (row.get("source") != "score_policy" or row.get("ack") is not True
                or row.get("screen") not in ("field", "hideout", "town")
                or row.get("bars") or row.get("event") not in ("result", "delayed_result", "terminal_correction")):
            return
        m_vec = self.move_vector(row.get("action"))
        if m_vec is None:
            return
        stalled = float(row.get("stalled") or 0.) > 0.
        blocked = row.get("blocked_dir")
        if stalled and isinstance(blocked, (list, tuple)) and len(blocked) == 2:
            b_norm = float(np.hypot(blocked[0], blocked[1]))
            if b_norm > 0.:
                dot = (m_vec[0] * blocked[0] + m_vec[1] * blocked[1]) / b_norm
                group = ("stalled", "same" if dot >= .7 else "side")
            else:
                return
        else:
            steer = row.get("start_offset")
            if not isinstance(steer, (list, tuple)) or len(steer) != 2:
                return
            s_norm = float(np.hypot(steer[0], steer[1]))
            if s_norm < 4.:
                return
            dot = (m_vec[0] * steer[0] + m_vec[1] * steer[1]) / s_norm
            group = ("clear", self._alignment_bucket(dot))
        key = row["session"], row["captured"]
        reward = sum(row["scores"].values())
        if not np.isfinite(reward):
            return
        if row["event"] == "result":
            if key in self.results:
                return
            if self.samples >= 2048:
                old, value = self.results.pop(next(iter(self.results)))
                self.sums[old] -= np.tanh(6. * value)
                self.counts[old] -= 1
            self.counts[group] += 1
        else:
            if key not in self.results or self.results[key][0] != group:
                return
            original = self.results[key][1]
            self.sums[group] -= np.tanh(6. * original)
            reward += original
        self.results[key] = group, reward
        self.sums[group] += np.tanh(6. * reward)

    def _bucket_score(self, group, mean):
        return (self.sums[group] - self.counts[group] * mean) / (self.counts[group] + 8.)

    def values(self, options, steer, *, blocked=None, stalled=False, combat=False, screen=""):
        if combat or screen not in ("field", "hideout", "town") or not self.samples:
            return ()
        s_vec = None
        if isinstance(steer, (list, tuple, np.ndarray)) and len(steer) == 2:
            s_norm = float(np.hypot(steer[0], steer[1]))
            if s_norm >= 4.:
                s_vec = (float(steer[0]) / s_norm, float(steer[1]) / s_norm)
        b_vec = None
        if stalled and isinstance(blocked, (list, tuple, np.ndarray)) and len(blocked) == 2:
            b_norm = float(np.hypot(blocked[0], blocked[1]))
            if b_norm > 0.:
                b_vec = (float(blocked[0]) / b_norm, float(blocked[1]) / b_norm)
        if s_vec is None and b_vec is None:
            return ()
        mean = sum(self.sums.values()) / max(1, self.samples)
        clear_vals = {b: self._bucket_score(("clear", b), mean) for b in ("toward", "ortho", "away")}
        stalled_vals = {b: self._bucket_score(("stalled", b), mean) for b in ("same", "side")}
        has_clear = s_vec is not None and (max(clear_vals.values()) - min(clear_vals.values())) >= 1e-4
        has_stalled = b_vec is not None and (abs(stalled_vals["side"] - stalled_vals["same"]) >= 1e-4)
        if not has_clear and not has_stalled:
            return ()
        out = np.zeros(len(options), np.float32)
        move_indices = []
        for i, opt in enumerate(options):
            if opt.kind != "play":
                continue
            m_vec = self.move_vector(opt.keys)
            if m_vec is None:
                continue
            move_indices.append(i)
            val = 0.
            if has_stalled:
                b_dot = m_vec[0] * b_vec[0] + m_vec[1] * b_vec[1]
                val += stalled_vals["same"] if b_dot >= .7 else stalled_vals["side"]
                if has_clear:
                    s_dot = m_vec[0] * s_vec[0] + m_vec[1] * s_vec[1]
                    s_val = ((1. - s_dot) * clear_vals["ortho"] + s_dot * clear_vals["toward"]
                             if s_dot >= 0. else (1. + s_dot) * clear_vals["ortho"] - s_dot * clear_vals["away"])
                    val += .25 * s_val
            elif has_clear:
                s_dot = m_vec[0] * s_vec[0] + m_vec[1] * s_vec[1]
                val = ((1. - s_dot) * clear_vals["ortho"] + s_dot * clear_vals["toward"]
                       if s_dot >= 0. else (1. + s_dot) * clear_vals["ortho"] - s_dot * clear_vals["away"])
            out[i] = float(np.clip(val, -1., 1.))
        if not move_indices:
            return ()
        weight = .80 * self.samples / (self.samples + 8.)
        return out, float(weight)


class CombatValue:
    def __init__(self, path):
        self.results = {}
        self.counts = Counter()
        self.sums = Counter()
        if path is None:
            return
        for file in (path.with_suffix(".previous.jsonl"), path):
            if not file.is_file():
                continue
            with file.open("rb") as stream:
                for line in stream:
                    if b'"bars"' not in line or b'"bars": []' in line:
                        continue
                    try:
                        self.observe(json.loads(line))
                    except (KeyError, TypeError, ValueError, AttributeError):
                        continue

    @property
    def samples(self):
        return len(self.results)

    @staticmethod
    def group(name):
        key = name.split("+")[-1]
        return "move" if key.startswith("move_") else key

    def observe(self, row):
        if (row.get("source") != "score_policy" or row.get("ack") is not True
                or row.get("screen") != "field" or not row.get("bars")
                or row.get("event") not in ("result", "delayed_result", "terminal_correction")):
            return
        key = row["session"], row["captured"]
        name = self.group(row["action"])
        if name == "flask":
            life = row.get("life")
            tag = ("full" if life >= .92 else "need") if isinstance(life, (int, float)) and np.isfinite(life) else False
        else:
            tag = row.get("aim_relation") or ("direct" if row.get("aim_on_bar") else "")
        group = name, tag
        reward = sum(row["scores"].values())
        if not np.isfinite(reward):
            return
        if row["event"] == "result":
            if key in self.results:
                return
            if self.samples >= 2048:
                old, value = self.results.pop(next(iter(self.results)))
                self.sums[old] -= np.tanh(5 * value)
                self.counts[old] -= 1
            self.counts[group] += 1
        else:
            if key not in self.results or self.results[key][0] != group:
                return
            original = self.results[key][1]
            self.sums[group] -= np.tanh(5 * original)
            reward += original
        self.results[key] = group, reward
        self.sums[group] += np.tanh(5 * reward)

    def values(self, names, aligned=None, life=None):
        mean = sum(self.sums.values()) / max(1, self.samples)
        def score(name, align):
            base = self.group(name)
            if base == "flask":
                if life is not None and np.isfinite(life):
                    group = (base, "full" if life >= .92 else "need")
                    return (self.sums[group] - self.counts[group] * mean) / (self.counts[group] + 8.)
                total_s = sum(self.sums[(base, tag)] for tag in ("full", "need", False))
                total_c = sum(self.counts[(base, tag)] for tag in ("full", "need", False))
                return (total_s - total_c * mean) / (total_c + 8.)
            if isinstance(align, (bool, np.bool_)):
                if align:
                    total_s = sum(self.sums[(base, tag)] for tag in ("direct", "projected"))
                    total_c = sum(self.counts[(base, tag)] for tag in ("direct", "projected"))
                    return (total_s - total_c * mean) / (total_c + 8.)
                group = (base, "")
                return (self.sums[group] - self.counts[group] * mean) / (self.counts[group] + 8.)
            group = (base, align or "")
            return (self.sums[group] - self.counts[group] * mean) / (self.counts[group] + 8.)
        return np.array([score(name, aligned[i] if aligned is not None else False)
                         for i, name in enumerate(names)], np.float32)


class ReplayCandidates:
    def __init__(self, geometry, pixels):
        self.geometry = geometry
        self.pixels = pixels
        self.shape = (len(geometry), geometry.shape[1] + pixels.shape[1])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, item):
        return np.concatenate((self.geometry[item], self.pixels[item]), axis=-1)

    def __array__(self, dtype=None, copy=None):
        return np.concatenate((self.geometry, self.pixels), axis=1).astype(dtype or np.float32, copy=False)

    def __matmul__(self, weights):
        width = self.geometry.shape[1]
        return self.geometry @ weights[:width] + self.pixels @ weights[width:]

    def share_geometry(self, previous):
        geometry = self.geometry
        if previous is not None and previous.shape == geometry.shape:
            step = max(1, 65536 // geometry.shape[1])
            if all(np.array_equal(geometry[i:i + step], previous[i:i + step]) for i in range(0, len(geometry), step)):
                self.geometry = previous

DEFAULT_HIDDEN_DIM = 384
_POLICY_FIELDS = frozenset(("arr_0", "arr_1", "arr_2", "arr_3", "updates", "pretrained", "states", "actions",
                            "following", "rewards", "sizes", "choices", "geometry", "geometry_sizes", "geometry_ids",
                            "pixel_choices", "guided_replay", "choice_head", "choice_anchor"))
_POLICY_MEMBERS = frozenset(name.encode("ascii") + b".npy" for name in _POLICY_FIELDS | {"gram", "cross", "samples", "timed"})
_MAX_POLICY_MEMBERS = len(_POLICY_MEMBERS)
_MAX_POLICY_DIRECTORY_BYTES = 16 * 1024


class _ArrayHeader(NamedTuple):
    shape: tuple
    fortran: bool
    dtype: np.dtype
    offset: int

    @property
    def nbytes(self):
        return math.prod(self.shape) * self.dtype.itemsize


def _checkpoint_header(archive, key):
    member = archive.getinfo(key + ".npy")
    if member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError("unsupported policy archive compression")
    with archive.open(member) as stream:
        version = np.lib.format.read_magic(stream)
        if version not in ((1, 0), (2, 0), (3, 0)):
            raise ValueError("invalid checkpoint array version")
        prefix = stream.read(2 if version == (1, 0) else 4)
        length = int.from_bytes(prefix, "little")
        if not 0 < length <= 10000:
            raise ValueError("invalid checkpoint header length")
        header_bytes = io.BytesIO(prefix + stream.read(length))
        reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                  else np.lib.format.read_array_header_2_0)
        shape, fortran, dtype = reader(header_bytes)
        header = _ArrayHeader(shape, fortran, dtype, stream.tell())
    if (len(shape) > 2 or any(n < 0 for n in shape) or dtype.kind not in "biuf"
            or dtype.itemsize > 8 or header.offset + header.nbytes != member.file_size):
        raise ValueError(f"invalid checkpoint member: {key}")
    return header


def _checkpoint_archive(source):
    end = zipfile._EndRecData(source)
    if end is None:
        raise zipfile.BadZipFile("invalid policy archive")
    count, size, offset = end[zipfile._ECD_ENTRIES_TOTAL], end[zipfile._ECD_SIZE], end[zipfile._ECD_OFFSET]
    if (not 4 <= count <= _MAX_POLICY_MEMBERS or not count * zipfile.sizeCentralDir <= size <= _MAX_POLICY_DIRECTORY_BYTES
            or offset + size != end[zipfile._ECD_LOCATION] or end[zipfile._ECD_DISK_NUMBER] != 0
            or end[zipfile._ECD_DISK_START] != 0 or count != end[zipfile._ECD_ENTRIES_THIS_DISK]):
        raise ValueError("invalid policy archive directory")
    source.seek(offset)
    directory = source.read(size)
    names = set()
    cursor = 0
    for _ in range(count):
        if cursor + zipfile.sizeCentralDir > len(directory):
            raise ValueError("truncated policy directory")
        record = struct.unpack_from(zipfile.structCentralDir, directory, cursor)
        cursor += zipfile.sizeCentralDir
        name_length = record[zipfile._CD_FILENAME_LENGTH]
        name = directory[cursor:cursor + name_length]
        if record[zipfile._CD_SIGNATURE] != zipfile.stringCentralDir or name not in _POLICY_MEMBERS or name in names:
            raise ValueError("unexpected policy archive member")
        names.add(name)
        cursor += name_length + record[zipfile._CD_EXTRA_FIELD_LENGTH] + record[zipfile._CD_COMMENT_LENGTH]
    if cursor != size or len(directory) != size:
        raise ValueError("invalid policy directory length")
    try:
        return np.lib.npyio.NpzFile(source, allow_pickle=False)
    except zipfile.BadZipFile as error:
        if isinstance(error.__context__, OSError):
            raise error.__context__ from error
        raise


def _read_replay_rows(archive, key, header, rows):
    if not header.nbytes:
        return
    width = header.shape[1] if len(header.shape) == 2 else 1
    with archive.open(key + ".npy") as stream:
        stream.seek(header.offset)

        def fill(parts):
            columns = sum(part.shape[1] for part in parts)
            step = max(1, 65536 // (columns * header.dtype.itemsize))
            for start in range(0, len(parts[0]), step):
                count = min(step, len(parts[0]) - start)
                buf = stream.read(count * columns * header.dtype.itemsize)
                values = np.frombuffer(buf, header.dtype).reshape(count, columns).astype(np.float32, copy=False)
                if not np.isfinite(values).all():
                    raise ValueError(f"invalid replay values: {key}")
                offset = 0
                for part in parts:
                    end = offset + part.shape[1]
                    part[start:start + count] = values[:, offset:end]
                    offset = end

        if header.fortran and width > 1:
            for column in range(width):
                for parts in rows:
                    offset = column
                    for part in parts:
                        if offset < part.shape[1]:
                            fill((part[:, offset:offset + 1],))
                            break
                        offset -= part.shape[1]
        else:
            for parts in rows:
                fill(parts)


class ScorePolicy:
    def __init__(self, folder, state_dim, action_dim, *, seed=None, group_by=None, previous_dim=None,
                 previous_state_dim=None, previous_action_dim=None, targets=None, hidden_dim=DEFAULT_HIDDEN_DIM,
                 checkpoint_stream=None):
        self.path = Path(folder) / "score_policy_v1.npz"
        self.rng = np.random.default_rng(seed)
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.group_by = group_by
        self.targets = targets
        self.chosen_probability = 0.
        self.choice_head = None
        self.choice_anchor = None
        self.pretrained = False
        self._compact_replay = (state_dim, action_dim) == (1440, 256)
        self.replay_byte_limit = 256 * 1024 * 1024
        self.hidden_dim = hidden_dim
        self.encoder = self.rng.normal(0, .6, (state_dim, hidden_dim)).astype(np.float32)
        self.weights = np.zeros((hidden_dim + 1, action_dim), np.float32)
        self.slow_encoder = self.encoder.copy()
        self.slow_weights = self.weights.copy()
        self.updates = 0
        self.last_saved_sha256 = None
        self.replay = deque(maxlen=2048)
        self.observations = deque(maxlen=self.replay.maxlen)
        self._persist_replay = True
        self._save_lock = threading.Lock()
        self._save_state_lock = threading.Lock()
        self._save_thread = None
        self._save_in_flight = False
        self._save_error = None
        self._saved_updates = -1
        if checkpoint_stream is not None or self.path.exists():
            allowed_dims = previous_dim if previous_dim is not None else previous_state_dim
            self._restore(allowed_dims, previous_action_dim, checkpoint_stream)
        self._anchor_weights = self.weights.copy()
        self._anchored_frozen = False
        self.skips = deque((False for _ in self.replay), maxlen=2048)
        if self._compact_replay:
            self._limit_replay()
        self.trace_start = self.updates
        self.episode_start = self.updates
        self.carry_start = self.updates

    @staticmethod
    def _hidden(x, encoder):
        return np.column_stack((np.tanh(x @ encoder) * .25, np.ones(len(x), np.float32)))

    def begin_area(self):
        self.observations.clear()
        self.trace_start=self.updates
        self.episode_start=self.updates

    def begin_guided_replay(self):
        self.observations.clear()
        self.replay.clear()
        self.skips.clear()
        self._persist_replay = False

    def set_choice_head(self, head):
        from .vision_choice_model import ChoiceHead
        if not self._compact_replay or not isinstance(head, ChoiceHead):
            raise ValueError("unsupported choice model")
        self.choice_head = ChoiceHead.unpack(head.packed())
        self.observations.clear()
        self.choice_anchor = self.weights.copy()
        self._saved_updates = -1

    def choice_distribution(self, state, actions, labels, *, travel=None):
        if self.choice_head is None or not self.choice_head.tracks(state):
            return self.probabilities(state, actions)
        m = _matrix(actions, self.action_dim)
        if self.choice_head.supports(state):
            score = self.choice_head.logits(state, m, labels)
            if self.choice_anchor is None:
                raise ValueError("missing online anchor")
            hidden = self._hidden(_matrix([state], self.state_dim), self.encoder)
            score += m @ (hidden @ (self.weights-self.choice_anchor))[0] / .24
            scale=self.choice_head.scale
        else:
            base=self.probabilities(state,actions)
            if not self.observations and travel is None:
                return base
            if len(labels)!=len(m):
                raise ValueError("missing online labels")
            scale=1./.24
            q=self.values(state,actions)
            score=np.log(np.maximum(base.astype(np.float64),np.finfo(np.float64).tiny))
            origin=q.mean() if self.choice_head.version>=2 else 0.
            score+=scale*(q.max()-origin)-score.max()
        if self.observations:
            self.choice_head.condition(score,state,m,labels,self.observations,scale)
        if travel is not None:
            travel.condition(score,1./.24)
        probabilities = np.exp(score - score.max())
        return probabilities / probabilities.sum()

    def values(self, state, actions):
        x = _matrix([state], self.state_dim)
        a = _matrix(actions, self.action_dim)
        return a @ (self._hidden(x, self.encoder) @ self.weights)[0]

    def probabilities(self, state, actions, advantage=None, context_weight=0.):
        values = self.values(state, actions)
        exp = np.exp((values - values.max()) / .24)
        prior = np.ones_like(exp)
        if self.group_by is not None:
            try:
                grouped = self.group_by(np.asarray(actions), state)
            except TypeError:
                grouped = self.group_by(np.asarray(actions))
            grouped = np.asarray(grouped)
            if grouped.ndim == 2 and np.issubdtype(grouped.dtype, np.integer):
                packed = np.ascontiguousarray(grouped).view(np.dtype((np.void, grouped.dtype.itemsize * grouped.shape[1])))
                _, ids, sizes = np.unique(packed.ravel(), return_inverse=True, return_counts=True)
            else:
                _, ids, sizes = np.unique(grouped, axis=0, return_inverse=True, return_counts=True)
            prior /= sizes[ids.reshape(-1)]
        exp *= prior
        learned = exp / exp.sum()
        if context_weight:
            empirical = prior * np.exp(advantage / .24)
            learned = (1.-context_weight)*learned + context_weight*empirical/empirical.sum()
        elif advantage is not None:
            adjusted = learned * np.exp(advantage / .24)
            learned = .5 * (learned + adjusted / adjusted.sum())
        if self.updates >= 100:
            probabilities = learned
        else:
            explore_w = prior * np.exp((values - values.max()) / .60)
            probabilities = .96 * learned + .04 * explore_w / explore_w.sum()
        return probabilities / probabilities.sum(dtype=np.float64)

    def choose(self, state, actions, advantage=None, context_weight=0., *, labels=None, travel=None):
        if labels is None and self.choice_head is not None and self.choice_head.tracks(state):
            raise ValueError("observed choice labels required")
        p = (self.choice_distribution(state, actions, labels, travel=travel) if labels is not None else
             self.probabilities(state, actions, advantage, context_weight))
        index=int(self.rng.choice(len(p),p=p))
        self.chosen_probability=float(p[index])
        return index

    def _append_transition(self, transition, skip):
        x, a, score, nx, options = transition
        if self._compact_replay and len(options):
            geometry = options[:, :190]
            previous = next((o.geometry for *_, o in reversed(self.replay) if isinstance(o, ReplayCandidates)), None)
            options = ReplayCandidates(geometry, options[:, 190:].copy())
            options.share_geometry(previous)
            if options.geometry is geometry:
                options.geometry = geometry.copy()
        self.replay.append((x, a, score, nx, options))
        self.skips.append(skip)
        if self._compact_replay:
            self._limit_replay()

    def _memory_usage(self):
        refs = {}
        total = 0
        for x, a, _, nx, options in self.replay:
            total += x.nbytes + a.nbytes + nx.nbytes + 24
            if isinstance(options, ReplayCandidates):
                total += options.pixels.nbytes
                key = id(options.geometry)
                if key not in refs:
                    total += options.geometry.nbytes + 8
                refs[key] = refs.get(key, 0) + 1
            else:
                total += options.nbytes
        return total, refs

    def replay_nbytes(self):
        return self._memory_usage()[0]

    def _limit_replay(self):
        total, refs = self._memory_usage()
        while self.replay and total > self.replay_byte_limit:
            x, a, _, nx, opts = self.replay.popleft()
            self.skips.popleft()
            total -= x.nbytes + a.nbytes + nx.nbytes + 24
            if isinstance(opts, ReplayCandidates):
                total -= opts.pixels.nbytes
                key = id(opts.geometry)
                refs[key] -= 1
                if not refs[key]:
                    total -= opts.geometry.nbytes + 8
            else:
                total -= opts.nbytes

    def _candidate_payload(self, options):
        if not self._compact_replay or not any(len(o) for o in options):
            return dict(choices=np.concatenate(options) if options else np.empty((0,self.action_dim),np.float32))
        unique = {}
        blocks = []
        indices = []
        pixels = []
        for o in options:
            if not len(o):
                indices.append(-1)
                continue
            if not isinstance(o, ReplayCandidates):
                raise ValueError("unsupported replay layout")
            key = id(o.geometry)
            if key not in unique:
                unique[key] = len(blocks)
                blocks.append(o.geometry)
            indices.append(unique[key])
            pixels.append(o.pixels)
        return dict(geometry=np.concatenate(blocks), geometry_sizes=np.array([len(g) for g in blocks]),
                    geometry_ids=np.asarray(indices), pixel_choices=np.concatenate(pixels))

    def update(self, state, action, reward, next_state, next_actions, *,
               bootstrap_blocked=False, online=False, label="", unique_target=False):
        x = _matrix([state], self.state_dim)[0]
        a = _matrix([action], self.action_dim)[0]
        if not np.isfinite(reward) or (next_state is None) != (next_actions is None):
            raise ValueError("invalid transition")
        if next_state is None:
            nx = np.zeros_like(x)
            na = np.zeros((0, self.action_dim), np.float32)
        else:
            nx = _matrix([next_state], self.state_dim)[0]
            na = _matrix(next_actions, self.action_dim)
        transition = x, a, float(np.clip(reward, -16, 5)), nx, na
        if online and self.choice_head is not None and self.choice_head.tracks(x):
            self.observations.append((x,a,label,transition[2],unique_target))
        if online and (self.pretrained or self.updates >= 100):
            if not self._anchored_frozen:
                self._anchor_weights = self.weights.copy()
                self._anchored_frozen = True
            batch = [transition]
            boot_flags = [False]
            if self.replay:
                indices = self.rng.integers(len(self.replay), size=min(11, len(self.replay)))
                for i in indices:
                    row = self.replay[i]
                    batch.append(row)
                    boot_flags.append(not self.skips[i] and bool(len(row[4])))
            self._append_transition(transition, bool(next_state is None and bootstrap_blocked))
            self._train(batch, lr=.0008, update_encoder=False, anchor=.08, bootstrap=boot_flags)
            self.updates += 1
            return
        self._append_transition(transition, bool(next_state is None and bootstrap_blocked))
        self._train([transition])
        if bootstrap_blocked and next_state is None and reward <= -2.0:
            for _ in range(5):
                self._train([transition])
        if len(self.replay) >= 12:
            indices = self.rng.integers(len(self.replay), size=12)
            self._train([self.replay[i] for i in indices])
        self.updates += 1
        self._anchor_weights = self.weights.copy()
        self._anchored_frozen = False

    def learn_terminal(self):
        if not self.replay or self.updates<=self.trace_start:
            return 0
        state,_,total,final,options=self.replay[-1]
        if len(options):
            return 0
        rows=[]
        for i in range(2,min(4,len(self.replay),self.updates-self.trace_start)+1):
            x,action,reward,following,choices=self.replay[-i]
            if not len(choices) or not np.array_equal(following,state):
                break
            total=reward+.94*total
            rows.append((x,action,total,final,options))
            state=x
        self.trace_start=self.updates
        self.episode_start=self.updates
        self.carry_start=self.updates
        if rows:
            self._train_preserving_freeze(rows)
        return len(rows)

    def _train_preserving_freeze(self, rows):
        if self._anchored_frozen:
            self._train(rows, lr=.0008, update_encoder=False, anchor=.08)
        else:
            self._train(rows)
            self._anchor_weights = self.weights.copy()

    def _train(self, rows, *, lr=.19, update_encoder=True, anchor=0., bootstrap=True):
        x, a, rewards, nx, next_options = zip(*rows)
        x, a, nx = np.stack(x), np.stack(a), np.stack(nx)
        if isinstance(bootstrap, (bool, np.bool_)):
            boot_mask = (bool(bootstrap),) * len(rows)
        else:
            boot_mask = tuple(bool(b) for b in bootstrap)
        if any(flag and len(opts) for flag, opts in zip(boot_mask, next_options)):
            online = self._hidden(nx, self.encoder) @ self.weights
            target = self._hidden(nx, self.slow_encoder) @ self.slow_weights
            future = np.array([
                opts[np.argmax(opts @ online[i])] @ target[i] if (boot_mask[i] and len(opts)) else 0.
                for i, opts in enumerate(next_options)
            ], np.float32)
        else:
            future = np.zeros(len(rows), np.float32)
        h = self._hidden(x, self.encoder)
        scores = np.asarray(rewards, np.float32)
        expected = np.clip(scores + .94 * future, -16, 8)
        error = expected - ((h @ self.weights) * a).sum(axis=1)
        credit = a
        if self.action_dim == 256 and self.state_dim == 1440:
            credit = a.copy()
            credit[:, 21:23] = 0.
        if self.targets is not None:
            target_mask = np.zeros(a.shape[1], bool)
            target_mask[self.targets] = True
            identified = a[:, target_mask].any(axis=1)
            credit = np.where(identified[:, None], np.where(target_mask, a, 0.), a)
        norm = np.maximum(1., (a * credit).sum(axis=1) * (h * h).sum(axis=1))
        lower = np.minimum(-1.,scores / 4.)
        delta = (lr / len(rows)) * credit * (np.clip(error, lower, 1.) / norm)[:, None]
        if update_encoder:
            hidden_grad = (delta @ self.weights[:-1].T) * .25 * (1. - (h[:, :-1] * 4.) ** 2)
            self.encoder += x.T @ hidden_grad
            self.weights += h.T @ delta
            self.slow_encoder += .035 * (self.encoder - self.slow_encoder)
            self.slow_weights += .035 * (self.weights - self.slow_weights)
        else:
            self.weights += h.T @ delta
            if anchor > 0.:
                self.weights += (lr * anchor) * (self._anchor_weights - self.weights)
            self.slow_weights += .01 * (self.weights - self.slow_weights)

    def _parameters(self):
        return self.encoder, self.weights, self.slow_encoder, self.slow_weights

    def correct_terminal(self, state, action, penalty):
        if not self.replay:
            return False
        x, a, reward, nx, candidates = self.replay[-1]
        if not len(candidates) or x is not state or a is not action:
            return False
        corrected = x, a, max(-16., reward + penalty), np.zeros_like(nx), candidates[:0]
        self.replay[-1] = corrected
        if self.observations and self.observations[-1][0] is x and self.observations[-1][1] is a:
            _,_,label,_,unique=self.observations[-1]
            self.observations[-1]=x,a,label,corrected[2],unique
        self._train_preserving_freeze([corrected])
        self._saved_updates=-1
        return True

    def credit(self, state, action, amount, *, allow_cross_area=False):
        start = self.carry_start if allow_cross_area else self.episode_start
        limit = min(len(self.replay), 12, max(0, self.updates - start))
        for offset in range(1, limit + 1):
            x, a, reward, nx, options = self.replay[-offset]
            if not len(options):
                if self.skips[-offset]:
                    continue
                break
            if state is x and action is a:
                if amount < 0:
                    q_cur = float(self.values(x, [a])[0])
                    total = max(-16., min(reward + amount, q_cur + amount))
                    row = x, a, total, np.zeros_like(nx), options[:0]
                    self.skips[-offset] = True
                else:
                    row = x, a, min(5., reward + amount), nx, options
                self.replay[-offset] = row
                self._train_preserving_freeze([row])
                return True
        return False

    def _snapshot_payload(self):
        params = tuple(p.copy() for p in self._parameters())
        updates = int(self.updates)
        rows = list(self.replay) if self._persist_replay else []
        head = {} if self.choice_head is None else dict(choice_head=self.choice_head.packed(),
                                                       choice_anchor=self.choice_anchor.copy())
        return self.path, params, updates, rows, head

    def _write_snapshot(self, payload):
        if payload is None:
            return
        path, params, updates, rows, head = payload
        path.parent.mkdir(parents=True, exist_ok=True)
        x, a, rewards, nx, options = zip(*rows) if rows else (
            np.empty((0, self.state_dim), np.float32), np.empty((0, self.action_dim), np.float32),
            (), np.empty((0, self.state_dim), np.float32), ())
        with self._save_lock:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                tmp = Path(f.name)
                try:
                    np.savez_compressed(f, *params, updates=updates, pretrained=self.pretrained, **head,
                                        states=x, actions=a, rewards=rewards, following=nx,
                                        sizes=[len(o) for o in options], **self._candidate_payload(options))
                    f.flush()
                    f.close()
                    saved_sha = hashlib.sha256(tmp.read_bytes()).hexdigest()
                    os.replace(tmp, path)
                    self.last_saved_sha256 = saved_sha
                    self._saved_updates = int(updates)
                finally:
                    f.close()
                    tmp.unlink(missing_ok=True)

    def _run_async_snapshot(self, payload):
        try:
            self._write_snapshot(payload)
        except Exception as exc:
            with self._save_state_lock:
                self._save_error = exc
        finally:
            with self._save_state_lock:
                self._save_in_flight = False

    def wait_save(self, timeout=None):
        with self._save_state_lock:
            thread = self._save_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        with self._save_state_lock:
            err = self._save_error
            self._save_error = None
        if err is not None:
            raise err

    def save_async(self):
        if not self.replay:
            return False
        with self._save_state_lock:
            if self._save_in_flight:
                return False
            payload = self._snapshot_payload()
            if payload is None:
                return False
            self._save_in_flight = True
            self._save_error = None
            t = threading.Thread(
                target=self._run_async_snapshot,
                args=(payload,),
                daemon=True,
                name="score-policy-save",
            )
            self._save_thread = t
            t.start()
            return True

    def save(self):
        self.wait_save()
        payload = self._snapshot_payload()
        if payload is None or (payload[2] == self._saved_updates and self.path.is_file()):
            return
        self._write_snapshot(payload)

    def _restore_replay(self, data, headers, width, action_width, add_context):
        common = {"states", "following", "actions", "rewards", "sizes"}
        packed_fields = {"geometry", "geometry_sizes", "geometry_ids", "pixel_choices"}
        fields = headers.keys() & (common | packed_fields | {"choices"})
        if not fields:
            self.pretrained = self.pretrained or bool(self.weights.any())
            return
        packed = bool(fields & packed_fields)
        if fields != common | (packed_fields if packed else {"choices"}):
            raise ValueError("incomplete policy replay")
        size_header = headers["sizes"]
        if len(size_header.shape) != 1 or size_header.shape[0] > self.replay.maxlen:
            raise ValueError("invalid replay size count")
        count, = size_header.shape
        if (count and size_header.dtype.kind not in "iu"
                or headers["states"].shape != (count, width) or headers["following"].shape != (count, width)
                or headers["actions"].shape != (count, action_width) or headers["rewards"].shape != (count,)):
            raise ValueError("invalid replay dimensions")
        if sum(headers[k].nbytes for k in fields) > self.replay_byte_limit:
            raise ValueError("oversized policy replay")
        sizes = data["sizes"]
        if np.any(sizes < 0):
            raise ValueError("invalid replay sizes")
        total_choices = sum(map(int, sizes))
        if packed:
            geometry_sizes, geometry_ids = headers["geometry_sizes"], headers["geometry_ids"]
            if (not self._compact_replay or width != self.state_dim or action_width != self.action_dim
                    or len(geometry_sizes.shape) != 1 or geometry_sizes.shape[0] > count
                    or geometry_ids.shape != (count,) or geometry_ids.dtype.kind not in "iu"
                    or geometry_sizes.dtype.kind not in "iu"):
                raise ValueError("incompatible packed replay")
            block_sizes, indices = data["geometry_sizes"], data["geometry_ids"]
            used = indices[sizes > 0]
            if (np.any(block_sizes <= 0) or np.any(indices[sizes == 0] != -1)
                    or np.any(used < 0) or np.any(used >= len(block_sizes))
                    or len(np.unique(used)) != len(block_sizes)
                    or not np.array_equal(block_sizes[used], sizes[sizes > 0])):
                raise ValueError("invalid packed replay metadata")
            total_geometry = sum(map(int, block_sizes))
            if (headers["geometry"].shape != (total_geometry, 190)
                    or headers["pixel_choices"].shape != (total_choices, 66)
                    or any(headers[k].dtype != np.float32 for k in ("geometry", "pixel_choices"))):
                raise ValueError("invalid packed features")
            feature_bytes = (total_geometry * 190 + total_choices * 66) * 4
        else:
            if headers["choices"].shape != (total_choices, action_width):
                raise ValueError("invalid dense replay dimensions")
            feature_bytes = total_choices * self.action_dim * 4
        metadata_bytes = sum(headers[k].nbytes for k in fields & {"sizes", "geometry_sizes", "geometry_ids"})
        retained_bytes = feature_bytes + count * (2 * self.state_dim + self.action_dim + 1) * 4 + metadata_bytes
        if retained_bytes > self.replay_byte_limit:
            raise ValueError("oversized restored replay")

        def load_vectors(key, destination_width):
            vectors = [np.zeros(destination_width, np.float32) for _ in range(count)]
            source_width = headers[key].shape[1]
            if key in ("states", "following") and add_context:
                rows = [(v[None, :source_width - 3], v[None, -3:]) for v in vectors]
            else:
                rows = [(v[None, :source_width],) for v in vectors]
            _read_replay_rows(data.zip, key, headers[key], rows)
            return vectors

        states = load_vectors("states", self.state_dim)
        actions = load_vectors("actions", self.action_dim)
        following = load_vectors("following", self.state_dim)
        rewards = np.empty((count, 1), np.float32)
        _read_replay_rows(data.zip, "rewards", headers["rewards"], [(rewards,)])
        if packed:
            blocks = [np.empty((n, 190), np.float32) for n in block_sizes]
            pixels = [np.empty((n, 66), np.float32) for n in sizes]
            _read_replay_rows(data.zip, "geometry", headers["geometry"], [(b,) for b in blocks])
            _read_replay_rows(data.zip, "pixel_choices", headers["pixel_choices"], [(p,) for p in pixels])
            options = [ReplayCandidates(blocks[index], part) if n else np.empty((0, action_width), np.float32)
                       for index, part, n in zip(indices, pixels, sizes, strict=True)]
        elif self._compact_replay:
            options = [ReplayCandidates(np.zeros((int(n), 190), np.float32), np.zeros((int(n), 66), np.float32))
                       if n else np.empty((0, self.action_dim), np.float32) for n in sizes]
            rows = [(o.geometry[:, :action_width], o.pixels[:, :max(0, action_width - 190)])
                    if len(o) else (o[:, :action_width],) for o in options]
            _read_replay_rows(data.zip, "choices", headers["choices"], rows)
            del rows
            previous = None
            for o in options:
                if len(o):
                    o.share_geometry(previous)
                    previous = o.geometry
        else:
            options = [np.zeros((int(n), self.action_dim), np.float32) for n in sizes]
            _read_replay_rows(data.zip, "choices", headers["choices"], [(o[:, :action_width],) for o in options])
        self.replay.extend(zip(states, actions, rewards[:, 0], following, options, strict=True))

    def _restore(self, previous_dim, previous_action_dim, checkpoint_stream=None):
        source = open_shared(self.path) if checkpoint_stream is None else nullcontext(checkpoint_stream)
        with source as file, _checkpoint_archive(file) as data:
            headers = {key: _checkpoint_header(data.zip, key) for key in _POLICY_FIELDS.intersection(data.files)}
            if not {"arr_0", "arr_1", "arr_2", "arr_3"}.issubset(headers):
                raise ValueError("policy npz missing weights")
            if any(headers[key].shape not in ((), (1,)) for key in ("updates", "pretrained", "guided_replay") if key in headers):
                raise ValueError("invalid policy metadata")
            encoder_shape = headers["arr_0"].shape
            if len(encoder_shape) != 2 or encoder_shape[1] != self.hidden_dim:
                raise ValueError("incompatible policy")
            width = encoder_shape[0]
            allowed_states = set()
            if isinstance(previous_dim, (tuple, list, set)):
                allowed_states.update(previous_dim)
            elif previous_dim is not None:
                allowed_states.add(previous_dim)
            add_context = width < self.state_dim and (
                any(width in (d + 3, d + 8, d + 17) for d in allowed_states)
                or (width in allowed_states and width >= 172)
            )
            if (not add_context and width != self.state_dim and width not in allowed_states) or width > self.state_dim:
                raise ValueError("incompatible policy")
            if len(headers["arr_1"].shape) != 2:
                raise ValueError("incompatible actions")
            action_width = headers["arr_1"].shape[1]
            allowed_actions = {self.action_dim}
            if isinstance(previous_action_dim, (tuple, list, set)):
                allowed_actions.update(previous_action_dim)
            elif previous_action_dim is not None:
                allowed_actions.add(previous_action_dim)
            if action_width not in allowed_actions or action_width > self.action_dim:
                raise ValueError("incompatible actions")
            expected_shapes = (encoder_shape, (self.hidden_dim + 1, action_width)) * 2
            if any(headers[f"arr_{i}"].shape != shape or headers[f"arr_{i}"].dtype != np.float32
                   for i, shape in enumerate(expected_shapes)):
                raise ValueError("incompatible policy parameters")
            for i, dest in enumerate(self._parameters()):
                value = data[f"arr_{i}"]
                if not np.isfinite(value).all():
                    raise ValueError("incompatible policy")
                if add_context and i in (0, 2):
                    dest[:width - 3] = value[:-3]
                    dest[width - 3:-3] = 0.
                    dest[-3:] = value[-3:]
                else:
                    dest[:value.shape[0], :value.shape[1]] = value
                del value
            self.updates = int(data.get("updates", 0))
            self.pretrained = bool(data.get("pretrained", False))
            if {"choice_head", "choice_anchor"}.intersection(headers):
                from .vision_choice_model import ChoiceHead
                if (not self._compact_replay or not {"choice_head", "choice_anchor"}.issubset(headers)
                        or headers["choice_head"].nbytes > 10<<20
                        or headers["choice_head"].dtype != np.float64 or headers["choice_anchor"].dtype != np.float32
                        or headers["choice_anchor"].shape != self.weights.shape):
                    raise ValueError("incompatible observed choice checkpoint")
                self.choice_head = ChoiceHead.unpack(data["choice_head"])
                self.choice_anchor = _matrix(data["choice_anchor"],self.action_dim)
            self._restore_replay(data, headers, width, action_width, add_context)
