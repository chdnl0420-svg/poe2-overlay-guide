from collections import Counter, deque
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np


def _matrix(value, width):
    x = np.asarray(value, dtype=np.float32)
    if x.ndim != 2 or not len(x) or x.shape[1] != width or not np.isfinite(x).all():
        raise ValueError("invalid policy input")
    return x


class DistanceValue:
    def __init__(self, movement, duration=None, roll=None):
        self.movement = movement
        self.duration = duration
        self.roll=roll
        self.roll_motion=np.zeros((3,2))
        self.gram = np.eye(12) * 3.5
        self.cross = np.zeros(12)
        self.samples = 0
        self.weights = np.zeros((3,4))
        self.surface = None
        self.motion = np.zeros((4,2))
        self.fit_at = -16

    def _inputs(self, state, actions):
        offset = np.array(state[-3:],dtype=np.float32)
        keys = actions[..., self.movement]
        if self.duration is not None:
            offset[1:] /= max(.2,np.linalg.norm(offset[1:]))
            lengths = np.maximum(1.,np.linalg.norm(keys,axis=-1))
            keys = keys * np.expand_dims(actions[...,self.duration] / (.29 * lengths),axis=-1)
        return offset, keys

    def _roll_inputs(self,actions):
        xy=actions[:,self.duration-2:self.duration]*np.array([480.,312.])/100.
        return np.column_stack((np.ones(len(xy)),xy))

    def fit_motion(self,replay,at):
        if self.duration is None or not replay or at-self.fit_at<16:
            return
        before,chosen,_,after,_=zip(*replay)
        before,chosen,after=np.stack(before),np.stack(chosen),np.stack(after)
        delta=(before[:,-2:]-after[:,-2:])*160.
        valid=(before[:,-3]==1.) & (after[:,-3]==1.) & (np.linalg.norm(delta,axis=1)<=90.)
        if self.roll is not None:
            rolling=valid & (chosen[:,self.roll]==1.)
            inputs=self._roll_inputs(chosen[rolling])
            self.roll_motion=np.linalg.solve(inputs.T@inputs+np.eye(3)*3.,inputs.T@delta[rolling])
        valid &= chosen[:,self.movement].any(axis=1) & (chosen[:,self.duration]>0)
        _,inputs=self._inputs(before[0],chosen[valid])
        self.motion=np.linalg.solve(inputs.T@inputs+np.eye(4)*2.,inputs.T@delta[valid])
        self.fit_at=at

    def observe(self, state, action, following):
        if state[-3] != 1. or following[-3] != 1.:
            return
        offset, keys = self._inputs(state,action)
        if not np.any(keys) or np.linalg.norm(state[-2:] - following[-2:]) > 90/160.:
            return
        change = np.linalg.norm(state[-2:]) - np.linalg.norm(following[-2:])
        features = np.outer(offset, keys).ravel()
        self.gram += np.outer(features,features)
        self.cross += features * change
        self.samples += 1
        self.weights = np.linalg.solve(self.gram,self.cross).reshape(3,4)

    def values(self, state, actions, recent=(), visual_width=0):
        if state[-3] != 1.:
            return np.zeros(len(actions))
        offset,keys = self._inputs(state,actions)
        predicted = keys @ (offset @ self.weights)
        if self.surface is not None:
            unique,inverse=np.unique(keys,axis=0,return_inverse=True)
            scores=np.array([self.surface.gain(move)/160. for move in unique@self.motion])
            predicted=scores[inverse.reshape(-1)]
            if self.roll is not None:
                rolling=actions[:,self.roll]==1.
                offsets=self._roll_inputs(actions[rolling])@self.roll_motion
                predicted[rolling]=[self.surface.gain(delta)/160. for delta in offsets]
        if recent and self.duration is not None and visual_width:
            before, chosen, _, after, _ = zip(*recent)
            before,chosen,after = np.stack(before),np.stack(chosen),np.stack(after)
            moved=np.linalg.norm(before[:,-2:]-after[:,-2:],axis=1)
            valid=(before[:,-3]==1.) & (after[:,-3]==1.) & (moved<=90/160.)
            valid &= chosen[:,self.movement].any(axis=1) & (chosen[:,self.duration]>0)
            if valid.any():
                src,dst,act=before[valid],after[valid],chosen[valid]
                similarity=np.clip(2*(src[:,:visual_width] @ state[:visual_width]) - 1.,0.,1.)
                distance=np.linalg.norm(src[:,-2:]-state[-2:],axis=1)*160.
                weight=np.exp(-.5*(distance/18.)**2)*similarity**2
                same=np.all(actions[:,None,self.movement]==act[None,:,self.movement],axis=2)
                ratio=actions[:,self.duration,None]/act[None,:,self.duration]
                weights=same*weight[None,:]/np.maximum(1.,ratio)
                gain=np.linalg.norm(src[:,-2:],axis=1)-np.linalg.norm(dst[:,-2:],axis=1)
                if self.surface is not None:
                    gain=np.array([self.surface.gain((s[-2:]-n[-2:])*160.)/160.
                                   for s,n in zip(src,dst)])
                predicted=(.5*predicted+(weights*ratio)@gain)/(.5+weights.sum(axis=1))
        return np.clip(predicted*160./50., -1., 1.)


class InterfaceValue:
    screens = ("stash","atlas","waypoint","vendor")

    def __init__(self,path):
        self.pending = {}
        self.values = {}
        if path is None:
            return
        for file in (path.with_suffix(".previous.jsonl"),path):
            if not file.is_file():
                continue
            with file.open("rb") as rows:
                for line in rows:
                    if not (b'"stash"' in line or b'"atlas"' in line or b'"waypoint"' in line or b'"vendor"' in line):
                        continue
                    try:
                        self.observe(json.loads(line))
                    except (KeyError,TypeError,ValueError,AttributeError):
                        continue

    def observe(self,row):
        if (row.get("screen") not in self.screens or row.get("source")!="score_policy"
                or row.get("ack") is not True):
            return
        key = row["session"],row["captured"]
        state = row["screen"],frozenset(row.get("signals",())),frozenset(row["labels"])
        action = row["action"]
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

    def estimate(self,screen,signals,labels,names):
        data = self.values.get((screen,frozenset(signals),frozenset(labels)))
        if not data:
            return ()
        samples = sum(n for n,_ in data.values())
        mean = {name:score/(n+2.) for name,(n,score) in data.items()}
        values = np.array([mean.get(k,0.) for k in names],np.float32)
        return np.clip(values,-1.,1.), .5*samples/(samples+8.)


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
        group = self.group(row["action"]),bool(row.get("aim_relation") or row.get("aim_on_bar"))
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

    def values(self, names, aligned=None):
        mean = sum(self.sums.values()) / max(1, self.samples)
        groups = [(self.group(name),bool(aligned[i]) if aligned is not None else False)
                  for i,name in enumerate(names)]
        return np.array([(self.sums[g] - self.counts[g] * mean) / (self.counts[g] + 8.)
                         for g in groups], np.float32)

    def bow_aim_probabilities(self, base, names, aligned):
        unaligned, aimed = ("mouse_right", False), ("mouse_right", True)
        n, m = self.counts[unaligned], self.counts[aimed]
        if not n or not m:
            return base
        difference = self.sums[aimed] / m - self.sums[unaligned] / n
        confidence = math.erf(difference / math.sqrt(2. * (1. / n + 1. / m)))
        preference = .5 * (1. + confidence)
        paired = min(n, m)
        weight = .96 * abs(confidence) * paired / (paired + 8.)
        p = np.array(base, dtype=np.float64, copy=True)
        names = np.asarray(names)
        aligned = np.asarray(aligned, dtype=bool)
        for name in np.unique(names):
            if self.group(name) != "mouse_right":
                continue
            same = names == name
            on, off = same & aligned, same & ~aligned
            a, b = p[on].sum(), p[off].sum()
            if a > 0 and b > 0:
                shift = weight * ((a + b) * preference - a)
                p[on] *= (a + shift) / a
                p[off] *= (b - shift) / b
        return p / p.sum()


class ScorePolicy:
    def __init__(self, folder, state_dim, action_dim, *, seed=None, group_by=None, previous_dim=None,
                 movement=None, duration=None, previous_action_dim=None, targets=None, roll=None, aim_index=None):
        self.path = Path(folder) / "score_policy_v1.npz"
        self.rng = np.random.default_rng(seed)
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.group_by = group_by
        self.aim_index=aim_index
        self.chosen_probability = 0.
        self.distance_enabled = True
        self.action_mask = None
        self.skill_prior = None
        self.targets = targets
        self.distance = DistanceValue(movement,duration,roll) if movement is not None else None
        self.encoder = self.rng.normal(0, .6, (state_dim, 64)).astype(np.float32)
        self.weights = np.zeros((65, action_dim), np.float32)
        self.slow_encoder = self.encoder.copy()
        self.slow_weights = self.weights.copy()
        self.updates = 0
        self.replay = deque(maxlen=2048)
        self.area_start = self.visual_width = 0
        if self.path.exists():
            self._restore(previous_dim,previous_action_dim)
        self.trace_start=self.updates

    @staticmethod
    def _hidden(x, encoder):
        return np.column_stack((np.tanh(x @ encoder) * .25, np.ones(len(x), np.float32)))

    def begin_area(self, visual_width):
        self.area_start = self.updates
        self.trace_start=self.updates
        self.visual_width = visual_width

    def set_surface(self,cost):
        if self.distance is not None:
            self.distance.surface=cost
            if cost is not None:
                self.distance.fit_motion(self.replay,self.updates)

    def values(self, state, actions):
        x = _matrix([state], self.state_dim)
        a = _matrix(actions, self.action_dim)
        q = a @ (self._hidden(x, self.encoder) @ self.weights)[0]
        if self.distance is not None and self.distance_enabled:
            count=min(160,len(self.replay),self.updates-self.area_start) if self.visual_width else 0
            recent=[self.replay[-i-1] for i in range(count)]
            q += self.distance.values(x[0], a, recent, self.visual_width)
        return q

    def probabilities(self, state, actions, advantage=None, context_weight=0.):
        values = self.values(state, actions)
        exp = np.exp((values - values.max()) / .24)
        prior = np.ones_like(exp)
        if self.group_by is not None:
            _, ids, sizes = np.unique(self.group_by(np.asarray(actions)), axis=0,
                                      return_inverse=True, return_counts=True)
            prior /= sizes[ids.reshape(-1)]
        exp *= prior
        learned = exp / exp.sum()
        if context_weight:
            empirical = prior * np.exp(advantage / .24)
            learned = (1.-context_weight)*learned + context_weight*empirical/empirical.sum()
        elif advantage is not None:
            adjusted = learned * np.exp(advantage / .24)
            learned = .5 * (learned + adjusted / adjusted.sum())
        probabilities=.96 * learned + .04 * prior / prior.sum()
        if self.group_by and self.aim_index is not None and advantage is not None and not context_weight:
            groups=ids.reshape(-1)
            aligned=np.asarray(actions)[:,self.aim_index]>0
            classes=groups*2+aligned.astype(int)
            relative=probabilities/np.bincount(classes)[classes]
            mass=np.bincount(groups,weights=probabilities)
            probabilities=relative*(mass/np.bincount(groups,weights=relative))[groups]
            probabilities/=probabilities.sum(dtype=np.float64)
        if self.skill_prior is not None:
            probabilities = probabilities * self.skill_prior
            probabilities /= probabilities.sum(dtype=np.float64)
        if self.action_mask is not None:
            mask = np.asarray(self.action_mask, dtype=bool)
            if mask.shape == (len(probabilities),) and mask.any():
                probabilities = np.where(mask, probabilities, 0.).astype(np.float64)
                total = float(probabilities.sum(dtype=np.float64))
                if np.isfinite(total) and total > 0.:
                    probabilities = probabilities / total
                else:
                    probabilities = mask.astype(np.float64) / float(mask.sum())
        return probabilities

    def choose(self, state, actions, advantage=None, context_weight=0., refine_bow_aim=None):
        p = self.probabilities(state, actions, advantage, context_weight)
        if refine_bow_aim is not None:
            p = refine_bow_aim(p)
        index=int(self.rng.choice(len(p),p=p))
        self.chosen_probability=float(p[index])
        return index

    def update(self, state, action, reward, next_state, next_actions):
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
        self.replay.append(transition)
        if self.distance is not None:
            self.distance.observe(x,a,nx)
        self._train([transition])
        if len(self.replay) >= 12:
            indices = self.rng.integers(len(self.replay), size=12)
            self._train([self.replay[i] for i in indices])
        self.updates += 1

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
        if rows:
            self._train(rows)
        return len(rows)

    def _train(self, rows):
        x, a, rewards, nx, next_options = zip(*rows)
        x, a, nx = np.stack(x), np.stack(a), np.stack(nx)
        online = self._hidden(nx, self.encoder) @ self.weights
        target = self._hidden(nx, self.slow_encoder) @ self.slow_weights
        future = np.array([
            opts[np.argmax(opts @ online[i])] @ target[i] if len(opts) else 0.
            for i, opts in enumerate(next_options)
        ], np.float32)
        h = self._hidden(x, self.encoder)
        scores = np.asarray(rewards, np.float32)
        expected = np.clip(scores + .94 * future, -16, 8)
        error = expected - ((h @ self.weights) * a).sum(axis=1)
        credit = a
        if self.targets is not None:
            credit = a.copy()
            credit[:, self.targets] *= 16.
        norm = np.maximum(1., (a * credit).sum(axis=1) * (h * h).sum(axis=1))
        lower = np.minimum(-1.,scores / 4.)
        delta = (.19 / len(rows)) * credit * (np.clip(error, lower, 1.) / norm)[:, None]
        hidden_grad = (delta @ self.weights[:-1].T) * .25 * (1. - (h[:, :-1] * 4.) ** 2)
        self.encoder += x.T @ hidden_grad
        self.weights += h.T @ delta
        self.slow_encoder += .035 * (self.encoder - self.slow_encoder)
        self.slow_weights += .035 * (self.weights - self.slow_weights)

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
        self._train([corrected])
        return True

    def credit(self, state, action, amount):
        for offset in range(1, min(len(self.replay), 12) + 1):
            x, a, reward, nx, options = self.replay[-offset]
            if not len(options):
                break
            if state is x and action is a:
                row = x, a, min(5., reward + amount), nx, options
                self.replay[-offset] = row
                self._train([row])
                return True
        return False

    def save(self):
        if not self.replay:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        x, a, rewards, nx, options = zip(*self.replay)
        with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as f:
            tmp = Path(f.name)
            try:
                progress = {} if self.distance is None else dict(
                    gram=self.distance.gram, cross=self.distance.cross, samples=self.distance.samples,
                    timed=self.distance.duration is not None)
                np.savez_compressed(f, *self._parameters(), updates=self.updates, **progress,
                                    states=x, actions=a, rewards=rewards, following=nx,
                                    sizes=[len(o) for o in options], choices=np.concatenate(options))
                f.close()
                os.replace(tmp, self.path)
            finally:
                f.close()
                tmp.unlink(missing_ok=True)

    def _restore(self, previous_dim, previous_action_dim):
        with np.load(self.path, allow_pickle=False) as data:
            width = data["arr_0"].shape[0]
            add_context = (previous_dim is not None and self.distance is not None and
                           width in (previous_dim + 3,previous_dim + 8) and width < self.state_dim)
            if (not add_context and width not in (self.state_dim,previous_dim)) or width > self.state_dim:
                raise ValueError("incompatible policy")
            action_width = data["arr_1"].shape[1]
            if action_width not in (self.action_dim,previous_action_dim) or action_width > self.action_dim:
                raise ValueError("incompatible actions")
            def actions(matrix):
                return np.pad(matrix,((0,0),(0,self.action_dim-action_width)))

            def states(key):
                matrix = _matrix(data[key],width)
                if add_context:
                    context = np.zeros((len(matrix),self.state_dim-width),np.float32)
                    return np.column_stack((matrix[:,:-3],context,matrix[:,-3:]))
                return np.pad(matrix,((0,0),(0,self.state_dim-width)))

            for i, dest in enumerate(self._parameters()):
                value = data[f"arr_{i}"]
                if i in (0,2) and width != self.state_dim:
                    if add_context:
                        if value.shape != (width,dest.shape[1]):
                            raise ValueError("incompatible spatial encoder")
                        value = np.vstack((value[:-3],np.zeros_like(dest[width-3:-3]),value[-3:]))
                    else:
                        dest = dest[:width]
                if i in (1,3):
                    dest = dest[:,:action_width]
                if value.shape != dest.shape or not np.isfinite(value).all():
                    raise ValueError("incompatible policy")
                dest[:] = value
            self.updates = int(data["updates"])
            sizes, choices = data["sizes"], data["choices"]
            if (len(sizes) > self.replay.maxlen or np.any(sizes < 0)
                    or sizes.sum() != len(choices) or choices.shape[1:] != (action_width,)
                    or not np.isfinite(choices).all()):
                raise ValueError("incompatible actions")
            self.replay.extend(zip(
                states("states"), actions(_matrix(data["actions"], action_width)),
                _matrix(data["rewards"][:, None], 1)[:, 0], states("following"),
                np.split(actions(choices), np.cumsum(sizes[:-1])), strict=True,
            ))
            if self.distance is not None:
                if "gram" in data and bool(data.get("timed",False)) == (self.distance.duration is not None):
                    gram, cross = data["gram"], data["cross"]
                    if (gram.shape != (12,12) or cross.shape != (12,)
                            or not np.isfinite(gram).all() or not np.isfinite(cross).all()):
                        raise ValueError("invalid progress model")
                    self.distance.gram = gram
                    self.distance.cross = cross
                    self.distance.samples = int(data["samples"])
                    self.distance.weights = np.linalg.solve(gram,cross).reshape(3,4)
                else:
                    for x,a,_,nx,_ in self.replay:
                        self.distance.observe(x,a,nx)
