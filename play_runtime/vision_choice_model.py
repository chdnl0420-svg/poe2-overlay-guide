from dataclasses import dataclass
import hashlib

import numpy as np


_VIEW = 24 * 14 * 3
_ZONE = slice(1416, 1424)
_MAX_EXAMPLES = 1024
_MARKER_FEATURES = 24


def _names():
    from .vision_score_scene import _TARGETS, _EXTRA_TARGETS
    return (*_TARGETS, *_EXTRA_TARGETS)


def _schema():
    from .vision_score_scene import _KEYS, PURE_TYPES, _PURE_ZONE_KINDS
    fields = (*_names(), *PURE_TYPES, *_KEYS, *_PURE_ZONE_KINDS)
    return np.frombuffer(hashlib.sha256("|".join(fields).encode()).digest(), np.uint8)


def _kind_codes(labels, actions):
    actions = np.asarray(actions)
    if (actions.shape != (len(labels), 256) or not len(labels)
            or not np.isfinite(actions).all() or not all(isinstance(s, str) for s in labels)):
        raise ValueError("inconsistent observed actions")
    types = _names()
    tags = np.array([[s == target for target in types] for s in labels], dtype=np.float64)
    controls = np.where(tags.any(axis=1, keepdims=True), 0., actions[:, :21])
    return np.column_stack((tags, controls))


def _features(labels, actions, version):
    codes = _kind_codes(labels, actions)
    xy = np.asarray(actions[:, 21:23], np.float64)
    shared=codes.copy()
    if version>=2:
        from .vision_score_scene import PURE_TYPES
        shared[:,len(_names())+len(PURE_TYPES):]=0.
    return codes, _spatial(shared, xy)


def _context_view(state,version):
    pixels=state[...,:_VIEW]
    if version==1:
        return pixels
    pixels=pixels.copy()
    view=pixels.reshape(pixels.shape[:-1]+(14,24,3))
    h,w=view.shape[-3:-1]
    view[...,int(.40*h):int(np.ceil(.86*h)),:int(np.ceil(.40*w)),:]=-.5
    return pixels


def _spatial(codes, xy):
    radius = np.linalg.norm((xy + (0., 1./12.)) * (1., .6), axis=1)
    distance = np.column_stack((np.ones_like(radius), radius, radius**2))
    return (codes[:, :, None] * distance[:, None, :]).reshape(len(codes), -1)


def _marker_features(actions):
    pixels = actions[:, 190:217].reshape(-1, 9, 3).astype(np.float64)
    center = pixels[:, 4, :]
    surround = np.median(np.delete(pixels, 4, axis=1), axis=1)
    return np.column_stack((center - surround, pixels.std(axis=1), center, pixels.mean(axis=1),
                            actions[:, 217:226], actions[:, 226:229]))


def _fit_markers(rows, cancel):
    pairs, rewards = [], []
    for actions, labels, index, reward in rows:
        codes = _kind_codes(labels, actions)
        siblings = np.all(codes == codes[index], axis=1)
        siblings[index] = False
        if siblings.any():
            features = _marker_features(actions)
            pairs.extend(features[index] - features[siblings])
            rewards.extend([reward / siblings.sum()] * int(siblings.sum()))
    weights = np.zeros(_MARKER_FEATURES)
    if not pairs:
        return weights
    x, gains = np.stack(pairs), np.asarray(rewards)
    square = np.zeros_like(weights)
    for _ in range(300):
        if cancel.is_set():
            raise InterruptedError
        margins = np.clip((x @ weights) * np.sign(gains), -50., 50.)
        gradient = x.T @ (gains / (1. + np.exp(margins)))
        square += gradient**2
        weights += gradient / np.sqrt(square + 1.e-8)
    return weights


def _fit_scale(trials, cancel):
    scale = 1.
    for _ in range(50):
        if cancel.is_set():
            raise InterruptedError
        gradient = curvature = 0.
        for scores, index, reward in trials:
            prob = np.exp((scores - scores.max()) * scale)
            prob /= prob.sum()
            average = prob @ scores
            gradient += reward * (scores[index] - average)
            curvature += reward * (prob @ ((scores - average)**2))
        if abs(gradient) < 1.e-7 or curvature < 1.e-12:
            break
        scale = max(0., scale + gradient / curvature)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("unreliable choice calibration")
    return scale


@dataclass
class ChoiceHead:
    value: np.ndarray
    marker: np.ndarray
    anchors: np.ndarray
    response: np.ndarray
    domains: np.ndarray
    width: float
    scale: float
    version: int=1

    def packed(self):
        return np.concatenate(([self.version, len(self.anchors), self.width, self.scale], _schema(),
                               self.domains, self.value, self.marker.ravel(), self.anchors.ravel(),
                               self.response.ravel())).astype(np.float64)

    @classmethod
    def unpack(cls, values):
        values = np.asarray(values)
        if (values.ndim != 1 or values.size < 44 or not np.isfinite(values).all()
                or values[0] not in (1,2,3) or not np.array_equal(values[4:36], _schema())):
            raise ValueError("invalid choice schema")
        n, width, scale = values[1:4]
        if not (1 <= n <= _MAX_EXAMPLES and int(n)==n and 0. < width and 0. < scale):
            raise ValueError("invalid choice parameters")
        n = int(n)
        codes = len(_names()) + 21
        marker = 44 + 3*codes
        shape=(len(_names()),_MARKER_FEATURES) if values[0]==3 else (_MARKER_FEATURES,)
        anchors = marker + int(np.prod(shape))
        response = anchors + _VIEW*n
        if (values.size != response + n*codes or not np.isin(values[36:44], [0.,1.]).all()
                or not np.any(values[36:44])):
            raise ValueError("invalid choice dimensions")
        return cls(values[44:marker].copy(), values[marker:anchors].reshape(shape).copy(),
                   values[anchors:response].reshape(n,_VIEW).astype(np.float32),
                   values[response:].reshape(n,codes).copy(), values[36:44].copy(),
                   float(width), float(scale),int(values[0]))

    def supports(self, state):
        s = np.asarray(state)
        if s.shape != (1440,) or not np.isfinite(s).all():
            raise ValueError("invalid state")
        return bool(self.domains @ s[_ZONE] > 0.)

    def tracks(self,state):
        from .vision_score_scene import _PURE_ZONE_KINDS,PANEL_DOMAINS
        return self.supports(state) or any(state[_ZONE][i] for i,zone in enumerate(_PURE_ZONE_KINDS)
                                           if zone in PANEL_DOMAINS or (self.version>=2 and zone in ("field","death")))

    def _base(self, actions, labels):
        codes, geometry = _features(labels, actions,self.version)
        _, group = np.unique(codes, axis=0, return_inverse=True)
        utility = geometry @ self.value
        if self.version==3:
            weights=codes[:,:len(_names())] @ self.marker
            local=np.einsum("ij,ij->i",_marker_features(actions),weights)
        else:
            local = _marker_features(actions) @ self.marker
        scores = np.empty(len(actions), np.float64)
        for key in np.unique(group):
            mask = group == key
            diff = (local[mask] - local[mask].max()) * self.scale
            scores[mask] = utility[mask].mean() + (diff - np.log(np.exp(diff).sum())) / self.scale
        return codes, scores

    def logits(self, state, actions, labels):
        codes, base = self._base(actions, labels)
        distance = np.square(self.anchors - _context_view(state,self.version)).sum(axis=1)
        kernel = np.exp(-distance / self.width**2)
        scores = (base + codes @ (kernel @ self.response)) * self.scale
        if not np.isfinite(scores).all():
            raise ValueError("invalid observed scores")
        return scores

    def condition(self, scores, state, actions, labels, observations, scale):
        keys=[(name,option[:27].tobytes()) for name,option in zip(labels,actions)]
        matches={key:[] for key in keys}
        zone=state[_ZONE].tobytes()
        labels=tuple(labels)
        single={name:i for i,name in enumerate(labels) if self.version>=2 and name
                and labels.count(name)==1 and actions[i,2]>.5}
        for x,a,name,outcome,unique in observations:
            if x[_ZONE].tobytes()!=zone:
                continue
            if self.version>=2 and name and (x[-14]!=state[-14] or not np.array_equal(x[-3:],state[-3:])):
                continue
            group=matches.get((name,a[:27].tobytes()))
            distance=0.
            if group is None and unique and name in single:
                i=single[name]
                candidate=actions[i]
                if not np.array_equal(a[:21],candidate[:21]) or not np.array_equal(a[23:27],candidate[23:27]):
                    continue
                delta=a[27:123]-candidate[27:123]
                distance=float(delta@delta)
                if distance>=1.:
                    continue
                group=matches[keys[i]]
            if group is not None:
                group.append((x[:_VIEW],outcome,distance))
        for i,key in enumerate(keys):
            if not matches[key]:
                continue
            frames,returns,displacements=zip(*matches[key])
            diff=_context_view(np.stack(frames),self.version)-_context_view(state,self.version)
            squared=np.einsum("ij,ij->i",diff,diff)
            support=np.square(np.maximum(0.,1.-squared/self.width**2-displacements))
            scores[i]=(scores[i]+scale*(support @ returns))/(1.+support.sum())

    def _fit_context(self, examples, cancel):
        count = len(self.anchors)
        distances = np.empty((count, count))
        constraints = []
        for i, (state, actions, labels, chosen, reward) in enumerate(examples):
            if cancel.is_set():
                raise InterruptedError
            distances[i] = np.linalg.norm(self.anchors - _context_view(state,self.version), axis=1)
            codes, scores = self._base(actions, labels)
            rivals = np.flatnonzero(np.any(codes != codes[chosen], axis=1))
            if rivals.size:
                constraints.append((i, scores, codes, rivals, chosen, reward))
        nearest = np.where(distances > 0., distances, np.inf).min(axis=1)
        if np.isfinite(nearest).all():
            self.width = float(np.median(nearest))
        kernel = np.exp(-np.square(distances / self.width))
        for _ in range(800):
            if cancel.is_set():
                raise InterruptedError
            loss = 0.
            for i, scores, codes, rivals, chosen, reward in constraints:
                logits = scores + codes @ (kernel[i] @ self.response)
                other = rivals[logits[rivals].argmax()]
                residual = reward + logits[other] - logits[chosen]
                if residual > 1.e-6:
                    direction = codes[chosen] - codes[other]
                    self.response[i] += (residual / (direction @ direction)) * direction
                    loss += residual
            if loss < 1.e-6:
                break

    @classmethod
    def learn(cls, examples, outcomes, comparisons, cancel, *, version=1,observed_returns=None):
        if type(version) is not int or version not in (1,2,3):
            raise ValueError("unsupported context model")
        if version==3:
            totals=np.asarray(observed_returns,dtype=np.float64)
            if totals.shape!=(len(examples),) or not np.isfinite(totals).all():
                raise ValueError("missing observed returns")
        elif observed_returns is not None:
            raise ValueError("unexpected observed returns")
        if cancel.is_set():
            raise InterruptedError
        if not 0 < len(examples) <= _MAX_EXAMPLES:
            raise ValueError("invalid number of verified examples")
        features, rewards, markers, views = [], [], [], []
        domains = np.zeros(8)
        for state, actions, labels, index, reward in examples:
            if (state.shape != (1440,) or not np.isfinite(state).all() or not 0 <= index < len(actions)
                    or not np.isfinite(reward) or not reward > 0):
                raise ValueError("unverified example")
            domains = np.maximum(domains, state[_ZONE])
            views.append(_context_view(state,version))
            features.append(_features(labels, actions,version)[1][index])
            observed=totals[len(rewards)] if version==3 else reward
            if observed<reward:
                raise ValueError("allocated credit exceeds outcome")
            rewards.append(observed)
            markers.append((actions, labels, index, reward))
        for label, observed, reward in outcomes:
            if not np.isfinite(reward) or reward == 0.:
                raise ValueError("missing outcome")
            if label not in _names() or observed.shape!=(2,) or not np.isfinite(observed).all() or np.any(abs(observed)>1):
                raise ValueError("invalid outcome coordinates")
            one=np.zeros((1,len(_names())+21))
            one[0,_names().index(label)]=1
            features.append(_spatial(one,observed[None,:])[0])
            rewards.append(reward)
        for actions, labels, index, reward in comparisons:
            if not 0 <= index < len(actions) or not np.isfinite(reward) or reward <= 0.:
                raise ValueError("invalid comparison")
            if len(set(labels))!=1 or not labels[0] or len(actions)<2:
                raise ValueError("comparisons must describe visible objects of a single type")
            markers.append((actions, labels, index, reward))
        matrix = np.stack(features)
        value = matrix.T @ np.linalg.solve(matrix @ matrix.T + .01*np.eye(len(matrix)), rewards)
        anchors = np.stack(views)
        weights = np.zeros((len(anchors), len(_names()) + 21))
        if version==3:
            marker=np.stack([_fit_markers([row for row in markers if row[1][row[2]]==name],cancel)
                             for name in _names()])
        else:
            marker=_fit_markers(markers,cancel)
        head = cls(value, marker, anchors, weights, domains, 1., 1.,version)
        head._fit_context(examples, cancel)
        pairs = [(head.logits(s, a, l), i, r) for s, a, l, i, r in examples]
        head.scale = _fit_scale(pairs, cancel)
        return head
