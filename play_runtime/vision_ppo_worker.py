import copy
import json
import math
import os
import re
import secrets
import tempfile
from collections import deque
from pathlib import Path
from threading import Lock

import torch

from tools.poe2_ppo import Agent
from tools.poe2_rollout import build_rollout
from play_runtime.vision_route_policy import RoutePolicyWorker


def _require(valid):
    if not valid:
        raise ValueError


def _snapshot(agent, key):
    return dict(version=1, model_hash=key, policy_id=agent.policy_id,
                actor=[p.detach().tolist() for p in agent.actor.parameters()],
                critic=[p.detach().tolist() for p in agent.critic.parameters()])


def _load(path, key):
    agent = Agent(12, 3, seed=secrets.randbits(63), lr=.0005)
    with torch.no_grad():
        if not path.exists():
            agent.actor.weight.zero_()
            agent.actor.bias.zero_()
            agent.actor.bias[0] = math.log(8)
            agent.critic.weight.zero_()
            agent.critic.bias.zero_()
            return agent
        _require(path.is_file() and path.stat().st_size <= 16384)
        data = json.loads(path.read_bytes())
        for name in ("actor", "critic"):
            for param, values in zip(getattr(agent, name).parameters(), data[name], strict=True):
                tensor = torch.tensor(values, dtype=torch.float64, device="cpu")
                _require(param.shape == tensor.shape and torch.isfinite(tensor).all())
                param.copy_(tensor)
        _require(json.dumps(data, sort_keys=True) ==
                 json.dumps(_snapshot(agent, key), sort_keys=True))
    return agent


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False)
    try:
        with stream:
            json.dump(data, stream, allow_nan=False)
        os.replace(stream.name, path)
    except Exception:
        Path(stream.name).unlink(missing_ok=True)
        raise


class Worker:
    def __init__(self, root, model_hash):
        self.root = root
        self.key = model_hash
        self.agent = None
        self.route_worker = RoutePolicyWorker(root, model_hash)
        self.pending = deque(maxlen=64)
        self.lock = Lock()

    def request(self, request):
        if isinstance(request, dict) and request.get("op") in ("route_act", "route_learn"):
            return self.route_worker.request(request)
        with self.lock:
            try:
                _require(re.fullmatch("[0-9a-f]{64}", self.key))
                root = Path(self.root)
                _require(root.is_absolute() and ".." not in root.parts)
                _require(root.resolve() == root and root.name and not str(root).startswith("\\\\"))
                path = root / "ppo_experiment" / self.key / "policy.json"
                _require(path.resolve() == path and not path.is_symlink())
                if self.agent is None:
                    self.agent = _load(path, self.key)
                if request["op"] == "act":
                    return self._act(request)
                _require(request["op"] == "learn")
                return self._learn(request, path)
            except Exception:
                return {"ok": False}

    def _act(self, request):
        _require(request.keys() == {"op", "obs", "mask"})
        obs, mask = request["obs"], request["mask"]
        _require(type(obs) is list and type(mask) is list)
        action, logp = self.agent.act(obs, mask)
        probs = self.agent.probabilities(obs, mask)
        _require(math.isfinite(logp) and all(map(math.isfinite, probs)))
        self.pending.append((tuple(obs), tuple(mask), action, logp))
        return dict(ok=True, action=action, old_logprob=logp,
                    policy_id=self.agent.policy_id, probabilities=probs)

    def _learn(self, request, path):
        _require(request.keys() == {"op", "decisions", "rewards"})
        decisions, rewards = request["decisions"], request["rewards"]
        _require(type(decisions) is list and type(rewards) is list and
                 0 < len(decisions) <= len(self.pending) and rewards)
        _require(all(type(d[k]) is list for d in decisions for k in ("obs", "mask", "next_obs")))
        rows = build_rollout(decisions, rewards, obs_dim=12, action_dim=3,
                             policy_id=self.agent.policy_id)
        pending = iter(self.pending)
        for row in rows:
            evidence = (row.obs, row.mask, row.action, row.old_logprob)
            _require(any(item == evidence for item in pending))
        _require(any(r.reward for r in rows))
        first = rows[0]
        before = self.agent.probabilities(first.obs, first.mask)[first.action]
        candidate = copy.deepcopy(self.agent)
        losses = candidate.update(rows)
        after = candidate.probabilities(first.obs, first.mask)[first.action]
        result = dict(ok=True, before=before, after=after, policy_id=candidate.policy_id, **losses)
        json.dumps(result, allow_nan=False)
        _require(candidate.policy_id != self.agent.policy_id)
        _require(path.resolve() == path and _load(path, self.key).policy_id == self.agent.policy_id)
        _save(path, _snapshot(candidate, self.key))
        self.agent = candidate
        self.pending.clear()
        return result
