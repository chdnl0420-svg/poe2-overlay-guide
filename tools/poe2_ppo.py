"""Offline CPU PPO on fixed feature vectors."""

import copy
import hashlib
import math
from collections.abc import Sequence

import torch
from torch import nn
from torch.distributions import Categorical

from tools.poe2_rollout import Transition, validate_rollout


def _check(condition):
    if not condition:
        raise ValueError("Invalid PPO input or nonfinite computation")


def _finite(*tensors):
    for tensor in tensors:
        _check(torch.isfinite(tensor).all().item())


def _numbers(values):
    return all(type(v) in (int, float) and math.isfinite(v) for v in values)


def compute_gae(rows: Sequence[Transition], values, next_values, *,
                gamma=.99, gae_lambda=.95):
    """Return advantages and targets. Discount per second, apply lambda once per decision."""
    _check(len(rows) == len(values) == len(next_values) > 0)
    _check(_numbers((gamma, gae_lambda)) and 0 <= gamma <= 1 and 0 <= gae_lambda <= 1)
    advantages = [0.] * len(rows)
    targets = advantages.copy()
    carry = 0.
    for i in reversed(range(len(rows))):
        r = rows[i]
        v, nv = float(values[i]), float(next_values[i])
        _check(_numbers((v, nv, r.dt, r.reward)) and r.dt > 0)
        discount = gamma ** r.dt
        if r.terminated or r.truncated:
            carry = 0.
        bootstrap = 0. if r.terminated else discount * nv
        carry = r.reward + bootstrap - v + discount * gae_lambda * carry
        advantages[i], targets[i] = carry, carry + v
        _check(_numbers((carry, targets[i])))
    return advantages, targets


def _surrogate(ratio, advantage, clip):
    return torch.minimum(ratio * advantage, ratio.clamp(1-clip, 1+clip) * advantage)


def _tensor(data):
    return torch.tensor(data, dtype=torch.float64, device="cpu")


def _distribution(actor, x, mask):
    logits = actor(x)
    _finite(logits)
    return Categorical(logits=logits.masked_fill(~mask, -math.inf))


def _linear(inputs, outputs, rng):
    layer = nn.Linear(inputs, outputs, device="meta", dtype=torch.float64)
    layer.to_empty(device="cpu")
    bound = 1 / math.sqrt(inputs)
    for p in layer.parameters():
        nn.init.uniform_(p, -bound, bound, generator=rng)
    return layer


class Agent:
    def __init__(self, obs_dim, action_dim, *, seed=0, lr=.003):
        _check(all(type(d) is int and d > 0 for d in (obs_dim, action_dim)))
        _check(_numbers((lr,)) and lr > 0)
        self.obs_dim, self.action_dim, self.lr = obs_dim, action_dim, lr
        self._rng = torch.Generator(device="cpu").manual_seed(seed)
        self.actor = _linear(obs_dim, action_dim, self._rng)
        self.critic = _linear(obs_dim, 1, self._rng)

    @property
    def policy_id(self):
        digest = hashlib.sha256(f"linear-categorical-linear-v1:{self.obs_dim}:{self.action_dim}".encode())
        for model in (self.actor, self.critic):
            for p in model.parameters():
                digest.update(bytes(p.detach().flatten().view(torch.uint8).tolist()))
        return digest.hexdigest()

    def _policy(self, obs, mask):
        _check(len(obs) == self.obs_dim and _numbers(obs))
        _check(len(mask) == self.action_dim and all(type(b) is bool for b in mask) and any(mask))
        return _distribution(self.actor, _tensor(obs), torch.tensor(mask, device="cpu"))

    @torch.no_grad()
    def probabilities(self, obs, mask):
        return self._policy(obs, mask).probs.tolist()

    @torch.no_grad()
    def act(self, obs, mask):
        policy = self._policy(obs, mask)
        index = torch.multinomial(policy.probs, 1, generator=self._rng)
        return index.item(), policy.log_prob(index).item()

    @torch.enable_grad()
    def update(self, rows, *, gamma=.99, gae_lambda=.95, clip=.2, epochs=4):
        rows = list(rows)
        _check(type(epochs) is int and epochs > 0 and _numbers((clip,)) and 0 < clip < 1)
        validate_rollout(rows, obs_dim=self.obs_dim, action_dim=self.action_dim,
                         policy_id=self.policy_id)
        x = _tensor([r.obs for r in rows])
        mask = torch.tensor([r.mask for r in rows], device="cpu")
        actions = torch.tensor([r.action for r in rows], device="cpu")
        old = _tensor([r.old_logprob for r in rows])
        with torch.no_grad():
            expected = _distribution(self.actor, x, mask).log_prob(actions)
            _finite(expected, old)
            _check(torch.allclose(expected, old, atol=1e-8, rtol=0))
            values = self.critic(x).flatten()
            following = self.critic(_tensor([r.next_obs for r in rows])).flatten()
            adv, targets = compute_gae(rows, values, following, gamma=gamma,
                                       gae_lambda=gae_lambda)
            advantage, returns = _tensor(adv), _tensor(targets)

        actor, critic = copy.deepcopy((self.actor, self.critic))
        params = list(actor.parameters()) + list(critic.parameters())
        for _ in range(epochs):
            actor.zero_grad()
            critic.zero_grad()
            policy = _distribution(actor, x, mask)
            ratio = (policy.log_prob(actions) - old).exp()
            policy_loss = -_surrogate(ratio, advantage, clip).mean()
            value_loss = (critic(x).flatten() - returns).square().mean()
            loss = policy_loss + .5 * value_loss - .01 * policy.entropy().mean()
            _finite(ratio, policy_loss, value_loss, loss)
            loss.backward()
            _finite(*(p.grad for p in params))
            norm = nn.utils.clip_grad_norm_(params, .5)
            _finite(norm)
            with torch.no_grad():
                for p in params:
                    p.add_(p.grad, alpha=-self.lr)
                _finite(*params, actor(x), critic(x))
        self.actor, self.critic = actor, critic
        return dict(policy_loss=policy_loss.item(), value_loss=value_loss.item())
