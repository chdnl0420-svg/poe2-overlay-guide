import json
import random
from statistics import fmean


CHOICE = (True, True, False)
WAIT = (False, False, True)


def make_agent(seed):
    import torch

    torch.set_num_threads(1)
    from tools.poe2_ppo import Agent

    return Agent(2, 3, seed=seed, lr=0.6)


def contexts(rng, *, held_out):
    low, high = (0.95, 1.05) if held_out else (0.7, 0.9)
    return [
        ((sign * magnitude, 0.0), target)
        for magnitude in (rng.uniform(low, high) for _ in range(8))
        for target, sign in enumerate((-1, 1))
    ]


def collect(agent, batch, iteration):
    from tools.poe2_rollout import build_rollout

    decisions = []
    rewards = []
    policy_id = agent.policy_id
    for index, (obs, target) in enumerate(batch):
        episode_id = f"trial-{iteration}-{index}"
        states = (obs, (0.0, 1.0), (0.0, 0.5), (0.0, 0.0))
        for step, mask in enumerate((CHOICE, WAIT, WAIT)):
            action, logprob = agent.act(states[step], mask)
            if not 0 <= action < len(mask) or not mask[action]:
                raise ValueError("masked action")
            if step == 0:
                choice = action
            t = float(3 * index + step)
            decisions.append(dict(
                episode_id=episode_id, step=step, policy_id=policy_id,
                obs=states[step], mask=mask, action=action, old_logprob=logprob,
                executed_action=action, accepted=True, t=t, ack_t=t + 0.25,
                next_t=t + 1, next_obs=states[step + 1],
                terminated=step == 2, truncated=False,
            ))
        rewards.append(dict(
            episode_id=episode_id, event_id=f"result-{episode_id}",
            occurred_at=t + 0.5, value=1.0 if choice == target else -1.0,
        ))
    return build_rollout(decisions, rewards, obs_dim=2, action_dim=3, policy_id=policy_id)


def success(agent, batch):
    scores = []
    for obs, target in batch:
        probabilities = agent.probabilities(obs, CHOICE)
        if probabilities[2] != 0:
            raise ValueError("masked probability")
        scores.append(probabilities[target])
    return fmean(scores)


def run(seed=0):
    agent = make_agent(seed)
    rng = random.Random(seed)
    evaluation = contexts(random.Random(seed + 10000), held_out=True)
    before = success(agent, evaluation)
    violations = 0
    for iteration in range(32):
        rows = collect(agent, contexts(rng, held_out=False), iteration)
        violations += sum(not row.mask[row.action] for row in rows)
        agent.update(rows)
    return dict(seed=seed, before=before, after=success(agent, evaluation),
                mask_violations=violations)


if __name__ == "__main__":
    print(json.dumps(run()))
