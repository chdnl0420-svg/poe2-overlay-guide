import numpy as np


def test_v11516_aligned_policy_disables_high_temp_explore_noise_while_unaligned_keeps_it(tmp_path):
    from play_runtime.vision_score_policy import ScorePolicy

    pol = ScorePolicy(tmp_path, 3, 3, seed=7)
    s = np.array([1.0, 0.0, 0.0], np.float32)
    a = np.eye(3, dtype=np.float32)
    bad = np.tile(a[1], (1200, 1))
    actions = np.vstack((a[:1], bad))

    pol.values = lambda state, acts: np.r_[4.0, np.zeros(len(acts) - 1, np.float32)]

    pol.updates = 0
    probs_unaligned = pol.probabilities(s, actions)
    assert float(probs_unaligned[1:].sum()) > 0.01

    pol.updates = 100
    probs_aligned = pol.probabilities(s, actions)
    assert float(probs_aligned[0]) > 0.9999
    assert float(probs_aligned[1]) < 1e-6
    assert float(probs_aligned[1:].sum()) < 1e-4

    pol.values = lambda state, acts: np.r_[4.5, np.zeros(len(acts) - 1, np.float32)]
    probs_aligned_45 = pol.probabilities(s, actions)
    assert float(probs_aligned_45[1:].sum()) < 1e-5
