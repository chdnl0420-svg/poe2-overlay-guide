import torch

from play_runtime import vision_policy as vp


def _sequence(times, actual, predicted):
    labels = vp._Labels()
    labels.timestamps.extend(times)
    labels.extend(["dodge"] if flag else [] for flag in actual)
    logits = torch.zeros(len(times), 3)
    logits[:, 0] = torch.tensor(predicted) * 2 - 1
    return logits, labels, torch.zeros(len(times), 2)


def test_dodge_edges_keep_exact_score_and_count_negative_predictions():
    data = [_sequence([0, .125, .25, .375, .5, .625, .75],
                      [0, 0, 1, 1, 0, 0, 0], [1, 0, 0, 0, 1, 0, 0])]
    result = vp._evaluate(lambda x, state: (x, state), ["dodge"], data, ())
    assert result["dodges"] == 2 and result["dodge_recall"] == 0
    assert result["dodge_events"] == dict(expected=1, predicted=2, matched=1,
        misses=0, false_positives=1, precision=.5, recall=1, f1=2/3, insufficient=True)


def test_sessions_and_gaps_reset_held_keys():
    data = [_sequence([0], [1], [0]), _sequence([0], [0], [1]),
            _sequence([0, 2], [1, 1], [1, 1])]
    result = vp._evaluate(lambda x, state: (x, state), ["dodge"], data, ())
    assert vp._train_dodge_counts(data) == (3, 3)
    assert result["dodge_events"]["matched"] == 2
    assert result["dodge_events"]["misses"] == 1
    assert result["dodge_events"]["false_positives"] == 1


def test_v2_prediction_capture_preserves_roll_metrics():
    data = [_sequence([0, .1], [0, 0], [1, 1])]
    data[0][1][:] = [["skill_6"], ["skill_6"]]
    args = (lambda x, state: (x, state), ["skill_6"], data, ())
    predictions = []
    metrics = vp._evaluate(*args, predictions=predictions)
    assert predictions == [["skill_6"], ["skill_6"]]
    assert metrics["dodge_events"] == vp._evaluate(*args)["dodge_events"]
    assert metrics["dodge_events"]["expected"] == metrics["dodge_events"]["predicted"] == 0
    assert vp._train_dodge_counts(data) == (0, 0)
