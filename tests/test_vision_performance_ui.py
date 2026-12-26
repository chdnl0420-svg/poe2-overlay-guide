import sys
from types import SimpleNamespace

import pytest
from PySide6 import QtWidgets

from play_runtime.learning_page import LearningPage


@pytest.fixture
def page(tmp_path, monkeypatch):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    widget = LearningPage.__new__(LearningPage)
    QtWidgets.QWidget.__init__(widget)
    widget.root = tmp_path
    widget._recording = widget._job = False
    widget._vision_play_state = lambda: (False,) * 4
    widget._vision_model_snapshot = lambda: ()
    widget.is_playing = widget.is_training = lambda: False
    data = {}

    def read(root):
        assert root == tmp_path
        if not data:
            raise FileNotFoundError
        return data

    monkeypatch.setitem(sys.modules, "play_runtime.vision_performance_exam",
                        SimpleNamespace(read_summary=read))
    yield widget, data
    widget.deleteLater()


def test_idle_status(page):
    assert page[0].vision_practice_status()["stage"] == "idle"


def test_panel_refresh(page):
    widget, data = page
    host = QtWidgets.QWidget()
    widget._build_performance_panel(QtWidgets.QVBoxLayout(host))
    host.show()
    assert widget._performance_panel.isVisible()
    timer = widget._performance_timer
    assert timer.isActive() and timer.interval() == 10000

    def labels():
        return " ".join(label.text() for label in widget._performance_panel.findChildren(QtWidgets.QLabel)
                        if label.isVisible())

    assert labels().count("표본 부족") == 5
    assert "데이터 대기" in labels() and "확정 20건" in labels()
    assert widget.vision_practice_status()["performance_exam"] == {}
    row = dict(samples=25, successes=16, failures=4, unknown=3, pending=2,
               score_min=64., score_max=84.,
               score=80., ci_low=58., ci_high=92., delta=4., verdict="inconclusive")
    data.update(version=1, minimum_samples=20, evaluated_at="2026-12-26T10:00:00Z",
                conditions_id="cond-1", policy_id="policy-2", exam_id="../private",
                axes={"route_rl": dict(row, artifact="private"),
                      "combat_rl": dict(row, score=float("nan")), "private": row})
    timer.timeout.emit()
    for value in ("80.0/100", "16/20", "58.0~92.0", "+4.0점", "판단 보류"):
        assert value in labels()
    assert labels().count("표본 부족") == 4
    summary = widget.vision_practice_status()["performance_exam"]
    assert summary["axes"]["route_rl"] == row
    assert "2026-12-26 10:00" in labels()
    for unknown in (0, 5):
        data["axes"]["route_rl"] = dict(row, unknown=unknown, pending=5-unknown,
            verdict="improved", conditions_id="../private", policy_id="sk-live-secret",
            compared_at="2026-12-25T10:00:00Z")
        timer.timeout.emit()
        axis = widget.vision_practice_status()["performance_exam"]["axes"]["route_rl"]
        assert axis["verdict"] == "inconclusive" and "향상" not in labels()
        assert "conditions_id" not in axis and "policy_id" not in axis
        assert axis["compared_at"] == "2026-12-25T10:00:00Z"
        assert "2026-12-25" in widget._performance_rows["route_rl"][0].toolTip()
    assert "64.0~84.0" in widget._performance_rows["route_rl"][0].toolTip()
    assert "전체" in labels() and "성공/확정" in labels()
    assert "private" not in str(summary) and "nan" not in str(summary)
    tip = widget._performance_panel.toolTip()
    assert all(s in tip for s in ("cond-1", "policy-2", "2026-12-26"))
    data["axes"]["route_rl"] = dict(row, successes=0, failures=20, score=0.,
                                    ci_low=0., ci_high=16., delta=None, verdict="baseline")
    data["axes"]["combat_rl"] = dict(samples=15, successes=8, failures=2, unknown=3,
                                     pending=2, score=80., verdict="insufficient")
    timer.timeout.emit()
    assert [c.text() for c in widget._performance_rows["route_rl"]] == [
        "0.0/100", "0/20", "25", "3", "2", "0.0~16.0", "첫 평가"]
    assert [c.text() for c in widget._performance_rows["combat_rl"]] == [
        "80.0/100", "8/10", "15", "3", "2", "—", "표본 부족"]
    data.update(policy_id="sk-live-secret", conditions_id="<b>secret</b>")
    data["axes"].update(route_rl=dict(row, successes=0, failures=0, unknown=25,
                                      pending=0, verdict="improved"),
                        combat_rl=dict(row, samples=20),
                        atlas_loop_rl=dict(row, verdict="improved", delta=None))
    timer.timeout.emit()
    summary = widget.vision_practice_status()["performance_exam"]
    assert "secret" not in str(summary) and "combat_rl" not in summary["axes"]
    assert all(summary["axes"]["route_rl"][key] is None
               for key in ("score", "ci_low", "ci_high", "score_min", "score_max", "delta"))
    assert [c.text() for c in widget._performance_rows["route_rl"]] == [
        "표본 부족", "0/0", "25", "25", "0", "—", "—"]
    assert not widget._performance_rows["route_rl"][0].toolTip()
    assert "향상" not in labels() and "판단 보류" in labels()
    data["axes"]["atlas_loop_rl"] = dict(row, samples=20, unknown=0, pending=0,
                                         verdict="improved")
    timer.timeout.emit()
    assert "+4.0점 향상" in labels()
    data.clear()
    timer.timeout.emit()
    assert "/100" not in labels() and "cond-1" not in widget._performance_panel.toolTip()
    assert widget.vision_practice_status()["performance_exam"] == {}


def test_axis_metadata_contract(page):
    widget, data = page
    row = dict(samples=20, successes=19, failures=0, pending=1, unknown=0,
               score=100., verdict="insufficient", policy_id="c" * 32)
    data.update(version=1, minimum_samples=20, axes={
        "route_rl": dict(row, conditions_id="a" * 32, compared_at=None),
        "combat_rl": dict(row, conditions_id="b" * 32, compared_at="2026-12-24T12:00:00Z")})
    host = QtWidgets.QWidget()
    widget._build_performance_panel(QtWidgets.QVBoxLayout(host))
    result = widget.vision_practice_status()["performance_exam"]
    for axis, source in data["axes"].items():
        tip = widget._performance_rows[axis][0].toolTip()
        for key in ("conditions_id", "policy_id", "compared_at"):
            assert result["axes"][axis][key] == source[key]
            if source[key]:
                assert source[key][:8] in tip


def test_collected_axis_metadata(page, monkeypatch):
    import importlib
    from play_runtime.vision_performance_events import (
        VisionPerformanceEventCollector, make_evidence_id, stable_condition_hash)

    widget, _ = page
    monkeypatch.delitem(sys.modules, "play_runtime.vision_performance_exam")
    exam = importlib.import_module("play_runtime.vision_performance_exam")
    host = QtWidgets.QWidget()
    widget._build_performance_panel(QtWidgets.QVBoxLayout(host))
    host.show()
    assert "데이터 대기" in widget._performance_meta.text()
    collector = VisionPerformanceEventCollector(widget.root, session_id="session_20261226T000000Z_000003_abcdef",
        pure_vision_ai=True, active=True, model_id="ed23b488db07d5c1")
    for axis, evidence in (("route_rl", "exit"), ("combat_rl", "kill")):
        condition = stable_condition_hash(difficulty="tier_1", task=evidence, area="zone_a")
        for i in range(20):
            trial = f"{axis}_{i}"
            assert collector.open_trial(axis=axis, condition=condition, trial_id=trial)
            if i < 19:
                assert collector.finalize_trial(trial_id=trial, outcome="success", evidence=evidence,
                                                evidence_id=make_evidence_id(evidence, trial))
    exam.evaluate(widget.root)
    source = exam.read_summary(widget.root)
    widget._refresh_performance()
    result = widget.vision_practice_status()["performance_exam"]
    assert widget._performance_meta.isVisible() and "데이터 대기" not in widget._performance_meta.text()
    for key in ("exam_id", "conditions_id", "policy_id", "evaluated_at", "compared_at"):
        assert result[key] == source[key]
    for axis in ("route_rl", "combat_rl"):
        row = result["axes"][axis]
        cells = widget._performance_rows[axis]
        assert cells[1].text() == "19/19" and row["pending"] == 1
        assert "95.0~100.0" in cells[0].toolTip()
        assert "향상" not in cells[-1].text()
        fields = {"conditions_id", "policy_id", "compared_at"}
        if fields.isdisjoint(source["axes"][axis]):
            assert fields.isdisjoint(row)
            continue
        for key in fields:
            assert row[key] == source["axes"][axis][key]
            if row[key]:
                assert row[key][:8] in cells[0].toolTip()
    axes = result["axes"]
    if any("conditions_id" in row for row in axes.values()):
        assert axes["route_rl"]["conditions_id"] != axes["combat_rl"]["conditions_id"]
