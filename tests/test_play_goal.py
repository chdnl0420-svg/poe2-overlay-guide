from play_runtime import play_goal


def test_play_goal_states_the_outcome_without_prescribing_controls():
    assert "화면" in play_goal.DEFAULT_AI_PLAY_GOAL and "실제 결과" in play_goal.DEFAULT_AI_PLAY_GOAL
    assert "점수" in play_goal.DEFAULT_AI_PLAY_GOAL and "지도장치를 열고" not in play_goal.DEFAULT_AI_PLAY_GOAL


def test_save_and_load_play_goal_roundtrip(tmp_path):
    assert play_goal.load_play_goal(tmp_path) == ""

    goal_text = "  아틀라스 지도 매핑 및 사냥 (은신처에서 지도장치 열기)  "
    saved = play_goal.save_play_goal(goal_text, tmp_path)
    assert saved["goal"] == "아틀라스 지도 매핑 및 사냥 (은신처에서 지도장치 열기)"
    assert isinstance(saved["updated_at"], float)

    assert play_goal.load_play_goal(tmp_path) == saved["goal"]
    rec = play_goal.load_play_goal_record(tmp_path)
    assert rec["goal"] == saved["goal"]
    assert rec["updated_at"] == saved["updated_at"]


def test_save_play_goal_overwrites_cleanly(tmp_path):
    play_goal.save_play_goal("첫 번째 목표", tmp_path)
    play_goal.save_play_goal("두 번째 목표", tmp_path)
    assert play_goal.load_play_goal(tmp_path) == "두 번째 목표"
    assert not (tmp_path / "ai_play_goal.tmp").exists()
