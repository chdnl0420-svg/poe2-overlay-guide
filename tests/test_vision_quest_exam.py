import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from play_runtime import poe2_quest_goal_matcher as goals
from play_runtime import vision_exam, vision_exam_v2
from play_runtime import vision_quest_exam as vqe
from quest_tracker_ocr import crop_quest_tracker_region


def _make_recording_frame(path: Path, brightness: int = 80) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((576, 960, 3), brightness, dtype=np.uint8)
    cv2.rectangle(img, (650, 120), (940, 360), (40, 45, 50), -1)
    cv2.putText(img, "QUEST", (700, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 200, 120), 2)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    raw = buf.tobytes()
    path.write_bytes(raw)
    return raw


def test_zone_graph_preserves_walkable_links_and_multi_hop_routes():
    knowledge = vqe.load_zone_knowledge()
    graph = knowledge["graph"]

    for start, target in (
        ("지구라트 야영지", "아자크 습지대"),
        ("독액 지하실", "오물의 정점"),
        ("독액 지하실", "아자크 습지대"),
        ("물에 잠긴 도시", "마틀란 수로"),
    ):
        expected_hop = goals._hop(start, target)
        route = vqe.compute_next_hop(start, target, knowledge)
        assert route["reachable"] is True
        assert route["on_target"] is False
        assert route["next_hop"] == expected_hop
        assert route["shortest_path"][0] == start
        assert route["shortest_path"][-1] == target

    act1 = vqe.compute_next_hop("클리어펠 야영지", "으스스한 덩굴", knowledge)
    assert act1["reachable"] is True
    assert act1["next_hop"] == "클리어펠"
    assert act1["shortest_path"] == ["클리어펠 야영지", "클리어펠", "그렐우드", "으스스한 덩굴"]

    same = vqe.compute_next_hop("밀림 유적", "밀림 유적", knowledge)
    assert same["reachable"] is True
    assert same["on_target"] is True
    assert same["next_hop"] is None
    assert same["shortest_path"] == ["밀림 유적"]


def test_splits_are_disjoint_and_exam_manifest_is_deterministic():
    knowledge = vqe.load_zone_knowledge()
    splits_a = vqe.build_datasets(knowledge, seed=42)
    splits_b = vqe.build_datasets(knowledge, seed=42)

    train_texts = {ex["text"] for ex in splits_a["train"]}
    val_texts = {ex["text"] for ex in splits_a["val"]}
    exam_texts = {ex["text"] for ex in splits_a["heldout_exam"]}
    rendered_texts = {ex["text"] for ex in splits_a["rendered_ocr_exam"]}

    assert len(train_texts) >= 200
    assert len(exam_texts) >= 40
    assert len(rendered_texts) >= 10
    assert train_texts.isdisjoint(exam_texts)
    assert val_texts.isdisjoint(exam_texts)
    assert train_texts.isdisjoint(rendered_texts)
    assert any(ex["abstain"] for ex in splits_a["heldout_exam"])
    assert any(not ex["abstain"] for ex in splits_a["heldout_exam"])

    id_a = vqe.compute_exam_id(splits_a["heldout_exam"], splits_a["rendered_ocr_exam"])
    id_b = vqe.compute_exam_id(splits_b["heldout_exam"], splits_b["rendered_ocr_exam"])
    assert id_a == id_b


def test_excludes_fixed_vision_exam_heldouts_from_discovered_recordings(tmp_path):
    root = tmp_path / "training"
    held_session = root / "sessions" / "held_sess"
    train_session = root / "sessions" / "train_sess"
    held_bytes = _make_recording_frame(held_session / "frames" / "0001.jpg", brightness=70)
    (held_session / "manifest.jsonl").write_text(
        json.dumps({"t": 1.0, "actions": ["dodge"], "frame": "frames/0001.jpg"}) + "\n",
        encoding="utf-8",
    )
    vision_exam.ensure(
        root,
        {"validation_sessions": ["held_sess"], "validation_frames": 1, "train_sessions": ["train_sess"]},
    )

    _make_recording_frame(train_session / "frames" / "0001.jpg", brightness=95)
    (train_session / "frames" / "dup_held.jpg").write_bytes(held_bytes)
    (train_session / "manifest.jsonl").write_text(
        json.dumps({"t": 1.0, "actions": [], "frame": "frames/0001.jpg"}) + "\n"
        + json.dumps({"t": 2.0, "actions": [], "frame": "frames/dup_held.jpg"}) + "\n",
        encoding="utf-8",
    )

    fr_clip = root / "flight_recorder" / "clip_001"
    _make_recording_frame(fr_clip / "0001_raw.jpg", brightness=110)
    (fr_clip / "frames.jsonl").write_text(
        json.dumps({"frame_ts": 100.0, "rawFile": "0001_raw.jpg", "zone": "밀림 유적"}) + "\n",
        encoding="utf-8",
    )

    inventory = vqe.discover_real_recordings(root)
    held_hash = hashlib.sha256(held_bytes).hexdigest()

    assert held_hash in inventory["excluded_hashes"]
    assert inventory["excluded_frame_count"] >= 2
    discovered_hashes = {item["sha256"] for item in inventory["eligible_frames"]}
    assert held_hash not in discovered_hashes
    assert all(item["source_name"] != "held_sess" for item in inventory["eligible_frames"])
    assert any(item["source_kind"] == "flight_recorder" for item in inventory["eligible_frames"])
    assert any(item["source_kind"] == "sessions" for item in inventory["eligible_frames"])
    assert inventory["labeled_frame_count"] == 0


def test_render_quest_tracker_frame_and_local_winrt_ocr_readability():
    frame = vqe.render_quest_tracker_frame(
        title="부족의 복수",
        objective="아자크 습지대(으)로 이동하기",
        seed=11,
        resolution=(1280, 720),
    )
    assert frame.shape == (720, 1280, 3)
    crop = crop_quest_tracker_region(frame)
    assert crop is not None and crop.size > 0

    ocr = goals.PersistentWinRtOcr("ko")
    try:
        lines = ocr.recognize_bgr(crop, upscale=2.0)
    finally:
        ocr.close()

    joined = " ".join(r["text"] for r in lines)
    assert "습지" in joined or "아자" in joined or "이동" in joined


def test_train_save_reload_abstain_and_run_interface(tmp_path):
    root = tmp_path / "recordings"
    fr_clip = root / "flight_recorder" / "clip_a"
    _make_recording_frame(fr_clip / "0001_raw.jpg", brightness=90)
    (fr_clip / "frames.jsonl").write_text(
        json.dumps({"frame_ts": 10.0, "rawFile": "0001_raw.jpg", "zone": "지구라트 야영지"}) + "\n",
        encoding="utf-8",
    )

    out = tmp_path / "out"

    def fake_ocr(crop: np.ndarray):
        return [{"text": "아자크 습지대(으)로 이동하기", "x": 20, "y": 40, "w": 180, "h": 18}]

    summary = vqe.run(
        root=root,
        out=out,
        device="cpu",
        epochs=14,
        ocr_fn=fake_ocr,
        rendered_exam_limit=8,
        real_ocr_limit=2,
    )

    encoded = json.dumps(summary, ensure_ascii=False, allow_nan=False)
    assert encoded
    assert (out / "model.pt").is_file()
    assert (out / "report.json").is_file()
    assert (out / "exam_manifest.json").is_file()

    assert summary["status"] == "ok"
    assert summary["leakage_check"]["train_exam_overlap"] == 0
    assert summary["heldout_text_exam"]["source"] == "synthetic_guide_and_ocr_text_heldout"
    assert summary["heldout_text_exam"]["neural"]["destination_top1_acc"] >= 0.70
    assert summary["heldout_text_exam"]["neural"]["abstain_f1"] >= 0.70
    assert summary["heldout_text_exam"]["neural"]["next_hop_acc"] >= 0.70
    assert summary["synthetic_rendered_ocr_exam"]["source"] == "synthetic_rendered_ocr"
    assert summary["synthetic_rendered_ocr_exam"]["total"] == 8
    assert summary["real_recordings"]["labeled_eval_available"] is False
    assert summary["real_recordings"]["unlabeled_inference_samples"]

    loaded = vqe.load_checkpoint(out / "model.pt", device="cpu")
    pred_noisy = vqe.predict_objective(
        loaded,
        "• 이자그 습지다(으)로 이동화기",
        current_area="지구라트 야영지",
    )
    assert pred_noisy["abstained"] is False
    assert pred_noisy["predicted_destination"] == "아자크 습지대"
    assert pred_noisy["next_hop"] == "밀림 유적"

    pred_abstain = vqe.predict_objective(
        loaded,
        "93 하디가",
        current_area="지구라트 야영지",
    )
    assert pred_abstain["abstained"] is True
    assert pred_abstain["predicted_destination"] is None
    assert pred_abstain["next_hop"] is None

    pred_title = vqe.predict_objective(
        loaded,
        "바알의 유산",
        current_area="밀림 유적",
    )
    assert pred_title["abstained"] is True
    assert pred_title["predicted_destination"] is None


def test_cli_runs_end_to_end(tmp_path):
    root = tmp_path / "empty_root"
    root.mkdir()
    out = tmp_path / "cli_out"
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "play_runtime.vision_quest_exam",
            "--root",
            str(root),
            "--out",
            str(out),
            "--device",
            "cpu",
            "--epochs",
            "8",
            "--rendered-limit",
            "4",
            "--real-limit",
            "0",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["status"] == "ok"
    assert (out / "model.pt").is_file()
    assert (out / "report.json").is_file()
