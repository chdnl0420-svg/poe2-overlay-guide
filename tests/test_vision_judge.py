import hashlib
import json
import threading
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from play_runtime import vision_judge as judge


@pytest.fixture
def batch(tmp_path):
    folder = tmp_path / "vision_pending" / "sample"
    (folder / "frames").mkdir(parents=True)
    for marker in ("vision_auto.enabled", "vision_judge.enabled"):
        (tmp_path / marker).touch()
    (folder / "closed.flag").touch()
    rows = []
    for i in range(7):
        frame = np.full((576, 960, 3), 80 + i * 10, np.uint8)
        frame[240:, :448] = 0
        frame[494:549, 869:922] = (240, 10, 10)
        frame[-20::2, 448:652] = 255
        path = f"frames/frame_{i:08d}.jpg"
        (folder / path).write_bytes(cv2.imencode(".jpg", frame)[1].tobytes())
        if i:
            rows.append(json.dumps(dict(frame=prev, after=path, t=i * 5, segment=1,
                                        actions=["move_up"], cursor=None)))
        prev = path
    (folder / "manifest.jsonl").write_text("\n".join(rows))
    with patch.object(judge.boss_review, "api_key", return_value="mock"), \
            patch.object(judge, "_panel", return_value=False), \
            patch.object(judge, "_request") as request:
        yield tmp_path, folder, request


def run(root):
    return judge.judge_pending(root, threading.Event(), lambda _: None)


def test_live_combat_judge_masks_frames_and_returns_one_bounded_reward(batch):
    root, folder, request = batch
    first, second = [cv2.imread(str(folder / f"frames/frame_{i:08d}.jpg")) for i in (0, 1)]
    first[260:330, :300] = 248
    entered, release = threading.Event(), threading.Event()
    def respond(key, category, images, usage):
        entered.set()
        assert release.wait(3)
        usage.update(input_tokens=500, output_tokens=20, cached_input_tokens=0)
        return "success", 2, "walk"
    request.side_effect = respond
    live = judge.LiveCombatJudge(root)
    try:
        assert live.submit("one", "move up", first, second)
        assert entered.wait(2)
        assert live.collect() == []
        assert not live.submit("two", "attack", first, second)
        release.set()
        assert wait_result(live) == [("one", pytest.approx(2/3))]
        assert live.collect() == []
        assert live.submit("one", "move up", first, second)
        assert live.collect() == []
        request.assert_called_once()
        for jpg in request.call_args.args[2]:
            image = cv2.imdecode(np.frombuffer(jpg, np.uint8), 1)
            assert not image[:, :432].any() and not image[:, 720:].any() and image[300, 500].any()
        state = json.loads((root / "vision_judge.json").read_text())
        assert list(state["days"].values()) == [1]
        assert next(iter(state["review_outcomes"].values()))["live"]["score_ready"]==1
        assert list(state["live_token_usage"].values()) == [dict(input_tokens=500, output_tokens=20, cached_input_tokens=0)]
    finally:
        release.set()
        live.close()


def wait_result(live):
    from time import monotonic, sleep
    end = monotonic() + 3
    while monotonic() < end:
        rows = live.collect()
        if rows:
            return rows
        sleep(.005)
    pytest.fail("No judge result")


def test_live_combat_judge_discards_late_response_and_blocks_overlapping_upload(batch):
    root, folder, request = batch
    first, second = [cv2.imread(str(folder / f"frames/frame_{i:08d}.jpg")) for i in (0, 1)]
    entered, release = threading.Event(), threading.Event()
    def respond(*_):
        entered.set()
        assert release.wait(2)
        return "success", 3, "walk"
    request.side_effect = respond
    live = judge.LiveCombatJudge(root)
    try:
        assert live.submit("late", "move up", first, second) and entered.wait(1)
        with patch.object(judge.time, "monotonic", return_value=live.deadline+.01):
            assert live.collect() == [("late", None)]
            assert live.collect() == []
            assert not live.submit("other", "move up", first, second)
            release.set()
            assert live.future.result(2) is None
            assert live.collect() == []
        request.assert_called_once()
    finally:
        release.set()
        live.close()


def test_judge_uses_only_numeric_observations_for_comparable_offense_bars():
    mask = np.zeros((5,10),bool)
    mask[:,:4] = True
    after = mask.copy()
    after[0,0] = False
    a = (395,13,11), mask, 169
    b = (395,13,11), after, 104
    for action in ("attack","skill"):
        note = judge._action_evidence(action,a,b)
        assert note.startswith(action+"\n") and "169 px" in note and "104 px" in note
        assert "5.3%" in note and "395" not in note and "True" not in note
        for missing in (None, ((412,13,11),mask,43), (b[0],mask[:3],90), (b[0],mask & False,62)):
            assert judge._action_evidence(action,a,missing) == action
    assert judge._action_evidence("move left",a,b) == "move left"


def test_live_request_uses_structured_private_image_pair_and_extracts_usage():
    from io import BytesIO
    message = dict(type="message", status="completed", role="assistant",
                   content=[dict(type="output_text", text=json.dumps(dict(outcome="unknown", strength=1, evasion="none")))])
    reply = dict(status="completed", output=[dict(type="reasoning"), message],
                 usage=dict(input_tokens=832, output_tokens=26, input_tokens_details=dict(cached_tokens=30)))
    usage = {}
    with patch.object(judge.urllib.request, "build_opener") as mocked:
        mocked.return_value.open.return_value = BytesIO(json.dumps(reply).encode())
        assert judge._request("mock", "attack", [b"before", b"after"], usage) == ("unknown", 1, "none")
        body = json.loads(mocked.return_value.open.call_args.args[0].data)
    assert body["model"] == "gpt-6-luna" and body["store"] is False
    assert body["max_output_tokens"] == 1024
    assert body["text"]["format"]["strict"]
    assert [part["type"] for part in body["input"][0]["content"]] == ["input_text", "input_image", "input_image"]
    assert usage == dict(input_tokens=832, output_tokens=26, cached_input_tokens=30)


def test_live_combat_budget_stops_at_ten_thousand_including_other_judgments(batch):
    root,folder,request = batch
    ledger=root / "vision_judge.json"
    day=judge.datetime.date.today().isoformat()
    ledger.write_text(json.dumps(dict(days={day:9999},live_days={day:9899},seen={},done={})))
    first,second = [cv2.imread(str(folder / f"frames/frame_{i:08d}.jpg")) for i in (0,1)]
    request.return_value=("unknown",1,"none")
    live=judge.LiveCombatJudge(root)
    try:
        assert live.submit("one","attack",first,second)
        assert wait_result(live)==[("one",None)]
        assert json.loads(ledger.read_text())["days"][day]==10000
        assert live.submit("two","attack",second,first)
        assert wait_result(live)==[("two",None)]
        request.assert_called_once()
    finally:
        live.close()


@pytest.mark.parametrize("reason", ["daily", "consent", "timeout", "unknown", "identical", "missing"])
def test_live_combat_judge_falls_back_without_unnecessary_upload(batch, reason):
    root, folder, request = batch
    first, second = [cv2.imread(str(folder / f"frames/frame_{i:08d}.jpg")) for i in (0, 1)]
    if reason == "daily":
        (root / "vision_judge.json").write_text(json.dumps(dict(
            days={judge.datetime.date.today().isoformat():10000}, seen={}, done={})))
    elif reason == "consent":
        (root / "vision_judge.enabled").unlink()
    elif reason == "timeout":
        request.side_effect = TimeoutError
    elif reason == "unknown":
        request.return_value = ("unknown", 1, "none")
    elif reason == "identical":
        second = first.copy()
    else:
        second = None
    live = judge.LiveCombatJudge(root)
    try:
        if live.submit("sample", "attack", first, second):
            assert wait_result(live) == [("sample", None)]
        assert request.call_count == int(reason in ("timeout", "unknown"))
        assert live.collect() == []
    finally:
        live.close()


def test_saved_response_audit_distinguishes_model_abstention_and_local_rejection(batch,monkeypatch):
    root,_,request=batch
    monkeypatch.setattr(judge,"_TOTAL_DAILY",3)
    request.side_effect=[("unknown",1,"none"),("success",1,"none"),("success",1,"walk")]
    counts=run(root)
    assert counts["judged"]==3 and counts["accepted"]==1
    ledger=root/"vision_judge.json"
    state=json.loads(ledger.read_bytes())
    day=next(iter(state["review_outcomes"]))
    results=state["review_outcomes"][day]["saved"]
    assert results["model_unknown"]==results["validation_rejected"]==results["score_ready"]==1
    assert results["last_response_at"]>0 and "live" not in state["review_outcomes"][day]
    assert not run(root)["judged"] and request.call_count==3
    assert json.loads(ledger.read_bytes())["review_outcomes"]==state["review_outcomes"]


@pytest.mark.parametrize("result",["model_unknown","validation_rejected","late_or_stopped"])
def test_live_response_audit_never_counts_a_failed_review_as_a_score(batch,result):
    root,folder,request=batch
    def respond(*args):
        if result=="late_or_stopped":
            (root/"vision_judge.enabled").unlink()
        return ("unknown" if result=="model_unknown" else "success",1,"none")
    request.side_effect=respond
    before,after=[cv2.imread(str(folder / f"frames/frame_{i:08d}.jpg")) for i in (0,1)]
    live=judge.LiveCombatJudge(root)
    try:
        assert live.submit("sample","attack",before,after)
        assert wait_result(live)==[("sample",None)]
        book=json.loads((root/"vision_judge.json").read_bytes())
        stats=next(iter(book["review_outcomes"].values()))["live"]
        assert stats[result]==1 and "score_ready" not in stats
        request.assert_called_once()
    finally:
        live.close()


def test_corrupt_diagnostic_does_not_interrupt_verification(batch):
    root,_,request=batch
    ledger=root/"vision_judge.json"
    ledger.write_text(json.dumps(dict(days={},done={},seen={},review_outcomes=None)))
    request.return_value=("unknown",1,"none")
    assert run(root)["judged"]==5
    assert request.call_count==5
    assert next(iter(json.loads(ledger.read_bytes())["review_outcomes"].values()))["saved"]["model_unknown"]==5


def test_review_clock_uses_receipt_day_without_moving_the_request_charge(batch,monkeypatch):
    root,_,request=batch
    today=judge.datetime.date.today()
    tomorrow=today+judge.datetime.timedelta(days=1)
    at=judge.datetime.datetime.combine(tomorrow,judge.datetime.time(0,0,1)).timestamp()
    monkeypatch.setattr(judge,"_TOTAL_DAILY",1)
    def reply(*args):
        monkeypatch.setattr(judge.time,"time",lambda:at)
        return "unknown",1,"none"
    request.side_effect=reply
    assert run(root)["judged"]==1
    state=json.loads((root/"vision_judge.json").read_bytes())
    assert state["days"]=={today.isoformat():1}
    assert state["review_outcomes"]=={tomorrow.isoformat():{"saved":{"model_unknown":1,"last_response_at":at}}}


@pytest.mark.parametrize("kind",["attack","strafing","stationary","wrong_way","unconfirmed","no_drop","switched","contradiction","seen","no_cursor","pending_attack","support","resume_approved","repeated_pair","stale_pending"])
def test_saved_compact_bar_measures_the_same_target_and_verified_strafing(batch,monkeypatch,kind):
    from play_runtime import vision_io_core
    root,folder,request=batch
    before,after=["frames/frame_%08d.jpg"%i for i in (0,1)]
    for name,w in [(before,126),(after,126 if kind=="no_drop" else 99)]:
        frame=cv2.imread(str(folder/name))
        frame[9:24,395:565]=20
        frame[11,395:565]=190
        frame[13:24,395:395+w]=(15,20,150)
        start=466 if kind=="switched" and name==after else 430
        frame[16:21,start:start+40]=208
        assert cv2.imwrite(str(folder/name),frame,[cv2.IMWRITE_JPEG_QUALITY,96])
    keys=["mouse_right"] if kind=="attack" else ["move_left","mouse_right"]
    row=dict(frame=before,after=after,segment=1,t=1.,actions=keys,cursor=[.5,.35],right_slot=None)
    if kind=="no_cursor":
        row["cursor"]=None
    if kind=="support":
        from play_runtime import skill_bar
        row["right_slot"]=5
        monkeypatch.setattr(skill_bar,"identify",lambda *_:"Barrage")
    rows=[row]
    if kind=="repeated_pair":
        rows.append(dict(row,t=8.,cursor=None))
    (folder/"manifest.jsonl").write_text("\n".join(map(json.dumps,rows)))
    if kind in ("seen","pending_attack","stale_pending"):
        images=[judge._jpeg(judge._image(folder,name)[1]) for name in (before,after)]
        digest=hashlib.sha256(judge._category(row).encode()+b"".join(images)).hexdigest()
        ledger=dict(days={},done={},seen={digest:True})
        if kind in ("pending_attack","stale_pending"):
            attack=hashlib.sha256(b"attack"+b"".join(images)).hexdigest()
            ledger=dict(days={},done={},seen={},votes={attack:[-.5,None]})
            if kind=="stale_pending":
                ledger["reward_guard"]=dict(v=1,last_t=1.,last_emitted_t=1.)
        (root/"vision_judge.json").write_text(json.dumps(ledger))
    dx=0 if kind=="stationary" else -12 if kind=="wrong_way" else 12
    monkeypatch.setattr(vision_io_core,"estimate_background_shift_vec",lambda a,b:(dx,0,abs(dx)))
    verdict={"unconfirmed":"unknown","contradiction":"failure"}.get(kind,"success")
    request.return_value=(verdict,2,"none")
    if kind=="repeated_pair":
        request.side_effect=[("success",2,"none"),("success",2,"walk")]
    if kind=="resume_approved":
        marker=root/"vision_judge.enabled"
        def pause(*args):
            marker.unlink()
            return request.return_value
        request.side_effect=pause
        assert run(root)["accepted"]==0
        marker.touch()
    counts=run(root)
    if kind in ("seen","pending_attack","stale_pending"):
        assert not request.called
        if kind=="stale_pending":
            assert not counts["pending"]
        assert counts["accepted"]==0
        return
    assert request.call_count==1
    if kind in ("attack","strafing","resume_approved","repeated_pair"):
        assert counts["accepted"]==1
        assert "before 126 px, after 99 px" in request.call_args.args[1]
        saved=json.loads((root/"vision_feedback/api_sample/manifest.jsonl").read_bytes())
        assert saved["actions"]==keys and 0<saved["reward"]<=1
    else:
        assert not counts["accepted"] and not (root/"vision_feedback").exists()


def test_evasion_votes(batch):
    root, folder, request = batch
    path = folder / "manifest.jsonl"
    actions = [["move_left", "attack"], ["dodge"], ["skill_6"], ["mouse_right"],
               ["move_right"]]
    rows = [dict(json.loads(line), actions=keys, right_slot=7)
            for line, keys in zip(path.read_text().splitlines(), actions)]
    path.write_text("\n".join(map(json.dumps, rows)))
    request.side_effect = [("success", 2, "walk"), ("failure", 3, "roll"),
                           ("success", 3, "escape_shot"), ("unknown", 1, "none"),
                           ("success", 1, "none")]
    with patch("play_runtime.skill_bar.identify", return_value="Escape_Shot") as identify:
        assert run(root)["accepted"] == 3
        assert [c.args[1] for c in identify.call_args_list] == [6, 7]
    saved = root / "vision_feedback/api_sample/manifest.jsonl"
    records = list(map(json.loads, saved.read_text().splitlines()))
    assert [r["actions"] for r in records] == [["move_left"], ["dodge"], ["skill_6"]]
    assert "attack" not in records[0]["actions"]
    assert [r["evasion"] for r in records] == ["walk", "roll", "escape_shot"]
    assert records[0]["reward"] == pytest.approx(2 / 3)
    assert records[1]["reward"] == -1
    assert records[2]["reward"] == 1


def test_error_quarantine(batch):
    root, _, request = batch
    request.side_effect = TimeoutError
    # Keep the quarantine day fixed while advancing past the first 30s backoff.
    today = judge.datetime.date.today()
    with patch.object(judge, "datetime") as calendar, patch.object(judge, "time") as clock:
        calendar.date.today.return_value = today
        calendar.date.fromtimestamp.return_value = today
        clock.time.return_value = 1000
        assert run(root)["failed"] == 1
        assert run(root)["pending"] == 6
        request.assert_called_once()
        request.side_effect = None
        request.return_value = ("unknown", 1, "none")
        clock.time.return_value += 31
        assert run(root)["pending"] == 1
    assert request.call_args_list[0] not in request.call_args_list[1:]


@pytest.mark.parametrize("extra", [True, False])
def test_generated_only_after_commit(batch, extra):
    from play_runtime.vision_feedback import Feedback
    root, source, request = batch
    writer = Feedback(root, None)
    writer.close()
    folder = writer.folder
    (folder / "frames").mkdir(parents=True)
    row = json.loads((source / "manifest.jsonl").read_text().splitlines()[0])
    source.rename(root / "human")
    for key in ("frame", "after"):
        data = (root / "human" / row[key]).read_bytes()
        row[key] = f"frames/{key}_00000000.jpg"
        (folder / row[key]).write_bytes(data)
        writer.hashes[row[key][7:]] = hashlib.sha256(data).hexdigest()
    (folder / "manifest.jsonl").write_text(json.dumps(row))
    writer.count = 1
    writer._rotate()
    if extra:
        (folder / "labels.json").touch()
    request.return_value = ("success", 3, "walk")
    with patch.object(judge, "_publish", side_effect=OSError):
        assert run(root)["failed"] == 1
    assert (folder / row["after"]).exists()
    run(root)
    request.assert_called_once()
    assert (folder / row["after"]).exists() == extra
    assert (folder / "manifest.jsonl").exists()
    assert (root / "vision_feedback" / ("api_" + folder.name) / row["frame"]).exists()


def test_votes_and_cache(batch):
    root, _, request = batch
    request.side_effect = [("success", 3, "walk"), ("failure", 2, "walk")] + [("unknown", 1, "none")] * 4
    assert run(root) == dict(judged=5, accepted=2, unknown=3, failed=0, pending=1)
    assert run(root)["unknown"] == 1
    assert run(root)["judged"] == 0
    rows = (root / "vision_feedback/api_sample/manifest.jsonl").read_text().splitlines()
    assert [json.loads(line)["reward"] for line in rows] == [1, -2/3]
    image = cv2.imdecode(np.frombuffer(request.call_args.args[-1][0], np.uint8), 1)
    assert not image[:, :432].any() and not image[:, 720:].any()
    assert image[300, 500].any()


def test_closed_consent_and_errors(batch):
    root, folder, request = batch
    for marker in (folder / "closed.flag", root / "vision_auto.enabled",
                   root / "vision_judge.enabled"):
        marker.unlink()
        run(root)
        marker.touch()
    request.assert_not_called()
    request.side_effect = OSError("secret")
    assert run(root)["failed"] == 1
    request.assert_called_once()
    assert not (root / "vision_feedback").exists()


def test_saved_grading_uses_capture_time_instead_of_random_folder_order(batch):
    root,folder,request=batch
    manifest=folder/"manifest.jsonl"
    lines=manifest.read_bytes().splitlines()
    late=root/"vision_pending"/"first_alphabetically"
    import shutil
    shutil.copytree(folder,late)
    (late/"manifest.jsonl").write_bytes(b"\n".join(lines[3:]))
    manifest.write_bytes(b"\n".join(lines[:3]))
    request.return_value=("success",1,"walk")
    assert run(root)["accepted"]==5
    assert run(root)["accepted"]==1
    assert request.call_count==6


def test_previously_passed_capture_time_does_not_spend_or_discard_old_pairs(batch):
    root,folder,request=batch
    ledger=root/"vision_judge.json"
    ledger.write_text(json.dumps(dict(days={},seen={},done={},reward_guard=dict(v=1,last_t=20.,last_emitted_t=20.))))
    request.return_value=("success",1,"walk")
    assert run(root)["accepted"]==2
    assert run(root)["judged"]==0
    assert request.call_count==2
    assert len(json.loads(ledger.read_bytes())["done"])==2
    assert (folder/"frames/frame_00000000.jpg").is_file()


@pytest.mark.parametrize("stop",[False,True])
def test_older_frames_are_preserved_even_with_a_different_cached_vote(batch,stop):
    root,folder,request=batch
    ledger=root/"vision_judge.json"
    ledger.write_text(json.dumps(dict(days={},seen={},done={},votes={"different":[.2,"walk"]},
                                     reward_guard=dict(v=1,last_t=40.,last_emitted_t=40.))))
    manifest=folder/"manifest.jsonl"
    lines=manifest.read_text().splitlines()
    manifest.write_text("\n".join(lines[:-2]+[json.dumps(dict(json.loads(s),t=40.)) for s in lines[-2:]]))
    (folder/"frames/frame_00000000.jpg").unlink()
    (folder/"frames/frame_00000001.jpg").write_bytes(b"broken")
    if stop:
        (root/"vision_stopped.json").touch()
    result=run(root)
    assert result["pending"]==result["failed"]==result["judged"]==0
    assert not json.loads(ledger.read_bytes())["done"]
    request.assert_not_called()


def test_saved_pairs_use_the_rest_of_the_shared_budget(batch):
    root, _, request = batch
    day=judge.datetime.date.today().isoformat()
    ledger=root/"vision_judge.json"
    ledger.write_text(json.dumps(dict(days={day:9999},live_days={day:9899},seen={},done={})))
    request.return_value=("unknown",1,"none")
    assert run(root)["judged"]==1
    assert run(root)["judged"]==0
    assert json.loads(ledger.read_bytes())["days"][day]==10000
    request.assert_called_once()


def test_saved_pairs_skip_retired_files_and_prior_local_results(batch):
    root,folder,request=batch
    request.return_value=("unknown",1,"none")
    lines=(folder/"manifest.jsonl").read_bytes().splitlines()
    done={hashlib.sha256(folder.name.encode()+b"\0"+line).hexdigest():True for line in lines[:2]}
    (root/"vision_local_judge.json").write_text(json.dumps(dict(done=done)))
    (folder/"frames"/"frame_00000000.jpg").unlink()
    assert run(root)==dict(judged=4,accepted=0,unknown=4,failed=0,pending=0)
    assert request.call_count==4
    assert run(root)["failed"]==0


@pytest.mark.parametrize("cause",["leave","live_retry"])
def test_background_grading_yields_to_gameplay_without_overlapping(batch,cause):
    root,_,request=batch
    first,release=threading.Event(),threading.Event()
    def answer(*args):
        first.set()
        assert release.wait(3)
        return "unknown",1,"none"
    request.side_effect=answer
    live=judge.LiveCombatJudge(root)
    try:
        live.poll_saved(False)
        assert live.saved is None
        live.poll_saved(True)
        assert first.wait(3)
        original=live.saved
        live.poll_saved(True)
        assert live.saved is original
        if cause=="leave":
            live.poll_saved(False)
        else:
            live.retry=judge.time.monotonic()+15.
            frame=np.zeros((576,960,3),np.uint8)
            assert not live.submit("retrying","attack",frame,frame.copy())
        release.set()
        assert original.result(timeout=4)["judged"]==1
        live.poll_saved(True)
        assert live.saved is original
        request.assert_called_once()
    finally:
        release.set()
        live.close()


@pytest.mark.parametrize("stop", ["vision_stopped.json", "vision_auto.enabled", "vision_judge.enabled"])
def test_saved_grading_respects_manual_stop_and_disabled_consent(batch,stop):
    root,_,request=batch
    if stop=="vision_stopped.json":
        (root/stop).write_text('{"pending":["sample"]}')
    else:
        (root/stop).unlink()
    live=judge.LiveCombatJudge(root)
    try:
        live.poll_saved(True)
        live.saved.result(timeout=3)
        request.assert_not_called()
    finally:
        live.close()


def test_live_priority_interrupts_saved_batch_and_uses_the_same_daily_counter(batch):
    root,folder,request=batch
    before,after=[cv2.imread(str(folder / f"frames/frame_{i:08d}.jpg")) for i in (0,1)]
    started,release=threading.Event(),threading.Event()
    def respond(key,category,images,usage=None):
        if usage is None:
            started.set()
            assert release.wait(4)
        return "unknown",1,"none"
    request.side_effect=respond
    live=judge.LiveCombatJudge(root)
    try:
        live.poll_saved(True)
        assert started.wait(3)
        assert live.submit("shot","attack",before,after)
        release.set()
        assert wait_result(live)==[("shot",None)]
        assert live.saved.result()["judged"]==1
        ledger=json.loads((root/"vision_judge.json").read_bytes())
        day=judge.datetime.date.today().isoformat()
        assert ledger["days"][day]==2 and ledger["live_days"][day]==1
        assert request.call_count==2
    finally:
        release.set()
        live.close()


@pytest.mark.parametrize("data", ["malformed", "{}", '{"done":null}'])
def test_unreadable_local_receipt_defers_upload_until_repaired(batch,data):
    root,_,request=batch
    state=root/"vision_local_judge.json"
    state.write_text(data)
    assert run(root)["failed"]==1
    request.assert_not_called()
    diag=json.loads((root/"vision_judge.json").read_bytes())["diagnostics"]
    assert diag["last_local_validation"]=="local_ledger"
    state.write_text('{"done":{}}')
    request.return_value=("unknown",1,"none")
    assert run(root)["judged"]==5


def test_stop_during_preparation_does_not_reserve_saved_quota(batch):
    root,_,request=batch
    def pause():
        (root/"vision_stopped.json").write_text('{"pending":["sample"]}')
        return "mock"
    with patch.object(judge.boss_review,"api_key",side_effect=pause):
        assert run(root)["pending"]==6
    request.assert_not_called()
    ledger=root/"vision_judge.json"
    assert not ledger.exists() or not json.loads(ledger.read_bytes())["days"]


def test_saved_grading_rechecks_stop_before_sending_another_pair(batch):
    root,_,request=batch
    def stop(*args):
        (root/"vision_stopped.json").write_text('{"pending":["sample"]}')
        return "unknown",1,"none"
    request.side_effect=stop
    assert run(root)["judged"]==1
    request.assert_called_once()


def test_saved_grading_waits_for_live_retry_without_an_existing_job(batch):
    root,_,request=batch
    live=judge.LiveCombatJudge(root)
    try:
        live.retry=judge.time.monotonic()+15.
        live.poll_saved(True)
        assert live.saved is None
        request.assert_not_called()
    finally:
        live.close()


def test_daily_limit(batch, monkeypatch):
    root, _, request = batch
    monkeypatch.setattr(judge, "_TOTAL_DAILY", 2)
    request.return_value = ("unknown", 1, "none")
    assert run(root)["pending"] == run(root)["pending"] == 4
    assert request.call_count == 2


def test_no_key_or_invalid_response(batch):
    root, _, request = batch
    with patch.object(judge.boss_review, "api_key", return_value=""):
        assert run(root)["pending"] == 6
    request.assert_not_called()
    request.return_value = ("success", True, "walk")
    assert run(root)["failed"] == 1
    request.assert_called_once()
    assert not (root / "vision_feedback").exists()


def test_ui_veto(batch):
    root, _, request = batch
    with patch.object(judge, "_panel", return_value=True):
        assert run(root)["failed"] == 6
    request.assert_not_called()


def test_unmasked_and_traversal(batch):
    root, folder, request = batch
    manifest = folder / "manifest.jsonl"
    row = json.loads(manifest.read_text().splitlines()[0])
    (folder / row["after"]).write_bytes(cv2.imencode(
        ".jpg", np.full((576, 960, 3), 150, np.uint8))[1].tobytes())
    manifest.write_text(json.dumps(row) + "\n" + json.dumps(dict(row, frame="../a.jpg")))
    run(root)
    request.assert_not_called()


def test_old_unverified_evasion_produces_no_reward(batch):
    root, folder, request = batch
    path = folder / "manifest.jsonl"
    actions = [["move_left", "attack"], ["dodge"], ["move_up"], ["dodge"]]
    rows = [dict(json.loads(line), actions=keys)
            for line, keys in zip(path.read_text().splitlines(), actions)]
    path.write_text("\n".join(map(json.dumps, rows)))
    request.side_effect = [
        ("success", 3, "none"),
        ("failure", 2, "walk"),
        ("success", 3),
        ("failure", 2),
    ]
    res = run(root)
    assert res["accepted"] == 0
    assert res["unknown"] >= 2
    assert not (root / "vision_feedback").exists()


def test_cooldown_spam_produces_no_reward(batch):
    root, folder, request = batch
    path = folder / "manifest.jsonl"
    specs = [
        (1.0, ["move_up"]),
        (2.0, ["dodge"]),
        (3.0, ["move_left", "attack"]),
        (3.5, ["dodge"]),
        (4.5, ["move_right"]),
    ]
    rows = [dict(json.loads(line), t=t, actions=keys)
            for line, (t, keys) in zip(path.read_text().splitlines(), specs)]
    path.write_text("\n".join(map(json.dumps, rows)))
    request.side_effect = [
        ("success", 3, "walk"),
        ("success", 3, "roll"),
        ("success", 3, "walk"),
        ("failure", 2, "roll"),
        ("failure", 3, "walk"),
    ]
    res = run(root)
    assert res == dict(judged=5, accepted=2, unknown=3, failed=0, pending=0)
    saved = root / "vision_feedback/api_sample/manifest.jsonl"
    records = list(map(json.loads, saved.read_text().splitlines()))
    assert [r["t"] for r in records] == [1.0, 3.5]
    assert [r["actions"] for r in records] == [["move_up"], ["dodge"]]
    assert [r["reward"] for r in records] == [1, -2 / 3]
