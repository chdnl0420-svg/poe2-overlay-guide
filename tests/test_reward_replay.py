import json
import sys
from datetime import datetime, timezone

from tools import poe2_reward_replay as replay


def log(root, logfile, t, event, **fields):
    stamp = datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="milliseconds")
    row = dict(time=stamp, pid=50, event=event, **fields)
    with (root / (logfile + ".jsonl")).open("a", encoding="utf8") as f:
        f.write(json.dumps(row) + "\n")


def rewards(root):
    return [(r["outcome"], r["reward"]) for r in replay.replay(root)[0]]


def test_shots_and_rotation(tmp_path):
    shot = dict(target=-92, outcome="hit", hit=True, damageConfirmed=True,
                stage="damage_confirmed", killLikely=True)
    for t in (10, 10.2):
        log(tmp_path, "audit", t, "shot_result", sent=t-1, **shot)
    shot.update(stage="kill_confirmed", stable=True, missing=3, after=6,
                reason="low_bar_lost", cameraShifted=False, offscreenExit=False,
                occludedByEffect=False)
    log(tmp_path, "audit", 12, "shot_result", sent=11, **shot)
    log(tmp_path, "audit", 14, "shot_result", sent=13, **shot)
    shot.update(target=32, bossFocus=True, special="boss")
    log(tmp_path, "audit", 16, "shot_result", sent=15, **shot)
    shot.update(target=33, enemyId="other", cameraShifted=True)
    log(tmp_path, "audit", 18, "shot_result", sent=17, **shot)
    log(tmp_path, "audit", 20, "shot_result", sent=19, outcome="suspect")
    log(tmp_path, "audit", 22, "shot_result", sent=21, falsePositive=True)
    (tmp_path / "audit.jsonl.1").write_bytes((tmp_path / "audit.jsonl").read_bytes())
    assert rewards(tmp_path) == [("boss_kill", 8)]


def test_escape_and_terminal(tmp_path):
    log(tmp_path, "audit", 1, "roll_request")
    escape = dict(hp=1, lastHp=1, minimum=1, hpDrop=0, observedMs=1200,
                  frames=5, matchedFrames=3, clearFrames=2, position="clear",
                  evidence="clear", threat="windup")
    for t in (3, 3.5, 10, 13):
        log(tmp_path, "audit", t, "escape_result", sent=t-1.2, **escape)
    log(tmp_path, "agent", 9, "death", deaths=1)
    log(tmp_path, "agent", 9.1, "death", deaths=1)
    log(tmp_path, "session", 12, "revived")
    for t, changes in [(16, dict(matchedFrames=0)), (19, dict(threat="retreat")),
                       (22, dict(observedMs=3500)), (25, dict(minimum=.7, hpDrop=.3)),
                       (28, dict(minimum=.7, lastHp=.7, hpDrop=.3))]:
        log(tmp_path, "audit", t, "escape_result", sent=t-1.2, **(escape | changes))
    assert rewards(tmp_path) == [("death", -100), ("hp_drop", -30)]


def test_stage_cycles_stalls_and_inputs(tmp_path):
    log(tmp_path, "audit", 1, "shot_stage", stage="input_accepted")
    for t, stage in enumerate(("default", "a", "default", "a", "b"), 2):
        log(tmp_path, "audit", t, "objective", zone="Z", stageId="Z:"+stage)
        if stage != "b":
            log(tmp_path, "audit", t+.1, "progress", zone="Z", stageId="Z:"+stage)
    for t in (10, 30, 32, 35, 37):
        log(tmp_path, "audit", t, "route_stalled", reason="no_goal_progress")
    log(tmp_path, "session", 40, "accidental_waypoint_closed")
    assert rewards(tmp_path) == []


def test_damage_units_and_overlap(tmp_path):
    shot = dict(target=1, hit=True, outcome="hit", damageConfirmed=True,
                stage="damage_confirmed", before=23, after=10)
    log(tmp_path, "audit", 2, "shot_result", sent=1, **shot)
    shot.update(special="boss", specialDamage=True, bossFocus=True, specialBefore=100)
    for t, after in [(4, 99), (4.2, 97), (4.3, 97), (6, -5)]:
        log(tmp_path, "audit", t, "shot_result", sent=t-1, specialAfter=after, **shot)
    assert rewards(tmp_path) == [("enemy_damage", .1), ("enemy_damage", .2)]


def test_explicit_max_and_duplicate_kill(tmp_path):
    shot = dict(target=4, enemyId="a", hit=True, outcome="hit", damageConfirmed=True,
                stage="kill_confirmed", stable=True, missing=3, after=6,
                reason="low_bar_lost", cameraShifted=False, offscreenExit=False,
                occludedByEffect=False, enemyHpBefore=12, enemyHpAfter=2, enemyHpMax=200)
    for t in (2, 20):
        log(tmp_path, "audit", t, "shot_result", sent=t-1, **shot)
    assert rewards(tmp_path) == [("enemy_damage", .5), ("kill", 2)]


def test_small_sustained_loss(tmp_path):
    for t, last in [(3, .99), (3.2, .98), (6, 1), (9, .97)]:
        log(tmp_path, "audit", t, "escape_result", hp=1, minimum=.98,
            lastHp=last, hpDrop=.02, frames=5, observedMs=1200, sent=t-1.2)
    assert rewards(tmp_path) == [("hp_drop", -1), ("hp_drop", -1)]


def test_verified_events(tmp_path):
    for fields in (dict(verified=False), dict(verified=True, source="ocr"),
                   dict(verified=True, itemType="flask"), dict(verified=True, ground=False)):
        log(tmp_path, "session", 0, "drop_observed", area="a", dropId="bad",
            category="rare", **fields)
    for t in (1, 2):
        log(tmp_path, "audit", t, "quest_complete", questId="q", verified=True)
    log(tmp_path, "audit", 3, "quest_complete", questId="other", verified=False)
    for area in ("a", "a", "b"):
        for category in ("currency", "gem", "rare", "unique", "magic", "ordinary", "flask"):
            log(tmp_path, "audit", 4, "drop_observed", area=area, dropId=category,
                verified=True, category=category)
    log(tmp_path, "session", 5, "revived")
    for t in (6, 8):
        log(tmp_path, "audit", t, "drop_observed", area="a", dropId="unique",
            verified=True, category="unique")
    log(tmp_path, "session", 7, "start")
    assert rewards(tmp_path) == [("quest", 8)] + (
        [("drop", .5)] * 3 + [("drop", 1)]) * 2 + [("drop", 1)]


def test_inventory_and_private_report(tmp_path, monkeypatch):
    log(tmp_path, "agent", 1, "loot_saved", labels=["private"])
    log(tmp_path, "session", 2, "bag_item_checked", name="private")
    pickup = dict(source="game_log", success=True, inventoryAdded=True,
                  protected=False, category="unique", name="private")
    for t, changes in enumerate((dict(protected=True), dict(category="rare"),
                                 dict(inventoryAdded=False), dict(source="ocr"),
                                 dict(success=False), {}, {}), 3):
        log(tmp_path, "session", t, "pickup_result", itemId="private"+str(min(t, 8)),
            **(pickup | changes))
    out = tmp_path / "report"
    monkeypatch.setattr(sys, "argv", ["replay", "--root", str(tmp_path), "--out", str(out)])
    replay.main()
    replay.main()
    report = (out / "summary.json").read_text(encoding="utf8")
    lines = (out / "outcomes.jsonl").read_text(encoding="utf8")
    assert "private" not in report + lines
    assert json.loads(report)["total"] == 1
    assert json.loads(lines)["outcome"] == "pickup"


def boss(root, t, before, after, target=-95, kill=False, **extra):
    log(root, "audit", t, "shot_result", sent=t-1, target=target,
        special="boss", specialDamage=True, specialBefore=before, specialAfter=after,
        outcome="hit", hit=True, damageConfirmed=True, bossFocus=True,
        stage="kill_confirmed" if kill else "damage_confirmed",
        stable=True, missing=3, after=6, reason="low_bar_lost",
        cameraShifted=False, offscreenExit=False, occludedByEffect=False, **extra)


def test_outcome_independent_of_attack_count(tmp_path):
    def run(n, duration):
        root = tmp_path / f"{n}-{duration}"
        root.mkdir()
        for i in range(n):
            boss(root, 1+duration*i/(n-1), 100-100*i/n, 100-100*(i+1)/n,
                 kill=i == n-1)
        _, report = replay.replay(root)
        assert report["outcomes"]["speed"] == 1
        return report["total"]
    assert 18 < run(100, 90) < run(2, 10) == run(100, 10) <= 19


def test_permanent_floor_and_reacquisition(tmp_path):
    boss(tmp_path, 2, 100, 50)
    boss(tmp_path, 8, 100, 60, -81)
    log(tmp_path, "agent", 10, "death")
    log(tmp_path, "session", 12, "revived")
    boss(tmp_path, 20, 100, 50, -81)
    boss(tmp_path, 30, 80, 0, -81, True)
    boss(tmp_path, 40, 100, 0, kill=True)
    rows = rewards(tmp_path)
    assert [v for k, v in rows if k == "enemy_damage"] == [5, 5]
    assert rows.count(("boss_kill", 8)) == 1


def test_cross_source_item_and_repeated_loss(tmp_path):
    log(tmp_path, "audit", 1, "drop_observed", verified=True, area="a",
        category="unique", dropId="d")
    log(tmp_path, "session", 2, "pickup_result", category="unique", itemId="i",
        dropId="d", source="game_log", success=True, inventoryAdded=True, protected=False)
    for t in (5, 15):
        log(tmp_path, "audit", t, "escape_result", sent=t-1.2, hp=1,
            minimum=.7, lastHp=.7, hpDrop=.3, frames=5, observedMs=1200)
    assert rewards(tmp_path) == [("drop", 1), ("hp_drop", -30)]


def test_uncertain_identity_and_pixel_only(tmp_path):
    for fields in (dict(enemyHpBefore=100, enemyHpAfter=0, enemyHpMax=100),
                   dict(enemyId="x", before=100, after=1)):
        log(tmp_path, "audit", 5, "shot_result", sent=4, target=-81 if "before" in fields else -95,
            hit=True, outcome="hit", damageConfirmed=True, stage="damage_confirmed", **fields)
    rows, report = replay.replay(tmp_path)
    assert not rows and sum(report["unknown"].values()) == 2


def test_distinct_enemies_and_replayed_kill(tmp_path):
    boss(tmp_path, 2, 100, 0, kill=True, enemyId="a")
    log(tmp_path, "agent", 3, "death")
    log(tmp_path, "session", 4, "revived")
    boss(tmp_path, 6, 100, 0, -81, True, enemyId="a")
    boss(tmp_path, 8, 100, 0, -81, True, enemyId="b")
    pair = [("enemy_damage", 10), ("boss_kill", 8)]
    assert rewards(tmp_path) == pair + [("death", -100)] + pair


def sample(root, t, hp, maximum=100, verified=True):
    log(root, "audit", t, "player_hp", verified=verified, hp=hp, maxHp=maximum)


def test_player_cycles(tmp_path):
    for t, (hp, total) in enumerate([(100, 0), (50, -50), (70, -40),
                                       (100, -25), (50, -75), (100, -50)]):
        sample(tmp_path, t, hp)
        assert replay.replay(tmp_path)[1]["total"] == total


def test_player_boundaries(tmp_path):
    for t, hp in enumerate([60, 80, 50, 50, 100, 80]):
        sample(tmp_path, t, hp)
    sample(tmp_path, 6, 120, 200)
    sample(tmp_path, 7, 150, 200)
    sample(tmp_path, 8, 0, 200)
    sample(tmp_path, 9, 200, 200)
    log(tmp_path, "agent", 10, "death")
    log(tmp_path, "session", 11, "revived")
    sample(tmp_path, 12, 200, 200)
    assert rewards(tmp_path) == [("hp_drop", -30), ("hp_recovery", 15),
                                 ("hp_drop", -20), ("hp_drop", -150), ("death", -200)]


def test_player_gaps(tmp_path):
    for t, hp in [(1, 100), (2, 50), (30, 80), (31, 100), (32, 70), (34, 100)]:
        sample(tmp_path, t, hp)
    sample(tmp_path, 33, 90, verified=False)
    assert rewards(tmp_path) == [("hp_drop", -50), ("hp_drop", -30)]


def test_legacy_recovery_and_mixed(tmp_path):
    for t, a, b in [(2, 1, .5), (4, .5, 1), (6, 1, .5), (6.1, 1, .5)]:
        log(tmp_path, "audit", t, "escape_result", sent=t-1.2, hp=a,
            minimum=min(a, b), lastHp=b, hpDrop=max(0, a-b), frames=5, observedMs=1200)
    assert replay.replay(tmp_path)[1]["total"] == -75
    for t, hp in [(1, 200), (2, 100), (4, 200), (6, 100)]:
        sample(tmp_path, t, hp, 200)
    assert rewards(tmp_path) == [("hp_drop", -100), ("hp_recovery", 50), ("hp_drop", -100)]


def test_stale_escape_after_absolute_heal(tmp_path):
    sample(tmp_path, 1, 100)
    sample(tmp_path, 2, 50)
    sample(tmp_path, 2.5, 100)
    log(tmp_path, "audit", 3, "escape_result", sent=1.8, hp=1, minimum=.5,
        lastHp=.5, hpDrop=.5, frames=5, observedMs=1200)
    assert replay.replay(tmp_path)[1]["total"] == -25


def test_legacy_units_and_death(tmp_path):
    for t, fields in [(2, {}), (6, {"maxHp": 300})]:
        log(tmp_path, "session", t-1.5, "revived")
        log(tmp_path, "audit", t, "escape_result", sent=t-1.2, hp=1, minimum=.5,
            lastHp=.5, hpDrop=.5, frames=5, observedMs=1200, **fields)
        log(tmp_path, "agent", t+1, "death")
    rows, report = replay.replay(tmp_path)
    assert [row["reward"] for row in rows] == [-50, -100, -150, -300]
    assert [row["basis"] for row in rows] == ["normalized_percent"]*2 + ["absolute_hp"]*2
