"""Offline outcome replay. Read only structured play logs, never copy free text.

Confirmed audit shot_result uses specialDamage and specialBefore/After (0..100
boss/rare HUD), or enemyHpBefore/After with explicit enemyHpMax (1 for
fractions). Raw before/after are pixels. escape_result hp/minimum/lastHp
are fractions, hpDrop is rounded to three decimals. Use confirmed endpoint deltas only.
Verified player_hp supplies absolute hp/maxHp. A gap over 3 seconds breaks
sample continuity. Escape fractions use known maxHp or 100 normalized percent
units. Death costs an additional full life (known maxHp or 100).
Audit/session extensions require verified=true: quest_complete with questId,
drop_observed with ground dropId, area (or zone), category and optional
sessionId (otherwise session start). IDs must be stable and nonempty.
Use enemyId or enemyInstanceId scoped by instanceId and encounterId. Without
a stable ID, special HUD observations share one conservative pool per scope.
Link pickup and ground evidence via a shared dropId or itemId.
Optional session extension pickup_result requires source
game_log, success, inventoryAdded, itemId, category and explicit protected=false.
An attack false positive requires shot_result.falsePositive=true. A suspect
corpse, a saved drop location and a bag inspection prove none of these.
"""
import argparse
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path


POINTS = dict(kill=2, boss_kill=8, quest=8, death=-100)
LOOT = dict(currency=.5, gem=.5, rare=.5, unique=1)
EXTENSIONS = {"drop_observed", "quest_complete", "quest_completed"}
EVENTS = {
    "audit": EXTENSIONS | {"player_hp", "shot_stage", "roll_request", "shot_result", "escape_result", "objective", "progress",
              "route_stalled", "no_net_progress"},
    "agent": {"player_hp", "death", "agent_exit"},
    "session": EXTENSIONS | {"player_hp", "start", "end", "revived", "stop_signal", "escape_stop",
                "accidental_waypoint_closed", "pickup_result"},
}


def number(x):
    return type(x) in (float, int) and abs(x) < 1e15 and math.isfinite(x)


def records(root):
    for source, allowed in EVENTS.items():
        for path in sorted(root.glob(source + ".jsonl*")):
            if path.name != source + ".jsonl" and not (
                    path.name.startswith(source + ".jsonl.") and path.suffix[1:].isdigit()):
                continue
            if path.is_symlink() or not path.is_file():
                continue
            with path.open("rb") as stream:
                for line in stream:
                    try:
                        r = json.loads(line)
                        if not isinstance(r, dict) or not isinstance(r.get("event"), str):
                            continue
                        if r["event"] not in allowed:
                            continue
                        dt = datetime.fromisoformat(r["time"])
                        if dt.tzinfo:
                            yield dt.timestamp(), source, r
                    except (KeyError, TypeError, ValueError, OverflowError, OSError, RecursionError):
                        continue


def identifier(value):
    return type(value) is int or isinstance(value, str) and bool(value.strip())


def enemy_loss(r):
    if r.get("specialDamage") is True and r.get("special") in ("boss", "rare"):
        a, b = r.get("specialBefore"), r.get("specialAfter")
        if number(a) and number(b) and 0 <= b < a <= 100:
            return a/100, b/100
    a, b, maximum = (r.get(k) for k in ("enemyHpBefore", "enemyHpAfter", "enemyHpMax"))
    if all(map(number, (a, b, maximum))) and 0 <= b < a <= maximum:
        return a/maximum, b/maximum


def token(value):
    if identifier(value):
        return str(value).strip()


def monster(r):
    # Tracker numbers are transient. Never mint a new life from a label,
    # target switch, session restart, or player revival.
    scope = token(r.get("instanceId")), token(r.get("encounterId"))
    enemy = token(r.get("enemyId")) or token(r.get("enemyInstanceId"))
    if enemy:
        return scope, enemy
    if r.get("special") in ("boss", "rare") or r.get("bossFocus") is True:
        return scope, None


def confirmed_kill(r, age):
    low, missing = r.get("after"), r.get("missing")
    return (r["stage"] == "kill_confirmed" and r.get("reason") == "low_bar_lost"
            and r.get("stable") is True and number(low) and 0 < low <= 9
            and number(missing) and missing >= 3 and .8 <= age <= 2.5
            and all(r.get(k) is False for k in
                    ("cameraShifted", "offscreenExit", "occludedByEffect")))


def escape_score(r, age):
    hp, low, last, drop, ms, frames = (r.get(k) for k in
        ("hp", "minimum", "lastHp", "hpDrop", "observedMs", "frames"))
    if not all(map(number, (hp, low, last, drop, ms, frames))):
        return
    if not (0 <= low <= min(last, hp) <= max(last, hp) <= 1 and
            drop == round(hp-low, 3) and frames >= 2 and
            1100 <= ms <= 2000 and abs(age-ms/1000) <= .5):
        return
    if last != hp:
        return "hp_drop", hp-last
    clear, matched = r.get("clearFrames"), r.get("matchedFrames")
    threat = r.get("threat")
    if (low == hp and drop == 0 and isinstance(threat, str) and threat.strip()
            and threat not in ("hp_drop", "retreat", "unknown", "none")
            and r.get("position") == r.get("evidence") == "clear"
            and number(clear) and number(matched) and 2 <= clear <= matched <= frames):
        return "evade", 1


def replay(root):
    rows, seen, quests, killed = [], set(), set(), set()
    counts, evidence, unknown, diagnostics = Counter(), Counter(), Counter(), Counter()
    floors, started = {}, {}
    items, drops, ground_ids, pickup_ids = set(), set(), set(), set()
    episode = session = 0
    boundary = -math.inf
    active = True
    maximum = current = None
    observed = last_rise = -math.inf
    outstanding = 0

    def player_delta(before, after):
        nonlocal current, outstanding, last_rise
        current = after
        loss = round(before-after, 10)
        basis = "absolute_hp" if maximum else "normalized_percent"
        if loss < 0:
            last_rise = t
        if loss > 0:
            outstanding += loss
            award("hp_drop", -loss, basis=basis)
        elif loss < 0 and outstanding:
            recovered = min(outstanding, -loss)
            outstanding = round(outstanding-recovered, 10)
            award("hp_recovery", recovered/2, basis=basis)

    def award(kind, points=None, **details):
        counts[kind] += 1
        rows.append(dict(id=len(rows)+1, episode=episode, time=t, outcome=kind,
                         reward=POINTS[kind] if points is None else points,
                         evidence=event, terminal=kind == "death", **details))

    def damage(key, before, after):
        # Quantize endpoints, not individual deltas. Gaps earn nothing.
        scale = 10**12
        top = min(floors.get(key, scale), round(before*scale))
        bottom = round(after*scale)
        if top <= bottom:
            diagnostics["repeated_loss"] += 1
            return
        floors[key] = bottom
        award("enemy_damage", (top-bottom)*10/scale,
              creditedBefore=top/scale, creditedAfter=bottom/scale)

    for t, source, r in sorted(records(Path(root)), key=lambda x: (x[0], x[2]["event"] == "escape_result")):
        event = r["event"]
        sent = r.get("sent")
        timed = event in ("shot_result", "escape_result")
        if timed and not number(sent):
            unknown["timing"] += 1
            continue
        identity = (event, sent if timed else t,
                    (monster(r), token(r.get("target"))) if event == "shot_result"
                    else token(r.get("itemId")) if event == "pickup_result" else None)
        if event not in EXTENSIONS and identity in seen:
            diagnostics["duplicate"] += 1
            continue
        seen.add(identity)
        evidence[event] += 1
        if event in ("start", "revived", "end", "stop_signal", "escape_stop", "agent_exit", "death"):
            if event == "start":
                session += 1
            if event == "death" and active:
                limit = r.get("maxHp")
                if number(limit) and limit > 0:
                    maximum = limit
                award("death", -(maximum or 100),
                      basis="absolute_hp" if maximum else "normalized_percent")
            maximum = current = None
            observed = last_rise = -math.inf
            outstanding = 0
            active = event in ("start", "revived")
            episode += 1
            boundary = t
            continue
        if not active:
            diagnostics["inactive"] += 1
            continue
        if timed and not boundary <= sent <= t <= sent+3:
            unknown["timing"] += 1
            continue
        if event in EXTENSIONS and (r.get("verified") is not True or r.get("source") == "ocr"):
            unknown[event] += 1
            continue
        if event == "player_hp":
            hp, limit = r.get("hp"), r.get("maxHp")
            if (r.get("verified") is not True or r.get("source") == "ocr"
                    or not number(hp) or not number(limit) or not 0 <= hp <= limit
                    or limit <= 0 or r.get("gap")):
                unknown[event] += 1
                current = None
                outstanding = 0
                observed = t
                continue
            if not current or limit != maximum or t-observed > 3:
                outstanding = 0
                current = hp
            else:
                player_delta(current, hp)
            maximum = limit
            observed = t
        elif event in ("quest_complete", "quest_completed"):
            quest = token(r.get("questId"))
            if not quest or r.get("completed") is False:
                unknown["quest"] += 1
            elif quest not in quests:
                quests.add(quest)
                award("quest")
            else:
                diagnostics["repeat_quest"] += 1
        elif event in ("drop_observed", "pickup_result"):
            item, drop = token(r.get("itemId")), token(r.get("dropId"))
            category = r.get("category")
            if (not isinstance(category, str) or category not in LOOT
                    or r.get("itemType") == "flask" or r.get("protected") is True):
                diagnostics["excluded_loot"] += 1
                continue
            if event == "drop_observed":
                key = token(r.get("sessionId", session)), token(r.get("area", r.get("zone"))), drop
                if not all(key) or r.get("ground") is False:
                    unknown["drop"] += 1
                    continue
                duplicate = key in drops or drop in pickup_ids or item in items
                drops.add(key)
                ground_ids.add(drop)
                kind = "drop"
            else:
                if not (r.get("source") == "game_log" and r.get("success") is True
                        and r.get("inventoryAdded") is True and r.get("protected") is False
                        and item and (category != "rare" or r.get("identified") is True)):
                    unknown["pickup"] += 1
                    continue
                duplicate = (item in items or item in ground_ids or drop in ground_ids
                             or drop in pickup_ids)
                pickup_ids.add(item)
                if drop:
                    pickup_ids.add(drop)
                kind = "pickup"
            if item:
                items.add(item)
            if duplicate:
                diagnostics["repeat_loot"] += 1
            else:
                award(kind, LOOT[category])
        elif event == "shot_result":
            if r.get("falsePositive") is True:
                diagnostics["false_attack"] += 1
                continue
            if (r.get("outcome") != "hit" or r.get("hit") is not True
                    or r.get("damageConfirmed") is not True or r.get("source") == "ocr"
                    or r.get("stage") not in ("damage_confirmed", "kill_confirmed", "hit_confirmed")):
                unknown["shot"] += 1
                continue
            diagnostics["hit"] += 1
            key = monster(r)
            if key is None or not token(r.get("target")) and key[1] is None:
                unknown["identity"] += 1
                continue
            if key in killed:
                diagnostics["after_kill"] += 1
                continue
            loss = enemy_loss(r)
            if loss:
                started[key] = min(sent, started.get(key, sent))
                damage(key, *loss)
            else:
                unknown["enemy_hp"] += 1
            if confirmed_kill(r, t-sent):
                killed.add(key)
                award("boss_kill" if r.get("bossFocus") is True or r.get("special") == "boss"
                      else "kill")
                if key in started and started[key] < sent:
                    elapsed = t-started[key]
                    award("speed", 10/(10+elapsed), elapsedSeconds=elapsed)
                else:
                    unknown["elapsed"] += 1
            elif r["stage"] == "kill_confirmed":
                unknown["kill"] += 1
        elif event == "escape_result":
            score = escape_score(r, t-sent)
            if not score or r.get("source") == "ocr":
                unknown["escape"] += 1
            elif score[0] == "hp_drop":
                limit = r.get("maxHp", maximum)
                if "maxHp" in r and (not number(limit) or limit <= 0):
                    unknown["escape"] += 1
                    continue
                if observed == t or sent < last_rise:
                    continue
                if limit != maximum:
                    current = None
                    outstanding = 0
                    maximum = limit
                scale = maximum or 100
                before, after = (round(r[k]*scale, 10) for k in ("hp", "lastHp"))
                # Never infer a heal between windows. Clip repeated estimates
                # to the last endpoint shared with absolute observations.
                if current == 0 or before == 0:
                    continue
                if sent-observed > 3:
                    outstanding = 0
                if current is not None:
                    if after < before:
                        before = min(before, current)
                        if after >= before:
                            continue
                    else:
                        if sent < observed or before != current:
                            continue
                player_delta(before, after)
                observed = t
            else:
                diagnostics["evade"] += 1
        else:
            diagnostics[event] += 1

    return rows, dict(total=round(math.fsum(row["reward"] for row in rows), 12),
                      outcomes=dict(counts), evidence=dict(evidence),
                      unknown=dict(unknown), diagnostics=dict(diagnostics),
                      rubric=dict(points=POINTS, pickup=LOOT, drop=LOOT,
                                  enemy_damage="10 per full observed depletion below prior floor",
                                  hp_drop="-1 per HP lost (normalized percent if max unknown)",
                                  hp_recovery="+0.5 per charged unhealed HP restored",
                                  death="additional -maxHp or -100 normalized",
                                  speed="10/(10 + seconds from first measured damage to confirmed kill)",
                                  quest="verified completion once per quest ID"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error("Expected a play log directory")
    rows, summary = replay(args.root)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "outcomes.jsonl").open("w", encoding="utf8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
