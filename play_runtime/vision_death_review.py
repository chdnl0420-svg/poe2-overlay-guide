import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .poe2_build_calculator import ARMOUR_SLOTS, JEWELLERY_SLOTS, compute_poe2_survivability


def _number(value):
    return type(value) in (int,float) and math.isfinite(value)


def _build_metrics(stats):
    required = ("life","energy_shield","armour","block_chance","fire_res_pct","cold_res_pct","lightning_res_pct",
                "chaos_res_pct")
    if (not isinstance(stats,dict) or not all(_number(stats.get(k)) for k in required)
            or not any(_number(stats.get(k)) for k in ("evasion_chance","evasion_rating"))
            or not _number(stats.get("incoming_phys_hit",stats.get("incoming_hit")))
            or stats["life"] <= 0 or stats["energy_shield"] < 0 or stats["armour"] < 0
            or any(type(value) is float and not math.isfinite(value) for value in stats.values())):
        return None
    try:
        result = compute_poe2_survivability(stats)
    except (ValueError,TypeError,OverflowError):
        return None
    return result if _number(result.get("overall_ehp")) and result["overall_ehp"] > 0 else None


def _death_entry(row):
    amount = (row.get("scores") or {}).get("death")
    return (row.get("ack") is True and ((row.get("event") in ("result","terminal_correction") and
            _number(amount) and amount < 0) or (row.get("event") == "decision" and row.get("screen") == "death")))


def _stats(rows,at):
    decisions = {}
    for r in rows:
        if r.get("event") == "decision" and r.get("screen") == "field" and _number(r.get("captured")):
            previous = decisions.get(r["captured"])
            if previous is None or (previous.get("ack") is not True and r.get("ack") is True):
                decisions[r["captured"]]=r
    ordered = sorted(decisions.values(),key=lambda r:r["captured"])
    inputs = [r for r in ordered if r.get("ack") is True]
    life = [(r["captured"],r["life"]) for r in ordered if "life_confirmed" in (r.get("signals") or ())
            and _number(r.get("life")) and 0 <= r["life"] <= 1]
    drops = [(x-y)*100 for (t,x),(u,y) in zip(life,life[1:]) if 0 < u-t <= 1. and x>=y]
    def has_key(r,key):
        return key in str(r.get("action","")).split("+")
    flasks = [r for r in inputs if has_key(r,"flask")]
    return dict(window_seconds=15, decision_frames=len(ordered),accepted_inputs=len(inputs),
                flask_inputs=len(flasks),dodge_inputs=sum(has_key(r,"dodge") for r in inputs),
                flask_empty_frames=sum("flask_empty" in (r.get("signals") or ()) for r in ordered),
                flask_liquid_frames=sum("flask_liquid" in (r.get("signals") or ()) for r in ordered),
                last_flask_seconds_before=round(at-flasks[-1]["t"],2) if flasks else None,
                life_samples=len(life),lowest_life_pct=round(min(p for _,p in life)*100,1) if life else None,
                max_drop_pct_points=round(max(drops),1) if drops else None)


def _resist_evidence(build,zone,session,at,max_pool):
    hit = build.get("fatal_hit")
    if (not isinstance(hit,dict) or not session or hit.get("session")!=session or hit.get("instance")!=zone or
            hit.get("build_id") != build.get("id") or
            hit.get("verified") is not True or hit.get("single_type") is not True or
            hit.get("resistance_only") is not True or not _number(hit.get("t")) or not 0 <= at-hit["t"] <= 1.5):
        return None
    element = hit.get("damage_type")
    if element not in ("fire","cold","lightning") or not all(_number(hit.get(k)) for k in
            ("unmitigated_damage","damage_taken","available_pool","resistance_pct")):
        return None
    stats = build["stats"]
    cap = stats.get(f"max_{element}_res_pct",stats.get("max_res_pct",75.))
    bonus = stats.get("all_ele_res_pct",0.)
    if not _number(cap) or not _number(bonus):
        return None
    cap = min(90.,max(50.,cap))
    res = max(-100.,min(cap,stats[f"{element}_res_pct"]+bonus))
    raw,actual,pool = (hit[k] for k in ("unmitigated_damage","damage_taken","available_pool"))
    if (not math.isclose(res,hit["resistance_pct"],abs_tol=.05,rel_tol=0.) or res >= cap or not raw > 0
            or not actual >= pool > 0 or pool > max_pool
            or abs(actual-raw*(1.-res/100.))>1 or raw*(1.-cap/100.) >= pool):
        return None
    return dict(damage_type=element,resist_pct=res,cap_pct=cap,observed_damage=actual,
                available_pool=pool,estimated_damage_at_cap=round(raw*(1-cap/100.),1))


def _compare(build,base,options,balances,proof):
    gear,passives = [],[]
    for option in options:
        if (not isinstance(option,dict) or not isinstance(option.get("name"),str) or not option["name"].strip()
                or option.get("verified") is not True or option.get("compatible") is not True
                or option.get("base_id") != build["id"]):
            continue
        kind = option.get("kind")
        if kind not in ("gear","passive") or (kind=="gear" and option.get("slot") not in ARMOUR_SLOTS|JEWELLERY_SLOTS):
            continue
        price,currency = option.get("price"),option.get("currency")
        if type(price) is not int or price < 0 or (kind=="gear" and not price):
            continue
        if price and (not isinstance(currency,str) or type(balances.get(currency)) is not int or balances[currency]<price):
            continue
        after = option.get("stats")
        metric = _build_metrics(after)
        before = build["stats"]
        if not metric or before.get("incoming_phys_hit",before.get("incoming_hit")) != after.get("incoming_phys_hit",after.get("incoming_hit")):
            continue
        gain = round(metric["overall_ehp"]-base["overall_ehp"],1)
        if gain <= 0:
            continue
        item = dict(name=option["name"],ehp_before=base["overall_ehp"],ehp_after=metric["overall_ehp"],
                    ehp_gain=gain,gain_pct=round(100*gain/base["overall_ehp"],1),price=price,currency=currency if price else None)
        item["ehp_change_by_damage"] = {key:round(metric[key]-base[key],1) for key in ("phys_ehp","ele_ehp","chaos_ehp")}
        if proof:
            element = proof["damage_type"]
            cap = after.get(f"max_{element}_res_pct",after.get("max_res_pct",75.))
            bonus = after.get("all_ele_res_pct",0.)
            if not _number(cap) or not _number(bonus):
                continue
            res = max(-100.,min(90.,max(50.,cap),after[f"{element}_res_pct"]+bonus))
            previous_limit = base["raw_pool"]/(1-proof["resist_pct"]/100.)
            next_limit = metric["raw_pool"]/(1-res/100.)
            if next_limit <= previous_limit:
                continue
            item["lethal_element_hit_capacity_gain"] = round(next_limit-previous_limit,1)
        (gear if kind=="gear" else passives).append(item)
    for items in (gear,passives):
        items.sort(key=lambda item:-item["ehp_gain"])
    return gear,passives


def build_death_review(rows,*,zone,death_time,build=None,options=(),balances=None):
    if not _number(death_time) or not zone:
        raise ValueError("사망 시각과 지도 인스턴스가 필요합니다.")
    window = [r for r in rows if isinstance(r,dict) and r.get("source")=="score_policy"
              and r.get("instance")==zone and _number(r.get("t")) and death_time-17 <= r["t"] <= death_time]
    markers = [r for r in window if death_time-r["t"]<=2 and _death_entry(r)]
    marker = max(markers,key=lambda r:(r.get("event")!="decision",r["t"]),default=None)
    if marker:
        death_time = marker["t"]
    session = marker.get("session") if marker else None
    relevant = [r for r in window if session and r.get("session")==session and death_time-15<=r["t"]<=death_time]
    earlier = max((r["t"] for r in relevant if _death_entry(r) and r["t"] < marker["t"]-2),default=-math.inf)
    stats = _stats([r for r in relevant if r["t"]>earlier],death_time)
    verified = isinstance(build,dict) and build.get("verified") is True and bool(build.get("id"))
    base = _build_metrics(build.get("stats")) if verified else None
    proof = _resist_evidence(build,zone,session,death_time,base["raw_pool"]) if base else None
    gear,passives = _compare(build,base,options,balances or {},proof) if base else ([],[])
    summary = [f"사망 전 15초에 수락된 생명력 플라스크 입력 {stats['flask_inputs']}회, 구르기 입력 {stats['dodge_inputs']}회입니다."
               if marker and stats["decision_frames"] else "사망 직전의 같은 세션 전투 기록을 확인하지 못했습니다."]
    if stats["life_samples"]:
        summary.append(f"판독된 최저 생명력은 {stats['lowest_life_pct']:g}%였습니다.")
    if stats["flask_empty_frames"]:
        summary.append(f"생명력 플라스크가 빈 화면이 {stats['flask_empty_frames']}회 관측됐습니다.")
    summary.append("마지막 피격의 피해량과 생명력을 대조하면 해당 원소 저항 부족이 사망에 영향을 주었습니다." if proof else
                   "치명 피해의 종류·양과 당시 방어 수치를 함께 입증한 기록이 없어 방어구가 사망 원인인지는 미확정입니다.")
    if base:
        weak = base["weakest_resist"]
        element = {"fire":"화염","cold":"냉기","lightning":"번개"}.get(weak["element"],weak["element"])
        summary.append(f"빌드 계산기의 예상 유효 생명력은 {base['overall_ehp']:g}, 최저 원소 저항은 {element} {weak['value_pct']:g}%입니다.")
    if gear:
        summary.append(f"보유 재화로 살 수 있고 예상 유효 생명력이 오르는 장비 후보는 {len(gear)}개입니다.")
    else:
        summary.append("보유 재화로 유효 생명력이 오르는 장비가 확인되지 않아 재화를 모읍니다.")
    if passives:
        summary.append(f"장비 구매와 별도로 검토할 빌드 변경 후보가 {len(passives)}개 있습니다.")
    return dict(zone=zone,session=session,death_time=death_time,death_verified=bool(marker),
                cause="resistance_shortfall_supported" if proof else "unconfirmed",defence_evidence=proof,stats=stats,
                baseline_ehp=base["overall_ehp"] if base else None,gear_options=gear,passive_options=passives,
                currency_action="review_upgrade" if gear else "save_currency",summary=" ".join(summary))


def save_death_review(training_root,report):
    path = Path(training_root)/"score_rl"/"death_review_latest.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    text = json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)
    temp = None
    try:
        with NamedTemporaryFile("w",encoding="utf8",dir=path.parent,delete=False) as output:
            temp = Path(output.name)
            output.write(text)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temp,path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return path
