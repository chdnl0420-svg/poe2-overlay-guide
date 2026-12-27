import json
import pytest

from play_runtime.vision_death_review import build_death_review, save_death_review


ZONE = "MapCliffside:42"


def row(t,**changes):
    base = dict(t=t,captured=t-1,instance=ZONE,session="s",source="score_policy",event="decision",
                screen="field",action="mouse_right",ack=True,life=.9,signals=["life_confirmed"],scores={})
    return dict(base,**changes)


def test_stats_are_from_same_encounter_before_death_and_do_not_prove_gear_cause(tmp_path):
    rows = [row(80.,action="flask"),row(94.),row(94.),row(94.4,action="dodge",life=.52),
            row(95.,action="flask",ack=False,life=.50,signals=["flask_empty"]),
            row(95.3,action="flask",life=.49),row(96.,action="dodge",session="other"),
            row(98.,action="flask",instance="MapOther:1"),
            row(100.,event="terminal_correction",scores={"death":-12}),row(101.,action="flask")]
    report = build_death_review(rows,zone=ZONE,death_time=100.)
    assert report["death_verified"] and report["cause"] == "unconfirmed"
    stats = report["stats"]
    assert stats["flask_inputs"] == stats["dodge_inputs"] == 1
    assert stats["life_samples"] == 3 and stats["lowest_life_pct"] == 49
    assert stats["max_drop_pct_points"] == 38 and stats["flask_empty_frames"] == 1
    assert report["currency_action"] == "save_currency" and not report["gear_options"]
    path = save_death_review(tmp_path,report)
    assert json.loads(path.read_text(encoding="utf8")) == report


def build():
    return dict(id="equipped:42",verified=True,stats=dict(life=1500,energy_shield=30,armour=100,evasion_rating=100,
                block_chance=0,fire_res_pct=20,cold_res_pct=70,lightning_res_pct=70,chaos_res_pct=5,
                incoming_phys_hit=1000))


def option(b,**changes):
    return dict(dict(name="후보 갑옷",kind="gear",slot="body_armour",base_id=b["id"],verified=True,compatible=True,
                     stats=dict(b["stats"],life=1800),price=4,currency="엑잘티드 오브"),**changes)


def test_checks_affordable_positive_same_build_delta_and_keeps_passive_separate():
    b=build()
    good=option(b)
    choices=[good,option(b,price=51),option(b,currency="다른 오브"),option(b,stats=b["stats"]),
             option(b,base_id="other"),option(b,compatible=False),option(b,kind="passive",name="생명력 노드",price=0)]
    report=build_death_review([row(100.,event="result",scores={"death":-12})],zone=ZONE,death_time=100.,
                              build=b,options=choices,balances={"엑잘티드 오브":4})
    assert report["currency_action"] == "review_upgrade" and len(report["gear_options"])==1
    assert report["gear_options"][0]["ehp_gain"] > 0 and report["passive_options"][0]["name"]=="생명력 노드"
    assert report["cause"]=="unconfirmed"


@pytest.mark.parametrize("modification",[{"price":5},{"verified":False},{"slot":"quiver"},{"stats":{"life":9999}},
                                      {"stats":dict(build()["stats"],incoming_phys_hit=100)}])
def test_unverified_equal_or_unaffordable_means_save(modification):
    b=build()
    report=build_death_review([],zone=ZONE,death_time=100.,build=b,options=[option(b,**modification)],
                              balances={"엑잘티드 오브":4})
    assert report["currency_action"]=="save_currency"


def test_elemental_deficit_requires_same_build_and_verified_fatal_damage_before_and_after_resistance():
    b=build()
    death=row(100.,event="result",scores={"death":-12})
    hit=dict(session="s",instance=ZONE,build_id=b["id"],verified=True,single_type=True,resistance_only=True,t=99.5,
             damage_type="fire",unmitigated_damage=2000,damage_taken=1600,available_pool=1500,resistance_pct=20)
    for altered in (dict(hit,t=101.),dict(hit,session="other"),dict(hit,resistance_only=False),dict(hit,build_id="other"),
                    dict(hit,damage_taken=1550),dict(hit,available_pool=499),dict(hit,damage_type="unknown")):
        assert build_death_review([death],zone=ZONE,death_time=100.,build=dict(b,fatal_hit=altered))["cause"]=="unconfirmed"
    r=build_death_review([death],zone=ZONE,death_time=100.,build=dict(b,fatal_hit=hit))
    assert r["cause"]=="resistance_shortfall_supported"
    assert r["defence_evidence"]["estimated_damage_at_cap"] == 500
    r=build_death_review([death],zone=ZONE,death_time=100.,build=dict(b,fatal_hit=hit),
                         options=[option(b,stats=dict(b["stats"],armour=3000))],balances={"엑잘티드 오브":10})
    assert not r["gear_options"] and r["currency_action"]=="save_currency"


def test_review_uses_marked_death_time_full_window_and_the_accepted_repeated_capture():
    b=build()
    b["fatal_hit"]=dict(session="s",instance=ZONE,build_id=b["id"],verified=True,single_type=True,
                        resistance_only=True,t=100.5,damage_type="fire",unmitigated_damage=2000,
                        damage_taken=1600,available_pool=1500,resistance_pct=20)
    rows=[row(85.5,action="dodge"),row(98.,action="flask",ack=False),row(98.1,captured=97.,action="flask"),
          row(100.,event="result",scores={"death":-12})]
    r=build_death_review(rows,zone=ZONE,death_time=101.,build=b)
    assert r["death_time"]==100. and r["stats"]["flask_inputs"]==r["stats"]["dodge_inputs"]==1
    assert r["cause"]=="unconfirmed"
    b["fatal_hit"].update(t=99.9,unmitigated_damage=5000,damage_taken=4000,available_pool=2500)
    assert build_death_review(rows,zone=ZONE,death_time=100.,build=b)["cause"]=="unconfirmed"
