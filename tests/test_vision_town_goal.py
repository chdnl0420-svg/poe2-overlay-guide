from __future__ import annotations

import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from play_runtime import vision_town_goal as town_goal


ACTS_ZONES_PATH = Path(__file__).resolve().parent.parent / "data" / "acts_zones.json"


def _bundled_zones() -> list[dict]:
    raw = json.loads(ACTS_ZONES_PATH.read_text(encoding="utf-8-sig"))
    return list(raw.get("zones") or [])


def _diamond_zones() -> list[dict]:
    return [
        {
            "name_ko": "시작 마을",
            "name_en": "Start Town",
            "is_town": True,
            "connected_zones": ["서쪽 길", "동쪽 길"],
            "next_zone_ko": "서쪽 길",
            "default_goal_target": "서쪽 길 입구",
        },
        {
            "name_ko": "서쪽 길",
            "name_en": "West Road",
            "is_town": False,
            "connected_zones": ["시작 마을", "목표 성소"],
        },
        {
            "name_ko": "동쪽 길",
            "name_en": "East Road",
            "is_town": False,
            "connected_zones": ["시작 마을", "목표 성소"],
        },
        {
            "name_ko": "목표 성소",
            "name_en": "Goal Sanctum",
            "is_town": False,
            "connected_zones": ["서쪽 길", "동쪽 길"],
        },
        {
            "name_ko": "고립된 섬",
            "name_en": "Isolated Isle",
            "is_town": False,
            "connected_zones": [],
        },
    ]


class TestResolveGoalBundledGraph:
    def test_town_multi_hop_entrance_quest_resolves_next_hop_and_final_target(self) -> None:
        zones = _bundled_zones()
        quests = [
            {
                "title": "수수께끼의 그늘",
                "objective": "그렐우드에 있는 으스스한 덩굴 입구 찾기",
            }
        ]
        result = town_goal.resolve_goal(
            "클리어펠 야영지",
            quests,
            zones,
            log_zone="클리어펠 야영지",
            observed_at=1_700_000_000.0,
            now=1_700_000_010.0,
        )
        assert result == {
            "version": 1,
            "zone": "클리어펠 야영지",
            "target": "클리어펠",
            "quest_target": "그렐우드",
            "observed_at": 1_700_000_000.0,
        }

    def test_town_multi_hop_through_alias_and_english_log_zone(self) -> None:
        zones = _bundled_zones()
        quests = [
            {
                "title": "붉은 룬",
                "objective": "붉은 계곡으로 이동하기",
            }
        ]
        result = town_goal.resolve_goal(
            "클리어펠 야영지",
            quests,
            zones,
            log_zone="Clearfell Encampment",
            observed_at=1_700_000_100.0,
            now=1_700_000_145.0,
        )
        assert result == {
            "version": 1,
            "zone": "클리어펠 야영지",
            "target": "클리어펠",
            "quest_target": "붉은 골짜기",
            "observed_at": 1_700_000_100.0,
        }

    def test_act3_town_direct_and_multi_hop_routes_on_bundled_graph(self) -> None:
        zones = _bundled_zones()
        direct = town_goal.resolve_goal(
            "지구라트 야영지",
            [{"title": "바알의 유산", "objective": "밀림 유적(으)로 이동하기"}],
            zones,
            log_zone="지구라트 야영지",
            observed_at=1_700_000_200.0,
            now=1_700_000_200.0,
        )
        assert direct == {
            "version": 1,
            "zone": "지구라트 야영지",
            "target": "밀림 유적",
            "quest_target": "밀림 유적",
            "observed_at": 1_700_000_200.0,
        }

        multi = town_goal.resolve_goal(
            "지구라트 야영지",
            [{"title": "군도 항해", "objective": "킹스마치로 이동하기"}],
            zones,
            log_zone="지구라트 야영지",
            observed_at=1_700_000_200.0,
            now=1_700_000_205.0,
        )
        assert multi == {
            "version": 1,
            "zone": "지구라트 야영지",
            "target": "검은 내실",
            "quest_target": "킹스마치",
            "observed_at": 1_700_000_200.0,
        }

    def test_field_transit_and_wrong_zone_return_routes_on_bundled_graph(self) -> None:
        zones = _bundled_zones()
        transit = town_goal.resolve_goal(
            "클리어펠",
            [{"title": "수수께끼의 그늘", "objective": "으스스한 덩굴 통과하기"}],
            zones,
            log_zone="클리어펠",
            observed_at=1_700_000_300.0,
            now=1_700_000_310.0,
        )
        assert transit == {
            "version": 1,
            "zone": "클리어펠",
            "target": "그렐우드",
            "quest_target": "으스스한 덩굴",
            "observed_at": 1_700_000_300.0,
        }

        wrong_zone = town_goal.resolve_goal(
            "붉은 계곡",
            [{"title": "수수께끼의 그늘", "objective": "그렐우드에 있는 으스스한 덩굴 입구 찾기"}],
            zones,
            log_zone="붉은 골짜기",
            observed_at=1_700_000_300.0,
            now=1_700_000_310.0,
        )
        assert wrong_zone == {
            "version": 1,
            "zone": "붉은 골짜기",
            "target": "그렐우드",
            "quest_target": "그렐우드",
            "observed_at": 1_700_000_300.0,
        }

    def test_other_zone_boss_or_object_objective_resolves_destination_and_next_hop(self) -> None:
        zones = _bundled_zones()
        boss_goal = town_goal.resolve_goal(
            "클리어펠 야영지",
            [{"title": "부패한 무리", "objective": "클리어펠에서 부패한 무리 베이라 처치"}],
            zones,
            log_zone="클리어펠 야영지",
            observed_at=1_700_000_400.0,
            now=1_700_000_401.0,
        )
        assert boss_goal == {
            "version": 1,
            "zone": "클리어펠 야영지",
            "target": "클리어펠",
            "quest_target": "클리어펠",
            "observed_at": 1_700_000_400.0,
        }

        obj_goal = town_goal.resolve_goal(
            "클리어펠 야영지",
            [{"title": "우나의 류트", "objective": "오검 농지에서 우나의 류트 회수"}],
            zones,
            log_zone="클리어펠 야영지",
            observed_at=1_700_000_400.0,
            now=1_700_000_401.0,
        )
        assert obj_goal == {
            "version": 1,
            "zone": "클리어펠 야영지",
            "target": "클리어펠",
            "quest_target": "오검 농지",
            "observed_at": 1_700_000_400.0,
        }

    def test_bundled_graph_ambiguous_shortest_routes_fail_closed(self) -> None:
        zones = _bundled_zones()
        act2_ambiguous = town_goal.resolve_goal(
            "배반자의 통로",
            [{"title": "사막의 피", "objective": "드레드노트로 이동하기"}],
            zones,
            log_zone="배반자의 통로",
            observed_at=1_700_000_500.0,
            now=1_700_000_505.0,
        )
        assert act2_ambiguous is None

        act3_ambiguous = town_goal.resolve_goal(
            "밀림 유적",
            [{"title": "혼돈", "objective": "혼돈의 사원으로 이동하기"}],
            zones,
            log_zone="밀림 유적",
            observed_at=1_700_000_500.0,
            now=1_700_000_505.0,
        )
        assert act3_ambiguous is None

    def test_already_at_destination_or_in_zone_boss_fails_closed(self) -> None:
        zones = _bundled_zones()
        on_target = town_goal.resolve_goal(
            "그렐우드",
            [{"title": "수수께끼의 그늘", "objective": "그렐우드에 있는 으스스한 덩굴 입구 찾기"}],
            zones,
            log_zone="그렐우드",
            observed_at=1_700_000_600.0,
            now=1_700_000_605.0,
        )
        assert on_target is None

        in_zone_boss = town_goal.resolve_goal(
            "오검 농지",
            [
                {"title": "보스", "objective": "처형자 처치"},
                {"title": "이동", "objective": "오검 마을로 이동하기"},
            ],
            zones,
            log_zone="오검 농지",
            observed_at=1_700_000_600.0,
            now=1_700_000_605.0,
        )
        assert in_zone_boss is None


class TestResolveGoalFailClosed:
    def test_stale_future_and_invalid_timestamps_fail_closed(self) -> None:
        zones = _bundled_zones()
        quests = [{"title": "이동", "objective": "클리어펠로 이동하기"}]
        for obs, now in (
            (1_700_000_000.0, 1_700_000_045.01),
            (1_700_000_010.0, 1_700_000_009.99),
            (0.0, 10.0),
            (-5.0, 10.0),
            (math.nan, 1_700_000_000.0),
            (math.inf, 1_700_000_000.0),
            (1_700_000_000.0, math.nan),
            (1_700_000_000.0, math.inf),
            (True, 1_700_000_000.0),
            (1_700_000_000.0, False),
        ):
            assert (
                town_goal.resolve_goal(
                    "클리어펠 야영지",
                    quests,
                    zones,
                    log_zone="클리어펠 야영지",
                    observed_at=obs,
                    now=now,
                )
                is None
            )

    def test_log_zone_mismatch_or_unknown_zone_fails_closed(self) -> None:
        zones = _bundled_zones()
        quests = [{"title": "이동", "objective": "그렐우드로 이동하기"}]
        assert (
            town_goal.resolve_goal(
                "클리어펠 야영지",
                quests,
                zones,
                log_zone="클리어펠",
                observed_at=1_700_000_000.0,
                now=1_700_000_005.0,
            )
            is None
        )
        assert (
            town_goal.resolve_goal(
                "클리어펠 야영지",
                quests,
                zones,
                log_zone="",
                observed_at=1_700_000_000.0,
                now=1_700_000_005.0,
            )
            is None
        )
        assert (
            town_goal.resolve_goal(
                "클리어",
                quests,
                zones,
                log_zone="클리어",
                observed_at=1_700_000_000.0,
                now=1_700_000_005.0,
            )
            is None
        )
        assert (
            town_goal.resolve_goal(
                "알 수 없는 구역",
                quests,
                zones,
                log_zone="알 수 없는 구역",
                observed_at=1_700_000_000.0,
                now=1_700_000_005.0,
            )
            is None
        )

    def test_no_fallback_guide_hints_and_reject_title_only_or_bare_names(self) -> None:
        zones = _bundled_zones()
        for quests in (
            [],
            [{"title": "클리어펠로 이동하기", "objective": ""}],
            [{"title": "그렐우드"}],
            [{"title": "그렐우드", "objective": "   "}],
            [{"title": "수수께끼의 그늘", "objective": "수수께끼의 그늘"}],
            [{"title": "그렐우드", "objective": "장비를 정비하고 스킬을 강화하세요"}],
            [{"title": "퀘스트", "objective": "그렐우드"}],
            [{"title": "채팅", "objective": "#유저: 그렐우드로 이동하기"}],
            [{"title": "귓말", "objective": "@상대방: 그렐우드로 이동하기"}],
            [{"title": "미지", "objective": "아자크 습지대로 이동하기"}],
            [{"title": "오탐", "objective": "케스틴에게 대화하기"}],
            ["그렐우드"],
            ["수수께끼의 그늘"],
        ):
            assert (
                town_goal.resolve_goal(
                    "클리어펠 야영지",
                    quests,
                    zones,
                    log_zone="클리어펠 야영지",
                    observed_at=1_700_000_000.0,
                    now=1_700_000_005.0,
                )
                is None
            )

    def test_conflicting_place_matches_and_ambiguous_or_disconnected_routes_fail_closed(self) -> None:
        zones = _bundled_zones()
        assert (
            town_goal.resolve_goal(
                "클리어펠 야영지",
                [{"title": "갈림길", "objective": "붉은 골짜기 또는 으스스한 덩굴로 이동하기"}],
                zones,
                log_zone="클리어펠 야영지",
                observed_at=1_700_000_000.0,
                now=1_700_000_005.0,
            )
            is None
        )
        assert (
            town_goal.resolve_goal(
                "클리어펠 야영지",
                [
                    {"title": "퀘스트1", "objective": "진흙 토굴로 이동하기"},
                    {"title": "퀘스트2", "objective": "그렐우드로 이동하기"},
                ],
                zones,
                log_zone="클리어펠 야영지",
                observed_at=1_700_000_000.0,
                now=1_700_000_005.0,
            )
            is None
        )
        assert (
            town_goal.resolve_goal(
                "클리어펠 야영지",
                [
                    {"title": "퀘스트1", "objective": "미지의 동굴로 이동하기"},
                    {"title": "퀘스트2", "objective": "그렐우드로 이동하기"},
                ],
                zones,
                log_zone="클리어펠 야영지",
                observed_at=1_700_000_000.0,
                now=1_700_000_005.0,
            )
            is None
        )

        diamond = _diamond_zones()
        assert (
            town_goal.resolve_goal(
                "시작 마을",
                [{"title": "성소", "objective": "목표 성소로 이동하기"}],
                diamond,
                log_zone="시작 마을",
                observed_at=1_700_000_000.0,
                now=1_700_000_005.0,
            )
            is None
        )
        assert (
            town_goal.resolve_goal(
                "시작 마을",
                [{"title": "섬", "objective": "고립된 섬으로 이동하기"}],
                diamond,
                log_zone="시작 마을",
                observed_at=1_700_000_000.0,
                now=1_700_000_005.0,
            )
            is None
        )

    def test_duplicate_alias_across_two_zones_fails_closed(self) -> None:
        ambiguous_zones = [
            {
                "name_ko": "마을",
                "is_town": True,
                "connected_zones": ["동굴 A", "동굴 B"],
            },
            {
                "name_ko": "동굴 A",
                "aliases_ko": ["어두운 동굴"],
                "connected_zones": ["마을"],
            },
            {
                "name_ko": "동굴 B",
                "aliases_ko": ["어두운 동굴"],
                "connected_zones": ["마을"],
            },
        ]
        assert (
            town_goal.resolve_goal(
                "마을",
                [{"title": "동굴", "objective": "어두운 동굴로 이동하기"}],
                ambiguous_zones,
                log_zone="마을",
                observed_at=1_700_000_000.0,
                now=1_700_000_005.0,
            )
            is None
        )

    def test_no_raw_user_text_chat_or_id_in_resolved_payload(self) -> None:
        zones = _bundled_zones()
        quests = [
            {
                "title": "수수께끼의 그늘",
                "objective": "그렐우드로 이동하기",
                "account_id": "ACC-9999",
                "character_name": "SecretChar",
                "chat": "#global hello",
            }
        ]
        result = town_goal.resolve_goal(
            "클리어펠 야영지",
            quests,
            zones,
            log_zone="클리어펠 야영지",
            observed_at=1_700_000_000.0,
            now=1_700_000_002.0,
        )
        assert result is not None
        assert set(result.keys()) == {"version", "zone", "target", "quest_target", "observed_at"}
        serialized = json.dumps(result, ensure_ascii=False)
        for forbidden in ("ACC-9999", "SecretChar", "#global", "수수께끼의 그늘", "이동하기"):
            assert forbidden not in serialized


class TestPublishAndReadGoal:
    def test_atomic_publish_verify_and_read_roundtrip(self, tmp_path: Path) -> None:
        root = tmp_path / "training"
        goal = {
            "version": 1,
            "zone": "클리어펠 야영지",
            "target": "클리어펠",
            "quest_target": "그렐우드",
            "observed_at": 1_700_000_000.0,
        }
        stored = town_goal.publish_goal(root, goal)
        assert stored == goal

        goal_file = root / "town_goal.json"
        assert goal_file.is_file()
        raw = json.loads(goal_file.read_text(encoding="utf-8"))
        assert raw == goal
        assert [p.name for p in root.iterdir()] == ["town_goal.json"]

        loaded = town_goal.read_goal(
            root,
            log_zone="클리어펠 야영지",
            now=1_700_000_045.0,
        )
        assert loaded == goal

    def test_publish_none_or_invalid_clears_existing_goal(self, tmp_path: Path) -> None:
        root = tmp_path / "training"
        valid = {
            "version": 1,
            "zone": "클리어펠 야영지",
            "target": "클리어펠",
            "quest_target": "그렐우드",
            "observed_at": 1_700_000_000.0,
        }
        assert town_goal.publish_goal(root, valid) == valid
        assert (root / "town_goal.json").exists()

        assert town_goal.publish_goal(root, None) is None
        assert not (root / "town_goal.json").exists()

        assert town_goal.publish_goal(root, valid) == valid
        tampered = dict(valid, user_id="12345", chat="secret")
        assert town_goal.publish_goal(root, tampered) is None
        assert not (root / "town_goal.json").exists()

        assert town_goal.publish_goal(root, valid) == valid
        bad_version = dict(valid, version=2)
        assert town_goal.publish_goal(root, bad_version) is None
        assert not (root / "town_goal.json").exists()

        same_hop = dict(valid, target="클리어펠 야영지")
        assert town_goal.publish_goal(root, same_hop) is None
        assert not (root / "town_goal.json").exists()

    def test_read_goal_invalidates_stale_future_mismatched_and_tampered_files(self, tmp_path: Path) -> None:
        root = tmp_path / "training"
        goal_file = root / "town_goal.json"
        valid = {
            "version": 1,
            "zone": "클리어펠 야영지",
            "target": "클리어펠",
            "quest_target": "그렐우드",
            "observed_at": 1_700_000_000.0,
        }

        town_goal.publish_goal(root, valid)
        assert town_goal.read_goal(root, log_zone="클리어펠 야영지", now=1_700_000_045.1) is None
        assert not goal_file.exists()

        town_goal.publish_goal(root, valid)
        assert town_goal.read_goal(root, log_zone="클리어펠 야영지", now=1_699_999_999.0) is None
        assert not goal_file.exists()

        town_goal.publish_goal(root, valid)
        assert town_goal.read_goal(root, log_zone="클리어펠", now=1_700_000_010.0) is None
        assert not goal_file.exists()

        root.mkdir(parents=True, exist_ok=True)
        goal_file.write_text(
            json.dumps(dict(valid, raw_text="leaked"), ensure_ascii=False),
            encoding="utf-8",
        )
        assert town_goal.read_goal(root, log_zone="클리어펠 야영지", now=1_700_000_010.0) is None
        assert not goal_file.exists()

        goal_file.write_text("{not valid json", encoding="utf-8")
        assert town_goal.read_goal(root, log_zone="클리어펠 야영지", now=1_700_000_010.0) is None
        assert not goal_file.exists()

    def test_publish_and_read_reject_network_root(self) -> None:
        unc_root = Path(r"\\fileserver\share\training")
        valid = {
            "version": 1,
            "zone": "클리어펠 야영지",
            "target": "클리어펠",
            "quest_target": "그렐우드",
            "observed_at": 1_700_000_000.0,
        }
        assert town_goal.publish_goal(unc_root, valid) is None
        assert town_goal.read_goal(unc_root, log_zone="클리어펠 야영지", now=1_700_000_005.0) is None


class TestLatestZone:
    def test_latest_zone_parses_recent_korean_and_english_entries(self, tmp_path: Path) -> None:
        zones = _bundled_zones()
        log_file = tmp_path / "KakaoClient.txt"
        log_file.write_text(
            "\n".join(
                [
                    "2026/04/01 12:00:00 100 [INFO Client 1] [SCENE] Set Source [강둑]",
                    "2026/04/01 12:01:00 200 [INFO Client 1] [LOADING SCREEN] (클리어펠 야영지) Duration = 1.92 seconds",
                    "2026/04/01 12:02:00 300 [INFO Client 1] : 붉은 계곡에 진입했습니다.",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        assert town_goal.latest_zone(log_file, zones) == "붉은 골짜기"

        log_file.write_text(
            "2026/04/01 12:03:00 400 [INFO Client 1] : You have entered Clearfell Encampment.\n",
            encoding="utf-8",
        )
        assert town_goal.latest_zone(log_file, zones) == "클리어펠 야영지"

    def test_latest_zone_ignores_chat_spoofing_party_joins_and_non_zone_scenes(self, tmp_path: Path) -> None:
        zones = _bundled_zones()
        log_file = tmp_path / "KakaoClient.txt"
        log_file.write_text(
            "\n".join(
                [
                    "2026/04/01 12:00:00 100 [INFO Client 1] [SCENE] Set Source [클리어펠 야영지]",
                    "2026/04/01 12:00:10 110 [INFO Client 1] #GlobalUser: 그렐우드에 진입했습니다.",
                    "2026/04/01 12:00:11 111 [INFO Client 1] $Trader: You have entered The Grellwood.",
                    "2026/04/01 12:00:12 112 [INFO Client 1] @From Spoofer: [SCENE] Set Source [그렐우드]",
                    "2026/04/01 12:00:13 113 [INFO Client 1] : 친구님이 그렐우드에 진입했습니다.",
                    "2026/04/01 12:00:14 114 [INFO Client 1] [SCENE] Set Source [(null)]",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        assert town_goal.latest_zone(log_file, zones) == "클리어펠 야영지"

    def test_latest_zone_rejects_missing_dir_and_empty_file(self, tmp_path: Path) -> None:
        zones = _bundled_zones()
        assert town_goal.latest_zone(tmp_path / "missing.txt", zones) is None
        assert town_goal.latest_zone(tmp_path, zones) is None
        empty = tmp_path / "empty.txt"
        empty.write_bytes(b"")
        assert town_goal.latest_zone(empty, zones) is None

    def test_latest_zone_handles_kakao_entered_variants_and_reparse_rejection(self, tmp_path: Path) -> None:
        zones = _bundled_zones()
        log_file = tmp_path / "KakaoClient.txt"
        log_file.write_text(
            "2026/04/01 12:00:00 100 [INFO KakaoClient 42] : 오검 농지에 들어왔습니다.\n",
            encoding="utf-8",
        )
        assert town_goal.latest_zone(log_file, zones) == "오검 농지"
        with patch.object(town_goal, "_is_reparse_or_link", return_value=True):
            assert town_goal.latest_zone(log_file, zones) is None

    def test_unconnected_entrance_pair_and_locked_objective_fail_closed(self) -> None:
        zones = _bundled_zones()
        assert (
            town_goal.resolve_goal(
                "클리어펠 야영지",
                [{"title": "이상한 퀘스트", "objective": "그렐우드에 있는 밀림 유적 입구 찾기"}],
                zones,
                log_zone="클리어펠 야영지",
                observed_at=1_700_000_000.0,
                now=1_700_000_005.0,
            )
            is None
        )
        assert (
            town_goal.resolve_goal(
                "클리어펠 야영지",
                [{"title": "잠김", "objective": "그렐우드 이동 불가"}],
                zones,
                log_zone="클리어펠 야영지",
                observed_at=1_700_000_000.0,
                now=1_700_000_005.0,
            )
            is None
        )

    def test_publish_none_on_missing_root_and_empty_log_zone_on_read(self, tmp_path: Path) -> None:
        missing_root = tmp_path / "never_created"
        assert town_goal.publish_goal(missing_root, None) is None
        assert not missing_root.exists()

        root = tmp_path / "training"
        goal = {
            "version": 1,
            "zone": "클리어펠 야영지",
            "target": "클리어펠",
            "quest_target": "그렐우드",
            "observed_at": 1_700_000_000.0,
        }
        assert town_goal.publish_goal(root, goal) == goal
        assert town_goal.read_goal(root, log_zone="", now=1_700_000_005.0) is None
        assert (root / "town_goal.json").exists()
        assert town_goal.read_goal(root, log_zone="클리어펠 야영지", now=1_700_000_005.0) == goal

    def test_module_never_imports_game_input_modules(self) -> None:
        source = (Path(__file__).resolve().parent.parent / "play_runtime" / "vision_town_goal.py").read_text(
            encoding="utf-8"
        )
        for forbidden in ("SendInput", "mouse_event", "keybd_event", "vision_actions", "computer"):
            assert forbidden not in source

    def test_latest_zone_fails_closed_on_unknown_latest_zone_or_session_end(self, tmp_path: Path) -> None:
        zones = _bundled_zones()
        log_file = tmp_path / "KakaoClient.txt"
        log_file.write_text(
            "\n".join(
                [
                    "2026/04/01 12:00:00 100 [INFO Client 1] [SCENE] Set Source [클리어펠 야영지]",
                    "2026/04/01 12:05:00 200 [INFO Client 1] [SCENE] Set Source [미지의 차원]",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        assert town_goal.latest_zone(log_file, zones) is None

        log_file.write_text(
            "\n".join(
                [
                    "2026/04/01 12:00:00 100 [INFO Client 1] [SCENE] Set Source [클리어펠 야영지]",
                    "2026/04/01 12:06:00 300 [INFO Client 1] [SCENE] Set Source [login]",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        assert town_goal.latest_zone(log_file, zones) is None

    def test_latest_zone_bounds_tail_read_on_large_log(self, tmp_path: Path) -> None:
        zones = _bundled_zones()
        log_file = tmp_path / "KakaoClient.txt"
        filler = ("2026/04/01 12:00:00 100 [INFO Client 1] idle heartbeat line padding 0123456789\n") * 5000
        old_zone = "2026/04/01 11:00:00 100 [INFO Client 1] [SCENE] Set Source [클리어펠 야영지]\n"
        log_file.write_text(old_zone + filler, encoding="utf-8")
        assert log_file.stat().st_size > town_goal.MAX_LOG_TAIL_BYTES
        assert town_goal.latest_zone(log_file, zones) is None

        with log_file.open("a", encoding="utf-8") as fp:
            fp.write("2026/04/01 12:30:00 900 [INFO Client 1] [SCENE] Set Source [지구라트 야영지]\n")
        assert town_goal.latest_zone(log_file, zones) == "지구라트 야영지"

    def test_latest_zone_rejects_network_and_device_paths_without_opening(self) -> None:
        zones = _bundled_zones()
        network_paths = (
            Path(r"\\server\share\KakaoClient.txt"),
            Path("//server/share/Client.txt"),
            Path(r"\\?\UNC\server\share\Client.txt"),
            Path(r"\\.\pipe\poe2_log"),
            "smb://server/share/Client.txt",
            "file://server/share/Client.txt",
        )
        with patch("os.lstat", side_effect=AssertionError("must reject before lstat")):
            for bad in network_paths:
                assert town_goal.latest_zone(bad, zones) is None

    def test_latest_zone_rejects_mapped_remote_drive(self, tmp_path: Path) -> None:
        zones = _bundled_zones()
        log_file = tmp_path / "KakaoClient.txt"
        log_file.write_text(
            "2026/04/01 12:00:00 100 [INFO Client 1] [SCENE] Set Source [클리어펠 야영지]\n",
            encoding="utf-8",
        )
        with patch.object(town_goal, "_is_remote_drive", return_value=True):
            assert town_goal.latest_zone(log_file, zones) is None
