"""POE2 오버레이 앱 데이터 로더 및 사용자 상태 저장 모듈.

data/ 폴더의 JSON 파일이 존재하면 우선 로드하고,
아직 파일이 없거나 일부 키가 비어 있어도 내장 폴백 데이터로 크래시 없이 동작합니다.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

BASE_DIR = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent
)
DATA_DIR = BASE_DIR / "data"


def default_user_state_path() -> Path:
    """업데이트/재설치 시에도 사용자 설정이 유지되는 영구 user_state.json 경로를 반환합니다."""
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        return Path(appdata) / "Poe2Guide" / "user_state.json"
    return BASE_DIR / "user_state.json"


STATE_FILE = default_user_state_path()


DEFAULT_ACTS_ZONES: Dict[str, Any] = {
    "kakao_default_paths": [
        r"C:\Kakaogames\Path of Exile2\logs\KakaoClient.txt",
        r"C:\Kakaogames\Path of Exile2\logs\LatestClient.txt",
        r"D:\Kakaogames\Path of Exile2\logs\KakaoClient.txt",
        r"C:\Daum Games\Path of Exile 2\logs\KakaoClient.txt",
        r"D:\Daum Games\Path of Exile 2\logs\KakaoClient.txt",
        r"C:\KakaoGames\Path of Exile 2\logs\KakaoClient.txt",
        r"D:\KakaoGames\Path of Exile 2\logs\KakaoClient.txt",
        r"C:\Program Files (x86)\Grinding Gear Games\Path of Exile 2\logs\Client.txt",
        r"C:\Program Files (x86)\Steam\steamapps\common\Path of Exile 2\logs\Client.txt",
        r"D:\SteamLibrary\steamapps\common\Path of Exile 2\logs\Client.txt",
    ],
    "log_patterns": {
        "zone_ko": r":\s*(.+?)(?:에|으로)\s*(?:진입했습니다|입장했습니다)\.?\s*$",
        "zone_en": r":\s*You have entered\s+(.+?)\.?\s*$",
        "level_ko": r":\s*.+?(?:이\(가\)|가|이)\s*(\d+)\s*레벨(?:이 되었습니다|을 달성했습니다)\.?\s*$",
        "level_en": r":\s*.+?\s+is now level\s+(\d+)\.?\s*$",
    },
    "zones": [
        {
            "id": "a1_clearfell_encampment",
            "act": 1,
            "name_ko": "클리어펠 야영지",
            "name_en": "Clearfell Encampment",
            "level_range": "1-4",
            "todo": [
                "상점에서 이동속도 장화·물리/번개 피해 활 확인",
                "번개 화살 + 피뢰침 스킬 젬 세팅 (Lv.14 전까지 번개 육성)",
            ],
            "next_zone_ko": "클리어펠 → 그렐우드",
            "tip": "초반에는 번개 화살 + 피뢰침 조합이 아이스샷보다 훨씬 빠릅니다.",
        },
        {
            "id": "a1_clearfell",
            "act": 1,
            "name_ko": "클리어펠",
            "name_en": "Clearfell",
            "level_range": "2-5",
            "todo": [
                "냉기 저항 보너스를 주는 베이라(Beira) 처치",
                "진흙 굴(Mud Burrow) 입구 확인 후 메인 퀘스트 진행",
            ],
            "next_zone_ko": "그렐우드 (The Grelwood)",
            "tip": "보스 발밑에 피뢰침 3~4개 설치 후 번개 화살 연사!",
        },
        {
            "id": "a1_hunting_grounds",
            "act": 1,
            "name_ko": "사냥터",
            "name_en": "The Hunting Grounds",
            "level_range": "10-13",
            "todo": [
                "까마귀 종(Crowbell) 처치로 패시브 포인트 +2 획득",
                "Lv.11 감시자 활(Warden Bow) 베이스 교체 확인",
            ],
            "next_zone_ko": "오검 농지 (Ogham Farmlands)",
            "tip": "활 기본 피해가 곧 딜입니다. 5~10레벨마다 꼭 활을 바꾸세요.",
        },
        {
            "id": "a2_vastiri_outskirts",
            "act": 2,
            "name_ko": "바스티리 외곽",
            "name_en": "Vastiri Outskirts",
            "level_range": "16-19",
            "todo": [
                "Lv.16 만곡궁(Recurve Bow) 제작/구매로 무기 업그레이드",
                "천둥의 전령(Herald of Thunder) 활성화 및 생명력·저항 보강",
            ],
            "next_zone_ko": "아두라 대상 (Ardura Caravan) → 모돈 채석장",
            "tip": "액트 2부터 보스 원소 피해가 아픕니다. 저항과 생명력을 챙기세요.",
        },
        {
            "id": "a2_trial_sekhemas",
            "act": 2,
            "name_ko": "세케마의 시련",
            "name_en": "Trial of the Sekhemas",
            "level_range": "22-26",
            "todo": [
                "1차 전직(데드아이) 완료: 근접 사격(Point Blank) 우선 투자",
                "명예(Honour) 보호를 위해 회피 + 장거리 카이팅 유지",
            ],
            "next_zone_ko": "케스 (Keth) → 드레드노트",
            "tip": "근접 사격을 찍으면 보스전 근거리 화력이 체감될 정도로 올라갑니다.",
        },
        {
            "id": "a3_ziggurat_encampment",
            "act": 3,
            "name_ko": "지구라트 야영지",
            "name_en": "Ziggurat Encampment",
            "level_range": "31-35",
            "todo": [
                "★ Lv.14(5레벨 젬) 전환 타이밍! '얼음 화살(Ice Shot)' 해금 (맵핑 주력)",
                "천둥의 전령 → '얼음의 전령(Herald of Ice)' 교체",
                "보스 주력 '저격(Snipe)' + 동결의 징표(Freezing Mark) 세팅 (무기 세트 2 활용)",
                "Lv.33 광신도 활(Cultist Bow) / 쌍줄 활(Dualstring Bow) 교체",
            ],
            "next_zone_ko": "정글 폐허 (Jungle Ruins) → 혼돈의 사원",
            "tip": "첫 하급 쥬얼러 오브는 '저격', 두 번째는 '얼음 화살'에 사용하세요.",
        },
        {
            "id": "a3_jungle_ruins",
            "act": 3,
            "name_ko": "정글 폐허",
            "name_en": "Jungle Ruins",
            "level_range": "33-37",
            "todo": [
                "은빛 주먹(Silverfist) 처치로 패시브 포인트 +2 확보",
                "아이스샷 + 얼음의 전령 연쇄 시폭 체감 및 마나 수급 점검",
            ],
            "next_zone_ko": "독액 납골당 → 침수된 도시",
            "tip": "보스는 얼음 화살로 동결 후 저격 집중 유지, 완벽한 타이밍에 직접 명중해 동결 소모로 폭발 강화!",
        },
        {
            "id": "a4_act4_hub",
            "act": 4,
            "name_ko": "킹스마치",
            "name_en": "Kingsmarch",
            "level_range": "41-48",
            "todo": [
                "Lv.45 포격 활(Artillery Bow) 베이스 업그레이드 준비",
                "2차 전직 '끝없는 탄약(Endless Munitions)' 완료 여부 점검",
                "화염/냉기/번개 저항 60~75% 맞추기",
            ],
            "next_zone_ko": "액트 4~5 메인 지역 진행",
            "tip": "추가 투사체(끝없는 탄약)를 찍으면 얼음 화살 맵핑이 완전히 달라집니다.",
        },
        {
            "id": "a5_act5_progression",
            "act": 5,
            "name_ko": "액트 5 진행 구간",
            "name_en": "Act 5 Progression",
            "level_range": "48-55",
            "todo": [
                "회피 + 생명력 방어구 티어 업그레이드 (생명력 2,000+ 목표)",
                "3차 전직 '몰려드는 바람(Gathering Winds)' 순풍 기동력 확보",
            ],
            "next_zone_ko": "액트 6 진입",
            "tip": "치명타 확률을 올릴수록 적이 훨씬 빠르게 동결되어 안전해집니다.",
        },
        {
            "id": "a6_endgame_prep",
            "act": 6,
            "name_ko": "액트 6 / 아틀라스 진입",
            "name_en": "The Ziggurat Refuge",
            "level_range": "56-65",
            "todo": [
                "원소 저항 75% 캡 & 생명력 2,500+ 달성 후 초반 맵핑 진입",
                "보조 젬 요구 힘/지능 능력치를 반지·목걸이에서 정리",
                "회피 + 에너지 보호막 하이브리드 전환 준비",
            ],
            "next_zone_ko": "엔드게임 아틀라스 (초반 웨이스트스톤 맵핑)",
            "tip": "맵핑 진입 직전 활 DPS와 장화 이속 25~30%를 우선 확보하세요.",
        },
    ],
}


DEFAULT_PASSIVE_PROGRESSION: Dict[str, Any] = {
    "stages": [
        {
            "id": "stage_1_lightning",
            "title": "1단계: 액트 1~2 번개 스타팅 (Lv.1~30)",
            "level_min": 1,
            "level_max": 30,
            "summary": "Lv.14(5레벨 젬) 아이스샷 해금 전까지 투사체 피해·공격 속도·번개/원소 피해 위주로 빠르게 밀어 올립니다.",
            "take_next": [
                {"name_ko": "숙련된 본능 (Honed Instincts)", "name_en": "Honed Instincts", "reason": "초반 투사체 피해 및 공격 속도 확보"},
                {"name_ko": "매의 기술 (Falcon Technique)", "name_en": "Falcon Technique", "reason": "민첩 비례 공격 속도로 쾌적한 샷감"},
                {"name_ko": "관통하는 화살 (Piercing Shot)", "name_en": "Piercing Shot", "reason": "번개 화살·피뢰침 잡몹 정리 효율 극대화"},
                {"name_ko": "원소 집중 노드 (Elemental Focus)", "name_en": "Elemental Damage Cluster", "reason": "액트 3 냉기 전환 후에도 그대로 유지되는 공용 딜"},
            ],
            "respec_remove": [],
            "respec_add": [],
            "ascendancy_tip": "1차 전직(액트 2): 근접 사격(Point Blank) — 보스전 근거리 폭딜 20% 증폭",
            "anoint_tip": "초반 성유 불필요 (액트 3 이후 냉기/동결 노드 성유 준비)",
        },
        {
            "id": "stage_2_iceshot_swap",
            "title": "2단계: Lv.14 아이스샷 전환 & 리스펙 (Lv.14~44)",
            "level_min": 14,
            "level_max": 44,
            "summary": "5레벨 젬(Lv.14)으로 얼음 화살(맵핑)·저격(보스 주력)·얼음의 전령에 진입하는 핵심 분기점! 초반 번개 전용 노드를 빼고 냉기·동결 축적 노드로 바꿔 찍습니다.",
            "take_next": [
                {"name_ko": "얼음의 심장 (Heart of Ice)", "name_en": "Heart of Ice", "reason": "냉기 피해 및 냉기 저항 관통 확보"},
                {"name_ko": "끝없는 눈보라 (Endless Blizzard)", "name_en": "Endless Blizzard", "reason": "잡몹 즉시 동결 → 얼음의 전령 연쇄 시폭 발동"},
                {"name_ko": "중량 탄약 (Heavy Ammunition)", "name_en": "Heavy Ammunition", "reason": "저격(Snipe) 보스전 한 방 화력 극대화"},
            ],
            "respec_remove": [
                {"name_ko": "번개 전용 피해 노드", "name_en": "Lightning Damage / Shock Nodes", "reason": "번개 화살·피뢰침 졸업으로 불필요"},
                {"name_ko": "초반 임시 관통 보조 노드", "name_en": "Early Pierce Travel Nodes", "reason": "얼음 화살은 갈래(Fork) 보조와 시폭으로 정리"},
            ],
            "respec_add": [
                {"name_ko": "냉기 피해 & 동결 축적 클러스터", "name_en": "Cold Damage & Freeze Buildup", "reason": "얼음 화살 동결 확률과 시폭 데미지 핵심"},
                {"name_ko": "징표 효과 증가 (무기 세트 2)", "name_en": "Mark Effect Cluster", "reason": "동결의 징표(Freezing Mark) 효율 극대화"},
            ],
            "ascendancy_tip": "2차 전직(액트 3~4): 끝없는 탄약(Endless Munitions) — 투사체 추가 발사로 맵핑 2배 쾌적",
            "anoint_tip": "초반 추천 성유: 동결 축적 또는 공격 속도 계열 저가 성유",
        },
        {
            "id": "stage_3_freeze_crit",
            "title": "3단계: 액트 4~6 치명타·동결 완성 (Lv.45~60)",
            "level_min": 45,
            "level_max": 60,
            "summary": "치명타 확률과 치명타 피해 배율을 끌어올려 보스도 안정적으로 얼리고 저격으로 삭제하는 구간입니다.",
            "take_next": [
                {"name_ko": "치명적인 힘 (Deadly Force)", "name_en": "Deadly Force", "reason": "치명타 = 확정 동결 축적 + 저격 폭딜"},
                {"name_ko": "강화 반사신경 (Enhanced Reflexes)", "name_en": "Enhanced Reflexes", "reason": "액트 5~6 고화력 구간 생존력 확보"},
                {"name_ko": "화살 장인 (Master Fletching)", "name_en": "Master Fletching", "reason": "화살통 옵션 보너스 증폭으로 가성비 최고"},
            ],
            "respec_remove": [
                {"name_ko": "초반 깡명중/임시 능력치 노드", "name_en": "Early Flat Accuracy / Temp Stat Nodes", "reason": "장비에서 능력치 해결 후 딜·치명타로 회수"},
            ],
            "respec_add": [
                {"name_ko": "치명타 배율 & 화살통 보너스", "name_en": "Crit Multi & Quiver Effect", "reason": "후반 스케일링 핵심 구간 진입"},
            ],
            "ascendancy_tip": "3차 전직: 몰려드는 바람(Gathering Winds) — 순풍(Tailwind)으로 이속·공속 대폭 상승",
            "anoint_tip": "추천 성유: Master Fletching(화살통 효과) 또는 Cold Exposure/Freeze 계열",
        },
        {
            "id": "stage_4_early_mapping",
            "title": "4단계: 초반 맵핑 & 하이브리드 전환 (Lv.61+)",
            "level_min": 61,
            "level_max": 100,
            "summary": "아틀라스 초반 맵핑 진입 후 순수 회피에서 회피 + 에너지 보호막(ES) 하이브리드 방어 구조로 전환합니다.",
            "take_next": [
                {"name_ko": "기만의 가면 (Subterfuge Mask)", "name_en": "Subterfuge Mask", "reason": "투구 회피/ES 시너지로 원샷 방지"},
                {"name_ko": "영체 수호 (Spectral Ward)", "name_en": "Spectral Ward", "reason": "갑옷 회피 기반 추가 에너지 보호막 확보"},
                {"name_ko": "주얼 소켓 개방", "name_en": "Jewel Sockets", "reason": "냉기 피해·공속·치명타·동결 축적 주얼 장착"},
            ],
            "respec_remove": [
                {"name_ko": "초반 순수 회피/생명력 저효율 노드", "name_en": "Early Pure Life/Evasion Filler", "reason": "하이브리드 ES + 치명타 극대화 포인트 확보"},
            ],
            "respec_add": [
                {"name_ko": "회피/ES 하이브리드 & 주얼 소켓", "name_en": "EV/ES Hybrid & Jewel Sockets", "reason": "고티어 맵핑 생존력과 화력 동시 완성"},
            ],
            "ascendancy_tip": "4차 전직: 신기루 명사수(Mirage Deadeye) — 활 공격을 복제하는 신기루로 최종 DPS 완성",
            "anoint_tip": "엔드게임 추천 성유: Subterfuge Mask / Overwhelming Strike / Heart of Ice",
        },
    ]
}


DEFAULT_ITEM_EVAL_RULES: Dict[str, Any] = {
    "build_name": "데드아이 아이스샷 (POE2 1.0)",
    "slots": {
        "bow": {
            "label_ko": "활 (주무기)",
            "class_keywords": ["활", "Bow", "Bows"],
            "good_mods": [
                {"pattern": r"(냉기 피해 추가|Adds .* Cold Damage)", "label": "플랫 냉기 피해", "weight": 35},
                {"pattern": r"(물리 피해 .* 증가|increased Physical Damage)", "label": "물리 피해 % 증가", "weight": 30},
                {"pattern": r"(물리 피해 추가|Adds .* Physical Damage)", "label": "플랫 물리 피해", "weight": 25},
                {"pattern": r"(공격 속도|Attack Speed)", "label": "공격 속도", "weight": 25},
                {"pattern": r"(치명타 확률|Critical Hit Chance|Critical Strike Chance)", "label": "치명타 확률", "weight": 25},
                {"pattern": r"(투사체 스킬의 레벨|Level of all Projectile Skills)", "label": "투사체 스킬 레벨 +", "weight": 30},
                {"pattern": r"(추가 화살|fires an additional Arrow|additional Projectile)", "label": "추가 화살 발사", "weight": 35},
                {"pattern": r"(원소 피해|Elemental Damage with Attacks)", "label": "공격 원소 피해", "weight": 20},
            ],
            "stage_tip": "활은 최우선 교체 부위! 플랫 냉기/물리 피해 + 공속/치명타 조합이면 즉시 교체하세요.",
        },
        "quiver": {
            "label_ko": "화살통",
            "class_keywords": ["화살통", "Quiver", "Quivers"],
            "good_mods": [
                {"pattern": r"(냉기 피해 추가|Adds .* Cold Damage)", "label": "플랫 냉기 피해", "weight": 30},
                {"pattern": r"(활 스킬로 주는 피해|Damage with Bow Skills)", "label": "활 스킬 피해", "weight": 30},
                {"pattern": r"(공격 속도|Attack Speed)", "label": "공격 속도", "weight": 25},
                {"pattern": r"(투사체 스킬의 레벨|Level of all Projectile Skills)", "label": "투사체 스킬 레벨 +", "weight": 35},
                {"pattern": r"(치명타|Critical)", "label": "치명타 확률/피해", "weight": 20},
                {"pattern": r"(투사체 속도|Projectile Speed)", "label": "투사체 속도", "weight": 15},
                {"pattern": r"(민첩|Dexterity)", "label": "민첩", "weight": 10},
            ],
            "stage_tip": "화살통은 플랫 냉기 피해 + 활 스킬 피해 + 공격 속도 + 투사체 젬 레벨이 핵심입니다.",
        },
        "boots": {
            "label_ko": "장화",
            "class_keywords": ["장화", "Boots"],
            "good_mods": [
                {"pattern": r"(이동 속도|Movement Speed)", "label": "이동 속도 (필수)", "weight": 45},
                {"pattern": r"(최대 생명력|to maximum Life)", "label": "최대 생명력", "weight": 30},
                {"pattern": r"(화염 저항|냉기 저항|번개 저항|모든 원소 저항|Fire Resistance|Cold Resistance|Lightning Resistance|all Elemental Resistances)", "label": "원소 저항", "weight": 25},
                {"pattern": r"(회피|Evasion)", "label": "회피", "weight": 15},
                {"pattern": r"(에너지 보호막|Energy Shield)", "label": "에너지 보호막", "weight": 15},
            ],
            "stage_tip": "장화는 이동 속도(20~35%)가 없으면 웬만하면 쓰지 마세요! 이속 + 생명력 + 저항이 정석.",
        },
        "gloves": {
            "label_ko": "장갑",
            "class_keywords": ["장갑", "Gloves"],
            "good_mods": [
                {"pattern": r"(냉기 피해 추가|Adds .* Cold Damage)", "label": "플랫 냉기 피해", "weight": 30},
                {"pattern": r"(물리 피해 추가|Adds .* Physical Damage)", "label": "플랫 물리 피해", "weight": 20},
                {"pattern": r"(공격 속도|Attack Speed)", "label": "공격 속도", "weight": 30},
                {"pattern": r"(최대 생명력|to maximum Life)", "label": "최대 생명력", "weight": 25},
                {"pattern": r"(화염 저항|냉기 저항|번개 저항|모든 원소 저항|Resistance)", "label": "원소 저항", "weight": 20},
            ],
            "stage_tip": "장갑은 공격 부위입니다. 공격 속도 + 플랫 냉기 피해 + 생명력/저항 조합이 베스트!",
        },
        "helmet": {
            "label_ko": "투구",
            "class_keywords": ["투구", "Helmet", "Helmets"],
            "good_mods": [
                {"pattern": r"(최대 생명력|to maximum Life)", "label": "최대 생명력", "weight": 35},
                {"pattern": r"(화염 저항|냉기 저항|번개 저항|모든 원소 저항|Resistance)", "label": "원소 저항", "weight": 30},
                {"pattern": r"(회피|Evasion)", "label": "회피", "weight": 20},
                {"pattern": r"(에너지 보호막|Energy Shield)", "label": "에너지 보호막", "weight": 20},
                {"pattern": r"(치명타 확률|Critical)", "label": "치명타 확률", "weight": 20},
                {"pattern": r"(힘|지능|Strength|Intelligence)", "label": "부족 능력치(힘/지능)", "weight": 15},
            ],
            "stage_tip": "투구는 생명력 + 저항 + 회피/ES 챙기는 핵심 방어 부위입니다.",
        },
        "body_armour": {
            "label_ko": "갑옷",
            "class_keywords": ["갑옷", "Body Armour", "Body Armours"],
            "good_mods": [
                {"pattern": r"(최대 생명력|to maximum Life)", "label": "최대 생명력", "weight": 35},
                {"pattern": r"(회피|Evasion)", "label": "높은 회피", "weight": 30},
                {"pattern": r"(에너지 보호막|Energy Shield)", "label": "에너지 보호막", "weight": 25},
                {"pattern": r"(화염 저항|냉기 저항|번개 저항|모든 원소 저항|Resistance)", "label": "원소 저항", "weight": 25},
                {"pattern": r"(정신력|Spirit)", "label": "정신력(Spirit)", "weight": 25},
            ],
            "stage_tip": "갑옷은 높은 회피(후반 회피+ES) + 생명력 + 저항, 정신력 붙으면 전령/오라 여유 확보!",
        },
        "ring": {
            "label_ko": "반지",
            "class_keywords": ["반지", "Ring", "Rings"],
            "good_mods": [
                {"pattern": r"(냉기 피해 추가|Adds .* Cold Damage)", "label": "플랫 냉기 피해", "weight": 30},
                {"pattern": r"(최대 생명력|to maximum Life)", "label": "최대 생명력", "weight": 25},
                {"pattern": r"(화염 저항|냉기 저항|번개 저항|모든 원소 저항|Resistance)", "label": "원소 저항", "weight": 25},
                {"pattern": r"(힘|지능|모든 능력치|Strength|Intelligence|all Attributes)", "label": "힘/지능 능력치", "weight": 20},
                {"pattern": r"(냉기 피해 .* 증가|increased Cold Damage)", "label": "냉기 피해 %", "weight": 20},
                {"pattern": r"(마나|Mana)", "label": "마나 수급/최대 마나", "weight": 15},
            ],
            "stage_tip": "반지는 부족한 저항·힘/지능을 메우면서 플랫 냉기 피해를 챙기기 좋습니다.",
        },
        "amulet": {
            "label_ko": "목걸이",
            "class_keywords": ["목걸이", "Amulet", "Amulets"],
            "good_mods": [
                {"pattern": r"(투사체 스킬의 레벨|Level of all Projectile Skills)", "label": "투사체 스킬 레벨 +", "weight": 40},
                {"pattern": r"(정신력|Spirit)", "label": "정신력(Spirit)", "weight": 35},
                {"pattern": r"(최대 생명력|to maximum Life)", "label": "최대 생명력", "weight": 25},
                {"pattern": r"(힘|지능|모든 능력치|Strength|Intelligence|all Attributes)", "label": "힘/지능 능력치", "weight": 25},
                {"pattern": r"(화염 저항|냉기 저항|번개 저항|모든 원소 저항|Resistance)", "label": "원소 저항", "weight": 20},
                {"pattern": r"(치명타|Critical)", "label": "치명타 확률/피해", "weight": 20},
            ],
            "stage_tip": "목걸이는 투사체 스킬 레벨, 정신력(Spirit), 부족한 힘/지능 보충에 최고입니다.",
        },
        "belt": {
            "label_ko": "허리띠",
            "class_keywords": ["허리띠", "Belt", "Belts"],
            "good_mods": [
                {"pattern": r"(최대 생명력|to maximum Life)", "label": "최대 생명력", "weight": 35},
                {"pattern": r"(화염 저항|냉기 저항|번개 저항|모든 원소 저항|Resistance)", "label": "원소 저항", "weight": 30},
                {"pattern": r"(힘|Strength)", "label": "힘(Strength)", "weight": 20},
                {"pattern": r"(호부 슬롯|Charm Slot)", "label": "추가 호부 슬롯", "weight": 25},
            ],
            "stage_tip": "허리띠는 생명력 + 원소 저항 + 힘 챙기기에 가장 무난합니다.",
        },
    },
}


def _load_json_with_fallback(filename: str, fallback: Dict[str, Any]) -> Dict[str, Any]:
    path = DATA_DIR / filename
    if not path.exists():
        return json.loads(json.dumps(fallback, ensure_ascii=False))
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            return json.loads(json.dumps(fallback, ensure_ascii=False))
        merged = json.loads(json.dumps(fallback, ensure_ascii=False))
        merged.update(raw)
        return merged
    except Exception:
        return json.loads(json.dumps(fallback, ensure_ascii=False))


class GuideDataStore:
    """data/ 폴더의 JSON 파일 3종을 로드·보관하며 언제든 리로드할 수 있습니다."""

    def __init__(self, data_dir: Optional[Path] = None) -> None:
        self.data_dir = data_dir or DATA_DIR
        self.acts_zones: Dict[str, Any] = {}
        self.passive_progression: Dict[str, Any] = {}
        self.item_eval_rules: Dict[str, Any] = {}
        self.loaded_files: Dict[str, bool] = {}
        self.reload()

    def reload(self) -> None:
        global DATA_DIR
        orig_dir = DATA_DIR
        try:
            DATA_DIR = self.data_dir
            self.loaded_files = {
                "acts_zones.json": (self.data_dir / "acts_zones.json").exists(),
                "passive_progression.json": (self.data_dir / "passive_progression.json").exists(),
                "item_eval_rules.json": (self.data_dir / "item_eval_rules.json").exists(),
            }
            self.acts_zones = _load_json_with_fallback("acts_zones.json", DEFAULT_ACTS_ZONES)
            self.passive_progression = _load_json_with_fallback("passive_progression.json", DEFAULT_PASSIVE_PROGRESSION)
            self.item_eval_rules = _load_json_with_fallback("item_eval_rules.json", DEFAULT_ITEM_EVAL_RULES)
        finally:
            DATA_DIR = orig_dir

    def get_zones(self) -> List[Dict[str, Any]]:
        return list(self.acts_zones.get("zones", []))

    def get_passive_stages(self) -> List[Dict[str, Any]]:
        return list(self.passive_progression.get("stages", []))

    def match_passive_stage(self, level: int) -> Dict[str, Any]:
        stages = self.get_passive_stages()
        if not stages:
            return DEFAULT_PASSIVE_PROGRESSION["stages"][0]
        for st in stages:
            lo = int(st.get("level_min", 1))
            hi = int(st.get("level_max", 100))
            if lo <= level <= hi:
                return st
        if level < int(stages[0].get("level_min", 1)):
            return stages[0]
        return stages[-1]

    def get_level_build_tip(self, level: int) -> str:
        if level < 6:
            return "Lv.1~5: 번개 화살과 피뢰침으로 액트 1 초반을 돌파하고 Lv.6(민첩 14, 미가공 스킬 젬 3레벨) 저격 해금을 준비하세요."
        if level < 14:
            return "Lv.6~13: 번개 화살과 보스 주력 저격(민첩 14, 미가공 스킬 젬 3레벨)으로 액트 1을 밀고, Lv.14(민첩 28, 미가공 스킬 젬 5레벨) 얼음 화살 전환을 준비하세요."
        if level <= 25:
            return "Lv.14~25: 물리 피해 80% 냉기 전환 맵핑과 동결 주력 얼음 화살(민첩 28, 미가공 스킬 젬 5레벨)로 전환하세요. 보스는 동결 후 저격 집중 유지, 완벽한 타이밍에 직접 명중해 동결 소모로 폭발을 강화합니다."
        if level < 41:
            return "Lv.26~40: 얼음 화살, 얼음의 전령, 전투 격분으로 사냥하고 보스는 동결 후 저격 직접 명중으로 마무리하세요. Lv.41(민첩 74, 미가공 스킬 젬 11레벨) 회오리 사격 해금을 준비합니다."
        if level < 56:
            return "Lv.41~55: 얼음 화살, 저격, 회오리 사격(민첩 74, 미가공 스킬 젬 11레벨) 3스킬 완성 구간입니다. 정지한 보스 근처에 회오리 1개를 깔고 얼음 화살을 쏴 반경 6m 감소 피해 복제 3발(확정 3배 아님, 7~8회 피격 또는 15초 소멸)로 보조하고, 동결되면 저격은 회오리를 피해 보스를 직접 조준하세요."
        return "Lv.56+: 원소 저항 75%와 생명력 2,500+를 맞추고 얼음 화살, 저격, 회오리 사격 3스킬로 엔드게임 맵핑과 보스를 진행하세요. 정지한 보스 옆 회오리 1개에 얼음 화살을 쏘고 동결 시 저격은 회오리를 피해 직접 조준합니다."


def load_user_state() -> Dict[str, Any]:
    defaults: Dict[str, Any] = {
        "checked_nodes": {},
        "log_path": "",
        "pos": None,
        "equipped_items": {},
        "passive_cal": {"dx": 0.0, "dy": 0.0, "scale": 1.0},
        "guide_active": True,
        "show_zone_tutorial": False,
        "show_passive_overlay": True,
        "show_item_toast": True,
        "show_status_pill": True,
        "auto_update_enabled": True,
    }
    if not STATE_FILE.exists():
        legacy_file = BASE_DIR / "user_state.json"
        if legacy_file != STATE_FILE and legacy_file.is_file():
            try:
                legacy_data = json.loads(legacy_file.read_text(encoding="utf-8"))
                if isinstance(legacy_data, dict):
                    defaults.update(legacy_data)
                    save_user_state(defaults)
                    return defaults
            except Exception:
                pass
        return defaults
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            defaults.update(data)
            return defaults
    except Exception:
        pass
    return defaults


def save_user_state(state: Dict[str, Any]) -> None:
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass
