"""Plain listing snapshots shared by the image and the approval dialog."""
import re
import time

from .gear_advice import resistance_lines
from .state import read

APPROVE = "장비 구매 승인|"
SLOTS = dict(boots="장화", helmet="투구", body="갑옷", gloves="장갑", ring="반지",
             belt="허리띠", amulet="목걸이", bow="활", quiver="화살통")


def supported(row):
    item = row["offer"]
    return bool(row["slot"] == "boots" and not row.get("confirmed")
                and re.fullmatch("[a-f0-9]{32}", str(row["id"]))
                and re.fullmatch("[a-f0-9]{64}", str(item.get("listing")))
                and item.get("currency", "exalted") == "exalted"
                and re.fullmatch("[1-9][0-9]{0,3}", str(item.get("exalted")))
                and re.fullmatch("[1-9][0-9]{0,4}", str(item.get("evasion")))
                and item.get("name") and item.get("mods") and row["current"].get("name"))


def ready(root, session, row):
    if not session or not session.is_alive() or not supported(row):
        return False
    live = session.live
    return (live.connected and not live.stop.is_set() and not live.computer.manual
            and not live.computer.storage and not live.order.stage
            and not (root/"continuous_stream_stop.flag").exists()
            and read(root/"gear"/(row["id"]+".json")) == row)


def values(data):
    if isinstance(data, dict):
        return [f"{k} {v}" for k, v in data.items()]
    return list(map(str, data)) if isinstance(data, list) else [str(data)] if data else []


def details(row):
    item, old = row["offer"], row["current"]
    stamp = time.strftime("%m/%d %H:%M", time.localtime(row["searched"]))
    fee = item.get("fee_gold", item.get("gold_fee", item.get("fee")))
    slot = SLOTS.get(row["slot"], old.get("slot_label_ko") or row["slot"])
    lines = [f"카카오 거래소 · {stamp} 조회", "매물 정보로 만든 이미지 · 실제 화면 캡처 아님",
             f'{slot} 교체 후보  |  캐릭터 Lv.{row["level"]}', str(item["name"]),
             f'가격 {item.get("exalted", "?")} 엑잘티드 오브',
             "수수료 " + (f"{fee} 골드" if fee is not None else "미확인")]
    req = values(item.get("requirements"))
    level = item.get("required_level", item.get("requiredLevel"))
    if level is not None or not any("레벨" in s or "level" in s.lower() for s in req):
        lines.append(f"요구 레벨 {level if level is not None else '미확인'}")
    lines.extend(req)
    for data, title in [(item, "후보 능력치와 옵션"), (old, "기존 장비 · 교체 후 보관")]:
        lines.extend(["", title])
        if data is old:
            lines.append(("실착 확인 · " if old.get("checked") else "등록 정보 · 실착 미확인 · ")
                         + str(old.get("name") or "이름 미확인"))
        if data.get("evasion") is not None:
            lines.append(f'회피 {data["evasion"]}')
        stats = [s for k in ("properties", "stats", "mods", "mod_labels") for s in values(data.get(k))]
        lines.extend(stats or ["옵션 미확인"])
    lines.extend(resistance_lines(item.get("resistance")))
    lines.extend(["", "추천 이유", str(row["reason"]), "", "기존 장비 판매·파괴 금지",
                  "가격·옵션·매물 변경 시 중단 · 대체 구매 불가",
                  "매물 번호", str(item.get("listing") or "미확인")])
    return "\n".join(lines)
