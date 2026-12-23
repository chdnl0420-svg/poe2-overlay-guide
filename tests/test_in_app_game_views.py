"""v1.0.68 인앱 게임 UI 3종(패시브 트리 · 스킬/젬 가공 · 장비 종이인형) + 5탭 + 공식 한글명 TDD 테스트."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import unittest
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent


class TestOfficialKoreanNames(unittest.TestCase):
    def test_passive_tree_layout_has_zero_english_only_and_official_notable_names(self) -> None:
        """data/passive_tree_layout.json의 137개 노드 중 영문-only name_ko가 0건이고 주요 28개 노드가 공식 한글명이어야 함."""
        layout_path = ROOT / "data" / "passive_tree_layout.json"
        data = json.loads(layout_path.read_text(encoding="utf-8"))
        nodes = data.get("nodes", [])
        self.assertGreaterEqual(len(nodes), 137)

        hangul_re = re.compile(r"[가-힣]")
        english_only = [
            (n.get("id"), n.get("name_ko"))
            for n in nodes
            if not hangul_re.search(str(n.get("name_ko", "")))
        ]
        self.assertEqual(english_only, [], f"영문만 남은 패시브 노드 발견: {english_only[:10]}")

        by_id = {str(n["id"]): str(n["name_ko"]) for n in nodes}
        expected_notables = {
            "4709": "근시",
            "9421": "관통하는 얼음",
            "12611": "원소 조종",
            "16142": "깊은 동결",
            "19337": "정밀 포화",
            "21380": "선제적 타격",
            "26107": "연 날리기",
            "26363": "지친 여행자",
            "27875": "전기 장군",
            "28992": "숙련된 본능",
            "30341": "화살 장인",
            "32683": "산의 정수",
            "34233": "몰입 상태",
            "34324": "영체 수호",
            "36931": "충격적인 공격",
            "38329": "살을 에는 서리",
            "42065": "쇄도하는 전류",
            "42781": "깔끔한 사격",
            "44756": "날렵한 징표",
            "48198": "안개 같은 걸음",
            "48974": "뇌화학적 변화",
            "49220": "물 같은 흐름",
            "51606": "이동의 자유",
            "51707": "강화 반사신경",
            "55193": "기만의 가면",
            "62984": "주의 깊은 인지",
            "63759": "중첩되는 독소",
            "63830": "질병의 징표",
        }
        for nid, expected_ko in expected_notables.items():
            self.assertEqual(by_id.get(nid), expected_ko, f"노드 {nid} 공식 한글명 불일치")

    def test_data_loader_passive_progression_uses_official_korean_names(self) -> None:
        """data_loader.py 내장 패시브 가이드가 공식 한글명을 사용해야 함."""
        import data_loader

        blob = json.dumps(data_loader.DEFAULT_PASSIVE_PROGRESSION, ensure_ascii=False)
        for official in (
            "숙련된 본능",
            "매의 기술",
            "얼음의 심장",
            "끝없는 눈보라",
            "중량 탄약",
            "치명적인 힘",
            "강화 반사신경",
            "화살 장인",
            "기만의 가면",
            "영체 수호",
        ):
            self.assertIn(official, blob, f"data_loader 패시브 가이드에 공식명 누락: {official}")


class TestInAppGameViews(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6 import QtWidgets

        cls._app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_in_app_passive_tree_widget_loads_toggles_and_recomputes_order(self) -> None:
        """InAppPassiveTreeWidget가 137개 노드를 로드하고 노드 클릭 토글 시 콜백·순서번호 재계산이 동작해야 함."""
        from in_app_game_views import InAppPassiveTreeWidget

        saved_calls = []
        w = InAppPassiveTreeWidget(on_allocated_changed=lambda ids: saved_calls.append(set(ids)))
        try:
            self.assertGreaterEqual(w.minimumHeight(), 460)
            self.assertGreaterEqual(len(w.nodes_dict), 137)
            self.assertEqual(w.nodes_dict["30341"]["name_ko"], "화살 장인")

            w.set_build_state(
                level=20,
                allocated_ids=set(),
                stage_summary="2단계 아이스샷 전환",
            )
            order_before = dict(w.unallocated_order)
            self.assertTrue(len(order_before) > 0, "미할당 추천 노드 순서 번호가 계산되어야 함")

            first_nid = min(order_before.items(), key=lambda kv: kv[1])[0]
            w.toggle_node_allocated(first_nid)
            self.assertIn(first_nid, w.allocated_ids)
            self.assertEqual(len(saved_calls), 1)
            self.assertIn(first_nid, saved_calls[0])
            self.assertNotIn(first_nid, w.unallocated_order)

            # 다시 클릭 시 해제
            w.toggle_node_allocated(first_nid)
            self.assertNotIn(first_nid, w.allocated_ids)
            self.assertIn(first_nid, w.unallocated_order)
        finally:
            w.close()
            self._app.processEvents()

    def test_in_app_skill_guide_widget_renders_sockets_bow_grid_and_spirit_cards(self) -> None:
        """InAppSkillGuideWidget가 레벨별 스킬 소켓 + 7행 활 젬 가공 그리드(23개) + 정신력 젬 카드를 공식 한글명으로 표시해야 함."""
        from in_app_game_views import InAppSkillGuideWidget

        w = InAppSkillGuideWidget()
        try:
            w.set_level(20)
            self.assertEqual(len(w.bow_gem_cards), 24, "활 젬 가공 그리드 24개 카드가 모두 렌더링되어야 함")
            self.assertIn("얼어붙는 포화", w.bow_gem_cards)
            self.assertIn("얼음 화살", w.bow_gem_cards)
            self.assertIn("저격", w.bow_gem_cards)
            self.assertTrue(w.is_bow_gem_recommended("얼음 화살"))
            self.assertTrue(w.is_bow_gem_recommended("저격"))
            self.assertFalse(w.is_bow_gem_recommended("얼어붙는 포화"))

            spirit_names = [c.property("gem_name") for c in w.spirit_cards]
            self.assertTrue(any("바람의 무희" in str(n) for n in spirit_names))
            self.assertTrue(any("얼음의 전령" in str(n) for n in spirit_names))
            self.assertGreaterEqual(len(w.skill_rows), 3)
        finally:
            w.close()
            self._app.processEvents()

    def test_in_app_equipment_paperdoll_widget_10_slots_and_equipped_vs_recommended(self) -> None:
        """InAppEquipmentPaperdollWidget가 10개 장비 슬롯을 배치하고 장착 중(✅)과 추천(🛒)을 구분해 표시해야 함."""
        from in_app_game_views import InAppEquipmentPaperdollWidget

        w = InAppEquipmentPaperdollWidget()
        try:
            self.assertEqual(len(w.slot_widgets), 10)
            for key in ("helmet", "amulet", "bow", "body", "quiver", "gloves", "ring1", "belt", "ring2", "boots"):
                self.assertIn(key, w.slot_widgets)

            w.update_gear(
                level=20,
                equipped_items={
                    "bow": {"name": "과부우박 조잡한 활", "score": 92, "grade": "S"},
                },
            )
            bow_text = w.slot_widgets["bow"].text()
            boots_text = w.slot_widgets["boots"].text()
            self.assertIn("✅", bow_text)
            self.assertIn("과부우박", bow_text)
            self.assertIn("🛒", boots_text)
            self.assertIn("방랑벽", boots_text)

            w.select_slot("boots")
            self.assertIn("방랑벽", w.lbl_slot_detail.text())
        finally:
            w.close()
            self._app.processEvents()

    def test_overlay_ui_5_tabs_and_ingame_ui_overlays_disabled_by_default(self) -> None:
        """앱 왼쪽 사이드바가 5탭이고, 기존 show_passive_overlay=True여도 새 기본값 show_ingame_ui_overlays=False로 게임 위 자동 오버레이가 꺼져 있어야 함."""
        from overlay_ui import Poe2OverlayWindow
        from ui_header_detector import UiHeaderState
        from win_utils import WindowRectInfo

        legacy_state = {"show_passive_overlay": True}
        with patch("overlay_ui.load_user_state", return_value=dict(legacy_state)):
            win = Poe2OverlayWindow()
        try:
            self.assertEqual(len(win.nav_buttons), 8)
            self.assertEqual(win.stack.count(), 8)
            labels = [b.text() for b in win.nav_buttons]
            self.assertIn("대시보드", labels[0])
            self.assertIn("스킬 추천", labels[1])
            self.assertIn("패시브 추천", labels[2])
            self.assertIn("아이템 추천", labels[3])
            self.assertIn("퀘스트 가이드", labels[4])
            self.assertIn("성장 로드맵", labels[5])
            self.assertIn("MCP", labels[6])
            self.assertIn("Gemini 자동 진행", labels[7])
            win.switch_page(7)
            self.assertIs(win.stack.currentWidget(), win.play_chat)
            win.switch_page(0)

            # 2) 게임 위 자동 UI 오버레이 기본 OFF 검증
            self.assertFalse(win.show_ingame_ui_overlays)
            self.assertFalse(win.show_passive_overlay)

            # 3) 폴링 시 게임 위 패시브/젬가공/스킬 오버레이가 절대 표시되지 않음
            win._last_poe_rect = WindowRectInfo(
                hwnd=12345,
                title="Path of Exile 2",
                class_name="POEWindowClass",
                left=0,
                top=0,
                right=1920,
                bottom=1080,
                width=1920,
                height=1080,
                is_minimized=False,
                is_foreground=True,
            )
            dummy_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
            hdr_passive = UiHeaderState(visible_panels={"passive", "gem_cutting", "skills"}, pause_minimap=True)
            with (
                patch.object(win, "_is_poe2_active_foreground", return_value=True),
                patch("overlay_ui.get_client_rect_physical", return_value=(0, 0, 1920, 1080)),
                patch("overlay_ui.capture_rect_physical_bgr", return_value=dummy_bgr),
                patch("overlay_ui.has_ui_header_templates", return_value=True),
                patch("overlay_ui.detect_ui_headers", return_value=hdr_passive),
            ):
                win._poll_gem_cutting_panel()
                win._poll_passive_tree_screen()
                self.assertTrue(win._ui_pause_minimap, "미니맵 오염 방지용 pause_minimap은 유지되어야 함")
                self.assertFalse(win.passive_canvas.isVisible())
                self.assertFalse(win.gem_cutting_overlay.isVisible())
                self.assertFalse(win.skill_links_overlay.isVisible())

            # 4) P / G 키는 show_ingame_ui_overlays=False일 때 게임 위 오버레이를 띄우지 않음
            win._handle_hotkey("P", poe_fg=True)
            win._handle_hotkey("G", poe_fg=True)
            self.assertFalse(win.passive_canvas.isVisible())
            self.assertFalse(win.skill_links_overlay.isVisible())
        finally:
            win.close()
            self._app.processEvents()

    def test_equipment_paperdoll_zero_pixel_overlap_between_all_slots_and_detail(self) -> None:
        """InAppEquipmentPaperdollWidget의 10개 슬롯 버튼과 하단 상세 설명 박스 간 겹침이 0px이어야 함."""
        from in_app_game_views import InAppEquipmentPaperdollWidget

        w = InAppEquipmentPaperdollWidget()
        try:
            w.resize(860, 560)
            w.show()
            self._app.processEvents()

            # 모든 슬롯 + 상세 박스의 글로벌(위젯 기준) geometry 수집
            rects = {}
            for skey, btn in w.slot_widgets.items():
                tl = btn.mapTo(w, btn.rect().topLeft())
                rects[skey] = btn.rect().translated(tl)
            tl_det = w.lbl_slot_detail.mapTo(w, w.lbl_slot_detail.rect().topLeft())
            rects["lbl_slot_detail"] = w.lbl_slot_detail.rect().translated(tl_det)

            self.assertGreaterEqual(rects["helmet"].height(), 112)
            self.assertGreaterEqual(rects["bow"].height(), 168)
            self.assertGreaterEqual(rects["boots"].height(), 112)
            self.assertGreaterEqual(rects["lbl_slot_detail"].height(), 64)

            keys = list(rects.keys())
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    ka, kb = keys[i], keys[j]
                    self.assertFalse(
                        rects[ka].intersects(rects[kb]),
                        f"슬롯 겹침 발생: {ka}={rects[ka]} vs {kb}={rects[kb]}",
                    )
        finally:
            w.close()
            self._app.processEvents()

    def test_custom_build_profile_updates_skill_passive_and_equipment_tabs_and_restores_default(self) -> None:
        """커스텀 빌드 URL 적용 시 스킬·패시브·아이템 3개 탭이 즉시 갱신되고, 기본 프리셋 복원 시 아이스샷으로 원복되어야 함."""
        import tempfile
        import build_importer
        from in_app_game_views import (
            InAppEquipmentPaperdollWidget,
            InAppPassiveTreeWidget,
            InAppSkillGuideWidget,
        )

        custom_profile = {
            "is_default": False,
            "build_name": "번개 창 스파크 아크메이지",
            "class_name": "Sorceress",
            "ascendancy": "Stormweaver",
            "weapon_type": "staff",
            "skills": [
                {
                    "skill": "불꽃 (Spark)",
                    "role": "메인",
                    "supports": ["빠른 시전", "관통 I", "번개 조율"],
                    "color": "#5FD3FF",
                },
                {
                    "skill": "폭풍의 보주 (Orb of Storms)",
                    "role": "보스",
                    "supports": ["과증폭", "범위 집중"],
                    "color": "#FFE28A",
                },
            ],
            "spirit_gems": [
                {"rank": 1, "name": "대마법사 (Archmage)", "desc": "최대 마나 비례 번개 피해 추가", "color": "#5FD3FF"},
            ],
            "recommended_uniques": {
                "helmet": [(1, "금테", "모든 원소 저항 확보")],
                "body": [(11, "유령의 몸서리", "에너지 보호막 대폭 확보")],
            },
            "slot_core_stats": {
                "bow": "번개 주문 스킬 레벨 + / 주문 피해 + 시전 속도",
            },
        }

        # 1) 스킬 탭 커스텀 전환 + 원복
        sk = InAppSkillGuideWidget()
        try:
            sk.set_custom_build_profile(custom_profile)
            self.assertIn("번개 창 스파크 아크메이지", sk.lbl_skills_banner.text())
            self.assertEqual(len(sk.skill_rows), 2)
            sk.set_custom_build_profile(None)
            self.assertNotIn("번개 창 스파크 아크메이지", sk.lbl_skills_banner.text())
        finally:
            sk.close()

        # 2) 아이템 탭 커스텀 전환 + 원복
        eq = InAppEquipmentPaperdollWidget()
        try:
            eq.set_custom_build_profile(custom_profile)
            self.assertIn("번개 창 스파크 아크메이지", eq.lbl_header.text())
            eq.select_slot("bow")
            self.assertIn("시전 속도", eq.lbl_slot_detail.text())
            eq.set_custom_build_profile(None)
            eq.select_slot("bow")
            self.assertIn("과부우박", eq.lbl_slot_detail.text())
        finally:
            eq.close()

        # 3) 패시브 탭 reload_from_layout 검증
        pt = InAppPassiveTreeWidget()
        try:
            custom_layout = {
                "origin_node_id": "50459",
                "nodes": [
                    {"id": "50459", "stage_id": "stage1_act1_2_lightning"},
                    {"id": "56651", "stage_id": "stage1_act1_2_lightning"},
                    {"id": "6772", "stage_id": "stage1_act1_2_lightning"},
                ],
            }
            pt.reload_from_layout(custom_layout, level=20)
            self.assertEqual(pt.canvas.target_ids, {"50459", "56651", "6772"})
            self.assertIn("56651", pt.unallocated_order)
        finally:
            pt.close()

        # 4) build_importer.apply_imported_build -> active_build_profile.json 생성 및 기본 프리셋 복원 검증
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            # 기본 파일 복사
            for fn in ("passive_progression.json", "passive_tree_layout.json", "item_eval_rules.json", "all_passive_coords.json"):
                src = ROOT / "data" / fn
                if src.is_file():
                    (data_dir / fn).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

            fake_html = "<html><title>Spark Stormweaver Sorceress Endgame Build</title><body>Spark Archmage Orb of Storms Goldrim Ghostwrithe Lightning Spell Energy Shield</body></html>"
            res = build_importer.apply_imported_build(
                "https://mobalytics.gg/poe-2/builds/spark-stormweaver",
                data_dir=data_dir,
                fetcher=lambda _u: fake_html,
            )
            self.assertTrue(res.ok, res.message)
            prof_path = data_dir / "active_build_profile.json"
            self.assertTrue(prof_path.is_file(), "커스텀 빌드 임포트 시 active_build_profile.json이 생성되어야 함")
            prof = json.loads(prof_path.read_text(encoding="utf-8"))
            self.assertFalse(prof.get("is_default", True))

            # 기본 프리셋 복원 시 is_default=True 또는 파일 제거
            res_def = build_importer.switch_build_preset(build_importer.DEFAULT_PRESET_ID, data_dir)
            self.assertTrue(res_def.ok)
            if prof_path.is_file():
                prof2 = json.loads(prof_path.read_text(encoding="utf-8"))
                self.assertTrue(prof2.get("is_default", False))

    def test_skill_links_guide_splits_all_skills_into_dedicated_rows_and_bow_cards_show_supports(self) -> None:
        """Lv.15 기준 1·2·3순위·오라·유틸 스킬이 모두 개별 행과 전용 보조 젬으로 분리되고, 젬 가공 추천 카드에도 보조 젬 요약이 표시되어야 함."""
        from gem_cutting_overlay import get_skill_links_guide
        from in_app_game_views import InAppSkillGuideWidget

        g15 = get_skill_links_guide(15)
        rows = g15["rows"]
        skill_names = [r["skill"] for r in rows]

        for expected in ("얼음 화살", "저격", "얼음의 전령", "바람의 무희", "탈출 사격"):
            matched = [r for r in rows if expected in r["skill"]]
            self.assertEqual(len(matched), 1, f"Lv.15에 '{expected}'가 정확히 1개의 독립 행으로 있어야 함: {skill_names}")
            self.assertNotIn("·", matched[0]["skill"], f"합쳐진 스킬 행이 남아 있음: {matched[0]['skill']}")
            self.assertGreaterEqual(len(matched[0]["supports"]), 1, f"'{expected}' 행에 전용 보조 젬이 있어야 함")
        self.assertFalse(
            any(r["skill"].split("(")[0].strip() == "얼어붙는 포화" for r in rows),
            f"Lv.15에 얼어붙는 포화 추천이 제거되어야 함: {skill_names}",
        )

        # 얼음의 전령 보조 소켓에 바람의 무희가 잘못 섞이면 안 됨
        hoi_row = next(r for r in rows if "얼음의 전령" in r["skill"])
        self.assertFalse(
            any("바람의 무희" in s for s in hoi_row["supports"]),
            f"얼음의 전령 보조 소켓에 바람의 무희가 섞여 있음: {hoi_row['supports']}",
        )

        # 모든 구간(Lv.6, 10, 15, 29, 35, 41, 75)에서 합쳐진 '·' 스킬 행 0건 + 중복 행 0건 + 저격 보스 주력 유지
        for lv in (6, 10, 15, 29, 35, 41, 75):
            lv_rows = get_skill_links_guide(lv)["rows"]
            base_names = [r["skill"].split("(")[0].strip() for r in lv_rows]
            self.assertEqual(len(base_names), len(set(base_names)), f"Lv.{lv}에 중복 스킬 행 존재: {base_names}")
            self.assertEqual(base_names.count("저격"), 1, f"Lv.{lv}에 저격 행이 정확히 1개여야 함: {base_names}")
            self.assertNotIn("얼어붙는 포화", base_names, f"Lv.{lv}에 얼어붙는 포화가 남아 있음: {base_names}")
            for r in lv_rows:
                self.assertNotIn("·", r["skill"], f"Lv.{lv}에 합쳐진 스킬 행 존재: {r['skill']}")

        # InAppSkillGuideWidget 추천 활 젬 카드에 보조 젬 요약 툴팁 및 텍스트 표시 검증
        w = InAppSkillGuideWidget()
        try:
            w.set_level(41)
            card_snipe = w.bow_gem_cards["저격"]
            self.assertIn("기회의 창 I", card_snipe.toolTip())
            self.assertIn("모래시계", card_snipe.toolTip())
            self.assertIn("완벽", card_snipe.toolTip())
            self.assertNotIn("확정 치명타", card_snipe.toolTip())
            card_ice = w.bow_gem_cards["얼음 화살"]
            self.assertIn("빠른 공격", card_ice.toolTip())
        finally:
            w.close()
            self._app.processEvents()

    def test_build_slot_trade_url_and_paperdoll_slot_click_opens_kakao_trade(self) -> None:
        """build_slot_trade_url이 유니크/레어 카카오 POE2 거래소 URL을 정확히 생성하고, 슬롯 클릭 시 콜백이 즉시 호출되어야 함."""
        import urllib.parse
        from in_app_game_views import InAppEquipmentPaperdollWidget, build_slot_trade_url

        # 1) 유니크 추천 아이템 URL
        url_u = build_slot_trade_url("활", "과부우박", level=17)
        self.assertTrue(url_u.startswith("https://poe2.kakaogames.com/trade/search/poe2/"))
        self.assertNotIn("/trade2/", url_u)
        parsed_u = urllib.parse.urlparse(url_u)
        q_u = json.loads(urllib.parse.parse_qs(parsed_u.query)["q"][0])
        self.assertEqual(q_u["query"]["name"], "과부우박")

        # 2) 레어 추천 슬롯 URL (카테고리 + 레벨 제한 + rarity=rare)
        url_r = build_slot_trade_url("화살통", "", level=17)
        self.assertTrue(url_r.startswith("https://poe2.kakaogames.com/trade/search/poe2/"))
        parsed_r = urllib.parse.urlparse(url_r)
        q_r = json.loads(urllib.parse.parse_qs(parsed_r.query)["q"][0])
        self.assertEqual(q_r["query"]["filters"]["type_filters"]["filters"]["category"]["option"], "armour.quiver")
        self.assertEqual(q_r["query"]["filters"]["req_filters"]["filters"]["lvl"]["max"], 17)
        self.assertEqual(q_r["query"]["filters"]["type_filters"]["filters"]["rarity"]["option"], "rare")

        # 3) 슬롯 클릭 시 비동기 resolve_slot_trade_url -> on_open_trade_url 콜백 1회 호출 + 툴팁 검증
        import time

        opened_urls = []
        w = InAppEquipmentPaperdollWidget(on_open_trade_url=lambda u: opened_urls.append(u))
        try:
            with patch(
                "in_app_game_views.resolve_slot_trade_url",
                side_effect=lambda sk, lv, recommended_unique="", league="", **kw: (
                    f"https://poe2.kakaogames.com/trade/search/poe2/Conquerors%20of%20Wraeclast/H4sI_{sk}_{recommended_unique or 'rare'}"
                ),
            ):
                w.update_gear(level=17, equipped_items={})
                self.assertIn("거래소", w.slot_widgets["bow"].toolTip())
                w.slot_widgets["bow"].click()
                deadline = time.monotonic() + 2.0
                while len(opened_urls) < 1 and time.monotonic() < deadline:
                    self._app.processEvents()
                    time.sleep(0.01)
                self.assertEqual(len(opened_urls), 1)
                self.assertTrue(opened_urls[0].startswith("https://poe2.kakaogames.com/trade/search/poe2/"))
                self.assertIn("H4sI_bow_과부우박", opened_urls[0])

                w.slot_widgets["quiver"].click()
                deadline = time.monotonic() + 2.0
                while len(opened_urls) < 2 and time.monotonic() < deadline:
                    self._app.processEvents()
                    time.sleep(0.01)
                self.assertEqual(len(opened_urls), 2)
                self.assertIn("H4sI_quiver_rare", opened_urls[1])
        finally:
            w.close()
            self._app.processEvents()

    def test_ctrl_c_auto_register_equipped_item_no_attribute_error_and_updates_paperdoll(self) -> None:
        """장착 슬롯 위 Ctrl+C 자동 등록 시 AttributeError 없이 equipped_grid와 in_app_equipment_view가 즉시 갱신되어야 함."""
        from overlay_ui import Poe2OverlayWindow

        sample_bow = (
            "아이템 종류: 활\n"
            "아이템 희귀도: 고유\n"
            "과부우박\n"
            "조잡한 활\n"
            "--------\n"
            "장착된 화살통에서 얻는 보너스 230% 증가\n"
        )
        with patch("overlay_ui.load_user_state", return_value={"equipped_items": {}}):
            win = Poe2OverlayWindow()
        try:
            win.guide_active = True
            win.show_item_toast = False
            with (
                patch.object(win, "_is_poe2_active_foreground", return_value=True),
                patch("overlay_ui.is_cursor_in_equipped_slot_area", return_value=True),
                patch("overlay_ui.get_cursor_pos_physical", return_value=(1500, 300)),
                patch("overlay_ui.save_user_state"),
                patch.object(win, "_start_async_price_lookup"),
            ):
                win._evaluate_and_display_item(sample_bow, switch_page=False)

            self.assertIn("bow", win.user_state.get("equipped_items", {}))
            self.assertIn("✅", win.in_app_equipment_view.slot_widgets["bow"].text())
            self.assertIn("과부우박", win.in_app_equipment_view.slot_widgets["bow"].text())
            self.assertGreater(win.equipped_grid.count(), 0)
        finally:
            win._quitting = True
            win.close()
            self._app.processEvents()

    def test_window_geometry_saves_restores_and_clamps_offscreen(self) -> None:
        """창 크기·위치·최대화 상태가 영구 저장되고 재실행 시 그대로 복원되며, 화면 밖 좌표는 주 모니터 안으로 안전 보정되어야 함."""
        from PySide6 import QtCore, QtGui
        from overlay_ui import Poe2OverlayWindow

        screen = QtGui.QGuiApplication.primaryScreen()
        self.assertIsNotNone(screen)
        avail = screen.availableGeometry()

        saved_states = []
        with (
            patch("overlay_ui.load_user_state", return_value={}),
            patch("overlay_ui.save_user_state", side_effect=lambda st: saved_states.append(dict(st))),
        ):
            win1 = Poe2OverlayWindow()
            try:
                self.assertTrue(getattr(win1, "_geom_restore_done", False))
                self.assertTrue(hasattr(win1, "_geom_save_timer"))
                target_x = avail.x() + 60
                target_y = avail.y() + 50
                target_w = min(1060, max(win1.minimumWidth(), avail.width() - 120))
                target_h = min(740, max(win1.minimumHeight(), avail.height() - 100))
                win1.setGeometry(target_x, target_y, target_w, target_h)
                self._app.processEvents()
                win1._save_window_geometry()

                self.assertTrue(saved_states, "save_user_state가 호출되어야 함")
                geom = win1.user_state.get("window_geometry")
                self.assertIsInstance(geom, dict)
                self.assertEqual(geom["x"], target_x)
                self.assertEqual(geom["y"], target_y)
                self.assertEqual(geom["w"], target_w)
                self.assertEqual(geom["h"], target_h)
                self.assertFalse(geom["maximized"])
                self.assertEqual(win1.user_state.get("pos"), [target_x, target_y])
            finally:
                win1._quitting = True
                win1.close()
                self._app.processEvents()

        # 2) 저장된 크기/위치 그대로 새 창 복원 검증
        saved_geom_state = {
            "window_geometry": {
                "x": target_x,
                "y": target_y,
                "w": target_w,
                "h": target_h,
                "maximized": False,
            }
        }
        with (
            patch("overlay_ui.load_user_state", return_value=saved_geom_state),
            patch("overlay_ui.save_user_state"),
        ):
            win2 = Poe2OverlayWindow()
            try:
                self._app.processEvents()
                g2 = win2.geometry()
                self.assertEqual(g2.width(), target_w)
                self.assertEqual(g2.height(), target_h)
                self.assertEqual(g2.x(), target_x)
                self.assertEqual(g2.y(), target_y)
                self.assertFalse(win2.isMaximized())
            finally:
                win2._quitting = True
                win2.close()
                self._app.processEvents()

        # 3) maximized=True 복원 검증
        saved_max_state = {
            "window_geometry": {
                "x": target_x,
                "y": target_y,
                "w": target_w,
                "h": target_h,
                "maximized": True,
            }
        }
        with (
            patch("overlay_ui.load_user_state", return_value=saved_max_state),
            patch("overlay_ui.save_user_state"),
        ):
            win_max = Poe2OverlayWindow()
            try:
                self._app.processEvents()
                self.assertTrue(bool(win_max.windowState() & QtCore.Qt.WindowState.WindowMaximized))
            finally:
                win_max._quitting = True
                win_max.close()
                self._app.processEvents()

        # 4) 화면 밖(연결 해제된 모니터 등) 좌표는 주 모니터 availableGeometry 안으로 안전 보정
        offscreen_state = {
            "window_geometry": {
                "x": 99999,
                "y": 99999,
                "w": 960,
                "h": 680,
                "maximized": False,
            }
        }
        with (
            patch("overlay_ui.load_user_state", return_value=offscreen_state),
            patch("overlay_ui.save_user_state"),
        ):
            win3 = Poe2OverlayWindow()
            try:
                self._app.processEvents()
                rect3 = QtCore.QRect(win3.x(), win3.y(), win3.width(), win3.height())
                inter = rect3.intersected(avail)
                self.assertGreaterEqual(inter.width(), 80)
                self.assertGreaterEqual(inter.height(), 60)
                self.assertLess(win3.x(), avail.right())
                self.assertLess(win3.y(), avail.bottom())
            finally:
                win3._quitting = True
                win3.close()
                self._app.processEvents()

    def test_passive_tab_focuses_next_unallocated_node_1_with_zoom_and_toolbar_button(self) -> None:
        """패시브 추천 탭 진입 및 focus_next_node 호출 시 1번 추천 노드로 zoom>=0.22 확대 포커싱 및 툴바 버튼 존재 검증."""
        from in_app_game_views import InAppPassiveTreeWidget
        from overlay_ui import Poe2OverlayWindow

        w = InAppPassiveTreeWidget()
        try:
            w.resize(860, 560)
            w.set_build_state(level=15, allocated_ids=set())
            self.assertTrue(hasattr(w, "btn_focus_next"), "툴바에 '🎯 다음 노드(1번)' 버튼이 있어야 함")
            self.assertTrue(hasattr(w, "focus_next_node"), "InAppPassiveTreeWidget.focus_next_node 메서드가 있어야 함")

            expected_first = min(w.unallocated_order.items(), key=lambda kv: kv[1])[0]
            focused = w.focus_next_node()
            self.assertEqual(focused, expected_first)
            self.assertGreaterEqual(w.canvas.zoom, 0.22)
            self.assertEqual(getattr(w.canvas, "_focused_node_id", None), expected_first)

            nd = w.nodes_dict[expected_first]
            exp_pan_x = -(float(nd["x"]) - w.canvas._origin_x) * w.canvas.zoom
            exp_pan_y = -(float(nd["y"]) - w.canvas._origin_y) * w.canvas.zoom
            self.assertAlmostEqual(w.canvas.pan_x, exp_pan_x, delta=1.0)
            self.assertAlmostEqual(w.canvas.pan_y, exp_pan_y, delta=1.0)
        finally:
            w.close()
            self._app.processEvents()

        # overlay_ui.switch_page(2)로 패시브 추천 탭 전환 시 자동 1번 노드 확대 포커싱 검증
        with patch("overlay_ui.save_user_state"):
            win = Poe2OverlayWindow()
            try:
                win.in_app_passive_tree.canvas.zoom = 0.05
                win.switch_page(2, manual=True)
                self._app.processEvents()
                self.assertGreaterEqual(win.in_app_passive_tree.canvas.zoom, 0.22)
                self.assertIsNotNone(getattr(win.in_app_passive_tree.canvas, "_focused_node_id", None))
            finally:
                win._quitting = True
                win.close()
                self._app.processEvents()

    def test_skill_tab_gem_and_support_socket_tooltips_and_empty_socket_tooltip(self) -> None:
        """스킬 추천 탭의 스킬·보조젬 소켓·빈 소켓·활/정신력 카드에 한글 이름·효과 설명 툴팁이 연결되어야 함."""
        from PySide6 import QtWidgets
        from in_app_game_views import InAppSkillGuideWidget, build_gem_tooltip

        tt = build_gem_tooltip("빠른 공격 I(Lv.1)", role="보조 젬")
        self.assertIn("빠른 공격 I", tt)
        self.assertIn("Lv.1", tt)
        self.assertIn("공격 속도", tt)

        w = InAppSkillGuideWidget()
        try:
            w.set_level(15)
            self.assertGreaterEqual(len(w.skill_rows), 5)

            found_support_tt = {}
            found_empty_tt = []
            for row_frame in w.skill_rows:
                for lbl in row_frame.findChildren(QtWidgets.QLabel):
                    txt = lbl.text().strip()
                    if txt == "빈 소켓":
                        found_empty_tt.append(lbl.toolTip())
                    elif "빠른 공격" in txt or "냉기 조율" in txt or "모래시계" in txt:
                        found_support_tt[txt] = lbl.toolTip()

            self.assertGreaterEqual(len(found_support_tt), 3, f"보조 젬 소켓 라벨 탐색 실패: {found_support_tt}")
            for label_txt, tip in found_support_tt.items():
                base_name = label_txt.split("(")[0].strip()
                self.assertIn(base_name, tip, f"보조 젬 '{label_txt}' 툴팁에 젬 이름이 없음: {tip}")
                self.assertGreater(len(tip), 20, f"보조 젬 '{label_txt}' 툴팁 설명이 너무 짧음: {tip}")

            self.assertTrue(found_empty_tt, "빈 소켓 라벨이 존재해야 함")
            self.assertTrue(
                any("쥬얼러의 오브" in tip for tip in found_empty_tt),
                f"빈 소켓 툴팁에 쥬얼러의 오브 안내가 없음: {found_empty_tt}",
            )

            # 활 젬 카드(미추천 카드 포함 전체)와 정신력 카드에도 툴팁 존재
            self.assertTrue(w.bow_gem_cards["얼음 화살"].toolTip())
            self.assertTrue(all(c.toolTip() for c in w.bow_gem_cards.values()))
            self.assertTrue(all(c.toolTip() for c in w.spirit_cards))
        finally:
            w.close()
            self._app.processEvents()

    def test_lv14_prunes_dead_end_lightning_travel_nodes_and_keeps_12611_connected(self) -> None:
        """Lv.14+ 얼음 화살 전환 시 막다른 번개 이동 길목(6772/60505/28050/63888/35901/41096/26598)이 0개이고 12611 등 본선이 1-hop 연결 유지되어야 함."""
        from collections import deque
        from in_app_game_views import InAppPassiveTreeWidget, _prune_dead_end_travel_nodes

        dead_ends = {"6772", "60505", "28050", "63888", "35901", "41096"}
        w = InAppPassiveTreeWidget()
        try:
            w.set_build_state(level=15, allocated_ids=set())
            remaining_dead = w.canvas.target_ids & dead_ends
            self.assertEqual(remaining_dead, set(), f"막다른 번개 이동 길목이 남아있음: {remaining_dead}")
            self.assertEqual(set(w.unallocated_order.keys()) & dead_ends, set())
            self.assertIn("12611", w.canvas.target_ids, "핵심 얼음 화살 본선 노드 12611(원소 활용)이 유지되어야 함")

            # target_ids 서브그래프의 모든 노드가 origin_id로부터 1-hop 연결되어 있어야 함
            adj: dict[str, set[str]] = {nid: set() for nid in w.canvas.target_ids}
            for e in w.canvas.edges:
                u, v = str(e.get("u", "")), str(e.get("v", ""))
                if u in adj and v in adj:
                    adj[u].add(v)
                    adj[v].add(u)
            visited = {w.canvas.origin_id}
            q = deque([w.canvas.origin_id])
            while q:
                cur = q.popleft()
                for nxt in adj.get(cur, ()):
                    if nxt not in visited:
                        visited.add(nxt)
                        q.append(nxt)
            self.assertEqual(visited, w.canvas.target_ids, "가지치기 후 target_ids에 고립된 노드가 있음")

            # _prune_dead_end_travel_nodes 단독 검증: 막다른 Attribute 체인 자동 제거
            syn_nodes = {
                "0": {"kind": "class_start", "name": "Start", "stats": []},
                "1": {"kind": "normal", "name": "Attribute", "stats": ["아무 능력치나 +5"]},
                "2": {"kind": "normal", "name": "Attribute", "stats": ["아무 능력치나 +5"]},
                "3": {"kind": "notable", "name": "Core", "stats": ["원소 피해 20% 증가"]},
            }
            syn_edges = [{"u": "0", "v": "1"}, {"u": "1", "v": "2"}, {"u": "0", "v": "3"}]
            pruned = _prune_dead_end_travel_nodes({"0", "1", "2", "3"}, syn_nodes, syn_edges, "0")
            self.assertEqual(pruned, {"0", "3"})
        finally:
            w.close()
            self._app.processEvents()

    def test_build_passive_node_reason_covers_notable_travel_respec_and_normal_nodes(self) -> None:
        """build_passive_node_reason()이 핵심 주요 패시브(12611), 이동 길목, 리스펙 노드, 일반 노드 모두 한국어 이유를 반환하고 툴팁 렌더링이 정상 동작해야 함."""
        from in_app_game_views import InAppPassiveTreeWidget, build_passive_node_reason

        w = InAppPassiveTreeWidget()
        try:
            w.resize(860, 560)
            w.set_build_state(level=15, allocated_ids={"27875"})
            c = w.canvas

            # 1) 핵심 주요 패시브 12611 (원소 활용)
            r_12611 = build_passive_node_reason(
                "12611", c.nodes_dict["12611"], c.target_ids, c.allocated_ids, c.remove_ids, c.nodes_dict, c.edges
            )
            self.assertIn("얼음 화살", r_12611)
            self.assertIn("상태 이상", r_12611)

            # 2) 리스펙 제거 대상 노드 (27875)
            r_rem = build_passive_node_reason(
                "27875", c.nodes_dict["27875"], c.target_ids, c.allocated_ids, c.remove_ids, c.nodes_dict, c.edges
            )
            self.assertIn("반환 권장", r_rem)

            # 3) 추천 경로 내 Attribute 이동 길목 노드 -> 가장 가까운 주요 패시브 안내 포함
            attr_nids = [
                nid for nid in c.target_ids
                if nid != c.origin_id and str(c.nodes_dict[nid].get("name", "")).lower() == "attribute"
            ]
            self.assertTrue(attr_nids, "추천 경로에 Attribute 이동 노드가 존재해야 함")
            r_attr = build_passive_node_reason(
                attr_nids[0], c.nodes_dict[attr_nids[0]], c.target_ids, c.allocated_ids, c.remove_ids, c.nodes_dict, c.edges
            )
            self.assertIn("주요 패시브로 가는 최단 이동 길목", r_attr)

            # 4) 추천 경로의 모든 노드가 비어 있지 않은 한국어 이유를 반환
            for nid in list(c.target_ids)[:40]:
                r_any = build_passive_node_reason(
                    nid, c.nodes_dict[nid], c.target_ids, c.allocated_ids, c.remove_ids, c.nodes_dict, c.edges
                )
                self.assertTrue(len(r_any.strip()) >= 8, f"노드 {nid} 이유가 비어 있거나 너무 짧음: {r_any!r}")

            # 5) 툴팁 렌더링 스모크 (예외 없이 그려짐)
            from PySide6 import QtCore

            c._hovered_id = "12611"
            c._hover_pos = QtCore.QPointF(200.0, 200.0)
            c.grab()
        finally:
            w.close()
            self._app.processEvents()

    def test_quest_guide_tab_lookup_cards_and_reward_checklist(self) -> None:
        """📜 퀘스트 가이드 탭: 내장 액트 1~3 공략 조회, 활성 퀘스트 카드 즉시 렌더링, 영구 보상 체크리스트 저장 검증."""
        from in_app_game_views import InAppQuestGuideWidget, lookup_quest_guide
        from overlay_ui import Poe2OverlayWindow

        # 1) 고대의 맹세 공략 검증 (유물 2개 위치 + 거인의 계곡 제단 + 마나 플라스크 +15% 추천)
        g_vows = lookup_quest_guide("고대의 맹세", "유물의 용도 알아내기", "거인의 계곡")
        self.assertEqual(g_vows["badge"], "영구 보상 필수!")
        steps_txt = "\n".join(g_vows["steps"])
        self.assertIn("케스", steps_txt)
        self.assertIn("뼈 구덩이", steps_txt)
        self.assertIn("거신의 계곡", steps_txt)
        self.assertIn("마나", steps_txt)
        self.assertIn("15%", steps_txt)

        # 2) 미등록 퀘스트 폴백 공략 자동 생성 검증
        g_unk = lookup_quest_guide("새로운 수수께끼", "어두운 숲에서 석판 찾기", "어두운 숲")
        self.assertTrue(len(g_unk["steps"]) >= 1)
        self.assertIn("어두운 숲", "\n".join(g_unk["steps"]))

        # 3) 앱 6탭 연동 + _on_active_quests_changed 시 카드 2개 즉시 렌더링 + 영구 보상 체크리스트 저장
        saved_calls = []
        with (
            patch("overlay_ui.load_user_state", return_value={"completed_reward_quests": []}),
            patch("overlay_ui.save_user_state", side_effect=lambda st: saved_calls.append(dict(st))),
        ):
            win = Poe2OverlayWindow()
            try:
                self.assertEqual(len(win.nav_buttons), 8)
                self.assertIn("퀘스트 가이드", win.nav_buttons[4].text())
                self.assertIn("성장 로드맵", win.nav_buttons[5].text())
                self.assertIsInstance(win.in_app_quest_guide, InAppQuestGuideWidget)

                win.current_zone_name = "거인의 계곡"
                win._on_active_quests_changed(
                    [
                        {"title": "고대의 맹세", "objective": "유물의 용도 알아내기"},
                        {"title": "타락의 흔적", "objective": "아르듀라의 세케마와 대화하기"},
                    ]
                )
                self.assertEqual(len(win.in_app_quest_guide.quest_cards), 2)

                win.switch_page(4, manual=True)
                self.assertEqual(win.stack.currentIndex(), 4)

                # v1.0.92: 수동 QCheckBox 없이 자동 영구 보상 상태 배지 행이 렌더링되어야 함
                from PySide6 import QtWidgets

                self.assertEqual(len(win.in_app_quest_guide.findChildren(QtWidgets.QCheckBox)), 0)
                self.assertGreaterEqual(len(win.in_app_quest_guide.reward_status_rows), 1)
            finally:
                win._quitting = True
                win.close()
                self._app.processEvents()

    def test_act_quest_flow_graph_state_rendering_and_toggle_persistence(self) -> None:
        """compute_quest_flow_state() 현재/다음 단계 판별 + _ActQuestFlowGraphWidget 렌더링·토글 및 user_state['completed_quest_steps'] 영구 저장 검증."""
        from in_app_game_views import (
            _ACT_QUEST_FLOW_GRAPHS,
            _ActQuestFlowGraphWidget,
            InAppQuestGuideWidget,
            compute_quest_flow_state,
        )
        from overlay_ui import Poe2OverlayWindow

        # 1) 액트 1~3 그래프 데이터 구조 검증
        self.assertEqual(set(_ACT_QUEST_FLOW_GRAPHS.keys()), {1, 2, 3})
        self.assertEqual(len(_ACT_QUEST_FLOW_GRAPHS[1]["steps"]), 9)
        self.assertEqual(len(_ACT_QUEST_FLOW_GRAPHS[2]["steps"]), 10)
        self.assertEqual(len(_ACT_QUEST_FLOW_GRAPHS[3]["steps"]), 8)

        # 2) Act 2 '케스' 상태 계산 검증 -> current_step='케스', next_step='뼈 구덩이'
        st2 = compute_quest_flow_state(act=2, current_zone="케스", active_quests=[], completed_step_ids=set())
        self.assertIsNotNone(st2["current_step"])
        self.assertIn("케스", st2["current_step"]["zone"])
        self.assertIsNotNone(st2["next_step"])
        self.assertIn("뼈 구덩이", st2["next_step"]["zone"])
        self.assertIn("🎯 바로 다음 할 일", st2["next_action_summary"])

        # 뼈 구덩이를 완료 체크하면 다음 단계가 '거인의 계곡'으로 자동 이동!
        next_id = st2["next_step"]["id"]
        st2_after = compute_quest_flow_state(
            act=2, current_zone="케스", active_quests=[], completed_step_ids={next_id}
        )
        self.assertIsNotNone(st2_after["next_step"])
        self.assertNotEqual(st2_after["next_step"]["id"], next_id)

        # 3) _ActQuestFlowGraphWidget 렌더링 + InAppQuestGuideWidget 통합 + 토글 영구 저장
        saved_states = []
        with patch("overlay_ui.save_user_state", side_effect=lambda s: saved_states.append(dict(s))):
            win = Poe2OverlayWindow()
            try:
                for _tattr in ("log_timer", "watcher_timer", "poe_timer"):
                    if hasattr(win, _tattr):
                        getattr(win, _tattr).stop()
                qg = win.in_app_quest_guide
                self.assertIsInstance(qg.flow_graph, _ActQuestFlowGraphWidget)
                self.assertTrue(hasattr(qg, "lbl_next_step_banner"))
                self.assertEqual(set(qg.act_flow_buttons.keys()), {1, 2, 3})

                win.user_state["visited_zones"] = []
                win.current_zone_name = "케스"
                win.current_zone_data = {"act": 2, "name": "케스"}
                win._refresh_quest_guide_view()
                self._app.processEvents()

                self.assertIn("케스", qg.lbl_next_step_banner.text())
                self.assertIn("뼈 구덩이", qg.lbl_next_step_banner.text())

                # 렌더링 스모크 (예외 없이 그려짐)
                qg.flow_graph.resize(780, 240)
                qg.flow_graph.grab()

                # 다음 단계(뼈 구덩이) 토글 -> user_state["completed_quest_steps"] 저장 + 다음 단계 자동 이동
                qg.flow_graph.toggle_step(next_id)
                self._app.processEvents()
                self.assertIn(next_id, win.user_state.get("completed_quest_steps", []))
                self.assertTrue(saved_states)
                self.assertNotIn("뼈 구덩이", qg.lbl_next_step_banner.text().split("▶")[-1])
            finally:
                win._quitting = True
                win.close()
                self._app.processEvents()

    def test_widowhail_iceshot_lv19_boosts_biting_frost_storm_swell_wrapped_quiver_and_defers_deep_freeze_poison(self) -> None:
        """Lv.19 얼음 화살(과부우박)에서 살을 에는 서리(38329)·폭풍 팽창(336)·감싼 화살통(30132)이 1-hop 포함되고 깊은 동결(16142)·중독(63759)은 제외되어야 함."""
        from collections import deque
        from in_app_game_views import InAppPassiveTreeWidget, build_passive_node_reason

        w = InAppPassiveTreeWidget()
        try:
            w.set_build_state(level=19, allocated_ids=set())
            c = w.canvas
            for nid in ("38329", "336", "30132"):
                self.assertIn(nid, c.target_ids, f"Lv.19 추천 경로에 핵심 노드 {nid}가 누락됨")
                reason = build_passive_node_reason(
                    nid, c.nodes_dict[nid], c.target_ids, c.allocated_ids, c.remove_ids, c.nodes_dict, c.edges
                )
                self.assertTrue(len(reason) >= 12)

            # 깊은 동결 7칸 이동 길목(Lv.41+로 연기) 및 무관한 중독 클러스터 제외 확인
            for deferred_or_poison in ("16142", "41017", "14262", "63759", "6951", "23608", "24401"):
                self.assertNotIn(deferred_or_poison, c.target_ids, f"Lv.19에서 제외돼야 할 노드 {deferred_or_poison}가 포함됨")

            # 전체 target_ids가 origin_id로부터 1-hop 연결 유지
            adj: dict[str, set[str]] = {nid: set() for nid in c.target_ids}
            for e in c.edges:
                u, v = str(e.get("u", "")), str(e.get("v", ""))
                if u in adj and v in adj:
                    adj[u].add(v)
                    adj[v].add(u)
            visited = {c.origin_id}
            q = deque([c.origin_id])
            while q:
                cur = q.popleft()
                for nxt in adj.get(cur, ()):
                    if nxt not in visited:
                        visited.add(nxt)
                        q.append(nxt)
            self.assertEqual(visited, c.target_ids, "과부우박 얼음 화살 최적화 후 고립 노드가 발생함")
        finally:
            w.close()
            self._app.processEvents()

    def test_individual_quest_cards_render_mini_flow_graph_and_toggle_steps(self) -> None:
        """개별 활성 퀘스트 카드마다 단계별 미니 플로우 그래프(_QuestMiniFlowWidget)가 그려지고, 노드 토글 시 다음 단계 갱신·영구 저장되어야 함."""
        from in_app_game_views import (
            _QuestMiniFlowWidget,
            build_quest_mini_flow_steps,
            compute_single_quest_flow_state,
            lookup_quest_guide,
        )
        from overlay_ui import Poe2OverlayWindow

        # 1) 유골의 등두 찾기 -> 4단계 flow_steps (모드룬 채석장 -> 광산 / 유골의 등두 획득)
        g_horn = lookup_quest_guide("유골의 등두 찾기", "", "아르듀라 카라반")
        fsteps = g_horn.get("flow_steps") or []
        self.assertEqual(len(fsteps), 4)
        joined_zones = " ".join(s["zone"] for s in fsteps)
        joined_actions = " ".join(s["action"] for s in fsteps)
        self.assertIn("모드룬 채석장", joined_zones)
        self.assertIn("유골의 등두 획득", joined_actions)

        # 2) 미등록 퀘스트 폴백 3단계 자동 생성
        fb_steps = build_quest_mini_flow_steps("미지의 유적", "어두운 숲에서 고대 석판 회수", "어두운 숲")
        self.assertEqual(len(fb_steps), 3)

        # 3) compute_single_quest_flow_state 상태 계산 검증
        st0 = compute_single_quest_flow_state(fsteps, "아르듀라 카라반", "", set())
        self.assertEqual(st0[0]["status"], "current")
        self.assertEqual(st0[1]["status"], "next")

        # 4) 앱 연동: 유골의 등두 찾기 & 고대의 맹세 카드마다 _QuestMiniFlowWidget 생성 + 토글 시 user_state 저장
        saved_calls = []
        with (
            patch("overlay_ui.load_user_state", return_value={"completed_quest_steps": []}),
            patch("overlay_ui.save_user_state", side_effect=lambda st: saved_calls.append(dict(st))),
        ):
            win = Poe2OverlayWindow()
            try:
                win.current_zone_name = "아르듀라 카라반"
                win._on_active_quests_changed(
                    [
                        {"title": "유골의 등두 찾기", "objective": "모드룬 광산 탐색"},
                        {"title": "고대의 맹세", "objective": "유물의 용도 알아내기"},
                    ]
                )
                qg = win.in_app_quest_guide
                self.assertEqual(len(qg.quest_cards), 2)
                self.assertEqual(len(qg.quest_mini_flows), 2)
                self.assertTrue(all(isinstance(mf, _QuestMiniFlowWidget) for mf in qg.quest_mini_flows))

                # 첫 번째 퀘스트(유골의 등두 찾기) 1단계 토글 -> 완료 저장 및 다음 단계 갱신
                mf0 = qg.quest_mini_flows[0]
                first_step_key = mf0.step_full_key(0)
                mf0.toggle_step(mf0.steps_state[0]["id"])
                self._app.processEvents()

                self.assertIn(first_step_key, win.user_state.get("completed_quest_steps", []))
                self.assertTrue(saved_calls)
                # 재빌드된 첫 번째 미니 플로우에서 0번 완료(done) 검증
                mf0_after = qg.quest_mini_flows[0]
                self.assertEqual(mf0_after.steps_state[0]["status"], "done")
                self.assertIn(mf0_after.steps_state[1]["status"], ("current", "next"))
                # 페인트 스모크
                mf0_after.resize(620, 104)
                mf0_after.grab()
            finally:
                win._quitting = True
                win.close()
                self._app.processEvents()

    def test_slot_trade_payload_and_resolve_slot_trade_url_with_fallback(self) -> None:
        """build_slot_trade_payload() 슬롯별 스탯 필터 페이로드 생성 및 resolve_slot_trade_url() H4sI 검색 ID 발급·0건 폴백 검증."""
        from in_app_game_views import build_slot_trade_payload, resolve_slot_trade_url

        # 1) quiver Lv.27 페이로드 검증
        pq = build_slot_trade_payload("quiver", 27)
        self.assertEqual(pq["query"]["status"]["option"], "securable")
        self.assertEqual(pq["query"]["filters"]["type_filters"]["filters"]["category"]["option"], "armour.quiver")
        self.assertEqual(pq["query"]["filters"]["req_filters"]["filters"]["lvl"]["max"], 27)
        self.assertEqual(pq["query"]["filters"]["trade_filters"]["filters"]["price"], {"option": "exalted", "max": 5})
        q_stat_ids = [f["id"] for f in pq["query"]["stats"][0]["filters"]]
        self.assertEqual(q_stat_ids, ["explicit.stat_1202301673", "explicit.stat_1368271171"])

        # 2) amulet Lv.27 (정신력>=30) vs Lv.18 (정신력>=15) 검증
        pa27 = build_slot_trade_payload("amulet", 27)
        self.assertEqual(pa27["query"]["filters"]["type_filters"]["filters"]["category"]["option"], "accessory.amulet")
        self.assertEqual(pa27["query"]["stats"][0]["filters"][0]["id"], "explicit.stat_3981240776")
        self.assertEqual(pa27["query"]["stats"][0]["filters"][0]["value"]["min"], 30)

        pa18 = build_slot_trade_payload("amulet", 18)
        self.assertEqual(pa18["query"]["stats"][0]["filters"][0]["value"]["min"], 15)

        # 3) recommended_unique 페이로드 검증
        pu = build_slot_trade_payload("bow", 17, recommended_unique="과부우박")
        self.assertEqual(pu["query"]["name"], "과부우박")
        self.assertEqual(pu["query"]["status"]["option"], "securable")

        # 4) resolve_slot_trade_url 정상 응답 (H4sI 검색 ID URL 반환)
        class _FakeResp:
            def __init__(self, body: dict):
                self._raw = json.dumps(body).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        calls = []

        def fake_urlopen_ok(req, timeout=6.0):
            calls.append((req.full_url, json.loads(req.data.decode("utf-8"))))
            return _FakeResp({"id": "H4sITest123", "total": 12, "result": ["a1"]})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen_ok):
            url_ok = resolve_slot_trade_url("quiver", 27, league="Conquerors of Wraeclast")
        self.assertEqual(
            url_ok,
            "https://poe2.kakaogames.com/trade/search/poe2/Conquerors%20of%20Wraeclast/H4sITest123",
        )
        self.assertEqual(len(calls), 1)
        self.assertIn("poe2.kakaogames.com/api/trade/search/poe2/", calls[0][0])

        # 5) 1차 상세 stats 검색이 total==0이면 stats 제거한 카테고리 기본 페이로드로 1회 폴백 재요청
        fb_calls = []

        def fake_urlopen_fallback(req, timeout=6.0):
            payload = json.loads(req.data.decode("utf-8"))
            fb_calls.append(payload)
            if payload.get("query", {}).get("stats"):
                return _FakeResp({"id": "H4sIEmpty", "total": 0, "result": []})
            return _FakeResp({"id": "H4sIFallback456", "total": 55, "result": ["b1"]})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen_fallback):
            url_fb = resolve_slot_trade_url("quiver", 27, league="Conquerors of Wraeclast")
        self.assertEqual(len(fb_calls), 2)
        self.assertTrue(bool(fb_calls[0]["query"].get("stats")))
        self.assertFalse(bool(fb_calls[1]["query"].get("stats")))
        self.assertEqual(
            url_fb,
            "https://poe2.kakaogames.com/trade/search/poe2/Conquerors%20of%20Wraeclast/H4sIFallback456",
        )

    def test_quest_guide_auto_completion_no_checkboxes_ocr_typo_and_linked_quests(self) -> None:
        """수동 체크박스 0개 + visited_zones 자동 완료 + OCR 오타('고대의 변이'/'유물의 효능') 매칭 + 연결 퀘스트 배지 & 지금 바로 할 일 검증."""
        from PySide6 import QtWidgets
        from in_app_game_views import InAppQuestGuideWidget, lookup_quest_guide
        from overlay_ui import Poe2OverlayWindow

        # 1) OCR 오타('고대의 변이', '유물의 효능 찾기' / '송아 도둑') -> 공식 DB 이름(canonical_title) + 4단계 + 연결 퀘스트 + 지금 바로 할 일
        g_ocr = lookup_quest_guide("고대의 변이", "유물의 효능 찾기", "뼈 구덩이")
        self.assertEqual(g_ocr["quest_key"], "a2_ancient_vows")
        self.assertEqual(g_ocr["canonical_title"], "고대의 맹세")
        fsteps = g_ocr["flow_steps"]
        self.assertEqual(len(fsteps), 4)
        self.assertEqual([s["zone"] for s in fsteps], ["케스", "뼈 구덩이", "거신의 계곡", "보상 선택"])
        self.assertIn("🔗", g_ocr.get("linked_quests", ""))
        self.assertIn("플라스크 마나 회복 +15%", g_ocr.get("action_now", ""))

        g_ivory = lookup_quest_guide("송아 도둑", "", "뼈 구덩이")
        self.assertEqual(g_ivory["canonical_title"], "상아 도둑")
        self.assertGreaterEqual(len(g_ivory["flow_steps"]), 3)

        # 2) 수동 QCheckBox 0개 + visited_zones 기반 액트 플로우 & 영구 보상 자동 완료 + 카드 내부 연결 안내 & 124px 미니 그래프 검증
        qg = InAppQuestGuideWidget()
        try:
            qg.update_state(
                active_quests=[{"title": "고대의 변이", "objective": "유물의 효능 찾기"}],
                current_zone="거인의 계곡",
                current_act=2,
                visited_zones={"바스티리 외곽", "배반자의 통로", "케스"},
            )
            self.assertEqual(len(qg.findChildren(QtWidgets.QCheckBox)), 0)
            self.assertIn("자동 진행 감지", qg.lbl_flow_title.text())
            self.assertNotIn("좌클릭", qg.lbl_flow_title.text())

            flow_by_id = {s["id"]: s["status"] for s in qg.flow_graph._flow_state["steps"]}
            self.assertEqual(flow_by_id.get("a2_traitors"), "done")
            self.assertEqual(flow_by_id.get("a2_keth"), "done")

            self.assertEqual(qg.reward_status_rows["act2_ascendancy1"][0], "done")
            self.assertIn("완료", qg.reward_status_rows["act2_ascendancy1"][1].text())
            self.assertEqual(qg.reward_status_rows["act2_passive_kabala"][0], "done")
            self.assertEqual(qg.reward_status_rows["act2_ancient_vows"][0], "in_progress")

            # 카드 내부: 124px 미니 플로우 + 연결 진행(🔗) + 지금 바로 할 일(거인의 계곡 · 고대 제단 · 플라스크 마나 회복 +15%)
            self.assertEqual(len(qg.quest_cards), 1)
            self.assertGreaterEqual(qg.quest_mini_flows[0].minimumHeight(), 124)
            card_texts = "\n".join(lbl.text() for lbl in qg.quest_cards[0].findChildren(QtWidgets.QLabel))
            self.assertIn("🔗", card_texts)
            self.assertIn("거신의 계곡", card_texts)
            self.assertIn("고대 제단", card_texts)
            self.assertIn("플라스크 마나 회복 +15%", card_texts)
        finally:
            qg.close()
            self._app.processEvents()

        # 3) overlay_ui._apply_zone_info 호출 시 user_state["visited_zones"]에 자동 누적 저장
        with (
            patch("overlay_ui.load_user_state", return_value={"visited_zones": []}),
            patch("overlay_ui.save_user_state"),
        ):
            win = Poe2OverlayWindow()
            try:
                win._apply_zone_info("케스", None)
                self.assertIn("케스", win.user_state.get("visited_zones", []))
            finally:
                win._quitting = True
                win.close()
                self._app.processEvents()

    def test_quest_guide_tab_preserves_screen_order_of_active_quests(self) -> None:
        """퀘스트 가이드 탭은 _ranked_quests가 아니라 게임 화면 우측 순서(_active_quests) 그대로 카드를 정렬해야 함."""
        from PySide6 import QtWidgets
        from overlay_ui import Poe2OverlayWindow

        with (
            patch("overlay_ui.load_user_state", return_value={"visited_zones": []}),
            patch("overlay_ui.save_user_state"),
        ):
            win = Poe2OverlayWindow()
            try:
                win.current_zone_name = "뼈 구덩이"
                screen_order = [
                    {"title": "타락의 흔적", "objective": "아르듀라의 세케마와 대화하기"},
                    {"title": "고대의 맹세", "objective": "유물의 용도 알아내기"},
                    {"title": "세케마의 시련", "objective": "발발라 처치"},
                ]
                win._active_quests = list(screen_order)
                # _ranked_quests는 의도적으로 역순으로 설정해 _active_quests 순서가 우선되는지 검증
                win._ranked_quests = list(reversed(screen_order))
                win._refresh_quest_guide_view()

                cards = win.in_app_quest_guide.quest_cards
                self.assertEqual(len(cards), 3)
                titles = [cards[i].findChildren(QtWidgets.QLabel)[0].text() for i in range(3)]
                self.assertEqual(titles, ["타락의 흔적", "고대의 맹세", "세케마의 시련"])
            finally:
                win._quitting = True
                win.close()
                self._app.processEvents()

    def test_v1095_official_support_gems_no_incompatible_aura_supports_and_titan_valley_spelling(self) -> None:
        """Lv.14/Lv.29 스킬 링크에서 장착 불가 보조 젬(오라 효율 I 등)이 0건이고 공식 보조젬·툴팁·'거신의 계곡' 표기가 정확해야 함."""
        from gem_cutting_overlay import get_skill_links_guide
        from in_app_game_views import _ACT_QUEST_FLOW_GRAPHS, build_gem_tooltip, lookup_quest_guide

        for lv in (14, 29):
            rows_by_skill = {
                str(r["skill"]).split("(")[0].strip(): list(r.get("supports") or [])
                for r in get_skill_links_guide(lv)["rows"]
            }
            # 1) 바람의 무희: 효율 I 금지, 고정·힘줄 절단·눈부신 효력 포함
            wd_sups = rows_by_skill["바람의 무희"]
            self.assertFalse(any("효율" in s for s in wd_sups), f"Lv.{lv} 바람의 무희에 장착 불가 '효율' 잔존: {wd_sups}")
            for req in ("고정", "힘줄 절단", "눈부신 효력"):
                self.assertTrue(any(req in s for s in wd_sups), f"Lv.{lv} 바람의 무희에 '{req}' 누락: {wd_sups}")

            # 2) 얼음의 전령: 범위 집중 금지, 범위 확대 I 포함
            hoi_sups = rows_by_skill["얼음의 전령"]
            self.assertFalse(any("범위 집중" in s for s in hoi_sups), f"Lv.{lv} 얼음의 전령에 '범위 집중' 잔존: {hoi_sups}")
            self.assertTrue(any("범위 확대 I" in s for s in hoi_sups), f"Lv.{lv} 얼음의 전령에 '범위 확대 I' 누락: {hoi_sups}")

        # 3) Lv.29 전투 격분 & 연발 사격 검증
        rows_29 = {
            str(r["skill"]).split("(")[0].strip(): list(r.get("supports") or [])
            for r in get_skill_links_guide(29)["rows"]
        }
        cf_sups = rows_29["전투 격분"]
        self.assertFalse(any("효율" in s for s in cf_sups), f"전투 격분에 장착 불가 '효율' 잔존: {cf_sups}")
        self.assertTrue(any("넘치는 충전 I" in s for s in cf_sups), f"전투 격분에 '넘치는 충전 I' 누락: {cf_sups}")

        br_sups = rows_29["연발 사격"]
        self.assertFalse(any("모래시계" in s for s in br_sups), f"연발 사격에 '모래시계' 잔존: {br_sups}")
        self.assertTrue(any("재사용 대기시간 회복 I" in s for s in br_sups), f"연발 사격에 '재사용 대기시간 회복 I' 누락: {br_sups}")

        # 4) 신규 공식 보조 젬 8종 툴팁 모두 등록·비어있지 않음 검증
        for gname in ("고정", "힘줄 절단", "눈부신 효력", "넘치는 충전 I", "범위 확대 I", "재사용 대기시간 회복 I", "식인 I", "명상 I"):
            tip = build_gem_tooltip(gname, role="보조 젬")
            self.assertIn(gname, tip)
            self.assertNotIn("현재 레벨 구간에 맞춰", tip, f"'{gname}'이 _GEM_TOOLTIP_DB에 미등록됨: {tip}")

        # 5) 액트2 공식 구역명 '거신의 계곡' 통일 검증
        vows = lookup_quest_guide("고대의 맹세", "유물", "거신의 계곡")
        self.assertIn("거신의 계곡", vows["action_now"])
        self.assertTrue(any("거신의 계곡" in s for s in vows["steps"]))
        act2_zones = [s["zone"] for s in _ACT_QUEST_FLOW_GRAPHS[2]["steps"]]
        self.assertIn("거신의 계곡", act2_zones)
        self.assertNotIn("거인의 계곡", act2_zones)

    def test_snipe_boss_main_and_uncut_gem_level_tier_badges_and_tooltips(self) -> None:
        """v1.1.209: 저격 보스 주력 전환 + 얼어붙는 포화 추천 제거 + 1~4등급 미가공 젬 배지·툴팁·데이터 정합성 검증."""
        from PySide6 import QtWidgets
        from gem_cutting_overlay import (
            BOW_GEM_POSITIONS,
            get_gem_uncut_requirement,
            get_recommended_bow_gems,
            get_recommended_support_gems,
            get_skill_links_guide,
        )
        from in_app_game_views import InAppSkillGuideWidget, build_gem_tooltip

        # 1) 모든 Lv.6+ 구간(특히 Lv.41)에서 저격 보스 주력 1행 유지 & 얼어붙는 포화 추천 완전 제거
        for lv in (6, 10, 15, 20, 29, 41, 70):
            rows = get_skill_links_guide(lv)["rows"]
            base_names = [r["skill"].split("(")[0].strip() for r in rows]
            self.assertEqual(len(base_names), len(set(base_names)), f"Lv.{lv} 중복 스킬 행 존재: {base_names}")
            self.assertEqual(base_names.count("저격"), 1, f"Lv.{lv}에 '저격' 행이 정확히 1개여야 함: {base_names}")
            self.assertNotIn("얼어붙는 포화", base_names, f"Lv.{lv}에 '얼어붙는 포화'가 남아 있음: {base_names}")

        for lv in (6, 20, 41, 55):
            rec_names = [r["name"] for r in get_recommended_bow_gems(lv)]
            self.assertIn("저격", rec_names)
            self.assertNotIn("얼어붙는 포화", rec_names)
            if lv >= 14:
                self.assertEqual(rec_names[0], "얼음 화살")

        # Lv.41 저격 추천 보조 젬 5종 (1~4등급) 정확성 검증
        expected_lv41_snipe_sups = [
            "기회의 창 I(Lv.1)",
            "모래시계(Lv.1)",
            "원거리 사격 I(Lv.14)",
            "요지부동 II(Lv.31)",
            "완벽(Lv.41)",
        ]
        sup41 = get_recommended_support_gems(41)
        sup41_by_skill = {s["skill"]: s["supports"] for s in sup41}
        self.assertIn("저격(Lv.6)", sup41_by_skill)
        self.assertEqual(sup41_by_skill["저격(Lv.6)"], expected_lv41_snipe_sups)
        self.assertFalse(any("얼어붙는 포화" in s["skill"] for s in sup41))

        links41 = get_skill_links_guide(41)
        rows41_by_base = {r["skill"].split("(")[0].strip(): r for r in links41["rows"]}
        self.assertEqual(rows41_by_base["얼음 화살"]["role"], "맵핑 1버튼")
        self.assertEqual(rows41_by_base["저격"]["role"], "보스 주력")
        self.assertEqual(rows41_by_base["저격"]["supports"], expected_lv41_snipe_sups)
        self.assertEqual(rows41_by_base["연발 사격"]["role"], "보스 3버튼")
        self.assertEqual(rows41_by_base["얼음의 전령"]["role"], "자동 오라(버튼X)")
        self.assertEqual(rows41_by_base["탈출 사격"]["role"], "유틸(선택)")

        # 감지용 그리드 좌표 및 아이콘 매핑에는 얼어붙는 포화가 유지되어야 함
        self.assertIn("얼어붙는 포화", BOW_GEM_POSITIONS)
        icon_idx = json.loads((ROOT / "data" / "gem_icons" / "index.json").read_text(encoding="utf-8-sig"))
        self.assertIn("얼어붙는 포화", icon_idx)
        self.assertIn("저격", icon_idx)

        # 2) SSOT get_gem_uncut_requirement 검증 (저격 + 1~4등급 보조 젬 포함)
        cases = [
            ("얼음 화살", "skill", 5, "미가공 스킬 5레벨"),
            ("저격", "skill", 3, "미가공 스킬 3레벨"),
            ("얼어붙는 포화", "skill", 3, "미가공 스킬 3레벨"),
            ("얼음의 전령", "spirit", 4, "미가공 정신력 4레벨"),
            ("전투 격분", "spirit", 8, "미가공 정신력 8레벨"),
            ("기회의 창 I", "support", 1, "미가공 보조 1등급"),
            ("모래시계", "support", 1, "미가공 보조 1등급"),
            ("원거리 사격 I", "support", 2, "미가공 보조 2등급"),
            ("원소 병기 I", "support", 2, "미가공 보조 2등급"),
            ("눈부신 효력", "support", 1, "미가공 보조 1등급"),
            ("요지부동 II", "support", 3, "미가공 보조 3등급"),
            ("초치명타", "support", 3, "미가공 보조 3등급"),
            ("완벽", "support", 4, "미가공 보조 4등급"),
        ]
        for gname, exp_kind, exp_lv, exp_badge in cases:
            req = get_gem_uncut_requirement(gname)
            self.assertEqual(req["kind"], exp_kind, gname)
            self.assertEqual(req["uncut_level"], exp_lv, gname)
            self.assertEqual(req["short_badge"], exp_badge, gname)
            self.assertIn("미가공", req["full_label"], gname)

        # 3) build_gem_tooltip에 미가공 생성 요구·저격 운용법 포함 & 확정 치명타 금지 검증
        snipe_tip = build_gem_tooltip("저격")
        self.assertIn("미가공 스킬 젬 3레벨", snipe_tip)
        self.assertIn("얼음 화살로 동결 후 저격 집중 유지, 완벽한 타이밍에 직접 명중해 동결 소모로 폭발 강화.", snipe_tip)
        self.assertNotIn("확정 치명타", snipe_tip)
        self.assertIn("미가공 스킬 젬 5레벨", build_gem_tooltip("얼음 화살"))
        self.assertIn("미가공 정신력 젬 8레벨", build_gem_tooltip("전투 격분"))
        self.assertIn("미가공 보조 젬 2등급", build_gem_tooltip("원거리 사격 I"))
        self.assertIn("미가공 보조 젬 3등급", build_gem_tooltip("요지부동 II"))
        self.assertIn("미가공 보조 젬 4등급", build_gem_tooltip("완벽"))

        # 4) InAppSkillGuideWidget UI 라벨에 Lv.41 저격 + 1~4등급 미가공 배지 실제 렌더링 검증
        w = InAppSkillGuideWidget()
        try:
            w.set_level(41)
            all_row_texts = "\n".join(
                lbl.text()
                for rf in w.skill_rows
                for lbl in rf.findChildren(QtWidgets.QLabel)
            )
            self.assertIn("미가공 스킬 3레벨", all_row_texts)
            self.assertIn("미가공 스킬 5레벨", all_row_texts)
            self.assertIn("미가공 보조 1등급", all_row_texts)
            self.assertIn("미가공 보조 2등급", all_row_texts)
            self.assertIn("미가공 보조 3등급", all_row_texts)
            self.assertIn("미가공 보조 4등급", all_row_texts)
            self.assertIn("기회의 창 I", all_row_texts)
            self.assertIn("원거리 사격 I", all_row_texts)
            self.assertIn("요지부동 II", all_row_texts)
            self.assertIn("완벽", all_row_texts)
            self.assertIn("맵핑 1버튼", all_row_texts)
            self.assertIn("보스 주력", all_row_texts)

            all_spirit_texts = "\n".join(
                lbl.text()
                for sc in w.spirit_cards
                for lbl in sc.findChildren(QtWidgets.QLabel)
            )
            self.assertIn("미가공 정신력 4레벨", all_spirit_texts)
            self.assertIn("미가공 정신력 8레벨", all_spirit_texts)
            self.assertIn("미가공 스킬 젬 5레벨", w.bow_gem_cards["얼음 화살"].toolTip())
        finally:
            w.close()
            self._app.processEvents()

        # 5) 데이터셋·버전 정합성 검증 (skill_gem_guide / passive_progression / data_loader / version.json)
        sgg = json.loads((ROOT / "data" / "skill_gem_guide.json").read_text(encoding="utf-8-sig"))
        sgg_blob = json.dumps(sgg, ensure_ascii=False)
        self.assertNotIn("얼어붙는 포화", sgg_blob)
        self.assertNotIn("확정 치명타", sgg_blob)
        snipe_gem = next((g for g in sgg.get("gems", []) if g.get("name_ko") == "저격"), None)
        self.assertIsNotNone(snipe_gem)
        self.assertEqual(
            snipe_gem.get("recommended_supports"),
            ["기회의 창 I", "모래시계", "원거리 사격 I", "요지부동 II", "완벽"],
        )
        self.assertTrue(
            any(
                "저격" in stage.get("recommended_uncut_skill", [])
                for stage in sgg.get("stages", [])
                if int(stage.get("min_level", 0)) >= 41
            )
        )
        pp_txt = (ROOT / "data" / "passive_progression.json").read_text(encoding="utf-8-sig")
        self.assertNotIn("얼어붙는 포화", pp_txt)
        self.assertNotIn("확정 치명타", pp_txt)
        dl_txt = (ROOT / "data_loader.py").read_text(encoding="utf-8-sig")
        self.assertNotIn("얼어붙는 포화", dl_txt)
        ver = json.loads((ROOT / "version.json").read_text(encoding="utf-8-sig"))
        ver_parts = tuple(int(part) for part in str(ver["version"]).split("."))
        self.assertEqual(len(ver_parts), 3)
        self.assertGreaterEqual(ver_parts, (1, 1, 209))
        self.assertIsInstance(ver.get("release_notes"), str)
        self.assertTrue(ver["release_notes"].strip())

    def test_passive_tree_deadeye_ascendancy_guide_cards_and_level_highlight(self) -> None:
        """v1.0.97: 패시브 추천 탭에 데드아이 1~4차 전직 패시브 가이드 패널(4카드+툴팁+레벨별 강조) 및 공식 명칭('몰려드는 바람') 검증."""
        from pathlib import Path
        from PySide6 import QtWidgets
        from in_app_game_views import (
            DEADEYE_ASCENDANCY_STEPS,
            InAppPassiveTreeWidget,
            get_ascendancy_guide,
        )

        # 1) SSOT 데이터 및 레벨별 활성 단계 검증
        self.assertEqual(len(DEADEYE_ASCENDANCY_STEPS), 4)
        g29 = get_ascendancy_guide(29)
        self.assertEqual(g29["active_index"], 0)
        self.assertEqual(get_ascendancy_guide(45)["active_index"], 1)
        self.assertEqual(get_ascendancy_guide(70)["active_index"], 2)
        self.assertEqual(get_ascendancy_guide(85)["active_index"], 3)

        # 2) InAppPassiveTreeWidget UI 카드 4개 + 공식 명칭 + 툴팁 + 레벨별 강조 검증
        w = InAppPassiveTreeWidget()
        try:
            self.assertTrue(hasattr(w, "ascendancy_bar"))
            self.assertTrue(hasattr(w, "ascendancy_cards"))
            self.assertEqual(len(w.ascendancy_cards), 4)

            all_card_txt = "\n".join(
                lbl.text()
                for card in w.ascendancy_cards
                for lbl in card.findChildren(QtWidgets.QLabel)
            )
            for official_name in ("몰려드는 바람", "끝없는 탄약", "짜릿한 추격"):
                self.assertIn(official_name, all_card_txt)
            for card in w.ascendancy_cards:
                self.assertIn("이유", card.toolTip())

            w.set_build_state(level=29, allocated_ids=set())
            self.assertTrue(bool(w.ascendancy_cards[0].property("active_step")))
            self.assertFalse(bool(w.ascendancy_cards[1].property("active_step")))

            w.set_build_state(level=45, allocated_ids=set())
            self.assertFalse(bool(w.ascendancy_cards[0].property("active_step")))
            self.assertTrue(bool(w.ascendancy_cards[1].property("active_step")))
        finally:
            w.close()
            self._app.processEvents()

        # 3) data/passive_progression.json 비공식 명칭 '바람 모으기' -> 공식 명칭 '몰려드는 바람' 교정 확인
        prog_txt = (Path(__file__).resolve().parent.parent / "data" / "passive_progression.json").read_text(
            encoding="utf-8-sig"
        )
        self.assertNotIn("바람 모으기", prog_txt)
        self.assertIn("몰려드는 바람", prog_txt)

    def test_build_roadmap_recommendations_widget_and_7_tab_integration(self) -> None:
        """v1.0.98: 보유 커런시·레벨 기반 5단계 성장 로드맵 엔진 + InAppBuildRoadmapWidget + 7탭 사이드바 연동 검증."""
        from in_app_game_views import (
            BUILD_ROADMAP_STAGES,
            FINAL_BUILD_TARGETS,
            InAppBuildRoadmapWidget,
            _BuildRoadmapGraphWidget,
            get_roadmap_recommendation,
        )
        from overlay_ui import Poe2OverlayWindow

        # 1) SSOT 데이터 검증
        self.assertEqual(len(FINAL_BUILD_TARGETS), 3)
        self.assertEqual(len(BUILD_ROADMAP_STAGES), 5)

        # 2) Lv.29, 5엑잘 0디바인 -> Stage 1, 목걸이/정신력 젬 구매 가능, 목표 저축 15 엑잘
        r1 = get_roadmap_recommendation(level=29, exalted=5, divine=0)
        self.assertEqual(r1["current_stage_idx"], 0)
        self.assertEqual(r1["current_stage"]["id"], "stage1_act2_3")
        self.assertTrue(r1["upgrades"][0]["can_afford"])  # 목걸이 (1~3 엑잘)
        self.assertTrue(r1["upgrades"][1]["can_afford"])  # 8레벨 정신력 젬 (1~2 엑잘)
        self.assertIn("15", r1["save_target_text"])
        self.assertIn("구매 가능", r1["action_headline"])

        # 3) Lv.70, 0엑잘 2디바인 -> Stage 3, 20디바인 저축 안내
        r3 = get_roadmap_recommendation(level=70, exalted=0, divine=2)
        self.assertEqual(r3["current_stage_idx"], 2)
        self.assertEqual(r3["current_stage"]["id"], "stage3_early_map")
        self.assertIn("20", r3["save_target_text"])
        self.assertIn("20", r3["current_stage"]["caution_tip"])

        # 4) Lv.85, 60디바인, HoWA 목표 빌드 -> Stage 5 HoWA 종결 안내
        r5 = get_roadmap_recommendation(level=85, exalted=0, divine=60, target_build="howa_int_dex_stack")
        self.assertEqual(r5["current_stage_idx"], 4)
        self.assertEqual(r5["current_stage"]["id"], "stage5_endgame")
        up_titles = " ".join(u["title"] for u in r5["upgrades"])
        self.assertIn("HoWA", up_titles)

        # 5) InAppBuildRoadmapWidget UI + 스핀박스/콤보박스 변경 콜백 + 5단계 그래프 페인트 스모크
        cb_events = []
        w = InAppBuildRoadmapWidget(
            level=29,
            exalted=5,
            divine=0,
            target_build="crit_eves_allrounder",
            on_state_changed=lambda ex, dv, tb: cb_events.append((ex, dv, tb)),
        )
        try:
            self.assertIsInstance(w.roadmap_graph, _BuildRoadmapGraphWidget)
            self.assertEqual(len(w.upgrade_cards), 3)
            w.spin_exalted.setValue(12)
            w.spin_divine.setValue(3)
            w.cmb_target_build.setCurrentIndex(1)  # howa_int_dex_stack
            self._app.processEvents()
            self.assertTrue(cb_events)
            self.assertEqual(cb_events[-1], (12, 3, "howa_int_dex_stack"))
            w.roadmap_graph.resize(680, 128)
            w.roadmap_graph.grab()
        finally:
            w.close()
            self._app.processEvents()

        # 6) overlay_ui 7탭 연동 & user_state 영구 저장 + 레벨 변경 자동 동기화
        saved = []
        with (
            patch(
                "overlay_ui.load_user_state",
                return_value={"roadmap_exalted": 7, "roadmap_divine": 1, "roadmap_target_build": "polcirkeln_dual_herald"},
            ),
            patch("overlay_ui.save_user_state", side_effect=lambda st: saved.append(dict(st))),
        ):
            win = Poe2OverlayWindow()
            try:
                self.assertEqual(len(win.nav_buttons), 8)
                self.assertIn("성장 로드맵", win.nav_buttons[5].text())
                self.assertIn("MCP", win.nav_buttons[6].text())
                self.assertEqual(win.in_app_build_roadmap.spin_exalted.value(), 7)
                self.assertEqual(win.in_app_build_roadmap.spin_divine.value(), 1)
                win._set_level(70)
                self.assertEqual(win.in_app_build_roadmap._level, 70)
                win.in_app_build_roadmap.spin_divine.setValue(4)
                self._app.processEvents()
                self.assertEqual(win.user_state.get("roadmap_divine"), 4)
                self.assertTrue(saved)
            finally:
                win._quitting = True
                win.close()
                self._app.processEvents()

    def test_build_roadmap_target_skill_guides_and_rotation_card_switching(self):
        """v1.0.99: 목표 빌드별 최적 스킬 구성·맵핑/보스 실전 사용법 SSOT 및 콤보박스 전환 즉시 갱신 검증."""
        from in_app_game_views import (
            FINAL_BUILD_SKILL_GUIDES,
            InAppBuildRoadmapWidget,
            get_target_build_skill_guide,
        )

        # 1) SSOT 3종 빌드 모두 필수 키(title, active_skills, spirit_auras, mapping_howto, boss_howto) 존재 및 핵심 스킬 포함
        expected_ids = ("crit_eves_allrounder", "howa_int_dex_stack", "polcirkeln_dual_herald")
        for bid in expected_ids:
            self.assertIn(bid, FINAL_BUILD_SKILL_GUIDES)
            g = get_target_build_skill_guide(bid)
            self.assertTrue(g.get("title"))
            self.assertIsInstance(g.get("active_skills"), list)
            self.assertGreaterEqual(len(g["active_skills"]), 4)
            self.assertTrue(g.get("spirit_auras"))
            self.assertTrue(g.get("mapping_howto"))
            self.assertTrue(g.get("boss_howto"))

        g1 = get_target_build_skill_guide("crit_eves_allrounder")
        self.assertTrue(any("저격" in s for s in g1["active_skills"]))
        self.assertIn("저격", g1["boss_howto"])

        g2 = get_target_build_skill_guide("howa_int_dex_stack")
        self.assertTrue(any("폭풍 소환사 화살" in s for s in g2["active_skills"]))
        self.assertIn("폭풍 소환사 화살", g2["boss_howto"])

        g3 = get_target_build_skill_guide("polcirkeln_dual_herald")
        self.assertTrue(any("혜성" in s for s in g3["active_skills"]))
        self.assertIn("폴시르켈른", g3["spirit_auras"])
        self.assertIn("폴시르켈른", g3["mapping_howto"])

        for bid in expected_ids:
            gb = get_target_build_skill_guide(bid)
            joined = " ".join(gb["active_skills"]) + " " + gb["boss_howto"] + " " + gb["mapping_howto"]
            self.assertIn("저격", joined)
            self.assertIn("기회의 창 I", joined)
            self.assertIn("완벽", joined)
            self.assertIn("얼음 화살로 동결 후 저격 집중 유지, 완벽한 타이밍에 직접 명중해 동결 소모로 폭발 강화", gb["boss_howto"])
            self.assertNotIn("얼어붙는 포화", joined)
            self.assertNotIn("확정 치명타", joined)

        # 미등록 ID 폴백 시 1위 빌드 반환
        g_fallback = get_target_build_skill_guide("unknown_build_id")
        self.assertEqual(g_fallback["title"], g1["title"])

        # 2) InAppBuildRoadmapWidget UI 카드 생성 및 목표 빌드 콤보박스 전환 시 즉시 갱신 검증
        w = InAppBuildRoadmapWidget()
        try:
            self.assertIsNotNone(w.skill_rotation_card)
            self.assertIn("치명타", w.lbl_rotation_title.text())
            self.assertIn("저격", w.lbl_rotation_skills.text())
            self.assertIn("저격", w.lbl_rotation_boss.text())
            self.assertIn("얼음의 전령", w.lbl_rotation_auras.text())
            self.assertIn("얼음 화살", w.lbl_rotation_mapping.text())

            # 2위(HoWA)로 전환
            w.cmb_target_build.setCurrentIndex(1)
            self._app.processEvents()
            self.assertIn("HoWA", w.lbl_rotation_title.text())
            self.assertIn("폭풍 소환사 화살", w.lbl_rotation_skills.text())
            self.assertIn("폭풍 소환사 화살", w.lbl_rotation_boss.text())

            # 3위(폴시르켈른)로 전환
            w.cmb_target_build.setCurrentIndex(2)
            self._app.processEvents()
            self.assertIn("폴시르켈른", w.lbl_rotation_title.text())
            self.assertIn("혜성", w.lbl_rotation_skills.text())
            self.assertIn("폴시르켈른", w.lbl_rotation_mapping.text())
            self.assertIn("혜성", w.lbl_rotation_boss.text())
        finally:
            w.close()
            self._app.processEvents()

    def test_roadmap_visual_hierarchy_hero_font_and_collapsible_details(self) -> None:
        """v1.1.0: 성장 로드맵 시각 계층(히어로 19px 초대형 + 큰 액션 버튼 + 1줄 슬림 업그레이드 카드 + 상세 정보 기본 접힘 토글) 검증."""
        import re
        from in_app_game_views import InAppBuildRoadmapWidget

        w = InAppBuildRoadmapWidget(level=29, exalted=5, divine=0)
        try:
            w.show()
            self._app.processEvents()

            # 1) 히어로 헤드라인 초대형 폰트(>=17px) + 큰 액션 버튼(>=38px)
            ss_hero = w.lbl_action_headline.styleSheet()
            m_px = re.search(r"font-size:\s*(\d+)px", ss_hero)
            self.assertIsNotNone(m_px, f"히어로 라벨에 font-size가 없음: {ss_hero}")
            self.assertGreaterEqual(int(m_px.group(1)), 17)
            self.assertTrue(hasattr(w, "btn_hero_action"))
            self.assertGreaterEqual(w.btn_hero_action.minimumHeight(), 38)

            # 2) 상세 정보 섹션 기본 접힘 -> 토글 클릭 시 펼침 -> 재클릭 시 접힘
            self.assertTrue(hasattr(w, "btn_toggle_details"))
            self.assertTrue(hasattr(w, "details_container"))
            self.assertFalse(w.details_container.isVisible())
            self.assertFalse(w.btn_toggle_details.isChecked())

            w.btn_toggle_details.click()
            self._app.processEvents()
            self.assertTrue(w.details_container.isVisible())
            self.assertTrue(w.btn_toggle_details.isChecked())

            w.btn_toggle_details.click()
            self._app.processEvents()
            self.assertFalse(w.details_container.isVisible())

            # 3) 슬림 업그레이드 카드: 상세 설명은 툴팁에 담기고 1줄 유지
            self.assertEqual(len(w.upgrade_cards), 3)
            self.assertTrue(all(bool(c.toolTip().strip()) for c in w.upgrade_cards))
        finally:
            w.close()
            self._app.processEvents()

    def test_roadmap_graph_no_bottom_clipping_and_spinbox_widths(self) -> None:
        """v1.1.1: 5단계 그래프 카드 하단 테두리가 위젯 높이를 넘겨 잘리지 않고, 엑잘/디바인 SpinBox 숫자가 잘리지 않는 충분한 폭인지 검증."""
        from in_app_game_views import InAppBuildRoadmapWidget

        w = InAppBuildRoadmapWidget(level=31, exalted=2, divine=0)
        try:
            w.resize(1100, 620)
            w.show()
            self._app.processEvents()

            g = w.roadmap_graph
            # 1) 기본 표시 높이 및 최소 96px 높이에서도 모든 노드 카드 하단(+테두리 여유 2px)이 위젯 높이를 초과하지 않아야 함
            for test_h in (g.height(), 96, 108):
                g.resize(960, test_h)
                rects = g._compute_rects()
                self.assertEqual(len(rects), 5)
                for idx, r in enumerate(rects):
                    self.assertLessEqual(
                        r.bottom() + 2.0,
                        float(g.height()),
                        f"stage {idx} bottom={r.bottom()} overflows widget height={g.height()}",
                    )
                    self.assertGreaterEqual(r.top(), 4.0)

            # 2) 엑잘·디바인 SpinBox는 두 자리/세 자리 숫자 + 화살표가 잘리지 않도록 충분한 폭 확보
            self.assertGreaterEqual(w.spin_exalted.minimumWidth(), 84)
            self.assertGreaterEqual(w.spin_divine.minimumWidth(), 78)
        finally:
            w.close()
            self._app.processEvents()

    def test_first_ascendancy_auto_detection_from_quests_and_level(self) -> None:
        """v1.1.2: 퀘스트 목록·방문 지역·레벨 상태로 1차 전직 완료/진행 중/도전 가능/미도달을 자동 판정해 성장 로드맵에 반영."""
        from PySide6 import QtWidgets
        from in_app_game_views import (
            InAppBuildRoadmapWidget,
            get_roadmap_recommendation,
            infer_first_ascendancy_status,
        )

        # 1) Lv.18 액트2 도달 전 -> locked
        s_low = infer_first_ascendancy_status(level=18, active_quests=[], visited_zones=["클리어펠 야영지"])
        self.assertFalse(s_low["done"])
        self.assertEqual(s_low["status"], "locked")

        # 2) Lv.25 + '힘을 향한 상승' 퀘스트가 아직 활성 목록에 남아 있으면 세케마의 시련을 방문했어도 미완료(in_progress)
        s_active = infer_first_ascendancy_status(
            level=25,
            active_quests=[{"title": "힘을 향한 상승", "objective": "세케마의 시련 완료"}],
            visited_zones=["배반자의 통로", "세케마의 시련"],
        )
        self.assertFalse(s_active["done"])
        self.assertEqual(s_active["status"], "in_progress")

        # 3) Lv.31 + 세케마의 시련 방문 + 활성 퀘스트에 전직 퀘스트 없음 (현재 사용자 상태) -> done!
        s_done = infer_first_ascendancy_status(
            level=31,
            active_quests=[
                {"title": "관례의 대가", "objective": "데샤르에서 증거 찾기"},
                {"title": "타락의 흔적", "objective": "데샤르 올라가기"},
            ],
            visited_zones=["배반자의 통로", "세케마의 시련", "데샤르"],
        )
        self.assertTrue(s_done["done"])
        self.assertEqual(s_done["status"], "done")

        # 4) Lv.38 + 액트3 진입 + 전직 퀘스트 미노출 -> done!
        s_act3 = infer_first_ascendancy_status(
            level=38,
            active_quests=[{"title": "고대의 유산", "objective": "지구라트 야영지"}],
            visited_zones=["3장", "지구라트 야영지"],
        )
        self.assertTrue(s_act3["done"])
        self.assertEqual(s_act3["status"], "done")

        # 5) get_roadmap_recommendation 및 InAppBuildRoadmapWidget UI 반영 검증
        rec_done = get_roadmap_recommendation(
            level=31,
            exalted=2,
            divine=0,
            active_quests=[{"title": "타락의 흔적", "objective": "데샤르 올라가기"}],
            visited_zones=["세케마의 시련", "데샤르"],
        )
        self.assertTrue(rec_done["ascendancy_1"]["done"])
        asc_up = [u for u in rec_done["upgrades"] if "1차 전직" in u["title"]][0]
        self.assertTrue(asc_up["completed"])
        self.assertIn("완료", asc_up["shortfall_text"])

        w = InAppBuildRoadmapWidget(
            level=31,
            exalted=2,
            divine=0,
            active_quests=[{"title": "힘을 향한 상승", "objective": "세케마의 시련 완료"}],
            visited_zones=["세케마의 시련"],
        )
        try:
            texts_before = " ".join(
                lbl.text() for lbl in w.upgrade_cards[2].findChildren(QtWidgets.QLabel)
            )
            self.assertIn("진행 중", texts_before)

            w.update_state(
                active_quests=[{"title": "타락의 흔적", "objective": "데샤르 올라가기"}],
                visited_zones=["세케마의 시련", "데샤르"],
            )
            self._app.processEvents()
            texts_after = " ".join(
                lbl.text() for lbl in w.upgrade_cards[2].findChildren(QtWidgets.QLabel)
            )
            self.assertIn("1차 전직 완료", texts_after)
        finally:
            w.close()
            self._app.processEvents()


if __name__ == "__main__":
    unittest.main(verbosity=2)
