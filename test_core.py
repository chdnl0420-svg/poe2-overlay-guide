"""POE2 오버레이 앱 핵심 코어 모듈 자동 단위 테스트."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from clipboard_eval import ItemClipboardEvaluator
from data_loader import GuideDataStore
from equipped_compare import compare_with_equipped, item_eval_to_equipped_record
from log_watcher import LogTailWatcher, PoeLogParser, match_zone
from passive_canvas import (
    DEFAULT_ORIGIN_X_RATIO,
    DEFAULT_ORIGIN_Y_RATIO,
    DEFAULT_SCALE,
    PassiveTreeOverlayCanvas,
    apply_cursor_zoom,
    apply_drag_closed_loop_correction,
    compute_anchor_drag_pan,
    compute_edge_scroll_delta,
    compute_frame_diff,
    compute_velocity_lead,
    detect_camera_motion,
    estimate_frame_shift_px,
    is_point_on_passive_node,
    learn_zoom_factor,
    load_passive_tree_layout,
    should_check_frame_diff,
    tree_to_screen,
    vision_to_canvas_transform,
)
from win_utils import WindowRectInfo, compute_anchored_position, is_poe2_window_match, is_window_foreground


class TestPoe2OverlayCore(unittest.TestCase):
    def setUp(self) -> None:
        self.store = GuideDataStore()
        self.parser = PoeLogParser(self.store.acts_zones.get("log_patterns"))
        self.evaluator = ItemClipboardEvaluator(self.store.item_eval_rules)

    def test_log_parsing_korean_and_english(self) -> None:
        ev_ko_zone = self.parser.parse_line(
            "2026/12/14 13:10:02 123456 [INFO Client 999] : 지구라트 야영지에 진입했습니다."
        )
        self.assertIsNotNone(ev_ko_zone)
        self.assertEqual(ev_ko_zone.kind, "zone")
        self.assertEqual(ev_ko_zone.value, "지구라트 야영지")

        matched_ko = match_zone(ev_ko_zone.value, self.store.get_zones())
        self.assertIsNotNone(matched_ko)
        self.assertEqual(matched_ko["act"], 3)

        ev_en_zone = self.parser.parse_line(
            "2026/12/14 13:11:05 123457 [INFO Client 999] : You have entered Clearfell Encampment."
        )
        self.assertIsNotNone(ev_en_zone)
        self.assertEqual(ev_en_zone.kind, "zone")
        matched_en = match_zone(ev_en_zone.value, self.store.get_zones())
        self.assertIsNotNone(matched_en)
        self.assertEqual(matched_en["act"], 1)

        ev_ko_lv = self.parser.parse_line(
            "2026/12/14 13:12:00 123458 [INFO Client 999] : 얼음궁수(데드아이)이(가) 31 레벨이 되었습니다."
        )
        self.assertIsNotNone(ev_ko_lv)
        self.assertEqual(ev_ko_lv.kind, "level")
        self.assertEqual(ev_ko_lv.value, 31)

        ev_en_lv = self.parser.parse_line(
            "2026/12/14 13:12:30 123459 [INFO Client 999] : FrostRanger (Deadeye) is now level 45"
        )
        self.assertIsNotNone(ev_en_lv)
        self.assertEqual(ev_en_lv.kind, "level")
        self.assertEqual(ev_en_lv.value, 45)

    def test_log_tail_watcher_incremental(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "KakaoClient.txt"
            log_file.write_text(
                "2026/12/14 13:00:00 [INFO] : 클리어펠에 진입했습니다.\n",
                encoding="utf-8",
            )
            watcher = LogTailWatcher(self.parser)
            init_events = watcher.set_path(log_file)
            self.assertEqual(len(init_events), 1)
            self.assertEqual(init_events[0].value, "클리어펠")

            with log_file.open("a", encoding="utf-8") as f:
                f.write("2026/12/14 13:05:00 [INFO] : 테스트캐릭이(가) 31 레벨이 되었습니다.\n")
                f.write("2026/12/14 13:05:10 [INFO] : 지구라트 야영지에 진입했습니다.\n")

            new_events = watcher.poll()
            self.assertEqual(len(new_events), 2)
            self.assertEqual(new_events[0].kind, "level")
            self.assertEqual(new_events[0].value, 31)
            self.assertEqual(new_events[1].kind, "zone")
            self.assertEqual(new_events[1].value, "지구라트 야영지")

    def test_log_instance_seed_parsing_and_watcher_tracking(self) -> None:
        line = '2026/12/15 11:02:15 123456 [DEBUG Client 143136] Generating level 4 area "G1_4" with seed 2927898530'
        ev = self.parser.parse_line(line)
        self.assertIsNotNone(ev)
        self.assertEqual(ev.kind, "instance")
        self.assertEqual(ev.value["area_code"], "G1_4")
        self.assertEqual(ev.value["seed"], "2927898530")
        self.assertEqual(ev.value["instance_key"], "G1_4__2927898530")

        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "KakaoClient.txt"
            log_file.write_text(
                line + "\n"
                "2026/12/15 11:02:18 123459 [INFO Client 143136] : 그렐우드에 진입했습니다.\n",
                encoding="utf-8",
            )
            watcher = LogTailWatcher(self.parser)
            watcher.set_path(log_file)
            self.assertEqual(watcher.current_instance_key, "G1_4__2927898530")
            self.assertEqual(watcher.last_area_code, "G1_4")
            self.assertEqual(watcher.last_area_seed, "2927898530")

            # 같은 맵이 새 시드로 초기화되어 재입장
            with log_file.open("a", encoding="utf-8") as f:
                f.write(
                    '2026/12/15 11:15:00 123999 [DEBUG Client 143136] Generating level 4 area "G1_4" with seed 999888777\n'
                    "2026/12/15 11:15:02 124001 [INFO Client 143136] : 그렐우드에 진입했습니다.\n"
                )
            watcher.poll()
            self.assertEqual(watcher.current_instance_key, "G1_4__999888777")

    def test_passive_stage_matching_and_respec(self) -> None:
        st_early = self.store.match_passive_stage(12)
        st_swap = self.store.match_passive_stage(31)
        st_mid = self.store.match_passive_stage(50)
        st_map = self.store.match_passive_stage(68)

        self.assertLessEqual(st_early["level_min"], 12)
        self.assertGreaterEqual(st_early["level_max"], 12)
        self.assertLessEqual(st_swap["level_min"], 31)
        self.assertGreaterEqual(st_swap["level_max"], 31)
        self.assertTrue(len(st_swap.get("respec_remove", [])) >= 1)
        self.assertTrue(len(st_swap.get("respec_add", [])) >= 1)
        self.assertLessEqual(st_mid["level_min"], 50)
        self.assertLessEqual(st_map["level_min"], 68)

    def test_clipboard_eval_korean_bow_and_boots(self) -> None:
        bow_ko = """아이템 종류: 활
희귀도: 희귀
서리송곳니 쌍줄 활
쌍줄 활
--------
아이템 레벨: 48
--------
물리 피해 115% 증가
냉기 피해 32~64 추가
공격 속도 18% 증가
모든 투사체 스킬 레벨 +2
"""
        res_bow = self.evaluator.evaluate(bow_ko)
        self.assertTrue(res_bow.is_poe_item)
        self.assertEqual(res_bow.slot_key, "bow")
        self.assertEqual(res_bow.grade, "S")
        self.assertGreaterEqual(len(res_bow.matched_mods), 4)

        boots_no_ms = """아이템 종류: 장화
희귀도: 희귀
무거운 장화
--------
아이템 레벨: 35
--------
최대 생명력 +70
화염 저항 +35%
냉기 저항 +30%
"""
        res_boots_no_ms = self.evaluator.evaluate(boots_no_ms)
        self.assertEqual(res_boots_no_ms.slot_key, "boots")
        self.assertIn("이동 속도", res_boots_no_ms.verdict)

    def test_clipboard_eval_english_bow_and_non_item(self) -> None:
        bow_en = """Item Class: Bows
Rarity: Rare
Frostbite Dualstring Bow
Dualstring Bow
--------
Item Level: 54
--------
Adds 28 to 55 Cold Damage
120% increased Physical Damage
16% increased Attack Speed
+1 to Level of all Projectile Skills
"""
        res_en = self.evaluator.evaluate(bow_en)
        self.assertTrue(res_en.is_poe_item)
        self.assertEqual(res_en.slot_key, "bow")
        self.assertEqual(res_en.grade, "S")

        res_plain = self.evaluator.evaluate("그냥 일반 텍스트입니다.")
        self.assertFalse(res_plain.is_poe_item)

    def test_external_json_override_loading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            (data_dir / "acts_zones.json").write_text(
                json.dumps(
                    {
                        "zones": [
                            {
                                "id": "custom_zone",
                                "act": 2,
                                "name_ko": "테스트 사막",
                                "name_en": "Test Desert",
                                "level_range": "20-22",
                                "todo": ["커스텀 테스트"],
                                "next_zone_ko": "다음 사막",
                                "tip": "외부 JSON 연동 확인",
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            custom_store = GuideDataStore(data_dir=data_dir)
            self.assertTrue(custom_store.loaded_files["acts_zones.json"])
            self.assertEqual(custom_store.get_zones()[0]["name_ko"], "테스트 사막")

    def test_poe2_window_matching_and_filtering(self) -> None:
        self.assertTrue(is_poe2_window_match("Path of Exile 2", "POEWindowClass"))
        self.assertTrue(is_poe2_window_match("패스 오브 엑자일 2", "POEWindowClass"))
        self.assertTrue(is_poe2_window_match("Path of Exile 2", "CustomEngineWindow"))
        self.assertFalse(is_poe2_window_match("Path of Exile 2 - Google Chrome", "Chrome_WidgetWin_1"))
        self.assertFalse(is_poe2_window_match("POE2 데드아이 아이스샷 오버레이", "Qt672QWindowIcon"))
        self.assertFalse(is_poe2_window_match("Path of Exile 2", "CabinetWClass"))

    def test_compute_anchored_position_default_and_relative(self) -> None:
        poe = WindowRectInfo(
            hwnd=1001,
            title="Path of Exile 2",
            class_name="POEWindowClass",
            left=100,
            top=50,
            right=2020,
            bottom=1130,
            width=1920,
            height=1080,
            is_minimized=False,
            is_foreground=True,
        )
        # 기본값: 우상단 안쪽 (poe_right - overlay_w - 16, poe_top + 48)
        x, y = compute_anchored_position(poe, overlay_w=410, overlay_h=560, rel_offset=None)
        self.assertEqual((x, y), (2020 - 410 - 16, 50 + 48))

        # 사용자 드래그 상대 오프셋 유지 (POE2 창 이동 시 그대로 따라감)
        poe_moved = WindowRectInfo(
            hwnd=1001,
            title="Path of Exile 2",
            class_name="POEWindowClass",
            left=500,
            top=120,
            right=2420,
            bottom=1200,
            width=1920,
            height=1080,
            is_minimized=False,
            is_foreground=True,
        )
        mx, my = compute_anchored_position(poe_moved, overlay_w=410, overlay_h=560, rel_offset=(24, 60))
        self.assertEqual((mx, my), (524, 180))

        # 화면 밖으로 과도하게 벗어난 오프셋 안전 클램핑
        cx, cy = compute_anchored_position(poe_moved, overlay_w=410, overlay_h=560, rel_offset=(9999, 9999))
        self.assertEqual(cx, 2420 - 80)
        self.assertEqual(cy, 1200 - 44)

    def test_tree_to_screen_coordinate_transform(self) -> None:
        # 1080p 기준 scale=1.0
        sx, sy = tree_to_screen(rx=100, ry=-50, origin_x=960, origin_y=540, scale=1.0, poe_height=1080)
        self.assertAlmostEqual(sx, 1060.0)
        self.assertAlmostEqual(sy, 490.0)

        # 1440p (1440/1080 = 4/3) + scale=1.5 -> factor = 2.0
        sx2, sy2 = tree_to_screen(rx=120, ry=-80, origin_x=1280, origin_y=720, scale=1.5, poe_height=1440)
        self.assertAlmostEqual(sx2, 1280.0 + 240.0)
        self.assertAlmostEqual(sy2, 720.0 - 160.0)

    def test_equipped_compare_upgrade_and_keep(self) -> None:
        weak_bow = """아이템 종류: 활
희귀도: 마법
평범한 활
--------
아이템 레벨: 20
--------
물리 피해 40% 증가
"""
        strong_bow = """아이템 종류: 활
희귀도: 희귀
서리송곳니 쌍줄 활
--------
아이템 레벨: 48
--------
물리 피해 115% 증가
냉기 피해 32~64 추가
공격 속도 18% 증가
모든 투사체 스킬 레벨 +2
"""
        ev_weak = self.evaluator.evaluate(weak_bow)
        ev_strong = self.evaluator.evaluate(strong_bow)
        eq_weak = item_eval_to_equipped_record(ev_weak)

        # 약한 활 장착 중 -> 강한 활 복사 시 업그레이드 판정
        cmp_up = compare_with_equipped(ev_strong, eq_weak)
        self.assertEqual(cmp_up.status, "upgrade")
        self.assertGreater(cmp_up.delta, 0)
        self.assertIn("업그레이드 추천", cmp_up.headline)

        # 강한 활 장착 중 -> 약한 활 복사 시 유지 판정
        eq_strong = item_eval_to_equipped_record(ev_strong)
        cmp_keep = compare_with_equipped(ev_weak, eq_strong)
        self.assertEqual(cmp_keep.status, "keep")
        self.assertLess(cmp_keep.delta, 0)
        self.assertIn("유지", cmp_keep.headline)

    def test_req_level_warning_and_context_aware_scoring(self) -> None:
        crit_es_helmet = """아이템 종류: 투구
희귀도: 희귀
서리관 왕관
--------
요구 사항:
레벨: 45
--------
아이템 레벨: 55
--------
에너지 보호막 최대치 +140
치명타 확률 22% 증가
카오스 저항 +24%
"""
        # 1) 요구 레벨 초과 경고 (Lv.31 캐릭터가 요구 Lv.45 장비 확인)
        ev_mid = self.evaluator.evaluate(crit_es_helmet, current_level=31, stage_id="stage2_act3_iceshot_swap")
        self.assertEqual(ev_mid.req_level, 45)
        self.assertIn("창고 보관 추천", ev_mid.req_level_warning)

        # 2) 같은 아이템이라도 Lv.20(번개 구간) vs Lv.85(치명타·ES 하이브리드 구간) 점수·코멘트 차이
        ev_lv20 = self.evaluator.evaluate(crit_es_helmet, current_level=20, stage_id="stage1_act1_2_lightning")
        ev_lv85 = self.evaluator.evaluate(
            crit_es_helmet,
            current_level=85,
            stage_id="stage5_endgame_crit_es",
            checked_nodes={"stage5:0:Subterfuge Mask": True},
        )
        self.assertEqual(ev_lv85.req_level_warning, "")
        self.assertGreater(ev_lv85.score, ev_lv20.score)
        self.assertIn("비효율", ev_lv20.context_summary)
        self.assertIn("엔드게임", ev_lv85.context_summary)

    def test_passive_layout_stage_overlays_and_default_scale(self) -> None:
        self.assertAlmostEqual(DEFAULT_ORIGIN_X_RATIO, 0.265)
        self.assertAlmostEqual(DEFAULT_ORIGIN_Y_RATIO, 0.43)
        self.assertAlmostEqual(DEFAULT_SCALE, 0.27)
        layout = load_passive_tree_layout(Path(__file__).resolve().parent / "data")
        self.assertTrue(layout["from_external"])
        self.assertIn("stage2_act3_iceshot_swap", layout["stage_routes"])
        st2 = layout["stage_routes"]["stage2_act3_iceshot_swap"]
        self.assertGreater(len(st2.get("active_path", [])), 10)
        self.assertGreater(len(st2.get("respec_remove", [])), 0)
        self.assertGreater(len(st2.get("respec_add", [])), 0)

    def test_apply_cursor_zoom_invariant_point(self) -> None:
        origin_x, origin_y, scale = 420.0, 460.0, 0.27
        poe_h = 1080.0
        # 커서 아래에 위치한 임의의 트리 노드 (rx, ry)
        rx, ry = 540.0, -180.0
        cursor_x, cursor_y = tree_to_screen(rx, ry, origin_x, origin_y, scale, poe_h)

        # 확대 (+2 휠 스텝) 후에도 커서 아래 노드 화면 좌표가 불변인지 검증
        nox, noy, nscale = apply_cursor_zoom(origin_x, origin_y, scale, cursor_x, cursor_y, wheel_steps=2.0)
        self.assertGreater(nscale, scale)
        after_x, after_y = tree_to_screen(rx, ry, nox, noy, nscale, poe_h)
        self.assertAlmostEqual(after_x, cursor_x, places=6)
        self.assertAlmostEqual(after_y, cursor_y, places=6)

        # 축소 (-3 휠 스텝) 후에도 커서 아래 노드 화면 좌표가 불변인지 검증
        nox2, noy2, nscale2 = apply_cursor_zoom(nox, noy, nscale, cursor_x, cursor_y, wheel_steps=-3.0)
        self.assertLess(nscale2, nscale)
        after_x2, after_y2 = tree_to_screen(rx, ry, nox2, noy2, nscale2, poe_h)
        self.assertAlmostEqual(after_x2, cursor_x, places=6)
        self.assertAlmostEqual(after_y2, cursor_y, places=6)

    def test_compute_edge_scroll_delta_directions_and_bounds(self) -> None:
        poe = WindowRectInfo(
            hwnd=1001,
            title="Path of Exile 2",
            class_name="POEWindowClass",
            left=100,
            top=50,
            right=2020,
            bottom=1130,
            width=1920,
            height=1080,
            is_minimized=False,
            is_foreground=True,
        )
        # 좌/우/상/하 4방향 가장자리
        dx_l, dy_l = compute_edge_scroll_delta(105, 500, poe, dt_sec=0.1, margin_px=18, speed_px_per_sec=650.0)
        self.assertAlmostEqual(dx_l, 65.0)
        self.assertAlmostEqual(dy_l, 0.0)

        dx_r, dy_r = compute_edge_scroll_delta(2015, 500, poe, dt_sec=0.1, margin_px=18, speed_px_per_sec=650.0)
        self.assertAlmostEqual(dx_r, -65.0)
        self.assertAlmostEqual(dy_r, 0.0)

        dx_t, dy_t = compute_edge_scroll_delta(900, 55, poe, dt_sec=0.1, margin_px=18, speed_px_per_sec=650.0)
        self.assertAlmostEqual(dx_t, 0.0)
        self.assertAlmostEqual(dy_t, 65.0)

        dx_b, dy_b = compute_edge_scroll_delta(900, 1125, poe, dt_sec=0.1, margin_px=18, speed_px_per_sec=650.0)
        self.assertAlmostEqual(dx_b, 0.0)
        self.assertAlmostEqual(dy_b, -65.0)

        # 중앙 및 창 바깥은 (0, 0)
        self.assertEqual(compute_edge_scroll_delta(900, 500, poe, dt_sec=0.1), (0.0, 0.0))
        self.assertEqual(compute_edge_scroll_delta(50, 500, poe, dt_sec=0.1), (0.0, 0.0))

    def test_learn_zoom_factor_ema_and_guards(self) -> None:
        # 실제 게임 배율이 1.18x일 때 2틱 확대(0.20 -> 0.20 * 1.18^2)에서 자동 학습 확인
        zf = learn_zoom_factor(1.12, scale_prev=0.20, scale_new=0.20 * (1.18**2), delta_ticks=2.0)
        self.assertGreater(zf, 1.12)
        self.assertLess(zf, 1.18)

        # 휠 방향과 스케일 변화 방향이 모순되면(최소/최대 한계 걸림) 기존 값 유지
        zf_same = learn_zoom_factor(1.12, scale_prev=0.20, scale_new=0.20, delta_ticks=2.0)
        self.assertAlmostEqual(zf_same, 1.12)

    def test_zoom_boundary_blocks_excess_wheel_and_pan_drift(self) -> None:
        # 실제 최대 줌아웃 구간(0.10)은 허용되고, 최소 줌(0.07) 도달 후 추가 축소(-5틱)만 완전 불변(no-op)
        _, _, sc_mid = apply_cursor_zoom(400.0, 300.0, 0.12, 800.0, 500.0, wheel_steps=-2.0)
        self.assertLess(sc_mid, 0.11)

        ox, oy, sc = apply_cursor_zoom(400.0, 300.0, 0.07, 800.0, 500.0, wheel_steps=-5.0)
        self.assertAlmostEqual(ox, 400.0, places=6)
        self.assertAlmostEqual(oy, 300.0, places=6)
        self.assertAlmostEqual(sc, 0.07, places=6)

        # 최대 줌(0.66)에 도달한 상태에서 추가 확대(+5틱) -> scale과 origin 모두 완전 불변(no-op)
        ox2, oy2, sc2 = apply_cursor_zoom(400.0, 300.0, 0.66, 800.0, 500.0, wheel_steps=5.0)
        self.assertAlmostEqual(ox2, 400.0, places=6)
        self.assertAlmostEqual(oy2, 300.0, places=6)
        self.assertAlmostEqual(sc2, 0.66, places=6)

    def test_is_window_foreground_poe2_quickbar_and_other_apps(self) -> None:
        poe2_hwnd = 1001
        quickbar_hwnd = 2002
        unity_hwnd = 3003
        controller_hwnd = 4004

        # POE2 활성 창 -> True
        self.assertTrue(
            is_window_foreground(poe2_hwnd, allowed_hwnds=(quickbar_hwnd,), foreground_hwnd=poe2_hwnd)
        )
        # 패시브 원클릭 검색 바 클릭 순간 -> True (깜빡임 방지)
        self.assertTrue(
            is_window_foreground(poe2_hwnd, allowed_hwnds=(quickbar_hwnd,), foreground_hwnd=quickbar_hwnd)
        )
        # Unity 6 에디터 / 컨트롤러 설정 창 등 다른 앱 활성 -> False
        self.assertFalse(
            is_window_foreground(poe2_hwnd, allowed_hwnds=(quickbar_hwnd,), foreground_hwnd=unity_hwnd)
        )
        self.assertFalse(
            is_window_foreground(poe2_hwnd, allowed_hwnds=(quickbar_hwnd,), foreground_hwnd=controller_hwnd)
        )
        self.assertFalse(is_window_foreground(0, allowed_hwnds=(quickbar_hwnd,), foreground_hwnd=poe2_hwnd))

    def test_vision_to_canvas_transform_150_dpi(self) -> None:
        # 150% DPI: POE2 물리 2582x1550 -> Qt 논리 캔버스 1721x1033, 비전 다운샘플 1024x615
        cox, coy, ceff = vision_to_canvas_transform(
            tf_origin_x=460.0,
            tf_origin_y=270.0,
            tf_px_per_tree=0.0655,
            img_w=1024.0,
            img_h=615.0,
            canvas_w=1721.0,
            canvas_h=1033.0,
        )
        rx = 1721.0 / 1024.0
        ry = 1033.0 / 615.0
        self.assertAlmostEqual(cox, 460.0 * rx, places=4)
        self.assertAlmostEqual(coy, 270.0 * ry, places=4)
        # tree_to_screen에 다시 넣었을 때 정확히 이미지 비율과 일치(1.5x 중복 확대 없음!)
        sx, sy = tree_to_screen(1000.0, 0.0, cox, coy, ceff, 1033.0)
        self.assertAlmostEqual(sx - cox, 1000.0 * 0.0655 * rx, places=3)

    def test_is_point_on_passive_node_blocks_drag(self) -> None:
        pts = {"50459": (500.0, 400.0), "56651": (620.0, 400.0)}
        # 노드 반경 안 클릭 -> True (드래그 패닝 차단)
        self.assertTrue(is_point_on_passive_node(508.0, 405.0, pts, hit_radius_px=18.0))
        # 빈 배경 클릭 -> False (드래그 패닝 허용)
        self.assertFalse(is_point_on_passive_node(560.0, 460.0, pts, hit_radius_px=18.0))

    def test_compute_frame_diff_still_vs_moving(self) -> None:
        import numpy as np

        a = np.full((72, 144), 40, dtype=np.uint8)
        b = a.copy()
        # 정지 화면 -> 차이 0.0
        self.assertAlmostEqual(compute_frame_diff(a, b), 0.0, places=5)
        # 스크롤/줌으로 밝기 변화 -> threshold(1.8) 초과
        b[10:50, 20:120] = 85
        self.assertGreater(compute_frame_diff(a, b), 1.8)
        # None 또는 크기 불일치 -> 999.0 (안전 재탐색 유도)
        self.assertEqual(compute_frame_diff(None, b), 999.0)
        self.assertEqual(compute_frame_diff(a, np.zeros((10, 10), dtype=np.uint8)), 999.0)

    def test_still_frame_only_hide_while_moving_and_show_on_lock(self) -> None:
        from types import SimpleNamespace
        import numpy as np
        from PySide6 import QtWidgets

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        canvas = PassiveTreeOverlayCanvas(Path(__file__).resolve().parent / "data")
        try:
            canvas.resize(1280, 720)
            canvas.show()

            # 1) 초기 위치 A에서 비전 잠금 성공
            thumb_a = np.full((72, 144), 20, dtype=np.uint8)
            tf_a = SimpleNamespace(
                origin_x=450.0,
                origin_y=270.0,
                px_per_tree=0.0664,
                method="central_circle",
                mean_error_px=1.2,
            )
            gen_a = canvas._vision_gen
            canvas._is_moving = False
            canvas._on_vision_ready(gen_a, tf_a, 768.0, 390.0, thumb_a)
            self.assertIsNotNone(canvas._last_vision_tf)
            self.assertIsNotNone(canvas._locked_thumb)
            pan_a = canvas._live_pan_x

            # 2) 화면 이동 시작 -> 무숨김 실시간 추적 유지(_last_vision_tf 보존) + 세대(gen) 증가 + 정지 후 재스냅 예약
            canvas._mark_moving(settle_ms=80)
            self.assertTrue(canvas._is_moving)
            self.assertTrue(canvas._needs_vision_relock)
            self.assertIsNotNone(canvas._last_vision_tf)
            self.assertGreater(canvas._vision_gen, gen_a)

            # 3) 이동 전 세대(gen_a)의 낡은 비전 결과가 뒤늦게 도착해도 즉시 무시!
            canvas._is_moving = False
            tf_stale = SimpleNamespace(
                origin_x=111.0,
                origin_y=111.0,
                px_per_tree=0.0500,
                method="central_circle",
                mean_error_px=1.2,
            )
            canvas._on_vision_ready(gen_a, tf_stale, 768.0, 390.0, thumb_a)
            self.assertAlmostEqual(canvas._live_pan_x, pan_a, places=2)

            # 4) 새 위치 B에서 정지 후 새 세대(gen_b) 비전 미세 스냅 -> 위치 B로 무깜빡임 갱신!
            thumb_b = np.full((72, 144), 55, dtype=np.uint8)
            tf_b = SimpleNamespace(
                origin_x=610.0,
                origin_y=320.0,
                px_per_tree=0.0880,
                method="central_circle",
                mean_error_px=1.1,
            )
            gen_b = canvas._vision_gen
            canvas._on_vision_ready(gen_b, tf_b, 768.0, 390.0, thumb_b)
            self.assertIsNotNone(canvas._last_vision_tf)
            self.assertFalse(canvas._needs_vision_relock)
            self.assertNotAlmostEqual(canvas._live_pan_x, pan_a, places=1)
            self.assertIn("자동정렬 ON", canvas.quick_bar.lbl_lock_badge.text())
        finally:
            canvas.close()
            app.processEvents()

    def test_dark_poe2_screenshot_20px_shift_triggers_frame_diff(self) -> None:
        import cv2
        import numpy as np

        shot = Path(
            r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797232734977_0d00e198.jpg"
        )
        if not shot.is_file():
            self.skipTest("실제 POE2 테스트 스크린샷 없음")
        img = cv2.imread(str(shot))
        g1 = PassiveTreeOverlayCanvas._bgr_to_small_gray(img)
        shifted = np.roll(img, 20, axis=1)
        g2 = PassiveTreeOverlayCanvas._bgr_to_small_gray(shifted)
        self.assertAlmostEqual(compute_frame_diff(g1, g1), 0.0, places=5)
        self.assertGreater(compute_frame_diff(g1, g2), 1.8)

    def test_chat_and_orb_animation_does_not_trigger_frame_diff(self) -> None:
        import numpy as np

        base = np.full((540, 960, 3), 25, dtype=np.uint8)
        changed = base.copy()
        # 좌하단 채팅창 영역(y: 60~85%, x: 0~18%)에 밝은 채팅 메시지 추가
        changed[340:460, 10:170] = 220
        # 하단 양쪽 생명력/마나 오브 영역(y: 80~100%, x: 0~18% & 82~100%) 애니메이션 변화
        changed[430:540, 0:180] = 200
        changed[430:540, 790:960] = 200
        # 상단 배너 영역(y: 0~10%) 변화
        changed[0:50, 300:660] = 180

        g1 = PassiveTreeOverlayCanvas._bgr_to_small_gray(base)
        g2 = PassiveTreeOverlayCanvas._bgr_to_small_gray(changed)
        # 중앙 패시브 영역만 비교하므로 채팅·오브·상단 바 변화에도 정지 상태(0.0) 유지!
        self.assertAlmostEqual(compute_frame_diff(g1, g2), 0.0, places=5)

    def test_reset_live_view_realigns_immediately_without_default_fallback(self) -> None:
        from types import SimpleNamespace
        from PySide6 import QtWidgets

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        canvas = PassiveTreeOverlayCanvas(Path(__file__).resolve().parent / "data")
        try:
            canvas.resize(1280, 720)
            canvas.show()
            canvas._last_vision_tf = SimpleNamespace(origin_x=400.0, origin_y=300.0, px_per_tree=0.1)
            called = []
            canvas._trigger_vision_sync = lambda: called.append(True)  # type: ignore[method-assign]

            canvas.reset_live_view()
            self.assertIsNone(canvas._last_vision_tf)
            self.assertTrue(canvas._needs_vision_relock)
            self.assertEqual(len(called), 1)
        finally:
            canvas.close()
            app.processEvents()

    def test_win32_capture_rect_physical_bgr(self) -> None:
        import sys
        from win_utils import capture_rect_physical_bgr

        if sys.platform != "win32":
            self.skipTest("Windows 전용 테스트")
        bgr = capture_rect_physical_bgr(0, 0, 160, 90, max_width=160)
        self.assertIsNotNone(bgr)
        self.assertEqual(bgr.shape, (90, 160, 3))

    def test_detect_camera_motion_4_quadrants_blocks_tooltip_and_noise_but_catches_pan(self) -> None:
        import cv2
        import numpy as np

        shot = Path(
            r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797232734977_0d00e198.jpg"
        )
        if not shot.is_file():
            self.skipTest("실제 POE2 테스트 스크린샷 없음")
        img = cv2.imread(str(shot))
        h, w = img.shape[:2]
        g_base = PassiveTreeOverlayCanvas._bgr_to_small_gray(img)

        # 1) 노드 설명 툴팁 팝업(화면 면적 ~15% 크기)이 1~2개 사분면에 떠도 카메라 이동 아님(False)!
        with_tooltip = img.copy()
        with_tooltip[int(h * 0.16) : int(h * 0.44), int(w * 0.56) : int(w * 0.84)] = (235, 225, 210)
        g_tooltip = PassiveTreeOverlayCanvas._bgr_to_small_gray(with_tooltip)
        self.assertFalse(detect_camera_motion(g_base, g_tooltip, quad_threshold=3.0, min_changed_quads=3))

        # 2) 배경 안개·노드 반짝임 수준의 미세 노이즈(±4)에도 카메라 이동 아님(False)!
        rng = np.random.default_rng(42)
        noisy = np.clip(img.astype(np.int16) + rng.integers(-4, 5, size=img.shape), 0, 255).astype(np.uint8)
        g_noisy = PassiveTreeOverlayCanvas._bgr_to_small_gray(noisy)
        self.assertFalse(detect_camera_motion(g_base, g_noisy, quad_threshold=3.0, min_changed_quads=3))

        # 3) 실제 20px 전체 화면 이동 시에는 3개 이상 사분면 동시 변화 -> 카메라 이동 감지(True)!
        shifted = np.roll(img, 20, axis=1)
        g_shifted = PassiveTreeOverlayCanvas._bgr_to_small_gray(shifted)
        self.assertTrue(detect_camera_motion(g_base, g_shifted, quad_threshold=3.0, min_changed_quads=3))

    def test_input_gated_motion_zero_flicker_on_max_zoom_fog_and_tooltip_popup(self) -> None:
        from types import SimpleNamespace
        import numpy as np
        from PySide6 import QtWidgets

        # 순수 게이트 로직 확인
        self.assertFalse(should_check_frame_diff(is_locked=True, is_moving=False, seconds_since_input=1.0))
        self.assertTrue(should_check_frame_diff(is_locked=True, is_moving=False, seconds_since_input=0.2))
        self.assertTrue(should_check_frame_diff(is_locked=False, is_moving=False, seconds_since_input=5.0))

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        canvas = PassiveTreeOverlayCanvas(Path(__file__).resolve().parent / "data")
        try:
            canvas.resize(1280, 720)
            canvas.show()
            thumb_locked = np.full((59, 104), 25, dtype=np.uint8)
            tf_locked = SimpleNamespace(
                origin_x=450.0,
                origin_y=270.0,
                px_per_tree=0.18,
                method="constellation",
                mean_error_px=1.4,
            )
            canvas._is_moving = False
            canvas._on_vision_ready(canvas._vision_gen, tf_locked, 768.0, 461.0, thumb_locked)
            pan_x0, pan_y0 = canvas._live_pan_x, canvas._live_pan_y

            # 1) 이동 입력 없이 4사분면 전체에 큰 안개/오라 밝기 변화 + 거대한 노드 설명 팝업이 떠도 잠금 100% 유지(깜빡임 0, 좌표 0px 변화)!
            giant_fog_and_tooltip = np.full((59, 104), 195, dtype=np.uint8)
            moved = canvas._evaluate_motion_tick(now=100.0, input_moving=False, curr_gray=giant_fog_and_tooltip)
            self.assertFalse(moved)
            self.assertFalse(canvas._is_moving)
            self.assertIsNotNone(canvas._last_vision_tf)
            self.assertEqual(canvas._live_pan_x, pan_x0)
            self.assertEqual(canvas._live_pan_y, pan_y0)

            # 2) 실제 드래그/휠/가장자리/방향키 입력이 들어오면 무숨김 실시간 추적 상태로 전환 + 정지 후 재스냅 예약
            moved2 = canvas._evaluate_motion_tick(now=101.0, input_moving=True, curr_gray=None)
            self.assertTrue(moved2)
            self.assertTrue(canvas._is_moving)
            self.assertIsNotNone(canvas._last_vision_tf)
            self.assertTrue(canvas._needs_vision_relock)
        finally:
            canvas.close()
            app.processEvents()

    def test_phase_correlate_shift_accuracy_and_speed(self) -> None:
        import time
        import cv2
        import numpy as np

        shot = Path(
            r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797232734977_0d00e198.jpg"
        )
        if not shot.is_file():
            self.skipTest("실제 POE2 테스트 스크린샷 없음")
        img = cv2.imread(str(shot))
        h, w = img.shape[:2]
        shifted = np.roll(np.roll(img, 24, axis=1), -15, axis=0)
        g1 = PassiveTreeOverlayCanvas._bgr_to_pc_gray(img)
        g2 = PassiveTreeOverlayCanvas._bgr_to_pc_gray(shifted)

        # 워밍업 1회 후 실측
        estimate_frame_shift_px(g1, g2, scale_x=w / 320.0, scale_y=h / 180.0)
        t0 = time.perf_counter()
        dx, dy, resp = estimate_frame_shift_px(g1, g2, scale_x=w / 320.0, scale_y=h / 180.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertLess(elapsed_ms, 10.0)
        self.assertGreater(resp, 0.5)
        self.assertAlmostEqual(dx, 24.0, delta=2.0)
        self.assertAlmostEqual(dy, -15.0, delta=2.0)

    def test_fake_central_circle_rejected_and_zoomed_in_constellation_locks(self) -> None:
        import cv2
        import numpy as np
        from passive_vision import PassiveVisionTracker, is_valid_central_circle_match

        # 1) 가짜 중앙 원(inliers <= 1 또는 hit_ratio < 0.40)은 절대 거부
        self.assertFalse(is_valid_central_circle_match(inliers=0, hit_ratio=0.0, is_clipped=False))
        self.assertFalse(is_valid_central_circle_match(inliers=1, hit_ratio=0.65, is_clipped=False))
        self.assertFalse(is_valid_central_circle_match(inliers=5, hit_ratio=0.60, is_clipped=True))
        self.assertTrue(is_valid_central_circle_match(inliers=6, hit_ratio=0.55, is_clipped=True))
        self.assertTrue(is_valid_central_circle_match(inliers=4, hit_ratio=0.45, is_clipped=False))

        tracker = PassiveVisionTracker(Path(__file__).resolve().parent / "data")
        # 2) 주변 노드 없는 가짜 잘린 원 이미지는 반드시 None 반환
        fake = np.full((540, 960, 3), 10, dtype=np.uint8)
        cv2.circle(fake, (120, 180), 140, (120, 140, 90), -1)
        self.assertIsNone(tracker.estimate_transform(fake))

        # 3) 실제 확대 + 잘린 중앙 원 스샷(shot2_zoomed_in)에서 constellation이 정확히 잠금
        shot2 = Path(
            r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797231577874_ccd9d629.jpg"
        )
        if shot2.is_file():
            tf = tracker.estimate_transform(cv2.imread(str(shot2)))
            self.assertIsNotNone(tf)
            self.assertEqual(tf.method, "constellation")
            self.assertGreaterEqual(tf.inliers, 8)
            self.assertGreaterEqual(tf.hit_ratio, 0.50)

    def test_compute_velocity_lead_direction_clamp_and_zero_reset(self) -> None:
        # 1) 이동 중에는 진행 방향으로 0.65프레임 선행
        vx, vy, lx, ly = compute_velocity_lead(10.0, -6.0, dx=20.0, dy=-10.0, is_moving=True, alpha=0.5, lead_factor=0.65, max_lead_px=24.0)
        self.assertAlmostEqual(vx, 15.0, places=4)
        self.assertAlmostEqual(vy, -8.0, places=4)
        self.assertAlmostEqual(lx, 15.0 * 0.65, places=4)
        self.assertAlmostEqual(ly, -8.0 * 0.65, places=4)

        # 2) 빠른 이동 시 최대 ±24px로 안전 클램핑
        _, _, lx_cap, ly_cap = compute_velocity_lead(80.0, -90.0, dx=100.0, dy=-100.0, is_moving=True, alpha=0.6, lead_factor=0.65, max_lead_px=24.0)
        self.assertAlmostEqual(lx_cap, 24.0, places=4)
        self.assertAlmostEqual(ly_cap, -24.0, places=4)

        # 3) 정지(is_moving=False 또는 dx=dy=0) 시 즉시 (0, 0, 0, 0) 리셋 -> 오버슈트 0px!
        self.assertEqual(compute_velocity_lead(vx, vy, dx=10.0, dy=-5.0, is_moving=False), (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(compute_velocity_lead(vx, vy, dx=0.0, dy=0.0, is_moving=True), (0.0, 0.0, 0.0, 0.0))

    def test_client_rect_edge_scroll_with_titlebar_and_borders(self) -> None:
        # WindowRect=(1000, 1000, 3582, 2550), 상단 타이틀바 45px · 좌우하단 테두리 11px
        # -> 실제 게임 클라이언트 물리 영역 ClientRect=(1011, 1045, 3571, 2539)
        client_rect = (1011, 1045, 3571, 2539)
        mid_x = (1011 + 3571) // 2
        mid_y = (1045 + 2539) // 2

        # 클라이언트 상/하/좌/우 끝에서 안쪽 20px 위치 -> 4방향 모두 100% 감지!
        dx_top, dy_top = compute_edge_scroll_delta(mid_x, 1045 + 20, client_rect, dt_sec=0.016, margin_px=48)
        self.assertGreater(dy_top, 0.0)
        self.assertEqual(dx_top, 0.0)

        dx_bot, dy_bot = compute_edge_scroll_delta(mid_x, 2539 - 20, client_rect, dt_sec=0.016, margin_px=48)
        self.assertLess(dy_bot, 0.0)
        self.assertEqual(dx_bot, 0.0)

        dx_left, dy_left = compute_edge_scroll_delta(1011 + 20, mid_y, client_rect, dt_sec=0.016, margin_px=48)
        self.assertGreater(dx_left, 0.0)
        self.assertEqual(dy_left, 0.0)

        dx_right, dy_right = compute_edge_scroll_delta(3571 - 20, mid_y, client_rect, dt_sec=0.016, margin_px=48)
        self.assertLess(dx_right, 0.0)
        self.assertEqual(dy_right, 0.0)

        # 중앙은 (0, 0)
        self.assertEqual(compute_edge_scroll_delta(mid_x, mid_y, client_rect, dt_sec=0.016, margin_px=48), (0.0, 0.0))

    def test_precision_anchor_drag_zero_drift_no_lead_and_closed_loop_correction(self) -> None:
        # 1) 150% DPI 환경(물리 2582x1550 -> 논리 1721x1033)에서 1px씩 100회 드래그해도 누적 오차 0.00px!
        phys_w, phys_h = 2582.0, 1550.0
        canvas_w, canvas_h = 1721.0, 1033.0
        anchor_x, anchor_y = 120.0, -45.0
        origin_mx, origin_my = 500.0, 400.0
        px, py = anchor_x, anchor_y
        for step in range(1, 101):
            px, py = compute_anchor_drag_pan(
                anchor_x, anchor_y, origin_mx, origin_my,
                origin_mx + step, origin_my - step,
                phys_w, phys_h, canvas_w, canvas_h,
            )
        expected_x = anchor_x + 100.0 * (canvas_w / phys_w)
        expected_y = anchor_y - 100.0 * (canvas_h / phys_h)
        self.assertAlmostEqual(px, expected_x, places=9)
        self.assertAlmostEqual(py, expected_y, places=9)

        # 2) Closed-Loop 보정: 마우스는 +30px 끌었지만 맵 끝에 걸려 실제 화면 변위가 +10px뿐일 때 즉시 +10px로 교정!
        n_ax, n_ay, n_px, n_py, corrected = apply_drag_closed_loop_correction(
            anchor_pan_x=100.0,
            anchor_pan_y=50.0,
            curr_pan_x=130.0,
            curr_pan_y=50.0,
            pred_dx=30.0,
            pred_dy=0.0,
            actual_dx=10.0,
            actual_dy=0.0,
            response=0.85,
            min_response=0.25,
        )
        self.assertTrue(corrected)
        self.assertAlmostEqual(n_px, 110.0, places=5)
        self.assertAlmostEqual(n_ax, 80.0, places=5)

        # 저신뢰 응답(< 0.25)은 노이즈로 보고 보정하지 않음
        _, _, n_px2, _, corrected2 = apply_drag_closed_loop_correction(
            100.0, 50.0, 130.0, 50.0, 30.0, 0.0, 10.0, 0.0, response=0.12, min_response=0.25
        )
        self.assertFalse(corrected2)
        self.assertAlmostEqual(n_px2, 130.0, places=5)

        # 3) 드래그 중 Velocity Lead는 항상 (0.0, 0.0) 고정 확인
        from PySide6 import QtWidgets

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        canvas = PassiveTreeOverlayCanvas(Path(__file__).resolve().parent / "data")
        try:
            canvas._vel_x, canvas._vel_y, canvas._lead_x, canvas._lead_y = 12.0, -8.0, 7.8, -5.2
            canvas._reset_velocity_lead()
            self.assertEqual((canvas._lead_x, canvas._lead_y), (0.0, 0.0))
        finally:
            canvas.close()
            app.processEvents()

    def test_real_kakao_poe2_scene_and_level_log_parsing(self) -> None:
        # 실제 KakaoClient.txt 포맷 검증
        ev_null = self.parser.parse_line(
            "2026/12/14 20:33:38 532340375 775ae813 [INFO Client 165716] [SCENE] Set Source [(null)]"
        )
        self.assertIsNone(ev_null)

        ev_zone = self.parser.parse_line(
            "2026/12/14 20:33:38 532340375 775ae813 [INFO Client 165716] [SCENE] Set Source [진흙 토굴]"
        )
        self.assertIsNotNone(ev_zone)
        self.assertEqual(ev_zone.kind, "zone")
        self.assertEqual(ev_zone.value, "진흙 토굴")

        ev_load = self.parser.parse_line(
            "2026/12/14 20:33:40 532343000 4cba6a97 [INFO Client 165716] [LOADING SCREEN] (미등록 비밀 구역) Duration = 2.73485 seconds"
        )
        self.assertIsNotNone(ev_load)
        self.assertEqual(ev_load.kind, "zone")
        self.assertEqual(ev_load.value, "미등록 비밀 구역")

        ev_lv = self.parser.parse_line(
            "2026/12/14 20:43:45 532947515 3ef23181 [INFO Client 165716] : ConquerorsRangerIceShot(레인저) 님이 4레벨이 되었습니다."
        )
        self.assertIsNotNone(ev_lv)
        self.assertEqual(ev_lv.kind, "level")
        self.assertEqual(ev_lv.value, 4)

    def test_ingame_banners_use_no_activate_flag(self) -> None:
        from PySide6 import QtCore, QtWidgets
        from equipped_compare import TutorialGuideBanner, UpgradeToastBanner
        from passive_canvas import PassiveQuickSearchBar

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        widgets = [TutorialGuideBanner(), UpgradeToastBanner(), PassiveQuickSearchBar()]
        try:
            for w in widgets:
                if isinstance(w, UpgradeToastBanner):
                    # UpgradeToastBanner는 닫기/등록/거래소 버튼 클릭이 먹히지 않도록 WindowDoesNotAcceptFocus 제거 + WA_ShowWithoutActivating/MA_NOACTIVATE 유지
                    self.assertFalse(bool(w.windowFlags() & QtCore.Qt.WindowType.WindowDoesNotAcceptFocus))
                else:
                    self.assertTrue(bool(w.windowFlags() & QtCore.Qt.WindowType.WindowDoesNotAcceptFocus))
                self.assertTrue(w.testAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating))
        finally:
            for w in widgets:
                w.close()
            app.processEvents()

    def test_quest_completion_log_updates_banner_and_marks_zone_completed(self) -> None:
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from overlay_ui import Poe2OverlayWindow

        ev_boss = self.parser.parse_line(
            "2026/12/14 21:30:20 535740000 3ef23181 [INFO Client 165716] : 썩은 무리의 베이라를 처치했습니다."
        )
        self.assertIsNotNone(ev_boss)
        self.assertEqual(ev_boss.kind, "quest")

        ev_quest = self.parser.parse_line(
            "2026/12/14 21:31:00 535780000 3ef23181 [INFO Client 165716] : 패시브 스킬 포인트 2점을 획득했습니다."
        )
        self.assertIsNotNone(ev_quest)
        self.assertEqual(ev_quest.kind, "quest")

        # 유저 채팅은 퀘스트 완료 이벤트로 오탐되지 않아야 함
        ev_chat = self.parser.parse_line(
            "2026/12/14 21:31:05 535785000 3ef23181 [INFO Client 165716] #유저닉: 베이라 처치했습니다"
        )
        self.assertIsNone(ev_chat)

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        w = Poe2OverlayWindow(data_store=self.store)
        try:
            self.assertFalse(w.show_zone_tutorial)
            w.show_zone_tutorial = True
            zones = self.store.get_zones()
            clearfell = next(z for z in zones if z.get("name_ko") == "클리어펠")
            w._apply_zone_info("클리어펠", clearfell)
            w._on_quest_progress("썩은 무리의 베이라를 처치했습니다.")

            self.assertIn("클리어펠", w.user_state.get("completed_zones", []))
            self.assertIn("퀘스트·보스 완료", w.tutorial_banner.lbl_title.text())
            self.assertIn("다음 이동", w.tutorial_banner.lbl_body.text())

            # 이미 완료한 구역에 재진입 시 옛날 보스 처치 안내 대신 완료 표시가 나와야 함
            w._show_zone_tutorial_banner("클리어펠", clearfell)
            self.assertIn("이미 완료한 구역", w.tutorial_banner.lbl_body.text())
        finally:
            w.close()
            app.processEvents()

    def test_main_single_instance_mutex_blocks_duplicate_launch(self) -> None:
        """단일 인스턴스 뮤텍스가 중복 실행을 차단하고 기존 창을 전면 활성화한 뒤 즉시 종료해야 함."""
        import uuid
        from unittest.mock import patch
        import main as app_main

        mutex_name = f"Local\\Poe2GuideOverlayTestMutex_{uuid.uuid4().hex}"
        h1, already1 = app_main.acquire_single_instance_mutex(mutex_name)
        try:
            self.assertFalse(already1)
            self.assertIsNotNone(h1)

            h2, already2 = app_main.acquire_single_instance_mutex(mutex_name)
            self.assertTrue(already2)
            self.assertIsNone(h2)
        finally:
            app_main.release_single_instance_mutex(h1)

        # 이미 실행 중이면 QApplication/Poe2OverlayWindow 생성 없이 기존 창 포커스 후 return 0
        with (
            patch.object(app_main, "acquire_single_instance_mutex", return_value=(None, True)),
            patch.object(app_main, "focus_existing_controller_window", return_value=True) as mock_focus,
            patch.object(app_main.QtWidgets, "QApplication") as mock_qapp,
            patch.object(app_main, "Poe2OverlayWindow") as mock_win,
        ):
            rc = app_main.main()
            self.assertEqual(rc, 0)
            mock_focus.assert_called_once()
            mock_qapp.assert_not_called()
            mock_win.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
