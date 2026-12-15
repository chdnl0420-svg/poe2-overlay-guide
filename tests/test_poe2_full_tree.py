"""v1.0.69 POE2 1.0 전체 패시브 스킬트리(1,500+ 노드 + 실제 게임 스프라이트·프레임·곡선 아크) TDD 테스트."""
from __future__ import annotations

import os
from pathlib import Path
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent


class TestPoe2FullTree(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6 import QtWidgets

        cls._app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_load_full_passive_tree_has_1500_plus_nodes_arcs_and_ranger_mapping(self) -> None:
        """load_full_passive_tree()가 1,500개 이상 메인 트리 노드, 곡선 아크 엣지, 기존 레인저 빌드 노드 1:1 매핑을 제공해야 함."""
        from poe2_full_tree import load_full_passive_tree

        tree = load_full_passive_tree()
        nodes = tree.get("nodes", {})
        edges = tree.get("edges", [])
        sprites = tree.get("sprites", {})

        self.assertGreaterEqual(len(nodes), 1500, f"전체 메인 트리 노드가 1,500개 이상이어야 함: {len(nodes)}")
        self.assertGreaterEqual(len(edges), 1500, f"전체 연결선이 1,500개 이상이어야 함: {len(edges)}")

        arc_edges = [e for e in edges if isinstance(e, dict) and e.get("arc")]
        self.assertGreater(len(arc_edges), 200, "같은 궤도 곡선 아크(arc=True) 엣지가 포함되어야 함")

        # 스프라이트 UV 메타데이터 검증
        self.assertIn("skills", sprites)
        self.assertIn("frame", sprites)
        self.assertGreater(len(sprites["skills"]), 50)
        self.assertGreater(len(sprites["frame"]), 4)

        # 기존 레인저 빌드 주요 노드들이 전체 트리에 1:1 매핑되고 공식 한글명이 병합되어 있어야 함
        for nid, expected_ko in (("50459", "레인저 시작점"), ("30341", "화살 장인"), ("9421", "관통하는 얼음"), ("51707", "강화 반사신경")):
            self.assertIn(nid, nodes, f"레인저 빌드 노드 {nid}가 전체 트리에 누락됨")
            self.assertEqual(nodes[nid].get("name_ko"), expected_ko)

    def test_poe2_tree_webp_sprites_exist_and_load_in_qt(self) -> None:
        """skills.webp, frame.webp, group-background.webp, background-ranger.webp 4종이 존재하고 QPixmap으로 정상 로드되어야 함."""
        from PySide6 import QtGui
        from poe2_full_tree import resolve_tree_asset_path

        for fname in ("skills.webp", "frame.webp", "group-background.webp", "background-ranger.webp"):
            p = resolve_tree_asset_path(fname)
            self.assertTrue(p.is_file(), f"스프라이트 에셋 누락: {p}")
            pm = QtGui.QPixmap(str(p))
            self.assertFalse(pm.isNull(), f"QPixmap 로드 실패: {p}")
            self.assertGreater(pm.width(), 64)
            self.assertGreater(pm.height(), 64)

    def test_in_app_passive_tree_renders_full_tree_sprites_toggle_search_and_view_buttons(self) -> None:
        """InAppPassiveTreeWidget가 전체 트리를 실제 스프라이트로 렌더링하고 클릭 토글·검색·추천 맞춤·전체 보기 버튼을 지원해야 함."""
        from in_app_game_views import InAppPassiveTreeWidget

        saved = []
        w = InAppPassiveTreeWidget(on_allocated_changed=lambda ids: saved.append(set(ids)))
        try:
            w.resize(900, 620)
            self.assertGreaterEqual(len(w.nodes_dict), 1500)
            self.assertTrue(hasattr(w, "btn_fit_all"), "전체 트리 보기 버튼이 있어야 함")

            w.set_build_state(level=20, allocated_ids=set(), stage_summary="2단계 아이스샷 전환")
            # 실제 paintEvent 렌더링 스모크 (크래시 0건 + 비어있지 않은 픽스맵)
            pm = w.canvas.grab()
            self.assertFalse(pm.isNull())
            self.assertEqual(pm.width(), w.canvas.width())

            # 추천 경로 맞춤 vs 전체 트리 보기 줌 차이 확인
            w.fit_to_tree()
            zoom_build = w.canvas.zoom
            w.fit_full_tree()
            zoom_full = w.canvas.zoom
            self.assertLess(zoom_full, zoom_build, "전체 트리 보기 줌이 추천 경로 맞춤보다 더 축소되어야 함")

            # 검색 및 클릭 할당 토글 검증
            w.search_nodes("화살 장인")
            self.assertIn("30341", w.canvas.search_match_ids)
            w.toggle_node_allocated("30341")
            self.assertIn("30341", w.allocated_ids)
            self.assertEqual(len(saved), 1)
        finally:
            w.close()
            self._app.processEvents()

    def test_passive_order_starts_at_50459_and_every_step_is_directly_connected(self) -> None:
        """실제 4,481노드 전체 트리에서 1번은 반드시 50459 인접 노드이고, 모든 k번은 {50459}∪{1..k-1}와 직접 연결되어야 함."""
        from in_app_game_views import InAppPassiveTreeWidget
        from passive_canvas import compute_unallocated_node_order

        w = InAppPassiveTreeWidget()
        try:
            w.set_build_state(level=20, allocated_ids=set(), stage_summary="2단계 아이스샷 전환")
            order_map = dict(w.unallocated_order)
            self.assertGreater(len(order_map), 10)

            # 전체 그래프 인접 리스트 구성
            adj = {}
            for e in w.canvas.edges:
                u, v = str(e["u"]), str(e["v"])
                adj.setdefault(u, set()).add(v)
                adj.setdefault(v, set()).add(u)

            by_rank = sorted(order_map.items(), key=lambda kv: kv[1])
            first_nid, first_rank = by_rank[0]
            self.assertEqual(first_rank, 1)
            self.assertIn(
                first_nid,
                adj.get("50459", set()),
                f"1번 노드({first_nid})가 레인저 시작점 50459와 직접 연결되어 있지 않음!",
            )

            # 모든 k = 1..N이 {50459} ∪ {1..k-1} 중 최소 1개와 직접 연결(1-hop)되어야 함!
            taken = {"50459"}
            for nid, rank in by_rank:
                neighbors = adj.get(nid, set())
                self.assertTrue(
                    bool(neighbors & taken),
                    f"{rank}번 노드({nid})가 이전 노드({len(taken)}개)와 연결되지 않아 게임에서 바로 찍을 수 없음!",
                )
                taken.add(nid)

            # 1번 노드 클릭 할당 -> 기존 2번이 새 1번이 되어야 함!
            second_nid = by_rank[1][0]
            w.toggle_node_allocated(first_nid)
            new_order = dict(w.unallocated_order)
            self.assertNotIn(first_nid, new_order)
            self.assertEqual(new_order.get(second_nid), 1, f"1번 할당 후 기존 2번({second_nid})이 새 1번이 되어야 함: got={new_order.get(second_nid)}")

            # dict 형식 edges 직접 전달도 정상 동작해야 함
            direct_order = compute_unallocated_node_order(
                target_ids=w.canvas.target_ids,
                allocated_ids=set(),
                nodes_dict=w.canvas.nodes_dict,
                edges=w.canvas.edges,
                start_node_id="50459",
            )
            direct_first = min(direct_order.items(), key=lambda kv: kv[1])[0]
            self.assertIn(direct_first, adj.get("50459", set()))
        finally:
            w.close()
            self._app.processEvents()

    def test_full_tree_4481_nodes_korean_localization_and_clean_stats(self) -> None:
        """전체 4,481개 패시브 노드의 95% 이상이 한글화되고, 12611(원소 조종) 설명이 실제 게임 한글이며 마크업이 제거되어야 함."""
        import re
        from poe2_full_tree import load_full_passive_tree

        tree = load_full_passive_tree(force_reload=True)
        nodes = tree["nodes"]
        hangul = re.compile(r"[가-힣]")

        ko_count = sum(1 for n in nodes.values() if hangul.search(str(n.get("name_ko", ""))))
        ratio = ko_count / float(max(1, len(nodes)))
        self.assertGreaterEqual(ratio, 0.95, f"전체 노드 한글화 비율이 95% 미만: {ko_count}/{len(nodes)} ({ratio:.1%})")

        n12611 = nodes["12611"]
        self.assertEqual(n12611["name_ko"], "원소 조종")
        stats_blob = " ".join(n12611.get("stats", []))
        self.assertIn("원소 상태 이상", stats_blob, f"12611 실제 한글 설명 누락: {stats_blob}")
        self.assertNotIn("[ElementalAilments|", stats_blob, "POE2 링크 마크업이 남아 있으면 안 됨")

    def test_gem_and_item_real_game_icons_exist_and_load_in_qt(self) -> None:
        """data/gem_icons 및 data/item_icons에 핵심 실제 게임 아이콘이 존재하고 QPixmap으로 정상 로드되어야 함."""
        from PySide6 import QtGui
        from in_app_game_views import resolve_gem_icon_pixmap, resolve_item_icon_pixmap

        for gname in ("얼음 화살", "얼어붙는 포화", "번개 화살", "피뢰침", "얼음의 전령", "바람의 무희", "빠른 공격 I", "원소 병기 I"):
            pm = resolve_gem_icon_pixmap(gname)
            self.assertIsNotNone(pm, f"젬 아이콘 누락: {gname}")
            self.assertFalse(pm.isNull(), f"젬 아이콘 로드 실패: {gname}")
            self.assertGreater(pm.width(), 16)

        for iname in ("과부우박", "금테", "여우 그림자", "유령의 몸서리", "방랑벽", "검은 심장", "록토니얼의 손길", "전율강철"):
            pm = resolve_item_icon_pixmap(iname)
            self.assertIsNotNone(pm, f"아이템 아이콘 누락: {iname}")
            self.assertFalse(pm.isNull(), f"아이템 아이콘 로드 실패: {iname}")
            self.assertGreater(pm.width(), 16)

    def test_user_state_persists_in_appdata_and_migrates_legacy_file(self) -> None:
        """default_user_state_path()가 %APPDATA%\\Poe2Guide\\user_state.json을 반환하고 기존 BASE_DIR 설정을 자동 마이그레이션해야 함."""
        import json
        import tempfile
        from unittest.mock import patch
        import data_loader

        with tempfile.TemporaryDirectory() as td:
            fake_appdata = Path(td) / "AppData"
            fake_base = Path(td) / "InstallDir"
            fake_base.mkdir(parents=True, exist_ok=True)
            legacy_file = fake_base / "user_state.json"
            legacy_file.write_text(
                json.dumps({"ai_nav_interval_sec": 12, "ai_nav_min_confidence_pct": 25, "ai_nav_provider": "gemini_flash"}),
                encoding="utf-8",
            )

            with patch.dict(os.environ, {"APPDATA": str(fake_appdata)}):
                target_path = data_loader.default_user_state_path()
                self.assertEqual(target_path, fake_appdata / "Poe2Guide" / "user_state.json")

                with (
                    patch.object(data_loader, "BASE_DIR", fake_base),
                    patch.object(data_loader, "STATE_FILE", target_path),
                ):
                    loaded = data_loader.load_user_state()
                    self.assertEqual(loaded.get("ai_nav_interval_sec"), 12)
                    self.assertEqual(loaded.get("ai_nav_min_confidence_pct"), 25)
                    self.assertEqual(loaded.get("ai_nav_provider"), "gemini_flash")
                    self.assertTrue(target_path.is_file(), "레거시 user_state.json이 영구 APPDATA 경로로 자동 마이그레이션되어야 함")

    def test_lv14_plus_excludes_early_lightning_only_nodes_and_marks_allocated_for_respec(self) -> None:
        """Lv.14+ 얼음 화살 구간에서는 초반 번개 전용 노드 7개가 추천에서 제외되고, 이미 찍었으면 리스펙 제거(remove_ids)에 표시되어야 함."""
        from in_app_game_views import InAppPassiveTreeWidget

        early_lightning_ids = {"27875", "42065", "30372", "31345", "55400", "54176", "55463"}
        w = InAppPassiveTreeWidget()
        try:
            # 1) Lv.10 초반 번개 구간 -> 정상 포함
            w.set_build_state(level=10, allocated_ids=set())
            self.assertTrue(
                bool(early_lightning_ids & w.canvas.target_ids),
                "Lv.10 초반 번개 구간에서는 번개 전용 노드가 추천에 포함되어야 함",
            )

            # 2) Lv.16 얼음 화살 구간 -> 7개 번개 전용 노드 전부 제외 + 1-hop 연속 연결 유지
            w.set_build_state(level=16, allocated_ids=set())
            leaked_targets = early_lightning_ids & w.canvas.target_ids
            leaked_order = early_lightning_ids & set(w.unallocated_order.keys())
            self.assertEqual(leaked_targets, set(), f"Lv.16 추천 target_ids에 번개 전용 노드 잔존: {leaked_targets}")
            self.assertEqual(leaked_order, set(), f"Lv.16 추천 순서에 번개 전용 노드 잔존: {leaked_order}")

            # 3) 이미 27875(전기 장군)을 찍은 상태로 Lv.16 진입 시 remove_ids(리스펙 반환 ✕)에 자동 추가
            w.set_build_state(level=16, allocated_ids={"27875", "56651"})
            self.assertIn("27875", w.canvas.remove_ids, "Lv.16에서 이미 찍은 초반 번개 노드는 remove_ids에 표시되어야 함")
            self.assertNotIn("56651", w.canvas.remove_ids)
        finally:
            w.close()
            self._app.processEvents()


if __name__ == "__main__":
    unittest.main(verbosity=2)
