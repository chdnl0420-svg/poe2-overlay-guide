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


if __name__ == "__main__":
    unittest.main(verbosity=2)
