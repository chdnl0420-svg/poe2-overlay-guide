"""패시브 스킬트리 이미 배운 노드 자동 감지 & 미학습 노드 찍는 순서 숫자 배지 TDD 테스트."""

from __future__ import annotations

import os
import unittest

import cv2
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from passive_canvas import (
    compute_unallocated_node_order,
    detect_allocated_node_ids_from_bgr,
)


class TestPassiveNodeNumbering(unittest.TestCase):
    def test_detect_allocated_node_ids_from_bgr_detects_gold_ring_only(self) -> None:
        """금색/주황색 테두리 링 노드와 origin 노드만 이미 배운 노드로 감지하고 어두운 미학습 노드는 제외해야 함."""
        bgr = np.full((600, 800, 3), (22, 18, 16), dtype=np.uint8)
        px_per_tree = 0.25  # small r = 12.5px, notable r = 18.5px

        # 1) 이미 배운 소노드: 밝은 금색/주황색 링 (BGR: 40, 155, 225 -> R=225, G=155, R-B=185)
        cv2.circle(bgr, (200, 200), 14, (40, 155, 225), 4)
        # 2) 미학습 소노드: 어두운 회색/청회색 링 (BGR: 75, 70, 68)
        cv2.circle(bgr, (350, 200), 14, (75, 70, 68), 4)
        # 3) 이미 배운 노터블 노드: 금색 링
        cv2.circle(bgr, (500, 200), 20, (35, 145, 215), 5)
        # 4) 미학습 노터블 노드: 어두운 링
        cv2.circle(bgr, (650, 200), 20, (65, 62, 60), 5)

        nodes_dict = {
            "origin_0": {"kind": "origin", "rx": 0.0, "ry": 0.0},
            "small_alloc": {"kind": "small", "rx": 100.0, "ry": 0.0},
            "small_unalloc": {"kind": "small", "rx": 200.0, "ry": 0.0},
            "notable_alloc": {"kind": "notable", "rx": 300.0, "ry": 0.0},
            "notable_unalloc": {"kind": "notable", "rx": 400.0, "ry": 0.0},
        }
        screen_pts = {
            "origin_0": (100.0, 200.0),
            "small_alloc": (200.0, 200.0),
            "small_unalloc": (350.0, 200.0),
            "notable_alloc": (500.0, 200.0),
            "notable_unalloc": (650.0, 200.0),
        }

        detected = detect_allocated_node_ids_from_bgr(bgr, screen_pts, nodes_dict, px_per_tree)
        self.assertIn("origin_0", detected, "origin 노드는 항상 기점(배운 노드)으로 취급해야 함")
        self.assertIn("small_alloc", detected, "금색 링 소노드가 감지되어야 함")
        self.assertIn("notable_alloc", detected, "금색 링 노터블이 감지되어야 함")
        self.assertNotIn("small_unalloc", detected, "어두운 미학습 소노드가 오탐됨")
        self.assertNotIn("notable_unalloc", detected, "어두운 미학습 노터블이 오탐됨")

    def test_compute_unallocated_node_order_excludes_allocated_and_numbers_by_bfs_hops(self) -> None:
        """이미 배운 노드는 번호에서 제외하고, 인접한 미학습 노드부터 BFS 홉 순으로 1, 2, 3을 부여해야 함."""
        nodes_dict = {
            "start": {"kind": "origin", "rx": 0.0, "ry": 0.0},
            "n1": {"kind": "small", "rx": 100.0, "ry": 0.0},
            "n2": {"kind": "small", "rx": 200.0, "ry": 0.0},
            "n3": {"kind": "notable", "rx": 300.0, "ry": 0.0},
            "n4": {"kind": "small", "rx": 400.0, "ry": 0.0},
            "n_rem": {"kind": "small", "rx": 150.0, "ry": 100.0},
        }
        edges = [
            ["start", "n1"],
            ["n1", "n2"],
            ["n2", "n3"],
            ["n3", "n4"],
            ["n1", "n_rem"],
        ]
        target_ids = {"start", "n1", "n2", "n3", "n4", "n_rem"}
        # start, n1은 이미 배움 / n_rem은 리스펙 제거 대상
        order = compute_unallocated_node_order(
            target_ids=target_ids,
            allocated_ids={"start", "n1"},
            nodes_dict=nodes_dict,
            edges=edges,
            next_ids={"n3"},
            add_ids=set(),
            remove_ids={"n_rem"},
        )

        self.assertNotIn("start", order, "origin은 번호에서 제외되어야 함")
        self.assertNotIn("n1", order, "이미 배운 노드(n1)는 번호에서 제외되어야 함")
        self.assertNotIn("n_rem", order, "제거 대상 노드(n_rem)는 번호에서 제외되어야 함")
        self.assertEqual(order.get("n2"), 1, "이미 배운 n1과 바로 맞닿은 n2가 1번이어야 함")
        self.assertEqual(order.get("n3"), 2, "n2 다음 연결된 n3가 2번이어야 함")
        self.assertEqual(order.get("n4"), 3, "n3 다음 연결된 n4가 3번이어야 함")

    def test_detect_allocated_node_ids_via_glowing_gold_edges_and_soft_inner(self) -> None:
        """링이 얇거나 어두워도 금색 발광 연결선(edge)이 있는 이미 배운 노드는 100% 감지하고 미학습 노드는 제외해야 함."""
        bgr = np.full((600, 800, 3), (20, 18, 16), dtype=np.uint8)
        px_per_tree = 0.25

        # origin_0(100,200) -> n1(220,200) -> n2(340,200) : 밝은 금색/크림색 발광 연결선 (BGR: 70, 165, 220)
        cv2.line(bgr, (100, 200), (220, 200), (70, 165, 220), 4)
        cv2.line(bgr, (220, 200), (340, 200), (70, 165, 220), 4)
        # n2(340,200) -> n3(460,200) : 어두운 미학습 연결선 (BGR: 60, 58, 55)
        cv2.line(bgr, (340, 200), (460, 200), (60, 58, 55), 3)

        # 노드 링은 모두 어둡게 그려 기존 링 단독 검출(gold_old)로는 안 잡히게 설정
        for cx in (220, 340, 460):
            cv2.circle(bgr, (cx, 200), 14, (62, 60, 58), 3)

        nodes_dict = {
            "origin_0": {"kind": "origin", "rx": 0.0, "ry": 0.0},
            "n1": {"kind": "small", "rx": 480.0, "ry": 0.0},
            "n2": {"kind": "small", "rx": 960.0, "ry": 0.0},
            "n3": {"kind": "small", "rx": 1440.0, "ry": 0.0},
        }
        screen_pts = {
            "origin_0": (100.0, 200.0),
            "n1": (220.0, 200.0),
            "n2": (340.0, 200.0),
            "n3": (460.0, 200.0),
        }
        edges = [["origin_0", "n1"], ["n1", "n2"], ["n2", "n3"]]

        detected = detect_allocated_node_ids_from_bgr(bgr, screen_pts, nodes_dict, px_per_tree, edges=edges)
        self.assertIn("origin_0", detected)
        self.assertIn("n1", detected, "금색 발광 연결선으로 이어진 n1이 감지되어야 함")
        self.assertIn("n2", detected, "금색 발광 연결선으로 이어진 n2가 감지되어야 함")
        self.assertNotIn("n3", detected, "어두운 연결선만 있는 미학습 n3가 오탐됨")

    def test_compute_unallocated_node_order_follows_build_subgraph_not_non_build_shortcuts(self) -> None:
        """빌드 경로 서브그래프(target_ids | allocated_ids)를 따라 1->2->3->4 순서를 매기고 비빌드 지름길 점프를 막아야 함."""
        nodes_dict = {
            "start": {"kind": "origin", "rx": 0.0, "ry": 0.0},
            "n1": {"kind": "small", "rx": 100.0, "ry": 0.0},
            "n2": {"kind": "small", "rx": 200.0, "ry": 0.0},
            "n3": {"kind": "small", "rx": 300.0, "ry": 0.0},
            "n4": {"kind": "notable", "rx": 400.0, "ry": 0.0},
            # 비빌드 지름길 노드: start -> shortcut -> n4 (2홉)지만 빌드 대상이 아님!
            "other_shortcut": {"kind": "small", "rx": 200.0, "ry": -80.0},
        }
        edges = [
            ["start", "n1"],
            ["n1", "n2"],
            ["n2", "n3"],
            ["n3", "n4"],
            ["start", "other_shortcut"],
            ["other_shortcut", "n4"],
        ]
        target_ids = {"start", "n1", "n2", "n3", "n4"}

        order = compute_unallocated_node_order(
            target_ids=target_ids,
            allocated_ids={"start"},
            nodes_dict=nodes_dict,
            edges=edges,
        )
        self.assertEqual(order.get("n1"), 1)
        self.assertEqual(order.get("n2"), 2)
        self.assertEqual(order.get("n3"), 3)
        self.assertEqual(order.get("n4"), 4, "비빌드 지름길(other_shortcut)로 n4가 2번으로 점프하면 안 됨")

        # n1을 배운 뒤에는 n1 제외 + n2=1, n3=2, n4=3으로 자동 갱신
        order2 = compute_unallocated_node_order(
            target_ids=target_ids,
            allocated_ids={"start", "n1"},
            nodes_dict=nodes_dict,
            edges=edges,
        )
        self.assertNotIn("n1", order2)
        self.assertEqual(order2.get("n2"), 1)
        self.assertEqual(order2.get("n3"), 2)
        self.assertEqual(order2.get("n4"), 3)


class TestPassiveCanvasRescanSync(unittest.TestCase):
    def test_rescan_visible_allocations_triggers_vision_sync_on_thumb_change_or_no_tf(self) -> None:
        """_rescan_visible_allocations()가 _last_vision_tf is None이거나 썸네일 diff>9.0일 때 _trigger_vision_sync()를 자동 호출."""
        import os
        from unittest.mock import patch

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from pathlib import Path
        from PySide6 import QtWidgets
        from passive_canvas import PassiveTreeOverlayCanvas
        from win_utils import WindowRectInfo

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        canvas = PassiveTreeOverlayCanvas(Path(__file__).resolve().parent / "data")
        try:
            poe = WindowRectInfo(
                hwnd=12345,
                title="Path of Exile 2",
                class_name="POEWindowClass",
                left=0,
                top=0,
                right=1920,
                bottom=1080,
                width=1920,
                height=1080,
                is_foreground=True,
                is_minimized=False,
            )
            canvas._last_poe_rect = poe
            canvas.calibration_mode = False
            canvas._is_moving = False

            # 1) _last_vision_tf is None -> _trigger_vision_sync() 1회 자동 재시도!
            canvas._last_vision_tf = None
            with (
                patch.object(canvas, "isVisible", return_value=True),
                patch.object(canvas, "_trigger_vision_sync") as mock_sync,
            ):
                canvas._rescan_visible_allocations()
                mock_sync.assert_called_once()

            # 2) _last_vision_tf가 있지만 화면 썸네일 평균 절대차 > 9.0 -> _trigger_vision_sync() 자동 실행!
            class _DummyTf:
                origin_x = 960.0
                origin_y = 540.0
                px_per_tree = 1.0

            canvas._last_vision_tf = _DummyTf()
            dark_bgr = np.full((360, 640, 3), 20, dtype=np.uint8)
            bright_bgr = np.full((360, 640, 3), 90, dtype=np.uint8)
            canvas._locked_thumb = canvas._bgr_to_small_gray(dark_bgr)
            with (
                patch.object(canvas, "isVisible", return_value=True),
                patch.object(canvas, "_capture_poe_bgr", return_value=(bright_bgr, 640, 360)),
                patch.object(canvas, "_trigger_vision_sync") as mock_sync2,
            ):
                canvas._rescan_visible_allocations()
                mock_sync2.assert_called_once()
        finally:
            canvas.close()
            app.processEvents()


if __name__ == "__main__":
    unittest.main(verbosity=2)
