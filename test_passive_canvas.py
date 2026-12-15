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


if __name__ == "__main__":
    unittest.main(verbosity=2)
