from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtWidgets

from data_loader import GuideDataStore
from in_app_game_views import InAppPassiveTreeWidget
from passive_canvas import (
    PassiveTreeOverlayCanvas,
    compute_unallocated_node_order,
    load_passive_tree_layout,
)
from poe2_full_tree import load_full_passive_tree

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PRESET_DIR = DATA_DIR / "presets" / "default_deadeye_iceshot"

EXPECTED_LEVEL_BANDS = [
    ("stage1_act1_2_lightning", 1, 13, 16),
    ("stage2_act3_iceshot_swap", 14, 40, 51),
    ("stage3_act4_6_freeze_complete", 41, 64, 87),
    ("stage4_early_mapping_noncrit", 65, 79, 102),
    ("stage5_endgame_crit_hybrid_swap", 80, 89, 112),
    ("stage6_highend_onebutton", 90, 100, 123),
]

FORBIDDEN_ROUTE_IDS = {
    "55235",
    "6951",
    "23608",
    "24401",
    "63759",
    "4709",
    "21380",
    "55193",
    "34324",
}


def _build_adj(edges: list[dict]) -> dict[str, set[str]]:
    adj: dict[str, set[str]] = {}
    for e in edges:
        u, v = str(e["u"]), str(e["v"])
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)
    return adj


def _is_connected(node_ids: set[str], origin_id: str, adj: dict[str, set[str]]) -> bool:
    if origin_id not in node_ids:
        return False
    visited = {origin_id}
    queue = deque([origin_id])
    while queue:
        cur = queue.popleft()
        for nb in adj.get(cur, ()):
            if nb in node_ids and nb not in visited:
                visited.add(nb)
                queue.append(nb)
    return visited == node_ids


class TestPassiveRouteRecommendations(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        cls.full_tree = load_full_passive_tree(force_reload=True)
        cls.full_nodes = cls.full_tree["nodes"]
        cls.full_adj = _build_adj(cls.full_tree["edges"])
        cls.full_edge_pairs = {
            (min(str(e["u"]), str(e["v"])), max(str(e["u"]), str(e["v"])))
            for e in cls.full_tree["edges"]
        }

    def test_stages_nonoverlapping_levels_preset_sync_and_no_middle_dots(self) -> None:
        prog_text = (DATA_DIR / "passive_progression.json").read_text(encoding="utf-8-sig")
        preset_prog_text = (PRESET_DIR / "passive_progression.json").read_text(encoding="utf-8-sig")
        layout_text = (DATA_DIR / "passive_tree_layout.json").read_text(encoding="utf-8-sig")
        preset_layout_text = (PRESET_DIR / "passive_tree_layout.json").read_text(encoding="utf-8-sig")

        self.assertEqual(json.loads(prog_text), json.loads(preset_prog_text))
        self.assertEqual(json.loads(layout_text), json.loads(preset_layout_text))

        for label, text in (
            ("passive_progression.json", prog_text),
            ("passive_tree_layout.json", layout_text),
        ):
            self.assertNotIn("\u00b7", text, f"{label} contains middle dot")
            self.assertNotIn("\u30fb", text, f"{label} contains katakana middle dot")
        self.assertNotIn("[Jewel|", layout_text)

        prog = json.loads(prog_text)
        stages = prog["stages"]
        self.assertEqual(len(stages), 6)
        for st, (sid, lo, hi, _budget) in zip(stages, EXPECTED_LEVEL_BANDS):
            self.assertEqual(st["id"], sid)
            self.assertEqual(st["level_min"], lo)
            self.assertEqual(st["level_max"], hi)

        store = GuideDataStore(DATA_DIR)
        for lv in range(1, 101):
            matches = [
                st["id"]
                for st in stages
                if int(st["level_min"]) <= lv <= int(st["level_max"])
            ]
            self.assertEqual(len(matches), 1, f"Level {lv} matched {matches}")
            self.assertEqual(store.match_passive_stage(lv)["id"], matches[0])

    def test_no_forced_late_swap_crit_or_single_button_in_progression(self) -> None:
        prog = json.loads((DATA_DIR / "passive_progression.json").read_text(encoding="utf-8-sig"))
        stages = prog["stages"]
        for st in stages[2:]:
            self.assertEqual(st.get("respec_remove", []), [], f"{st['id']} should not force late respec")
            self.assertEqual(st.get("respec_add", []), [], f"{st['id']} should not force late swap")
        blob = json.dumps(stages[2:], ensure_ascii=False)
        for forbidden in (
            "치명타 + 회피/ES 하이브리드 전환",
            "원버튼 전환",
            "1-Button",
            "저격(Snipe) 없이",
            "기만의 가면",
            "영체 수호",
        ):
            self.assertNotIn(forbidden, blob)
        full_blob = json.dumps(stages, ensure_ascii=False)
        self.assertIn("얼음 화살", full_blob)
        self.assertIn("저격", full_blob)
        self.assertIn("회오리 사격", full_blob)

    def test_real_full_tree_nodes_cumulative_connected_route_and_legal_budgets(self) -> None:
        layout = json.loads((DATA_DIR / "passive_tree_layout.json").read_text(encoding="utf-8-sig"))
        self.assertEqual(layout.get("origin_node_id"), "50459")
        self.assertAlmostEqual(float(layout.get("default_scale", 0.0)), 0.27)

        layout_nodes = {str(n["id"]): n for n in layout["nodes"]}
        for nid in layout_nodes:
            self.assertIn(nid, self.full_nodes, f"Made-up or missing node ID: {nid}")
        for u, v in layout["edges"]:
            pair = (min(str(u), str(v)), max(str(u), str(v)))
            self.assertIn(pair, self.full_edge_pairs, f"Nonexistent edge: {u}-{v}")

        overlays = layout["stage_overlays"]
        prev_set: set[str] | None = None
        prev_pts = 0
        stage_sets: dict[str, set[str]] = {}
        for idx, (sid, _lo, _hi, max_budget) in enumerate(EXPECTED_LEVEL_BANDS):
            cfg = overlays[sid]
            active = {str(x) for x in cfg["active_path"]}
            next_ids = {str(x) for x in cfg["next_nodes"]}
            rem_ids = {str(x) for x in cfg["respec_remove"]}
            add_ids = {str(x) for x in cfg["respec_add"]}

            self.assertTrue(active <= set(self.full_nodes))
            self.assertTrue(next_ids <= active)
            self.assertTrue(rem_ids <= set(self.full_nodes))
            self.assertTrue(add_ids <= active)
            self.assertTrue(active.isdisjoint(FORBIDDEN_ROUTE_IDS), f"{sid} has forbidden nodes: {active & FORBIDDEN_ROUTE_IDS}")
            self.assertTrue(_is_connected(active, "50459", self.full_adj), f"{sid} is not connected from 50459")

            pts = len(active - {"50459"})
            self.assertGreater(pts, prev_pts, f"{sid} did not increase node count ({pts} <= {prev_pts})")
            self.assertLessEqual(pts, max_budget, f"{sid} exceeds legal budget ({pts} > {max_budget})")

            if idx >= 2 and prev_set is not None:
                self.assertTrue(prev_set < active, f"{sid} is not strictly cumulative over previous stage")
                self.assertEqual(rem_ids, set(), f"{sid} must not force late respec_remove")
            if idx == 1 and prev_set is not None:
                self.assertTrue(rem_ids, "Stage 2 should refund Act 1 lightning nodes")
                self.assertTrue(rem_ids <= prev_set)
                self.assertTrue(rem_ids.isdisjoint(active))

            prev_set = active
            prev_pts = pts
            stage_sets[sid] = active

        final_set = stage_sets["stage6_highend_onebutton"]
        for expected_core in ("28992", "42781", "9421", "38329", "336", "30132", "35987", "16142", "51707", "60764", "33542", "59720", "47560", "7651", "26107", "22811"):
            self.assertIn(expected_core, final_set)

    def test_overlay_canvas_exact_stage_highlights_user_checks_and_offscreen_render(self) -> None:
        store = GuideDataStore(DATA_DIR)
        stages = store.get_passive_stages()
        layout = json.loads((DATA_DIR / "passive_tree_layout.json").read_text(encoding="utf-8-sig"))
        loaded = load_passive_tree_layout(DATA_DIR)
        self.assertEqual(loaded.get("origin_node_id"), "50459")
        self.assertEqual(loaded["nodes"]["28992"].get("stage_id"), "stage1_act1_2_lightning")

        canvas = PassiveTreeOverlayCanvas(DATA_DIR)
        try:
            canvas.resize(1280, 720)
            canvas.calibration_mode = False
            canvas._last_vision_tf = object()
            canvas.scale = 0.09
            canvas._live_zoom_mul = 1.0
            canvas._live_pan_x = -80.0
            canvas._live_pan_y = 20.0
            prev_union = 0
            rendered_bytes: dict[str, bytes] = {}
            highlight_pixels: dict[str, int] = {}
            for st in stages:
                sid = st["id"]
                cfg = layout["stage_overlays"][sid]
                canvas.set_stage_highlights(st, set())
                expected_active = {str(x) for x in cfg["active_path"]}
                expected_next = {str(x) for x in cfg["next_nodes"]}
                expected_rem = {str(x) for x in cfg["respec_remove"]}
                expected_add = {str(x) for x in cfg["respec_add"]}

                self.assertEqual(canvas.taken_ids, expected_active)
                self.assertEqual(canvas.next_ids, expected_next)
                self.assertEqual(canvas.remove_ids, expected_rem)
                self.assertEqual(canvas.add_ids, expected_add)

                union_count = len(canvas.taken_ids | canvas.next_ids | canvas.add_ids)
                self.assertGreater(union_count, prev_union)
                prev_union = union_count

                img = canvas.grab().toImage().convertToFormat(canvas.grab().toImage().Format.Format_RGBA8888)
                self.assertFalse(img.isNull())
                self.assertEqual((img.width(), img.height()), (1280, 720))
                raw = bytes(img.constBits())
                rendered_bytes[sid] = raw
                non_empty_px = sum(1 for i in range(3, len(raw), 4) if raw[i] > 20)
                self.assertGreater(non_empty_px, 200, f"No rendered highlight pixels for {sid}")
                highlight_pixels[sid] = non_empty_px

            self.assertNotEqual(
                rendered_bytes["stage1_act1_2_lightning"],
                rendered_bytes["stage2_act3_iceshot_swap"],
            )
            self.assertGreater(
                highlight_pixels["stage6_highend_onebutton"],
                highlight_pixels["stage1_act1_2_lightning"],
            )

            canvas.set_stage_highlights(stages[0], {"숙련된 본능"})
            self.assertNotIn("28992", canvas.next_ids)
            self.assertIn("28992", canvas.taken_ids)
        finally:
            canvas.close()
            self._app.processEvents()

    def test_in_app_passive_tree_matches_all_stages_after_layout_reload_and_renders(self) -> None:
        store = GuideDataStore(DATA_DIR)
        stages = store.get_passive_stages()
        layout = json.loads((DATA_DIR / "passive_tree_layout.json").read_text(encoding="utf-8-sig"))

        widget = InAppPassiveTreeWidget(store=store)
        try:
            widget.resize(900, 620)
            widget.reload_from_layout(layout, level=1)
            prev_count = 0
            stage_pix_bytes: dict[str, bytes] = {}
            for st in stages:
                sid = st["id"]
                expected_active = {str(x) for x in layout["stage_overlays"][sid]["active_path"]}
                widget.set_build_state(level=st["level_min"], allocated_ids=set())
                self.assertEqual(widget.canvas.target_ids, expected_active, f"Mismatch on {sid}")
                self.assertGreater(len(widget.canvas.target_ids), prev_count)
                prev_count = len(widget.canvas.target_ids)

                order = dict(widget.unallocated_order)
                self.assertEqual(len(order), len(expected_active - {"50459"}))
                taken = {"50459"}
                for nid, _rank in sorted(order.items(), key=lambda kv: kv[1]):
                    self.assertTrue(bool(self.full_adj.get(nid, set()) & taken), f"Unconnected step {nid} in {sid}")
                    taken.add(nid)

                widget.fit_to_tree()
                img = widget.canvas.grab().toImage()
                self.assertFalse(img.isNull())
                stage_pix_bytes[sid] = bytes(img.constBits())

            self.assertNotEqual(
                stage_pix_bytes["stage1_act1_2_lightning"],
                stage_pix_bytes["stage6_highend_onebutton"],
            )

            widget.set_build_state(level=20, allocated_ids={"56651", "35234"})
            self.assertEqual(widget.allocated_ids, {"56651", "35234"})
            self.assertNotIn("56651", widget.unallocated_order)
        finally:
            widget.close()
            self._app.processEvents()

    def test_custom_build_origin_and_stage_routes_remain_intact(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_data = Path(td)
            shutil.copy2(DATA_DIR / "all_passive_coords.json", tmp_data / "all_passive_coords.json")
            custom_origin = "44683"
            nbs = sorted(self.full_adj[custom_origin])
            step1 = nbs[0]
            step2 = next(nb for nb in sorted(self.full_adj[step1]) if nb != custom_origin)
            custom_layout = {
                "origin_label_ko": "몽크 시작점",
                "origin_node_id": custom_origin,
                "source": "custom:url",
                "default_scale": 0.27,
                "nodes": [
                    {"id": custom_origin, "name_ko": "몽크 시작점", "name_en": "SIX", "x": 0.0, "y": 0.0, "kind": "start", "stage_id": "custom_s1"},
                    {"id": step1, "name_ko": "커스텀 노드 1", "name_en": "Custom 1", "x": 100.0, "y": 0.0, "kind": "small", "stage_id": "custom_s1"},
                    {"id": step2, "name_ko": "커스텀 노드 2", "name_en": "Custom 2", "x": 200.0, "y": 0.0, "kind": "notable", "stage_id": "custom_s1"},
                ],
                "edges": [[custom_origin, step1], [step1, step2]],
                "stage_overlays": {
                    "custom_s1": {
                        "title": "커스텀 1단계",
                        "active_path": [custom_origin, step1, step2],
                        "next_nodes": [step2],
                        "respec_remove": [],
                        "respec_add": [],
                    }
                },
            }
            (tmp_data / "passive_tree_layout.json").write_text(
                json.dumps(custom_layout, ensure_ascii=False), encoding="utf-8"
            )
            loaded = load_passive_tree_layout(tmp_data)
            self.assertEqual(loaded.get("origin_node_id"), custom_origin)

            canvas = PassiveTreeOverlayCanvas(tmp_data)
            try:
                canvas.set_stage_highlights(
                    {"id": "custom_s1", "title": "커스텀 1단계", "take_next": [{"name_ko": "커스텀 노드 2", "name_en": "Custom 2"}]},
                    set(),
                )
                self.assertEqual(canvas.taken_ids, {custom_origin, step1, step2})
                self.assertEqual(canvas.next_ids, {step2})
                order = compute_unallocated_node_order(
                    target_ids=canvas.taken_ids | canvas.next_ids,
                    allocated_ids={custom_origin},
                    nodes_dict=loaded["nodes"],
                    edges=loaded["edges"],
                    start_node_id=loaded["origin_node_id"],
                )
                self.assertEqual(order.get(step1), 1)
                self.assertEqual(order.get(step2), 2)
            finally:
                canvas.close()
                self._app.processEvents()


if __name__ == "__main__":
    unittest.main(verbosity=2)
