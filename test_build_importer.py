"""build_importer.py 단위 테스트 (실제 data/는 건드리지 않고 임시 디렉터리에서 검증)."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from build_importer import (
    ACTIVE_BUILD_FILES,
    DEFAULT_PRESET_ID,
    apply_imported_build,
    fetch_and_parse_build_url,
    generate_build_data,
    list_build_presets,
    switch_build_preset,
)


MOCK_MOBALYTICS_MONK_HTML = """<!doctype html>
<html>
<head>
  <title>Ice Strike Invoker Monk Endgame Build Guide - PoE 2 Build Guide - Mobalytics</title>
  <meta name="description" content="Freeze and shatter everything with Ice Strike and Tempest Flurry on Monk Invoker with Evasion and Energy Shield." />
</head>
<body>
  <h1>Ice Strike Invoker Monk Build</h1>
  <p>Use a high Physical and Cold Damage Quarterstaff with Critical Strike Chance and Attack Speed.</p>
  <p>Key passive tree notables: Insightfulness, Storm Swell, Subterfuge Mask, Spectral Ward, Deadly Force, Falcon Technique.</p>
  <p>Defenses scale Evasion and Energy Shield hybrid for endgame mapping.</p>
</body>
</html>
"""

MOCK_MAXROLL_SORCERESS_HTML = """<!doctype html>
<html>
<head>
  <title>Spark Archmage Stormweaver Sorceress Guide - Maxroll.gg</title>
  <meta name="description" content="Lightning Spark Stormweaver Sorceress scaling Spell Damage, Cast Speed, Mana, and Energy Shield." />
</head>
<body>
  <h1>Spark Archmage Stormweaver</h1>
  <p>Equip a Wand and Focus or Staff with +Level of all Lightning Skills, Spell Damage, and Cast Speed.</p>
  <p>Recommended notables: Storm Swell, Insightfulness, Pure Power, Wild Storm, Eldritch Battery, Mind Over Matter.</p>
</body>
</html>
"""


class TestBuildImporter(unittest.TestCase):
    def setUp(self) -> None:
        self.real_data_dir = Path(__file__).resolve().parent / "data"
        self.tmp_obj = tempfile.TemporaryDirectory()
        self.tmp_data = Path(self.tmp_obj.name)
        # 실제 all_passive_coords.json + 기본 빌드 3종을 임시 폴더로 복사 (원본 data/ 보호)
        shutil.copy2(self.real_data_dir / "all_passive_coords.json", self.tmp_data / "all_passive_coords.json")
        for fname in ACTIVE_BUILD_FILES:
            src = self.real_data_dir / fname
            if src.is_file():
                shutil.copy2(src, self.tmp_data / fname)

    def tearDown(self) -> None:
        self.tmp_obj.cleanup()

    def test_parse_and_bfs_monk_invoker(self) -> None:
        url = "https://mobalytics.gg/poe-2/builds/ice-strike-invoker-monk"
        parsed = fetch_and_parse_build_url(
            url,
            fetcher=lambda _u: MOCK_MOBALYTICS_MONK_HTML,
            data_dir=self.tmp_data,
        )
        self.assertEqual(parsed.class_name, "Monk")
        self.assertEqual(parsed.ascendancy, "Invoker")
        self.assertEqual(parsed.weapon_type, "quarterstaff")
        self.assertIn("cold", parsed.damage_profile)
        self.assertIn("evasion_es", parsed.defense_profile)
        self.assertGreaterEqual(len(parsed.matched_notables), 10)

        gen = generate_build_data(parsed, self.tmp_data)
        layout = gen["passive_tree_layout.json"]
        self.assertEqual(layout["origin_node_id"], "44683")  # SIX (Monk start)
        self.assertEqual(len(layout["stage_overlays"]), 6)
        self.assertGreater(gen["total_path_nodes"], 15)
        self.assertGreater(len(layout["edges"]), 10)

        # 장비 규칙이 육척봉(Quarterstaff) 기준으로 생성되었는지 확인
        rules = gen["item_eval_rules.json"]
        self.assertIn("weapon", rules["slots"])
        self.assertIn("Quarterstaff", rules["slots"]["weapon"]["class_keywords"])

    def test_apply_sorceress_and_restore_default_deadeye(self) -> None:
        orig_prog = json.loads((self.tmp_data / "passive_progression.json").read_text(encoding="utf-8-sig"))
        orig_build_name = orig_prog.get("build_name", "")

        url = "https://maxroll.gg/poe2/build-guides/spark-stormweaver-sorceress"
        res = apply_imported_build(
            url,
            data_dir=self.tmp_data,
            fetcher=lambda _u: MOCK_MAXROLL_SORCERESS_HTML,
        )
        self.assertTrue(res.ok, res.message)
        self.assertEqual(res.class_name, "Sorceress")
        self.assertEqual(res.ascendancy, "Stormweaver")
        self.assertGreater(res.total_path_nodes, 10)

        # 활성 data/가 소서리스 스톰위버로 교체되었는지 확인
        active_prog = json.loads((self.tmp_data / "passive_progression.json").read_text(encoding="utf-8-sig"))
        self.assertIn("Stormweaver", active_prog["build_name"])
        active_layout = json.loads((self.tmp_data / "passive_tree_layout.json").read_text(encoding="utf-8-sig"))
        self.assertEqual(active_layout["origin_node_id"], "54447")  # WITCH/Sorceress start

        # 프리셋 목록에 기본 데드아이 + 새로 추가된 스톰위버 모두 존재하는지 확인
        presets = list_build_presets(self.tmp_data)
        preset_ids = {p["preset_id"] for p in presets}
        self.assertIn(DEFAULT_PRESET_ID, preset_ids)
        self.assertIn(res.preset_id, preset_ids)

        # 원래 데드아이 아이스샷으로 1초 복원
        restored = switch_build_preset(DEFAULT_PRESET_ID, self.tmp_data)
        self.assertTrue(restored.ok)
        restored_prog = json.loads((self.tmp_data / "passive_progression.json").read_text(encoding="utf-8-sig"))
        self.assertEqual(restored_prog.get("build_name", ""), orig_build_name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
