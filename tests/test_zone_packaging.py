import sys
from unittest.mock import patch

import build_release


def test_overlay_dry_run_embeds_zone_catalog():
    with patch.object(build_release, "_run") as run:
        build_release.build_overlay_exe(dry_run=True)

    run.assert_called_once()
    cmd = run.call_args.args[0]
    sep = ";" if sys.platform == "win32" else ":"
    catalog = build_release.ROOT / "data" / "acts_zones.json"
    assert ("--add-data", f"{catalog}{sep}data") in zip(cmd, cmd[1:])
