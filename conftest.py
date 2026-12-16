"""pytest 전역 픽스처: 모든 테스트 실행 중 실제 사용자 %APPDATA%\\Poe2Guide\\user_state.json을 보호합니다."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest


@pytest.fixture(autouse=True)
def _isolate_user_appdata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """테스트 실행 중 APPDATA 환경변수와 data_loader/overlay_ui STATE_FILE을 임시 폴더로 격리합니다."""
    isolated_appdata = tmp_path / "appdata_roaming"
    isolated_appdata.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("APPDATA", str(isolated_appdata))

    isolated_state = isolated_appdata / "Poe2Guide" / "user_state.json"

    import data_loader

    monkeypatch.setattr(data_loader, "STATE_FILE", isolated_state, raising=False)

    overlay_mod = sys.modules.get("overlay_ui")
    if overlay_mod is not None and hasattr(overlay_mod, "STATE_FILE"):
        monkeypatch.setattr(overlay_mod, "STATE_FILE", isolated_state, raising=False)
