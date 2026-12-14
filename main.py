"""POE2 데드아이 아이스샷 실시간 가이드 오버레이 진입점."""
from __future__ import annotations

import ctypes
import sys
from PySide6 import QtWidgets

from overlay_ui import Poe2OverlayWindow, load_app_icon


def _set_windows_app_id(app_id: str) -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
        except Exception:
            pass


def main() -> int:
    _set_windows_app_id("POE2Guide.OverlayController.102")
    app = QtWidgets.QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setWindowIcon(load_app_icon())
    window = Poe2OverlayWindow()
    window.show()
    window.apply_native_icon()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
