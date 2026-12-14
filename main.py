"""POE2 데드아이 아이스샷 실시간 가이드 오버레이 진입점."""
from __future__ import annotations

import sys
from PySide6 import QtWidgets

from overlay_ui import Poe2OverlayWindow, load_app_icon


def main() -> int:
    app = QtWidgets.QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setWindowIcon(load_app_icon())
    window = Poe2OverlayWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
