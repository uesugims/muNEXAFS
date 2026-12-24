"""Shared look of windows kept for comparison after another scan was opened."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel


class DisplayOnlyBanner(QLabel):
    """Amber strip that says which scan the window shows; hidden until needed."""

    def __init__(self) -> None:
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setWordWrap(True)
        self.setStyleSheet("background: #f5b301; color: #1a1a1a; font-weight: bold; padding: 5px; border-radius: 4px;")
        self.hide()

    def announce(self, scan_name: str) -> None:
        self.setText(f"DISPLAY ONLY — {scan_name or 'previous scan'}   (another scan is open in the main window)")
        self.show()


def disconnect_all(*signals) -> None:
    """Disconnect every receiver of the signals."""
    for signal in signals:
        try:
            signal.disconnect()
        except (RuntimeError, TypeError):       # nothing was connected
            pass
