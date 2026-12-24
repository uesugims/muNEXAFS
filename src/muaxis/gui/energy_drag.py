"""Spectrum plot area where dragging picks an energy instead of moving the plot."""

from __future__ import annotations

import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal


class EnergyDragViewBox(pg.ViewBox):
    """Left-button clicks and drags report the energy under the pointer.

    The wheel and the right button keep their usual zoom functions.
    """

    energyPicked = Signal(float)

    def mouseDragEvent(self, ev, axis=None) -> None:
        if axis is not None or ev.button() != Qt.MouseButton.LeftButton:
            super().mouseDragEvent(ev, axis)
            return
        ev.accept()
        self.energyPicked.emit(float(self.mapToView(ev.pos()).x()))

    def mouseClickEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.LeftButton:
            self.energyPicked.emit(float(self.mapToView(ev.pos()).x()))
        super().mouseClickEvent(ev)
