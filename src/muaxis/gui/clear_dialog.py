"""Dialog in which the user chooses saved analysis data to delete."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QPushButton, QTreeWidget,
                               QTreeWidgetItem, QVBoxLayout, QWidget)


def group_origin(group: dict) -> str:
    """Input data of a saved endmember or segmentation, as recorded with it."""
    return str((group.get("analysis_parameters") or {}).get("input_source") or "input not recorded")


def made_unregistered(group: dict) -> bool:
    return "registered" not in group_origin(group).lower()


class ClearDialog(QDialog):
    """``sections`` is [(title, [(key, text, outdated), ...]), ...].

    Nothing is deleted here: read ``selected()`` after the dialog was accepted.
    """

    def __init__(self, title: str, message: str, sections, parent: QWidget | None = None) -> None:
        super().__init__(parent); self.setWindowTitle(title); self.resize(520, 560)
        root = QVBoxLayout(self); label = QLabel(message); label.setWordWrap(True); root.addWidget(label)
        self.tree = QTreeWidget(); self.tree.setHeaderHidden(True); root.addWidget(self.tree, 1); self.items = []
        flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable
        for name, entries in sections:
            if not entries:
                continue
            top = QTreeWidgetItem(self.tree, [name]); top.setFlags(flags | Qt.ItemFlag.ItemIsAutoTristate)
            for key, text, outdated in entries:
                item = QTreeWidgetItem(top, [text]); item.setFlags(flags); item.setCheckState(0, Qt.CheckState.Unchecked)
                self.items.append((item, key, outdated))
            top.setExpanded(True)
        row = QHBoxLayout()
        self.outdated_button = QPushButton("Select data made before registration"); self.outdated_button.clicked.connect(self.select_outdated)
        self.outdated_button.setVisible(any(outdated for *_, outdated in self.items))
        self.none_button = QPushButton("Select none"); self.none_button.clicked.connect(lambda: self._check(lambda outdated: False))
        row.addWidget(self.outdated_button); row.addWidget(self.none_button); row.addStretch(); root.addLayout(row)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel); self.delete_button = QPushButton()
        buttons.addButton(self.delete_button, QDialogButtonBox.ButtonRole.DestructiveRole)
        self.delete_button.clicked.connect(self.accept); self.delete_button.setAutoDefault(False)
        cancel = buttons.button(QDialogButtonBox.StandardButton.Cancel); cancel.setDefault(True)
        buttons.rejected.connect(self.reject); root.addWidget(buttons)
        self.tree.itemChanged.connect(self._update_button); self._update_button()

    def _check(self, rule) -> None:
        for item, _, outdated in self.items:
            item.setCheckState(0, Qt.CheckState.Checked if rule(outdated) else Qt.CheckState.Unchecked)

    def select_outdated(self) -> None:
        self._check(lambda outdated: outdated)

    def selected(self) -> list:
        return [key for item, key, _ in self.items if item.checkState(0) == Qt.CheckState.Checked]

    def _update_button(self, *_: object) -> None:
        count = len(self.selected()); self.delete_button.setEnabled(count > 0)
        self.delete_button.setText(f"Delete {count} item{'' if count == 1 else 's'}")
