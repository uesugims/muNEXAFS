"""Edit menu, deletion of saved analysis data and the PTEE control layout."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDoubleSpinBox, QLineEdit

from muaxis.gui.clear_dialog import ClearDialog
from muaxis.gui.main_window import MainWindow
from muaxis.io.stxm import FrameMetadata, ScanHeader, ScanStack

ENERGIES = np.array([280.0, 281.0, 285.0, 288.6, 291.0, 292.0])


def group(source):
    return {"cluster_ids": [1], "profiles": [[0, 0, 1, 2, 1, 1]], "areas": [3], "labels": np.eye(8, dtype=int).tolist(),
            "threshold": [0, 1], "minimum_area": 1, "analysis_parameters": {"input_source": source} if source else {}}


class ClearDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        folder = tempfile.TemporaryDirectory(); self.addCleanup(folder.cleanup); self.folder = Path(folder.name)
        self.path = self.folder / "UV_1.hdr"; self.path.write_text("measured")
        self.w = w = MainWindow(); self.addCleanup(w.close)
        w._recent_path = self.folder / "recent.json"; w.recent_list.clear()
        frames = tuple(FrameMetadata(i + 1, e, None, None, None, None) for i, e in enumerate(ENERGIES))
        header = ScanHeader(self.path, "syn", None, ENERGIES, np.arange(8.0), np.arange(8.0), frames)
        self.od = np.random.default_rng(0).random((6, 8, 8))
        w.scan = ScanStack(header, tuple(Path(f"f{i}.xim") for i in range(6)), np.exp(-self.od), None, None)
        w._insert_recent_item(self.path, "sample"); w._insert_recent_item(self.folder / "UV_2.hdr", "other")
        w._set_od_result(SimpleNamespace(optical_density=self.od, i0=np.ones(6)))
        w._registered_stack = self.od.copy(); w._registration_config = {"reference_index": 0, "shifts_xy": np.zeros((6, 2)).tolist()}
        w._segmentation_config = {"saved_groups": {"old": group("OD"), "unknown": group(None), "new": group("Registered OD")}}
        w._set_fitting_result(SimpleNamespace(rgb_y=np.zeros((8, 8, 4)), analysis_parameters={"input_source": "OD"}))
        w._set_multivariate_result(SimpleNamespace(rgb_map=np.zeros((8, 8, 4)), n_clusters=2))
        w._persist_scan_session()

    def saved(self):
        return json.loads(self.path.with_suffix(".muaxis.json").read_text())

    def layers(self):
        return [self.w.layer_list.item(i).text() for i in range(self.w.layer_list.count())]

    def _answer(self, choose, accept=True):
        """Run the dialog with a scripted user instead of showing it."""
        def answer(dialog):
            self.dialog = dialog; choose(dialog)
            return accept
        return patch.object(ClearDialog, "exec", answer)

    def test_outdated_data_can_be_selected_and_deleted(self):
        with self._answer(ClearDialog.select_outdated, accept=False):
            self.w.open_clear_dialog()
        self.assertEqual(self.dialog.selected(), [("group", "old"), ("group", "unknown"), ("fitting", None), ("multivariate", None)])
        self.assertEqual(set(self.saved()["segmentation"]["saved_groups"]), {"old", "unknown", "new"})     # cancelled
        with self._answer(ClearDialog.select_outdated):
            self.w.open_clear_dialog()
        state = self.saved()
        self.assertEqual(list(state["segmentation"]["saved_groups"]), ["new"])
        self.assertNotIn("fitting", state); self.assertNotIn("multivariate", state); self.assertIn("od", state)
        self.assertFalse({"PTEE RGBY map", "PCA cluster map"} & set(self.layers()))
        self.w._persist_scan_session(); self.assertNotIn("fitting", self.saved())      # not brought back
        self.assertEqual(self.path.read_text(), "measured")

    def test_nothing_is_selected_at_first(self):
        with self._answer(lambda dialog: None, accept=False):
            self.w.open_clear_dialog()
        self.assertEqual(self.dialog.selected(), []); self.assertFalse(self.dialog.delete_button.isEnabled())

    def test_start_over_removes_all_analysis(self):
        self.w.open_fitting_window(); self.w.clear_data([("all", None)])
        state = self.saved()
        self.assertFalse({"od", "registration", "premap", "premap_display", "segmentation", "fitting", "multivariate"} & set(state))
        self.assertEqual(self.layers(), ["Transmission (raw)"]); self.assertFalse(self.w.fitting_action.isEnabled())
        self.assertFalse(self.w._fitting_windows); self.assertTrue(self.path.exists())

    def test_recent_entries_only_leave_the_list(self):
        self.w.clear_data([("recent", str(self.path))])
        self.assertEqual([e["name"] for e in json.loads(self.w._recent_path.read_text())], ["other"])
        self.assertIn("od", self.saved()); self.assertTrue(self.path.exists())

    def test_clear_endmembers_button_updates_all_windows(self):
        self.w.open_segmentation_window(); self.w.open_fitting_window()
        fitting, segmentation = self.w._fitting_windows[-1], self.w._segmentation_windows[-1]
        fitting.labels[0].setCurrentText("old"); fitting.labels[1].setCurrentText("new"); segmentation.saved_label_combo.setCurrentIndex(1)
        with self._answer(ClearDialog.select_outdated):
            fitting.clear_button.click()
        self.assertEqual([c.currentText() for c in fitting.labels], ["None", "new", "None", "None"])
        self.assertEqual([fitting.labels[2].itemText(i) for i in range(fitting.labels[2].count())], ["None", "new"])
        self.assertEqual(list(segmentation.saved_groups), ["new"]); self.assertEqual(segmentation.saved_label_combo.count(), 2)
        self.assertEqual(list(self.saved()["segmentation"]["saved_groups"]), ["new"])
        self.assertIn("fitting", self.saved())                                          # the finished map stays

    def test_sample_area_is_still_offered_after_clearing(self):
        old = group("OD"); old["analysis_parameters"]["wizard_settings"] = {"sample_area": [1, 2, 3, 4], "minimum_signal": 0.2}
        self.w._segmentation_config = {"saved_groups": {"PTEE": old}}; self.w.open_fitting_window(); fitting = self.w._fitting_windows[-1]
        fitting.remove_groups(["PTEE"]); self.assertEqual(fitting._last_selection(), ([1, 2, 3, 4], 0.2))

    def test_edit_menu_acts_on_the_focused_field(self):
        actions = self.w.edit_actions; field, spin = QLineEdit("abc"), QDoubleSpinBox(); spin.setValue(1.5)
        def run(widget, name):
            with patch.object(QApplication, "focusWidget", return_value=widget):
                actions[name].trigger()
        run(field, "Select all"); run(field, "Cut"); self.assertEqual(field.text(), "")
        run(field, "Paste"); self.assertEqual(field.text(), "abc")
        run(field, "Clear"); self.assertEqual(field.text(), ""); run(field, "Undo"); self.assertEqual(field.text(), "abc")
        run(spin, "Select all"); run(spin, "Copy"); run(field, "Clear"); run(field, "Paste"); self.assertEqual(field.text(), "1.50")
        for name in actions:
            run(self.w.recent_list, name); run(None, name)                              # nothing to edit
        summary = self.w.summary_box; summary.setPlainText("text"); run(summary, "Clear"); self.assertEqual(summary.toPlainText(), "text")
        edit = next(a.menu() for a in self.w.menuBar().actions() if a.text() == "Edit"); self.assertIs(edit.actions()[-1], self.w.clear_data_action)

    def _window_menu(self):
        self.w.window_menu.aboutToShow.emit()
        return {a.text(): a for a in self.w.window_menu.actions() if a.text()}

    def test_window_menu_lists_every_open_window(self):
        w = self.w; before = list(self._window_menu()); self.assertIn("Main window", before)
        w.open_fitting_window(); w.open_segmentation_window(); w.open_multivariate_window(); w.open_report_window()
        fitting = w._fitting_windows[-1]; fitting.open_wizard()
        opened = {"PTEE-R2", "PTEE wizard", "Segmentation", "PCA + clustering", "Save report"}
        self.assertEqual(set(self._window_menu()) - set(before), opened)
        fitting.showMinimized(); self._window_menu()["PTEE-R2"].trigger(); self.assertFalse(fitting.isMinimized())
        w.open_fitting_window(); menu = self._window_menu(); self.assertIn("PTEE-R2 1", menu); self.assertIn("PTEE-R2 2", menu)
        w._fitting_windows[-1].close(); self.assertIn("PTEE-R2", self._window_menu())
        fitting.wizard.close(); w._close_analysis_windows()
        for report in list(w._report_windows): report.close()
        self.app.processEvents(); self.assertEqual(list(self._window_menu()), before)

    def test_ptee_controls_are_in_rows(self):
        self.w.open_fitting_window(); f = self.w._fitting_windows[-1]; f.norm.setCurrentIndex(3); f.show(); self.app.processEvents()
        def row(*widgets):
            tops = [w.mapTo(f, w.rect().center()).y() for w in widgets]; lefts = [w.mapTo(f, w.rect().topLeft()).x() for w in widgets]
            self.assertLess(max(tops) - min(tops), 6); self.assertEqual(lefts, sorted(lefts))
        for button, label, profile in zip(f.color_buttons, f.labels, f.profiles):
            row(button, label, profile)
        row(f.norm_energy_label, f.norm_lo, f.norm_hi); row(f.blur_check, f.blur_radius); row(f.wizard_button, f.clear_button)
        self.assertLessEqual(f.controls_scroll.widget().minimumSizeHint().width(), f.controls_scroll.viewport().width())


if __name__ == "__main__":
    unittest.main()
