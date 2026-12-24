"""Switching between recent scans: background loading and different scan sizes."""

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import gc
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import muaxis.gui.main_window as main_window
from muaxis.gui.main_window import MainWindow
from muaxis.io.stxm import read_stxm_scan
from muaxis.processing.absorbance import compute_optical_density


def _write_scan(root: Path, stem: str, energies: int, shape: tuple[int, int]) -> Path:
    values = np.linspace(280, 300, energies)
    points = lambda v: f"({len(v)}, " + ", ".join(f"{x:g}" for x in v) + ")"
    text = f"StackAxis = {{ Points = {points(values)}; }};\n"
    text += f"PAxis = {{ Points = {points(np.arange(shape[1]))}; }};\n"
    text += f"QAxis = {{ Points = {points(np.arange(shape[0]))}; }};\n"
    rng = np.random.default_rng(energies)
    for i, energy in enumerate(values):
        text += f"Image{i:03d}_0 = {{ Energy = {energy:g}; }};\n"
        rows = 1 + rng.random(shape)
        (root / f"{stem}_a{i:03d}.xim").write_text("".join("\t".join(f"{v:.4f}" for v in row) + "\t\n" for row in rows))
    path = root / f"{stem}.hdr"
    path.write_text(text)
    return path


class ScanSwitchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="muaxis-switch-")
        root = Path(self.temporary.name)
        self.long = _write_scan(root, "a_long", 9, (8, 7))
        self.short = _write_scan(root, "b_short", 6, (5, 6))
        self.w = MainWindow()
        self.w._recent_path = root / "recent.json"
        self.w.recent_list.clear()
        for path in (self.long, self.short):
            self.w._insert_recent_item(path)
        self.w._sort_recent_scans()

    def tearDown(self):
        self.w.close()
        self.temporary.cleanup()

    def _wait(self, condition, seconds=5.0):
        end = time.time() + seconds
        while not condition() and time.time() < end:
            self.app.processEvents()
            time.sleep(0.005)
        self.assertTrue(condition())

    def _click(self, path):
        for row in range(self.w.recent_list.count()):
            item = self.w.recent_list.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == str(path):
                self.w.recent_list.setCurrentItem(item)
                self.w._recent_item_activated(item)

    def _highlighted(self):
        return self.w.recent_list.currentItem().data(Qt.ItemDataRole.UserRole)

    def _shown(self, path):
        return self.w._loader is None and self.w.scan is not None and self.w.scan.header.path == path

    def test_switch_from_processed_layer_to_scan_with_fewer_energies(self):
        self.w.load_scan(self.long)
        self.w._set_od_result(compute_optical_density(self.w.scan.transmission, np.full(9, 3.0)))
        self.w.layer_list.setCurrentRow(1)
        self.w.normalization_combo.setCurrentIndex(2)
        self.w._select_frame(8)
        self._click(self.short)
        self._wait(lambda: self._shown(self.short))
        self.assertEqual(self.w.image_view.image.shape, (5, 6))
        np.testing.assert_array_equal(self.w.image_view.image, self.w.scan.transmission[0])
        self.assertFalse(self.w._restoring_session)
        self.assertEqual(self._highlighted(), str(self.short))
        # The first scan's results were kept and come back.
        self._click(self.long)
        self._wait(lambda: self._shown(self.long))
        self.assertIsNotNone(self.w._od_result)

    def test_progress_is_shown_and_latest_choice_wins(self):
        self.w.load_scan(self.long)
        self.w.show(); QApplication.processEvents()
        place = lambda: (self.w.size(), self.w.centralWidget().geometry(), self.w.image_view.geometry())
        before = place()
        gate, entered = threading.Event(), threading.Event()

        def slow(path, progress=None):
            def report(done, total):
                progress(done, total)
                if done == 2 and Path(path) == self.short:
                    entered.set()
                    gate.wait(5)
            return read_stxm_scan(path, progress=report)

        with patch.object(main_window, "read_stxm_scan", slow):
            self._click(self.short)
            self.assertFalse(self.w.load_panel.isHidden())
            self._wait(lambda: entered.is_set() and self.w.load_progress.value() == 2)
            self.assertEqual(self.w.load_progress.maximum(), 6)
            self.assertIn("b_short", self.w.load_label.text())
            self.assertTrue(self.w.statusBar().isAncestorOf(self.w.load_panel))
            self.assertEqual(place(), before)                         # nothing moves
            self.assertEqual(self.w.scan.header.path, self.long)      # still usable meanwhile
            self._click(self.long)                                    # changed their mind
            self.assertTrue(self.w.load_panel.isHidden())
            gate.set()
            self._wait(lambda: not self.w._loaders)
        self.assertEqual(self.w.scan.header.path, self.long)
        self.assertEqual(self.w.image_view.image.shape, (8, 7))

    def test_ptee_window_stays_for_display_only(self):
        self.w.load_scan(self.long)
        self.w._set_od_result(compute_optical_density(self.w.scan.transmission, np.full(9, 3.0)))
        spectrum = np.linspace(0.1, 1.0, 9)
        group = {"cluster_ids": [1], "profiles": [spectrum.tolist()]}
        self.w._add_endmember_groups({"G": group})
        self.w.open_fitting_window()
        ptee = self.w._fitting_windows[0]
        ptee.labels[0].setCurrentText("G"); ptee.floor.setValue(-1.0); ptee.run_fit(); ptee.open_wizard()
        shown = ptee.map.image.copy()
        self._click(self.short)
        self._wait(lambda: self._shown(self.short))
        self.assertTrue(ptee.isVisible()); self.assertFalse(ptee.wizard.isVisible())
        self.assertFalse(ptee.run.isEnabled()); self.assertFalse(ptee.palette_combo.isEnabled())
        self.assertTrue(ptee.banner.isVisible()); self.assertIn("a_long", ptee.banner.text())
        self.assertIn("a_long", ptee.windowTitle()); self.assertIn("display only", ptee.windowTitle())
        np.testing.assert_array_equal(ptee.map.image, shown)
        # Nothing it still emits reaches the new scan, whose own clean-up leaves it alone.
        ptee.run_fit(); ptee.endmembersReady.emit({"X": group})
        self.assertIsNone(self.w._fitting_result); self.assertIsNone(self.w._segmentation_config)
        self.w._close_analysis_windows(); self.w._remove_endmember_groups(["G"])
        self.assertTrue(ptee.isVisible()); self.assertEqual(ptee.labels[0].currentText(), "G")
        names = [action.text() for action in self.w.window_menu.actions()]
        self.assertIn("PTEE-R2: a_long (display only)", names)
        # The first scan's results are intact, and it opens a new, working window.
        self._click(self.long)
        self._wait(lambda: self._shown(self.long))
        self.assertIsNotNone(self.w._fitting_result)
        self.w.open_fitting_window()
        self.assertTrue(self.w._fitting_windows[0].run.isEnabled()); self.assertFalse(ptee.run.isEnabled())
        self.w.close(); self.assertFalse(ptee.isVisible())

    def test_finished_pca_stays_for_display_and_other_windows_close(self):
        w = self.w
        w.load_scan(self.long)
        w._set_od_result(compute_optical_density(w.scan.transmission, np.full(9, 3.0)))
        w.open_od_window(); w.open_registration_window(); w.open_premap_window(); w.open_segmentation_window()
        w.open_multivariate_window(); w.open_multivariate_window()
        others = [w._od_windows[0], w._registration_windows[0], w._premap_windows[0], w._segmentation_windows[0]]
        pca, empty = w._multivariate_windows
        pca.settings.components.setValue(3); pca.clusters.setValue(2); pca.run_analysis()
        self._wait(lambda: pca.result is not None and pca.thread is None)
        shown = pca.image.image.copy()
        # A registration that was calculated but never applied, and one still running.
        registration = others[1]
        registration.run_registration()
        self._wait(lambda: registration.result is not None)
        w.open_registration_window(); running = w._registration_windows[1]
        running.run_registration()
        self._click(self.short)
        self._wait(lambda: self._shown(self.short))
        for _ in range(20):
            self.app.processEvents(); time.sleep(0.005)
        gc.collect(); self.app.processEvents()
        for viewer in (*others, empty, running):
            self.assertFalse(w._is_shown(viewer), type(viewer).__name__)
        self._wait(lambda: not w._retired_windows)
        # Nothing from the first scan reached the second one.
        for name in ("_od_result", "_registration_result", "_segmentation_result", "_multivariate_result"):
            self.assertIsNone(getattr(w, name), name)
        self.assertEqual(w._premap_maps, {})
        self.assertEqual([w.layer_list.item(i).text() for i in range(w.layer_list.count())], ["Transmission (raw)"])
        # The finished PCA window says that it is for display only.
        self.assertTrue(pca.isVisible()); self.assertTrue(pca.banner.isVisible())
        self.assertIn("DISPLAY ONLY — a_long", pca.banner.text()); self.assertIn("(display only)", pca.windowTitle())
        self.assertFalse(pca.run.isEnabled()); self.assertFalse(pca.display_combo.isEnabled())
        np.testing.assert_array_equal(pca.image.image, shown)
        names = [action.text() for action in w.window_menu.actions()]
        self.assertIn("PCA + clustering: a_long (display only)", names)
        pca.close(); self.app.sendPostedEvents(None, 52); self.app.processEvents()      # 52 = DeferredDelete
        self.assertEqual(w._frozen_windows, [])

    def test_running_pca_is_stopped_and_keeps_its_previous_result(self):
        self.w.load_scan(self.long)
        self.w.open_multivariate_window(); pca = self.w._multivariate_windows[0]
        pca.settings.components.setValue(3); pca.clusters.setValue(2); pca.run_analysis()
        self._wait(lambda: pca.result is not None and pca.thread is None)
        before = pca.result
        pca.run_analysis()
        self.w.load_scan(self.short)                                  # while it is running
        self._wait(lambda: pca.thread is None)
        self.assertIs(pca.result, before); self.assertFalse(pca.run.isEnabled())
        self.assertIsNone(self.w._multivariate_result)

    def test_dragging_the_spectrum_moves_the_energy_cursor(self):
        from test_gui_interactions import _drag
        self.w.load_scan(self.long); self.w.show(); self.app.processEvents()
        with patch.object(self.w, "_persist_scan_session") as save:
            _drag(self.w.spectrum_plot, 294.0, 285.2)
            self.assertEqual(save.call_count, 0)                      # waits until the cursor rests
        self.assertEqual(self.w._current_frame, 2); self.assertAlmostEqual(self.w.energy_line.value(), 285.0)
        np.testing.assert_array_equal(self.w.image_view.image, self.w.scan.transmission[2])
        self.assertTrue(self.w._frame_save_timer.isActive())
        self._click(self.short)                                       # saved before switching
        self._wait(lambda: self._shown(self.short))
        self._click(self.long)
        self._wait(lambda: self._shown(self.long))
        self.assertEqual(self.w._current_frame, 2)

    def test_missing_file_is_reported_and_highlight_returns(self):
        self.w.load_scan(self.long)
        self.short.unlink()
        with patch.object(main_window.QMessageBox, "critical") as message:
            self._click(self.short)
            self._wait(lambda: message.called)
        self.assertEqual(self._highlighted(), str(self.long))
        self.assertTrue(self.w.load_panel.isHidden())
        self.assertFalse(self.w._restoring_session)

    def test_failed_restore_still_shows_the_images(self):
        with patch.object(MainWindow, "_restore_scan_session", side_effect=RuntimeError("bad record")), \
                patch.object(main_window.QMessageBox, "warning") as message:
            self.w.load_scan(self.short)
        self.assertIn("bad record", message.call_args.args[2])
        self.assertEqual(self.w.image_view.image.shape, (5, 6))
        self.assertFalse(self.w._restoring_session)

    def test_arrow_key_loads_once_without_moving_on(self):
        self.w.show()
        self.w.activateWindow()
        self.w.load_scan(self.long)
        self.w.recent_list.setFocus()
        self._wait(self.w.recent_list.hasFocus)
        with patch.object(self.w, "start_loading", wraps=self.w.start_loading) as start:
            QTest.keyClick(self.w.recent_list, Qt.Key.Key_Down)
            self._wait(lambda: self._shown(self.short))
            QTest.qWait(50)
        self.assertEqual(start.call_count, 1)
        self.assertEqual(self._highlighted(), str(self.short))


if __name__ == "__main__":
    unittest.main()
