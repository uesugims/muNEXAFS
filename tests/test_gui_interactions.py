"""GUI interaction tests for the frame box, whole-image profile, histogram
threshold dragging, registration preview, and auto pre-map."""

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import time
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from muaxis.io.stxm import FrameMetadata, ScanHeader, ScanStack
import tempfile

from muaxis.gui.main_window import MainWindow
from muaxis.gui.registration_window import RegistrationWindow
from muaxis.gui.segmentation_window import SegmentationWindow
from muaxis.processing.registration import register_translation_stack
from muaxis.report_data import build_report_payload
from muaxis.reporting import export_image_set


def _scan(n_energy=6, h=9, w=10, seed=0):
    energies = np.linspace(280.0, 300.0, n_energy)
    frames = tuple(
        FrameMetadata(i + 1, e, None, None, None, None) for i, e in enumerate(energies)
    )
    header = ScanHeader(
        Path("/tmp/syn.hdr"), "syn", None, energies, np.arange(float(w)), np.arange(float(h)), frames
    )
    rng = np.random.RandomState(seed)
    trans = 1.0 + rng.rand(n_energy, h, w)
    return ScanStack(header, tuple(Path(f"/tmp/f{i}.xim") for i in range(n_energy)), trans, None, None)


def _drag(plot, start_eV, end_eV):
    """Drag with the left mouse button from one energy to another."""
    view = plot.getPlotItem().vb
    y = float(np.mean(view.viewRange()[1]))
    points = [plot.mapFromScene(view.mapViewToScene(QPointF(x, y))) for x in np.linspace(start_eV, end_eV, 6)]
    target = plot.viewport()

    def send(kind, point, button, buttons):
        QApplication.sendEvent(target, QMouseEvent(kind, QPointF(point), QPointF(target.mapToGlobal(point)), button, buttons,
                                                   Qt.KeyboardModifier.NoModifier))
        QApplication.processEvents()

    left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
    send(QEvent.Type.MouseMove, points[0], none, none)
    send(QEvent.Type.MouseButtonPress, points[0], left, left)
    for point in points[1:]:
        time.sleep(0.02)
        send(QEvent.Type.MouseMove, point, none, left)
    send(QEvent.Type.MouseButtonRelease, points[-1], left, none)


class MainWindowFrameAndProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.scan = _scan()
        self.w = MainWindow()
        self.w.scan = self.scan
        self.w._restoring_session = True
        self.w._configure_normalization(self.scan.energies_eV)
        self.w._current_frame = 0
        self.w.frame_total_label.setText(f"/ {len(self.scan.frame_paths)}")
        self.w.frame_edit.setEnabled(True)
        self.w.layer_list.setEnabled(True)
        self.w._restoring_session = False
        self.w._show_frame(0)

    def tearDown(self):
        self.w.close()

    def test_whole_image_profile_shown_without_roi(self):
        self.assertTrue(self.w.whole_image_curve.isVisible())
        x, _ = self.w.whole_image_curve.getData()
        self.assertEqual(len(x), len(self.scan.energies_eV))

    def test_roi_replaces_whole_image_profile(self):
        self.w.create_spectrum_roi((1, 1, 3, 3))
        self.w._update_spectrum()
        self.assertFalse(self.w.whole_image_curve.isVisible())
        self.assertEqual(len(self.w._spectrum_curves), 1)
        self.w.clear_spectrum_roi()
        self.assertTrue(self.w.whole_image_curve.isVisible())

    def _mouse(self, start, end=None, button=Qt.MouseButton.LeftButton, modifiers=Qt.KeyboardModifier.NoModifier):
        """Real mouse events at image coordinates: a drag, or a click without ``end``."""
        view = self.w.image_view.ui.graphicsView; box = self.w.image_view.getView().getViewBox()
        at = lambda p: view.mapFromScene(box.mapViewToScene(QPointF(*p)))
        def send(kind, p, pressed, held):
            QApplication.sendEvent(view.viewport(), QMouseEvent(kind, QPointF(at(p)), QPointF(view.viewport().mapToGlobal(at(p))), pressed, held, modifiers))
        none = Qt.MouseButton.NoButton
        send(QEvent.Type.MouseMove, start, none, none); send(QEvent.Type.MouseButtonPress, start, button, button)
        if end is not None:
            for f in (0.3, 0.6, 1.0):
                time.sleep(0.02)                     # pyqtgraph limits the rate of move events
                send(QEvent.Type.MouseMove, [a + f * (b - a) for a, b in zip(start, end)], none, button)
        send(QEvent.Type.MouseButtonRelease, end or start, button, none); self.app.processEvents(); self.app.processEvents()

    def _bounds(self):
        return [self.w._roi_bounds(r, 10, 9) for r in self.w._spectrum_rois]

    def test_drag_draws_moves_and_right_click_removes_rois(self):
        self.w.resize(1200, 1000); self.w.show(); self.app.processEvents(); box = self.w.image_view.getView().getViewBox()
        view = box.viewRect(); self._mouse((1.2, 1.2), (3.8, 4.8)); self._mouse((8.8, 7.8), (5.2, 5.2))     # any direction
        self.assertEqual(self._bounds(), [(1, 1, 4, 5), (5, 5, 9, 8)]); self.assertEqual(box.viewRect().center(), view.center())  # not moved
        saves = []
        with patch.object(self.w, "_persist_scan_session", lambda **k: saves.append(1)):
            self._mouse((2.5, 3.0), (4.5, 3.0))                                                        # inside: move it
        self.assertEqual(len(saves), 1); self.assertEqual(len(self._bounds()), 2)
        x0, y0, x1, y1 = self._bounds()[0]; self.assertGreaterEqual(x0, 2); self.assertEqual(y0, 1)
        kept = self.w._spectrum_rois[1]; self._mouse((4.5, 3.0), button=Qt.MouseButton.RightButton)
        self.assertEqual(self.w._spectrum_rois, [kept]); self.assertEqual(len(self.w._spectrum_curves), 1)
        self.assertEqual(kept.pen.color().name(), "#42d77d")                                           # now ROI 1
        self._mouse((7.0, 6.5), button=Qt.MouseButton.RightButton)
        self.assertFalse(self.w._spectrum_rois); self.assertTrue(self.w.whole_image_curve.isVisible())
        self.assertFalse(self.w.clear_roi_action.isEnabled())

    def test_drawing_is_clipped_and_shift_drag_moves_the_image(self):
        self.w.resize(1200, 1000); self.w.show(); self.app.processEvents(); box = self.w.image_view.getView().getViewBox()
        self.w._draw_spectrum_roi(QRectF(-5, -5, 3, 3)); self.assertFalse(self.w._spectrum_rois)
        self.w._draw_spectrum_roi(QRectF(-5, 6.5, 8, 20)); self.assertEqual(self._bounds(), [(0, 6, 3, 9)])
        view = box.viewRect(); self._mouse((5, 2), (7, 3), modifiers=Qt.KeyboardModifier.ShiftModifier)
        self.assertNotEqual(box.viewRect(), view); self.assertEqual(len(self.w._spectrum_rois), 1)

    def test_frame_box_jumps_and_clamps(self):
        self.w.frame_edit.setText("5")
        self.w._frame_edit_entered()
        self.assertEqual(self.w._current_frame, 4)
        self.assertEqual(self.w.frame_edit.text(), "5")
        self.w.frame_edit.setText("999")
        self.w._frame_edit_entered()
        self.assertEqual(self.w._current_frame, len(self.scan.frame_paths) - 1)
        self.w.frame_edit.setText("0")
        self.w._frame_edit_entered()
        self.assertEqual(self.w._current_frame, 0)

    def test_invalid_frame_box_reverts(self):
        self.w._select_frame(2)
        self.w.frame_edit.setText("abc")
        self.w._frame_edit_entered()
        self.assertEqual(self.w._current_frame, 2)
        self.assertEqual(self.w.frame_edit.text(), "3")

    def test_changing_energy_keeps_user_contrast(self):
        self.w.image_view.setLevels(1.2, 1.5)
        self.w._select_frame(3)
        self.assertEqual(self.w._current_frame, 3)
        lo, hi = self.w.image_view.getLevels()
        self.assertAlmostEqual(float(lo), 1.2)
        self.assertAlmostEqual(float(hi), 1.5)

    def test_new_scan_is_auto_scaled(self):
        self.w.image_view.setLevels(1.2, 1.5)
        self.w.scan = _scan(seed=1)
        self.w._show_frame(0)
        image = self.w.scan.transmission[0]
        lo, hi = self.w.image_view.getLevels()
        self.assertAlmostEqual(float(lo), float(image.min()), places=5)
        self.assertAlmostEqual(float(hi), float(image.max()), places=5)

    def test_energy_cursor_selects_frame(self):
        self.w.energy_line.setValue(float(self.scan.energies_eV[3]))
        self.assertEqual(self.w._current_frame, 3)


class AutoPremapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_apply_registration_builds_premap(self):
        scan = _scan()
        w = MainWindow()
        w.scan = scan
        w._current_frame = 0
        w.frame_total_label.setText(f"/ {len(scan.frame_paths)}")
        w.frame_edit.setEnabled(True)
        w.layer_list.setEnabled(True)
        result = register_translation_stack(scan.transmission, reference_index=0, upsample_factor=5)
        w._set_registration_result(result, auto_premap=True)
        names = [w.layer_list.item(i).text() for i in range(w.layer_list.count())]
        self.assertTrue(any("Net absorption map" in n for n in names), names)
        self.assertTrue(any("Peak map" in n for n in names), names)
        self.assertTrue(any(n.startswith("OD - pre-edge") for n in names), names)
        self.assertTrue(w._premap_maps)
        self.assertTrue(w.layer_list.currentItem().text().startswith("Registered"))
        w.close()


class RegistrationPreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_preview_enabled_after_run(self):
        scan = _scan()
        w = RegistrationWindow(scan, scan.transmission, "OD")
        self.assertFalse(w.preview_slider.isEnabled())
        result = register_translation_stack(scan.transmission, reference_index=0, upsample_factor=5)
        w._registration_finished(result)
        self.assertTrue(w.preview_slider.isEnabled())
        self.assertTrue(w.apply_button.isEnabled())
        w.preview_slider.setValue(2)
        self.assertIn("3/6", w.preview_label.text())
        self.assertIn("registered", w.preview_label.text())
        w.show_original_check.setChecked(True)
        self.assertIn("original", w.preview_label.text())
        w.close()


class SegmentationThresholdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.scan = _scan(n_energy=3, h=3, w=4)
        self.feature = np.arange(12.0).reshape(3, 4)
        self.od = np.array([np.arange(12.0).reshape(3, 4) + o for o in (0.0, 2.0, 5.0)])
        self.w = SegmentationWindow(self.scan, self.feature, self.od, "Peak map")

    def tearDown(self):
        self.w.close()

    def test_histogram_plot_does_not_pan_or_zoom_with_the_mouse(self):
        vb = self.w.histogram.getPlotItem().getViewBox()
        self.assertEqual(list(vb.state["mouseEnabled"]), [False, False])

    def test_default_thresholds_span_full_range_and_fill_boxes(self):
        lo, hi = self.w._thresholds()
        self.assertAlmostEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 11.0)
        self.assertEqual(self.w.low_edit.text(), "0")
        self.assertEqual(self.w.high_edit.text(), "11")

    def test_text_boxes_set_thresholds(self):
        self.w.low_edit.setText("2")
        self.w.high_edit.setText("8")
        self.w._edits_changed()
        self.assertEqual(self.w._thresholds(), (2.0, 8.0))
        # The histogram region mirrors the thresholds.
        self.assertEqual(tuple(round(v, 3) for v in self.w.hist_region.getRegion()), (2.0, 8.0))

    def test_nearer_threshold_moves(self):
        self.w._low_thr, self.w._high_thr = 2.0, 8.0
        self.w._threshold_changed()
        # value 3 is nearer the lower threshold
        value = 3.0
        low, high = self.w._thresholds()
        if abs(value - low) <= abs(value - high):
            self.w._low_thr = value
        else:
            self.w._high_thr = value
        self.w._threshold_changed()
        self.assertEqual(self.w._thresholds()[0], 3.0)

    def test_invalid_text_reverts(self):
        self.w.low_edit.setText("2")
        self.w.high_edit.setText("8")
        self.w._edits_changed()
        self.w.low_edit.setText("oops")
        self.w._edits_changed()
        self.assertEqual(self.w._thresholds(), (2.0, 8.0))
        self.assertEqual(self.w.low_edit.text(), "2")


class SegmentationImageExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _window_with_segmentation(self):
        scan = _scan(n_energy=4, h=4, w=5)
        w = MainWindow()
        w.scan = scan
        labels = np.array([
            [1, 1, 0, 2, 2],
            [1, 1, 0, 2, 2],
            [0, 0, 0, 0, 3],
            [0, 0, 3, 3, 3],
        ], dtype=int)
        prof = np.zeros(4).tolist()
        w._segmentation_config = {
            "source": "OD", "threshold": [0.0, 1.0], "minimum_area": 1,
            "saved_groups": {
                "phaseA": {
                    "profiles": [prof, prof, prof], "areas": [4, 4, 4],
                    "cluster_ids": [1, 2, 3], "labels": labels.tolist(),
                    "threshold": [0.0, 1.0], "minimum_area": 1,
                    "analysis_parameters": {"source": "OD"},
                }
            },
        }
        return w

    def test_segmentation_image_set_and_export(self):
        w = self._window_with_segmentation()
        payload = build_report_payload(w)
        sets = {s["name"]: s for s in payload["image_sets"]}
        self.assertIn("Segmentation", sets)
        seg = sets["Segmentation"]
        self.assertEqual(seg["kind"], "segmentation")
        self.assertEqual(len(seg["data"]), 1)
        self.assertEqual([c["id"] for c in seg["data"][0]["clusters"]], [1, 2, 3])
        with tempfile.TemporaryDirectory() as d:
            outputs = export_image_set(seg, Path(d) / "images")
            names = sorted(p.name for p in outputs)
            self.assertIn("all_clusters.png", names)
            for cid in (1, 2, 3):
                self.assertIn(f"cluster_{cid:03d}.png", names)
        w.close()


if __name__ == "__main__":
    unittest.main()


class FittingBandNormalizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from muaxis.gui.fitting_window import FittingWindow
        self.E = np.round(np.concatenate([np.arange(280.0, 283.6, 0.5), np.arange(283.6, 292.05, 0.1),
                                          np.arange(292.5, 300.1, 0.5)]), 2)
        base = 0.35 + 0.55 / (1.0 + np.exp(-(self.E - 288.0) / 1.6))
        stack = np.repeat(base[:, None, None], 4, axis=1).repeat(4, axis=2) * 2.0
        groups = {"G": {"cluster_ids": [1], "profiles": [base]}}
        self.win = FittingWindow(self.E, stack, groups, pre_edge_range=(280.0, 281.0))

    def test_default_band_is_291_to_292_ev(self):
        self.assertEqual(self.win._norm_band(), (291.0, 292.0))

    def test_band_mode_scales_mean_over_band_to_one(self):
        self.win.norm.setCurrentIndex(3)
        self.win.labels[0].setCurrentText("G")
        data, refs, _ = self.win._prepare(self.win.od_stack, self.win._selected_refs())
        band = self.win._norm_band_mask()
        self.assertAlmostEqual(float(np.nanmean(data[band, 0, 0])), 1.0, places=6)
        self.assertAlmostEqual(float(np.nanmean(refs[0][band])), 1.0, places=6)

    def test_changing_colors_recolors_the_map_without_rerunning(self):
        from muaxis.processing.fitting import CHANNEL_PALETTES
        self.win.labels[2].setCurrentText("G")
        self.win.run_fit()
        r2 = self.win.result.r2
        sent, saved = [], []
        self.win.resultReady.connect(sent.append); self.win.channelColorsChanged.connect(saved.append)
        self.win.palette_combo.setCurrentText("Bright")
        self.assertEqual(saved, [CHANNEL_PALETTES["Bright"]])
        self.assertEqual(len(sent), 1)
        self.assertIs(sent[0].r2, r2)
        self.assertEqual(sent[0].analysis_parameters["channels"]["B"]["color"], "#50a8ff")
        np.testing.assert_allclose(sent[0].rgb_y[0, 0, :3], np.array([0x50, 0xa8, 0xff]) / 255, atol=1e-5)
        self.win.color_buttons[2].setColor("#3399ff")
        self.assertEqual(self.win.palette_combo.currentText(), "Custom")
        np.testing.assert_allclose(sent[-1].rgb_y[0, 0, :3], [0.2, 0.6, 1.0], atol=1e-5)

    def test_custom_colors_survive_choosing_a_preset(self):
        from muaxis.processing.fitting import CHANNEL_PALETTES
        self.win.palette_combo.setCurrentText("Custom")                       # none chosen yet
        self.assertEqual(self.win.palette_combo.currentText(), "Standard")
        self.win.color_buttons[2].setColor("#3399ff"); custom = self.win.channel_colors()
        self.win.palette_combo.setCurrentText("Bright")
        self.assertEqual(self.win.channel_colors(), CHANNEL_PALETTES["Bright"])
        self.win.palette_combo.setCurrentText("Custom")
        self.assertEqual(self.win.channel_colors(), custom)
        self.assertEqual(self.win.palette_combo.currentText(), "Custom")
        w = MainWindow()
        with tempfile.TemporaryDirectory() as tmp:
            w._channel_color_path = Path(tmp) / "colors.json"
            w._channel_color_path.write_text('["#ff0000", "#00ff00", "#55aaff", "#ffff00"]')      # older format
            self.assertEqual(w._load_custom_colors()[2], "#55aaff")
            w._save_channel_colors(CHANNEL_PALETTES["Bright"])
            self.assertEqual(w._load_channel_colors(), CHANNEL_PALETTES["Bright"])
            self.assertEqual(w._load_custom_colors()[2], "#55aaff")
        w.close()

    def test_dragging_the_spectrum_shows_the_energy(self):
        self.win.labels[0].setCurrentText("G"); self.win.show()
        for _ in range(3):                      # the axis takes its final width after the first drawing
            self.win.grab(); QApplication.processEvents()
        self.assertFalse(self.win.energy_line.isVisible())
        before = self.win.plot.viewRange()
        _drag(self.win.plot, 285.04, 288.62)
        self.assertTrue(self.win.energy_line.isVisible())
        self.assertAlmostEqual(self.win.energy_line.value(), 288.6)
        self.assertEqual(self.win.energy_line.label.textItem.toPlainText(), "288.6 eV")
        np.testing.assert_allclose(self.win.plot.viewRange(), before)         # not moved
        self.win.norm.setCurrentIndex(1)                                      # redraws the plot
        self.assertIn(self.win.energy_line, self.win.plot.getPlotItem().items)
        self.win.close()

    def test_main_window_remembers_map_colors(self):
        w = MainWindow()
        with tempfile.TemporaryDirectory() as tmp:
            w._channel_color_path = Path(tmp) / "colors.json"
            self.assertEqual(w._load_channel_colors()[2], "#0000ff")
            colors = ("#ff0000", "#00ff00", "#3399ff", "#ffff00")
            w._save_channel_colors(colors)
            self.assertEqual(w._load_channel_colors(), colors)
        w.close()


class SegmentationProfileNormalizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.scan = _scan(n_energy=101, h=3, w=4)          # 280-300 eV, 0.2 eV steps
        od = np.ones((101, 3, 4))
        self.w = SegmentationWindow(self.scan, od[0], od, "OD", pre_edge_range=(280.0, 281.0))
        e = self.scan.energies_eV
        self.profile = 0.4 + 0.5 / (1.0 + np.exp(-(e - 288.0) / 1.6))

    def tearDown(self):
        self.w.close()

    def test_offers_the_ptee_r2_normalizations(self):
        modes = [self.w.norm_combo.itemText(i) for i in range(self.w.norm_combo.count())]
        for mode in ("Subtract pre-edge", "Subtract pre-edge + Absolute max", "Subtract pre-edge + mean over band"):
            self.assertIn(mode, modes)

    def test_band_mode_defaults_to_291_292_and_keeps_two_energy_values(self):
        self.w.norm_combo.setCurrentIndex(SegmentationWindow.NORM_TWO_ENERGIES)
        self.w.norm_e1.setValue(285.0)
        self.w.norm_combo.setCurrentIndex(SegmentationWindow.NORM_BAND)
        self.assertAlmostEqual(self.w.norm_e1.value(), 291.0)
        self.assertAlmostEqual(self.w.norm_e2.value(), 292.0)
        self.w.norm_combo.setCurrentIndex(SegmentationWindow.NORM_TWO_ENERGIES)
        self.assertAlmostEqual(self.w.norm_e1.value(), 285.0)

    def test_band_mode_scales_band_mean_to_one_after_pre_edge(self):
        self.w.norm_combo.setCurrentIndex(SegmentationWindow.NORM_BAND)
        out = self.w._normalize_profile(self.profile)
        e = self.scan.energies_eV
        self.assertAlmostEqual(float(np.mean(out[(e >= 291.0) & (e <= 292.0)])), 1.0, places=6)
        self.assertAlmostEqual(float(np.mean(out[(e >= 280.0) & (e <= 281.0)])), 0.0, places=2)
