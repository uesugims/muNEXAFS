"""Rule-based endmember extraction and its wizard."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtWidgets import QApplication

from muaxis.gui.fitting_window import FittingWindow
from muaxis.gui.main_window import MainWindow
from muaxis.processing.endmembers import (NoClusterError, CLUSTER_RULES, NORMALIZATIONS, ExtractionSettings, extract_matrix,
                                          extract_primary, extract_secondary, histogram_threshold,
                                          normalize_spectrum)


def _sample():
    """Matrix with two 288.6 eV clusters (one richer), one 285 eV cluster and noise."""
    e = np.round(np.arange(280.0, 300.05, 0.1), 2)
    base = 0.2 + 0.6 / (1 + np.exp(-(e - 288.0) / 1.0)) + 0.002 * (e - 280)
    peak = lambda c, h: h * np.exp(-0.5 * ((e - c) / 0.4) ** 2)
    thickness = np.random.default_rng(1).uniform(0.9, 1.1, (40, 40))
    od = base[:, None, None] * thickness
    od[:, 2:8, 2:8] = (base + peak(288.6, 1.0))[:, None, None] * 1.5     # thick, weaker peak
    od[:, 20:26, 2:8] = (base + peak(288.6, 2.0))[:, None, None] * 0.5   # thin, stronger peak
    od[:, 10:16, 25:31] = (base + peak(285.0, 2.0))[:, None, None]
    od[:, 35, 35] = base + peak(288.6, 9.0)                              # isolated pixel
    return e, od + np.random.default_rng(0).normal(0, 0.003, od.shape), base


SETTINGS = ExtractionSettings(pre_edge_range=(280.0, 281.0))


class ExtractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e, cls.od, cls.base = _sample()

    def test_primary_is_the_cluster_with_the_highest_normalized_peak(self):
        member = extract_primary(self.od, self.e, SETTINGS)
        expected = np.zeros((40, 40), bool); expected[20:26, 2:8] = True
        np.testing.assert_array_equal(member.region, expected)
        np.testing.assert_allclose(member.spectrum, self.od[:, expected].mean(axis=1))
        self.assertEqual(member.parameters["candidate_clusters"], 2)     # the lone pixel is dropped

    def test_mean_rule_averages_every_cluster(self):
        member = extract_primary(self.od, self.e, replace(SETTINGS, cluster_rule=CLUSTER_RULES[1]))
        self.assertEqual(int(member.region.sum()), 72)

    def test_secondary_and_matrix(self):
        first = extract_primary(self.od, self.e, SETTINGS)
        second = extract_secondary(self.od, self.e, SETTINGS)
        expected = np.zeros((40, 40), bool); expected[10:16, 25:31] = True
        np.testing.assert_array_equal(second.region, expected)
        matrix = extract_matrix(self.od, self.e, SETTINGS, [first, second])
        self.assertFalse((matrix.region & ((first.clusters > 0) | (second.clusters > 0))).any())
        np.testing.assert_allclose(normalize_spectrum(matrix.spectrum, self.e, SETTINGS),
                                   normalize_spectrum(self.base, self.e, SETTINGS), atol=0.02)

    def test_maximum_area_excludes_the_empty_area_outside_the_sample(self):
        # Outside the sample OD is ~0, so its normalized spectrum is only noise.
        od = self.od.copy()
        od[:, :, 32:] = np.random.default_rng(3).normal(0, 0.002, (len(self.e), 40, 8))
        frame = int(np.argmin(np.abs(self.e - 285.0)))
        od[frame, :, 32:] += 3.0                                         # artifact at the target peak
        outside = np.zeros((40, 40), bool); outside[:, 32:] = True
        wrong = extract_secondary(od, self.e, SETTINGS)
        np.testing.assert_array_equal(wrong.region, outside)
        limited = replace(SETTINGS, secondary_max_area=100)
        member = extract_secondary(od, self.e, limited)
        expected = np.zeros((40, 40), bool); expected[10:16, 25:31] = True
        np.testing.assert_array_equal(member.region, expected)
        np.testing.assert_array_equal(member.excluded, outside)
        self.assertEqual(member.parameters["maximum_area_pixels"], 100)
        self.assertEqual(member.parameters["excluded_cluster_areas"], [320])
        matrix = extract_matrix(od, self.e, limited, [member])
        self.assertFalse((matrix.region & outside).any())
        # The limit is inclusive, and a limit below every cluster is reported.
        self.assertEqual(extract_secondary(od, self.e, replace(SETTINGS, secondary_max_area=36)).candidate_areas, (36,))
        with self.assertRaisesRegex(ValueError, "Raise the maximum"):
            extract_secondary(od, self.e, replace(SETTINGS, secondary_max_area=35))

    def test_lower_ranked_candidates_and_the_record_of_skipped_ones(self):
        member = extract_primary(self.od, self.e, replace(SETTINGS, primary_rank=2))
        expected = np.zeros((40, 40), bool); expected[2:8, 2:8] = True
        np.testing.assert_array_equal(member.region, expected)
        self.assertEqual((member.candidate_count, member.parameters["candidate_rank"]), (2, 2))
        skipped, = member.parameters["skipped_candidates"]
        self.assertEqual((skipped["area_pixels"], skipped["center_row_column"]), (36, [22.5, 4.5]))
        self.assertGreater(skipped["normalized_OD"], member.parameters["selected_cluster"]["normalized_OD"])
        self.assertEqual(member.parameters["wizard_settings"]["primary_rank"], 2)
        with self.assertRaisesRegex(ValueError, "candidate 3 does not exist"):
            extract_primary(self.od, self.e, replace(SETTINGS, primary_rank=3))

    def test_threshold_uses_the_clipped_whole_image(self):
        # Pixels scattered around zero pile up at zero, which is the reference mode.
        r = np.random.default_rng(5); image = np.where(np.arange(100) < 40, r.normal(0, .05, (100, 100)), r.normal(.1, .02, (100, 100)))
        e = np.array([280.0, 285.0, 291.0, 292.0]); od = np.stack([np.zeros_like(image), image, np.ones_like(image), np.ones_like(image)])
        s = replace(SETTINGS, pre_edge_range=(280.0, 280.0), secondary_min_area=1)
        plain = extract_secondary(od, e, s); expected = histogram_threshold(np.maximum(image, 0))
        self.assertLess(expected[1], 0.01); self.assertEqual(plain.threshold[0], expected[0])
        # Neither the sample area nor the minimum signal moves the threshold.
        for changed in (replace(s, sample_area=(40, 0, 60, 100)), replace(s, minimum_signal=0.95)):
            member = extract_secondary(od, e, changed)
            self.assertEqual(member.threshold, plain.threshold)
            self.assertLess((member.clusters > 0).sum(), (plain.clusters > 0).sum() + 1)

    def test_only_the_sample_area_is_used(self):
        area = (0, 0, 20, 18)                                                      # x, y, width, height
        s = replace(SETTINGS, sample_area=area); inside = np.zeros((40, 40), bool); inside[:18, :20] = True
        first = extract_primary(self.od, self.e, s)
        expected = np.zeros((40, 40), bool); expected[2:8, 2:8] = True              # the richer cluster is outside
        np.testing.assert_array_equal(first.region, expected)
        self.assertFalse(extract_matrix(self.od, self.e, s, [first]).region[~inside].any())
        second = extract_secondary(self.od, self.e, replace(s, sample_area=(20, 5, 20, 20)))
        self.assertEqual(second.parameters["wizard_settings"]["sample_area"], [20, 5, 20, 20])
        whole = extract_secondary(self.od, self.e, SETTINGS); self.assertEqual(second.threshold, whole.threshold)
        window = np.zeros((40, 40), bool); window[5:25, 20:40] = True
        self.assertFalse((second.clusters > 0)[~window].any())
        with self.assertRaisesRegex(ValueError, "no valid pixel"):
            extract_primary(self.od, self.e, replace(SETTINGS, sample_area=(50, 50, 5, 5)))

    def test_clusters_touching_the_sample_area_edge_are_not_candidates(self):
        # The richest cluster occupies rows 20-25 and columns 2-7.
        cut = replace(SETTINGS, sample_area=(4, 0, 30, 38)); on = replace(cut, exclude_area_edge=True)
        self.assertEqual(int(extract_primary(self.od, self.e, cut).region.sum()), 24)          # a fragment
        other = replace(SETTINGS, sample_area=(1, 0, 36, 25), exclude_area_edge=True)          # cuts only the richest one
        member = extract_primary(self.od, self.e, other)
        expected = np.zeros((40, 40), bool); expected[2:8, 2:8] = True
        np.testing.assert_array_equal(member.region, expected)
        self.assertEqual((member.edge_areas, member.parameters["excluded_at_sample_area_edge"]), ((30,), [30]))
        self.assertEqual(member.parameters["excluded_cluster_areas"], []); self.assertEqual(int(member.excluded.sum()), 30)
        second = extract_secondary(self.od, self.e, other)
        self.assertFalse((extract_matrix(self.od, self.e, other, [member, second]).region & member.excluded).any())
        # Reaching the outermost row is touching; one row further inside is not.
        for height, count in ((26, 1), (27, 2)):
            s = replace(other, sample_area=(1, 0, 36, height))
            self.assertEqual(extract_primary(self.od, self.e, s).parameters["candidate_clusters"], count)
        with self.assertRaisesRegex(ValueError, "touches the edge"):
            extract_primary(self.od, self.e, on)
        whole = replace(SETTINGS, exclude_area_edge=True)                                      # no area, no edge
        np.testing.assert_array_equal(extract_primary(self.od, self.e, whole).region, extract_primary(self.od, self.e, SETTINGS).region)

    def test_low_signal_pixels_are_left_out_of_every_step(self):
        from muaxis.processing.premap import peak_map, signal_range
        od = self.od.copy(); outside = np.zeros((40, 40), bool); outside[:, 32:] = True
        od[:, :, 32:] = np.random.default_rng(3).normal(0, 0.01, (len(self.e), 40, 8))
        self.assertLess(signal_range(od)[outside].max(), 0.2); self.assertGreater(signal_range(od)[~outside].min(), 0.2)
        peaks = peak_map(od, self.e, (284.0, 300.0), minimum_signal=0.2)
        np.testing.assert_array_equal(np.isnan(peaks), outside)
        self.assertTrue(np.isfinite(peak_map(od, self.e, (284.0, 300.0))).all())     # off by default
        s = replace(SETTINGS, minimum_signal=0.2, primary_min_area=1)
        first, second = extract_primary(od, self.e, s), extract_secondary(od, self.e, s)
        matrix = extract_matrix(od, self.e, s, [first, second])
        for member in (first, second, matrix):
            self.assertFalse(((member.clusters > 0) & outside).any())
        self.assertEqual(first.parameters["wizard_settings"]["minimum_signal"], 0.2)
        with self.assertRaisesRegex(ValueError, "above the minimum signal"):
            extract_primary(od, self.e, replace(SETTINGS, minimum_signal=50.0))

    def test_histogram_threshold_is_midway_to_the_first_empty_value(self):
        image = np.concatenate([np.zeros(50), np.full(5, 1.0), [256.0]])
        threshold, mode, zero = histogram_threshold(image)
        self.assertEqual((mode, zero), (0.5, 2.5)); self.assertEqual(threshold, 1.5)
        with self.assertRaises(ValueError):
            histogram_threshold(np.ones(10))

    def test_same_settings_give_identical_spectra(self):
        for extract in (extract_primary, extract_secondary):
            np.testing.assert_array_equal(extract(self.od, self.e, SETTINGS).spectrum,
                                          extract(self.od, self.e, SETTINGS).spectrum)

    def test_unusable_settings_are_reported(self):
        with self.assertRaisesRegex(ValueError, "outside the measured range"):
            extract_primary(self.od, self.e, replace(SETTINGS, primary_eV=320.0))
        with self.assertRaisesRegex(ValueError, "no cluster"):
            extract_primary(self.od, self.e, replace(SETTINGS, primary_eV=283.0))
        with self.assertRaisesRegex(ValueError, "normalization band"):
            extract_primary(self.od, self.e, replace(SETTINGS, band=(310.0, 311.0)))


class WizardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.e, cls.od, _ = _sample()

    def setUp(self):
        self.win = FittingWindow(self.e, self.od, {}, pre_edge_range=(280.0, 281.0))
        self.saved = []; self.win.endmembersReady.connect(self.saved.append)

    def tearDown(self):
        if self.win.wizard is not None: self.win.wizard.close()
        self.win.close()

    def _finish(self):
        self.win.open_wizard(); wizard = self.win.wizard; wizard.restart()
        for _ in range(4): wizard.next()
        wizard.accept()
        return wizard

    def test_finish_registers_endmembers_and_the_map_runs(self):
        self._finish()
        self.assertEqual(list(self.saved[0]), ["PTEE 288.6 eV", "PTEE 285 eV", "PTEE matrix"])
        json.dumps(self.saved[0])
        self.assertEqual([c.currentText() for c in self.win.labels],
                         ["PTEE 285 eV", "None", "PTEE matrix", "PTEE 288.6 eV"])
        self.assertEqual(self.win.norm.currentText(), NORMALIZATIONS[3])
        self.assertEqual(self.win._norm_band(), (291.0, 292.0))
        self.win.single_phase_check.setChecked(True); self.win.run_fit()
        winner = np.nanargmax(np.where(np.isfinite(self.win.result.r2), self.win.result.r2, -np.inf), axis=0)
        self.assertEqual((winner[23, 5], winner[13, 28], winner[30, 20]), (3, 0, 2))

    def test_wizard_and_mapping_normalize_identically(self):
        for mode in NORMALIZATIONS:
            self.win.open_wizard(); self.win.wizard.settings_page.normalization.setCurrentText(mode)
            settings = self.win.wizard.settings(); self._finish()
            self.assertEqual(self.win.norm.currentText(), mode)
            raw = self.win._selected_refs()[3]
            np.testing.assert_allclose(self.win._display_refs()[3], normalize_spectrum(raw, self.e, settings))
            self.win.wizard.close()

    def test_second_run_does_not_overwrite_the_first(self):
        self._finish(); self._finish()
        self.assertIn("PTEE 288.6 eV (2)", self.saved[1])
        self.assertIn("PTEE 288.6 eV", self.win.groups)

    def test_a_failed_step_blocks_next(self):
        self.win.open_wizard(); wizard = self.win.wizard
        wizard.settings_page.primary.setValue(310.0); wizard.next(); wizard.next()
        self.assertFalse(wizard.primary_page.isComplete())
        self.assertIn("outside the measured range", wizard.primary_page.status.text())
        wizard.next(); wizard.next()                                               # even if forced past the disabled button
        self.assertFalse(wizard.review_page.isComplete()); self.assertIn("missing", wizard.review_page.status.text())

    def test_a_peak_without_cluster_is_skipped(self):
        self._finish(); self.assertNotEqual(self.win.labels[3].currentText(), "None")       # Y is in use
        for primary, secondary, channels in ((True, False, "RB"), (False, True, "YB")):
            self.win.open_wizard(); wizard = self.win.wizard; wizard.restart(); wizard.next(); wizard.next()
            page = wizard.primary_page; page.min_area.setValue(500 if primary else 10)
            self.assertTrue(page.isComplete()); self.assertEqual("becomes None" in page.status.text(), primary)
            wizard.next(); wizard.secondary_page.min_area.setValue(500 if secondary else 10); wizard.next()
            review = wizard.review_page; self.assertTrue(review.isComplete()); self.assertIn("None — no cluster", review.status.text())
            self.assertEqual([c for c, _ in review.members], list(channels)); wizard.accept()
            used = {c: combo.currentText() for c, combo in zip("RGBY", self.win.labels)}
            self.assertEqual({c for c, name in used.items() if name != "None"}, set(channels))
            self.assertEqual(self.win.groups[used["B"]]["analysis_parameters"]["peaks_without_endmember_eV"], [288.6 if primary else 285.0])
            self.win.run_fit(); self.assertIsNotNone(self.win.result)
        # Nothing at either peak: there is nothing to register.
        self.win.open_wizard(); wizard = self.win.wizard; wizard.restart(); wizard.next(); wizard.next()
        wizard.primary_page.min_area.setValue(500); wizard.next(); wizard.secondary_page.min_area.setValue(500); wizard.next()
        self.assertFalse(wizard.review_page.isComplete())

    def test_clusters_left_out_are_not_matrix_even_without_an_endmember(self):
        s = replace(SETTINGS, secondary_max_area=20, matrix_min_eV=280.0)
        first = extract_primary(self.od, self.e, s)
        with self.assertRaises(NoClusterError) as caught:
            extract_secondary(self.od, self.e, s)
        excluded = caught.exception.excluded; self.assertEqual(int(excluded.sum()), 36)
        self.assertTrue((extract_matrix(self.od, self.e, s, [first]).region & excluded).any())
        self.assertFalse((extract_matrix(self.od, self.e, s, [first], [excluded]).region & excluded).any())

    def test_sample_area_page(self):
        self.win.open_wizard(); wizard = self.win.wizard; page = wizard.area_page
        self.assertIsNone(wizard.settings().sample_area)                           # whole image by default
        self.assertTrue(wizard.settings().exclude_area_edge); page.edge_check.setChecked(False); self.assertFalse(wizard.settings().exclude_area_edge)
        page.edge_check.setChecked(True)
        page.roi.setPos((3, 1)); page.roi.setSize((30, 35))
        self.assertEqual(wizard.settings().sample_area, (3, 1, 30, 35))
        page.boxes[0].setValue(20)                                                 # clamped to the image
        self.assertEqual(page.area(), (20, 1, 20, 35)); self.assertEqual(page.roi.size().x(), 20)
        page.set_area((0, 0, 38, 39)); page.signal.setValue(0.3); self.assertIn("left out", page.signal_label.text()); wizard.restart()
        for _ in range(4): wizard.next()
        wizard.accept(); wizard.close()
        self.win.open_wizard()                                                     # offered again next time
        self.assertEqual(self.win.wizard.area_page.area(), (0, 0, 38, 39)); self.assertEqual(self.win.wizard.settings().minimum_signal, 0.3)

    def test_histogram_shows_mode_threshold_and_first_zero(self):
        import pyqtgraph as pg
        self.win.open_wizard(); wizard = self.win.wizard; wizard.restart()
        for _ in range(3): wizard.next()
        page = wizard.secondary_page; p = page.member.parameters
        lines = sorted(i.value() for i in page.histogram.getPlotItem().items if isinstance(i, pg.InfiniteLine))
        np.testing.assert_allclose(lines, [p["histogram_mode"], p["threshold"][0], p["histogram_first_empty"]])

    def test_next_candidate_buttons(self):
        self.win.open_wizard(); wizard = self.win.wizard; wizard.restart(); wizard.next(); wizard.next(); page = wizard.primary_page
        self.assertFalse(page.previous_button.isEnabled()); first = page.member.region
        page.next_button.click()
        self.assertEqual(page.rank_label.text(), "Candidate 2 of 2"); self.assertFalse(page.next_button.isEnabled())
        self.assertFalse((page.member.region & first).any())
        wizard.next(); wizard.back(); wizard.next(); wizard.back()       # moving between pages keeps the choice
        self.assertEqual(page.rank, 2)
        wizard.next(); wizard.next(); wizard.accept()
        saved = self.saved[0]["PTEE 288.6 eV"]["analysis_parameters"]
        self.assertEqual((saved["candidate_rank"], len(saved["skipped_candidates"])), (2, 1)); json.dumps(saved)
        wizard.restart(); wizard.next(); wizard.next(); self.assertEqual(page.rank, 2)
        page.min_area.setValue(5); self.assertEqual(page.rank, 1)         # new ranking
        wizard.settings_page.rule.setCurrentText(CLUSTER_RULES[1]); page.recalculate()
        self.assertFalse(page.next_button.isEnabled())

    def test_od_overlay_changes_only_the_display(self):
        self._finish(); self.win.run_fit(); before = self.win.result.rgb_y.copy(); item = self.win.map.getImageItem()
        self.assertTrue(self.win.overlay_check.isChecked()); self.assertTrue(self.win.od_background.isVisible())      # defaults
        self.assertEqual(item.opacity(), 1.0); self.assertAlmostEqual(self.win.od_background.opacity(), 0.3)
        self.win.opacity_slider.setValue(40)
        self.assertTrue(self.win.od_background.isVisible()); self.assertAlmostEqual(item.opacity(), 0.4)
        self.assertLess(self.win.od_background.zValue(), item.zValue())
        self.win.od_brightness_slider.setValue(30)
        self.assertAlmostEqual(self.win.od_background.opacity(), 0.3); self.assertAlmostEqual(item.opacity(), 0.4)
        np.testing.assert_allclose(self.win.od_background.image, self.od.mean(axis=0))
        self.assertEqual(self.win.od_background.boundingRect(), item.boundingRect())
        self.win.run_fit(); self.assertAlmostEqual(item.opacity(), 0.4)     # kept after a new run
        np.testing.assert_array_equal(self.win.result.rgb_y, before)
        self.win.overlay_check.setChecked(False)
        self.assertFalse(self.win.od_background.isVisible()); self.assertEqual(item.opacity(), 1.0)

    def test_png_is_saved_as_shown(self):
        import tempfile
        from pathlib import Path
        from PIL import Image
        self.assertFalse(self.win.save_png.isEnabled()); self._finish(); self.win.run_fit(); self.assertTrue(self.win.save_png.isEnabled())
        self.win.overlay_check.setChecked(False)
        rgba = self.win.result.rgb_y.astype(float); alpha = rgba[..., 3:]
        with tempfile.TemporaryDirectory() as folder:
            self.win.image_path = Path(folder) / "scan_PTEE-R2.png"
            def saved(answer=None):
                with patch("muaxis.gui.fitting_window.QFileDialog.getSaveFileName", side_effect=lambda *a: (answer or a[2], "")):
                    self.win.save_shown_png()
                return {f.name for f in Path(folder).iterdir()}
            def pixels(name):
                image = np.asarray(Image.open(Path(folder) / name).convert("RGB"), float)
                self.assertEqual(image.shape, (1000, 1000, 3))                    # 40 x 40 pixels, 25 times
                np.testing.assert_array_equal(image, np.repeat(np.repeat(image[::25, ::25], 25, 0), 25, 1))
                return image[12::25, 12::25] / 255
            self.assertEqual(saved(), {"scan_PTEE-R2.png"})
            np.testing.assert_allclose(pixels("scan_PTEE-R2.png"), rgba[..., :3] * alpha, atol=0.02)
            self.win.overlay_check.setChecked(True); self.win.opacity_slider.setValue(40); self.win.od_brightness_slider.setValue(30)
            self.assertIn("scan_PTEE-R2_on_OD.png", saved())
            low, high = self.win.od_background.levels
            od = np.clip((self.od.mean(axis=0) - low) / (high - low), 0, 1)[..., None] * 0.3
            np.testing.assert_allclose(pixels("scan_PTEE-R2_on_OD.png"), rgba[..., :3] * alpha * 0.4 + od * (1 - alpha * 0.4), atol=0.03)
            before = (Path(folder) / "scan_PTEE-R2.png").read_bytes()
            saved(str(Path(folder) / "scan_PTEE-R2")); self.assertIn("already exists", self.win.status.text())
            self.assertEqual((Path(folder) / "scan_PTEE-R2.png").read_bytes(), before)

    def test_window_can_be_made_small(self):
        self.win.norm.setCurrentText(NORMALIZATIONS[3]); self.win.show(); self.app.processEvents()
        self.win.resize(700, 450); self.app.processEvents()
        self.assertEqual((self.win.width(), self.win.height()), (700, 450))
        for button in (self.win.run, self.win.save, self.win.save_png):                    # not hidden by scrolling
            self.assertTrue(self.win.rect().contains(button.mapTo(self.win, button.rect().bottomRight())))

    def test_reopening_restores_the_map_its_settings_and_the_wizard(self):
        from muaxis.report_data import result_from_record, result_to_record
        self.win.open_wizard(); wizard = self.win.wizard; wizard.restart()
        wizard.settings_page.band_low.setValue(290.0); wizard.next(); wizard.next()
        wizard.primary_page.min_area.setValue(12); wizard.primary_page.next_button.click()
        wizard.next(); wizard.secondary_page.max_area.setValue(500); wizard.next(); wizard.accept()
        f = self.win; f.floor.setValue(0.8); f.classifier.setCurrentIndex(1); f.single_phase_check.setChecked(True)
        f.blur_radius.setText("0.4"); f.color_buttons[2].setColor("#55aaff"); f.run_fit()
        record = json.loads(json.dumps(result_to_record(f.result, "fitting")))
        groups = json.loads(json.dumps(f.groups)); emitted, colors = [], []
        def reopen(groups, source="OD"):
            new = FittingWindow(self.e, self.od, groups, input_source=source, previous=result_from_record(record, "fitting"))
            new.resultReady.connect(emitted.append); new.channelColorsChanged.connect(colors.append); self.addCleanup(new.close)
            return new
        new = reopen(groups)
        self.assertEqual([c.currentText() for c in new.labels], [c.currentText() for c in f.labels])
        self.assertEqual(new.channel_colors(), f.channel_colors()); self.assertIn("loaded", new.status.text())
        self.assertTrue(new.save_png.isEnabled()); self.assertFalse(new.shown_image().isNull()); self.assertEqual((emitted, colors), ([], []))
        np.testing.assert_allclose(new.result.rgb_y, f.result.rgb_y)
        new.color_buttons[0].setColor("#00ffff"); self.assertIn("Press Run", new.status.text())
        new.color_buttons[0].setColor("#ff0000"); new.run_fit()                               # same conditions, same map
        np.testing.assert_allclose(new.result.rgb_y, f.result.rgb_y); self.assertEqual(new.result.analysis_parameters, f.result.analysis_parameters)
        new.open_wizard(); again = new.wizard; self.addCleanup(again.close)
        self.assertEqual(again.settings(), wizard.settings()); self.assertEqual(again.settings().primary_rank, 2)
        again.restart(); again.next(); again.next(); self.assertEqual(again.primary_page.rank, 2)
        again.primary_page.min_area.setValue(5); self.assertEqual(again.primary_page.rank, 1)
        again.settings_page.reset(); self.assertEqual(again.settings().band, (291.0, 292.0))
        # A run saved before clusters at the edge were left out starts from the first candidate.
        older = json.loads(json.dumps(groups))
        for group in older.values(): group["analysis_parameters"]["wizard_settings"].pop("exclude_area_edge")
        early = reopen(older); early.open_wizard(); self.addCleanup(early.wizard.close)
        self.assertEqual((early.wizard.settings().primary_rank, early.wizard.settings().exclude_area_edge), (1, True))
        other = reopen(groups, "Registered OD"); self.assertIn("made from OD", other.status.text())
        other.open_wizard(); self.addCleanup(other.wizard.close); self.assertEqual(other.wizard.settings().primary_rank, 1)
        kept, record["analysis_parameters"] = record["analysis_parameters"], {}
        self.assertIn("not recorded", reopen(groups).status.text()); record["analysis_parameters"] = kept
        matrix = f.labels[2].currentText(); groups.pop(matrix)
        partly = reopen(groups); self.assertEqual(partly.labels[2].currentText(), "None"); self.assertIn(matrix, partly.status.text())

    def test_maximum_size_control(self):
        self.win.open_wizard(); wizard = self.win.wizard; wizard.restart(); wizard.next(); wizard.next()
        page = wizard.primary_page
        self.assertIsNone(wizard.settings().primary_max_area)
        page.max_area.setValue(35)
        self.assertIsNone(page.member); self.assertIn("Raise the maximum", page.status.text())
        page.max_area.setValue(36)
        self.assertIsNotNone(page.member); self.assertEqual(wizard.settings().primary_max_area, 36)

    def test_peak_map_minimum_signal_is_kept_in_the_main_window(self):
        from types import SimpleNamespace
        from muaxis.gui.premap_window import PreMapWindow
        scan = SimpleNamespace(energies_eV=self.e); w = MainWindow()
        with patch.object(w, "_persist_scan_session"):
            window = PreMapWindow(scan, self.od, "OD"); window.mapsReady.connect(w._set_premap_maps)
            window.create_maps(); self.assertTrue(np.isfinite(w._premap_maps["Peak map (OD)"]).all())
            window.signal_spin.setValue(0.6); window.create_maps()
            self.assertTrue(np.isnan(w._premap_maps["Peak map (OD)"]).any())
            self.assertEqual((w._premap_config["minimum_signal"], w._minimum_signal()), (0.6, 0.6))
        window.close(); w.close()
        fit = FittingWindow(self.e, self.od, {}, pre_edge_range=(280.0, 281.0), minimum_signal=0.6)
        fit.open_wizard(); self.assertEqual(fit.wizard.settings().minimum_signal, 0.6); fit.wizard.close(); fit.close()

    def test_main_window_opens_the_wizard_only_without_endmembers_and_keeps_them(self):
        from pathlib import Path
        from types import SimpleNamespace
        w = MainWindow()
        with patch.object(w, "_persist_scan_session"), patch.object(w, "_pre_edge_range", return_value=(280.0, 281.0)):
            w.scan = SimpleNamespace(energies_eV=self.e, header=SimpleNamespace(path=Path("/data/UV_1.hdr"))); w._od_result = SimpleNamespace(optical_density=self.od)
            w.open_fitting_window(); first = w._fitting_windows[-1]
            self.assertIsNotNone(first.wizard); self.assertEqual(first.image_path, Path("/data/UV_1_PTEE-R2.png"))
            first.wizard.restart()
            for _ in range(4): first.wizard.next()
            first.wizard.accept()
            self.assertEqual(len(w._segmentation_config["saved_groups"]), 3)
            w.open_fitting_window()
            self.assertIsNone(w._fitting_windows[-1].wizard)
            for viewer in list(w._fitting_windows): viewer.close()
        w.scan = None; w._od_result = None; w.close()


if __name__ == "__main__":
    unittest.main()
