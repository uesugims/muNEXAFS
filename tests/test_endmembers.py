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
from muaxis.processing.endmembers import (CLUSTER_RULES, NORMALIZATIONS, ExtractionSettings, extract_matrix,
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
        for _ in range(3): wizard.next()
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
        wizard.settings_page.primary.setValue(283.0); wizard.next()
        self.assertFalse(wizard.primary_page.isComplete())
        self.assertIn("no cluster", wizard.primary_page.status.text())

    def test_main_window_opens_the_wizard_only_without_endmembers_and_keeps_them(self):
        from types import SimpleNamespace
        w = MainWindow()
        with patch.object(w, "_persist_scan_session"), patch.object(w, "_pre_edge_range", return_value=(280.0, 281.0)):
            w.scan = SimpleNamespace(energies_eV=self.e); w._od_result = SimpleNamespace(optical_density=self.od)
            w.open_fitting_window(); first = w._fitting_windows[-1]
            self.assertIsNotNone(first.wizard)
            first.wizard.restart()
            for _ in range(3): first.wizard.next()
            first.wizard.accept()
            self.assertEqual(len(w._segmentation_config["saved_groups"]), 3)
            w.open_fitting_window()
            self.assertIsNone(w._fitting_windows[-1].wizard)
            for viewer in list(w._fitting_windows): viewer.close()
        w.scan = None; w._od_result = None; w.close()


if __name__ == "__main__":
    unittest.main()
