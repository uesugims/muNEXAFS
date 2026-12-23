"""Every analysis must use the registered stack once there is one."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication
from scipy.ndimage import gaussian_filter, shift

from muaxis.gui.fitting_window import _blurred
from muaxis.gui.main_window import MainWindow
from muaxis.io.stxm import FrameMetadata, ScanHeader, ScanStack
from muaxis.palettes import PEAK_ENERGY_LEVELS
from muaxis.processing.premap import peak_map
from muaxis.processing.registration import apply_shifts, register_translation_stack
from muaxis.report_data import build_report_payload


def drifting_stack():
    """Energies and an OD stack of one structure that drifts by up to 3 pixels."""
    e = np.concatenate([np.arange(280.0, 284.0, 0.5), np.arange(284.0, 296.0, 0.25)])
    image = gaussian_filter(np.random.default_rng(1).random((48, 48)), 0.7, mode="wrap"); image = (image - image.min()) / np.ptp(image)
    spectrum = 0.2 + 1 / (1 + np.exp(-(e - 287.5) * 3)) + 0.8 * np.exp(-((e - 288.6) / 0.4) ** 2)
    drift = np.linspace(0, 3, len(e))
    return e, np.stack([shift(image * s, (d, -d / 2), order=1, mode="grid-wrap") for s, d in zip(spectrum, drift)])


class RegisteredInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.e, cls.od = drifting_stack()
        cls.registration = register_translation_stack(cls.od)

    def setUp(self):
        self.w = w = MainWindow(); self.addCleanup(w.close)
        patcher = patch.object(w, "_persist_scan_session"); patcher.start(); self.addCleanup(patcher.stop)
        w.scan = self._scan(Path("/data/UV_1.hdr"))

    def _scan(self, path):
        frames = tuple(FrameMetadata(i + 1, e, None, None, None, None) for i, e in enumerate(self.e))
        header = ScanHeader(path, "syn", None, self.e, np.arange(48.0), np.arange(48.0), frames)
        return ScanStack(header, tuple(Path(f"/data/f{i}.xim") for i in range(len(self.e))), np.exp(-self.od), None, None)

    def _open_all(self):
        w = self.w; w.open_premap_window(); w.open_segmentation_window(); w.open_multivariate_window()
        w._segmentation_config = {"saved_groups": {"old": {"cluster_ids": [1], "profiles": [self.od.mean(axis=(1, 2)).tolist()]}}}
        w.open_fitting_window()
        return [w._premap_windows[-1].stack, w._segmentation_windows[-1].od_stack, w._segmentation_windows[-1].layer_data["OD"],
                w._multivariate_windows[-1].stack, w._fitting_windows[-1].od_stack]

    def test_apply_shifts_repeats_the_registration(self):
        np.testing.assert_allclose(apply_shifts(self.od, self.registration.shifts_xy), self.registration.registered, equal_nan=True)
        self.assertGreater(np.abs(self.registration.shifts_xy).max(), 2)
        with self.assertRaises(ValueError):
            apply_shifts(self.od, self.registration.shifts_xy[:-1])

    def test_all_windows_and_layers_use_the_registered_stack(self):
        w = self.w; w._set_od_result(SimpleNamespace(optical_density=self.od, i0=np.ones(len(self.e))))
        for stack in self._open_all():
            np.testing.assert_array_equal(stack, self.od)
        self.assertIn("not registered", w._fitting_windows[-1].input_label.text())
        w._set_registration_result(self.registration, auto_premap=True, source=self.od)
        self.assertFalse(w._fitting_windows or w._segmentation_windows or w._premap_windows or w._multivariate_windows)
        registered = self.registration.registered
        for stack in self._open_all():
            np.testing.assert_array_equal(stack, registered)
        fitting = w._fitting_windows[-1]; fitting.labels[0].setCurrentText("old")
        self.assertIn("Registered OD", fitting.input_label.text()); self.assertIn("extract again: old", fitting.input_label.text())
        self.assertIn("Registered OD", w._segmentation_windows[-1].windowTitle())
        w._premap_windows[-1].create_maps()                           # maps made again by the user
        np.testing.assert_array_equal(w._premap_maps["Peak map (OD)"],
                                      peak_map(registered, self.e, tuple(w._premap_config["post_edge_range"])))
        self.assertEqual(w._premap_config["input_source"], "Registered OD")
        for name in ("Peak map (OD)", "Net absorption map (OD)"):
            w.layer_list.setCurrentItem(next(w.layer_list.item(i) for i in range(w.layer_list.count()) if w.layer_list.item(i).text() == name))
            self.assertIs(w._selected_layer_stack(), registered)
        payload = build_report_payload(w)
        layer = next(l for l in payload["layers"] if l["name"] == "Peak map (OD)")
        self.assertEqual(layer["parameters"]["input_source"], "Registered OD")
        np.testing.assert_allclose(layer["profiles"][0]["values"], np.nanmean(registered, axis=(1, 2)))
        self.assertNotIn("shifts_xy", next(l for l in payload["layers"] if l["name"] == "Registered OD")["parameters"])

    def test_new_od_is_aligned_with_the_known_shifts(self):
        w = self.w; w._set_registration_result(self.registration, auto_premap=True)
        self.assertEqual(w._premap_config["input_source"], "Registered transmission")
        w._set_od_result(SimpleNamespace(optical_density=self.od, i0=np.ones(len(self.e))))
        np.testing.assert_allclose(w._base_stack()[0], self.registration.registered, equal_nan=True)
        names = [w.layer_list.item(i).text() for i in range(w.layer_list.count())]
        self.assertIn("Registered OD", names); self.assertFalse([n for n in names if n != "Transmission (raw)" and "ransmission" in n])
        self.assertEqual(w._premap_config["input_source"], "Registered OD")

    def test_reopened_session_uses_the_registered_stack(self):
        w = self.w; i0 = np.ones(len(self.e))
        with tempfile.TemporaryDirectory() as folder:
            w.scan = self._scan(Path(folder) / "UV_1.hdr")
            registration = {"reference_index": 0, "upsample_factor": 10, "reference_mode": "fixed"}
            premap = {"pre_edge_range": [280.0, 283.5], "post_edge_range": [284.0, 295.75], "source": "OD",
                      "denoised_stack": self.od.tolist(), "multivariate": {"method": "SVD (uncentered)", "components": 2, "clip_negative": True}}
            for saved in (registration, {**registration, "shifts_xy": self.registration.shifts_xy.tolist()}):
                for maps in (premap, {k: v for k, v in premap.items() if k not in ("denoised_stack", "multivariate")}):
                    w._reset_analysis_state()
                    w.scan.header.path.with_suffix(".muaxis.json").write_text(json.dumps({"scan": str(w.scan.header.path), "od": {"i0": i0.tolist()}, "registration": saved, "premap": maps}))
                    w._restore_scan_session(w.scan.header.path)
                    np.testing.assert_allclose(w._registered_stack, self.registration.registered, atol=1e-9, equal_nan=True)
                    stack = w._analysis_input()[0]
                    if "denoised_stack" in maps:                       # repeated from the registered stack
                        inside = np.isfinite(self.registration.registered).all(axis=0)
                        self.assertLess(np.abs(stack - self.registration.registered)[:, inside].mean(), 0.05)
                        self.assertGreater(np.nanmax(np.abs(stack - self.od)), 0.1)
                    np.testing.assert_array_equal(w._premap_maps["Peak map (OD)"], peak_map(stack, self.e, (284.0, 295.75)))

    def test_blur_does_not_spread_missing_edges(self):
        data = self.registration.registered; blurred = _blurred(data, 0.7)
        np.testing.assert_array_equal(np.isnan(blurred), np.isnan(data))
        np.testing.assert_allclose(_blurred(np.where(np.isnan(data), 1.0, 1.0), 0.7), 1.0)

    def test_wizard_shows_the_peak_map_colors(self):
        w = self.w; w._set_od_result(SimpleNamespace(optical_density=self.od, i0=np.ones(len(self.e))))
        w._set_registration_result(self.registration, auto_premap=True, source=self.od); w.open_fitting_window()
        wizard = w._fitting_windows[-1].wizard; self.assertIn("Registered OD", wizard.windowTitle())
        wizard.restart(); wizard.next(); wizard.next(); page = wizard.primary_page
        self.assertEqual(tuple(page.image.levels), PEAK_ENERGY_LEVELS)
        page.clusters_check.setChecked(False); self.assertFalse(page.overlay.isVisible())


if __name__ == "__main__":
    unittest.main()
