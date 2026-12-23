import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from muaxis.gui.main_window import MainWindow, _map_colormap
from muaxis.palettes import MAP_PALETTES, PEAK_ENERGY, default_display
from muaxis.reporting import _image_array

# Rows of the original color table (row = (eV - 280) / 20 * 255).
KNOWN = {0: (41, 0, 158), 86: (45, 1, 168), 110: (207, 13, 59), 133: (255, 168, 2), 147: (255, 248, 43), 200: (255, 255, 255)}


class PeakEnergyPaletteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_screen_and_report_use_the_original_table(self):
        energies = np.array([[280 + row / 255 * 20 for row in KNOWN] + [np.nan]])
        report = _image_array(energies, {"palette": PEAK_ENERGY, "levels": [280, 300]})[0]
        screen = _map_colormap(PEAK_ENERGY).map((energies[0, :-1] - 280) / 20)[:, :3]
        for i, color in enumerate(KNOWN.values()):
            np.testing.assert_allclose(report[i], color, atol=1); np.testing.assert_allclose(screen[i], color, atol=1)
        np.testing.assert_array_equal(report[-1], (0, 0, 0))                 # left-out pixel

    def test_peak_map_levels_are_fixed_to_the_energies(self):
        w = MainWindow(); peak, net = "Peak map (OD)", "Net absorption map (OD)"
        image = np.linspace(284.0, 296.0, 100).reshape(10, 10)
        with patch.object(w, "_persist_scan_session"):
            w._premap_maps = {peak: image, net: image / 100}
            for name in w._premap_maps:
                w.layer_list.addItem(name)
            def choose(name, palette):
                shown = w._premap_maps[name]; levels = [float(shown.min()), float(shown.max())]
                w.layer_list.setCurrentItem(w.layer_list.findItems(name, Qt.MatchFlag.MatchExactly)[0])
                w._premap_display.setdefault(name, {"palette": "Jet", "levels": levels})
                w.image_view.setImage(shown, levels=w._premap_display[name]["levels"])
                w.map_palette_combo.setCurrentText(palette)
                return w._premap_display[name]
            self.assertEqual(choose(peak, PEAK_ENERGY), {"palette": PEAK_ENERGY, "levels": [280.0, 300.0]})
            np.testing.assert_allclose(w.image_view.getLevels(), (280.0, 300.0))
            w._reset_map_levels(); self.assertEqual(w._premap_display[peak]["levels"], [280.0, 300.0])
            self.assertEqual(choose(peak, "Fire")["levels"], [284.0, 296.0])
            np.testing.assert_allclose(choose(net, PEAK_ENERGY)["levels"], (2.84, 2.96))   # not an energy map
        self.assertEqual([w.map_palette_combo.itemText(i) for i in range(w.map_palette_combo.count())], list(MAP_PALETTES))
        w.close()

    def test_peak_map_uses_the_peak_energy_colors_by_default(self):
        self.assertEqual(default_display("Peak map (OD)"), {"palette": PEAK_ENERGY, "levels": [280.0, 300.0]})
        self.assertEqual(default_display("Net absorption map (OD)"), {"palette": "Jet", "levels": None})
        w = MainWindow(); name = "Peak map (OD)"
        with patch.object(w, "_persist_scan_session"):
            w._premap_maps = {name: np.linspace(284.0, 296.0, 100).reshape(10, 10)}
            w.layer_list.addItem(name); w.layer_list.setCurrentRow(w.layer_list.count() - 1)
            w._reset_map_levels(); self.assertEqual(w._premap_display[name], default_display(name))
        w.close()

    def test_report_is_in_the_file_menu_and_open_is_above_the_recent_scans(self):
        w = MainWindow(); menus = {a.text(): a.menu() for a in w.menuBar().actions()}
        self.assertNotIn("Output", menus); self.assertIn(w.report_action, menus["File"].actions())
        self.assertEqual(w.report_action.text(), "Save report…")
        panel = w.recent_list.parentWidget().layout()
        self.assertEqual(panel.indexOf(w.open_button), 0); self.assertGreater(panel.indexOf(w.recent_list), 0)
        w.close()


if __name__ == "__main__":
    unittest.main()
