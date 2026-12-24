"""RGBY reference-spectrum R² fitting window."""
from __future__ import annotations
from dataclasses import replace
from html import escape
from pathlib import Path
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRect, Qt, Signal
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPushButton, QScrollArea, QSizePolicy, QSlider, QSplitter, QVBoxLayout, QWidget
from scipy.ndimage import gaussian_filter
from ..processing.fitting import CHANNEL_PALETTES, DEFAULT_CHANNEL_COLORS, SpectralFitResult, compose_rgby, spectral_r2_map
from ..report_data import channel_line_color
from .clear_dialog import ClearDialog, group_origin, made_unregistered
from .display_only import DisplayOnlyBanner, disconnect_all
from .energy_drag import EnergyDragViewBox

def resize_to_screen(window: QWidget, width: int, height: int) -> None:
    """Resize to the requested size, or less if the screen is smaller."""
    screen = window.screen()
    if screen is not None:
        area = screen.availableGeometry()
        width, height = min(width, area.width() - 40), min(height, area.height() - 60)  # room for the title bar
    window.resize(width, height)

def _blurred(data: np.ndarray, radius: float) -> np.ndarray:
    """Gaussian blur of every frame.  Missing values (the edges of registered
    frames) stay missing but do not spread to their neighbors."""
    finite = np.isfinite(data)
    if finite.all():
        return gaussian_filter(data, sigma=(0, radius, radius))
    smooth = gaussian_filter(np.where(finite, data, 0.0), sigma=(0, radius, radius))
    weight = gaussian_filter(finite.astype(float), sigma=(0, radius, radius))
    return np.divide(smooth, weight, out=np.full(data.shape, np.nan), where=finite)

# Stands out as the first step, like a selected button.
PRIMARY_BUTTON_STYLE = """
QPushButton { background: #2f7de1; color: white; font-weight: bold; border: 1px solid #1f5fb0; border-radius: 5px; padding: 4px 10px; }
QPushButton:hover { background: #4a90ea; }
QPushButton:pressed { background: #1f5fb0; }
QPushButton:disabled { background: #b8bcc4; border-color: #a5a9b1; color: #f2f2f2; }
"""

CLASSIFIERS = ("R2", "SAM", "LCF")  # in the order of the pull-down

class FittingWindow(QMainWindow):
    resultReady = Signal(object)
    endmembersReady = Signal(object)  # {label: saved segmentation group}
    endmembersCleared = Signal(object)  # [label, ...] deleted by the user
    channelColorsChanged = Signal(object)  # tuple of four "#rrggbb"
    colors = ("R", "G", "B", "Y")
    def __init__(self, energies_eV: np.ndarray, od_stack: np.ndarray, profile_groups: dict, pre_edge_range: tuple[float, float] | None = None, *, input_source: str = "OD", channel_colors=DEFAULT_CHANNEL_COLORS, minimum_signal: float = 0.0, image_path: Path | None = None, previous: object | None = None, scan_name: str = "", custom_colors=None) -> None:
        super().__init__(); self.setMinimumSize(0, 0); self.setMinimumWidth(0); self.energies_eV, self.od_stack, self.groups = energies_eV, od_stack, profile_groups; self.pre_edge_range = pre_edge_range; self.result = None
        self.scan_name = scan_name; self.frozen = False
        self.custom_colors = tuple(custom_colors) if custom_colors else None    # last colors outside the presets
        self.setWindowTitle("muNEXAFS — " + (f"{scan_name} — " if scan_name else "") + "Peak-Targeted Endmember Extraction (PTEE, + R2 RGBY)")
        self.input_source = input_source; self.minimum_signal = minimum_signal
        self.image_path = Path(image_path) if image_path is not None else Path("PTEE-R2.png")  # suggested PNG file
        root = QVBoxLayout(); self.banner=DisplayOnlyBanner(); root.addWidget(self.banner); self.labels=[]; self.profiles=[]; self.color_buttons=[]
        left = QVBoxLayout(); right = QVBoxLayout()
        self.wizard=None; self.wizard_button=QPushButton("Endmember wizard…"); self.wizard_button.setToolTip("Extract the endmembers automatically from two target peaks."); self.wizard_button.setStyleSheet(PRIMARY_BUTTON_STYLE); self.wizard_button.clicked.connect(self.open_wizard); wizard_row=QHBoxLayout(); wizard_row.addWidget(self.wizard_button)
        self._kept_settings=None; self.clear_button=QPushButton("Clear endmembers…"); self.clear_button.setToolTip("Choose saved endmembers to delete from this scan."); self.clear_button.clicked.connect(self.clear_endmembers); wizard_row.addWidget(self.clear_button); right.addLayout(wizard_row)
        self.input_label=QLabel(); self.input_label.setWordWrap(True); self.input_label.setTextFormat(Qt.TextFormat.RichText)
        for color in self.colors:
            channel=QLabel(color); channel.setFixedWidth(12); label=QComboBox(); label.setMinimumWidth(0); label.addItem("None"); label.addItems(list(self.groups)); profile=QComboBox(); profile.setMinimumWidth(0); self.labels.append(label); self.profiles.append(profile); index=len(self.labels)-1; label.currentTextChanged.connect(lambda _, i=index: self._profiles_changed(i)); profile.currentIndexChanged.connect(self._plot_refs); button=pg.ColorButton(color=channel_colors[index]); button.colorDialog.setOption(QColorDialog.ColorDialogOption.ShowAlphaChannel, False); button.setToolTip(f"Display color of the {color} channel"); button.sigColorChanged.connect(self._colors_changed); self.color_buttons.append(button); channel_row=QHBoxLayout(); channel_row.addWidget(channel); button.setFixedWidth(40); label.setToolTip("Endmember or segmentation"); profile.setToolTip("Cluster number"); channel_row.addWidget(button); channel_row.addWidget(label, 3); channel_row.addWidget(profile, 1); right.addLayout(channel_row)
        # Channel colours are display only: changing them recolours the finished map
        # without rerunning the fit.
        # One row per setting: its name on the left, its control on the right.
        def setting(name, *widgets):
            row=settings.rowCount(); caption=name if isinstance(name, QWidget) else QLabel(name); settings.addWidget(caption,row,0)
            for column, widget in enumerate(widgets, 1): settings.addWidget(widget,row,column)
        settings=QGridLayout(); settings.setContentsMargins(0,0,0,0); settings.setColumnStretch(1,1); right.addLayout(settings)
        self.palette_combo=QComboBox(); self.palette_combo.addItems([*CHANNEL_PALETTES, "Custom"]); self.palette_combo.setToolTip("Color set for the R, G, B and Y channels.\nClick a channel's color button to choose any other color."); setting("Map colors", self.palette_combo)
        self._sync_palette_combo(); self.palette_combo.currentTextChanged.connect(self._palette_selected)
        # Display only: the map result, its saved copy and the report are unchanged.
        self.overlay_check=QCheckBox("Show over OD image"); self.overlay_check.setChecked(True); self.overlay_check.setToolTip("Show the map over the mean OD image of all energies (display only).\nPixels with low scores let more of the OD image through."); self.overlay_check.toggled.connect(self._update_overlay); settings.addWidget(self.overlay_check,settings.rowCount(),0,1,2)
        self.opacity_slider=QSlider(Qt.Orientation.Horizontal); self.opacity_slider.setRange(0,100); self.opacity_slider.setValue(100); self.opacity_slider.valueChanged.connect(self._update_overlay); self.opacity_label=QLabel()
        self.od_brightness_slider=QSlider(Qt.Orientation.Horizontal); self.od_brightness_slider.setRange(0,100); self.od_brightness_slider.setValue(30); self.od_brightness_slider.setToolTip("Brightness of the OD image behind the map (0% = black)."); self.od_brightness_slider.valueChanged.connect(self._update_overlay); self.od_brightness_label=QLabel()
        overlay_grid=QGridLayout(); overlay_grid.setContentsMargins(0,0,0,0); overlay_grid.setColumnStretch(1,1)
        for row, (text, slider, value) in enumerate((("Map opacity", self.opacity_slider, self.opacity_label), ("OD brightness", self.od_brightness_slider, self.od_brightness_label))):
            value.setFixedWidth(value.fontMetrics().horizontalAdvance("100%")+2); overlay_grid.addWidget(QLabel(text),row,0); overlay_grid.addWidget(slider,row,1); overlay_grid.addWidget(value,row,2)
        self.opacity_widget=QWidget(); self.opacity_widget.setLayout(overlay_grid); settings.addWidget(self.opacity_widget,settings.rowCount(),0,1,2)
        # Normalization modes.  Options 2-4 first remove the pre-edge baseline
        # (from both pixels and references) so the map reflects chemistry, not
        # thickness; they then differ in how amplitude is handled:
        #   1 Min–max              : shape only (baseline + amplitude normalized)
        #   2 Subtract pre-edge    : baseline removed, amplitude kept (量に敏感)
        #   3 " + Absolute max     : baseline removed, scaled by |max|
        #   4 " + mean over band   : baseline removed, scaled so the mean over a
        #                            chosen energy band = 1 (default 291-292 eV: above
        #                            the organic π* and below the σ* resonances, so it
        #                            tracks total carbon; averaging suppresses noise)
        self.norm=QComboBox(); self.norm.addItems(["Min–max", "Subtract pre-edge", "Subtract pre-edge + Absolute max", "Subtract pre-edge + mean over band"]); self.norm.currentIndexChanged.connect(self._norm_changed); setting("Normalization", self.norm)
        # Energy band over which mode 4 normalizes every spectrum to a mean of 1,
        # so pixel and reference agree there.  Shown only for mode 4.
        self.norm_energy_label=QLabel("Normalize over")
        band_row=QHBoxLayout(); self.norm_lo=QComboBox(); self.norm_hi=QComboBox()
        for combo, target in ((self.norm_lo, 291.0), (self.norm_hi, 292.0)):
            combo.setMinimumWidth(0); combo.addItems([f"{e:.4g} eV" for e in self.energies_eV])
            combo.setCurrentIndex(int(np.argmin(np.abs(np.asarray(self.energies_eV, float) - target))))
            combo.currentIndexChanged.connect(self._plot_refs)
        self.norm_to_label=QLabel("to"); band_row.addWidget(self.norm_lo); band_row.addWidget(self.norm_to_label); band_row.addWidget(self.norm_hi)
        self.norm_band_widget=QWidget(); self.norm_band_widget.setLayout(band_row); setting(self.norm_energy_label, self.norm_band_widget)
        self.norm_energy_label.setVisible(False); self.norm_band_widget.setVisible(False)
        self.classifier=QComboBox(); self.classifier.addItems(["R² (fixed reference)", "SAM (spectral angle)", "LCF (non-negative fit)"]); self.classifier.setToolTip("Per-pixel matching rule against the reference spectra.\nR² (default) compares shape and normalized intensity; SAM compares shape only.\nLCF gives fractional abundances for mixed-phase analysis, so lower the score floor when using it."); setting("Classifier", self.classifier)
        self.floor=QDoubleSpinBox(); self.floor.setRange(-1,1); self.floor.setSingleStep(.01); self.floor.setValue(.9); setting("Score floor", self.floor)
        self.single_phase_check=QCheckBox("Single-phase assignment"); self.single_phase_check.setChecked(False); self.single_phase_check.setToolTip("Assign each pixel to the single highest-R² phase (winner-take-all) instead of a blended mixture."); settings.addWidget(self.single_phase_check,settings.rowCount(),0,1,2)
        self.blur_check=QCheckBox("Gaussian blur"); self.blur_check.setChecked(True); blur_row=QHBoxLayout(); blur_row.setContentsMargins(0,0,0,0); blur_row.addWidget(self.blur_check); blur_row.addWidget(QLabel("Radius")); self.blur_radius=QLineEdit("0.7"); self.blur_radius.setMaximumWidth(70); blur_row.addWidget(self.blur_radius); blur_row.addStretch(); settings.addLayout(blur_row,settings.rowCount(),0,1,2)
        self.run=QPushButton("Run"); self.run.clicked.connect(self.run_fit); self.save=QPushButton("Save map"); self.save.setEnabled(False); self.save.clicked.connect(self.save_map); right.addStretch(1)
        self.save_png=QPushButton("Save PNG as shown…"); self.save_png.setEnabled(False); self.save_png.setToolTip("Save the whole map as a PNG image, with the OD image behind it if it is shown.\nZooming in the view does not crop the image."); self.save_png.clicked.connect(self.save_shown_png)
        self.energy_view=EnergyDragViewBox(); self.energy_view.energyPicked.connect(self._pick_energy)
        self.energy_line=pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#ffeb3b", width=2), label="", labelOpts={"position": 0.94, "color": "#ffffff", "fill": (0, 0, 0, 190)}); self.energy_line.setVisible(False)
        self.plot=pg.PlotWidget(title="Reference profiles (RGBY)", viewBox=self.energy_view); self.plot.setMinimumSize(0,0); self.plot.setLabel("bottom","Energy",units="eV"); self.plot.setLabel("left","OD")
        self.map=pg.ImageView(view=pg.PlotItem()); self.map.setMinimumSize(0,0); self.map.ui.roiBtn.hide(); self.map.ui.menuBtn.hide()
        self.od_background=pg.ImageItem(axisOrder="row-major"); self.od_background.setZValue(self.map.getImageItem().zValue()-1); self.od_background.setVisible(False); self.map.getView().addItem(self.od_background)
        self.view_splitter=QSplitter(Qt.Orientation.Vertical); self.view_splitter.addWidget(self.plot); self.view_splitter.addWidget(self.map); self.view_splitter.setSizes([280,420]); self.view_splitter.setStretchFactor(0,2); self.view_splitter.setStretchFactor(1,3); left.addWidget(self.input_label); left.addWidget(self.view_splitter,1); self.status=QLabel("Select references and Run"); left.addWidget(self.status)
        # The controls scroll, so their height does not limit how small the window
        # can be; Run and Save stay visible below them.
        for combo in (*self.labels, *self.profiles, self.palette_combo, self.norm, self.norm_lo, self.norm_hi, self.classifier):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon); combo.setMinimumContentsLength(2 if combo in self.profiles else 6)
        controls=QWidget(); controls.setLayout(right); self.controls_scroll=QScrollArea(); self.controls_scroll.setWidgetResizable(True); self.controls_scroll.setFrameShape(QScrollArea.Shape.NoFrame); self.controls_scroll.setWidget(controls)
        # Always wide enough for the controls (band row included), so only vertical scrolling is needed.
        right.setContentsMargins(0,0,6,0); band_row.setContentsMargins(0,0,0,0); self.controls_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.controls_scroll.setMinimumWidth(max(controls.minimumSizeHint().width(), self.norm_energy_label.sizeHint().width()+settings.horizontalSpacing()+self.norm_band_widget.minimumSizeHint().width()+6)+self.controls_scroll.verticalScrollBar().sizeHint().width())
        side=QWidget(); self.side=side; side_layout=QVBoxLayout(side); side_layout.setContentsMargins(0,0,0,0); side_layout.addWidget(self.controls_scroll,1); side_layout.addWidget(self.run); side_layout.addWidget(self.save); side_layout.addWidget(self.save_png)
        views=QWidget(); left.setContentsMargins(0,0,0,0); views.setLayout(left)
        self.body_splitter=QSplitter(Qt.Orientation.Horizontal); self.body_splitter.addWidget(views); self.body_splitter.addWidget(side); self.body_splitter.setStretchFactor(0,1); self.body_splitter.setStretchFactor(1,0); self.body_splitter.setSizes([740,360]); self.body_splitter.setCollapsible(1,False); root.addWidget(self.body_splitter,1)
        central=QWidget(); central.setMinimumSize(0,0); central.setLayout(root); self.setCentralWidget(central); resize_to_screen(self, 1100, 760)
        self._update_overlay()
        for i in range(4): self._profiles_changed(i)
        if previous is not None: self.restore_result(previous)
    def freeze(self):
        """Keep the window for comparison after another scan was opened: the plots stay
        (and can be zoomed), but nothing here can change or reach the new scan."""
        if self.frozen:
            return
        self.frozen = True
        disconnect_all(self.resultReady, self.endmembersReady, self.endmembersCleared, self.channelColorsChanged)
        if self.wizard is not None:
            self.wizard.close()
        self.side.setEnabled(False)
        self.setWindowTitle(self.windowTitle() + " (display only)")
        self.banner.announce(self.scan_name)
    def _pick_energy(self, energy):
        """Move the vertical line to the measured energy nearest to the pointer."""
        energies = np.asarray(self.energies_eV, float); energy = float(energies[np.argmin(np.abs(energies - energy))])
        self.energy_line.setVisible(True)              # first: a hidden label ignores new text
        self.energy_line.setValue(energy); self.energy_line.label.setFormat(f"{energy:.6g} eV")
    def restore_result(self, result):
        """Show a saved map and set every control to the conditions it was made with."""
        p = getattr(result, "analysis_parameters", None) or {}
        channels = p.get("channels") or {}; missing = []
        for color, button, label, profile in zip(self.colors, self.color_buttons, self.labels, self.profiles):
            saved = channels.get(color) or {}
            if saved.get("color"):
                blocked = button.blockSignals(True); button.setColor(saved["color"]); button.blockSignals(blocked)
            name, cluster = saved.get("label") or "None", saved.get("cluster_id")
            index = max(0, label.findText(name)); label.setCurrentIndex(index)
            number = profile.findText(str(cluster)) if cluster is not None else 0
            if index == 0 and name == "None": continue
            if index == 0 or number < 0:          # deleted or replaced since then: do not guess another
                label.setCurrentIndex(0); missing.append(f"{color}: {name}"); continue
            profile.setCurrentIndex(number)
        self._sync_palette_combo()
        if p.get("pre_edge_range_eV"): self.pre_edge_range = tuple(map(float, p["pre_edge_range_eV"]))
        self._select_text(self.norm, p.get("profile_normalization"))
        if p.get("normalization_band_eV"): self._set_band(p["normalization_band_eV"])
        if p.get("classifier") in CLASSIFIERS: self.classifier.setCurrentIndex(CLASSIFIERS.index(p["classifier"]))
        if p.get("r2_floor") is not None: self.floor.setValue(float(p["r2_floor"]))
        self.single_phase_check.setChecked(bool(p.get("single_phase_assignment", False)))
        if "gaussian_blur" in p:
            self.blur_check.setChecked(bool(p["gaussian_blur"]))
            if p["gaussian_blur"]: self.blur_radius.setText(f"{float(p.get('gaussian_sigma_pixels', 0.7)):g}")
        self._plot_refs(); self._update_input_label()
        text = "Previous map and settings loaded"
        rgb = np.asarray(result.rgb_y)
        if rgb.shape[:2] == self.od_stack.shape[1:]:
            self.result = result; self.save.setEnabled(True); self.save_png.setEnabled(True)
            self.map.setImage(rgb, autoLevels=False, autoRange=True, levels=(0.0, 1.0))
        else:
            text = "Previous settings loaded"
        source = p.get("input_source")
        if not channels: text = "Previous map loaded. Its settings were not recorded: choose the references and press Run"
        elif source != self.input_source: text += f". The map was made from {source or 'unrecorded input'}: press Run to update it"
        if missing: text += ". No longer saved: " + ", ".join(missing)
        self.status.setText(text)
    @staticmethod
    def _select_text(combo, text):
        index = combo.findText(str(text))
        if index >= 0: combo.setCurrentIndex(index)
    def _set_band(self, band):
        energies = np.asarray(self.energies_eV, float)
        for combo, value in zip((self.norm_lo, self.norm_hi), sorted(band)):
            combo.setCurrentIndex(int(np.argmin(np.abs(energies - value))))
    def open_wizard(self):
        from .endmember_wizard import EndmemberWizard
        if self.wizard is not None and self.wizard.isVisible():
            self.wizard.raise_(); self.wizard.activateWindow(); return
        area, signal = self._last_selection()
        self.wizard = EndmemberWizard(self.energies_eV, self.od_stack, self._pre_range(), input_source=self.input_source, sample_area=area, minimum_signal=signal, previous=self._last_settings(), parent=self)
        self.wizard.endmembersReady.connect(self._add_endmembers); self.wizard.show()
    def _last_selection(self):
        """(sample area, minimum signal) of the last wizard run; before the first run,
        the minimum signal of the peak map."""
        settings = self._last_settings()
        if settings is None: return None, self.minimum_signal
        return settings.get("sample_area"), float(settings.get("minimum_signal") or 0.0)
    def _last_settings(self):
        """Wizard settings offered again on the next run: those of the endmembers in
        use, otherwise of the most recent ones.  The last endmember of a run is taken,
        because only it knows the candidates chosen on every page."""
        used = {combo.currentText() for combo in self.labels}
        groups = list(self.groups.items())
        for name, group in [g for g in reversed(groups) if g[0] in used] + groups[::-1]:
            parameters = group.get("analysis_parameters") or {}
            if parameters.get("wizard_settings"):
                return {**parameters["wizard_settings"], "input_source": parameters.get("input_source")}
        return self._kept_settings
    def endmember_items(self):
        """Entries of the clear dialog; outdated = made before the registration."""
        registered = "registered" in self.input_source.lower()
        return [(label, f"{label}   ({group_origin(group)})", registered and made_unregistered(group)) for label, group in self.groups.items()]
    def clear_endmembers(self):
        items = self.endmember_items()
        if not items:
            self.status.setText("There are no saved endmembers"); return
        dialog = ClearDialog("Clear endmembers", "Choose the endmembers to delete from this scan. They also disappear from Segmentation "
                             "and the report. Finished maps and the measured data are kept. This cannot be undone.",
                             [("Endmembers and segmentations", items)], self)
        if dialog.exec():
            labels = dialog.selected(); self.remove_groups(labels); self.endmembersCleared.emit(labels)
            self.status.setText(f"Deleted {len(labels)} endmember{'' if len(labels) == 1 else 's'}")
    def remove_groups(self, labels):
        """Forget saved endmembers; channels that used them become None."""
        self._kept_settings = self._last_settings()    # still offered by the next wizard run
        self.groups = {k: v for k, v in self.groups.items() if k not in set(labels)}
        for combo in self.labels:
            if combo.currentText() in labels: combo.setCurrentText("None")
            for label in labels:
                index = combo.findText(label)
                if index > 0: combo.removeItem(index)
    def _add_endmembers(self, entries, settings):
        """Register wizard endmembers, assign them to channels and use the same
        normalization for mapping as for the extraction."""
        self.pre_edge_range = settings.pre_edge_range
        self.norm.setCurrentText(settings.normalization)
        self._set_band(settings.band)
        added = {}; self.groups = dict(self.groups)
        for channel, name, group in entries:
            label, number = name, 2
            while label in self.groups:                       # never overwrite saved spectra
                label = f"{name} ({number})"; number += 1
            self.groups[label] = added[label] = group
            for combo in self.labels: combo.addItem(label)
            self.labels[self.colors.index(channel)].setCurrentText(label)
        used = {channel for channel, _, _ in entries}
        for channel, combo in zip(self.colors, self.labels):
            if channel not in used: combo.setCurrentText("None")
        self.status.setText("Endmembers registered. Press Run to map."); self.endmembersReady.emit(added)
    def channel_colors(self):
        """Current R, G, B, Y display colours as "#rrggbb"."""
        return tuple(button.color().name() for button in self.color_buttons)
    def _update_overlay(self, *_):
        """Show or hide the mean OD image behind the map and set the map opacity and OD brightness."""
        show = self.overlay_check.isChecked(); opacity = self.opacity_slider.value(); brightness = self.od_brightness_slider.value()
        self.opacity_widget.setEnabled(show); self.opacity_label.setText(f"{opacity}%"); self.od_brightness_label.setText(f"{brightness}%")
        if show and self.od_background.image is None:
            od = np.asarray(self.od_stack, float); finite = np.isfinite(od); count = finite.sum(axis=0)
            mean = np.divide(np.where(finite, od, 0.0).sum(axis=0), count, out=np.full(count.shape, np.nan), where=count > 0)
            if count.any():
                low, high = np.nanpercentile(mean, (0.5, 99.5))       # ignore a few extreme pixels
                self.od_background.setImage(np.nan_to_num(mean, nan=low), levels=(low, high if high > low else low + 1.0))
                if self.result is None: self.map.getView().autoRange()
        # The view behind it is black, so opacity acts as brightness.
        self.od_background.setVisible(show); self.od_background.setOpacity(brightness / 100)
        self.map.getImageItem().setOpacity(opacity / 100 if show else 1.0)
    def _sync_palette_combo(self):
        colors = self.channel_colors()
        name = next((n for n, c in CHANNEL_PALETTES.items() if c == colors), "Custom")
        if name == "Custom": self.custom_colors = colors
        blocked = self.palette_combo.blockSignals(True); self.palette_combo.setCurrentText(name); self.palette_combo.blockSignals(blocked)
    def _palette_selected(self, name):
        colors = CHANNEL_PALETTES.get(name, self.custom_colors)
        if colors is None:
            self._sync_palette_combo(); self.status.setText("No custom colors yet: click a channel's color button to choose one"); return
        for button, color in zip(self.color_buttons, colors):
            blocked = button.blockSignals(True); button.setColor(color); button.blockSignals(blocked)
        self._colors_changed()
    def _colors_changed(self, *_):
        self._sync_palette_combo(); self._plot_refs(); colors = self.channel_colors(); self.channelColorsChanged.emit(colors)
        if self.result is None:
            return
        if getattr(self.result, "weights", None) is None:     # a map from the saved session
            self.status.setText("Press Run to draw the map in the new colors"); return
        parameters = dict(self.result.analysis_parameters)
        parameters["channels"] = {c: {**parameters["channels"][c], "color": colors[i]} for i, c in enumerate(self.colors)}
        self.result = replace(self.result, rgb_y=compose_rgby(self.result.weights, colors), analysis_parameters=parameters)
        self.map.setImage(self.result.rgb_y, autoLevels=False, autoRange=False, levels=(0.0, 1.0))
        self.status.setText("Map colors updated"); self.resultReady.emit(self.result)
    def _profiles_changed(self, i):
        self.profiles[i].clear(); group=self.groups.get(self.labels[i].currentText(), {}); ids=group.get("cluster_ids", []) if self.labels[i].currentText() != "None" else []; prof=group.get("profiles", []) if self.labels[i].currentText() != "None" else []
        self.profiles[i].addItems([str(x) for x in ids]); self._plot_refs(); self._update_input_label()
    def _update_input_label(self):
        """Name the input data and warn about selected endmembers made from other data."""
        text = f"Input: <b>{self.input_source}</b>"
        if "registered" in self.input_source.lower():
            old = sorted({c.currentText() for c in self.labels if c.currentText() in self.groups and "registered" not in
                          str((self.groups[c.currentText()].get("analysis_parameters") or {}).get("input_source", "")).lower()})
            if old:
                text += f' — <span style="color:#d04000">made from unregistered data, extract again: {", ".join(map(escape, old))}</span>'
        else:
            text += " (not registered)"
        self.input_label.setText(text)
    def _selected_refs(self):
        out=[]
        for label, profile in zip(self.labels,self.profiles):
            g=self.groups.get(label.currentText(),{}); p=g.get("profiles",[]); idx=profile.currentIndex(); out.append(np.asarray(p[idx],float) if label.currentText() != "None" and 0<=idx<len(p) else np.full(len(self.energies_eV),np.nan))
        return np.asarray(out)
    def _norm_changed(self):
        show = self.norm.currentIndex() == 3
        self.norm_energy_label.setVisible(show); self.norm_band_widget.setVisible(show)
        self._plot_refs()
    def _pre_range(self):
        if self.pre_edge_range is not None:
            return self.pre_edge_range
        n = max(1, min(3, len(self.energies_eV)))
        return (float(np.min(self.energies_eV[:n])), float(np.max(self.energies_eV[:n])))
    def _presub_row(self, row):
        lo, hi = sorted(self._pre_range()); mask = (self.energies_eV >= lo) & (self.energies_eV <= hi)
        if not (mask.any() and np.isfinite(row).any()):
            return np.asarray(row, float)
        pre = np.nanmean(np.where(mask, row, np.nan)); return np.maximum(np.asarray(row, float) - pre, 0.0)
    def _norm_band(self):
        """(low, high) eV of the mode-4 normalization band."""
        e = np.asarray(self.energies_eV, float); n = len(e) - 1
        lo = e[max(0, min(self.norm_lo.currentIndex(), n))]; hi = e[max(0, min(self.norm_hi.currentIndex(), n))]
        return (float(min(lo, hi)), float(max(lo, hi)))
    def _norm_band_mask(self):
        lo, hi = self._norm_band(); e = np.asarray(self.energies_eV, float)
        return (e >= lo) & (e <= hi)
    @staticmethod
    def _minmax(r):
        r = np.asarray(r, float); lo, hi = np.nanmin(r), np.nanmax(r); return (r - lo) / (hi - lo) if hi != lo else np.zeros_like(r)
    @staticmethod
    def _absmax(r):
        r = np.asarray(r, float); s = np.nanmax(np.abs(r)); return r / s if s else np.zeros_like(r)
    def _norm_over_band_row(self, row):
        row = np.asarray(row, float); d = np.nanmean(row[self._norm_band_mask()])
        return row / d if np.isfinite(d) and d != 0 else np.full_like(row, np.nan)
    def _display_refs(self):
        """Selected references processed exactly as the map will use them, for
        the preview plot."""
        refs = self._selected_refs(); mode = self.norm.currentIndex()
        if mode == 0:
            return [self._minmax(r) if np.isfinite(r).any() else r for r in refs]
        refs = [self._presub_row(r) for r in refs]
        if mode == 2:
            return [self._absmax(r) if np.isfinite(r).any() else r for r in refs]
        if mode == 3:
            return [self._norm_over_band_row(r) if np.isfinite(r).any() else r for r in refs]
        return refs
    def _prepare(self, data, refs):
        """Return (data, refs, spectral_r2_map normalization) for the mode."""
        mode = self.norm.currentIndex()
        if mode == 0:
            return data, refs, "Min–max"
        from ..processing.premap import pre_edge_subtract
        data = pre_edge_subtract(data, self.energies_eV, self._pre_range())
        refs = np.asarray([self._presub_row(r) for r in refs])
        if mode == 2:
            return data, refs, "Absolute max"
        if mode == 3:
            band = np.nanmean(data[self._norm_band_mask()], axis=0); denom = np.where(band == 0, np.nan, band)
            data = data / denom[None]
            refs = np.asarray([self._norm_over_band_row(r) for r in refs])
            return data, refs, "None"
        return data, refs, "None"
    def _plot_refs(self):
        self.plot.clear(); self.plot.addItem(self.energy_line, ignoreBounds=True); refs=self._display_refs(); colors=[channel_line_color(i, c) for i, c in enumerate(self.channel_colors())]
        for i,row in enumerate(refs):
            if np.isfinite(row).any():
                self.plot.plot(self.energies_eV,row,pen=pg.mkPen(colors[i],width=2),name=self.colors[i])
    def run_fit(self):
        refs=self._selected_refs()
        if not np.isfinite(refs).any(): self.status.setText("Select at least one reference profile"); return
        raw_refs = refs.copy()
        data, refs, norm = self._prepare(self.od_stack, refs)
        try: radius=max(0.0,float(self.blur_radius.text()))
        except ValueError: radius=2.0
        if self.blur_check.isChecked() and radius > 0: data=_blurred(data, radius)
        classifier = CLASSIFIERS[self.classifier.currentIndex()]
        parameters = {
            "input_source": self.input_source,
            "profile_normalization": self.norm.currentText(),
            "classifier": classifier,
            "r2_floor": self.floor.value(),
            "single_phase_assignment": self.single_phase_check.isChecked(),
            "gaussian_blur": self.blur_check.isChecked(),
            "gaussian_sigma_pixels": radius if self.blur_check.isChecked() else 0.0,
            "channels": {
                color: {"label": label.currentText(), "cluster_id": profile.currentText() or None,
                        "color": self.channel_colors()[i],
                        "active": bool(np.isfinite(raw_refs[i]).all())}
                for i, (color, label, profile) in enumerate(zip(self.colors, self.labels, self.profiles))
            },
        }
        if self.norm.currentIndex() != 0:
            parameters["pre_edge_range_eV"] = list(self._pre_range())
            parameters["clip_negative_after_pre_edge"] = True
        if self.norm.currentIndex() == 3:
            parameters["normalization_band_eV"] = list(self._norm_band())
        self.result = replace(
            spectral_r2_map(data, self.energies_eV, refs, normalization=norm, r2_floor=self.floor.value(),
                            classifier=classifier, single_phase=self.single_phase_check.isChecked(),
                            channel_colors=self.channel_colors()),
            raw_references=raw_refs, analysis_parameters=parameters,
        )
        self.map.setImage(self.result.rgb_y,autoLevels=False,autoRange=True,levels=(0.0,1.0)); self.status.setText(f"{classifier} RGBY map ready"); self.save.setEnabled(True); self.save_png.setEnabled(True); self.resultReady.emit(self.result)

    def shown_image(self) -> QImage:
        """The whole map with the displayed colors, opacity and OD background on black.

        Each measured pixel becomes a square block of equal size, so that the
        longer side has at least 1000 pixels and stays sharp when placed in a figure.
        """
        item = self.map.getImageItem(); height, width = self.result.rgb_y.shape[:2]
        scale = max(1, -(-1000 // max(height, width)))
        image = QImage(width * scale, height * scale, QImage.Format.Format_RGB32); image.fill(Qt.GlobalColor.black)
        painter = QPainter(image)
        for layer in (self.od_background, item):
            if layer.image is not None and (layer is item or self.overlay_check.isChecked()):
                layer.render(); painter.setOpacity(layer.opacity())
                painter.drawImage(QRect(0, 0, image.width(), image.height()), layer.qimage)
        painter.end()
        return image

    def save_shown_png(self):
        if self.result is None:
            return
        name = self.image_path.stem + ("_on_OD" if self.overlay_check.isChecked() else "") + ".png"
        selected, _ = QFileDialog.getSaveFileName(self, "Save PNG as shown", str(self.image_path.with_name(name)), "PNG image (*.png)")
        if not selected:
            return
        path = Path(selected)
        if path.suffix.lower() != ".png":
            path = path.with_name(path.name + ".png")
            if path.exists():                       # the dialog asked only about the name without .png
                self.status.setText(f"Not saved: {path.name} already exists"); return
        if self.shown_image().save(str(path), "PNG"):
            self.image_path = path.with_name(self.image_path.name); self.status.setText(f"Saved {path}")
        else:
            self.status.setText(f"Could not save {path}")

    def save_map(self):
        if self.result is not None:
            self.resultReady.emit(self.result)
            self.status.setText("Spectral map saved")
