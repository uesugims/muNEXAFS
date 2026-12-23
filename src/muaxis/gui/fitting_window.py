"""RGBY reference-spectrum R² fitting window."""
from __future__ import annotations
from dataclasses import replace
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPushButton, QScrollArea, QSizePolicy, QSplitter, QVBoxLayout, QWidget
from scipy.ndimage import gaussian_filter
from ..processing.fitting import CHANNEL_PALETTES, DEFAULT_CHANNEL_COLORS, SpectralFitResult, compose_rgby, spectral_r2_map
from ..report_data import channel_line_color

def resize_to_screen(window: QWidget, width: int, height: int) -> None:
    """Resize to the requested size, or less if the screen is smaller."""
    screen = window.screen()
    if screen is not None:
        area = screen.availableGeometry()
        width, height = min(width, area.width() - 40), min(height, area.height() - 60)  # room for the title bar
    window.resize(width, height)

class FittingWindow(QMainWindow):
    resultReady = Signal(object)
    endmembersReady = Signal(object)  # {label: saved segmentation group}
    channelColorsChanged = Signal(object)  # tuple of four "#rrggbb"
    colors = ("R", "G", "B", "Y")
    def __init__(self, energies_eV: np.ndarray, od_stack: np.ndarray, profile_groups: dict, pre_edge_range: tuple[float, float] | None = None, *, input_source: str = "OD", channel_colors=DEFAULT_CHANNEL_COLORS) -> None:
        super().__init__(); self.setMinimumSize(0, 0); self.setMinimumWidth(0); self.energies_eV, self.od_stack, self.groups = energies_eV, od_stack, profile_groups; self.pre_edge_range = pre_edge_range; self.result = None
        self.setWindowTitle("muNEXAFS — Peak-Targeted Endmember Extraction (PTEE, + R2 RGBY)")
        self.input_source = input_source
        root = QVBoxLayout(); self.labels=[]; self.profiles=[]; self.color_buttons=[]
        left = QVBoxLayout(); right = QVBoxLayout()
        self.wizard=None; self.wizard_button=QPushButton("Endmember wizard…"); self.wizard_button.setToolTip("Extract the endmembers automatically from two target peaks."); self.wizard_button.clicked.connect(self.open_wizard); right.addWidget(self.wizard_button)
        for color in self.colors:
            channel=QLabel(color); channel.setFixedWidth(12); label=QComboBox(); label.setMinimumWidth(0); label.addItem("None"); label.addItems(list(self.groups)); profile=QComboBox(); profile.setMinimumWidth(0); self.labels.append(label); self.profiles.append(profile); index=len(self.labels)-1; label.currentTextChanged.connect(lambda _, i=index: self._profiles_changed(i)); profile.currentIndexChanged.connect(self._plot_refs); button=pg.ColorButton(color=channel_colors[index]); button.colorDialog.setOption(QColorDialog.ColorDialogOption.ShowAlphaChannel, False); button.setToolTip(f"Display color of the {color} channel"); button.sigColorChanged.connect(self._colors_changed); self.color_buttons.append(button); channel_row=QHBoxLayout(); channel_row.addWidget(channel); channel_row.addWidget(button, 1); right.addLayout(channel_row); right.addWidget(label); right.addWidget(profile)
        # Channel colours are display only: changing them recolours the finished map
        # without rerunning the fit.
        right.addWidget(QLabel("Map colors")); self.palette_combo=QComboBox(); self.palette_combo.addItems([*CHANNEL_PALETTES, "Custom"]); self.palette_combo.setToolTip("Color set for the R, G, B and Y channels.\nClick a channel's color button to choose any other color."); right.addWidget(self.palette_combo)
        self._sync_palette_combo(); self.palette_combo.currentTextChanged.connect(self._palette_selected)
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
        right.addWidget(QLabel("Profile normalization")); self.norm=QComboBox(); self.norm.addItems(["Min–max", "Subtract pre-edge", "Subtract pre-edge + Absolute max", "Subtract pre-edge + mean over band"]); self.norm.currentIndexChanged.connect(self._norm_changed); right.addWidget(self.norm)
        # Energy band over which mode 4 normalizes every spectrum to a mean of 1,
        # so pixel and reference agree there.  Shown only for mode 4.
        self.norm_energy_label=QLabel("Normalize over"); right.addWidget(self.norm_energy_label)
        band_row=QHBoxLayout(); self.norm_lo=QComboBox(); self.norm_hi=QComboBox()
        for combo, target in ((self.norm_lo, 291.0), (self.norm_hi, 292.0)):
            combo.setMinimumWidth(0); combo.addItems([f"{e:.4g} eV" for e in self.energies_eV])
            combo.setCurrentIndex(int(np.argmin(np.abs(np.asarray(self.energies_eV, float) - target))))
            combo.currentIndexChanged.connect(self._plot_refs)
        self.norm_to_label=QLabel("to"); band_row.addWidget(self.norm_lo); band_row.addWidget(self.norm_to_label); band_row.addWidget(self.norm_hi)
        self.norm_band_widget=QWidget(); self.norm_band_widget.setLayout(band_row); right.addWidget(self.norm_band_widget)
        self.norm_energy_label.setVisible(False); self.norm_band_widget.setVisible(False)
        right.addWidget(QLabel("Classifier")); self.classifier=QComboBox(); self.classifier.addItems(["R² (fixed reference)", "SAM (spectral angle)", "LCF (non-negative fit)"]); self.classifier.setToolTip("Per-pixel matching rule against the reference spectra.\nR² (default) compares shape and normalized intensity; SAM compares shape only.\nLCF gives fractional abundances for mixed-phase analysis, so lower the score floor when using it."); right.addWidget(self.classifier)
        right.addWidget(QLabel("Score floor")); self.floor=QDoubleSpinBox(); self.floor.setRange(-1,1); self.floor.setSingleStep(.01); self.floor.setValue(.9); right.addWidget(self.floor)
        self.single_phase_check=QCheckBox("Single-phase assignment"); self.single_phase_check.setChecked(False); self.single_phase_check.setToolTip("Assign each pixel to the single highest-R² phase (winner-take-all) instead of a blended mixture."); right.addWidget(self.single_phase_check)
        self.blur_check=QCheckBox("Gaussian blur"); self.blur_check.setChecked(True); right.addWidget(self.blur_check); blur_row=QHBoxLayout(); blur_row.addWidget(QLabel("Radius")); self.blur_radius=QLineEdit("0.7"); self.blur_radius.setMaximumWidth(70); blur_row.addWidget(self.blur_radius); right.addLayout(blur_row)
        self.run=QPushButton("Run"); self.run.clicked.connect(self.run_fit); self.save=QPushButton("Save map"); self.save.setEnabled(False); self.save.clicked.connect(self.save_map); right.addStretch(1)
        self.plot=pg.PlotWidget(title="Reference profiles (RGBY)"); self.plot.setMinimumSize(0,0); self.plot.setLabel("bottom","Energy",units="eV"); self.plot.setLabel("left","OD")
        self.map=pg.ImageView(view=pg.PlotItem()); self.map.setMinimumSize(0,0); self.map.ui.roiBtn.hide(); self.map.ui.menuBtn.hide()
        self.view_splitter=QSplitter(Qt.Orientation.Vertical); self.view_splitter.addWidget(self.plot); self.view_splitter.addWidget(self.map); self.view_splitter.setSizes([280,420]); self.view_splitter.setStretchFactor(0,2); self.view_splitter.setStretchFactor(1,3); left.addWidget(self.view_splitter,1); self.status=QLabel("Select references and Run"); left.addWidget(self.status)
        # The controls scroll, so their height does not limit how small the window
        # can be; Run and Save stay visible below them.
        for combo in (*self.labels, *self.profiles, self.palette_combo, self.norm, self.norm_lo, self.norm_hi, self.classifier):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon); combo.setMinimumContentsLength(6)
        controls=QWidget(); controls.setLayout(right); self.controls_scroll=QScrollArea(); self.controls_scroll.setWidgetResizable(True); self.controls_scroll.setFrameShape(QScrollArea.Shape.NoFrame); self.controls_scroll.setWidget(controls)
        # Always wide enough for the controls (band row included), so only vertical scrolling is needed.
        right.setContentsMargins(0,0,6,0); band_row.setContentsMargins(0,0,0,0); self.controls_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.controls_scroll.setMinimumWidth(max(controls.minimumSizeHint().width(), self.norm_band_widget.minimumSizeHint().width()+6)+self.controls_scroll.verticalScrollBar().sizeHint().width())
        side=QWidget(); side_layout=QVBoxLayout(side); side_layout.setContentsMargins(0,0,0,0); side_layout.addWidget(self.controls_scroll,1); side_layout.addWidget(self.run); side_layout.addWidget(self.save)
        views=QWidget(); left.setContentsMargins(0,0,0,0); views.setLayout(left)
        self.body_splitter=QSplitter(Qt.Orientation.Horizontal); self.body_splitter.addWidget(views); self.body_splitter.addWidget(side); self.body_splitter.setStretchFactor(0,1); self.body_splitter.setStretchFactor(1,0); self.body_splitter.setSizes([820,260]); self.body_splitter.setCollapsible(1,False); root.addWidget(self.body_splitter)
        central=QWidget(); central.setMinimumSize(0,0); central.setLayout(root); self.setCentralWidget(central); resize_to_screen(self, 1100, 760)
        for i in range(4): self._profiles_changed(i)
    def open_wizard(self):
        from .endmember_wizard import EndmemberWizard
        if self.wizard is not None and self.wizard.isVisible():
            self.wizard.raise_(); self.wizard.activateWindow(); return
        self.wizard = EndmemberWizard(self.energies_eV, self.od_stack, self._pre_range(), input_source=self.input_source, parent=self)
        self.wizard.endmembersReady.connect(self._add_endmembers); self.wizard.show()
    def _add_endmembers(self, entries, settings):
        """Register wizard endmembers, assign them to channels and use the same
        normalization for mapping as for the extraction."""
        self.pre_edge_range = settings.pre_edge_range
        self.norm.setCurrentText(settings.normalization)
        energies = np.asarray(self.energies_eV, float)
        for combo, value in zip((self.norm_lo, self.norm_hi), sorted(settings.band)):
            combo.setCurrentIndex(int(np.argmin(np.abs(energies - value))))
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
    def _sync_palette_combo(self):
        colors = self.channel_colors()
        name = next((n for n, c in CHANNEL_PALETTES.items() if c == colors), "Custom")
        blocked = self.palette_combo.blockSignals(True); self.palette_combo.setCurrentText(name); self.palette_combo.blockSignals(blocked)
    def _palette_selected(self, name):
        if name not in CHANNEL_PALETTES:
            return
        for button, color in zip(self.color_buttons, CHANNEL_PALETTES[name]):
            blocked = button.blockSignals(True); button.setColor(color); button.blockSignals(blocked)
        self._colors_changed()
    def _colors_changed(self, *_):
        self._sync_palette_combo(); self._plot_refs(); colors = self.channel_colors(); self.channelColorsChanged.emit(colors)
        if self.result is None:
            return
        parameters = dict(self.result.analysis_parameters)
        parameters["channels"] = {c: {**parameters["channels"][c], "color": colors[i]} for i, c in enumerate(self.colors)}
        self.result = replace(self.result, rgb_y=compose_rgby(self.result.weights, colors), analysis_parameters=parameters)
        self.map.setImage(self.result.rgb_y, autoLevels=False, autoRange=False, levels=(0.0, 1.0))
        self.status.setText("Map colors updated"); self.resultReady.emit(self.result)
    def _profiles_changed(self, i):
        self.profiles[i].clear(); group=self.groups.get(self.labels[i].currentText(), {}); ids=group.get("cluster_ids", []) if self.labels[i].currentText() != "None" else []; prof=group.get("profiles", []) if self.labels[i].currentText() != "None" else []
        self.profiles[i].addItems([str(x) for x in ids]); self._plot_refs()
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
        self.plot.clear(); refs=self._display_refs(); colors=[channel_line_color(i, c) for i, c in enumerate(self.channel_colors())]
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
        if self.blur_check.isChecked() and radius > 0: data=gaussian_filter(data,sigma=(0,radius,radius))
        classifier = ("R2", "SAM", "LCF")[self.classifier.currentIndex()]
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
        self.map.setImage(self.result.rgb_y,autoLevels=False,autoRange=True,levels=(0.0,1.0)); self.status.setText(f"{classifier} RGBY map ready"); self.save.setEnabled(True); self.resultReady.emit(self.result)

    def save_map(self):
        if self.result is not None:
            self.resultReady.emit(self.result)
            self.status.setText("Spectral map saved")
