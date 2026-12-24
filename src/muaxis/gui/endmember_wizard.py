"""Wizard that extracts the PTEE endmembers by fixed, recorded rules."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel,
                               QPushButton, QSpinBox, QVBoxLayout, QWidget, QWizard, QWizardPage)

from ..processing.endmembers import (NoClusterError, CLUSTER_RULES, NORMALIZATIONS, Endmember, ExtractionSettings,
                                     endmember_group, extract_matrix, extract_primary, extract_secondary,
                                     normalize_spectrum)
from ..palettes import PEAK_ENERGY_LEVELS, peak_energy_stops
from ..processing.premap import signal_range
from .fitting_window import resize_to_screen

PRIMARY_COLOR, SECONDARY_COLOR, MATRIX_COLOR = "#ffd020", "#ff5050", "#50a8ff"


def _energy_box(value: float, step: float = 0.1) -> QDoubleSpinBox:
    box = QDoubleSpinBox(); box.setRange(0.0, 10000.0); box.setDecimals(2); box.setSingleStep(step)
    box.setSuffix(" eV"); box.setValue(value); box.setKeyboardTracking(False)
    return box


def _range_row(low: QWidget, high: QWidget) -> QWidget:
    holder = QWidget(); row = QHBoxLayout(holder); row.setContentsMargins(0, 0, 0, 0)
    row.addWidget(low); row.addWidget(QLabel("to")); row.addWidget(high); row.addStretch()
    return holder


class _SettingsPage(QWizardPage):
    def __init__(self, wizard: "EndmemberWizard", defaults: ExtractionSettings) -> None:
        super().__init__()
        self.setTitle("Target peaks and normalization")
        self.setSubTitle("The endmembers are extracted from these settings by fixed rules. "
                         "The settings are saved with the endmembers and appear in the report.")
        form = QFormLayout(self); self.defaults = defaults
        self.primary = _energy_box(defaults.primary_eV); form.addRow("First target peak", self.primary)
        self.secondary = _energy_box(defaults.secondary_eV); form.addRow("Second target peak", self.secondary)
        self.normalization = QComboBox(); self.normalization.addItems(NORMALIZATIONS)
        self.normalization.setCurrentText(defaults.normalization); form.addRow("Normalization", self.normalization)
        self.band_low, self.band_high = (_energy_box(v) for v in defaults.band)
        self.band_row = _range_row(self.band_low, self.band_high); form.addRow("Normalize over", self.band_row)
        self.pre_low, self.pre_high = (_energy_box(v) for v in defaults.pre_edge_range)
        form.addRow("Pre-edge range", _range_row(self.pre_low, self.pre_high))
        self.rule = QComboBox(); self.rule.addItems(CLUSTER_RULES); self.rule.setCurrentText(defaults.cluster_rule)
        self.rule.setToolTip("How the endmember is taken from the clusters found at a target peak.")
        form.addRow("Endmember from", self.rule)
        self.matrix_check = QCheckBox("Also extract the matrix from the unassigned pixels"); self.matrix_check.setChecked(True)
        form.addRow("Matrix", self.matrix_check)
        self.matrix_min = _energy_box(defaults.matrix_min_eV)
        self.matrix_min.setToolTip("Only unassigned pixels whose maximum OD is at or above this energy are averaged.")
        form.addRow("Matrix: maximum OD at or above", self.matrix_min)
        reset = QPushButton("Reset to defaults"); reset.clicked.connect(self.reset); form.addRow("", reset)
        self.normalization.currentTextChanged.connect(lambda _: self._sync()); self.matrix_check.toggled.connect(lambda _: self._sync())
        self._sync()

    def _sync(self) -> None:
        self.band_row.setEnabled(self.normalization.currentText() == NORMALIZATIONS[3])
        self.matrix_min.setEnabled(self.matrix_check.isChecked())

    def reset(self) -> None:
        self.show_settings(self.defaults); self.matrix_check.setChecked(True)

    def show_settings(self, d: ExtractionSettings) -> None:
        for box, value in ((self.primary, d.primary_eV), (self.secondary, d.secondary_eV),
                           (self.band_low, d.band[0]), (self.band_high, d.band[1]),
                           (self.pre_low, d.pre_edge_range[0]), (self.pre_high, d.pre_edge_range[1]),
                           (self.matrix_min, d.matrix_min_eV)):
            box.setValue(value)
        self.normalization.setCurrentText(d.normalization); self.rule.setCurrentText(d.cluster_rule)


class _AreaPage(QWizardPage):
    """Rectangle around the sample and minimum signal; only the remaining pixels are used."""

    def __init__(self, wizard: "EndmemberWizard", initial: tuple[int, int, int, int] | None, minimum_signal: float) -> None:
        super().__init__()
        self.setTitle("Sample area and low-signal pixels")
        self.setSubTitle("Drag the yellow rectangle, or type its position, so that it contains only the sample. The empty area "
                         "and the support outside it, and the low-signal pixels (red), are used for neither clusters nor matrix.")
        self.rows, self.columns = wizard.od.shape[1:]
        root = QVBoxLayout(self); controls = QHBoxLayout(); self.boxes = []
        for text, low, high in (("X", 0, self.columns - 1), ("Y", 0, self.rows - 1), ("Width", 1, self.columns), ("Height", 1, self.rows)):
            box = QSpinBox(); box.setRange(low, high); box.setKeyboardTracking(False); box.valueChanged.connect(self._boxes_changed)
            controls.addWidget(QLabel(text)); controls.addWidget(box); self.boxes.append(box)
        whole = QPushButton("Whole image"); whole.clicked.connect(lambda: self.set_area(None)); controls.addWidget(whole)
        controls.addStretch(); root.addLayout(controls)
        self.signal = QDoubleSpinBox(); self.signal.setRange(0.0, 100.0); self.signal.setDecimals(3); self.signal.setSingleStep(0.05)
        self.signal.setSpecialValueText("Off"); self.signal.setValue(minimum_signal); self.signal.setKeyboardTracking(False)
        self.signal.setToolTip("Pixels whose OD range (maximum − minimum over all energies) is at or below this value are left out. 0 = off.")
        self.signal_label = QLabel(); signal_row = QHBoxLayout()
        for widget in (QLabel("Minimum signal (OD max − min)"), self.signal, self.signal_label): signal_row.addWidget(widget)
        signal_row.addStretch(); root.addLayout(signal_row)
        self.edge_check = QCheckBox("Do not use clusters that touch the edge of the rectangle"); self.edge_check.setChecked(True)
        self.edge_check.setToolTip("The rectangle may cut such clusters off, so that their spectrum would depend on where it was drawn.\n"
                                   "No effect when the whole image is used.")
        root.addWidget(self.edge_check)
        self.range_map = signal_range(wizard.od)
        self.plot = pg.PlotWidget(); self.plot.setAspectLocked(True); self.plot.invertY(True); root.addWidget(self.plot, 1)
        finite = np.isfinite(wizard.od); count = finite.sum(axis=0)
        mean = np.divide(np.where(finite, wizard.od, 0.0).sum(axis=0), count, out=np.zeros(count.shape), where=count > 0)
        low, high = np.percentile(mean, (0.5, 99.5))
        self.image = pg.ImageItem(mean, axisOrder="row-major", levels=(low, high if high > low else low + 1.0)); self.plot.addItem(self.image)
        self.low_signal = pg.ImageItem(axisOrder="row-major"); self.plot.addItem(self.low_signal)
        self.roi = pg.RectROI((0, 0), (self.columns, self.rows), pen=pg.mkPen("#ffd020", width=2), snapSize=1.0,
                              scaleSnap=True, translateSnap=True, maxBounds=pg.QtCore.QRectF(0, 0, self.columns, self.rows))
        self.roi.addScaleHandle((0, 0), (1, 1)); self.roi.addScaleHandle((1, 0), (0, 1)); self.roi.addScaleHandle((0, 1), (1, 0))
        self.plot.addItem(self.roi); self.roi.sigRegionChanged.connect(self._roi_changed)
        self.signal.valueChanged.connect(self._show_low_signal)
        self.set_area(initial)

    def _show_low_signal(self, *_: object) -> None:
        limit = self.signal.value(); low = np.isfinite(self.range_map) & (self.range_map <= limit) & (limit > 0)
        rgba = np.zeros((*low.shape, 4), np.ubyte); rgba[low] = (255, 60, 60, 150)
        self.low_signal.setImage(rgba, levels=(0, 255))
        x, y, width, height = (box.value() for box in self.boxes); inside = low[y:y + height, x:x + width]
        self.signal_label.setText(f"{int(inside.sum())} pixels ({inside.mean():.1%}) of the area left out" if limit > 0 else "")

    def area(self) -> tuple[int, int, int, int] | None:
        """(x, y, width, height), or None for the whole image."""
        area = tuple(box.value() for box in self.boxes)
        return None if area == (0, 0, self.columns, self.rows) else area

    def set_area(self, area) -> None:
        x, y, width, height = area or (0, 0, self.columns, self.rows)
        x, y = min(max(0, int(x)), self.columns - 1), min(max(0, int(y)), self.rows - 1)
        values = (x, y, min(max(1, int(width)), self.columns - x), min(max(1, int(height)), self.rows - y))
        for box, value in zip(self.boxes, values):
            blocked = box.blockSignals(True); box.setValue(value); box.blockSignals(blocked)
        blocked = self.roi.blockSignals(True)
        self.roi.setPos(values[:2]); self.roi.setSize(values[2:])
        self.roi.blockSignals(blocked); self._show_low_signal()

    def _boxes_changed(self, *_: object) -> None:
        self.set_area(tuple(box.value() for box in self.boxes))

    def _roi_changed(self, *_: object) -> None:
        position, size = self.roi.pos(), self.roi.size()
        for box, value in zip(self.boxes, (position.x(), position.y(), size.x(), size.y())):
            blocked = box.blockSignals(True); box.setValue(int(round(value))); box.blockSignals(blocked)
        self._show_low_signal()


class _ExtractionPage(QWizardPage):
    """Shows one automatic extraction: clusters, histogram and spectra."""

    def __init__(self, wizard: "EndmemberWizard", title: str, subtitle: str, extract, color: str,
                 defaults: ExtractionSettings, *, tolerance: bool) -> None:
        super().__init__()
        self.owner, self.extract, self.color = wizard, extract, color
        self.member: Endmember | None = None
        self.none_found: NoClusterError | None = None    # nothing at this peak: the wizard goes on without it
        self.setTitle(title); self.setSubTitle(subtitle)
        root = QVBoxLayout(self); controls = QHBoxLayout()
        self.tolerance = _energy_box(defaults.primary_tolerance_eV, 0.05) if tolerance else None
        if self.tolerance is not None:
            controls.addWidget(QLabel("Peak within ±")); controls.addWidget(self.tolerance)
            self.tolerance.valueChanged.connect(self.recalculate)
        self.min_area = QSpinBox(); self.min_area.setRange(1, max(1, wizard.od[0].size)); self.min_area.setKeyboardTracking(False)
        self.min_area.setValue(defaults.primary_min_area if tolerance else defaults.secondary_min_area)
        self.min_area.valueChanged.connect(self.recalculate)
        controls.addWidget(QLabel("Minimum cluster size (pixels)")); controls.addWidget(self.min_area)
        self.max_area = QSpinBox(); self.max_area.setRange(0, max(1, wizard.od[0].size)); self.max_area.setKeyboardTracking(False)
        self.max_area.setSpecialValueText("No limit"); self.max_area.setValue(0)
        self.max_area.setToolTip("Larger clusters are not used, e.g. the empty area outside the sample. 0 = no limit.")
        self.max_area.valueChanged.connect(self.recalculate)
        controls.addWidget(QLabel("Maximum")); controls.addWidget(self.max_area); controls.addStretch()
        root.addLayout(controls)
        # Candidates are ranked by normalized OD at the target peak.  Any other
        # change makes a new ranking, so it returns to the first candidate.
        self.rank, self._ranking_key = 1, None
        self.previous_button = QPushButton("◀ Previous candidate"); self.previous_button.clicked.connect(lambda: self._step(-1))
        self.next_button = QPushButton("Next candidate ▶"); self.next_button.clicked.connect(lambda: self._step(1))
        self.next_button.setToolTip("Skip this cluster (e.g. obvious noise) and use the one with the next highest normalized OD.\nSkipped clusters are recorded with the endmember.")
        self.clusters_check = QCheckBox("Show clusters"); self.clusters_check.setChecked(True)
        self.clusters_check.setToolTip("Turn off to see the image alone.")
        self.rank_label = QLabel(); candidates = QHBoxLayout()
        for widget in (self.previous_button, self.rank_label, self.next_button): candidates.addWidget(widget)
        candidates.addStretch(); candidates.addWidget(self.clusters_check); root.addLayout(candidates)
        body = QHBoxLayout(); root.addLayout(body, 1)
        self.image_plot = pg.PlotWidget(); self.image_plot.setAspectLocked(True); self.image_plot.invertY(True)
        self.image = pg.ImageItem(axisOrder="row-major"); self.overlay = pg.ImageItem(axisOrder="row-major")
        self.clusters_check.toggled.connect(self.overlay.setVisible)
        if tolerance:                       # same colors as the peak map in the main window
            positions, colors = peak_energy_stops()
            self.image.setColorMap(pg.ColorMap(positions, np.array(colors, np.ubyte)))
        self.image_plot.addItem(self.image); self.image_plot.addItem(self.overlay); body.addWidget(self.image_plot, 1)
        right = QVBoxLayout(); body.addLayout(right, 1)
        self.histogram = pg.PlotWidget(); self.histogram.setLabel("left", "Pixels"); right.addWidget(self.histogram, 1)
        self.histogram.setLabel("bottom", "Energy of maximum OD (eV)" if tolerance else "OD − pre-edge at the target peak")
        self.spectra = pg.PlotWidget(); self.spectra.setLabel("bottom", "Energy (eV)"); self.spectra.setLabel("left", "Normalized OD")
        right.addWidget(self.spectra, 1)
        self.status = QLabel(); self.status.setWordWrap(True); root.addWidget(self.status)

    def initializePage(self) -> None:
        self.recalculate()

    def isComplete(self) -> bool:
        return self.member is not None or self.none_found is not None

    def _step(self, change: int) -> None:
        self.rank += change; self.recalculate()

    def ranking_key(self, settings: ExtractionSettings) -> dict:
        """Only the settings that affect this page's ranking."""
        other = "secondary_" if self.tolerance is not None else "primary_"
        return {k: v for k, v in vars(settings).items() if not k.startswith((other, "matrix_")) and not k.endswith("_rank")}

    def recalculate(self, *_: object) -> None:
        for plot in (self.histogram, self.spectra):
            plot.clear()
        self.image.clear(); self.overlay.clear(); self.member = self.none_found = None
        settings = self.owner.settings()
        key = self.ranking_key(settings)
        if key != self._ranking_key:
            self._ranking_key, self.rank = key, 1
        settings = replace(settings, **{("primary_rank" if self.tolerance is not None else "secondary_rank"): self.rank})
        try:
            self.member = self.extract(self.owner.od, self.owner.energies, settings)
        except NoClusterError as error:
            self.none_found = error
            self.status.setText(f"<b>{error}</b><br>Next continues without an endmember for this peak; its channel becomes None.")
        except ValueError as error:
            self.status.setText(f"<b>{error}</b>")
        else:
            self._show(self.member, settings)
        count = self.member.candidate_count if self.member is not None else 0
        ranked = settings.cluster_rule == CLUSTER_RULES[0] and count > 0
        self.rank_label.setText(f"Candidate {self.rank} of {count}" if ranked else "Candidate —")
        self.previous_button.setEnabled(ranked and self.rank > 1); self.next_button.setEnabled(ranked and self.rank < count)
        self.completeChanged.emit()

    def _show(self, member: Endmember, settings: ExtractionSettings) -> None:
        feature = member.feature_map; rgba = np.zeros((*member.region.shape, 4), np.ubyte)
        if self.tolerance is not None:
            # Dim everything but the clusters, so that they keep their peak-map colors.
            self.image.setImage(feature, levels=PEAK_ENERGY_LEVELS); rgba[member.clusters <= 0] = (0, 0, 0, 170)
        else:
            self.image.setImage(np.nan_to_num(feature, nan=float(np.nanmin(feature)))); rgba[member.clusters > 0] = (0, 220, 220, 130)
        rgba[member.excluded] = (150, 150, 150, 170)
        # Cyan does not occur in the peak-map colors, unlike yellow.
        rgba[member.region] = (0, 255, 255, 255) if self.tolerance is not None else (*pg.mkColor(self.color).getRgb()[:3], 255)
        self.overlay.setImage(rgba, levels=(0, 255)); self.image_plot.autoRange()
        energies = self.owner.energies; low, high = member.threshold
        finite = feature[np.isfinite(feature)]
        if self.tolerance is not None:
            values, counts = np.unique(finite, return_counts=True)
            width = float(np.min(np.diff(energies))) * 0.9 if len(energies) > 1 else 0.1
            self.histogram.addItem(pg.BarGraphItem(x=values, height=counts, width=width, brush="#8090a0", pen=None))
        else:
            whole = member.histogram_image
            counts, edges = np.histogram(whole[np.isfinite(whole)], bins=256)
            self.histogram.plot(edges, np.log10(counts + 1), stepMode="center", fillLevel=0, brush="#8090a0", pen=None)
            self.histogram.setLabel("left", "log10(pixels + 1)")
        self.histogram.addItem(pg.LinearRegionItem((low, high), movable=False, brush=(255, 208, 32, 60)))
        if self.tolerance is None:
            p = member.parameters
            for text, value, color, height in (("Mode", p["histogram_mode"], "#60d0ff", 0.92), ("Threshold", low, "#ffd020", 0.80),
                                               ("First zero", p["histogram_first_empty"], "#ff80ff", 0.68)):
                self.histogram.addItem(pg.InfiniteLine(value, angle=90, pen=pg.mkPen(color, width=2), label=f"{text} {value:.3g}",
                                                       labelOpts={"position": height, "color": color, "fill": (0, 0, 0, 180), "anchors": [(0, 0.5), (0, 0.5)]}))
        curves = [normalize_spectrum(row, energies, settings) for row in member.candidates]
        # One polyline, broken by NaN, stays fast for hundreds of clusters.
        self.spectra.plot(np.tile(np.append(energies, np.nan), len(curves)),
                          np.concatenate([np.append(c, np.nan) for c in curves]), pen=pg.mkPen("#707880"), connect="finite")
        self.spectra.plot(energies, normalize_spectrum(member.spectrum, energies, settings), pen=pg.mkPen(self.color, width=3))
        target = member.parameters["target_peak_eV"]
        self.spectra.addItem(pg.InfiniteLine(target, angle=90, pen=pg.mkPen("#ffffff", style=pg.QtCore.Qt.PenStyle.DashLine)))
        found, used = ("not dimmed", "cyan") if self.tolerance is not None else ("cyan", "highlighted")
        text = (f"{len(member.candidates)} clusters found ({found}). The endmember is the mean spectrum of "
                f"{int(member.region.sum())} pixels ({used}).")
        sizes = sorted(member.candidate_areas, reverse=True)
        text += " Largest clusters: " + ", ".join(map(str, sizes[:5])) + " pixels."
        chosen = member.parameters.get("selected_cluster")
        if chosen:
            text += f" Normalized OD at the target peak: {chosen['normalized_OD']:.3g}."
        if member.excluded_areas:
            text += (f" Excluded above the maximum size (gray): {len(member.excluded_areas)} "
                     f"({', '.join(map(str, sorted(member.excluded_areas, reverse=True)[:5]))} pixels).")
        if member.edge_areas:
            text += f" Not used because they touch the edge of the sample area (gray): {len(member.edge_areas)}."
        if self.tolerance is None:
            p = member.parameters
            text += (f" Threshold {low:.4g}: midway between the histogram mode ({p['histogram_mode']:.4g}) and the first "
                     f"gray value above it with zero pixels ({p['histogram_first_empty']:.4g}), from the whole image.")
        self.status.setText(text)


class _ReviewPage(QWizardPage):
    def __init__(self, wizard: "EndmemberWizard") -> None:
        super().__init__()
        self.owner = wizard; self.members: list[tuple[str, Endmember]] = []    # (channel, endmember)
        self.setTitle("Review the endmembers")
        self.setSubTitle("Finish registers these endmembers and assigns them to the Y, R and B channels.")
        root = QVBoxLayout(self); self.plot = pg.PlotWidget(); self.plot.addLegend()
        self.plot.setLabel("bottom", "Energy (eV)"); self.plot.setLabel("left", "Normalized OD"); root.addWidget(self.plot, 1)
        self.status = QLabel(); self.status.setWordWrap(True); root.addWidget(self.status)

    def isComplete(self) -> bool:
        return bool(self.members)

    def initializePage(self) -> None:
        self.plot.clear(); self.members = []
        settings, lines = self.owner.settings(), []
        pages = (("Y", self.owner.primary_page, settings.primary_eV), ("R", self.owner.secondary_page, settings.secondary_eV))
        members = [(channel, page.member) for channel, page, _ in pages if page.member is not None]
        absent = [(channel, target) for channel, page, target in pages if page.none_found is not None]
        if not members or len(members) + len(absent) < len(pages):
            self.status.setText("<b>An endmember is missing. Go back and change its settings.</b>")
            self.completeChanged.emit(); return
        try:
            if self.owner.settings_page.matrix_check.isChecked():
                left_out = [page.none_found.excluded for _, page, _ in pages if page.none_found is not None]
                members.append(("B", extract_matrix(self.owner.od, self.owner.energies, settings, [m for _, m in members], left_out)))
        except ValueError as error:
            self.status.setText(f"<b>{error}</b><br>Go back to change the limit or turn off the matrix.")
        else:
            if absent:           # recorded with every endmember of this run
                members = [(channel, replace(m, parameters={**m.parameters, "peaks_without_endmember_eV": [float(t) for _, t in absent]}))
                           for channel, m in members]
            self.members = members; colors = {"Y": PRIMARY_COLOR, "R": SECONDARY_COLOR, "B": MATRIX_COLOR}
            for channel, member in members:
                color = colors[channel]
                self.plot.plot(self.owner.energies, normalize_spectrum(member.spectrum, self.owner.energies, settings),
                               pen=pg.mkPen(color, width=2), name=member.name)
                lines.append(f"{channel}: {member.name} — mean of {int(member.region.sum())} pixels")
            lines += [f"{channel}: None — no cluster was found at {target:g} eV" for channel, target in absent]
            shared = 0 if absent else int((members[0][1].region & members[1][1].region).sum())
            if shared:
                lines.append(f"<b>Warning: the first two endmembers share {shared} pixels, so they may be the same phase.</b>")
            self.status.setText("<br>".join(lines))
        self.completeChanged.emit()


class EndmemberWizard(QWizard):
    """Emits ``endmembersReady([(channel, name, group), ...], settings)`` on Finish."""
    endmembersReady = Signal(object, object)

    def __init__(self, energies_eV, od_stack, pre_edge_range: tuple[float, float], *,
                 input_source: str = "OD", sample_area: tuple[int, int, int, int] | None = None, minimum_signal: float = 0.0, previous: dict | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.energies = np.asarray(energies_eV, float); self.od = np.asarray(od_stack, float); self.input_source = input_source
        self.setWindowTitle(f"muNEXAFS — PTEE endmember wizard (input: {input_source})")
        self.setWizardStyle(QWizard.WizardStyle.ModernStyle)
        defaults = ExtractionSettings(pre_edge_range=tuple(map(float, pre_edge_range)))
        self.settings_page = _SettingsPage(self, defaults)
        self.area_page = _AreaPage(self, sample_area, minimum_signal)
        self.primary_page = _ExtractionPage(
            self, "First endmember", "Pixels whose maximum OD is at the first target peak, grouped into 4-connected clusters.",
            extract_primary, PRIMARY_COLOR, defaults, tolerance=True)
        self.secondary_page = _ExtractionPage(
            self, "Second endmember", "Pixels above the histogram threshold at the second target peak, grouped into 4-connected clusters.",
            extract_secondary, SECONDARY_COLOR, defaults, tolerance=False)
        self.review_page = _ReviewPage(self)
        for page in (self.settings_page, self.area_page, self.primary_page, self.secondary_page, self.review_page):
            self.addPage(page)
        if previous:
            self._restore(previous)
        resize_to_screen(self, 1000, 760)

    def _restore(self, previous: dict) -> None:
        """Start from the settings of an earlier run ("Reset to defaults" still undoes them)."""
        defaults = self.settings_page.defaults
        s = replace(defaults, **{k: v for k, v in previous.items() if k in vars(defaults) and v is not None})
        self.settings_page.show_settings(s)
        self.settings_page.setSubTitle("The settings of the previous run are shown. " + self.settings_page.subTitle())
        for page, kind in ((self.primary_page, "primary"), (self.secondary_page, "secondary")):
            boxes = [(page.min_area, getattr(s, f"{kind}_min_area")), (page.max_area, getattr(s, f"{kind}_max_area") or 0)]
            if page.tolerance is not None:
                boxes.append((page.tolerance, s.primary_tolerance_eV))
            for box, value in boxes:
                blocked = box.blockSignals(True); box.setValue(value); box.blockSignals(blocked)
        # Runs made before this choice existed ranked the clusters differently:
        # start those from the first candidate, with the current default.
        known = "exclude_area_edge" in previous
        if known: self.area_page.edge_check.setChecked(bool(previous["exclude_area_edge"]))
        # A skipped candidate is only the same cluster in the same data.
        if known and previous.get("input_source") == self.input_source:
            for page, rank in ((self.primary_page, s.primary_rank), (self.secondary_page, s.secondary_rank)):
                page.rank, page._ranking_key = rank, page.ranking_key(self.settings())

    def _measured(self, value: float) -> float:
        """Nearest measured energy, so that extraction and mapping use exactly the
        same frames.  Values outside the scan are kept and rejected later."""
        if not self.energies.min() - 0.01 <= value <= self.energies.max() + 0.01:
            return value
        return float(self.energies[np.argmin(np.abs(self.energies - value))])

    def settings(self) -> ExtractionSettings:
        p = self.settings_page
        return ExtractionSettings(
            pre_edge_range=(self._measured(p.pre_low.value()), self._measured(p.pre_high.value())), primary_eV=p.primary.value(),
            primary_tolerance_eV=self.primary_page.tolerance.value(), primary_min_area=self.primary_page.min_area.value(),
            secondary_eV=p.secondary.value(), secondary_min_area=self.secondary_page.min_area.value(),
            normalization=p.normalization.currentText(), band=(self._measured(p.band_low.value()), self._measured(p.band_high.value())),
            cluster_rule=p.rule.currentText(), matrix_min_eV=self._measured(p.matrix_min.value()),
            primary_max_area=self.primary_page.max_area.value() or None,
            secondary_max_area=self.secondary_page.max_area.value() or None,
            primary_rank=self.primary_page.rank, secondary_rank=self.secondary_page.rank,
            sample_area=self.area_page.area(), minimum_signal=self.area_page.signal.value(),
            exclude_area_edge=self.area_page.edge_check.isChecked())

    def accept(self) -> None:
        entries = []
        for channel, member in self.review_page.members:
            group = endmember_group(member); group["analysis_parameters"]["input_source"] = self.input_source
            entries.append((channel, member.name, group))
        self.endmembersReady.emit(entries, self.settings())
        super().accept()
