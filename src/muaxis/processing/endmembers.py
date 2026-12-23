"""Rule-based endmember extraction (the PTEE procedure), independent of the GUI.

Every choice is an explicit parameter and every selection follows a fixed rule,
so the same OD stack and settings always give the same endmembers:

1. Primary endmember: pixels whose maximum OD lies at the target peak (peak map)
   are grouped into 4-connected clusters.
2. Secondary endmember: the OD - pre-edge image at the second target peak is
   thresholded from its histogram and grouped in the same way.
3. In both cases the cluster with the highest normalized OD at the target peak
   supplies the endmember (its mean OD spectrum).
   Clusters above an optional maximum size are not candidates; this removes the
   empty area outside the sample, which tends to form one very large cluster.
4. Matrix: mean OD of the pixels in no cluster (excluded ones included) whose maximum OD lies
   at or above ``matrix_min_eV`` (the sigma* region).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

from .premap import peak_map, pre_edge_subtract
from .segmentation import segment_clusters

NORMALIZATIONS = ("Min–max", "Subtract pre-edge", "Subtract pre-edge + Absolute max",
                  "Subtract pre-edge + mean over band")
CLUSTER_RULES = ("Highest normalized OD at the target peak", "Mean of all clusters")


@dataclass(frozen=True)
class ExtractionSettings:
    pre_edge_range: tuple[float, float]
    primary_eV: float = 288.6
    primary_tolerance_eV: float = 0.2
    primary_min_area: int = 10
    secondary_eV: float = 285.0
    secondary_min_area: int = 10
    normalization: str = NORMALIZATIONS[3]
    band: tuple[float, float] = (291.0, 292.0)
    cluster_rule: str = CLUSTER_RULES[0]
    matrix_min_eV: float = 291.5
    primary_max_area: int | None = None    # None = no upper limit
    secondary_max_area: int | None = None


@dataclass(frozen=True)
class Endmember:
    name: str
    spectrum: NDArray[np.float64]        # mean OD, not normalized
    region: NDArray[np.bool_]            # pixels averaged into the spectrum
    clusters: NDArray[np.int32]          # every candidate cluster (0 = none)
    feature_map: NDArray[np.float64]     # image the clusters were cut from
    source: str
    threshold: tuple[float, float]
    minimum_area: int
    cluster_id: int                      # 1 when the whole region is one group
    parameters: dict
    candidates: NDArray[np.float64] | None = None  # (cluster, energy) mean OD of every cluster
    excluded: NDArray[np.bool_] | None = None      # pixels of the clusters above the maximum size
    candidate_areas: tuple[int, ...] = ()
    excluded_areas: tuple[int, ...] = ()


def normalize_spectrum(row, energies, settings: ExtractionSettings) -> NDArray[np.float64]:
    """Normalize one spectrum exactly as the PTEE mapping step does."""
    row = np.asarray(row, float); e = np.asarray(energies, float)
    if settings.normalization == NORMALIZATIONS[0]:
        lo, hi = np.nanmin(row), np.nanmax(row)
        return (row - lo) / (hi - lo) if hi > lo else np.zeros_like(row)
    lo, hi = sorted(settings.pre_edge_range)
    row = np.maximum(row - np.nanmean(row[(e >= lo) & (e <= hi)]), 0.0)
    if settings.normalization == NORMALIZATIONS[1]:
        return row
    if settings.normalization == NORMALIZATIONS[2]:
        scale = np.nanmax(row)
    else:
        lo, hi = sorted(settings.band)
        scale = np.nanmean(row[(e >= lo) & (e <= hi)])
    return row / scale if np.isfinite(scale) and scale > 0 else np.full_like(row, np.nan)


def histogram_threshold(image, bins: int = 256) -> tuple[float, float, float]:
    """(threshold, mode, first empty gray value) of an image.

    The threshold is midway between the most frequent gray value and the first
    gray value above it with zero frequency.  If no bin is empty, the upper end
    of the histogram is used, above which the frequency is zero.
    """
    values = np.asarray(image, float); values = values[np.isfinite(values)]
    if values.size == 0 or values.min() == values.max():
        raise ValueError("The image is uniform, so no threshold can be derived.")
    counts, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    mode = int(np.argmax(counts))
    empty = np.flatnonzero(counts[mode + 1:] == 0)
    zero = float(centers[mode + 1 + empty[0]]) if empty.size else float(edges[-1])
    return (float(centers[mode]) + zero) / 2, float(centers[mode]), zero


def _frame(energies, target: float) -> int:
    e = np.asarray(energies, float)
    if not e.min() <= target <= e.max():
        raise ValueError(f"{target:g} eV is outside the measured range ({e.min():g}–{e.max():g} eV).")
    return int(np.argmin(np.abs(e - target)))


def _check(energies, s: ExtractionSettings) -> None:
    e = np.asarray(energies, float)
    ranges = []
    if s.normalization != NORMALIZATIONS[0]:
        ranges.append(("pre-edge range", s.pre_edge_range))
    if s.normalization == NORMALIZATIONS[3]:
        ranges.append(("normalization band", s.band))
    for name, (a, b) in ranges:
        if not ((e >= min(a, b)) & (e <= max(a, b))).any():
            raise ValueError(f"The {name} ({a:g}–{b:g} eV) contains no measured energy.")


def _select(od, energies, s, seg, maximum_area, target, name, feature, source, extra) -> Endmember:
    if not len(seg.areas):
        raise ValueError(f"{name}: no cluster of at least {seg.minimum_area} pixels was found. "
                         "Lower the minimum area or change the target peak.")
    keep = np.ones(len(seg.areas), bool) if maximum_area is None else seg.areas <= maximum_area
    if not keep.any():
        raise ValueError(f"{name}: every cluster is larger than the maximum of {maximum_area} pixels "
                         f"(the smallest has {int(seg.areas.min())}). Raise the maximum cluster size.")
    relabel = np.zeros(len(keep) + 1, np.int32)
    relabel[1:][keep] = np.arange(1, int(keep.sum()) + 1)
    labels, profiles = relabel[seg.labels], seg.mean_profiles[keep]
    excluded = (seg.labels > 0) & (labels == 0)
    areas = tuple(int(a) for a in seg.areas[keep]); excluded_areas = tuple(int(a) for a in seg.areas[~keep])
    frame = _frame(energies, target)
    heights = np.array([normalize_spectrum(p, energies, s)[frame] for p in profiles])
    if s.cluster_rule == CLUSTER_RULES[0]:
        if not np.isfinite(heights).any():
            raise ValueError(f"{name}: no cluster could be normalized. Check the normalization settings.")
        cluster_id = int(np.nanargmax(heights)) + 1
        region = labels == cluster_id
        spectrum = profiles[cluster_id - 1]
    else:
        cluster_id, region = 1, labels > 0
        spectrum = np.nanmean(od[:, region], axis=1)
    parameters = {
        "source": source, "threshold": list(seg.threshold), "minimum_area_pixels": seg.minimum_area,
        "maximum_area_pixels": "No limit" if maximum_area is None else int(maximum_area),
        "connectivity": 4, "profile_source": "OD (analysis input)", "target_peak_eV": float(target),
        "energy_eV": float(np.asarray(energies)[frame]), "cluster_rule": s.cluster_rule,
        "candidate_clusters": len(areas), "excluded_cluster_areas": list(excluded_areas),
         "endmember_pixels": int(region.sum()),
        "wizard_settings": settings_record(s), **extra,
    }
    return Endmember(name, spectrum, region, labels, feature, source, seg.threshold,
                     seg.minimum_area, cluster_id, parameters, profiles, excluded, areas, excluded_areas)


def settings_record(s: ExtractionSettings) -> dict:
    return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(s).items()}


def extract_primary(od, energies, s: ExtractionSettings) -> Endmember:
    """Endmember of the pixels whose maximum OD is at the first target peak."""
    _check(energies, s); _frame(energies, s.primary_eV)
    e = np.asarray(energies, float)
    peaks = peak_map(pre_edge_subtract(od, e, s.pre_edge_range), e, (e.min(), e.max()))
    # The small margin keeps grid energies on the edge of the tolerance inside.
    low, high = s.primary_eV - s.primary_tolerance_eV - 1e-6, s.primary_eV + s.primary_tolerance_eV + 1e-6
    seg = segment_clusters(peaks, od, threshold=(low, high), minimum_area=s.primary_min_area)
    return _select(od, e, s, seg, s.primary_max_area, s.primary_eV, f"PTEE {s.primary_eV:g} eV", peaks,
                   "Peak map (PTEE wizard)", {"extraction": "Peak map"})


def extract_secondary(od, energies, s: ExtractionSettings) -> Endmember:
    """Endmember of the pixels above the histogram threshold at the second peak."""
    _check(energies, s)
    e = np.asarray(energies, float); frame = _frame(e, s.secondary_eV)
    image = pre_edge_subtract(od, e, s.pre_edge_range)[frame]
    threshold, mode, zero = histogram_threshold(image)
    seg = segment_clusters(image, od, threshold=(threshold, float(np.nanmax(image))),
                           minimum_area=s.secondary_min_area)
    return _select(od, e, s, seg, s.secondary_max_area, s.secondary_eV, f"PTEE {s.secondary_eV:g} eV", image, "OD - pre-edge",
                   {"extraction": "Histogram threshold", "frame_index": frame, "histogram_bins": 256,
                    "histogram_mode": mode, "histogram_first_empty": zero})


def extract_matrix(od, energies, s: ExtractionSettings, others: list[Endmember]) -> Endmember:
    """Mean of the unassigned pixels without a dominant pi* absorption peak."""
    e = np.asarray(energies, float)
    peaks = peak_map(pre_edge_subtract(od, e, s.pre_edge_range), e, (e.min(), e.max()))
    region = np.isfinite(od).all(axis=0) & (peaks >= s.matrix_min_eV - 1e-6)
    for other in others:
        region &= other.clusters == 0
        if other.excluded is not None:
            region &= ~other.excluded
    if not region.any():
        raise ValueError(f"Matrix: no unassigned pixel has its maximum OD at or above {s.matrix_min_eV:g} eV.")
    threshold = (float(s.matrix_min_eV), float(e.max()))
    return Endmember("PTEE matrix", np.mean(od[:, region], axis=1), region, region.astype(np.int32), peaks,
                     "Peak map (PTEE wizard)", threshold, 1, 1, {
                         "source": "Peak map (PTEE wizard)", "extraction": "Unassigned pixels",
                         "threshold": list(threshold), "minimum_area_pixels": 1,
                         "profile_source": "OD (analysis input)", "endmember_pixels": int(region.sum()),
                         "wizard_settings": settings_record(s)})


def endmember_group(member: Endmember) -> dict:
    """The endmember as a saved segmentation group, holding only its own region."""
    return {
        "profiles": [np.asarray(member.spectrum, float).tolist()],
        "areas": [int(member.region.sum())], "cluster_ids": [member.cluster_id],
        "labels": np.where(member.region, member.cluster_id, 0).astype(int).tolist(),
        "threshold": list(member.threshold), "minimum_area": int(member.minimum_area),
        "analysis_parameters": dict(member.parameters),
    }
