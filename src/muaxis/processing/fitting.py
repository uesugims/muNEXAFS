"""Reference-spectrum R² matching and RGBY score maps."""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from numpy.typing import NDArray

# Display colours of the R, G, B and Y channels.  "Standard" is the pure-primary
# palette used before the colours became adjustable.
CHANNEL_PALETTES = {
    "Standard": ("#ff0000", "#00ff00", "#0000ff", "#ffff00"),
    "Bright": ("#ff5050", "#40e070", "#50a8ff", "#ffe030"),
    "Color-blind safe": ("#d55e00", "#009e73", "#56b4e9", "#f0e442"),
}
DEFAULT_CHANNEL_COLORS = CHANNEL_PALETTES["Standard"]


def compose_rgby(weights: NDArray[np.float64], colors=DEFAULT_CHANNEL_COLORS) -> NDArray[np.float32]:
    """Mix (4, y, x) channel weights into an RGBA map with "#rrggbb" colours.

    The alpha is straight (not premultiplied), as Qt, PNG and matplotlib expect:
    over black, a channel of weight w appears at brightness w.  Unassigned
    pixels are fully transparent.
    """
    rgb = np.array([[int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)] for c in colors])
    out = np.empty((*weights.shape[1:], 4), np.float32)
    shown = np.clip(np.einsum("cyx,ck->yxk", weights, rgb), 0, 1)  # colour over black
    # Overlapping channels can add up to more than the largest single weight.
    alpha = np.maximum(np.max(weights, axis=0), shown.max(axis=-1))[..., None]
    out[..., :3] = np.divide(shown, alpha, out=np.zeros_like(shown), where=alpha > 0)
    out[..., 3:] = alpha
    return out


@dataclass(frozen=True, slots=True)
class SpectralFitResult:
    r2: NDArray[np.float64]          # (reference, y, x)
    rgb_y: NDArray[np.float32]       # (y, x, 4) display colors, straight alpha
    references: NDArray[np.float64]  # (reference, energy)
    r2_floor: float
    normalization: str
    effective_references: NDArray[np.float64] | None = None
    raw_references: NDArray[np.float64] | None = None
    analysis_parameters: dict = field(default_factory=dict)
    weights: NDArray[np.float64] | None = None  # (4, y, x) R, G, B, Y weights, for recolouring

def _normalize(a: NDArray[np.float64], mode: str) -> NDArray[np.float64]:
    if mode == "None": return a
    lo = np.nanmin(a, axis=-1, keepdims=True); hi = np.nanmax(a, axis=-1, keepdims=True)
    if mode == "Min–max": return np.divide(a-lo, hi-lo, out=np.zeros_like(a), where=hi != lo)
    # Area-normalized spectra are useful when absolute OD should be removed.
    return np.divide(a, np.nanmax(np.abs(a), axis=-1, keepdims=True), out=np.zeros_like(a), where=np.nanmax(np.abs(a), axis=-1, keepdims=True) != 0)

def spectral_r2_map(od_stack: NDArray[np.float64], energies_eV: NDArray[np.float64], references: NDArray[np.float64], reference_energies: NDArray[np.float64] | None = None, *, normalization: str = "Min–max", r2_floor: float = 0.9, classifier: str = "R2", single_phase: bool = False, channel_colors=DEFAULT_CHANNEL_COLORS) -> SpectralFitResult:
    od = np.asarray(od_stack, float); refs = np.asarray(references, float)
    if od.ndim != 3 or refs.ndim != 2 or refs.shape[0] not in (3, 4): raise ValueError("od_stack=(energy,y,x), references=(3 or 4,energy)")
    e = np.asarray(energies_eV, float)
    if reference_energies is not None:
        re = np.asarray(reference_energies, float)
        refs = np.asarray([np.interp(e, re, row, left=np.nan, right=np.nan) for row in refs])
    y = _normalize(od.reshape(od.shape[0], -1).T, normalization)
    active_refs = np.isfinite(refs).all(axis=1)
    # None-selected RGBY channels are represented by NaN rows and contribute
    # no score or color to the resulting map.
    safe_refs = np.where(np.isfinite(refs), refs, 0.0)
    r = _normalize(safe_refs, normalization)
    valid = np.isfinite(y).all(axis=1)
    scores = np.full((refs.shape[0], y.shape[0]), np.nan)
    # Each pixel is scored against every active reference; the score's meaning
    # depends on the classifier (all: higher = better match, so the floor,
    # single-phase argmax and RGBY logic below are shared):
    #   R2  – coefficient of determination (default): residual vs pixel variance.
    #   SAM – spectral-angle mapper: cosine similarity after mean removal.
    #   LCF – non-negative linear-combination fit: fractional abundance of the
    #         reference (fast OLS + clip, not per-pixel NNLS).
    if classifier == "SAM":
        yc = y - y.mean(axis=1, keepdims=True)
        yn = np.linalg.norm(np.nan_to_num(yc), axis=1)
        for i in range(refs.shape[0]):
            if not active_refs[i]:
                continue
            rc = r[i] - r[i].mean(); rn = float(np.linalg.norm(rc))
            num = np.nan_to_num(yc) @ rc
            cos = np.divide(num, yn * rn, out=np.zeros_like(num), where=(yn * rn) > 0)
            scores[i, valid] = cos[valid]
    elif classifier == "LCF":
        act = np.flatnonzero(active_refs)
        if act.size:
            A = r[act].T                                             # (energy, n_active)
            sol, *_ = np.linalg.lstsq(A, np.nan_to_num(y[valid].T), rcond=None)  # (n_active, npix)
            sol = np.clip(sol, 0.0, None)
            frac = sol / np.clip(sol.sum(axis=0, keepdims=True), 1e-12, None)
            for j, i in enumerate(act):
                scores[i, valid] = frac[j]
    else:  # "R2"
        denom = np.sum((y-y.mean(axis=1, keepdims=True))**2, axis=1)
        for i in range(refs.shape[0]):
            if not active_refs[i]:
                continue
            residual = np.sum((y-r[i])**2, axis=1)
            ratio = np.divide(residual[valid], denom[valid], out=np.zeros_like(residual[valid]), where=denom[valid] > 0)
            scores[i, valid] = np.where(denom[valid] > 0, 1.0 - ratio, 0.0)
    scores = scores.reshape((refs.shape[0],) + od.shape[1:])
    weights = np.clip((scores-r2_floor) / max(1e-12, 1-r2_floor), 0, 1)
    weights[~np.isfinite(weights)] = 0.0
    if single_phase:
        # Single-phase assignment (winner-take-all): each pixel is assigned to
        # the reference with the highest R², keeping only that channel's weight
        # and zeroing the others, so the map shows one phase per pixel rather
        # than a blended mixture.  A pixel whose best match is below the floor
        # has zero weight everywhere and stays unassigned.
        finite_scores = np.where(np.isfinite(scores), scores, -np.inf)
        winner = np.argmax(finite_scores, axis=0)
        yy, xx = np.indices(winner.shape)
        kept = np.zeros_like(weights)
        kept[winner, yy, xx] = weights[winner, yy, xx]
        weights = kept
    if refs.shape[0] == 3: weights = np.concatenate([weights, np.zeros((1,)+weights.shape[1:])])
    rgb_y = compose_rgby(weights, channel_colors)
    effective = np.where(active_refs[:, None], r, np.nan)
    return SpectralFitResult(scores, rgb_y, refs, float(r2_floor), normalization,
                             effective_references=effective, weights=weights)
