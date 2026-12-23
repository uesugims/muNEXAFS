"""Color map of the published peak maps, shared by the viewer and the report."""

from __future__ import annotations

PEAK_ENERGY = "Peak energy (280–300 eV)"
MAP_PALETTES = ("Jet", "Fire", "Grayscale", PEAK_ENERGY)

# The 256 table rows cover 280-300 eV evenly.  Rows 0-85 (up to 286.7 eV) are all
# violet and rows 158-255 (from 292.4 eV) all white, so the colors separate the
# energies between them: crimson is 288.6 eV and orange 290.4 eV.
PEAK_ENERGY_LEVELS = (280.0, 300.0)
_FIRST_ROW = 85
_RAMP = (
    (41, 0, 158), (45, 1, 168), (58, 0, 174), (65, 1, 186), (77, 0, 200), (86, 0, 208),
    (93, 0, 216), (102, 0, 222), (110, 0, 225), (123, 1, 222), (133, 0, 217), (140, 1, 212),
    (148, 0, 204), (152, 0, 190), (159, 1, 184), (164, 0, 172), (167, 1, 158), (173, 0, 149),
    (176, 1, 136), (181, 0, 126), (185, 0, 119), (190, 0, 106), (191, 1, 96), (198, 6, 80),
    (204, 10, 68), (207, 13, 59), (211, 22, 49), (214, 30, 36), (218, 37, 26), (223, 45, 16),
    (227, 55, 6), (232, 64, 2), (235, 70, 2), (240, 78, 1), (244, 85, 1), (247, 94, 1),
    (250, 103, 0), (254, 110, 0), (255, 114, 0), (255, 120, 0), (255, 125, 1), (254, 132, 0),
    (255, 139, 1), (255, 145, 0), (255, 149, 0), (255, 155, 0), (254, 160, 0), (255, 165, 0),
    (255, 168, 2), (255, 176, 1), (254, 179, 0), (255, 187, 0), (255, 192, 0), (255, 198, 0),
    (254, 203, 0), (255, 209, 0), (254, 213, 0), (254, 218, 0), (255, 224, 1), (254, 231, 0),
    (255, 237, 11), (255, 240, 22), (255, 248, 43), (255, 249, 63), (254, 252, 88), (255, 255, 113),
    (255, 255, 136), (254, 255, 159), (254, 255, 183), (255, 255, 206), (255, 255, 219), (255, 255, 240),
    (255, 254, 250), (255, 255, 255),
)


def peak_energy_stops() -> tuple[list[float], list[tuple[int, int, int]]]:
    """Positions (0-1) and RGB colors (0-255) of the peak-energy color map."""
    positions = [0.0, *((_FIRST_ROW + i) / 255 for i in range(len(_RAMP))), 1.0]
    return positions, [_RAMP[0], *_RAMP, _RAMP[-1]]


def fixed_levels(palette: str, layer_name: str) -> list[float] | None:
    """Energy range that the palette requires on a peak map, otherwise None."""
    return list(PEAK_ENERGY_LEVELS) if palette == PEAK_ENERGY and layer_name.startswith("Peak map") else None


def default_display(layer_name: str) -> dict:
    """Palette and levels of a map whose display has not been changed yet."""
    palette = PEAK_ENERGY if layer_name.startswith("Peak map") else "Jet"
    return {"palette": palette, "levels": fixed_levels(palette, layer_name)}
