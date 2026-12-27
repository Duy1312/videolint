"""Where the apps draw their own interface, as fractions of a 9:16 frame.

Numbers from https://github.com/reelsmith/safezone (MIT), checked by its author in 2026-09. They are
approximations: no platform publishes exact sizes for the normal feed, and they move between app versions.
"""

from __future__ import annotations

from itertools import pairwise

Rect = tuple[float, float, float, float]  # left, top, right, bottom

PLATFORMS: dict[str, list[Rect]] = {
    "tiktok": [(0, 0, 1, 0.08), (0.865, 0.40, 1, 0.87), (0, 0.76, 0.865, 0.92), (0, 0.92, 1, 1)],
    "reels": [(0, 0, 1, 0.08), (0.86, 0.52, 1, 0.90), (0, 0.76, 0.86, 0.92), (0, 0.92, 1, 1)],
    "shorts": [(0, 0, 1, 0.08), (0.85, 0.42, 1, 0.90), (0, 0.74, 0.85, 0.92), (0, 0.92, 1, 1)],
}
COVERED = 0.10
ROUNDING = 1e-9


def zones_for(names: list[str]) -> list[Rect]:
    return [zone for name in names for zone in PLATFORMS[name]]


def touches(box: Rect, zone: Rect) -> bool:
    return min(box[2], zone[2]) > max(box[0], zone[0]) and min(box[3], zone[3]) > max(box[1], zone[1])


def covered_fraction(box: Rect, zones: list[Rect]) -> float:
    """Share of the box under the union of the zones, plus whatever is outside the frame."""
    area = (box[2] - box[0]) * (box[3] - box[1])
    if area <= 0:
        return 0.0
    hit = [z for z in zones if touches(box, z)]
    if box[0] < 0 or box[1] < 0 or box[2] > 1 or box[3] > 1:
        hit += [(-9, -9, 0, 9), (1, -9, 9, 9), (-9, -9, 9, 0), (-9, 1, 9, 9)]
    xs = sorted({box[0], box[2], *(min(max(x, box[0]), box[2]) for z in hit for x in (z[0], z[2]))})
    ys = sorted({box[1], box[3], *(min(max(y, box[1]), box[3]) for z in hit for y in (z[1], z[3]))})
    covered = 0.0
    for x0, x1 in pairwise(xs):
        for y0, y1 in pairwise(ys):
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            if any(z[0] < x < z[2] and z[1] < y < z[3] for z in hit):
                covered += (x1 - x0) * (y1 - y0)
    return covered / area


def is_covered(box: Rect, zones: list[Rect]) -> bool:
    return covered_fraction(box, zones) > COVERED + ROUNDING
