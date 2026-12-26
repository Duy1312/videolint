"""Moving the picture so that its text clears the app interface, with as little shrinking as possible."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .zones import Rect

SMALLEST = 70  # percent
HIDDEN = 0.08  # every app covers this much at the top and at the bottom, so it may be cropped there
MARGIN = 0.008


@dataclass(frozen=True)
class Transform:
    """Scaled picture size and position in output pixels. All even, as 4:2:0 video needs."""

    frame: tuple[int, int]
    size: tuple[int, int]
    x: int
    y: int

    @property
    def scale(self) -> float:
        return self.size[1] / self.frame[1]

    def apply(self, r: Rect) -> Rect:
        (W, H), (w, h) = self.frame, self.size
        return (
            (r[0] * w + self.x) / W,
            (r[1] * h + self.y) / H,
            (r[2] * w + self.x) / W,
            (r[3] * h + self.y) / H,
        )

    def invert(self, r: Rect) -> Rect:
        (W, H), (w, h) = self.frame, self.size
        return (
            (r[0] * W - self.x) / w,
            (r[1] * H - self.y) / h,
            (r[2] * W - self.x) / w,
            (r[3] * H - self.y) / h,
        )


def _even(value: float) -> int:
    return round(value / 2) * 2


def _best_offset(rects: np.ndarray, zones: list[Rect], frame, size, margin: float) -> tuple[int, int] | None:
    """Every zone reaches the left or right edge, so for a given y the allowed x form one interval."""
    (W, H), (w, h) = frame, size
    crop = int(HIDDEN * H) // 2 * 2
    ys = np.arange(-crop, H - h + crop + 1, 2)
    top = rects[:, 1] * h + ys[:, None] - margin * H
    bottom = rects[:, 3] * h + ys[:, None] + margin * H
    left, right = rects[:, 0] * w - margin * W, rects[:, 2] * w + margin * W
    low = np.zeros(len(ys))
    high = np.full(len(ys), float(W - w))
    # text may touch the frame edge if it did before, but must not be pushed out of the frame
    bad = ((top < -margin * H) | (bottom > H + margin * H)).any(1)
    for x0, y0, x1, y1 in zones:
        hit = (bottom > y0 * H) & (top < y1 * H)
        if x0 <= 0 and x1 >= 1:
            bad |= hit.any(1)
        elif x1 >= 1:  # stay to the left of the button column
            high = np.minimum(high, np.where(hit, x0 * W - right, np.inf).min(1))
        else:
            low = np.maximum(low, np.where(hit, x1 * W - left, -np.inf).max(1))
    low, high = np.ceil(low / 2) * 2, np.floor(high / 2) * 2
    ok = ~bad & (low <= high)
    if not ok.any():
        return None
    centre_x, centre_y = (W - w) / 2, (H - h) / 2
    xs = np.clip(_even(centre_x), low, high)
    cost = np.where(ok, np.abs(xs - centre_x) + np.abs(ys - centre_y), np.inf)
    best = int(cost.argmin())
    return int(xs[best]), int(ys[best])


def solve(rects: list[Rect], zones: list[Rect], frame: tuple[int, int]) -> Transform | None:
    """The largest picture, then the smallest move, that puts every rect clear of every zone."""
    if not rects:
        return Transform(frame, frame, 0, 0)
    array = np.array(rects, dtype=float)
    for margin in (MARGIN, 0.0):
        for percent in range(100, SMALLEST - 1, -1):
            size = _even(frame[0] * percent / 100), _even(frame[1] * percent / 100)
            offset = _best_offset(array, zones, frame, size, margin)
            if offset:
                return Transform(frame, size, *offset)
    return None


def write_mask(t: Transform, path: Path) -> None:
    """Alpha for the picture: soft only along edges where the frame shows something behind it."""
    (W, H), (w, h) = t.frame, t.size
    soft = max(2, round(W * 0.024))

    def ramp(length: int, start_gap: bool, end_gap: bool) -> np.ndarray:
        line = np.ones(length)
        fade = np.linspace(0, 1, soft)
        fade = fade * fade * (3 - 2 * fade)
        if start_gap:
            line[:soft] = fade
        if end_gap:
            line[-soft:] = np.minimum(line[-soft:], fade[::-1])
        return line

    mask = np.outer(ramp(h, t.y > 0, t.y + h < H), ramp(w, t.x > 0, t.x + w < W))
    Image.fromarray((mask * 255).round().astype(np.uint8), "L").save(path)


def filtergraph(t: Transform, source: str, mask: str, out: str) -> str:
    """`source` is the video label, `mask` the image from write_mask. Edges are filled with a blurred smear."""
    (W, H), (w, h) = t.frame, t.size
    small_w, small_h = _even(W / 4), _even(H / 4)
    x0, y0 = max(0, t.x), max(0, t.y)
    x1, y1 = min(W, t.x + w), min(H, t.y + h)
    # Even numbers only: `pad` rounds odd ones for 4:2:0 and leaves a black column that would get smeared.
    left, top = _even(x0 / 4), _even(y0 / 4)
    seen_w = min(small_w - left, _even((x1 - x0) / 4))
    seen_h = min(small_h - top, _even((y1 - y0) / 4))
    right, bottom = small_w - left - seen_w, small_h - top - seen_h
    return (
        f"[{source}]split[front][back];"
        f"[back]scale={w}:{h}:flags=bilinear,crop={x1 - x0}:{y1 - y0}:{x0 - t.x}:{y0 - t.y},"
        f"scale={seen_w}:{seen_h}:flags=area,pad={small_w}:{small_h}:{left}:{top},"
        f"fillborders=left={left}:right={right}:top={top}:bottom={bottom}:mode=smear,"
        f"gblur=sigma=9,scale={W}:{H}:flags=bicubic,setsar=1[behind];"
        f"[front]scale={w}:{h}:flags=lanczos,setsar=1[sized];"
        f"[{mask}]format=gray[alpha];[sized][alpha]alphamerge[cut];"
        f"[behind][cut]overlay={t.x}:{t.y}[{out}]"
    )
