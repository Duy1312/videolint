"""A black start: the first thing a viewer sees in the feed is nothing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import silent_until
from .media import Probe, small_frames
from .text import read_frames

DARK = 80  # a frame is black when its brightest pixel is below this
FLAT = 2  # brightest minus darkest pixel; more than this could be faint text
LONGEST = 2.0  # seconds; longer is probably meant


@dataclass(frozen=True)
class BlackOpening:
    seconds: float
    silent: bool | None  # None when it was not looked at
    whole: bool = False  # nothing else was seen

    @property
    def fixable(self) -> bool:
        return not self.whole and self.seconds <= LONGEST


def stretch(frame: np.ndarray) -> np.ndarray:
    """Raise the contrast to the full range; OCR misses near-black text without it."""
    low, high = int(frame.min()), int(frame.max())
    return ((frame.astype(np.float32) - low) * (255 / (high - low))).astype(np.uint8)


def detect(path: Path, info: Probe) -> BlackOpening | None:
    frames = small_frames(path, info, LONGEST + 0.5)
    lit = next((i for i, (_, frame) in enumerate(frames) if frame.max() >= DARK), len(frames))
    dim = [i for i in range(lit) if np.ptp(frames[i][1]) > FLAT]
    written = [
        i
        for i, boxes in zip(
            dim, read_frames([(frames[i][0], stretch(frames[i][1])) for i in dim], shortest=1)
        )
        if boxes
    ]
    dark = written[0] if written else lit
    if dark == 0:
        return None
    if dark == len(frames):
        return BlackOpening(min(info.duration, LONGEST + 0.5), None, whole=True)
    seconds = frames[dark][0]
    silent = not info.has_audio or silent_until(path, seconds)
    return BlackOpening(seconds, silent)
