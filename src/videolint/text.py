"""Finding burned-in text, and telling it from signs that are part of the filmed scene."""

from __future__ import annotations

import os
import re
import threading
import unicodedata
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path

import numpy as np

from .media import Probe, VideolintError, frames_at
from .zones import Rect

MIN_SCORE = 0.6
SHORTEST = 2  # characters
WIDE = 1.5  # width / height; what it cannot read is surely text when it is this wide
NARROW = 1.2  # windows, eyes and most keyboard keys are narrower than this
KEYS = 3  # with this many other shapes under WIDE on the same row, it is a row of keys
UNREAD = "(text it cannot read)"
MIN_HEIGHT = 0.012  # of the frame height; smaller text is unreadable on a phone anyway
NEIGHBOUR = 0.2  # seconds
OFTEN = 3  # sampled frames; what it cannot read is a caption when it is in the same place this many times
WORKERS = max(1, min(6, (os.cpu_count() or 4) * 3 // 8))  # with 2 threads each: fastest measured
MOST_SAMPLES = 60

_local = threading.local()


@dataclass(frozen=True)
class TextBox:
    t: float
    text: str  # empty when there is text that the model cannot read
    rect: Rect
    unsure: bool = False  # it may be something else than text

    @property
    def label(self) -> str:
        return self.text or UNREAD

    @property
    def middle(self) -> float:
        return (self.rect[1] + self.rect[3]) / 2


@dataclass(frozen=True)
class Reading:
    """Text kept from a set of sampled frames."""

    boxes: list[TextBox]
    times: list[float]
    seen: list[float]  # real timestamps of every frame looked at, neighbours included
    unsure: list[TextBox] = field(default_factory=list)  # what may be text, not among the boxes


def _engine():
    if not hasattr(_local, "engine"):
        from rapidocr import RapidOCR

        _local.engine = RapidOCR(
            params={
                "Global.log_level": "critical",
                "Det.limit_side_len": 640,
                "Det.limit_type": "max",
                "EngineConfig.onnxruntime.intra_op_num_threads": 2,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            }
        )
    return _local.engine


def find_text(t: float, frame: np.ndarray, shortest: int = SHORTEST) -> list[TextBox]:
    """Lines it can read, lines it cannot, and what may be a line."""
    height, width = frame.shape[:2]
    frame = np.ascontiguousarray(frame)
    try:
        # Two calls, as the one that reads hides what it could not read. The engine keeps these switches.
        found = _engine()(frame, use_det=True, use_cls=False, use_rec=False).boxes
        if found is None:
            return []
        result = _engine()(frame, use_det=True, use_cls=False, use_rec=True)
    except Exception as error:  # the engine wraps its failures in classes of its own
        lines = str(error).strip().splitlines() or [type(error).__name__]  # may hold a whole traceback
        raise VideolintError(f"text recognition failed: {lines[-1].strip()}") from error

    def corners(points: np.ndarray) -> Rect:
        return (*map(float, np.min(points, axis=0)), *map(float, np.max(points, axis=0)))

    boxes: dict[Rect, tuple[str, bool]] = {}
    if result.boxes is not None and result.txts is not None:
        for points, text, score in zip(result.boxes, result.txts, result.scores):
            if score >= MIN_SCORE and len(text.strip()) >= shortest:
                boxes[corners(points)] = text.strip(), False
    places = [corners(points) for points in found]
    boxes |= {place: ("", not _like_a_line(place, places)) for place in places if place not in boxes}
    return [
        TextBox(t, text, (x0 / width, y0 / height, x1 / width, y1 / height), unsure)
        for (x0, y0, x1, y1), (text, unsure) in boxes.items()
    ]


def _shape(box: Rect) -> float:
    return (box[2] - box[0]) / max(box[3] - box[1], 1)


def _like_a_line(box: Rect, places: list[Rect]) -> bool:
    if _shape(box) >= WIDE:
        return True
    middle = (box[1] + box[3]) / 2
    row = [o for o in places if o != box and o[1] < middle < o[3] and _shape(o) < WIDE]
    return _shape(box) >= NARROW and len(row) < KEYS


def read_frame(t: float, frame: np.ndarray, shortest: int = SHORTEST) -> list[TextBox]:
    """Every line of text in the frame, also in scripts that the model finds but cannot read."""
    return [box for box in find_text(t, frame, shortest) if not box.unsure]


def _plain(text: str, keep: str = "") -> str:
    """Letters, marks and digits only, so that case, spaces and punctuation do not matter."""
    text = unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", text).casefold())
    return "".join(c for c in text if c in keep or unicodedata.category(c)[0] in "LMN")


def ignorer(ignore: Sequence[str]) -> Callable[[TextBox], bool]:
    """Tells whether a whole line is one the user wants left out. `*` stands for any characters.

    Lines it cannot read are left out only when their label is given in full, and then all of them.
    """
    unread = any(_plain(value, "*") == _plain(UNREAD) for value in ignore)
    patterns = [".*".join(map(re.escape, _plain(value, "*").split("*"))) for value in ignore]
    return lambda box: any(re.fullmatch(p, _plain(box.text)) for p in patterns) if box.text else unread


def read_closer(t: float, frame: np.ndarray, place: Rect) -> list[TextBox]:
    """Look only at the strip around `place`. Small text missed in the whole frame is found this way."""
    height = frame.shape[0]
    middle = (place[1] + place[3]) / 2 * height
    top, bottom = max(0, round(middle - 0.1 * height)), min(height, round(middle + 0.1 * height))
    start, share = top / height, (bottom - top) / height
    return [
        replace(b, rect=(b.rect[0], start + b.rect[1] * share, b.rect[2], start + b.rect[3] * share))
        for b in find_text(t, frame[top:bottom])
    ]


@cache
def _pool() -> ThreadPoolExecutor:
    """One pool for the whole run: each of its threads keeps the model it has loaded."""
    return ThreadPoolExecutor(WORKERS)


def find_frames(frames: list[tuple[float, np.ndarray]]) -> list[list[TextBox]]:
    return list(_pool().map(lambda item: find_text(*item), frames))


def read_frames(frames: list[tuple[float, np.ndarray]], shortest: int = SHORTEST) -> list[list[TextBox]]:
    return list(_pool().map(lambda item: read_frame(*item, shortest), frames))


def same_line(a: TextBox, b: TextBox, tolerance: float) -> bool:
    return abs(a.middle - b.middle) <= tolerance and min(a.rect[2], b.rect[2]) > max(a.rect[0], b.rect[0])


def sample_times(end: float, start: float = 0.0) -> list[float]:
    """Evenly spaced times: two a second, spread wider in long videos."""
    length = max(end - 0.05 - start, 0.0)
    count = int(min(MOST_SAMPLES, max(6, (end - start) * 2)))
    return [round(start + length / count * i, 4) for i in range(count)]


def neighbours(t: float, info: Probe, usable: list[float]) -> list[float]:
    """The frames shortly before and after `t`, as far as there are usable ones."""
    found = []
    for side in (-1, 1):
        shown = info.shown(t + side * NEIGHBOUR)
        near = [s for s in usable if 0 < (s - t) * side <= 2 * NEIGHBOUR]
        if shown != t and shown in usable:
            found.append(shown)
        elif near:
            found.append(min(near, key=lambda s: abs(s - t - side * NEIGHBOUR)))
    return found


def read_text(
    path: Path,
    info: Probe,
    times: list[float],
    min_height: float = MIN_HEIGHT,
    usable: list[float] | None = None,
) -> Reading:
    """Text laid over the video at the given times. Signs inside a moving shot are left out.

    What it cannot read and sees only once or twice may as well be a pattern on clothes, so that is unsure.

    `usable`: the frames that may be looked at besides those asked for; all of them by default.
    """
    asked = sorted({info.shown(t) for t in times})
    around = {t: neighbours(t, info, list(info.stamps) if usable is None else usable) for t in asked}
    frames = frames_at(path, info, sorted({*asked, *(n for near in around.values() for n in near)}))

    def find(times: list[float]) -> dict[float, list[TextBox]]:
        return dict(zip(times, find_frames([(t, frames[t][1]) for t in times])))

    found = find(asked)
    large = [box for t in asked for box in found[t] if box.rect[3] - box.rect[1] >= min_height]
    boxes = [box for box in large if not box.unsure]
    often = min(OFTEN, len(asked))

    def seen_again(box: TextBox) -> tuple[bool, bool]:
        """Is the line in another sample too? And is it proven: there often, or read twice?"""
        times = {box.t}
        for other in boxes:
            if other.t != box.t and same_line(box, other, 0.025):
                times.add(other.t)
                if len(times) >= often or (box.text and other.text):
                    return True, True
        return len(times) > 1, len(times) >= often

    known = [(box, *seen_again(box)) for box in boxes]
    # Look beside a frame only where that can still change the answer.
    open_ones = [box for box, again, proven in known if not again or (box.text and not proven)]
    look = sorted({n for box in open_ones for n in around[box.t]} - set(asked))
    found |= find(look)

    kept, unsure = [], [b for b in large if b.unsure]
    for box, again, proven in known:
        near = around[box.t]
        beside = [o for n in near for o in found.get(n, []) if same_line(box, o, 0.01)]
        if near and not beside and not again:
            continue  # a caption stays put for a moment; a sign in a moving shot does not
        if proven or (box.text and (not near or any(o.text for o in beside))):
            kept.append(box)
        else:
            unsure.append(replace(box, unsure=True))
    return Reading(kept, asked, sorted({*asked, *look}), unsure)
