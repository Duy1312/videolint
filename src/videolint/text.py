"""Finding burned-in text, and telling it from signs that are part of the filmed scene."""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .media import Probe, frames_at
from .zones import Rect

MIN_SCORE = 0.6
MIN_HEIGHT = 0.012  # of the frame height; smaller text is unreadable on a phone anyway
NEIGHBOUR = 0.2  # seconds
WORKERS = max(1, min(6, (os.cpu_count() or 4) * 3 // 8))  # with 2 threads each: fastest measured
MOST_SAMPLES = 60

_local = threading.local()


@dataclass(frozen=True)
class TextBox:
    t: float
    text: str
    rect: Rect

    @property
    def middle(self) -> float:
        return (self.rect[1] + self.rect[3]) / 2


@dataclass(frozen=True)
class Reading:
    """Text kept from a set of sampled frames."""

    boxes: list[TextBox]
    times: list[float]
    seen: list[float]  # real timestamps of every frame looked at, neighbours included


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


def read_frame(t: float, frame: np.ndarray) -> list[TextBox]:
    height, width = frame.shape[:2]
    result = _engine()(np.ascontiguousarray(frame), use_cls=False)
    if result.boxes is None or result.txts is None:
        return []
    boxes = []
    for points, text, score in zip(result.boxes, result.txts, result.scores):
        if score < MIN_SCORE or len(text.strip()) < 2:
            continue
        (x0, y0), (x1, y1) = np.min(points, axis=0), np.max(points, axis=0)
        boxes.append(
            TextBox(
                t,
                text.strip(),
                (float(x0 / width), float(y0 / height), float(x1 / width), float(y1 / height)),
            )
        )
    return boxes


def read_frames(frames: list[tuple[float, np.ndarray]]) -> list[list[TextBox]]:
    with ThreadPoolExecutor(WORKERS) as pool:
        return list(pool.map(lambda item: read_frame(*item), frames))


def same_line(a: TextBox, b: TextBox, tolerance: float) -> bool:
    return abs(a.middle - b.middle) <= tolerance and min(a.rect[2], b.rect[2]) > max(a.rect[0], b.rect[0])


def sample_times(duration: float) -> list[float]:
    """Evenly spaced times: two a second, spread wider in long videos."""
    last = max(duration - 0.05, 0.0)
    count = int(min(MOST_SAMPLES, max(6, duration * 2)))
    step = last / count
    return [round(step * i, 4) for i in range(count)]


def read_text(path: Path, info: Probe, times: list[float], min_height: float = MIN_HEIGHT) -> Reading:
    """Text laid over the video at the given times. Signs inside a moving shot are left out."""
    around = {t: [max(0.0, t - NEIGHBOUR), min(max(info.duration - 0.05, 0.0), t + NEIGHBOUR)] for t in times}
    frames = frames_at(path, info, times + [n for pair in around.values() for n in pair])
    distinct = {frames[t][0]: t for t in times}  # several times can land on one frame
    kept_times = sorted(distinct.values())
    found = read_frames([(t, frames[t][1]) for t in kept_times])
    boxes = [box for group in found for box in group if box.rect[3] - box.rect[1] >= min_height]

    once = [b for b in boxes if not any(o.t != b.t and same_line(b, o, 0.025) for o in boxes)]
    look = sorted({n for b in once for n in around[b.t] if frames[n][0] != frames[b.t][0]})
    nearby = dict(zip(look, read_frames([(n, frames[n][1]) for n in look])))

    def stays(box: TextBox) -> bool:
        """A caption stays put for a moment; a sign in a moving shot does not."""
        return any(same_line(box, other, 0.01) for n in around[box.t] for other in nearby.get(n, []))

    dropped = {id(b) for b in once if not stays(b)}
    return Reading(
        [b for b in boxes if id(b) not in dropped],
        kept_times,
        sorted({frames[t][0] for t in [*kept_times, *look]}),
    )
