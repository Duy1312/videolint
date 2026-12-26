"""Loudness."""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .media import VideolintError, ffmpeg

TARGET, PEAK = -14.0, -1.5
QUIETEST, LOUDEST, HIGHEST_PEAK = -16.0, -12.0, -1.0
AAC = ["-c:a", "aac", "-b:a", "256k"]  # at 192k ffmpeg overshoots peaks by up to 0.7 dB
LOUDNORM = f"loudnorm=I={TARGET}:TP={PEAK}:LRA=11"


@dataclass(frozen=True)
class Loudness:
    lufs: float
    peak: float
    lra: float = 0.0
    threshold: float = 0.0
    offset: float = 0.0

    @property
    def state(self) -> str:
        """ok, low, high, peak (level fine, but clips), silent, or unmeasurable (too short to rate)."""
        if math.isinf(self.lufs):
            return (
                "silent" if math.isinf(self.peak) else "peak" if self.peak > HIGHEST_PEAK else "unmeasurable"
            )
        if self.lufs < QUIETEST:
            return "low"
        if self.lufs > LOUDEST:
            return "high"
        return "peak" if self.peak > HIGHEST_PEAK else "ok"

    @property
    def wrong(self) -> bool:
        return self.state in ("low", "high", "peak")

    def filter(self) -> str:
        if math.isinf(self.lufs):
            return f"volume={PEAK - self.peak:.2f}dB"
        return (
            f"{LOUDNORM}:measured_I={self.lufs}:measured_TP={self.peak}:measured_LRA={self.lra}"
            f":measured_thresh={self.threshold}:offset={self.offset}:linear=true"
        )


def measure(path: Path) -> Loudness:
    log = ffmpeg(["-i", path, "-map", "0:a:0", "-af", f"{LOUDNORM}:print_format=json", "-f", "null", "-"])
    text = log.stderr.decode("utf-8", "replace")
    try:
        data = json.loads(text[text.rindex("{") : text.rindex("}") + 1])
        names = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
        return Loudness(*(float(data[name]) for name in names))
    except (ValueError, KeyError) as error:
        raise VideolintError("could not measure the loudness") from error


def correction(path: Path, level: Loudness) -> str:
    """The filter that brings `path` to the target, tried out on the encoded sound.

    Plain loudnorm is not always enough: tall peaks can hold the level down, and AAC can push peaks back
    up. Then the missing gain and a limiter go on top, adjusted until the encoded result is right.
    """
    base, extra = f"{level.filter()},aresample=48000", ""
    gain, ceiling = 0.0, PEAK
    with tempfile.TemporaryDirectory(prefix="videolint-") as folder:
        even, trial = Path(folder) / "even.wav", Path(folder) / "trial.m4a"
        ffmpeg(["-i", path, "-map", "0:a:0", "-af", base, "-c:a", "pcm_f32le", "-rf64", "auto", even])
        for _ in range(5):
            ffmpeg(["-i", even, "-af", extra.removeprefix(",") or "anull", *AAC, trial])
            now = measure(trial)
            if now.state == "low":
                gain += TARGET - now.lufs
            elif now.state == "peak":
                ceiling -= now.peak - HIGHEST_PEAK + 0.3
            else:
                break
            extra = (
                f",volume={gain:.2f}dB,aresample=192000,"
                f"alimiter=limit={10 ** (ceiling / 20):.4f}:level=0:attack=5:release=50:latency=1,aresample=48000"
            )
    return base + extra


def silent_until(path: Path, seconds: float) -> bool:
    """True only when every audio sample before `seconds` is exactly zero, or there is none."""
    done = ffmpeg(["-i", path, "-map", "0:a:0", "-af", f"atrim=end={seconds:.4f}", "-f", "f32le", "-"])
    return not np.frombuffer(done.stdout, np.float32).any()
