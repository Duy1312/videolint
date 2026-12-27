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
CLOSE = 0.7  # how near to the target a correction tries to get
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
        # loudnorm refuses measured levels above 0, so very loud sound is turned down first
        down = self.lufs - TARGET if self.lufs > -1 else 0.0
        first = f"volume={-down:.2f}dB," if down else ""
        return (
            f"{first}{LOUDNORM}:measured_I={self.lufs - down:.2f}:measured_TP={self.peak - down:.2f}"
            f":measured_LRA={self.lra}:measured_thresh={self.threshold - down:.2f}:offset={self.offset}:linear=true"
        )


def cut(start: float) -> str:
    return f"atrim=start={start:.6f},asetpts=PTS-{start:.6f}/TB," if start else ""


def measure(path: Path, start: float = 0.0) -> Loudness:
    chain = f"{cut(start)}{LOUDNORM}:print_format=json"
    log = ffmpeg(["-i", path, "-map", "0:a:0", "-af", chain, "-f", "null", "-"])
    text = log.stderr.decode("utf-8", "replace")
    try:
        data = json.loads(text[text.rindex("{") : text.rindex("}") + 1])
        names = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
        return Loudness(*(float(data[name]) for name in names))
    except (ValueError, KeyError) as error:
        raise VideolintError("could not measure the loudness") from error


def correction(path: Path, level: Loudness, start: float = 0.0) -> str:
    """The filter that drops the first `start` seconds and brings the rest to the target.

    Every try is judged on the encoded sound, since plain loudnorm is not always enough: tall peaks can hold
    the level down, and AAC can push peaks back up. What is missing goes on top, behind a limiter.
    `level` is the loudness of the sound after `start`.
    """
    base = f"{cut(start)}{level.filter() + ',' if level.wrong else ''}aresample=48000"
    extra, gain, ceiling = "", 0.0, PEAK
    tries: list[tuple[bool, float, str]] = []
    with tempfile.TemporaryDirectory(prefix="videolint-") as folder:
        even, trial = Path(folder) / "even.wav", Path(folder) / "trial.m4a"
        ffmpeg(["-i", path, "-map", "0:a:0", "-af", base, "-c:a", "pcm_f32le", "-rf64", "auto", even])
        for _ in range(5):
            ffmpeg(["-i", even, "-af", extra.removeprefix(",") or "anull", *AAC, trial])
            now = measure(trial)
            off = TARGET - now.lufs if math.isfinite(now.lufs) else 0.0
            tries.append((now.wrong, abs(off), extra))
            if not now.wrong and (abs(off) <= CLOSE or not level.wrong):
                break
            if abs(off) > CLOSE:
                gain += off
            if now.peak > HIGHEST_PEAK:
                ceiling -= now.peak - HIGHEST_PEAK + 0.3
            extra = (
                f",volume={gain:.2f}dB,aresample=192000,"
                f"alimiter=limit={10 ** (ceiling / 20):.4f}:level=0:attack=5:release=50:latency=1,aresample=48000"
            )
    return base + min(tries)[2]


def over(path: Path, seconds: float) -> bool:
    """True when the sound track has nothing left at `seconds`, not even silence."""
    rest = ["-af", f"atrim=start={seconds:.6f},atrim=end_sample=1", "-f", "f32le", "-"]
    return not ffmpeg(["-i", path, "-map", "0:a:0", *rest]).stdout


def silent_until(path: Path, seconds: float) -> bool:
    """True only when every audio sample before `seconds` is exactly zero, or there is none."""
    done = ffmpeg(["-i", path, "-map", "0:a:0", "-af", f"atrim=end={seconds:.4f}", "-f", "f32le", "-"])
    return not np.frombuffer(done.stdout, np.float32).any()
