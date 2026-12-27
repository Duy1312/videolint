from __future__ import annotations

import os
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import av
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from videolint import text
from videolint.media import ffmpeg

FONT = str(files("videolint") / "assets" / "Figtree.ttf")

if "PYTEST_XDIST_WORKER" in os.environ:
    text.WORKERS = 1  # the tests themselves run side by side


@dataclass
class Words:
    """A line of text centred at (x, y), fractions of the frame, shown from `start` to `end` seconds."""

    text: str
    y: float
    start: float = 0
    end: float = 99
    size: float = 0.045  # of the frame height
    grey: int = 255
    x: float = 0.5
    move: float = 0  # frame heights per second
    flip: bool = False  # upside down: found as text, but the model cannot read it


@pytest.fixture
def clip(tmp_path):
    def make(
        *words: Words,
        name: str = "clip.mp4",
        size: tuple[int, int] = (360, 640),
        seconds: float = 3,
        fps: float = 30,
        picture: str = "color=0x3A6EA5",
        audio: str | None = None,
        filters: str = "null",
        audio_filters: str = "anull",
        extra: list | None = None,
    ) -> Path:
        w, h = size
        joiner = ":" if "=" in picture else "="
        args = ["-f", "lavfi", "-t", seconds, "-i", f"{picture}{joiner}s={w}x{h}:r={fps}"]
        graph, last = [f"[0:v]{filters},format=yuv420p[v0]"], "v0"
        for i, item in enumerate(words, 1):
            image = Image.new("RGBA", size)
            font = ImageFont.truetype(FONT, round(item.size * h))
            ImageDraw.Draw(image).text(
                (w * item.x, h * item.y), item.text, font=font, fill=(item.grey,) * 3, anchor="mm"
            )
            if item.flip:
                band = (0, round(h * (item.y - item.size)), w, round(h * (item.y + item.size)))
                image.paste(image.crop(band).transpose(Image.Transpose.FLIP_TOP_BOTTOM), band)
            png = tmp_path / f"{name}.{i}.png"
            image.save(png)
            args += ["-i", png]
            graph.append(
                f"[{last}][{i}:v]overlay=y='{item.move * h}*(t-{item.start})'"
                f":enable='gte(t,{item.start - 0.001})*lt(t,{item.end - 0.001})'[v{i}]"
            )
            last = f"v{i}"
        if audio:
            args += ["-f", "lavfi", "-t", seconds, "-i", audio]
            graph.append(f"[{len(words) + 1}:a]{audio_filters}[a]")
            args += ["-filter_complex", ";".join(graph), "-map", f"[{last}]", "-map", "[a]", "-c:a", "aac"]
        else:
            args += ["-filter_complex", ";".join(graph), "-map", f"[{last}]"]
        out = tmp_path / name
        args += ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p"]
        ffmpeg([*args, *(extra or []), out])
        return out

    return make


GOOD_SOUND = "sine=f=440:r=48000,volume=8dB"


def pictures(path: Path) -> list[tuple[float, np.ndarray]]:
    """Every decoded frame with its own timestamp."""
    with av.open(str(path)) as c:
        return [(f.time, f.to_ndarray(format="rgb24")) for f in c.decode(c.streams.video[0])]


def stamps(path: Path) -> list[float]:
    with av.open(str(path)) as c:
        return [f.time for f in c.decode(c.streams.video[0])]


def packets(path: Path) -> list[bytes]:
    with av.open(str(path)) as c:
        return [bytes(p) for p in c.demux(c.streams.video[0]) if p.size]


def sound(path: Path) -> np.ndarray:
    """Mono samples from time 0 on, with silence for any gap before the sound starts."""
    late = "aresample=48000:async=1:first_pts=0"
    raw = ffmpeg(["-i", path, "-map", "0:a:0", "-af", late, "-ac", 1, "-f", "f32le", "-"]).stdout
    return np.frombuffer(raw, np.float32)
