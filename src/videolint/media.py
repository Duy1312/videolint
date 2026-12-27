"""Everything that touches ffmpeg: the bundled binary, probing, and small frames for analysis."""

from __future__ import annotations

import re
import subprocess
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

import av
import imageio_ffmpeg
import numpy as np
from av.stream import Disposition

ANALYSIS_WIDTH = 540
ROUNDING = 0.0004  # seconds; timestamps this close are the same. Frames can be 1 ms apart.
UNFIT = re.compile(r"Could not write header .*: (Invalid argument|Not yet implemented)")
SHOWINFO = re.compile(r"^\[Parsed_showinfo_\d+ @ \w+\] n: *\d+ pts: *\S+ pts_time:(\S+)", re.MULTILINE)


class VideolintError(Exception):
    """A problem the user can act on. Shown as one line."""


class UnfitContainer(VideolintError):
    """The file type cannot hold a stream that was to be copied."""


@dataclass(frozen=True)
class Probe:
    """Width and height are as displayed: rotation and non-square pixels are applied.

    Times are on the clock that picture and sound share, so the first frame need not be at 0.
    """

    width: int
    height: int
    fps: float
    stamps: tuple[float, ...]  # when each frame appears
    end: float  # when the last frame ends
    audio_codec: str | None  # of the first sound track
    audio_tracks: int
    hdr: bool
    alpha: bool

    @property
    def has_audio(self) -> bool:
        return self.audio_codec is not None

    @property
    def start(self) -> float:
        return self.stamps[0]

    def shown(self, t: float) -> float:
        """Timestamp of the frame on screen at `t`. A timestamp from `stamps` gives itself."""
        return self.stamps[max(0, bisect_right(self.stamps, t + ROUNDING) - 1)]

    @property
    def odd(self) -> bool:
        return bool(self.width % 2 or self.height % 2)

    @property
    def vertical(self) -> bool:
        return abs(self.width / self.height / (9 / 16) - 1) <= 0.02

    @property
    def analysis_size(self) -> tuple[int, int]:
        return ANALYSIS_WIDTH, max(2, round(self.height * ANALYSIS_WIDTH / self.width / 2) * 2)


def ffmpeg(args: list, **kwargs) -> subprocess.CompletedProcess:
    try:
        program = imageio_ffmpeg.get_ffmpeg_exe()
    except RuntimeError as error:
        raise VideolintError(f"cannot find ffmpeg: {error}") from error
    command = [program, "-hide_banner", "-nostats", "-nostdin", "-y", *map(str, args)]
    done = subprocess.run(command, capture_output=True, check=False, **kwargs)
    if done.returncode:
        lines = done.stderr.decode("utf-8", "replace").replace("Conversion failed!", "").strip().splitlines()
        if any(UNFIT.search(line) for line in lines):
            raise UnfitContainer("this kind of file cannot hold that codec")
        raise VideolintError(f"ffmpeg failed: {lines[-1] if lines else done.returncode}")
    return done


def probe(path: Path) -> Probe:
    if not Path(path).is_file():
        raise VideolintError(f"{path} is not a file" if Path(path).exists() else f"no such file: {path}")
    try:
        with av.open(str(path)) as container:
            videos = [s for s in container.streams.video if not s.disposition & Disposition.attached_pic]
            if not videos:
                raise VideolintError(f"no video in {path}")
            stream = videos[0]
            frame = next(container.decode(stream), None)
            if frame is None:
                raise VideolintError(f"no readable picture in {path}")
            width, height = frame.width, frame.height
            aspect = stream.sample_aspect_ratio
            if aspect and aspect != 1:
                width = round(width * float(aspect))
            if frame.rotation % 180:
                width, height = height, width
            fps = float(stream.average_rate or stream.guessed_rate or 30)
            stamps, end = _timeline(path, 1 / fps)
            alpha = any(c.is_alpha for c in frame.format.components)
            return Probe(
                width=width,
                height=height,
                fps=fps,
                stamps=stamps,
                end=end,
                audio_codec=container.streams.audio[0].codec_context.name
                if container.streams.audio
                else None,
                audio_tracks=len(container.streams.audio),
                hdr=int(frame.color_trc) in (16, 18),  # PQ, HLG
                alpha=alpha,
            )
    except av.error.FFmpegError as error:
        raise VideolintError(f"cannot read {path}: {error.strerror}") from error


def small_frames(path: Path, info: Probe, until: float, select: str = "1") -> list[tuple[float, np.ndarray]]:
    """(time, BGR frame at 540 px wide) for the frames an ffmpeg `select` expression picks, in one decode."""
    width, height = info.analysis_size
    script = f"select='{select}',scale={width}:{height}:flags=area,setsar=1,showinfo"
    done = ffmpeg(
        ["-i", path, "-map", "0:V:0", "-t", f"{until:.3f}", "-vf", script, "-fps_mode", "passthrough",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    )  # fmt: skip
    frames = np.frombuffer(done.stdout, np.uint8).reshape(-1, height, width, 3)
    stamps = [float(found) for found in SHOWINFO.findall(done.stderr.decode("utf-8", "replace"))]
    if len(stamps) < len(frames):  # one more is normal: the filter sees the frame at which -t stops
        raise VideolintError(f"could not read the frame times of {path}")
    return list(zip(stamps, frames))


def frames_at(path: Path, info: Probe, times: list[float]) -> dict[float, tuple[float, np.ndarray]]:
    """For each requested time, the frame on screen then and its real timestamp."""
    shown = {t: info.shown(t) for t in times}
    wanted = sorted(set(shown.values()))
    starts = [t - ROUNDING for t in wanted]

    def picks(low: int, high: int) -> str:
        """The first frame past each start. A balanced tree, since ffmpeg rejects long flat expressions."""
        if high - low == 1:
            return f"gte(t,{starts[low]:.6f})*lt(prev_t,{starts[low]:.6f})"
        middle = (low + high) // 2
        return f"if(lt(t,{starts[middle]:.6f}),{picks(low, middle)},{picks(middle, high)})"

    frames = small_frames(path, info, wanted[-1] + 1, f"eq(n,0)+{picks(0, len(starts))}")
    if not frames:
        raise VideolintError(f"no readable picture in {path}")
    read = np.array([stamp for stamp, _ in frames])
    return {t: frames[int(np.abs(read - stamp).argmin())] for t, stamp in shown.items()}


def _timeline(path: Path, frame: float) -> tuple[tuple[float, ...], float]:
    """When each frame appears, as ffmpeg filters see it, and when the last one ends.

    Refuses half-copied files. ffmpeg reads them without a word and stops where the data stops.
    """
    with av.open(str(path)) as container:
        stream = next(s for s in container.streams.video if not s.disposition & Disposition.attached_pic)
        zero, base = (container.start_time or 0) / av.time_base, stream.time_base
        packets = sorted(
            (float(p.pts * base) - zero, float((p.duration or 0) * base) or frame)
            for p in container.demux(stream)
            if p.pts is not None and not p.is_discard
        )
        if not packets:
            raise VideolintError(f"no readable picture in {path}")
        end = max(start + length for start, length in packets)
        there, claimed = end - packets[0][0], float((stream.duration or 0) * base)
        if claimed - there > 0.5:
            raise VideolintError(f"{path} is incomplete: {there:.1f} of {claimed:.1f} s can be read")
        return tuple(start for start, _ in packets), end
