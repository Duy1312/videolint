"""Everything that touches ffmpeg: the bundled binary, probing, and small frames for analysis."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import av
import imageio_ffmpeg
import numpy as np
from av.stream import Disposition

ANALYSIS_WIDTH = 540
SHOWINFO = re.compile(r"^\[Parsed_showinfo_\d+ @ \w+\] n: *\d+ pts: *\S+ pts_time:(\S+)", re.MULTILINE)


class VideolintError(Exception):
    """A problem the user can act on. Shown as one line."""


@dataclass(frozen=True)
class Probe:
    """Width and height are as displayed: rotation and non-square pixels are applied."""

    width: int
    height: int
    fps: float
    duration: float
    audio_codec: str | None  # of the first sound track
    audio_tracks: int
    hdr: bool
    alpha: bool

    @property
    def has_audio(self) -> bool:
        return self.audio_codec is not None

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
        lines = done.stderr.decode("utf-8", "replace").strip().splitlines()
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
                width = round(width * float(aspect) / 2) * 2
            if frame.rotation % 180:
                width, height = height, width
            duration = float(stream.duration * stream.time_base) if stream.duration else 0.0
            if not duration and container.duration:
                duration = container.duration / av.time_base
            if not duration:
                raise VideolintError(f"cannot tell how long {path} is")
            alpha = any(c.is_alpha for c in frame.format.components)
            return Probe(
                width=width,
                height=height,
                fps=float(stream.average_rate or stream.guessed_rate or 30),
                duration=duration,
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
    stamps = np.array(frame_stamps(path))
    if not len(stamps):
        raise VideolintError(f"no readable picture in {path}")
    shown = {t: float(stamps[max(0, np.searchsorted(stamps, t + 0.001, "right") - 1)]) for t in times}
    wanted = sorted(set(shown.values()))
    starts = [t - 0.0005 for t in wanted]

    def picks(low: int, high: int) -> str:
        """The first frame past each start. A balanced tree, since ffmpeg rejects long flat expressions."""
        if high - low == 1:
            return f"gte(t,{starts[low]:.5f})*lt(prev_t,{starts[low]:.5f})"
        middle = (low + high) // 2
        return f"if(lt(t,{starts[middle]:.5f}),{picks(low, middle)},{picks(middle, high)})"

    frames = small_frames(path, info, wanted[-1] + 1, f"eq(n,0)+{picks(0, len(starts))}")
    if not frames:
        raise VideolintError(f"no readable picture in {path}")
    read = np.array([stamp for stamp, _ in frames])
    return {t: frames[int(np.abs(read - stamp).argmin())] for t, stamp in shown.items()}


def _picture_packets(path: Path) -> tuple[list[tuple[float, float]], float]:
    """(start, length) of every frame as ffmpeg filters see it, and the length the file claims to have."""
    try:
        with av.open(str(path)) as container:
            stream = next(s for s in container.streams.video if not s.disposition & Disposition.attached_pic)
            start, base = (container.start_time or 0) / av.time_base, stream.time_base
            packets = [
                (float(p.pts * base) - start, float((p.duration or 0) * base))
                for p in container.demux(stream)
                if p.pts is not None and not p.is_discard
            ]
            return sorted(packets), float((stream.duration or 0) * base)
    except av.error.FFmpegError as error:
        raise VideolintError(f"cannot read {path}: {error.strerror}") from error


def frame_stamps(path: Path) -> list[float]:
    return [start for start, _ in _picture_packets(path)[0]]


def check_complete(path: Path) -> None:
    """Refuse half-copied files. ffmpeg reads them without a word and stops where the data stops."""
    packets, claimed = _picture_packets(path)
    there = max((start + length for start, length in packets), default=0.0) - (
        packets[0][0] if packets else 0
    )
    if claimed - there > 0.5:
        raise VideolintError(f"{path} is incomplete: {there:.1f} of {claimed:.1f} s can be read")
