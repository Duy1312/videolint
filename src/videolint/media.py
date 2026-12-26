"""Everything that touches ffmpeg: the bundled binary, probing, and small frames for analysis."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import av
import imageio_ffmpeg
import numpy as np
from av.stream import Disposition

ANALYSIS_WIDTH = 540


class VideolintError(Exception):
    """A problem the user can act on. Shown as one line."""


@dataclass(frozen=True)
class Probe:
    """Width and height are as displayed: rotation and non-square pixels are applied."""

    width: int
    height: int
    fps: float
    duration: float
    audio_codec: str | None
    hdr: bool
    alpha: bool

    @property
    def has_audio(self) -> bool:
        return self.audio_codec is not None

    @property
    def vertical(self) -> bool:
        return abs(self.width / self.height / (9 / 16) - 1) <= 0.02

    @property
    def analysis_size(self) -> tuple[int, int]:
        return ANALYSIS_WIDTH, max(2, round(self.height * ANALYSIS_WIDTH / self.width / 2) * 2)


def ffmpeg(args: list, **kwargs) -> subprocess.CompletedProcess:
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-nostdin", "-y", *map(str, args)]
    done = subprocess.run(command, capture_output=True, check=False, **kwargs)
    if done.returncode:
        lines = done.stderr.decode("utf-8", "replace").strip().splitlines()
        raise VideolintError(f"ffmpeg failed: {lines[-1] if lines else done.returncode}")
    return done


def probe(path: Path) -> Probe:
    if not Path(path).is_file():
        raise VideolintError(f"no such file: {path}")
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
            duration = float(stream.duration * stream.time_base) if stream.duration else 0.0
            if not duration and container.duration:
                duration = container.duration / av.time_base
            if not duration:
                raise VideolintError(f"cannot tell how long {path} is")
            alpha = any(c.is_alpha for c in frame.format.components)
            return Probe(
                width=width // 2 * 2,
                height=height // 2 * 2,
                fps=float(stream.average_rate or stream.guessed_rate or 30),
                duration=duration,
                audio_codec=container.streams.audio[0].codec_context.name
                if container.streams.audio
                else None,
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
    log = done.stderr.decode("utf-8", "replace").splitlines()
    stamps = [float(line.split("pts_time:")[1].split()[0]) for line in log if "pts_time:" in line]
    return list(zip(stamps, frames))


def frames_at(path: Path, info: Probe, times: list[float]) -> dict[float, tuple[float, np.ndarray]]:
    """For each requested time, the frame shown then and its real timestamp."""
    wanted = sorted(set(times))
    early = 0.5 / max(info.fps, 1)  # accept a frame that rounding put just before the request
    starts = [t - early for t in wanted]

    def picks(low: int, high: int) -> str:
        """The first frame past each start. A balanced tree, since ffmpeg rejects long flat expressions."""
        if high - low == 1:
            return f"gte(t,{starts[low]:.4f})*lt(prev_t,{starts[low]:.4f})"
        middle = (low + high) // 2
        return f"if(lt(t,{starts[middle]:.4f}),{picks(low, middle)},{picks(middle, high)})"

    frames = small_frames(path, info, wanted[-1] + 1, f"eq(n,0)+{picks(0, len(starts))}")
    if not frames:
        raise VideolintError(f"no readable picture in {path}")
    stamps = np.array([stamp for stamp, _ in frames])
    index = np.minimum(np.searchsorted(stamps, np.array(wanted) - early - 1e-4), len(frames) - 1)
    return {t: frames[i] for t, i in zip(wanted, index)}


def frame_stamps(path: Path) -> list[float]:
    """Presentation time of every frame, as ffmpeg filters see it."""
    with av.open(str(path)) as container:
        stream = next(s for s in container.streams.video if not s.disposition & Disposition.attached_pic)
        start = (container.start_time or 0) / av.time_base
        return sorted(
            float(p.pts * stream.time_base) - start for p in container.demux(stream) if p.pts is not None
        )
