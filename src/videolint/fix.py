"""Check a video, fix it in one encode, then check the file that came out."""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import audio, opening, reframe
from .audio import Loudness
from .compare import make_comparison
from .media import Probe, VideolintError, ffmpeg, frame_stamps, frames_at, probe
from .opening import BlackOpening
from .reframe import Transform
from .text import MIN_HEIGHT, Reading, TextBox, read_frames, read_text, same_line, sample_times
from .zones import Rect, is_covered, zones_for

CONTAINERS = (".mp4", ".mov", ".m4v")
COPYABLE_AUDIO = {"aac", "mp3", "ac3", "eac3", "alac", "opus", "flac"}
CHECK_FRAMES = 24
FRESH_FRAMES = 3  # with fewer unread frames than this, read every frame instead
SAME_TIME = 0.002


@dataclass
class Finding:
    """status: found (check only), fixed, remains, unconfirmed."""

    kind: str  # text, loudness, opening
    problem: str
    status: str = "found"
    result: str = ""
    before: dict = field(default_factory=dict)
    after: dict = field(default_factory=dict)


@dataclass
class Analysis:
    info: Probe
    platforms: list[str]
    zones: list[Rect]
    reading: Reading | None
    covered: list[TextBox]
    opening: BlackOpening | None
    loudness: Loudness | None
    findings: list[Finding]
    notes: list[str]

    def finding(self, kind: str) -> Finding | None:
        return next((f for f in self.findings if f.kind == kind), None)


@dataclass
class Result:
    input: str
    output: str | None
    comparison: str | None
    platforms: list[str]
    findings: list[Finding]
    notes: list[str]
    verification: dict | None = None

    @property
    def ok(self) -> bool:
        return all(f.status == "fixed" for f in self.findings) and not any(
            "comparison failed" in n for n in self.notes
        )

    def as_dict(self) -> dict:
        return finite({"ok": self.ok, **asdict(self)})


def finite(value):
    """JSON has no infinity."""
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [finite(v) for v in value]
    if isinstance(value, float):
        return round(value, 4) if math.isfinite(value) else None
    return value


def quiet(_: str) -> None:
    pass


def check(path: Path, platforms: list[str], say: Callable[[str], None] = quiet) -> Analysis:
    info = probe(path)
    zones = zones_for(platforms)
    found: list[Finding] = []
    notes: list[str] = []
    picture = not (info.hdr or info.alpha)
    if not picture:
        notes.append(
            f"{'HDR' if info.hdr else 'transparent'} video: the picture is left alone, only sound is fixed"
        )

    reading, covered = None, []
    if picture and not info.vertical:
        notes.append(f"{info.width}x{info.height} is not 9:16: text against app buttons not checked")
    elif picture:
        say("reading the text on screen")
        reading = read_text(path, info, sample_times(info.duration))
        covered = [box for box in reading.boxes if is_covered(box.rect, zones)]
        if covered:
            frames = len({box.t for box in covered})
            found.append(
                Finding(
                    "text",
                    f"app buttons hide text in {frames} of {len(reading.times)} frames",
                    before={
                        "frames_covered": frames,
                        "frames_read": len(reading.times),
                        "sample_step": reading.times[1] - reading.times[0]
                        if len(reading.times) > 1
                        else None,
                        "covered": [{"t": b.t, "text": b.text, "rect": list(b.rect)} for b in covered],
                    },
                )
            )

    black = None
    if picture:
        say("looking at the opening")
        black = opening.detect(path, info)
        if black:
            found.append(
                Finding("opening", f"starts with {black.seconds:.2f} s of black", before=asdict(black))
            )

    loudness = None
    if not info.has_audio:
        notes.append("no sound")
    else:
        say("measuring loudness")
        loudness = audio.measure(path)
        if loudness.state == "silent":
            notes.append("the sound track is silent")
        elif loudness.state == "unmeasurable":
            notes.append("too little sound to measure loudness")
        elif loudness.wrong:
            found.append(Finding("loudness", _loudness_problem(loudness), before=asdict(loudness)))
    return Analysis(info, platforms, zones, reading, covered, black, loudness, found, notes)


def _loudness_problem(level: Loudness) -> str:
    if level.state == "peak":
        return f"peaks at {level.peak:.1f} dBTP and can distort"
    return f"too {'quiet' if level.state == 'low' else 'loud'}: {level.lufs:.1f} LUFS"


def plan_paths(source: Path, out: Path, comparison: Path | None, force: bool) -> None:
    """Refuse anything that could overwrite the input, or a file nobody agreed to lose."""

    def key(path: Path) -> str:
        return os.path.normcase(path.resolve())

    def same(a: Path, b: Path) -> bool:
        if key(a) == key(b) or key(a).casefold() == key(b).casefold():
            return True
        return a.exists() and b.exists() and a.samefile(b)

    targets = [p for p in (out, comparison) if p]
    if any(same(source, p) for p in targets):
        raise VideolintError("the output would overwrite the input; choose another name with -o")
    if comparison and same(out, comparison):
        raise VideolintError(
            f"{out.name} is also the name of the before/after clip; choose another name with -o"
        )
    if out.suffix.lower() not in CONTAINERS:
        raise VideolintError(f"the output must end in {', '.join(CONTAINERS)}")
    for path in targets:
        if not path.parent.is_dir():
            raise VideolintError(f"no such folder: {path.parent}")
        if path.exists() and not force:
            raise VideolintError(f"{path} exists; add --force to replace it")


def publish(temporary: Path, target: Path, force: bool) -> None:
    """Put a finished file in place. Without `force`, never replace one, even one that just appeared."""
    if force:
        os.replace(temporary, target)
        return
    try:
        if os.name == "nt":
            os.rename(temporary, target)  # fails when the target exists
        else:
            os.link(temporary, target)
            os.unlink(temporary)
    except FileExistsError:
        raise VideolintError(f"{target} exists; add --force to replace it") from None


def temporary_beside(target: Path) -> Path:
    handle, name = tempfile.mkstemp(prefix=".videolint-", suffix=target.suffix, dir=target.parent)
    os.close(handle)
    return Path(name)


def render(
    source: Path, out: Path, a: Analysis, move: Transform | None, black: BlackOpening | None, sound: bool
) -> None:
    info, inputs, graph, video = a.info, ["-i", source], [], "0:V:0"
    trim = black.seconds if black and black.silent else 0.0
    with tempfile.TemporaryDirectory(prefix="videolint-") as folder:
        if trim:
            graph.append(f"[{video}]trim=start={trim - 0.001:.4f},setpts=PTS-{trim:.6f}/TB[opened]")
            video = "opened"
        elif black:
            # Lay the first visible frame over the black ones, so that no timestamp changes.
            graph.append(
                f"[{video}]split[all][later];"
                f"[later]trim=start={black.seconds - 0.001:.4f},trim=end_frame=1,setpts=0[still];"
                f"[all][still]overlay=enable='lt(t,{black.seconds - 0.001:.4f})'[opened]"
            )
            video = "opened"
        if move:
            mask = Path(folder) / "mask.png"
            reframe.write_mask(move, mask)
            inputs += ["-i", mask]
            graph.append(reframe.filtergraph(move, video, "1:v:0", "picture"))
        elif black:
            graph.append(f"[{video}]scale={info.width}:{info.height},setsar=1[picture]")

        changes = [f"atrim=start={trim:.6f}", f"asetpts=PTS-{trim:.6f}/TB"] if trim else []
        if sound:
            changes.append(sound)
        command = [*inputs]
        if graph:
            command += ["-filter_complex", ";".join(graph), "-map", "[picture]"]
            command += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]
            command += ["-fps_mode", "passthrough", "-enc_time_base:v", "demux"]
        else:
            command += ["-map", "0:V:0", "-c:v", "copy"]
        if info.has_audio:
            command += ["-map", "0:a:0"]
            if changes:
                command += ["-af", ",".join(changes)]
            if changes or info.audio_codec not in COPYABLE_AUDIO:
                command += ["-c:a", "aac", "-b:a", "192k"]
            else:
                command += ["-c:a", "copy"]
        ffmpeg([*command, "-movflags", "+faststart", out])


def spread(items: list, count: int) -> list:
    if len(items) <= count:
        return items
    return [items[int((i + 0.5) * len(items) / count)] for i in range(count)]


def lines_of(boxes: list[TextBox]) -> list[list[TextBox]]:
    """Group boxes that sit on the same line of the screen."""
    groups: list[list[TextBox]] = []
    for box in boxes:
        home = next((g for g in groups if same_line(g[0], box, 0.025)), None)
        if home is None:
            groups.append([box])
        else:
            home.append(box)
    return groups


@dataclass
class TextCheck:
    still_covered: list[TextBox]  # in output space and time
    lost: list[str]
    frames: int
    exhaustive: bool

    @property
    def status(self) -> str:
        return "remains" if self.still_covered else "unconfirmed" if self.lost else "fixed"


def check_text(out: Path, a: Analysis, move: Transform, trim: float, seen: set[float]) -> TextCheck:
    """Read the finished file, on frames that were not used to work out the move."""
    info = probe(out)
    stamps = frame_stamps(out)
    fresh = [t for t in stamps if all(abs(t + trim - s) > SAME_TIME for s in seen)]
    exhaustive = len(fresh) < FRESH_FRAMES
    times = stamps if exhaustive else spread(fresh, CHECK_FRAMES)
    reading = read_text(out, info, times, MIN_HEIGHT * move.scale)
    covered = [b for b in reading.boxes if is_covered(b.rect, a.zones)]
    seen.update(t + trim for t in reading.seen)

    # Every line that was hidden must be readable at its new place, at a time it is known to be on screen.
    expected = [(line, spread(line, 3)) for line in lines_of(a.covered)]
    wanted = sorted({max(0.0, b.t - trim) for _, picks in expected for b in picks})
    frames = frames_at(out, info, wanted)
    found = dict(zip(wanted, read_frames([(t, frames[t][1]) for t in wanted])))
    lost = []
    for _, picks in expected:
        matches = [
            other
            for b in picks
            for other in found[max(0.0, b.t - trim)]
            if same_line(TextBox(b.t, b.text, move.apply(b.rect)), other, 0.02)
        ]
        if not matches:
            lost.append(picks[0].text)
        covered += [m for m in matches if is_covered(m.rect, a.zones)]
    return TextCheck(covered, lost, len(reading.times), exhaustive)


def fix(
    source: Path,
    out: Path,
    comparison: Path | None,
    platforms: list[str],
    force: bool = False,
    say: Callable[[str], None] = quiet,
) -> Result:
    plan_paths(source, out, comparison, force)
    a = check(source, platforms, say)
    result = Result(str(source), None, None, platforms, a.findings, a.notes)
    if not a.findings:
        return result

    text, dark, level = a.finding("text"), a.finding("opening"), a.finding("loudness")
    rects = [b.rect for b in a.reading.boxes] if a.reading else []
    frame = (a.info.width, a.info.height)
    move = reframe.solve(rects, a.zones, frame) if text else None
    if text and not move:
        text.status, text.result = "remains", "the text fills too much of the frame to move it clear"
    black = a.opening if dark and a.opening.fixable else None
    if dark and not black:
        dark.status, dark.result = "remains", "longer than 2 s, so it is left as it is"
    if not (move or black or level):
        return result
    trim = black.seconds if black and black.silent else 0.0

    sound = audio.correction(source, a.loudness) if level else ""
    temporary = temporary_beside(out)
    try:
        say("writing the fixed video")
        render(source, temporary, a, move, black, sound)
        if move:
            say("reading the fixed video")
            seen = set(a.reading.seen)
            seen_text = check_text(temporary, a, move, trim, seen)
            if seen_text.still_covered:
                rects += [move.invert(b.rect) for b in seen_text.still_covered]
                again = reframe.solve(rects, a.zones, frame)
                if again and again != move:
                    say("adjusting and writing it once more")
                    move = again
                    render(source, temporary, a, move, black, sound)
                    seen_text = check_text(temporary, a, move, trim, seen)
            _judge_text(text, seen_text, move)
            result.verification = {
                "frames_read": seen_text.frames,
                "frames": "all" if seen_text.exhaustive else "not used for the fix",
            }
        if black:
            still = opening.detect(temporary, probe(temporary))
            dark.status = "remains" if still else "fixed"
            dark.result = (
                "still starts black" if still else "cut" if trim else "first picture held over it, sound kept"
            )
        if level:
            now = audio.measure(temporary)
            level.after = asdict(now)
            level.status = "remains" if now.wrong else "fixed"
            level.result = (
                _loudness_problem(now) if now.wrong else f"{now.lufs:.1f} LUFS, peak {now.peak:.1f} dBTP"
            )
        publish(temporary, out, force)
        result.output = str(out)
    finally:
        temporary.unlink(missing_ok=True)

    if comparison and any(f.status == "fixed" for f in a.findings):
        if not a.info.vertical:
            a.notes.append("the before/after clip is only made for 9:16 video")
            return result
        say("making the before/after clip")
        temporary = temporary_beside(comparison)
        try:
            make_comparison(source, out, temporary, a, trim)
            publish(temporary, comparison, force)
            result.comparison = str(comparison)
        except VideolintError as error:
            a.notes.append(f"comparison failed: {error}")
        finally:
            temporary.unlink(missing_ok=True)
    return result


def _judge_text(finding: Finding, seen: TextCheck, move: Transform) -> None:
    finding.status = seen.status
    finding.after = {
        "boxes_covered": len(seen.still_covered),
        "frames_read": seen.frames,
        "not_read_again": seen.lost,
        "scale": move.scale,
        "x": move.x,
        "y": move.y,
    }
    size = f"picture at {move.scale:.0%}" if move.scale < 1 else "picture moved, same size"
    if seen.status == "fixed":
        finding.result = f"clear in all {seen.frames} frames checked, {size}"
    elif seen.status == "remains":
        finding.result = f"{len(seen.still_covered)} pieces of text are still covered"
    else:
        finding.result = f"could not read again: {', '.join(repr(t) for t in seen.lost[:3])}"
