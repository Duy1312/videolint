"""Check a video, fix it in one encode, then check the file that came out."""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from . import audio, opening, reframe
from .audio import Loudness
from .compare import make_comparison
from .media import ROUNDING, Probe, UnfitContainer, VideolintError, ffmpeg, frames_at, probe
from .opening import BlackOpening
from .reframe import Transform
from .text import (
    MIN_HEIGHT,
    Reading,
    TextBox,
    find_frames,
    ignorer,
    read_closer,
    read_text,
    sample_times,
)
from .zones import Rect, covered_fraction, is_covered, touches, zones_for

CONTAINERS = (".mp4", ".mov", ".m4v")
COPYABLE_AUDIO = {"aac", "mp3", "ac3", "eac3", "alac"}
CHECK_FRAMES = 24
FOUND_AGAIN = 0.5  # share of the place where a line must be, that is covered by text read there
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
    ignored: Callable[[TextBox], bool]

    @property
    def about_text(self) -> dict | None:
        """How closely the text was looked at. None when it was not."""
        if not self.reading:
            return None
        times = self.reading.times
        step = round(times[1] - times[0], 3) if len(times) > 1 else None
        return {
            "frames_read": len(times),
            "seconds_between": step,
            "zones": "approximate, no app publishes them",
        }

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
    text_check: dict | None
    verification: dict | None = None
    comparison_error: str | None = None

    @property
    def ok(self) -> bool:
        return all(f.status == "fixed" for f in self.findings) and not self.comparison_error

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


def check(
    path: Path, platforms: list[str], say: Callable[[str], None] = quiet, ignore: Sequence[str] = ()
) -> Analysis:
    info = probe(path)
    zones = zones_for(platforms)
    found: list[Finding] = []
    notes: list[str] = []
    picture = not (info.hdr or info.alpha or info.odd)
    if not picture:
        kind = (
            "HDR" if info.hdr else "transparent" if info.alpha else f"{info.width}x{info.height} (odd size)"
        )
        notes.append(f"{kind} video: the picture is left alone, only sound is fixed")

    reading, covered, ignored = None, [], ignorer(ignore)
    if picture and not info.vertical:
        notes.append(f"{info.width}x{info.height} is not 9:16: text against app buttons not checked")
    elif picture:
        say("reading the text on screen")
        reading = read_text(path, info, sample_times(info.end, info.start))
        notes += _about_ignored(ignore, reading.boxes)
        reading = replace(reading, boxes=[box for box in reading.boxes if not ignored(box)])
        covered = [box for box in reading.boxes if is_covered(box.rect, zones)]
        notes += _about_unsure(reading, zones)
        if covered:
            frames = len({box.t for box in covered})
            found.append(
                Finding(
                    "text",
                    f"app buttons hide text in {frames} of {len(reading.times)} frames",
                    before={
                        "frames_covered": frames,
                        "frames_read": len(reading.times),
                        "covered": [{"t": b.t, "text": b.text, "rect": list(b.rect)} for b in covered],
                    },
                )
            )

    black = None
    if picture:
        say("looking at the opening")
        black = opening.detect(path, info)
        if black:
            problem = f"starts with {black.seconds:.2f} s of black"
            if black.whole:
                problem = f"nothing but black in the first {black.seconds:.1f} s"
            found.append(Finding("opening", problem, before=asdict(black)))

    loudness = None
    if not info.has_audio:
        notes.append("no sound")
    else:
        if info.audio_tracks > 1:
            notes.append(f"{info.audio_tracks} sound tracks: only the first is checked and kept")
        say("measuring loudness")
        loudness = audio.measure(path)
        if loudness.state == "silent":
            notes.append("the sound track is silent")
        elif loudness.state == "unmeasurable":
            notes.append("too little sound to measure loudness")
        elif loudness.wrong:
            found.append(Finding("loudness", _loudness_problem(loudness), before=asdict(loudness)))
    return Analysis(info, platforms, zones, reading, covered, black, loudness, found, notes, ignored)


def _about_ignored(ignore: Sequence[str], boxes: list[TextBox]) -> list[str]:
    """What was left out, and which value matched nothing, so that a typing mistake shows."""
    notes = []
    if left_out := dict.fromkeys(b.label for b in boxes if ignorer(ignore)(b)):
        notes.append(f"ignored as asked: {', '.join(map(repr, left_out))}")
    for value in ignore:
        if not any(map(ignorer([value]), boxes)):
            notes.append(f"nothing matched --ignore {value!r}")
    return notes


def _about_unsure(reading: Reading, zones: list[Rect], where: str = "") -> list[str]:
    times = sorted({box.t for box in reading.unsure if is_covered(box.rect, zones)})
    if not times:
        return []
    when = ", ".join(f"{t:.1f} s" for t in times[:3]) + (", ..." if len(times) > 3 else "")
    return [f"{where}app buttons hide something that may be text: look at {when}"]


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
            try:
                os.link(temporary, target)
                os.unlink(temporary)
            except FileExistsError:
                raise
            except OSError:  # no hard links here, as on exFAT: claim the name first, then fill it
                os.close(os.open(target, os.O_CREAT | os.O_EXCL))
                os.replace(temporary, target)
    except FileExistsError:
        raise VideolintError(f"{target} exists; add --force to replace it") from None


def temporary_beside(target: Path) -> Path:
    handle, name = tempfile.mkstemp(prefix=".videolint-", suffix=target.suffix, dir=target.parent)
    os.close(handle)
    mask = os.umask(0)
    os.umask(mask)
    with suppress(OSError):  # some drives have no permissions to change
        os.chmod(name, 0o666 & ~mask)  # mkstemp makes files that only their owner can read
    return Path(name)


def render(
    source: Path,
    out: Path,
    a: Analysis,
    move: Transform | None,
    black: BlackOpening | None,
    sound: str | None,
) -> None:
    """`sound` is the audio filter; empty means that the sound is copied as it is, None that there is none."""
    info, inputs, graph, video = a.info, ["-i", source], [], "0:V:0"
    trim = black.seconds if black and black.silent else 0.0
    with tempfile.TemporaryDirectory(prefix="videolint-") as folder:
        if trim:
            graph.append(
                f"[{video}]trim=start={trim - ROUNDING:.6f},setpts='round(PTS-{trim:.6f}/TB)'[opened]"
            )
            video = "opened"
        elif black:
            # Lay the first visible frame over the black ones, so that no timestamp changes.
            graph.append(
                f"[{video}]split[all][later];"
                f"[later]trim=start={black.seconds - ROUNDING:.6f},trim=end_frame=1,setpts=0[still];"
                f"[all][still]overlay=enable='lt(t,{black.seconds - ROUNDING:.6f})'[opened]"
            )
            video = "opened"
        if move:
            mask = Path(folder) / "mask.png"
            reframe.write_mask(move, mask)
            inputs += ["-i", mask]
            graph.append(reframe.filtergraph(move, video, "1:v:0", "picture"))
        elif black:
            graph.append(f"[{video}]scale={info.width}:{info.height},setsar=1[picture]")

        command = [*inputs]
        if graph:
            command += ["-filter_complex", ";".join(graph), "-map", "[picture]"]
            command += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]
            command += ["-fps_mode", "passthrough", "-enc_time_base:v", "demux"]
        else:
            command += ["-map", "0:V:0", "-c:v", "copy"]
        if info.has_audio and sound is not None:
            command += ["-map", "0:a:0"]
            command += ["-af", sound, *audio.AAC] if sound else ["-c:a", "copy"]
        try:
            ffmpeg([*command, "-movflags", "+faststart", out])
        except UnfitContainer as error:
            raise VideolintError(
                f"{out.suffix} cannot hold the picture of {source} as it is; "
                "try .mp4 or .mov with -o, or convert the video to H.264 first"
            ) from error


def spread(items: list, count: int) -> list:
    if len(items) <= count:
        return items
    return [items[int((i + 0.5) * len(items) / count)] for i in range(count)]


@dataclass
class TextCheck:
    still_covered: list[TextBox]  # in output space and time
    lost: list[str]
    frames: int
    exhaustive: bool
    notes: list[str]

    @property
    def status(self) -> str:
        return "remains" if self.still_covered else "unconfirmed" if self.lost else "fixed"


def check_text(
    out: Path,
    info: Probe,
    a: Analysis,
    hidden: list[TextBox],
    move: Transform,
    trim: float,
    seen: set[float],
) -> TextCheck:
    """Read the finished file: on frames not used to work out the move, and wherever text was hidden before."""
    fresh = [t for t in info.stamps if all(abs(t + trim - s) > SAME_TIME for s in seen)]
    exhaustive = len(fresh) < FRESH_FRAMES
    usable = list(info.stamps) if exhaustive else fresh
    times = usable if exhaustive else spread(fresh, CHECK_FRAMES)
    reading = read_text(out, info, times, MIN_HEIGHT * move.scale, usable)
    covered = [b for b in reading.boxes if is_covered(b.rect, a.zones) and not a.ignored(b)]
    seen.update(t + trim for t in reading.seen)

    wanted = sorted({max(0.0, b.t - trim) for b in hidden})
    frames = frames_at(out, info, wanted)
    found = dict(zip(wanted, find_frames([(t, frames[t][1]) for t in wanted])))

    def again(box: TextBox) -> bool:
        """Is there text where this box must have gone? Also notes text there that is still covered."""
        t, place = max(0.0, box.t - trim), move.apply(box.rect)
        for read in (lambda: found[t], lambda: read_closer(t, frames[t][1], place)):
            there = [other for other in read() if touches(other.rect, place)]
            still = [o for o in there if not o.unsure and is_covered(o.rect, a.zones) and not a.ignored(o)]
            covered.extend(o for o in still if o not in covered)
            if covered_fraction(place, [o.rect for o in there]) >= FOUND_AGAIN:
                return True
        return False

    lost = list(dict.fromkeys(box.label for box in hidden if not again(box)))
    return TextCheck(
        covered, lost, len(reading.times), exhaustive, _about_unsure(reading, a.zones, "in the new file, ")
    )


def fix(
    source: Path,
    out: Path,
    comparison: Path | None,
    platforms: list[str],
    force: bool = False,
    say: Callable[[str], None] = quiet,
    ignore: Sequence[str] = (),
) -> Result:
    plan_paths(source, out, comparison, force)
    a = check(source, platforms, say, ignore)
    result = Result(str(source), None, None, platforms, a.findings, a.notes, a.about_text)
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
        dark.status = "remains"
        dark.result = (
            "no picture to start from" if a.opening.whole else "longer than 2 s, so it is left as it is"
        )
    if not (move or black or level):
        return result
    trim = black.seconds if black and black.silent else 0.0

    sound: str | None = ""
    if a.info.has_audio and trim and audio.over(source, trim):
        sound = None
        result.notes.append("the sound track ends inside the black that was cut, so the new file has none")
    elif a.info.has_audio and (level or trim or a.info.audio_codec not in COPYABLE_AUDIO):
        say("working out the sound")
        sound = audio.correction(source, audio.measure(source, trim) if trim else a.loudness, trim)
    temporary = temporary_beside(out)
    try:
        say("writing the fixed video")
        render(source, temporary, a, move, black, sound)
        made = probe(temporary)
        if move:
            say("reading the fixed video")
            seen = set(a.reading.seen)
            hidden = list(a.covered)
            seen_text = check_text(temporary, made, a, hidden, move, trim, seen)
            if seen_text.still_covered:
                missed = [TextBox(b.t + trim, b.text, move.invert(b.rect)) for b in seen_text.still_covered]
                rects += [b.rect for b in missed]
                hidden += missed
                again = reframe.solve(rects, a.zones, frame)
                if again and again != move:
                    say("adjusting and writing it once more")
                    move = again
                    render(source, temporary, a, move, black, sound)
                    made = probe(temporary)
                    seen_text = check_text(temporary, made, a, hidden, move, trim, seen)
            _judge_text(text, seen_text, move)
            before = _about_unsure(a.reading, a.zones)
            result.notes = [note for note in result.notes if note not in before] + seen_text.notes
            result.verification = {
                "frames_read": seen_text.frames,
                "frames": "all" if seen_text.exhaustive else "not used for the fix",
            }
        if black:
            still = opening.detect(temporary, made)
            dark.status = "remains" if still else "fixed"
            dark.result = (
                "still starts black" if still else "cut" if trim else "first picture held over it, sound kept"
            )
        if sound:
            now = audio.measure(temporary)
            if now.wrong and not level:  # it was fine, and cutting the start or encoding it changed that
                level = Finding("loudness", _loudness_problem(now), before=asdict(a.loudness))
                a.findings.append(level)
            if level:
                level.after = asdict(now)
                level.status = "remains" if now.wrong else "fixed"
                level.result = (
                    f"now {_loudness_problem(now)}"
                    if now.wrong
                    else f"{now.lufs:.1f} LUFS, peak {now.peak:.1f} dBTP"
                )
        publish(temporary, out, force)
        result.output = str(out)
    finally:
        temporary.unlink(missing_ok=True)

    if comparison and any(f.status == "fixed" for f in a.findings):
        say("making the before/after clip")
        temporary = None
        try:
            temporary = temporary_beside(comparison)
            make_comparison(source, out, temporary, a, trim)
            publish(temporary, comparison, force)
            result.comparison = str(comparison)
        except (VideolintError, OSError) as error:  # the fixed video is done and stays
            result.comparison_error = str(error)
        finally:
            if temporary:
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
