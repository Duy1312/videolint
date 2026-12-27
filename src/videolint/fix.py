"""Check a video, fix it in one encode, then check the file that came out."""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

from . import audio, opening, reframe
from .audio import Loudness
from .compare import make_comparison
from .media import Probe, VideolintError, check_complete, ffmpeg, frame_stamps, frames_at, probe
from .opening import BlackOpening
from .reframe import Transform
from .text import MIN_HEIGHT, Reading, TextBox, read_closer, read_frames, read_text, same_line, sample_times
from .zones import Rect, covered_fraction, is_covered, touches, zones_for

CONTAINERS = (".mp4", ".mov", ".m4v")
COPYABLE_AUDIO = {"aac", "mp3", "ac3", "eac3", "alac"}
CHECK_FRAMES = 24
FOUND_AGAIN = 0.5  # share of the place where a line must be, that is covered by text read there
FRESH_FRAMES = 3  # with fewer unread frames than this, read every frame instead
SAME_TIME = 0.002
SAME_WORDS = 0.6  # OCR reads one caption a little differently from frame to frame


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


def check(path: Path, platforms: list[str], say: Callable[[str], None] = quiet) -> Analysis:
    info = probe(path)
    check_complete(path)
    zones = zones_for(platforms)
    found: list[Finding] = []
    notes: list[str] = []
    picture = not (info.hdr or info.alpha or info.odd)
    if not picture:
        kind = (
            "HDR" if info.hdr else "transparent" if info.alpha else f"{info.width}x{info.height} (odd size)"
        )
        notes.append(f"{kind} video: the picture is left alone, only sound is fixed")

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
    source: Path, out: Path, a: Analysis, move: Transform | None, black: BlackOpening | None, sound: str
) -> None:
    """`sound` is the audio filter; empty means that the sound is copied as it is."""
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

        command = [*inputs]
        if graph:
            command += ["-filter_complex", ";".join(graph), "-map", "[picture]"]
            command += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]
            command += ["-fps_mode", "passthrough", "-enc_time_base:v", "demux"]
        else:
            command += ["-map", "0:V:0", "-c:v", "copy"]
        if info.has_audio:
            command += ["-map", "0:a:0"]
            command += ["-af", sound, *audio.AAC] if sound else ["-c:a", "copy"]
        ffmpeg([*command, "-movflags", "+faststart", out])


def spread(items: list, count: int) -> list:
    if len(items) <= count:
        return items
    return [items[int((i + 0.5) * len(items) / count)] for i in range(count)]


def captions(boxes: list[TextBox]) -> list[list[TextBox]]:
    """Group the readings of one caption: same line, about the same words, at different times."""
    groups: list[list[TextBox]] = []
    for box in boxes:
        for group in groups:
            alike = SequenceMatcher(None, group[0].text.lower(), box.text.lower()).ratio() >= SAME_WORDS
            if alike and same_line(group[0], box, 0.025) and all(box.t != other.t for other in group):
                group.append(box)
                break
        else:
            groups.append([box])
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


def check_text(
    out: Path, a: Analysis, hidden: list[TextBox], move: Transform, trim: float, seen: set[float]
) -> TextCheck:
    """Read the finished file: on frames not used to work out the move, and wherever text was hidden before."""
    info, stamps = probe(out), frame_stamps(out)
    fresh = [t for t in stamps if all(abs(t + trim - s) > SAME_TIME for s in seen)]
    exhaustive = len(fresh) < FRESH_FRAMES
    times = stamps if exhaustive else spread(fresh, CHECK_FRAMES)
    reading = read_text(out, info, times, MIN_HEIGHT * move.scale)
    covered = [b for b in reading.boxes if is_covered(b.rect, a.zones)]
    seen.update(t + trim for t in reading.seen)

    wanted = sorted({max(0.0, b.t - trim) for b in hidden})
    frames = frames_at(out, info, wanted)
    found = dict(zip(wanted, read_frames([(t, frames[t][1]) for t in wanted])))

    def again(box: TextBox) -> bool:
        """Is there text where this box must have gone? Also notes text there that is still covered."""
        t, place = max(0.0, box.t - trim), move.apply(box.rect)
        for read in (lambda: found[t], lambda: read_closer(t, frames[t][1], place)):
            there = [other for other in read() if touches(other.rect, place)]
            covered.extend(o for o in there if is_covered(o.rect, a.zones) and o not in covered)
            if covered_fraction(place, [o.rect for o in there]) >= FOUND_AGAIN:
                return True
        return False

    # A single frame can be misread, so a caption counts as found when one of its readings is found again.
    ok = {id(box) for box in hidden if again(box)}
    lost = [group[0].text for group in captions(hidden) if not any(id(box) in ok for box in group)]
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

    sound = ""
    if a.info.has_audio and (level or trim or a.info.audio_codec not in COPYABLE_AUDIO):
        say("working out the sound")
        sound = audio.correction(source, audio.measure(source, trim) if trim else a.loudness, trim)
    temporary = temporary_beside(out)
    try:
        say("writing the fixed video")
        render(source, temporary, a, move, black, sound)
        if move:
            say("reading the fixed video")
            seen = set(a.reading.seen)
            hidden = list(a.covered)
            seen_text = check_text(temporary, a, hidden, move, trim, seen)
            if seen_text.still_covered:
                missed = [TextBox(b.t + trim, b.text, move.invert(b.rect)) for b in seen_text.still_covered]
                rects += [b.rect for b in missed]
                hidden += missed
                again = reframe.solve(rects, a.zones, frame)
                if again and again != move:
                    say("adjusting and writing it once more")
                    move = again
                    render(source, temporary, a, move, black, sound)
                    seen_text = check_text(temporary, a, hidden, move, trim, seen)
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
