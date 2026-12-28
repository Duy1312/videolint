import os
from dataclasses import replace
from pathlib import Path

import av
import numpy as np
import pytest
from conftest import GOOD_SOUND, Words, packets, pictures, sound, stamps

from videolint import audio, fix, text
from videolint.media import VideolintError, ffmpeg, probe
from videolint.text import Reading, TextBox
from videolint.zones import PLATFORMS

ALL = list(PLATFORMS)
LOW = Words("Then the ships", 0.8)
BLACK = "drawbox=c=black:t=fill:enable='lt(t,0.799)'"


def repair(path, out="out.mp4", **kwargs):
    return fix.fix(path, path.with_name(out), None, ALL, **kwargs)


def status(result):
    return {f.kind: f.status for f in result.findings}


def leftovers(folder: Path):
    return list(folder.glob(".videolint-*"))


def test_covered_caption(clip, tmp_path):
    source = clip(LOW, audio=GOOD_SOUND)
    result = repair(source)
    out = tmp_path / "out.mp4"
    assert status(result) == {"text": "fixed"} and result.ok
    assert result.verification == {"frames_read": 24, "frames": "not used for the fix"}
    assert fix.check(out, ALL).findings == []
    assert (probe(out).width, probe(out).height) == (360, 640)
    assert stamps(out) == pytest.approx(stamps(source), abs=0.001)
    assert leftovers(tmp_path) == []


def test_hidden_text_it_cannot_read(clip, tmp_path):
    result = repair(clip(Words("Then the ships", 0.8, flip=True)))
    assert status(result) == {"text": "fixed"}
    assert {b["text"] for b in result.findings[0].before["covered"]} == {""}
    assert fix.check(tmp_path / "out.mp4", ALL).findings == []


def test_pattern_seen_in_two_frames_does_not_move_the_picture(clip):
    a = fix.check(clip(Words("Then the ships", 0.8, 0.95, 1.8, flip=True)), ALL)
    assert a.findings == []
    assert "app buttons hide something that may be text: look at 1.0 s, 1.5 s" in a.notes


def test_line_that_looks_less_like_text_after_the_move_is_found_again(clip, monkeypatch):
    """The second look asks only if it is still there."""
    find = text.find_text

    def doubt(t, frame, *rest):
        return [replace(b, unsure=b.unsure or b.middle < 0.75) for b in find(t, frame, *rest)]

    monkeypatch.setattr(text, "find_text", doubt)
    result = repair(clip(Words("Then the ships", 0.8, flip=True)))
    assert status(result) == {"text": "fixed"}


@pytest.mark.parametrize("unsure, expected", [(True, "fixed"), (False, "remains")])
def test_only_what_is_surely_text_counts_as_still_hidden(clip, monkeypatch, unsure, expected):
    """A shape over the new place of the line that reaches down to the edge."""
    find = fix.find_frames

    def larger(frames):
        return [[replace(b, rect=(*b.rect[:3], 1.0), unsure=unsure) for b in g] for g in find(frames)]

    monkeypatch.setattr(fix, "find_frames", larger)
    assert status(repair(clip(LOW))) == {"text": expected}


@pytest.mark.parametrize(
    "seconds, end, frames", [(3, 0.45, 0), (3, 0.95, 0), (3, 1.45, 3), (0.5, 9, 1), (1, 9, 2)]
)
def test_slideshow_with_text_it_cannot_read(clip, seconds, end, frames):
    """Two pictures a second, so that no other picture is near enough to compare with."""
    a = fix.check(clip(Words("Then the ships", 0.8, 0, end, flip=True), seconds=seconds, fps=2), ALL)
    assert len({b.t for b in a.covered}) == frames
    assert bool(a.reading.unsure) is (frames == 0)


def test_ignored_label_stays_and_the_caption_is_moved(clip, tmp_path):
    label, caption = Words("VINEGAR", 0.96, size=0.03), Words("Then the ships", 0.8)
    source = clip(label, caption)
    result = repair(source, ignore=["vinegar"])
    text = result.findings[0]
    assert text.status == "fixed" and text.after["scale"] > 0.95
    assert {b["text"] for b in text.before["covered"]} == {"Then the ships"}
    assert "ignored as asked: 'VINEGAR'" in result.notes
    left = fix.check(tmp_path / "out.mp4", ALL)
    assert {b.text for b in left.covered} == {"VINEGAR"}


def test_short_shape_that_the_move_hides_gets_a_note(clip, tmp_path):
    """In view before, under the interface after: the user must hear about it."""
    box = "drawbox=x=160:y=440:w=24:h=30:c=white:t=5"
    result = repair(clip(Words("Then the ships", 0.05), filters=box))
    assert status(result) == {"text": "fixed"}
    assert [n for n in result.notes if n.startswith("in the new file, app buttons hide something")]
    assert not [n for n in result.notes if n.startswith("app buttons hide")]


def test_loudness_only_copies_the_picture(clip, tmp_path):
    source = clip(audio="sine=r=48000,volume=-14dB")
    assert status(repair(source)) == {"loudness": "fixed"}
    assert packets(tmp_path / "out.mp4") == packets(source)
    assert audio.measure(tmp_path / "out.mp4").lufs == pytest.approx(-14, abs=1)


def flash_and_beep(path):
    """Times of the first white frame and of the first loud sample."""
    flash = next(t for t, frame in pictures(path) if frame.mean() > 200)
    return flash, float(np.argmax(np.abs(sound(path)) > 0.2)) / 48000


FLASH = "drawbox=c=white:t=fill:enable='between(t,1.999,2.099)'"
BEEP = "aevalsrc='0.6*sin(2*PI*1000*t)*gte(t,2)':s=48000"


def test_silent_black_is_cut_from_picture_and_sound(clip, tmp_path):
    source = clip(filters=f"{BLACK},{FLASH}", audio=BEEP)
    before = flash_and_beep(source)
    result = repair(source)
    assert status(result)["opening"] == "fixed"
    after = flash_and_beep(tmp_path / "out.mp4")
    assert after[0] == pytest.approx(before[0] - 0.8, abs=0.002)
    assert after[1] - after[0] == pytest.approx(before[1] - before[0], abs=0.034)
    assert stamps(tmp_path / "out.mp4")[0] == 0


def test_cut_with_a_coarse_clock(clip, tmp_path):
    """One tick is a whole frame here, as in every AVI, so rounding must not lose one."""
    black = "drawbox=c=black:t=fill:enable='lt(n,23)'"
    source = clip(filters=f"{black},{FLASH}", audio=BEEP, extra=["-video_track_timescale", 30])
    before = flash_and_beep(source)
    assert status(repair(source))["opening"] == "fixed"
    after = flash_and_beep(tmp_path / "out.mp4")
    assert after[1] - after[0] == pytest.approx(before[1] - before[0], abs=0.001)
    assert stamps(tmp_path / "out.mp4") == pytest.approx([i / 30 for i in range(67)], abs=0.001)


def test_sound_that_is_over_before_the_cut(clip, tmp_path):
    hush = "anullsrc=r=48000,atrim=end=0.4"
    result = repair(clip(filters=BLACK, audio=hush, seconds=1.3))
    assert status(result) == {"opening": "fixed"} and result.ok
    assert any("so the new file has none" in note for note in result.notes)
    assert not probe(tmp_path / "out.mp4").has_audio


def test_sound_that_starts_after_the_cut_is_kept(clip, tmp_path):
    source = clip(filters=BLACK, audio=GOOD_SOUND, audio_filters="atrim=start=1.2")
    assert status(repair(source)) == {"opening": "fixed"}
    out = tmp_path / "out.mp4"
    assert np.argmax(np.abs(sound(out)) > 0.05) / 48000 == pytest.approx(0.4, abs=0.005)


def test_every_frame_is_checked_when_some_are_one_millisecond_apart(clip):
    close = "settb=1/1000,setpts='if(lt(N,3),N,PTS)'"
    extra = ["-fps_mode", "passthrough", "-enc_time_base:v", "1/1000"]
    # the filter also sets the times of the caption, so it covers the whole clip
    result = repair(clip(LOW, filters=close, seconds=0.24, fps=25, extra=extra))
    assert result.ok and result.verification == {"frames_read": 6, "frames": "all"}


def test_late_picture_is_looked_at_to_its_end(clip, tmp_path):
    late = tmp_path / "late.mp4"
    source = clip(Words("Then the ships", 0.8, 1.2), seconds=2)
    ffmpeg(
        [
            "-itsoffset",
            1,
            "-i",
            source,
            "-f",
            "lavfi",
            "-i",
            GOOD_SOUND + ",atrim=end=3",
            "-c:v",
            "copy",
            late,
        ]
    )
    assert status(repair(late)) == {"text": "fixed"}


def test_black_with_sound_keeps_the_timeline(clip, tmp_path):
    source = clip(filters=BLACK, audio=GOOD_SOUND)
    assert status(repair(source)) == {"opening": "fixed"}
    out = tmp_path / "out.mp4"
    assert stamps(out) == pytest.approx(stamps(source), abs=0.001)
    frames = pictures(out)
    assert frames[0][1].max() > 100
    assert np.abs(frames[0][1].astype(int) - frames[30][1]).mean() < 3
    assert len(sound(out)) == len(sound(source))


def test_everything_at_once(clip, tmp_path):
    source = clip(
        Words("Then the ships", 0.8, 0.8), filters=BLACK, audio="sine=r=48000,volume=-14dB", seconds=4
    )
    result = repair(source)
    assert status(result) == {"text": "fixed", "opening": "fixed", "loudness": "fixed"}
    assert fix.check(tmp_path / "out.mp4", ALL).findings == []


def test_clean_clip_writes_nothing(clip, tmp_path):
    result = repair(clip(Words("Then the ships", 0.4), audio=GOOD_SOUND))
    assert result.findings == [] and result.output is None and result.ok
    assert not (tmp_path / "out.mp4").exists()


def test_no_sound(clip):
    result = repair(clip(LOW))
    assert status(result) == {"text": "fixed"}
    assert "no sound" in result.notes


def test_landscape_still_gets_its_sound_fixed(clip):
    result = repair(clip(LOW, size=(640, 360), audio="sine=r=48000,volume=-14dB"))
    assert status(result) == {"loudness": "fixed"}
    assert "not 9:16" in result.notes[0]


def test_hdr_picture_is_copied(clip, tmp_path):
    tags = ["-x264-params", "colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc"]
    source = clip(LOW, audio="sine=r=48000,volume=-14dB", extra=tags)
    result = repair(source)
    assert status(result) == {"loudness": "fixed"} and "HDR" in result.notes[0]
    assert packets(tmp_path / "out.mp4") == packets(source)


def test_rotated_phone_clip(clip, tmp_path):
    upright = clip(LOW, seconds=2)
    source = tmp_path / "phone.mp4"
    ffmpeg(["-i", upright, "-vf", "transpose=1", "-c:v", "libx264", tmp_path / "lying.mp4"])
    ffmpeg(["-display_rotation", "90", "-i", tmp_path / "lying.mp4", "-c", "copy", source])
    assert (probe(source).width, probe(source).height) == (360, 640)
    assert status(repair(source)) == {"text": "fixed"}
    assert pictures(tmp_path / "out.mp4")[0][1].shape == (640, 360, 3)


def test_variable_frame_rate(clip, tmp_path):
    uneven = "select='not(mod(n,3))+gt(mod(t,1),0.6)'"
    source = clip(LOW, filters=f"{FLASH},{uneven}", audio=BEEP, extra=["-fps_mode", "vfr"])
    gaps = np.diff(stamps(source))
    assert gaps.max() > 2 * gaps.min()
    before = flash_and_beep(source)
    assert status(repair(source))["text"] == "fixed"
    out = tmp_path / "out.mp4"
    assert stamps(out) == pytest.approx(stamps(source), abs=0.001)
    assert flash_and_beep(out) == pytest.approx(before, abs=0.034)


@pytest.mark.parametrize("seconds, fps, count", [(0.2, 30, 6), (3, 2, 6)], ids=["very short", "slideshow"])
def test_every_frame_is_checked_when_few_are_unread(clip, seconds, fps, count):
    result = repair(clip(LOW, seconds=seconds, fps=fps))
    assert status(result) == {"text": "fixed"}
    assert result.verification == {"frames_read": count, "frames": "all"}


def test_failed_encode_leaves_nothing(clip, tmp_path, monkeypatch):
    source = clip(LOW)

    def broken(args):
        Path(args[-1]).write_bytes(b"half a file")
        raise VideolintError("disk full")

    monkeypatch.setattr(fix, "ffmpeg", broken)
    with pytest.raises(VideolintError, match="disk full"):
        repair(source)
    assert not (tmp_path / "out.mp4").exists() and leftovers(tmp_path) == []


# Paths


def test_existing_output_needs_force(clip, tmp_path):
    source = clip(LOW, seconds=1)
    (tmp_path / "out.mp4").write_text("mine")
    with pytest.raises(VideolintError, match="--force"):
        repair(source)
    assert (tmp_path / "out.mp4").read_text() == "mine"
    assert repair(source, force=True).ok


@pytest.mark.parametrize("name", ["a.mp4", "A.MP4", "sub/../a.mp4"])
def test_input_is_never_overwritten(tmp_path, name):
    (tmp_path / "a.mp4").write_text("mine")
    (tmp_path / "sub").mkdir()
    for out, other in ((tmp_path / name, None), (tmp_path / "b.mp4", tmp_path / name)):
        with pytest.raises(VideolintError, match="overwrite the input"):
            fix.plan_paths(tmp_path / "a.mp4", out, other, force=True)


def test_link_to_the_input_is_refused(tmp_path):
    (tmp_path / "a.mp4").write_text("mine")
    os.link(tmp_path / "a.mp4", tmp_path / "b.mp4")
    with pytest.raises(VideolintError, match="overwrite the input"):
        fix.plan_paths(tmp_path / "a.mp4", tmp_path / "b.mp4", None, force=True)


def test_output_and_comparison_must_differ(tmp_path):
    with pytest.raises(VideolintError, match="before/after"):
        fix.plan_paths(tmp_path / "a.mp4", tmp_path / "b.mp4", tmp_path / "B.mp4", force=True)


def test_file_that_appears_meanwhile_is_kept(tmp_path):
    made, target = tmp_path / "made.mp4", tmp_path / "target.mp4"
    made.write_text("new")
    target.write_text("somebody else's")
    with pytest.raises(VideolintError, match="exists"):
        fix.publish(made, target, force=False)
    assert target.read_text() == "somebody else's"
    fix.publish(made, target, force=True)
    assert target.read_text() == "new"


def test_cut_that_makes_the_sound_too_loud(clip, tmp_path):
    """Fine as a whole, but over the limit once the quiet start is gone."""
    quiet_start = "volume=10dB,volume=0:enable='lt(t,0.9)'"
    source = clip(filters=BLACK, audio="sine=f=1000:r=44100", audio_filters=quiet_start, seconds=1.5)
    assert audio.measure(source).state == "ok"
    assert audio.measure(source, 0.8).state == "high"
    assert status(repair(source)) == {"opening": "fixed"}
    out = tmp_path / "out.mp4"
    assert audio.measure(out).state == "ok"
    with av.open(str(out)) as c:
        assert c.streams.audio[0].codec_context.sample_rate == 48000


def test_one_digit_on_black_is_not_cut(clip):
    source = clip(Words("3", 0.5, 0, 0.3, size=0.1, grey=48), filters=BLACK)
    assert "opening" not in status(repair(source))


def test_all_black(clip):
    dark = repair(clip(picture="color=black", seconds=0.6)).findings[0]
    assert dark.status == "remains" and "nothing but black" in dark.problem
    assert "longer" not in dark.result
    assert dark.before["silent"] is None


def test_odd_size_is_left_alone(clip, tmp_path):
    source = tmp_path / "odd.mp4"
    even = clip(LOW, size=(362, 642), audio="sine=r=48000,volume=-14dB", seconds=1)
    ffmpeg(["-i", even, "-vf", "crop=361:641:0:0:exact=1,format=yuv444p", "-c:v", "libx264", source])
    result = repair(source)
    assert status(result) == {"loudness": "fixed"} and "361x641 (odd size)" in result.notes[0]
    assert packets(tmp_path / "out.mp4") == packets(source)


def test_half_a_file_is_refused(clip, tmp_path):
    whole = clip(LOW, seconds=4, picture="testsrc2", extra=["-movflags", "+faststart"])
    half = tmp_path / "half.mp4"
    half.write_bytes(whole.read_bytes()[: whole.stat().st_size // 2])
    with pytest.raises(VideolintError, match="incomplete"):
        repair(half)


def test_second_sound_track_is_mentioned(clip, tmp_path):
    one, two = clip(audio=GOOD_SOUND, seconds=1), tmp_path / "two.mp4"
    ffmpeg(["-i", one, "-map", "0:v", "-map", "0:a", "-map", "0:a", "-c", "copy", two])
    assert "2 sound tracks" in repair(two).notes[0]


# Checking the result: what the reader sees in the output decides the verdict


def patched(monkeypatch, *later):
    """Real reading of the input, then these lists of boxes for each reading of an output."""
    real, answers = fix.read_text, list(later)

    def reader(path, info, times, *rest):
        if len(rest) == 0:
            return real(path, info, times)
        extra = answers.pop(0)
        good = real(path, info, times, *rest)
        return Reading(good.boxes + extra, good.times, good.seen)

    monkeypatch.setattr(fix, "read_text", reader)


HIDDEN = TextBox(1.0, "stray", (0.3, 0.80, 0.6, 0.84))


def miss_in_the_input(monkeypatch, word):
    """The first look at the input does not see `word`. Returns the readings of the output as they are made."""
    real, later = fix.read_text, []

    def reader(path, info, times, *rest):
        reading = real(path, info, times, *rest)
        if rest:
            later.append(reading)
            return reading
        return Reading([b for b in reading.boxes if word not in b.text], reading.times, reading.seen)

    monkeypatch.setattr(fix, "read_text", reader)
    return later


def test_second_try_succeeds(clip, monkeypatch):
    """A line that was missed in the input shows up in the output; then it must be fixed too."""
    later = miss_in_the_input(monkeypatch, "Down")
    source = clip(Words("Then the ships", 0.77), Words("Down here too", 0.85))
    result = repair(source)
    assert len(later) == 2
    assert status(result) == {"text": "fixed"}
    assert fix.check(source.with_name("out.mp4"), ALL).findings == []


def test_line_found_by_the_second_try_must_be_read_again_too(clip, monkeypatch):
    miss_in_the_input(monkeypatch, "Down")
    source = clip(Words("Then the ships", 0.77), Words("Down here too", 0.85))
    lose(monkeypatch, "Down")
    text = repair(source).findings[0]
    assert text.status == "unconfirmed" and text.after["not_read_again"] == ["Down here too"]


def test_second_try_fails(clip, monkeypatch):
    patched(monkeypatch, [HIDDEN], [HIDDEN])
    result = repair(clip(LOW))
    assert status(result) == {"text": "remains"} and not result.ok


def lose(monkeypatch, word, close=True):
    """`word` cannot be read any more in the finished file; with close=False, only not in the whole frame."""
    frames, closer = fix.find_frames, fix.read_closer
    monkeypatch.setattr(
        fix,
        "find_frames",
        lambda *a, **k: [[b for b in g if word not in b.text] for g in frames(*a, **k)],
    )
    if close:
        monkeypatch.setattr(fix, "read_closer", lambda *a: [b for b in closer(*a) if word not in b.text])


def test_small_line_missed_in_the_whole_frame_is_found_up_close(clip, monkeypatch):
    source = clip(Words("Then the ships", 0.80), Words("came back again", 0.86))
    lose(monkeypatch, "back", close=False)
    assert status(repair(source)) == {"text": "fixed"}


def test_line_that_cannot_be_read_again(clip, monkeypatch):
    lines = [Words("Then the ships", 0.80), Words("came back again", 0.86)]
    source = clip(*lines)
    lose(monkeypatch, "back")
    result = repair(source)
    assert status(result) == {"text": "unconfirmed"} and not result.ok
    assert result.findings[0].after["not_read_again"] == ["came back again"]


def test_text_everywhere_is_reported_and_the_rest_still_fixed(clip):
    words = [Words(f"line number {i}", y, size=0.03) for i, y in enumerate(np.linspace(0.02, 0.98, 16))]
    result = repair(clip(*words, audio="sine=r=48000,volume=-14dB"))
    assert status(result) == {"text": "remains", "loudness": "fixed"} and not result.ok


def test_every_hidden_caption_must_be_read_again(clip, monkeypatch):
    """Six captions in the same place are six things to find, not one."""
    names = ["first ship", "red canal", "old bridge", "deep water", "long rope", "last port"]
    source = clip(*[Words(n, 0.8, i / 2, i / 2 + 0.5) for i, n in enumerate(names)])
    lose(monkeypatch, "rope")
    text = repair(source).findings[0]
    assert text.status == "unconfirmed" and text.after["not_read_again"] == ["long rope"]


def test_similar_captions_do_not_stand_in_for_each_other(clip, monkeypatch):
    source = clip(Words("one ship", 0.8, 0, 1.5), Words("two ships", 0.8, 1.5))
    lose(monkeypatch, "two")
    text = repair(source).findings[0]
    assert text.status == "unconfirmed" and text.after["not_read_again"] == ["two ships"]


def test_check_of_the_output_uses_new_frames_only(clip, monkeypatch):
    """Uneven frame times: the frames read must be the frames picked."""
    uneven = "select='not(mod(n,6))+gt(mod(t,1),0.7)'"
    source = clip(LOW, filters=uneven, extra=["-fps_mode", "vfr"])
    readings, real = [], fix.read_text
    monkeypatch.setattr(fix, "read_text", lambda *a: readings.append(real(*a)) or readings[-1])
    result = repair(source)
    assert result.verification["frames"] == "not used for the fix"
    before, after = readings
    assert not {round(t, 3) for t in before.seen} & {round(t, 3) for t in after.seen}
    assert len(after.times) == result.verification["frames_read"] == 24


def test_neighbours_in_the_output_are_new_frames_too(clip, monkeypatch):
    """A sign that shows for an instant makes the check look at the frames around it."""
    source = clip(LOW, Words("A SIGN", 0.4, 0.17, 0.24))
    readings, real = [], fix.read_text
    monkeypatch.setattr(fix, "read_text", lambda *a: readings.append(real(*a)) or readings[-1])
    assert repair(source).verification["frames"] == "not used for the fix"
    before, after = readings
    assert len(after.seen) > len(after.times)
    assert not {round(t, 3) for t in before.seen} & {round(t, 3) for t in after.seen}


@pytest.mark.parametrize(
    "codec, fits, not_in",
    [
        ("prores_ks", "out.mov", ["out.mp4"]),
        ("libvpx-vp9", "out.mp4", ["out.mov"]),
        ("libvpx", None, ["out.mp4", "out.mov"]),
    ],
)
def test_picture_that_does_not_fit_into_the_file_type(clip, tmp_path, codec, fits, not_in):
    source = tmp_path / "odd.mkv"
    quiet = clip(audio="sine=r=48000,volume=-14dB", seconds=0.5, size=(640, 360))
    ffmpeg(["-i", quiet, "-c:v", codec, "-c:a", "copy", source])
    for name in not_in:
        with pytest.raises(VideolintError, match="cannot hold the picture .* H.264"):
            repair(source, out=name)
    if fits:
        assert repair(source, out=fits).ok


def test_drive_without_permissions(clip, tmp_path, monkeypatch):
    def refuse(*_, **__):
        raise PermissionError(1, "Operation not permitted")

    source = clip(audio="sine=r=48000,volume=-14dB", seconds=0.5, size=(640, 360))
    monkeypatch.setattr(os, "chmod", refuse)
    assert repair(source).ok and not leftovers(tmp_path)


@pytest.mark.skipif(os.name == "nt", reason="Windows renames, and has no umask")
@pytest.mark.parametrize("links", [True, False])
def test_publish_on_posix(tmp_path, monkeypatch, links):
    def refuse(*_):
        raise PermissionError(1, "Operation not permitted")

    if not links:
        monkeypatch.setattr(os, "link", refuse)
    target = tmp_path / "out.mp4"
    made = fix.temporary_beside(target)
    made.write_text("new")
    fix.publish(made, target, force=False)
    assert target.read_text() == "new" and not made.exists()
    mask = os.umask(0)
    os.umask(mask)
    assert target.stat().st_mode & 0o777 == 0o666 & ~mask
    made = fix.temporary_beside(target)
    with pytest.raises(VideolintError, match="exists"):
        fix.publish(made, target, force=False)
    assert target.read_text() == "new"
