import json
import os
import subprocess
import sys

import av
import numpy as np
import pytest
from conftest import GOOD_SOUND, Words, pictures, sound

from videolint import cli, fix, text
from videolint.compare import LEFT, PHONE, RIGHT, TOP, best_window, facts
from videolint.fix import Finding
from videolint.media import VideolintError, ffmpeg, probe

LOW = Words("Then the ships", 0.8)


def videolint(*args, **env):
    return subprocess.run(
        [sys.executable, "-m", "videolint.cli", *map(str, args)],
        capture_output=True,
        env={**os.environ, **env},
        check=False,
    )


def test_check(clip, capsys):
    assert cli.main(["check", str(clip(LOW, audio=GOOD_SOUND))]) == 1
    assert "app buttons hide text" in capsys.readouterr().out
    assert cli.main(["check", str(clip(Words("fine", 0.4), audio=GOOD_SOUND, name="ok.mp4"))]) == 0


def test_text_it_cannot_read_is_named(clip, capsys):
    path = str(clip(Words("Then the ships", 0.8, flip=True)))
    assert cli.main(["check", path]) == 1
    assert "0.0s  (text it cannot read)" in capsys.readouterr().out
    assert cli.main(["check", path, "--ignore", "(text it cannot read)"]) == 0  # as copied from the report
    assert "ignored as asked: '(text it cannot read)'" in capsys.readouterr().out


def test_what_may_be_a_short_word_gets_a_note(clip, capsys):
    box = "drawbox=x=160:y=500:w=24:h=30:c=white:t=5"
    assert cli.main(["check", str(clip(filters=box))]) == 0
    assert "may be a very short word: look at 0.0 s, 0.5 s, 1.0 s, ..." in capsys.readouterr().out


def test_ignore(clip, capsys):
    path = str(clip(LOW, audio=GOOD_SOUND))
    assert cli.main(["check", path, "--ignore", "then the SHIPS"]) == 0
    assert "ignored as asked: 'Then the ships'" in capsys.readouterr().out
    assert cli.main(["check", path, "--ignore", "ships", "--ignore", "x"]) == 1
    out = capsys.readouterr().out
    assert "nothing matched --ignore 'ships'" in out and "nothing matched --ignore 'x'" in out
    assert cli.main(["check", path, "--ignore", "*"]) == 2


def test_only_the_chosen_app_counts(clip):
    path = str(clip(Words("SIDE", 0.45, x=0.9), audio=GOOD_SOUND))  # Reels has no button this high
    assert cli.main(["check", path, "--for", "reels"]) == 0
    assert cli.main(["check", path, "--for", "TikTok, reels"]) == 1


def test_json_goes_to_stdout_alone(clip, tmp_path):
    done = videolint("fix", clip(LOW, seconds=1), "--json", "--no-compare")
    data = json.loads(done.stdout)
    assert done.returncode == 0 and data["ok"] and data["comparison"] is None
    assert data["output"].endswith("clip.fixed.mp4")
    assert b"reading the text" in done.stderr


def test_json_has_no_infinity(clip):
    quiet = clip(audio="sine=r=48000", audio_filters="volume=18.5dB,atrim=end=0.2", extra=["-b:a", "256k"])
    done = videolint("check", quiet, "--json")
    assert done.returncode == 1
    assert json.loads(done.stdout, parse_constant=pytest.fail)["findings"][0]["before"]["lufs"] is None


def test_errors_are_one_line_and_exit_2(tmp_path):
    done = videolint("fix", tmp_path / "nothing.mp4", "--json")
    assert done.returncode == 2
    assert "no such file" in json.loads(done.stdout)["error"]
    assert len(done.stderr.splitlines()) == 1


def test_console_that_cannot_show_the_path(clip):
    path = clip(LOW, name="cầu tàu đêm.mp4", seconds=1)
    done = videolint("fix", path, PYTHONIOENCODING="cp1252", PYTHONUTF8="0")
    assert done.returncode == 0, done.stderr
    assert path.with_name("cầu tàu đêm.before-after.mp4").exists()


def test_demo(tmp_path):
    assert cli.main(["demo", str(tmp_path)]) == 0
    assert {p.name for p in tmp_path.iterdir()} == {
        "videolint-demo.mp4",
        "videolint-demo.fixed.mp4",
        "videolint-demo.before-after.mp4",
    }
    assert cli.main(["demo", str(tmp_path)]) == 2  # nothing is replaced without --force


# The before/after clip


def phones(path, at):
    """The middle of both screens at a time, as mean colours."""
    frame = min(pictures(path), key=lambda item: abs(item[0] - at))[1].astype(float)
    y = TOP + 400
    return [frame[y : y + 60, x + 200 : x + 300].mean((0, 1)) for x in (LEFT, RIGHT)]


def test_comparison_shows_the_same_moment_on_both_phones(clip, tmp_path):
    colours = "geq=r='40*floor(T*2)':g=90:b=160"  # red counts half seconds
    black = "drawbox=c=black:t=fill:enable='lt(t,0.799)'"
    path = clip(
        Words("Then the ships", 0.8, 0.8),
        filters=f"{colours},{black}",
        audio=GOOD_SOUND + ",volume=0:enable='lt(t,1)'",
    )
    assert cli.main(["fix", str(path)]) == 0
    out = tmp_path / "clip.before-after.mp4"
    info = probe(out)
    assert (info.width, info.height) == (1920, 1080)
    assert info.end == pytest.approx(2.2, abs=0.1)
    for at in (0.1, 0.9, 1.9):
        left, right = phones(out, at)
        assert np.abs(left - right).max() < 12


def test_comparison_of_an_opening_starts_at_zero(clip, tmp_path):
    path = clip(filters="drawbox=c=black:t=fill:enable='lt(t,0.799)'")
    assert cli.main(["fix", str(path)]) == 0
    left, right = phones(tmp_path / "clip.before-after.mp4", 0)
    assert left.max() < 20 and right.max() > 100


def test_comparison_is_at_most_eight_seconds(clip, tmp_path):
    assert cli.main(["fix", str(clip(LOW, seconds=10, fps=10))]) == 0
    assert probe(tmp_path / "clip.before-after.mp4").end == pytest.approx(8, abs=0.1)


def test_facts_list_only_what_was_fixed():
    loud = {"lufs": -24.3, "peak": -9}, {"lufs": -14.1, "peak": -1.5}
    findings = [
        Finding("loudness", "", "fixed", before=loud[0], after=loud[1]),
        Finding("text", "", "remains", before={"frames_covered": 3, "frames_read": 9}),
    ]
    assert facts(findings) == [("Loudness", "-24.3 LUFS", "-14.1 LUFS")]


def test_best_window():
    assert best_window([1, 20, 21, 22], 30, 0, 8) == 20
    assert best_window([29], 30, 0, 8) == 22
    assert best_window([], 5, 0.8, 4.2) == 0.8


@pytest.mark.parametrize("error", [VideolintError("no font"), OSError("disk full")])
def test_failed_comparison_keeps_the_fixed_video(clip, tmp_path, monkeypatch, capsys, error):
    def broken(*_):
        raise error

    monkeypatch.setattr(fix, "make_comparison", broken)
    assert cli.main(["fix", str(clip(LOW, seconds=1)), "--json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["output"] == str(tmp_path / "clip.fixed.mp4") and data["comparison"] is None
    assert data["comparison_error"] == str(error) and not data["ok"]
    assert (tmp_path / "clip.fixed.mp4").exists()
    assert not list(tmp_path.glob(".videolint-*"))


def picture_rows(comparison):
    """Rows of each phone, on a column free of app buttons, that show the blue of the test clip."""
    frame = pictures(comparison)[3][1].astype(int)
    columns = [frame[TOP : TOP + PHONE[1], x + 380] for x in (LEFT, RIGHT)]
    # the app interface darkens the picture, so look at the hue; black bars and the menu have none
    return [int((column[:, 2] - column[:, 0] > 12).sum()) for column in columns]


def test_comparison_of_a_landscape_video(clip, tmp_path):
    assert cli.main(["fix", str(clip(size=(640, 360), audio="sine=r=48000,volume=-14dB", seconds=1))]) == 0
    out = tmp_path / "clip.before-after.mp4"
    assert (probe(out).width, probe(out).height) == (1920, 1080)
    assert picture_rows(out) == pytest.approx([522 * 360 / 640] * 2, abs=6)


def test_comparison_of_square_pixels_that_are_not_square(clip, tmp_path):
    """Stored 320x320, shown 180x320: fills the phone from top to bottom."""
    source = clip(size=(320, 320), filters="setsar=9/16", audio="sine=r=48000,volume=-14dB", seconds=1)
    assert cli.main(["fix", str(source)]) == 0
    assert picture_rows(tmp_path / "clip.before-after.mp4") == pytest.approx(
        [PHONE[1] - 70] * 2, abs=6
    )  # 70: the menu bar


def test_comparison_keeps_sound_and_picture_together(clip, tmp_path):
    """The picture starts half a second after the sound, as in some screen recordings."""
    flash = "drawbox=c=white:t=fill:enable='between(t,0.999,1.099)'"
    source, late = clip(LOW, filters=flash, seconds=2), tmp_path / "late.mp4"
    beep = "aevalsrc='0.6*sin(2*PI*1000*t)*gte(t,1.5)':s=48000:d=2.5"
    ffmpeg(["-itsoffset", 0.5, "-i", source, "-f", "lavfi", "-i", beep, "-c:v", "copy", "-c:a", "aac", late])
    assert cli.main(["fix", str(late)]) == 0
    out = tmp_path / "late.before-after.mp4"
    white = next(
        t for t, f in pictures(out) if f[TOP + 400 : TOP + 460, RIGHT + 200 : RIGHT + 300].mean() > 200
    )
    loud = float(np.argmax(np.abs(sound(out)) > 0.2)) / 48000
    assert white == pytest.approx(loud, abs=0.05)
    with av.open(str(out)) as c:
        assert c.streams.audio[0].start_time == 0  # nothing is lost before the first picture


def test_comparison_of_a_late_picture_reaches_its_end(clip, tmp_path):
    flash = "drawbox=c=white:t=fill:enable='gte(t,1.8)'"
    late = tmp_path / "late.mp4"
    beep = "sine=r=48000:d=2.5,volume=-14dB"
    ffmpeg(
        [
            "-itsoffset",
            0.5,
            "-i",
            clip(filters=flash, seconds=2),
            "-f",
            "lavfi",
            "-i",
            beep,
            "-c:v",
            "copy",
            late,
        ]
    )
    assert cli.main(["fix", str(late)]) == 0
    out = tmp_path / "late.before-after.mp4"
    assert probe(out).end == pytest.approx(2.5, abs=0.05)
    assert pictures(out)[-1][1][TOP + 430, RIGHT + 250].min() > 200


def test_name_of_the_comparison_comes_from_the_input(clip, tmp_path, capsys):
    path = clip(LOW, seconds=1)
    assert cli.main(["fix", str(path), "-o", str(tmp_path / "clip.before-after.mp4")]) == 2
    assert not (tmp_path / "clip.before-after.mp4").exists()
    assert "before/after" in capsys.readouterr().err


def test_demo_checks_everything_before_it_writes(tmp_path):
    mine, linked = tmp_path / "videolint-demo.mp4", tmp_path / "videolint-demo.fixed.mp4"
    mine.write_text("precious")
    os.link(mine, linked)
    assert cli.main(["demo", str(tmp_path), "--force"]) == 2
    assert mine.read_text() == linked.read_text() == "precious"
    mine.unlink()
    assert cli.main(["demo", str(tmp_path)]) == 2
    assert not mine.exists()


def test_usage_error_is_json_too(clip, capsys):
    assert cli.main(["check", "x.mp4", "--for", "tiktok,youtube", "--json"]) == 2
    assert "choose from" in json.loads(capsys.readouterr().out)["error"]


def test_json_keeps_the_file_name_in_any_console(clip):
    path = clip(Words("fine", 0.4), audio=GOOD_SOUND, name="cầu tàu đêm.mp4", seconds=1)
    data = json.loads(videolint("check", path, "--json", PYTHONIOENCODING="cp1252", PYTHONUTF8="0").stdout)
    assert data["input"] == str(path) and data["ok"]
    assert data["text_check"]["frames_read"] == 6 and "approximate" in data["text_check"]["zones"]


def test_broken_text_recognition_is_not_a_clean_result(clip, monkeypatch, capsys):
    def engine():
        def run(*_, **__):
            raise RuntimeError("Traceback (most recent call last):\n  File x\nFail: onnx went away\n")

        return run

    monkeypatch.setattr(text, "_engine", engine)
    assert cli.main(["check", str(clip(LOW, seconds=1)), "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "text recognition failed: Fail: onnx went away"


@pytest.mark.parametrize("args", [["fix", "."], ["check", "."], ["fix", "{clip}", "-o", "."]])
def test_folder_instead_of_a_file(clip, args, capsys):
    path = str(clip(seconds=0.5))
    assert cli.main([a.replace("{clip}", path) for a in args] + ["--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]
