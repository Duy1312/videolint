import json
import os
import subprocess
import sys

import numpy as np
import pytest
from conftest import GOOD_SOUND, Words, pictures

from videolint import cli
from videolint.compare import LEFT, RIGHT, TOP, best_window, facts
from videolint.fix import Finding
from videolint.media import probe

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
    assert info.duration == pytest.approx(2.2, abs=0.1)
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
    assert probe(tmp_path / "clip.before-after.mp4").duration == pytest.approx(8, abs=0.1)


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


def test_failed_comparison_keeps_the_fixed_video(clip, tmp_path, monkeypatch, capsys):
    from videolint import compare, fix

    def broken(*_):
        raise fix.VideolintError("no font")

    monkeypatch.setattr(fix, "make_comparison", broken)
    assert compare.make_comparison is not broken
    assert cli.main(["fix", str(clip(LOW, seconds=1))]) == 1
    assert (tmp_path / "clip.fixed.mp4").exists()
    assert "comparison failed: no font" in capsys.readouterr().out
