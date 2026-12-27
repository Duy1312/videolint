import math

import pytest

from videolint import audio
from videolint.media import ffmpeg

TONE = "sine=f=1000:r=48000"  # -21 LUFS, peak -18


@pytest.mark.parametrize(
    "volume, state", [("-12dB", "low"), ("6dB", "ok"), ("14dB", "high")], ids=["quiet", "fine", "loud"]
)
def test_state(clip, volume, state):
    assert audio.measure(clip(audio=f"{TONE},volume={volume}")).state == state


def corrected(path, level):
    out = path.with_name("corrected.m4a")
    ffmpeg(["-i", path, "-vn", "-af", audio.correction(path, level), *audio.AAC, out])
    return audio.measure(out)


def peaky(level, every=0.25, top=1.0):
    """A soft tone with short clicks far above it."""
    return f"aevalsrc='{level}*sin(2*PI*1000*t)+{top}*lt(mod(t,{every}),0.0003)':s=48000"


def test_loud_peaks_alone_are_a_problem(clip):
    level = audio.measure(clip(audio=peaky(0.26)))
    assert audio.QUIETEST <= level.lufs <= audio.LOUDEST
    assert level.state == "peak"


def test_silence(clip):
    assert audio.measure(clip(audio="anullsrc")).state == "silent"


def test_very_short_sound_is_not_rated(clip):
    short = clip(audio=TONE, audio_filters="atrim=end=0.2")
    assert audio.measure(short).state == "unmeasurable"


def test_very_short_sound_that_clips(clip):
    path = clip(audio=TONE, audio_filters="volume=18.5dB,atrim=end=0.2", extra=["-b:a", "256k"])
    level = audio.measure(path)
    assert math.isinf(level.lufs)
    assert level.state == "peak"
    assert corrected(path, level).peak <= -1


@pytest.mark.parametrize("source", [f"{TONE},volume=-12dB", f"{TONE},volume=15dB", peaky(0.01, top=0.1)])
def test_correction_reaches_the_target(clip, source):
    path = clip(audio=source, seconds=4)
    level = audio.measure(path)
    assert level.wrong
    assert corrected(path, level).state == "ok"


def test_peaks_that_grow_in_the_encoder(tmp_path):
    """Drum hits come out of AAC above the ceiling that loudnorm gave them."""
    drums = "0.5*exp(-30*mod(t,0.25))*sin(2*PI*80*t)+0.3*exp(-60*mod(t+0.12,0.25))*(random(0)*2-1)"
    path = tmp_path / "drums.wav"
    ffmpeg(["-f", "lavfi", "-t", 4, "-i", f"aevalsrc='{drums}':s=48000", path])
    level = audio.measure(path)
    plain = path.with_name("plain.m4a")
    ffmpeg(["-i", path, "-vn", "-af", f"{level.filter()},aresample=48000", *audio.AAC, plain])
    assert audio.measure(plain).peak > audio.HIGHEST_PEAK
    assert corrected(path, level).state == "ok"


def test_silent_until(clip):
    late = clip(audio=f"{TONE},volume=0.001:enable='lt(t,1)'")
    assert not audio.silent_until(late, 0.8)
    hush = clip(audio=f"{TONE},volume=0:enable='lt(t,1)'", name="hush.mp4")
    assert audio.silent_until(hush, 0.8)


def test_sound_above_zero_lufs(clip):
    square = "0.99*sgn(sin(2*PI*1000*t))"
    path = clip(audio=f"aevalsrc='{square}|{square}':s=48000")
    level = audio.measure(path)
    assert level.lufs > 0
    assert corrected(path, level).state == "ok"


def test_result_is_near_the_target_not_just_inside_the_limits(clip):
    """Wide dynamics: loudnorm alone lands more than 1 LU away."""
    wide = "0.05*sin(2*PI*300*t)*(1+18*lt(mod(t,3),0.05))"
    path = clip(audio=f"aevalsrc='{wide}':s=48000", seconds=8)
    level = audio.measure(path)
    plain = path.with_name("plain.m4a")
    ffmpeg(["-i", path, "-vn", "-af", f"{level.filter()},aresample=48000", *audio.AAC, plain])
    assert abs(audio.measure(plain).lufs + 14) > 1
    assert corrected(path, level).lufs == pytest.approx(-14, abs=1)
