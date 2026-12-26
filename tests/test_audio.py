import math

import pytest

from videolint import audio

TONE = "sine=f=1000:r=48000"  # -21 LUFS, peak -18


@pytest.mark.parametrize(
    "volume, state", [("-12dB", "low"), ("6dB", "ok"), ("14dB", "high")], ids=["quiet", "fine", "loud"]
)
def test_state(clip, volume, state):
    assert audio.measure(clip(audio=f"{TONE},volume={volume}")).state == state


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
    assert audio.measure(path, audio.correction(path, level)).peak == pytest.approx(-1.5, abs=0.3)


@pytest.mark.parametrize("source", [f"{TONE},volume=-12dB", f"{TONE},volume=15dB", peaky(0.01, top=0.1)])
def test_correction_reaches_the_target(clip, source):
    path = clip(audio=source, seconds=4)
    level = audio.measure(path)
    assert level.wrong
    assert audio.measure(path, audio.correction(path, level)).state == "ok"


def test_silent_until(clip):
    late = clip(audio=f"{TONE},volume=0.001:enable='lt(t,1)'")
    assert not audio.silent_until(late, 0.8)
    hush = clip(audio=f"{TONE},volume=0:enable='lt(t,1)'", name="hush.mp4")
    assert audio.silent_until(hush, 0.8)
