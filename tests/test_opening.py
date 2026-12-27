import pytest
from conftest import Words

from videolint.media import probe
from videolint.opening import detect

TONE = "sine=f=440:r=48000"


def black(seconds):
    return f"drawbox=c=black:t=fill:enable='lt(t,{seconds - 0.001})'"


def find(path):
    return detect(path, probe(path))


def test_black_start_is_found(clip):
    found = find(clip(filters=black(0.8)))
    assert found.seconds == pytest.approx(0.8, abs=0.01)
    assert found.silent and found.fixable


def test_normal_start(clip):
    assert find(clip()) is None


@pytest.mark.parametrize("size", [(540, 960), (1080, 1920)])
@pytest.mark.parametrize("end", [0.3, 0.8])
@pytest.mark.parametrize(
    "text, pixels, grey",
    [("GO", 40, 255), ("This canal took", 46, 65), ("This canal took", 46, 255), ("2,500 YEARS", 64, 14)],
)
def test_text_on_black_is_an_opening_not_a_fault(clip, size, end, text, pixels, grey):
    words = Words(text, 0.5, 0, end, size=pixels / size[1], grey=grey)
    assert find(clip(words, size=size, filters=black(0.8), seconds=1.2)) is None


def test_dim_text_it_cannot_read_is_not_cut(clip):
    dim = Words("Then the ships", 0.5, 0, 0.8, grey=48, flip=True)
    assert find(clip(dim, filters=black(0.8), seconds=1.2)) is None


def test_noise_on_black_is_still_a_fault(clip):
    noisy = f"{black(0.8)},noise=alls=12:allf=t"
    assert find(clip(filters=noisy, seconds=1.2)).fixable


@pytest.mark.parametrize("size", [(540, 960), (1080, 1920)])
def test_same_clip_without_the_text(clip, size):
    assert find(clip(size=size, filters=black(0.8), seconds=1.2)).fixable


def test_text_after_a_moment_of_black(clip):
    found = find(clip(Words("Later on", 0.5, 0.5, 0.8), filters=black(0.8)))
    assert found.seconds == pytest.approx(0.5, abs=0.01)


def test_long_black_is_left_alone(clip):
    assert find(clip(filters=black(1.9))).fixable
    assert not find(clip(filters=black(2.2), name="long.mp4")).fixable


def test_black_all_the_way(clip):
    assert not find(clip(picture="color=black")).fixable


@pytest.mark.parametrize(
    "sound, silent",
    [(f"{TONE},volume=0.001:enable='lt(t,0.9)'", False), (f"{TONE},volume=0:enable='lt(t,0.9)'", True)],
    ids=["faint sound", "true silence"],
)
def test_sound_over_the_black(clip, sound, silent):
    assert find(clip(filters=black(0.8), audio=sound)).silent is silent


def test_sound_that_starts_after_the_black(clip):
    path = clip(filters=black(0.8), audio=TONE, audio_filters="atrim=start=1.2")
    assert find(path).silent
