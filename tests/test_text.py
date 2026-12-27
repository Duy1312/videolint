import pytest
from conftest import Words

from videolint.media import frames_at, probe
from videolint.text import neighbours, read_closer, read_frame, read_text, sample_times
from videolint.zones import covered_fraction, is_covered, zones_for


def read(path):
    info = probe(path)
    return read_text(path, info, sample_times(info.end, info.start))


def test_overlapping_zones_are_counted_once():
    zones = [(0, 0, 0.4, 1), (0, 0, 0.4, 1)]
    assert covered_fraction((0, 0.4, 1, 0.5), zones) == pytest.approx(0.40)


def test_touching_edges_is_not_covered():
    assert covered_fraction((0.1, 0.1, 0.5, 0.2), [(0, 0.2, 1, 1), (0.5, 0, 1, 1)]) == 0


@pytest.mark.parametrize(
    "box, expected", [((678, 713), False), ((678, 714), False), ((669, 715), False), ((678, 715), True)]
)
def test_exactly_ten_percent_is_not_covered(box, expected):
    top, bottom = box
    assert is_covered((100 / 540, top / 960, 400 / 540, bottom / 960), zones_for(["shorts"])) is expected


def test_text_outside_the_frame_counts_as_covered():
    assert is_covered((0.8, 0.4, 1.2, 0.5), [])


def test_caption_is_found_where_it_is(clip):
    reading = read(clip(Words("Then the ships", 0.8)))
    assert {b.text for b in reading.boxes} == {"Then the ships"}
    assert all(b.middle == pytest.approx(0.8, abs=0.02) for b in reading.boxes)


def test_line_that_changes_words_is_kept(clip):
    words = [Words(w, 0.8, i / 2, i / 2 + 0.5) for i, w in enumerate(("one ship", "two ships", "then three"))]
    assert len({b.text for b in read(clip(*words, seconds=1.5)).boxes}) == 3


@pytest.mark.parametrize("start, end", [(0.95, 1.3), (0.75, 1.05)], ids=["stays after", "was there before"])
def test_short_caption_seen_once_is_kept(clip, start, end):
    path = clip(Words("WHO WON", 0.6, start, end), seconds=3)  # one sample, at 1.0 s
    assert {b.text for b in read(path).boxes} == {"WHO WON"}


def test_sign_in_a_moving_shot_is_dropped(clip):
    path = clip(Words("EXIT 24", 0.2, 0.8, 1.25, move=0.4), seconds=3)
    assert read(path).boxes == []


def test_samples():
    assert len(sample_times(0.2)) == 6
    assert len(sample_times(20)) == 40
    assert len(sample_times(600)) == 60


@pytest.mark.parametrize("y", [0.03, 0.5, 0.97])
def test_reading_closer_gives_places_in_the_whole_frame(clip, y):
    path = clip(Words("Then the ships", y))
    frame = frames_at(path, probe(path), [1])[1][1]
    whole, close = read_frame(1, frame)[0], read_closer(1, frame, (0.2, y - 0.02, 0.8, y + 0.02))[0]
    assert close.rect == pytest.approx(whole.rect, abs=0.01)


def test_samples_start_with_the_picture():
    times = sample_times(3.0, 1.0)
    assert times[0] == 1.0 and len(times) == 6 and 2.6 < times[-1] < 3.0


def test_neighbours_come_from_the_usable_frames(clip):
    info = probe(clip(seconds=1, fps=10))
    every = list(info.stamps)
    assert neighbours(0.5, info, every) == pytest.approx([0.3, 0.7])
    assert neighbours(0.0, info, every) == pytest.approx([0.2])
    assert neighbours(0.5, info, [t for t in every if t > 0.35]) == pytest.approx([0.4, 0.7])
    assert neighbours(0.5, info, []) == []
