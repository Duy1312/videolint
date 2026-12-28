import numpy as np
import pytest
from conftest import Words

from videolint import text
from videolint.media import frames_at, probe
from videolint.text import (
    TextBox,
    find_text,
    ignorer,
    neighbours,
    read_closer,
    read_frame,
    read_text,
    sample_times,
)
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


def test_text_it_cannot_read_is_still_text(clip):
    reading = read(clip(Words("Then the ships", 0.8, flip=True)))
    assert len(reading.boxes) == len(reading.times)
    assert {b.text for b in reading.boxes} == {""}
    assert all(b.middle == pytest.approx(0.8, abs=0.02) for b in reading.boxes)


@pytest.mark.parametrize(
    "width, others, read, expected",
    [
        (1.6, 0, "", "text"),
        (1.6, 5, "", "text"),
        (1.25, 0, "", "text"),
        (1.25, 2, "", "text"),
        (1.25, 3, "", "unsure"),
        (1.1, 0, "", "unsure"),
        (3.4, 0, "'", "text"),  # a whole line read as one mark
    ],
)
def test_shape_of_what_cannot_be_read(monkeypatch, width, others, read, expected):
    def box(x, w):
        return np.array([(x, 100), (x + w, 100), (x + w, 140), (x, 140)], dtype=float)

    class Found:
        boxes = np.array([box(10, 40 * width), *(box(200 + 50 * i, 40) for i in range(others))])

    class Read:
        boxes, txts, scores = (Found.boxes[:1], (read,), (0.9,)) if read else (None, None, None)

    monkeypatch.setattr(text, "_engine", lambda: lambda *a, use_rec, **k: Read if use_rec else Found)
    first = find_text(0, np.zeros((960, 540, 3), np.uint8))[0]
    assert (first.text, first.unsure) == ("", expected == "unsure")


def test_no_frame_is_looked_at_twice(clip, monkeypatch):
    find, times = text.find_text, []

    def count(t, *rest):
        times.append(t)
        return find(t, *rest)

    monkeypatch.setattr(text, "find_text", count)
    read(clip(Words("Then the ships", 0.8, 0.95, 1.8, flip=True)))
    assert len(times) == 6  # seen twice: a third frame beside them would change nothing
    times.clear()
    read(clip(Words("Then the ships", 0.8, 0, 0.1), seconds=0.6, fps=10, name="short.mp4"))
    assert len(times) == len(set(times))


@pytest.mark.parametrize(
    "samples, beside, expected",
    [
        (1, "unread", "unsure"),
        (1, "unsure", "unsure"),  # a shape can be sure in one frame and unsure in the next
        (1, "elsewhere", "dropped"),
        (2, "unread", "unsure"),
        (3, "unread", "text"),
    ],
)
@pytest.mark.parametrize("words", ["", "eadac"], ids=["unread", "misread"])
def test_little_seen_of_what_it_cannot_read(clip, monkeypatch, words, samples, beside, expected):
    """Patterns on clothes and medals pass for text in a frame or two. Captions stay, or come back."""
    path = clip()
    info = probe(path)
    sampled = [info.shown(t) for t in sample_times(info.end, info.start)]
    shown = sampled[2 : 2 + samples]
    around = {n for t in shown for n in neighbours(t, info, list(info.stamps))}
    place, away = (0.4, 0.78, 0.5, 0.82), (0.4, 0.3, 0.5, 0.34)

    def find(t, frame, *_):
        if t in shown:
            return [TextBox(t, words if t == shown[0] else "", place)]
        return (
            [TextBox(t, "", away if beside == "elsewhere" else place, beside == "unsure")]
            if t in around
            else []
        )

    monkeypatch.setattr(text, "find_text", find)
    reading = read(path)
    assert len(reading.boxes) == (samples if expected == "text" else 0)
    assert len(reading.unsure) == (samples if expected == "unsure" else 0)


@pytest.mark.parametrize(
    "value, line, expected",
    [
        ("VINEGAR", "vinegar", True),
        ("VINEGAR", "/Vinegar!", True),
        ("VINEGAR", "vinegar and salt", False),
        ("VINEGAR", "INEGAR", False),
        ("*INEGAR", "VINEGAR", True),
        ("*INEGAR", "INEGAR", True),
        ("Okay. Goodbye, Bobble.", "Okay. Goodbye.", False),
        ("C\u1ea6U", "CA\u0302\u0300U", True),  # the same word, composed and decomposed
        ("CA\u0302\u0300U", "c\u1ea7u", True),
        ("CAU", "C\u1ea6U", False),
        ("00", "00", True),
        ("00", "100", False),
        ("a.c", "abc", False),
        ("*", "", False),
        ("*read*", "", False),
        ("(text it cannot read)", "", True),
        ("(text it cannot read)", "VINEGAR", False),
    ],
)
def test_ignored_lines(value, line, expected):
    assert ignorer([value])(TextBox(0, line, (0, 0, 1, 1))) is expected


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
