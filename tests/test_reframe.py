import numpy as np
import pytest
from PIL import Image

from videolint.media import ffmpeg
from videolint.reframe import Transform, _best_offset, filtergraph, solve, write_mask
from videolint.zones import PLATFORMS, touches, zones_for

ZONES = zones_for(list(PLATFORMS))
FRAME = (1080, 1920)


def clear(t, rects):
    return not any(touches(t.apply(r), z) for r in rects for z in ZONES)


def test_low_caption_only_needs_a_shift():
    t = solve([(0.2, 0.76, 0.8, 0.80)], ZONES, FRAME)
    assert t.scale == 1
    assert -0.08 <= t.y / 1920 <= -0.05
    assert clear(t, [(0.2, 0.76, 0.8, 0.80)])


def test_title_and_caption_get_the_largest_picture_that_works():
    rects = [(0.2, 0.05, 0.8, 0.14), (0.2, 0.76, 0.8, 0.80)]
    t = solve(rects, ZONES, FRAME)
    assert clear(t, rects)
    bigger = tuple(round(v * (t.scale + 0.01) / 2) * 2 for v in FRAME)
    for y in range(-154, 1920 - bigger[1] + 154, 2):  # brute force: one step larger never fits
        for x in range(0, 1080 - bigger[0] + 1, 2):
            moved = Transform(FRAME, bigger, x, y)
            wide = [
                (a - 0.008 / t.scale, b - 0.008 / t.scale, c + 0.008 / t.scale, d + 0.008 / t.scale)
                for a, b, c, d in rects
            ]
            assert not clear(moved, wide)


@pytest.mark.parametrize("frame, scale", [((360, 640), 0.92), ((540, 960), 0.91)])
def test_pixel_rounding_is_part_of_the_search(frame, scale):
    t = solve([(0.2, 0.10, 0.8, 0.14), (0.2, 0.76, 0.8, 0.799)], ZONES, frame)
    assert clear(t, [(0.2, 0.10, 0.8, 0.14), (0.2, 0.76, 0.8, 0.799)])
    assert t.scale == pytest.approx(scale, abs=0.005)


def test_margin_is_given_up_before_the_fix():
    rects = [(0.3, 0.035, 0.7, 0.965)]
    t = solve(rects, ZONES, FRAME)
    assert t.scale == pytest.approx(0.70, abs=0.001)
    assert clear(t, rects)
    assert _best_offset(np.array(rects), ZONES, FRAME, t.size, 0.008) is None


def test_text_everywhere_has_no_solution():
    assert solve([(0, 0, 1, 1)], ZONES, FRAME) is None


def test_invert_undoes_apply():
    t = Transform(FRAME, (822, 1462), 124, 238)
    box = (0.2, 0.3, 0.8, 0.4)
    assert t.invert(t.apply(box)) == pytest.approx(box)


@pytest.mark.parametrize("frame", [(720, 1280), (540, 960), (1080, 1920), (362, 642)])
@pytest.mark.parametrize(
    "percent, x, y", [(81, 0.095, 0.045), (76, 0.115, 0.125), (90, 0.03, -0.05), (70, 0, 0)]
)
def test_edges_are_filled_from_the_picture(tmp_path, frame, percent, x, y):
    """A plain bright picture must stay bright to the last pixel, whatever the rounding."""
    size = tuple(round(v * percent / 200) * 2 for v in frame)
    t = Transform(frame, size, round(frame[0] * x / 2) * 2, round(frame[1] * y / 2) * 2)
    write_mask(t, tmp_path / "mask.png")
    source = f"color=0xE0A040:s={frame[0]}x{frame[1]},format=yuv420p"
    ffmpeg(
        ["-f", "lavfi", "-i", source, "-i", tmp_path / "mask.png",
         "-filter_complex", filtergraph(t, "0:v", "1:v", "out"),
         "-map", "[out]", "-frames:v", 1, tmp_path / "out.png"]
    )  # fmt: skip
    out = np.asarray(Image.open(tmp_path / "out.png").convert("RGB")).astype(int)
    assert out.shape[:2] == (frame[1], frame[0])
    assert np.abs(out - (0xE0, 0xA0, 0x40)).max() <= 12
