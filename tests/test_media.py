import pytest
from conftest import Words

from videolint.media import VideolintError, ffmpeg, frame_stamps, frames_at, probe


def test_rotated_phone_clip_is_reported_as_it_is_shown(clip, tmp_path):
    sideways = clip(size=(640, 360), seconds=0.5)
    turned = tmp_path / "turned.mp4"
    ffmpeg(["-display_rotation", "90", "-i", sideways, "-c", "copy", turned])
    info = probe(turned)
    assert (info.width, info.height) == (360, 640)
    assert info.vertical


def test_hdr_tags(clip):
    tags = ["-x264-params", "colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc"]
    assert probe(clip(seconds=0.5, extra=tags)).hdr
    assert not probe(clip(seconds=0.5, name="sdr.mp4")).hdr


def test_text_file_is_a_plain_error(tmp_path):
    fake = tmp_path / "fake.mp4"
    fake.write_text("hello")
    with pytest.raises(VideolintError, match="cannot read"):
        probe(fake)


def test_path_with_spaces_and_accents(clip):
    path = clip(name="thử nghiệm clip.mp4", seconds=0.5)
    info = probe(path)
    assert frames_at(path, info, [0.2])[0.2][1].shape == (960, 540, 3)


def test_frames_at_returns_the_frame_shown_then(clip):
    path = clip(Words("now", 0.5, 1.0, 2.0), seconds=3)
    frames = frames_at(path, probe(path), [0.5, 0.99, 1.0, 1.5, 2.5])
    assert [frames[t][1].max() > 230 for t in (0.5, 1.0, 1.5, 2.5)] == [False, True, True, False]
    assert frames[1.5][0] == pytest.approx(1.5, abs=0.02)


def test_frame_stamps_match_what_the_filters_see(clip):
    path = clip(seconds=1, fps=25)
    assert frame_stamps(path) == pytest.approx([i / 25 for i in range(25)], abs=0.001)
