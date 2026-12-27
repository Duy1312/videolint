import pytest
from conftest import Words

from videolint.media import VideolintError, ffmpeg, frames_at, probe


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
    assert probe(path).stamps == pytest.approx([i / 25 for i in range(25)], abs=0.001)


def test_uneven_frame_times(clip):
    path = clip(filters="select='not(mod(n,6))+gt(mod(t,1),0.7)'", extra=["-fps_mode", "vfr"], seconds=2)
    stamps = probe(path).stamps
    frames = frames_at(path, probe(path), stamps)
    assert [frames[t][0] for t in stamps] == pytest.approx(stamps, abs=0.001)
    assert frames_at(path, probe(path), [0.19])[0.19][0] == 0  # the first frame is still on screen


def test_picture_that_starts_after_the_sound(clip, tmp_path):
    path = tmp_path / "late.mp4"
    source = clip(Words("now", 0.5, 1.0, 2.0), audio="sine")
    ffmpeg(
        ["-itsoffset", "0.5", "-i", source, "-i", source, "-map", "0:v", "-map", "1:a", "-c", "copy", path]
    )
    info = probe(path)
    assert (info.start, info.end) == pytest.approx((0.5, 3.5), abs=0.04)
    frames = frames_at(path, probe(path), [1.3, 1.7])
    assert [frames[t][1].max() > 230 for t in (1.3, 1.7)] == [False, True]


@pytest.mark.parametrize("comment", ["pts_time: mark", "pts_time: 1234", "n: 0 pts: 0 pts_time:77"])
def test_metadata_is_not_taken_for_frame_times(clip, comment):
    path = clip(seconds=0.5, extra=["-metadata", f"comment={comment}"])
    assert frames_at(path, probe(path), [0.2])[0.2][0] == pytest.approx(0.2, abs=0.001)


def test_folder_is_not_a_file(tmp_path):
    with pytest.raises(VideolintError, match="is not a file"):
        probe(tmp_path)


def test_display_width_is_not_rounded_to_even(clip):
    info = probe(clip(filters="setsar=361/360:max=1000", seconds=0.2))
    assert (info.width, info.height, info.odd) == (361, 640, True)


CLOSE = "settb=1/1000,setpts='if(lt(N,3),N,PTS)'"  # the first three frames are 1 ms apart


def test_frames_one_millisecond_apart(clip):
    first = f"drawbox=c=white:t=fill:enable='eq(n,0)',{CLOSE}"
    path = clip(
        filters=first, seconds=0.24, fps=25, extra=["-fps_mode", "passthrough", "-enc_time_base:v", "1/1000"]
    )
    info = probe(path)
    assert info.stamps == pytest.approx([0, 0.001, 0.002, 0.12, 0.16, 0.2])
    frames = frames_at(path, info, list(info.stamps))
    assert [frames[t][0] for t in info.stamps] == pytest.approx(info.stamps)
    assert [frames[t][1].mean() > 200 for t in info.stamps] == [True] + [False] * 5
