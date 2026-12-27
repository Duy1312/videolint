# videolint v0.1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans. Execution method: native, one session.

**Goal:** one command, `videolint fix clip.mp4`, repairs a vertical video and shows the repair.

**Architecture:** probe + sample frames -> detect three problems -> build one ffmpeg encode with all fixes -> re-detect on the output -> optional comparison clip. ffmpeg is the only renderer; Python never touches full-size frames.

**Tech Stack:** Python >=3.12, `imageio-ffmpeg` (bundled ffmpeg), `av` (probe only), `rapidocr` + `onnxruntime` (bundled PP-OCRv6 small models, offline), `pillow`, `numpy`. hatchling, uv, pytest.

**Spec:** docs/superpowers/specs/2026-12-26-videolint-v0.1-design.md

## Global Constraints
- Works offline, no system ffmpeg, no API key.
- Input file is never modified. Outputs are atomic (temp file + rename).
- MIT; third-party data and fonts credited in THIRD_PARTY.md.
- Windows, macOS, Linux; paths with spaces and non-ASCII characters.
- Test clips are synthesised; the test suite finishes in about a minute with pytest-xdist.

## Review Focus
1. Phone footage with rotation metadata: treated at its displayed size. (Task 1, 4)
2. White text on a black background: not a black opening. (Task 3)
3. Text inside the filmed scene that appears once (a sign): must not shrink the video. (Task 2)
4. Variable frame rate input: frame count and sync kept. (Task 4)
5. Non-ASCII paths and Windows consoles that are not UTF-8: no crash. (Task 5)

## Types (src/videolint/)
```python
# media.py
class VideolintError(Exception): ...                      # shown as one line, exit 2
@dataclass(frozen=True) class Probe: width:int; height:int; fps:float; duration:float; has_audio:bool; hdr:bool; alpha:bool   # displayed size
def ffmpeg(args: list[str], **kw) -> subprocess.CompletedProcess   # raises VideolintError with the last stderr line
def probe(path: Path) -> Probe
def sample_frames(path, probe, times: list[float]) -> list[tuple[float, np.ndarray]]  # 540 px wide BGR, one sequential decode
# zones.py
Rect = tuple[float,float,float,float]                     # x0,y0,x1,y1 as fractions
PLATFORMS: dict[str, list[Rect]]                          # tiktok, reels, shorts
def zones_for(names: list[str]) -> list[Rect]
def covered_fraction(box: Rect, zones: list[Rect]) -> float   # union area, not sum
def is_covered(box: Rect, zones: list[Rect]) -> bool          # > 0.10
# text.py
@dataclass(frozen=True) class TextBox: t:float; text:str; rect:Rect
def read_text(samples, min_height=0.012) -> list[TextBox] # samples carry (t, frame, neighbour); applies the overlay rule
def overlay_text(boxes, look_again) -> list[TextBox]
# reframe.py
@dataclass(frozen=True) class Transform: scale:float; x:float; y:float   # .apply(rect), .invert(rect), .pixels(w,h)
def solve(rects: list[Rect], zones: list[Rect], size: tuple[int,int]) -> Transform | None
def filtergraph(t: Transform, w:int, h:int, src:str, out:str) -> str
# audio.py
@dataclass(frozen=True) class Loudness: lufs:float; peak:float; lra:float; thresh:float; offset:float
def measure(path) -> Loudness                             # fields may be -inf; .state: ok|low|high|peak|silent|unmeasurable
# opening.py
@dataclass(frozen=True) class BlackOpening: seconds:float; silent:bool
def detect(path, probe) -> BlackOpening | None
# fix.py
@dataclass class Finding: kind:str; message:str; fixed:bool|None; data:dict   # kind: text|loudness|opening|note
@dataclass class Result: input:str; output:str|None; comparison:str|None; findings:list[Finding]; verified:dict|None
def check(path, platforms) -> Analysis ; def fix(path, out, comparison: Path|None, platforms, force) -> Result
def plan_paths(src, out, comparison, force) -> None       # raises VideolintError
# compare.py
def make_comparison(before, after, out, analysis, lines: list[str]) -> None
```

## Decision rules (one definition, used everywhere)
- **Covered:** more than 10 % of a text box's area lies under the union of the selected platforms' zones (default: all three), with 1e-9 of slack for rounding. `check`, `fix`, the retry and the verification all use `is_covered`. The solver is stricter: every kept text box must touch no zone at all.
- **Kept text:** OCR score >= 0.6, >= 2 characters, height >= 1.2 % of the frame (times the transform scale when reading an output, so shrunk text is still tracked). Calibrated at the Task 1 checkpoint on fresh raw OCR of short pieces of the real videos (score and drop reason logged), looking at both kept and dropped boxes.
- **Overlay or scene?** Text whose line (vertical centre within 0.025, horizontal overlap) appears in another sample is kept. Text seen in a single sample is looked up 0.2 s before and 0.2 s after (clamped to the clip, distinct frames only): same place within 0.01 in either -> kept (short caption); otherwise dropped (sign in a moving shot). When checking the output, these neighbours are new frames too. No neighbour to look at -> kept.
- **Sampling:** evenly spaced, at least 6 samples, 2 per second, at most 60, so the step grows above 30 s (1 s at 60 s, 3 s at 180 s); coverage is verified on up to 24 frames (measured: 60 + 24 text-heavy frames read in about 22 s, encode `veryfast` 60 s in about 18 s). A caption shorter than the step can be missed; the JSON carries the step. Each sample keeps its two neighbour frames for the rule above.
- **Black frame:** the brightest pixel at 540 px wide is below 80/255. The opening is the leading run of such frames, decoded frame by frame over the first 2.5 s. OCR reads a copy, stretched to full contrast, of every frame of the run that is not flat (brightest minus darkest pixel above 2): any text (no size or repeat filter) ends the run before that frame. Runs above 2.0 s, and all-black clips, are reported but not changed.
- **Trim or hold:** trim only when every audio sample over the opening is exactly zero, or there is no audio there (a sound track that is over before the cut is dropped, with a note); otherwise hold the first visible frame and keep the timeline.
- **Loudness:** both loudnorm passes use I=-14, TP=-1.5, LRA=11; the second is fed the measured values. The result is tried on the AAC-encoded sound alone before the video encode: still below -16 (tall peaks) -> the missing gain goes on top behind a limiter; peak above -1 (AAC overshoot, seen on a real video) -> the limiter ceiling drops by the excess. At most 5 rounds, each aiming within 0.7 LU of -14; the best one is used. When the start is cut, the sound after the cut is what is measured and tuned, also when the whole file was fine. Levels above -1 LUFS are turned down before loudnorm, which cannot take them. Triggered when LUFS is outside [-16,-12] or peak > -1. LUFS -inf with a finite peak (e.g. 0.2 s of sound): no loudnorm; if peak > -1 a plain gain brings it to -1.5, else a note. No audio and silent are notes. Non-finite numbers are `null` in JSON. The final file is measured again; still outside -> problem remains, exit 1.
- **Solver:** gets the display size and tests the pixel-rounded transform that ffmpeg will use. First with a 0.008 margin around text; if no scale >= 0.70 works, again with no margin.
- **Retry:** boxes still covered on the output are mapped back to input space (inverse transform, plus trimmed seconds), added to the constraints, and the original input is rendered again, once. The final file is always the one verified.
- **Verified:** (a) coverage: 0 covered boxes on frames of the output whose real timestamps, neighbours included, were not read while solving; when fewer than 3 such frames exist (very short or low-fps clips) every frame of the output is read instead. (b) nothing lost: every box that was covered in the input is looked for at its new place, at its own sample time, first in the whole frame, then in a strip around the place (OCR misses about 3 % of shrunk lines in the whole frame). Found means that text covers at least half of the place. Every single box must be found; similar captions do not stand in for each other (measured on six real videos: 580 of 580 boxes found). Text found there and still covered counts under (a). Both hold -> fixed; a covered box in either set -> retry, then remains; a line that is not read again -> "could not confirm". The last two exit 1. The JSON gives the number of frames checked and whether they were new or all of them.
- **Timeline:** times count from the container's start, shared by picture and sound; samples and the comparison run from the first frame to the end of the last one. The frame times are read once per file version, in `probe`. `-fps_mode passthrough -enc_time_base demux`; tests compare decoded PTS, not frame counts.
- **Paths:** before any work, resolve input, output and comparison (`Path.resolve`, `samefile` when they exist, case-folded compare otherwise). Any two equal -> exit 2, also with `--force`. Existing targets -> exit 2 unless `--force`. Each file is rendered to a temp name in the target folder. With `--force` it is published by `os.replace`; without, by an operation that fails when the target exists (`os.rename` on Windows, `os.link` + unlink elsewhere; where there are no hard links, the name is claimed with `O_EXCL` and then replaced). Files get the usual permissions, not the private ones of a temporary file. If the comparison fails, the fixed video stays, the message says so, exit 1. The comparison is named after the input and sits in the output's folder. `demo` follows the same rules and checks all three paths before it writes anything.
- **Comparison:** always made unless `--no-compare` or nothing was fixed. Text fixed -> the up to 8 s with most covered samples, "After" offset by the trimmed seconds, outline follows the sampled boxes. Otherwise both phones play their own file from 0. Landscape and square pictures keep their shape, with bars. The side text lists only verified fixes, with the numbers (covered frames, LUFS before and after).
- **Inputs that are not repaired in full:** a file whose picture data ends more than 0.5 s before the length it claims -> exit 2 ("is incomplete"). Odd width or height -> picture left alone, note. More than one sound track -> only the first is kept, note. Display size takes the pixel aspect ratio into account.

### Task 1: media, zones, text
Files: `pyproject.toml`, `media.py`, `zones.py`, `text.py`, `tests/conftest.py` (clip factory: PIL text PNG over ffmpeg lavfi), `tests/test_media.py`, `tests/test_text.py`.
- [ ] Tests: `probe` of a 1920x1080 clip tagged rotate 90 gives 1080x1920; HDR tags give `hdr=True`; a text file raises VideolintError; a path `thử nghiệm clip.mp4` works; two overlapping zones that each cover the same 40 % of a box give exactly 0.40, touching edges give 0; a caption at y 0.80 is read with its box within 0.02.
- [ ] Implement by the rules above. OCR on 540 px frames, `Det.limit_side_len=640, limit_type=max`, no cls.
- [ ] Checkpoint: time decode + OCR on 15 s pieces of the two real videos, with parallel sessions; `fast` against `veryfast` for the encode. Lock sampling and preset so the 60 s target holds.
- [ ] Commit.

### Task 2: solver and one-off text
Files: `reframe.py`, `text.py`, `tests/test_reframe.py`.
- [ ] Tests: `(.2,.76,.8,.80)` -> scale 1.0, y in [-0.08,-0.05]; `(.2,.10,.8,.14)` + `(.2,.76,.8,.80)` -> feasible, all rects clear every zone after pixel rounding, and scale + 0.01 is infeasible (optimality, checked by brute force in the test); `(.3,.035,.7,.965)` -> solved at 0.70 without margin; `(0,0,1,1)` -> None; title from 0.10 and caption to 0.799 gives 0.92 at 360x640 and 0.91 at 540x960; `invert(apply(r)) == r`; text line that changes words is kept; one-off text present in its neighbour is kept; the same when only the earlier neighbour has it; one-off text that moved is dropped; the real one-off `WHO WON THIS DEAL?` case is kept.
- [ ] Implement. Scales 1.00 down to 0.70 step 0.01; x in 0..1-s; y in -0.08..1-s+0.08; first feasible scale, then smallest offset.
- [ ] Commit.

### Task 3: loudness and black opening
Files: `audio.py`, `opening.py`, tests for each.
- [ ] Tests, loudness: quiet tone low, loud tone high, peak-only case, silent, quiet sound with peaks 20 dB above its level ends inside [-16,-12] with peak <= -1; 0.2 s tone unmeasurable with peak fine and with peak too high, no audio. Opening: 0.8 s black found; `GO` 40 px white, `This canal took` 46 px at grey 65 and 255, and 64 px at grey 14 (at 540x960 and at 1080x1920), on black -> not black, also when it shows only for the first 0.3 s; same clip without text -> black; all black -> reported, not fixable; 1.9 s fixable and 2.2 s not; tone at volume 0.001 over the black, louder later -> hold, true silence -> trim, audio stream that starts after the black -> trim.
- [ ] Implement by the rules above.
- [ ] Commit.

### Task 4: fix pipeline
Files: `fix.py`, `tests/test_fix.py`.
- [ ] Tests on synthesised clips: covered caption -> output has 0 covered boxes, same size, decoded PTS equal within 1 ms; loudness only -> video packets byte-identical, output -14 ±1 LUFS; silent black -> audio and picture both shifted by the same amount (flash + beep fixture, offset within 1 frame); black with sound -> same duration, first frame not black; clean clip -> `output is None`, no file; landscape -> note, loudness still fixed; HDR -> video copied; rotated phone clip -> upright output; VFR clip -> decoded PTS equal within 1 ms, flash and beep still together; failure mid-encode leaves no file; `plan_paths`: existing, equal, alias by case or symlink, `-o` equal to the default comparison path, all refused; a target that appears during the render is not overwritten; a 0.2 s clip and a 2 fps slideshow are checked on every frame; retry success, retry failure, and one covered line lost out of three boxes (patched reader) give fixed / remains / could not confirm.
- [ ] Implement. One encode: opening -> reframe -> libx264 crf 18 yuv420p; aac 256k 48 kHz only if audio changes or is trimmed, else copy; video copied when only audio changes.
- [ ] Commit.

### Task 5: comparison, CLI, demo
Files: `compare.py`, `cli.py`, `assets/` (OFL font, sample.mp4), `tests/test_cli.py`.
- [ ] Tests: comparison is 1920x1080 and <= 8 s, works with no audio and with a 2 s clip, and three fixtures follow the Comparison rule: text + trim shows the same content on both phones (coloured time markers), opening only shows black against picture at 0 s, loudness only shows the LUFS numbers; `check` exits 1 on a bad clip and 0 on a clean one; `--json` stdout parses with progress on stderr; `PYTHONIOENCODING=cp1252` with a Vietnamese path does not crash; `demo` exits 0 and writes both files.
- [ ] Implement by the Comparison rule; red outline on covered boxes in "Before"; generic UI, no brand marks; left column lists what was fixed.
- [ ] Commit.

### Task 6: ship
Files: `README.md` (gif first, one command second), `skills/videolint/SKILL.md`, `LICENSE`, `THIRD_PARTY.md`, `.github/workflows/ci.yml` (3 OS, Python 3.12 and 3.14).
- [ ] Acceptance on six real videos from different channels, PASS only if: verified (both parts), same size, PTS equal (or shifted by the trim), A/V offset unchanged, and stills look right to the eye. One 60 s 1080x1920 clip: default `fix` including the comparison under 60 s.
- [ ] Build the wheel, resolve its one absolute path, then from an empty folder run `uvx --from <abs wheel> videolint demo`, then `uvx --offline --from <abs wheel> videolint fix <clip>`.
- [ ] Fresh-context tester, then review-impl.
- [ ] Push to GitHub, CI green, then run the public command `uvx --from git+https://github.com/Duy1312/videolint videolint demo`. README shows that command. The short form `uvx videolint` goes in only after a PyPI release, which needs Duy's PyPI token.
