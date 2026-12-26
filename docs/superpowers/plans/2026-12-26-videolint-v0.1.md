# videolint v0.1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans. Execution method: native, one session.

**Goal:** `uvx videolint fix clip.mp4` repairs a vertical video and shows the repair.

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
# text.py
@dataclass(frozen=True) class TextBox: t:float; text:str; rect:Rect
def read_text(frames) -> list[TextBox]
def overlay_text(boxes) -> list[TextBox]                  # drops tiny and one-off text
# reframe.py
@dataclass(frozen=True) class Transform: scale:float; x:float; y:float
def solve(rects: list[Rect], zones: list[Rect]) -> Transform | None
def filtergraph(t: Transform, w:int, h:int, src:str, out:str) -> str
# audio.py
@dataclass(frozen=True) class Loudness: lufs:float; peak:float; lra:float; thresh:float; offset:float
def measure(path) -> Loudness | None                      # None = no or silent audio
# opening.py
@dataclass(frozen=True) class BlackOpening: seconds:float; silent:bool
def detect(path, probe) -> BlackOpening | None
# fix.py
@dataclass class Finding: kind:str; message:str; fixed:bool|None; data:dict   # kind: text|loudness|opening|note
@dataclass class Result: input:str; output:str|None; comparison:str|None; findings:list[Finding]; verified:dict|None
def check(path, platforms) -> Analysis ; def fix(path, out, platforms, comparison) -> Result
# compare.py
def make_comparison(before, after, out, analysis, lines: list[str]) -> None
```

### Task 1: media, zones, text
Files: `pyproject.toml`, `media.py`, `zones.py`, `text.py`, `tests/conftest.py` (clip factory: PIL text PNG over ffmpeg lavfi), `tests/test_media.py`, `tests/test_text.py`.
- [ ] Tests: `probe` of a 1920x1080 clip tagged rotate 90 gives 1080x1920; HDR tags give `hdr=True`; a text file raises VideolintError; a path `thử nghiệm clip.mp4` works; `covered_fraction` of a box under two overlapping zones is <= 1; a caption at y 0.80 is read with its box within 0.02.
- [ ] Implement. Sampling: min(48, 2 per second) times, evenly spaced. OCR on 540 px frames, `Det.limit_side_len=640, limit_type=max`, no cls, score >= 0.6, >= 2 characters. Boxes under 1.2 % of frame height dropped.
- [ ] Commit.

### Task 2: solver and one-off text
Files: `reframe.py`, `text.py`, `tests/test_reframe.py`.
- [ ] Tests: caption at y 0.76-0.80 only -> scale 1.0, y < 0, |y| <= 0.08; captions at 0.80 plus title at 0.10 -> scale in 0.75..0.9 and every transformed rect clears the zones; text spanning the full frame height and width -> None; a sign seen in one sample is dropped by `overlay_text`, a caption line whose words change every sample is kept.
- [ ] Implement. `overlay_text`: keep a box when another sample has a box with vertical centre within 0.025 and horizontal overlap. `solve`: scales 1.00 down to 0.70 step 0.01; x in 0..1-s; y in -0.08..1-s+0.08; margin 0.008; first scale with any feasible offset, smallest offset distance wins.
- [ ] Commit.

### Task 3: loudness and black opening
Files: `audio.py`, `opening.py`, tests for each.
- [ ] Tests: quiet tone measured within 1 LU; silent track -> None; 0.8 s black then picture -> about 0.8 s and `silent` by the audio there; white text on black -> None; 3 s black -> None (deliberate).
- [ ] Implement with `loudnorm=print_format=json` first pass; `blackdetect=d=0.03:pix_th=0.10:pic_th=0.998` on the first 2.5 s; opening audio peak under -50 dBFS counts as silent.
- [ ] Commit.

### Task 4: fix pipeline
Files: `fix.py`, `tests/test_fix.py`.
- [ ] Tests on synthesised clips: covered caption -> output has 0 covered boxes, same size, same frame count, same duration ±1 frame; loudness only -> video packets byte-identical, output -14 ±1 LUFS; silent black -> shorter, first frame not black; black with sound -> same duration, first frame not black; clean clip -> `output is None`, no file; landscape -> note, loudness still fixed; HDR -> video copied; rotated phone clip -> upright output; VFR clip -> same frame count; failure mid-encode leaves no file; existing output refused; output = input refused.
- [ ] Implement. One encode: opening -> reframe -> `libx264 -crf 18 -preset fast yuv420p`, `-fps_mode passthrough`; `aac 192k 48 kHz` only if audio changes, else copy. Verify at times shifted by half a step; if text is still covered, add those boxes, solve and render once more.
- [ ] Commit.

### Task 5: comparison, CLI, demo
Files: `compare.py`, `cli.py`, `assets/` (OFL font, sample.mp4), `tests/test_cli.py`.
- [ ] Tests: comparison is 1920x1080 and <= 8 s; `check` exits 1 on a bad clip and 0 on a clean one; `--json` stdout parses with progress on stderr; `PYTHONIOENCODING=cp1252` with a Vietnamese path does not crash; `demo` exits 0 and writes both files.
- [ ] Implement. Comparison window: the 8 s with most covered samples; red outline on covered boxes in "Before"; generic UI, no brand marks; left column lists what was fixed.
- [ ] Commit.

### Task 6: ship
Files: `README.md` (gif first, one command second), `skills/videolint/SKILL.md`, `LICENSE`, `THIRD_PARTY.md`, `.github/workflows/ci.yml` (3 OS, Python 3.12 and 3.14).
- [ ] Run on six real videos from different channels; record time and result; look at the frames. Installed wheel works through `uvx --from dist/*.whl videolint demo` in an empty folder.
- [ ] Fresh-context tester, then review-impl, then push to GitHub and see CI pass.
