# videolint v0.2 Implementation Plan

> Execution method: native, one session.

**Goal:** stop calling a video clean when it holds text the recognition model cannot read, and let the user exclude
text that belongs to the picture.

**Out of scope:** new button zones (needs screenshots of the current apps), position per scene, batch mode, automatic
detection of scene text.

## Measured before this plan

- `check` says "nothing to fix", exit 0, for a hidden caption in Russian, Arabic, Hindi, Thai or Korean. The detector
  finds the line. The recogniser returns an empty string or a score under 0.6, and `read_frame` drops it. RapidOCR
  itself removes empty results, so they never reach videolint.
- 27 synthetic captions per script (3 lengths, 3 sizes, 3 backgrounds): the detector misses 0 to 5 of 27.
- What else the recogniser cannot read in real video, 36 clips (10 finished shorts, 26 pieces of footage, 6 to 20
  moments each): keyboard keys, windows, edges. Counted as text, they would shrink 2 of the 10 shorts from 91 % to 76 %.
- Shape rule that removes them: at least 1.5 times as wide as high, or at least 1.2 times with fewer than 3 other
  boxes under 1.5 on the same row (keys come in long rows). With it and the persistence rule that readable text already
  has, one such box in the 36 clips touches a zone and no scale changes. At 1.1 one piece of footage would change;
  1.4 without the row rule would change one short.
- What stays under the shape rule and touches a zone may be a word of one or two letters. It is too uncertain to move
  the picture for, so it becomes a note ("look at 1.0 s"), not a finding, and not silence. That note appears in 12 of
  the 36 clips (notes.py, the shipped rule): 3 of the 10 shorts, two of them full of keyboards, and 9 of the 26 pieces
  of footage. Accepted: one line per video, and the exit code does not change.
- Single words under the interface (y = 80 %), 56 words in 6 scripts at 2 sizes, run through the real rule, box by box:
  of 46 cases with 4 or more letters 45 are text and 1 gets the note (Hindi, 4 code points but 2 visible letters); of
  66 with 1 to 3 letters 49 are text, 14 get the note, 3 are missed by the detector. With a digit on the same row: 45
  and 1; 48, 14 and 4.
- The recogniser may also turn a whole line into one character with a good score (Hebrew line read as `'`, 0.65).
- On contrast-stretched dark openings (noise at 4 levels, 9 darkened night shots) there is no unread box at all;
  Russian, Arabic and Korean lines in grey 12 to 70 on black are all found.
- The detector's own scores cannot be used: `TextDetOutput.boxes` is sorted, `scores` is not.
- A second detector-only call per frame costs about 7 % (15.5 s to 16.6 s for 24 busy frames).
- ep58: the labels VINEGAR and MERCURY on jars cause most of the hidden text. Partly out of view they read as INEGAR,
  RCURY, ERCURY, URY. A cartoon's eyes read as 00.

## Task 1: unread text

**Files:** `src/videolint/text.py`, `src/videolint/fix.py`, `src/videolint/cli.py`, `tests/test_text.py`,
`tests/test_cli.py`, `tests/conftest.py`

**Types**
```python
# text.py
WIDE = 1.5  # width / height in pixels
NARROW = 1.2
KEYS = 3  # other boxes under WIDE on the same row
UNREAD = "(text it cannot read)"
class TextBox: t: float; text: str; rect: Rect; unsure: bool = False     # text == "" when unread
    @property
    def label(self) -> str                           # text or UNREAD
class Reading: boxes; unsure: list[TextBox]; times; seen
def find_text(t, frame, shortest) -> list[TextBox]   # unsure ones included; read_frame leaves them out
```
- `read_frame(t, frame, shortest=SHORTEST)`: the full call stays exactly as it is, so readable text gives the same
  boxes as v0.1. Then one detector-only call through the public API (`use_det=True, use_cls=False, use_rec=False`).
  Every detector box that is not one of the readable ones (same coordinates; both calls give identical boxes) and has
  the shape of a line is unread text. That includes a wide box read as a single character. The full call must pass
  `use_det=True, use_rec=True` explicitly, because RapidOCR keeps the last values.
- `opening.detect` gets unread boxes like everyone else, so a dim line it cannot read stops the cut.
- `read_text` applies the same height and persistence rules to unread boxes as to others. An unsure box in a neighbour
  frame counts as "still there", because a short word can be on the edge between the two. No scale in the 36 clips
  changes through that. `check_text` needs no new
  rule: a line may be found again as an unread box.
- `check` adds a note when an unsure box touches a zone. No persistence rule: it costs extra frames, and a note is cheap.
  Unsure boxes never count for the move or the opening. After a move the note is about the new file, since the move can
  bring a short word under the interface.
- Reports show `label`. In JSON `text` is `""`.

**Tests**
- `Words(flip=True)` in conftest draws the line upside down (`Image.FLIP_TOP_BOTTOM` around its own middle). Measured:
  "Then the ships" flipped is found by the detector and read as blanks.
- `test_text_it_cannot_read_is_still_text`: flipped line at 0.8 gives boxes with `text == ""` and middle 0.8 +- 0.02.
- `test_hidden_text_it_cannot_read_is_fixed`: `fix` gives status `fixed`; `check` exits 1 and prints `UNREAD`.
- `test_short_word_seen_once`: sure in one frame and unsure in the next is kept; somewhere else in the next is not.
  The frame and its neighbours are taken from the clip's own timeline.
- `test_short_word_it_cannot_read_gets_a_note`: exit 0, and the note names the time.
- Shape table on a stubbed engine: 1.25 alone or beside two others is text, 1.25 in a row of keys is unsure, 1.6 there is text, 1.1 is unsure, a 3.4 box read
  as one character is, a square one read as one character is not.
- `test_dim_text_it_cannot_read_is_not_cut`: grey 48 flipped line on 1 s of black, then picture: no black opening before
  the line. Noise on black is still cut.

## Task 2: `--ignore TEXT`

**Files:** `src/videolint/text.py`, `src/videolint/fix.py`, `src/videolint/cli.py`, tests

```python
# text.py
def ignorer(ignore: Sequence[str]) -> Callable[[TextBox], bool]
# fix.py
check(path, platforms, say=quiet, ignore=()) ; fix(..., say=quiet, ignore=())
Analysis.ignore: list[str]
```
- Repeatable option on `fix`, `check` and `demo`. A line is ignored only when the whole line equals the value. A caption
  that contains the label, or is a part of it, is still checked. `*` in the value stands for any characters, so that
  the user can cover a label that is partly out of view (`--ignore "*INEGAR"`). No guessing from position or from
  pieces: measured counter-examples exist for both (`Okay. Goodbye.` and `Okay. Goodbye, Bobble.` in ep44).
- Both sides: NFKC, casefold, NFKC, then keep letters, marks and digits (Unicode L, M, N) and, in the value, `*`.
- Unread text is ignored only when the value is its label in full, `(text it cannot read)`, as copied from the report,
  and then all of it. `*` never matches it. (Changed after review-impl: a cartoon's eyes in ep58 and a plain button
  counted as unread text, and there was no way out.)
- Ignored boxes count neither for "is it hidden" nor for the move, before and after the fix. In `check_text.again` they
  may still show that something is there, but never that something is still covered.
- A note says what was left out: `ignored as asked: 'VINEGAR'`, and `nothing matched --ignore 'X'` for each
  value without a match, so that a typing mistake is visible.
- A value without a letter or digit (`*`, `!!`) is a usage error (exit 2).

**Tests:** table (`VINEGAR` matches `vinegar`, `/Vinegar!`; not `vinegar and salt`, `INEGAR`, ``; `*INEGAR` matches
`VINEGAR`, `INEGAR`; `Okay. Goodbye, Bobble.` not `Okay. Goodbye.`; `CẦU` in NFC and NFD match, `CAU` does not; `00`
matches `00`, not `100`); hidden label + `--ignore` is clean with exit 0 and the note; ignored label and a hidden
caption: only the caption is reported and `fix` gives `fixed` while the label stays covered; no match gives the note;
usage error.

## Task 3: words for people

- README: options table, limits (scripts: which were tested and how; very short words; `--ignore`; Google's overlay for
  vertical ads has much larger margins than the zones here, which are for the normal feed). SKILL.md: `--ignore`, the
  empty `text`, never use `--ignore` for captions.
- `.github/ISSUE_TEMPLATE/`: `wrong-zone.yml` (app, version, phone, screenshot of the feed), `wrong-result.yml`
  (command, JSON output, a frame). `CONTRIBUTING.md`: setup, tests, how zones are changed (screenshot needed). Short.
- Version 0.2.0.

## Checks

1. Full test suite, ruff check, ruff format check.
2. Real scripts: clips in Russian, Arabic, Hebrew, Hindi, Thai, Korean with a hidden caption: `check` exits 1, `fix`
   says `fixed`. English unchanged.
3. The 10 finished shorts: same findings and same scale as 0.1.1.
4. ep58 with `--ignore "*INEGAR" --ignore "*URY" --ignore 00 --ignore "(text it cannot read)"`: only real text is left in the report.
5. Time of `check` against 0.1.1 on two shorts, run alone.
6. Wheel built and `demo` run from it in a clean environment. CI on the pull request.

## Release

Only after `review-impl` approves the final diff and CI is green: `gh label create zones`, merge, tag, GitHub release,
PyPI, then `uvx videolint@0.2.0 demo` from a clean cache.
