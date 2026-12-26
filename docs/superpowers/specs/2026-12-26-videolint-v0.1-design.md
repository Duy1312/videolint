# videolint v0.1 design

## Intent
One command takes a rendered vertical mp4 and returns a repaired mp4 plus a before/after clip in a phone mockup. Users: people and coding agents that render Shorts / Reels / TikTok videos. The before/after clip is the thing people share. At least eight report-only linters exist with 0-1 stars, so videolint must *fix*, not just report.

## Fixes
1. **Text under app UI** (9:16 only). Burned-in text that the TikTok / Reels / Shorts interface covers is moved clear of it.
2. **Loudness.** Integrated loudness outside -16..-12 LUFS, or true peak above -1 dBTP, is normalised to -14 LUFS / -1.5 dBTP.
3. **Black opening.** A black start of up to 2 s is trimmed when silent; when there is sound, the first visible frame is held over it so sync is kept.

Everything is re-checked on the output file, at different frames from the ones used to compute the fix. The report says what is still wrong; it never says fixed without that check.

## Approaches for fix 1
- **Reframe (chosen).** Find the largest scale, then the smallest shift, that puts every text box outside the UI zones; fill the edges with a blurred smear, most of it under the UI. The top and bottom 8 % are hidden by every app, so up to 8 % may be cropped there: slightly low captions are fixed by a shift with no shrinking.
- **Move only the text line.** Prototyped 2026-12-26 on two real videos: collides with other content, smears the old spot, splits caption cards. Rejected.
- **Change source (Remotion/CSS).** Best looking, but needs the project. The skill tells agents to prefer it when they have the source.

## Commands
- `videolint fix IN [-o OUT] [--for tiktok,reels,shorts] [--no-compare] [--force] [--json]`; default OUT `IN.fixed.mp4`, comparison `IN.before-after.mp4`.
- `videolint check IN [--for ...] [--json]`: same detection, writes nothing.
- `videolint demo [DIR]`: copies the bundled sample there and fixes it.
- Exit codes: 0 clean or all fixed, 1 problems remain, 2 could not run. JSON on stdout only, progress on stderr.

## States
- Nothing wrong: say so, write no file.
- Not 9:16 (±2 %): text check skipped with a note; other fixes still run.
- HDR (PQ/HLG) or alpha: picture fixes skipped with a note, loudness still fixed with the video stream copied.
- No audio / silent audio: loudness skipped with a note.
- No transform with scale >= 0.70 clears the UI: say so, leave the picture alone, exit 1.
- Unreadable input, output exists without `--force`, any two of input / output / comparison being the same file: one-line error, exit 2. Output is written to a temp file beside the target, then renamed, so a failed run leaves nothing half-written.
- Runs offline, needs no system ffmpeg, no API key.

## Quality bar
- 60 s 1080x1920 clip: `fix` under 60 s on a 16-thread laptop.
- 0 covered text boxes on independent frames for the real test videos; size, frame timestamps and audio sync unchanged (except a silent trim).
- Reference: ffmpeg-skill (one command, checks its own file, one picture that shows the result).

## Non-goals
Generic editing, captions, dead-air cutting, MCP server, GUI, Node package.

## Honesty
UI zones are approximations (reelsmith/safezone, MIT); no platform publishes exact organic-feed numbers. README and `--json` say so. No brand logos or names in the mockup.
