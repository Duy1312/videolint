---
name: videolint
description: Check and repair a rendered vertical video before it is posted to TikTok, Instagram Reels or YouTube Shorts. Use after rendering a 9:16 video, or when the user says captions or titles are hidden behind app buttons, the sound is too quiet or too loud, or the video starts black.
---

# videolint

Run it on the final mp4, after every render that will be posted. It needs `uv`; the first run downloads about 450 MB.

```sh
uvx videolint check video.mp4 --json
```

Exit code: 0 nothing to fix, 1 problems found, 2 could not run (the reason is in `error`). Progress goes to stderr.

## Fix the source first

If you have what the video was made from (Remotion, HyperFrames, an ffmpeg script, an editor project), fix the problem
there and render again. The picture keeps its full size that way.

- Each hidden line is in `findings[].before.covered` with its time `t`, its `text`, and `rect` = left, top, right, bottom
  as fractions of the frame.
- An empty `text` means a line in a script that the model cannot read. Its place is still right.
- `notes` may name moments where something could be a very short word. Look at those frames yourself.
- Keep text between 9 % and 73 % of the height, and left of 84 % of the width.
- Loudness target: -14 LUFS, true peak under -1 dBTP.

## Only the mp4

```sh
uvx videolint fix video.mp4 --json
```

- It writes `video.fixed.mp4` and `video.before-after.mp4` and never changes the input. It refuses to replace existing
  files; add `--force` only for files it made itself.
- Add `--for tiktok` (or `reels`, `shorts`, comma-separated) if the user posts to only some of them. Fewer apps means the
  picture has to shrink less.
- If a reported line belongs to the picture (a label on a jar, a shop sign) and not to the captions, look at the frame to
  be sure, then run it again with `--ignore "THE LINE"`. For a shape that was taken for unreadable text the line is
  `(text it cannot read)`; that leaves out all of them. Never use `--ignore` to make a caption pass.
- Read `findings[].status`. `fixed` was checked in the new file. `remains` and `unconfirmed` were not fixed: say so, and
  say which text.
- `findings[].after.scale` is the new picture size. Tell the user when it is under 0.85, since they will notice.
- Look at the before/after clip, or a few frames of it, and show it to the user before you call it done.
