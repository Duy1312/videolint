# videolint

Your vertical video looks fine in the editor. Then TikTok, Reels and Shorts put their buttons on top of your
captions. videolint takes the finished mp4, moves the picture so the text is clear of the interface, and shows you
the before and after.

![Before: the title and the captions sit under the app interface. After: both are clear of it.](https://raw.githubusercontent.com/Duy1312/videolint/main/docs/demo.gif)

```sh
uvx --from git+https://github.com/Duy1312/videolint videolint fix video.mp4
```

That writes `video.fixed.mp4` and `video.before-after.mp4` (the clip above). Your file is not touched.
No video at hand? Put `demo` in place of `fix video.mp4`.

You need [uv](https://docs.astral.sh/uv/). ffmpeg and the text recognition model come with the install (about 450 MB on
disk). After that it runs offline: no account, no upload, no GPU.

## What it fixes

| Problem | Fix |
|---|---|
| Burned-in text under the app's buttons, caption or tabs | Moves the picture, and shrinks it only when moving is not enough. The edges are filled with a blurred stretch of the same picture. |
| Too quiet, too loud, or peaks that distort | Brings it to -14 LUFS with peaks under -1 dBTP |
| Up to 2 seconds of black at the start | Cuts it. If there is sound over the black, the first picture covers it and the sound stays. |

If nothing is wrong, it writes nothing.

After the fix it opens the new file and looks again: at frames it had not seen before, and at every place where text was
hidden. It measures the sound again too. It says `fixed` only when that second look agrees. Otherwise you get `not fixed` or `not sure`, and exit code 1.

## Use it from Claude Code or Codex

```sh
npx skills add Duy1312/videolint
```

Then ask your agent to check the video before you post it. If the agent also has the source of the video (Remotion,
HyperFrames, an ffmpeg script), the skill tells it to move the text there, which is better than moving the picture.

## Commands

```
videolint fix VIDEO      write the fixed copy and the before/after clip
videolint check VIDEO    only report
videolint demo [FOLDER]  try it on a sample clip

--for tiktok,reels       only these apps (default: tiktok,reels,shorts)
-o FILE                  where to write the fixed copy
--no-compare             skip the before/after clip
--force                  replace files that exist
--json                   machine-readable result on stdout
```

Exit code: 0 clean or all fixed, 1 problems remain, 2 could not run. That makes `videolint check` usable in CI.

On a 16-thread laptop, a 60-second 1080x1920 clip takes 45 to 55 seconds, with the before/after clip. About a third of
that is the second look at the finished file.

## Limits

- The whole picture moves, not the text alone. Text high up and low down at the same time means a smaller picture: 77 %
  of the original size in the clip above's full episode, never under 70 %.
- One position is used for the whole video, so the worst moment decides it.
- No app publishes the exact size of its interface. The zones are the approximate numbers from
  [safezone](https://github.com/reelsmith/safezone), and apps change.
- It looks at up to 60 moments of the video. In a one-minute video, a caption that shows for less than a second can be
  missed.
- Tested on English and Vietnamese text. It finds where the text is even when it gets accents wrong. Other scripts are
  untested.
- Picture fixes need a 9:16 video with an even width and height, and are skipped for HDR. Sound is fixed in any video whose picture fits
  into an mp4 or mov as it is.
- Only the first sound track is kept.

## Related

If you only want a report, [video-lint](https://github.com/tz1335/video-lint) checks more things. videolint is for getting
a repaired file.

## Development

```sh
uv sync
uv run pytest -n auto
uv run ruff check
```

MIT. Third-party material is listed in [THIRD_PARTY.md](THIRD_PARTY.md).
