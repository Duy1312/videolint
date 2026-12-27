# Contributing

The most useful contribution is a screenshot: a full-screen one of a video in the normal TikTok, Reels or Shorts feed,
with the phone model, app version and date. Open a "The zones do not match my app" issue. The zones in
`src/videolint/zones.py` are approximate, and no app publishes the real ones.

For code:

```sh
uv sync
uv run pytest -n auto
uv run ruff check
uv run ruff format --check
```

- Tests make their own clips with ffmpeg (`tests/conftest.py`). Please do not add video files.
- A change to what counts as text needs numbers from real videos: what is found now that was missed, and what is
  reported now that is not a caption.
- `fix` may say `fixed` only for something it has checked in the new file.
