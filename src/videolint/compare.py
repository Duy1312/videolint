"""The before/after clip: both videos side by side, each on a phone with an app's buttons drawn over it."""

from __future__ import annotations

import tempfile
from functools import cache
from importlib.resources import as_file, files
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .media import ffmpeg
from .text import TextBox
from .zones import Rect

CANVAS = (1920, 1080)
PHONE = (522, 928)
LEFT, RIGHT, TOP = 520, 1180, 26  # corners of the two phone screens
LONGEST = 8.0
S = 2  # drawn at twice the size, then scaled down
PAPER, INK, SOFT = (222, 230, 235), (22, 22, 24), (74, 74, 72)
BAD, GOOD, OUTLINE = (190, 42, 32), (18, 110, 68), "0xFF3B30"
WHITE = (255, 255, 255, 255)


@cache
def font(size: int, weight: int = 400) -> ImageFont.FreeTypeFont:
    with as_file(files("videolint") / "assets" / "Figtree.ttf") as path:
        face = ImageFont.truetype(str(path), size * S)
    face.set_variation_by_axes([weight])
    return face


def app_ui() -> Image.Image:
    """A made-up short-video app. Not any real one, but its parts sit where the real ones sit."""
    w, h = PHONE[0] * S, PHONE[1] * S
    ui = Image.new("RGBA", (w, h))
    shade = Image.new("L", (1, h))
    for y in range(h):
        f = y / h
        shade.putpixel((0, y), int(max(0, (f - 0.66) / 0.34) * 115 + max(0, (0.1 - f) / 0.1) * 90))
    ui.paste((0, 0, 0, 255), (0, 0), shade.resize((w, h)))

    shadow = Image.new("RGBA", (w, h))
    _paint(ImageDraw.Draw(shadow), w, h, (0, 0, 0, 200))
    ui.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(2.5 * S)))
    draw = ImageDraw.Draw(ui)
    _paint(draw, w, h, WHITE)
    draw.rectangle((0, h * 0.925, w, h), fill=(8, 8, 10, 255))
    for i, name in enumerate(("Home", "Search", "+", "Inbox", "Me")):
        draw.text(
            (w * (0.1 + 0.2 * i), h * 0.962),
            name,
            font=font(26 if name == "+" else 13, 600),
            fill=WHITE if i in (0, 2) else (150, 150, 155, 255),
            anchor="mm",
        )
    return ui.resize(PHONE, Image.Resampling.LANCZOS)


def _paint(d: ImageDraw.ImageDraw, w: int, h: int, c: tuple) -> None:
    front = c == WHITE
    d.text(
        (w * 0.40, h * 0.045),
        "Following",
        font=font(15, 600),
        fill=(*c[:3], 170 if front else 120),
        anchor="mm",
    )
    d.text((w * 0.60, h * 0.045), "For You", font=font(16, 700), fill=c, anchor="mm")
    d.rectangle((w * 0.575, h * 0.062, w * 0.625, h * 0.0645), fill=c)
    x, r = w * 0.925, 20 * S
    y = h * 0.455
    d.ellipse((x - r, y - r, x + r, y + r), fill=(90, 110, 150, 255) if front else c, outline=c, width=2 * S)

    q, y = 12 * S, h * 0.54  # heart
    d.ellipse((x - q * 1.45, y - q, x + q * 0.05, y + q * 0.5), fill=c)
    d.ellipse((x - q * 0.05, y - q, x + q * 1.45, y + q * 0.5), fill=c)
    d.polygon([(x - q * 1.33, y + q * 0.12), (x + q * 1.33, y + q * 0.12), (x, y + q * 1.45)], fill=c)
    q, y = 15 * S, h * 0.62  # speech bubble
    d.ellipse((x - q * 1.1, y - q, x + q * 1.1, y + q * 0.8), fill=c)
    d.polygon([(x - q * 0.7, y + q * 0.4), (x - q * 0.9, y + q * 1.2), (x + q * 0.1, y + q * 0.7)], fill=c)
    q, y = 13 * S, h * 0.70  # bookmark
    d.polygon(
        [
            (x - q * 0.8, y - q),
            (x + q * 0.8, y - q),
            (x + q * 0.8, y + q),
            (x, y + q * 0.4),
            (x - q * 0.8, y + q),
        ],
        fill=c,
    )
    q, y = 15 * S, h * 0.78  # share
    arrow = [(1, -0.1), (0.05, -1), (0.05, -0.45), (-1, 0.8), (0.05, 0.3), (0.05, 0.8)]
    d.polygon([(x + q * dx, y + q * dy) for dx, dy in arrow], fill=c)
    for at, count in ((0.54, "48.2K"), (0.62, "1,204"), (0.70, "9,310"), (0.78, "2,117")):
        d.text((x, h * at + 30 * S), count, font=font(12, 600), fill=c, anchor="mm")
    y, r = h * 0.875, 17 * S
    d.ellipse((x - r, y - r, x + r, y + r), fill=(40, 40, 46, 255) if front else c, outline=c, width=5 * S)

    x = w * 0.035
    d.text((x, h * 0.775), "@yourchannel", font=font(17, 700), fill=c)
    for i, line in enumerate(
        ("Your caption goes here, over whatever", "the video shows in this corner  #tags", "... more")
    ):
        d.text((x, h * (0.803 + i * 0.0245)), line, font=font(15), fill=c)
    d.text((x, h * 0.883), "original sound - yourchannel", font=font(14), fill=c)


def backdrop(facts: list[tuple[str, str, str]]) -> Image.Image:
    """Everything around the two screens. The screens themselves are holes."""
    size = (CANVAS[0] * S, CANVAS[1] * S)
    image = Image.new("RGBA", size, (*PAPER, 255))
    d = ImageDraw.Draw(image)
    hole = Image.new("L", size, 255)
    cut = ImageDraw.Draw(hole)
    for x, name, colour in ((LEFT, "Before", BAD), (RIGHT, "After", GOOD)):
        body = [v * S for v in (x - 11, TOP - 11, x + PHONE[0] + 11, TOP + PHONE[1] + 11)]
        d.rounded_rectangle(body, 58 * S, fill=INK)
        screen = [v * S for v in (x, TOP, x + PHONE[0], TOP + PHONE[1])]
        cut.rounded_rectangle(screen, 48 * S, fill=0)
        d.text(((x + PHONE[0] / 2) * S, 1014 * S), name, font=font(38, 700), fill=colour, anchor="mm")
    d.text((64 * S, 58 * S), "videolint fix", font=font(44, 700), fill=INK)
    y = 168
    for title, before, after in facts:
        d.text((64 * S, y * S), title, font=font(24, 600), fill=INK)
        d.text((64 * S, (y + 38) * S), before, font=font(32, 600), fill=BAD)
        d.text((64 * S, (y + 80) * S), after, font=font(32, 600), fill=GOOD)
        y += 164
    image.putalpha(hole)
    return image.resize(CANVAS, Image.Resampling.LANCZOS)


def facts(findings: list) -> list[tuple[str, str, str]]:
    """Title, before, after. Only for what was checked in the finished file and holds."""
    out = []
    for f in findings:
        if f.status != "fixed":
            continue
        if f.kind == "text":
            hidden, read = f.before["frames_covered"], f.before["frames_read"]
            out.append(
                (
                    "Text under app buttons",
                    f"{hidden} of {read} frames",
                    f"0 of {f.after['frames_read']} checked",
                )
            )
        elif f.kind == "loudness":
            unit = (
                "lufs"
                if f.before["lufs"] != f.after["lufs"] and abs(f.before["lufs"]) != float("inf")
                else "peak"
            )
            name = "LUFS" if unit == "lufs" else "dB peak"
            out.append(("Loudness", f"{f.before[unit]:.1f} {name}", f"{f.after[unit]:.1f} {name}"))
        elif f.kind == "opening":
            out.append(("Black at the start", f"{f.before['seconds']:.1f} s", "none"))
    return out


def best_window(times: list[float], duration: float, first: float, length: float) -> float:
    """Start of the stretch of `length` seconds with the most of `times` in it."""
    last = max(first, duration - length)
    starts = [min(max(t, first), last) for t in times] or [first]
    return max(starts, key=lambda s: (sum(s <= t < s + length for t in times), -s))


def outlines(boxes: list[TextBox]) -> list[Rect]:
    """One rectangle around each block of hidden lines."""
    blocks: list[list[float]] = []
    for box in sorted(boxes, key=lambda b: b.rect[1]):
        x0, y0, x1, y1 = box.rect
        near = next((b for b in blocks if y0 - b[3] < 0.03), None)
        if near:
            near[:] = [min(near[0], x0), min(near[1], y0), max(near[2], x1), max(near[3], y1)]
        else:
            blocks.append([x0, y0, x1, y1])
    pad = 0.01
    return [
        (max(0.0, b[0] - pad), max(0.0, b[1] - pad / 2), min(1.0, b[2] + pad), min(1.0, b[3] + pad / 2))
        for b in blocks
    ]


def seek(seconds: float) -> list[str]:
    """Nothing at 0: even `-ss 0` jumps to the first picture and drops any sound before it."""
    return ["-ss", f"{seconds:.3f}"] if seconds > 0 else []


def make_comparison(before: Path, after: Path, out: Path, analysis, trim: float) -> None:
    """`trim`: seconds that were cut from the start of `after`."""
    info, text = analysis.info, analysis.finding("text")
    marks, begin, offset = [], 0.0, 0.0
    length = min(LONGEST, info.end - trim)
    if text and text.status == "fixed":
        times = analysis.reading.times
        begin = best_window(sorted({b.t for b in analysis.covered}), info.end, trim, length)
        offset = begin - trim
        for i, t in enumerate(times):
            start = (times[i - 1] + t) / 2 if i else 0.0
            end = (t + times[i + 1]) / 2 if i + 1 < len(times) else info.end
            start, end = max(0.0, start - begin), min(length, end - begin)
            if end <= start:
                continue
            for x0, y0, x1, y1 in outlines([b for b in analysis.covered if b.t == t]):
                x, y = round(LEFT + x0 * PHONE[0]), round(TOP + y0 * PHONE[1])
                w, h = round((x1 - x0) * PHONE[0]), round((y1 - y0) * PHONE[1])
                marks.append(
                    f"drawbox={x}:{y}:{w}:{h}:{OUTLINE}:5:enable='gte(t,{start:.3f})*lt(t,{end:.3f})'"
                )

    with tempfile.TemporaryDirectory(prefix="videolint-") as folder:
        ui, top = Path(folder) / "ui.png", Path(folder) / "top.png"
        both = Image.new("RGBA", CANVAS)
        screen = app_ui()
        both.paste(screen, (LEFT, TOP))
        both.paste(screen, (RIGHT, TOP))
        both.save(ui, compress_level=1)
        backdrop(facts(analysis.findings)).save(top, compress_level=1)
        zoom = min(PHONE[0] / info.width, PHONE[1] / info.height)
        width, height = (max(2, round(side * zoom / 2) * 2) for side in (info.width, info.height))
        # start_time=0: a picture that starts after the sound must not be pulled forward
        fit = (
            f"scale={width}:{height}:flags=lanczos,setsar=1,"
            f"pad={PHONE[0]}:{PHONE[1]}:-1:-1,fps=30:start_time=0"
        )
        graph = [
            f"color=black:s={CANVAS[0]}x{CANVAS[1]}:r=30:d={length:.3f}[base]",
            f"[0:V:0]{fit}[before]",
            f"[1:V:0]{fit}[after]",
            f"[base][before]overlay={LEFT}:{TOP}[one]",
            f"[one][after]overlay={RIGHT}:{TOP}[two]",
            "[two][2:v]overlay[three]",
            f"[three]{','.join(marks) or 'null'}[four]",
            "[four][3:v]overlay,format=yuv420p[done]",
        ]
        ffmpeg(
            [
                *seek(begin),
                *("-t", f"{length:.3f}", "-i", before),
                *seek(offset),
                *("-t", f"{length:.3f}", "-i", after),
                *("-i", ui, "-i", top, "-filter_complex", ";".join(graph)),
                *("-map", "[done]", "-map", "1:a:0?", "-t", f"{length:.3f}"),
                *("-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-c:a", "aac", "-b:a", "192k"),
                *("-movflags", "+faststart", out),
            ]
        )
