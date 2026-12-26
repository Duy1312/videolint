from __future__ import annotations

import argparse
import json
import shutil
import sys
from importlib.resources import as_file, files
from pathlib import Path

from . import __version__
from .fix import Analysis, Finding, Result, check, finite, fix
from .media import VideolintError
from .zones import PLATFORMS

LABELS = {"found": "problem", "fixed": "fixed", "remains": "not fixed", "unconfirmed": "not sure"}


def platforms(value: str) -> list[str]:
    names = list(dict.fromkeys(n.strip().lower() for n in value.split(",") if n.strip()))
    unknown = [n for n in names if n not in PLATFORMS]
    if unknown or not names:
        raise argparse.ArgumentTypeError(f"choose from {', '.join(PLATFORMS)}")
    return names


def parser() -> argparse.ArgumentParser:
    main = argparse.ArgumentParser(
        prog="videolint",
        description="Finds what TikTok, Reels and Shorts will spoil in a vertical video, and fixes the mp4.",
        epilog="Exit code: 0 clean or all fixed, 1 problems remain, 2 could not run.",
    )
    main.add_argument("--version", action="version", version=f"videolint {__version__}")
    commands = main.add_subparsers(dest="command", required=True, metavar="{fix,check,demo}")

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--for",
        dest="platforms",
        type=platforms,
        default=list(PLATFORMS),
        metavar="APPS",
        help="comma-separated: tiktok,reels,shorts (default: all)",
    )
    shared.add_argument("--json", action="store_true", help="print the result as JSON")
    writes = argparse.ArgumentParser(add_help=False)
    writes.add_argument("--no-compare", action="store_true", help="do not make the before/after clip")
    writes.add_argument("--force", action="store_true", help="replace output files that exist")

    one = commands.add_parser(
        "fix", parents=[shared, writes], help="write a fixed copy and a before/after clip"
    )
    one.add_argument("input", type=Path)
    one.add_argument("-o", "--output", type=Path, help="default: NAME.fixed.mp4 next to the input")
    one = commands.add_parser("check", parents=[shared], help="only report, write nothing")
    one.add_argument("input", type=Path)
    one = commands.add_parser("demo", parents=[shared, writes], help="try it on a sample clip")
    one.add_argument("folder", type=Path, nargs="?", default=Path("."))
    return main


def comparison_for(out: Path) -> Path:
    name = out.stem.removesuffix(".fixed")
    return out.with_name(f"{name}.before-after.mp4")


def describe(finding: Finding) -> str:
    lines = [f"  {LABELS[finding.status]:<10}{finding.problem}"]
    if finding.result:
        lines.append(f"{'':12}{finding.result}")
    if finding.kind == "text" and finding.status != "fixed":
        seen = {}
        for box in finding.before["covered"]:
            seen.setdefault(box["text"], box["t"])
        lines += [f"{'':12}{t:6.1f}s  {text}" for text, t in list(seen.items())[:5]]
        if len(seen) > 5:
            lines.append(f"{'':12}        and {len(seen) - 5} more")
    return "\n".join(lines)


def report(findings: list[Finding], notes: list[str]) -> None:
    for finding in findings:
        print(describe(finding))
    for note in notes:
        print(f"  {'note':<10}{note}")


def run(args: argparse.Namespace) -> int:
    def say(message: str) -> None:
        print(f"{message}...", file=sys.stderr, flush=True)

    if args.command == "demo":
        source = args.folder / "videolint-demo.mp4"
        if not args.folder.is_dir():
            raise VideolintError(f"no such folder: {args.folder}")
        if source.exists() and not args.force:
            raise VideolintError(f"{source} exists; add --force to replace it")
        with as_file(files("videolint") / "assets" / "sample.mp4") as sample:
            shutil.copyfile(sample, source)
    else:
        source = args.input
        if not source.is_file():
            raise VideolintError(f"no such file: {source}")

    if args.command == "check":
        a: Analysis = check(source, args.platforms, say)
        if args.json:
            body = {"ok": not a.findings, "input": str(source), "platforms": a.platforms}
            body |= {"findings": [vars(f) for f in a.findings], "notes": a.notes}
            print(json.dumps(finite(body), ensure_ascii=False, indent=2))
        else:
            report(a.findings, a.notes)
            print("run `videolint fix` to repair it" if a.findings else "nothing to fix")
        return 1 if a.findings else 0

    out = getattr(args, "output", None) or source.with_name(f"{source.stem}.fixed.mp4")
    comparison = None if args.no_compare else comparison_for(out)
    result: Result = fix(source, out, comparison, args.platforms, args.force, say)
    if args.json:
        print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2))
    else:
        report(result.findings, result.notes)
        if not result.findings:
            print("nothing to fix, no file written")
        for path in (result.output, result.comparison):
            if path:
                print(f"wrote {path}")
    return 0 if result.ok else 1


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(
                errors="replace"
            )  # a console that cannot show a character must not stop the run
    args = parser().parse_args(argv)
    try:
        return run(args)
    except (VideolintError, OSError) as error:
        if args.json:
            print(json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False))
        print(f"videolint: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
