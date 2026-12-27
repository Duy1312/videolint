from __future__ import annotations

import argparse
import json
import shutil
import sys
from importlib.resources import as_file, files
from pathlib import Path

from . import __version__
from .fix import Analysis, Finding, Result, check, finite, fix, plan_paths, publish, temporary_beside
from .media import VideolintError
from .text import UNREAD
from .zones import PLATFORMS

LABELS = {"found": "problem", "fixed": "fixed", "remains": "not fixed", "unconfirmed": "not sure"}


def platforms(value: str) -> list[str]:
    names = list(dict.fromkeys(n.strip().lower() for n in value.split(",") if n.strip()))
    unknown = [n for n in names if n not in PLATFORMS]
    if unknown or not names:
        raise argparse.ArgumentTypeError(f"choose from {', '.join(PLATFORMS)}")
    return names


def ignorable(value: str) -> str:
    if not any(c.isalnum() for c in value):
        raise argparse.ArgumentTypeError("give the text of the line, with at least one letter or digit")
    return value


class Parser(argparse.ArgumentParser):
    def error(self, message: str):
        raise VideolintError(f"{message} (see `{self.prog} --help`)")


def parser() -> argparse.ArgumentParser:
    main = Parser(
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
    shared.add_argument(
        "--ignore",
        type=ignorable,
        action="append",
        default=[],
        metavar="TEXT",
        help="leave out lines that read exactly TEXT, such as a label in the picture; * stands for anything "
        "(may be given more than once)",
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


def print_json(body: dict) -> None:
    """ASCII only, so that file names survive any console encoding."""
    print(json.dumps(finite(body), indent=2))


def describe(finding: Finding) -> str:
    lines = [f"  {LABELS[finding.status]:<10}{finding.problem}"]
    if finding.result:
        lines.append(f"{'':12}{finding.result}")
    if finding.kind == "text" and finding.status != "fixed":
        seen = {}
        for box in finding.before["covered"]:
            seen.setdefault(box["text"] or UNREAD, box["t"])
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

    source = args.folder / "videolint-demo.mp4" if args.command == "demo" else args.input
    if args.command == "check":
        a: Analysis = check(source, args.platforms, say, args.ignore)
        if args.json:
            body = {"ok": not a.findings, "input": str(source), "platforms": a.platforms}
            body |= {"findings": [vars(f) for f in a.findings], "notes": a.notes, "text_check": a.about_text}
            print_json(body)
        else:
            report(a.findings, a.notes)
            print("run `videolint fix` to repair it" if a.findings else "nothing to fix")
        return 1 if a.findings else 0

    out = getattr(args, "output", None) or source.parent / f"{source.stem}.fixed.mp4"
    comparison = None if args.no_compare else out.parent / f"{source.stem}.before-after.mp4"
    if args.command == "demo":
        plan_paths(source, out, comparison, args.force)
        if source.exists() and not args.force:
            raise VideolintError(f"{source} exists; add --force to replace it")
        temporary = temporary_beside(source)
        try:
            with as_file(files("videolint") / "assets" / "sample.mp4") as sample:
                shutil.copyfile(sample, temporary)
            publish(temporary, source, args.force)
        finally:
            temporary.unlink(missing_ok=True)
    result: Result = fix(source, out, comparison, args.platforms, args.force, say, args.ignore)
    if args.json:
        print_json(result.as_dict())
    else:
        report(result.findings, result.notes)
        if not result.findings:
            print("nothing to fix, no file written")
        for path in (result.output, result.comparison):
            if path:
                print(f"wrote {path}")
        if result.comparison_error:
            print(f"no before/after clip: {result.comparison_error}")
    return 0 if result.ok else 1


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            # a console that cannot show a character must not stop the run
            stream.reconfigure(errors="replace")
    argv = sys.argv[1:] if argv is None else argv
    try:
        return run(parser().parse_args(argv))
    except (VideolintError, OSError) as error:
        if "--json" in argv:
            print_json({"ok": False, "error": str(error)})
        print(f"videolint: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
