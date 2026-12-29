"""wince FILE... : exit 0 clean, 1 faults found, 2 could not be judged."""

import argparse
import json
import os
import sys
from dataclasses import asdict

from . import __version__
from .ear import hear


def clock(seconds):
    tenths = round(seconds * 10)
    return f"{tenths // 600}:{tenths % 600 / 10:04.1f}"


def span(f):
    start, end = clock(f.start), clock(f.end)
    return start if start == end else f"{start}-{end}"


def line(f):
    return f"{span(f)}  {f.message}  {f.confidence:.0%}"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["mcp"]:
        from .mcp import serve

        return serve()
    p = argparse.ArgumentParser(
        prog="wince",
        description="Say what sounds wrong in audio or video files, and when.",
        epilog="'wince mcp' starts the MCP server. Exit code: 0 clean, 1 faults found, 2 unreadable or silent.",
    )
    p.add_argument("files", nargs="+", metavar="FILE")
    p.add_argument("--json", action="store_true", help="print a JSON array, one object per file")
    p.add_argument("--version", action="version", version=f"wince {__version__}")
    a = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="backslashreplace")  # a file name can hold anything

    out, code = [], 0
    for path in a.files:
        try:
            duration, faults = hear(path)
        except Exception as e:  # a traceback would exit 1, which means "faults found"
            print(f"wince: {path}: {e or type(e).__name__}", file=sys.stderr)
            out.append({"file": path, "error": str(e) or type(e).__name__})
            code = 2
            continue
        out.append({"file": path, "duration": duration, "faults": [asdict(f) for f in faults]})
        code = max(code, 1 if faults else 0)
        if not a.json:
            lines = [line(f) for f in faults] or ["nothing wrong heard"]
            if len(a.files) > 1:
                lines = [path] + ["  " + text for text in lines]
            print("\n".join(lines), flush=True)
    if a.json:
        print(json.dumps(out, indent=2))
    return code


def run():
    try:
        code = main()
        sys.stdout.flush()
    except BrokenPipeError:  # wince ... | head
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        code = 2
    sys.exit(code)


if __name__ == "__main__":
    run()
