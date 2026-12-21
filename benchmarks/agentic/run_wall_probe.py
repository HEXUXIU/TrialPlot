"""Measure a trusted local development command under a shared wall deadline."""
import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time


def run(command, wall_s):
    if not command or not math.isfinite(wall_s) or wall_s <= 0:
        raise ValueError("provide a command and a finite positive wall limit")
    started = time.monotonic()
    returncode = None
    launch_errno = None
    try:
        process = subprocess.Popen(
            command, start_new_session=True, stdin=subprocess.DEVNULL,
            stdout=sys.stderr, stderr=sys.stderr,
        )
    except OSError as exc:
        status = "launch_error"
        launch_errno = exc.errno
    else:
        try:
            remaining = max(0.0, wall_s - (time.monotonic() - started))
            returncode = process.wait(timeout=remaining)
            status = "ok" if returncode == 0 else "nonzero_exit"
            if time.monotonic() - started > wall_s:
                status = "timeout"
        except subprocess.TimeoutExpired:
            status = "timeout"
        finally:
            ended = time.monotonic()
            # Only signal if the group leader has not been reaped.
            if process.returncode is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                returncode = process.wait()
    if status == "launch_error":
        ended = time.monotonic()
    return {
        "protocol": "trialplot-development-wall-probe-v1",
        "status": status,
        "wall_s": ended - started,
        "wall_limit_s": wall_s,
        "returncode": returncode,
        "launch_errno": launch_errno,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wall-s", required=True, type=float)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    try:
        record = run(command, args.wall_s)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(record, allow_nan=False))
    return {"ok": 0, "timeout": 124, "launch_error": 125, "nonzero_exit": 1}[record["status"]]


if __name__ == "__main__":
    sys.exit(main())
