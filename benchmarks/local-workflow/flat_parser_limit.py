"""Compare actual CLI behavior under a per-process Linux address-space limit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from flat_parser_cli import make_wide

MIB = 1024 * 1024


def run(baseline, candidate, caps, repeats):
    if sys.platform != "linux":
        raise ValueError("this probe uses Linux prlimit")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    reports = []
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "wide.csv"
        make_wide(path)
        args = [sys.executable, "-m", "agentic_automl", "check-csv",
                "--csv", str(path), "--target", "answer"]
        control = subprocess.run(args, cwd=baseline, env=env,
                                 capture_output=True, timeout=30, check=True)
        for turn in range(repeats):
            order = caps if turn % 2 == 0 else caps[::-1]
            for j, cap in enumerate(order):
                pair = [("baseline", baseline), ("flat", candidate)]
                if (turn + j) % 2:
                    pair.reverse()
                for arm, cwd in pair:
                    try:
                        p = subprocess.run(["prlimit", f"--as={cap*MIB}:{cap*MIB}", "--", *args],
                                           cwd=cwd, env=env, capture_output=True, timeout=12)
                    except subprocess.TimeoutExpired as exc:
                        if exc.stdout:
                            raise ValueError("timed-out run produced a partial report") from exc
                        reports.append(dict(round=turn, cap_mib=cap, arm=arm, result="timeout",
                                            exit_code=None))
                        continue
                    if p.returncode == 0:
                        if p.stderr or p.stdout != control.stdout:
                            raise ValueError("capped success did not produce the original report")
                        cause = "completed"
                    else:
                        if p.stdout:
                            raise ValueError("failure produced a partial report")
                        if b"MemoryError" not in p.stderr and b"Unable to allocate" not in p.stderr:
                            cause = "other_failure"
                        elif b"in canonical_rows" in p.stderr:
                            cause = "allocation_during_grouping"
                        elif b"in _read_csv" in p.stderr:
                            cause = "allocation_during_parse"
                        else:
                            cause = "allocation_elsewhere"
                    reports.append(dict(round=turn, cap_mib=cap, arm=arm, result=cause,
                                        exit_code=p.returncode))
        return {"fixture_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "control_stdout_sha256": hashlib.sha256(control.stdout).hexdigest(),
                "address_space_caps_mib": caps, "trials": reports}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--caps", nargs="+", required=True, type=int)
    p.add_argument("--repeats", type=int, default=1)
    a = p.parse_args()
    if a.repeats < 1 or any(cap < 1 for cap in a.caps):
        p.error("expected positive limits and repeat count")
    print(json.dumps(run(a.baseline.resolve(), a.candidate.resolve(), a.caps, a.repeats), indent=2))
