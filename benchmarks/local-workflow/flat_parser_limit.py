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


def edge_controls(path, arms, env):
    """Compare real CLI reports and errors, not just retained row counts."""
    rows = "x,group,answer\n" + "".join(
        f"{i},g{(i // 2) % 8},a{i % 2}\n" for i in range(64)
    )
    results = {}
    for case, tail, expected in (
        ("signed_zero_repeat", "-0.0,g0,a0\n", None),
        ("signed_zero_answer_conflict", "-0.0,g1,a1\n", b"conflicting labels"),
        ("signed_zero_group_conflict", "-0.0,g2,a0\n", b"different groups"),
    ):
        path.write_text(rows + tail, encoding="ascii")
        args = [sys.executable, "-m", "agentic_automl", "check-csv",
                "--csv", str(path), "--target", "answer", "--group-column", "group"]
        observed = []
        for arm, cwd in arms:
            p = subprocess.run(args, cwd=cwd, env=env, capture_output=True, timeout=30)
            if expected is None:
                if p.returncode or p.stderr or not p.stdout:
                    raise ValueError(f"{case}: {arm} did not complete")
                report = json.loads(p.stdout)
                if (report["rows"], report["duplicates_removed"]) != (65, 1):
                    raise ValueError(f"{case}: signed zero was not deduplicated")
            elif p.returncode == 0 or p.stdout or expected not in p.stderr:
                raise ValueError(f"{case}: {arm} did not reject the conflict")
            observed.append((p.returncode, p.stdout, p.stderr))
        if any(o != observed[0] for o in observed):
            raise ValueError(f"{case}: CLI output changed")
        code, stdout, stderr = observed[0]
        results[case] = dict(exit_code=code, stdout_sha256=hashlib.sha256(stdout).hexdigest(),
                             stderr_sha256=hashlib.sha256(stderr).hexdigest())
    return results


def run(baseline, candidate, caps, repeats, *, bytes_candidate=None, combined=None):
    if sys.platform != "linux":
        raise ValueError("this probe uses Linux prlimit")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    if (bytes_candidate is None) != (combined is None):
        raise ValueError("supply both additional arms")
    arms = [("baseline", baseline), ("flat", candidate)]
    if combined is not None:
        arms += [("bytes", bytes_candidate), ("combined", combined)]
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
                if len(arms) == 2:
                    order_arms = arms if (turn + j) % 2 == 0 else arms[::-1]
                else:
                    first = (turn + j) % 4
                    order_arms = arms[first:] + arms[:first]
                for arm, cwd in order_arms:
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
        result = {"fixture_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "control_stdout_sha256": hashlib.sha256(control.stdout).hexdigest(),
                "address_space_caps_mib": caps, "trials": reports}
        if combined is not None:
            result["edge_controls"] = edge_controls(Path(td) / "signed-zero.csv", arms, env)
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--caps", nargs="+", required=True, type=int)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--bytes-candidate", type=Path)
    p.add_argument("--combined", type=Path)
    a = p.parse_args()
    if a.repeats < 1 or any(cap < 1 for cap in a.caps):
        p.error("expected positive limits and repeat count")
    if bool(a.bytes_candidate) != bool(a.combined):
        p.error("--bytes-candidate and --combined must be supplied together")
    print(json.dumps(run(a.baseline.resolve(), a.candidate.resolve(), a.caps, a.repeats,
                         bytes_candidate=a.bytes_candidate and a.bytes_candidate.resolve(),
                         combined=a.combined and a.combined.resolve()), indent=2))
