"""Paired fresh-process probe of a flat numeric CSV parser; Linux only."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter_ns

FIXTURES = {"narrow": (49999, 8), "wide": (16000, 64)}
ROUNDS = 10
CHILD = """
import hashlib,json,resource,sys,time
from pathlib import Path
from agentic_automl.core import _read_csv,check_csv
path=Path(sys.argv[1])
start=time.perf_counter_ns()
x,y,cols,_=_read_csv(path,'answer')
parse=time.perf_counter_ns()-start
peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
h=hashlib.sha256(x.tobytes('C')+y.tobytes('C')+json.dumps(cols).encode()).hexdigest()
del x,y
start=time.perf_counter_ns()
report=check_csv(path,'answer')
elapsed=time.perf_counter_ns()-start
print(json.dumps(dict(parse_ns=parse,parse_peak_rss_kib=peak,full_check_ns=elapsed,
                      parse_sha256=h,report_sha256=hashlib.sha256(
                          json.dumps(report,sort_keys=True).encode()).hexdigest())))
"""


def run(baseline, candidate):
    if sys.platform != "linux":
        raise ValueError("this peak RSS probe uses Linux KiB units")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    rows, hashes = [], {}
    with tempfile.TemporaryDirectory() as td:
        for index, (case, (count, width)) in enumerate(FIXTURES.items()):
            path = Path(td) / f"{case}.csv"
            with path.open("w", encoding="ascii", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["index", *(f"m{j}" for j in range(width-1)), "answer"])
                for i in range(count):
                    # Exercise decimals, subnormals, signed zero and unique predictors.
                    values = [("-0.0", "5e-324", str((i * (j+7) + j) % 1009)+".125")[(i+j)%3]
                              for j in range(width-1)]
                    writer.writerow([i, *values, i % 4])
            hashes[case] = {"input_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for trial in range(ROUNDS):
                pair = [("baseline", baseline), ("flat", candidate)]
                if (index + trial) % 2:
                    pair.reverse()
                for name, cwd in pair:
                    start = perf_counter_ns()
                    p = subprocess.run([sys.executable, "-c", CHILD, str(path)],
                                       cwd=cwd, env=env, capture_output=True, check=True, timeout=50)
                    wall = perf_counter_ns() - start
                    if p.stderr:
                        raise ValueError(p.stderr.decode())
                    sample = json.loads(p.stdout)
                    for key in ("parse_sha256", "report_sha256"):
                        value = sample.pop(key)
                        if hashes[case].setdefault(key, value) != value:
                            raise ValueError(f"{case}: output changed ({key})")
                    rows.append(dict(case=case, round=trial, arm=name, wall_two_checks_ns=wall, **sample))
    return {"python": platform.python_version(), "fixtures": hashes, "observations": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    a = p.parse_args()
    print(json.dumps(run(a.baseline.resolve(), a.candidate.resolve()), indent=2))
