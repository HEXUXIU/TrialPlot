"""Bounded-read allocation trade-off on local sparse numeric byte files."""
import json
from pathlib import Path
import tempfile
import tracemalloc
from agentic_automl.bounded_io import read_bounded


def run():
    limit=128*1024*1024
    rows=[]
    with tempfile.TemporaryDirectory() as t:
        p=Path(t)/"bytes"
        for size in (0,5361,234007,24_000_000,limit,limit+1):
            with p.open("wb") as f:
                f.truncate(size)
            row={"size":size}
            for name in ("old","new"):
                with p.open("rb") as f:
                    tracemalloc.start()
                    try:
                        if name=="old":
                            raw=f.read(limit+1)
                            if len(raw)>limit:
                                raise ValueError("too big")
                        else:
                            raw=read_bounded(f,limit,"too big")
                    except ValueError:
                        status="refused"
                    else:
                        status="accepted"
                        if len(raw)!=size:
                            raise AssertionError("length changed")
                        del raw
                    row[name]={"status":status,"peak":tracemalloc.get_traced_memory()[1]}
                    tracemalloc.stop()
                    if name=="old" and status=="refused":
                        del raw
            if row["old"]["status"]!=row["new"]["status"]:
                raise AssertionError("limit behavior changed")
            rows.append(row)
    return {"scope":"synthetic_byte_file_python_traced_allocation_not_rss",
            "limit":limit,"rows":rows}


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
