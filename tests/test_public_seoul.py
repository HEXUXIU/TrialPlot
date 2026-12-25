import csv
import hashlib
import io
import unittest
from datetime import datetime,timedelta
from unittest.mock import patch
from zipfile import ZipFile
from agentic_automl.public_data import SOURCES,BIKE_RAW_COLUMNS,BIKE_MEMBER,BIKE_TARGET,BIKE_TIME,_convert,candidate

SOURCE="seoul-bike-hours"

def archive(*,gap=False,negative=False):
    stream=io.StringIO(newline="")
    w=csv.writer(stream,lineterminator="\n");w.writerow(BIKE_RAW_COLUMNS)
    for i in range(8760):
        stamp=datetime(2017,12,1)+timedelta(hours=i)
        hour=1 if gap and i==0 else stamp.hour
        count=-1 if negative and i==10 else i%10
        w.writerow([stamp.strftime("%d/%m/%Y"),count,hour,*["unused"]*11])
    b=stream.getvalue().encode("cp1252")
    out=io.BytesIO()
    with ZipFile(out,"w") as z:z.writestr(BIKE_MEMBER,b)
    return out.getvalue(),len(b)

def pinned(raw):
    return patch.dict(SOURCES,{SOURCE:dict(SOURCES[SOURCE],bytes=len(raw),source_sha256=hashlib.sha256(raw).hexdigest())})

class SeoulPublicTest(unittest.TestCase):
    def test_exact_hour_labels_and_original_counts_only(self):
        raw,n=archive()
        with pinned(raw),patch("agentic_automl.public_data.BIKE_MEMBER_BYTES",n):
            header,*rows=csv.reader(io.StringIO(_convert(SOURCE,BIKE_TARGET,raw).decode()))
            self.assertEqual(header,[BIKE_TIME,BIKE_TARGET])
            self.assertEqual(len(rows),8760)
            self.assertEqual(rows[0],["2017-12-01T00:00","0"])
            self.assertEqual(rows[-1],["2018-11-30T23:00","9"])
            self.assertEqual(sum(r[1]=="0" for r in rows),876)
            self.assertEqual(candidate(SOURCE,BIKE_TARGET)["kind"],"rolling-forecast")

    def test_wrong_hours_and_counts_fail(self):
        for options,reason in [(dict(gap=True),"start differs"),(dict(negative=True),"invalid date, hour or rental count")]:
            raw,n=archive(**options)
            with pinned(raw),patch("agentic_automl.public_data.BIKE_MEMBER_BYTES",n),self.assertRaisesRegex(ValueError,reason):
                _convert(SOURCE,BIKE_TARGET,raw)
