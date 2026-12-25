"""Export an owner-defined, header-only collection sheet; no examples or fit."""
import base64
import csv
import hashlib
import io
import unicodedata

from .private_csv import KINDS,_columns,_roles


def collection_template(route,fields,confirmed):
    if route not in KINDS or confirmed is not True or not isinstance(fields,list) or not 2<=len(fields)<=64:
        raise ValueError("confirm the collection design")
    names=[];roles={}
    for field in fields:
        if not isinstance(field,dict) or set(field)!={"name","role"}:
            raise ValueError("choose each column name and purpose")
        name,role=field["name"],field["role"]
        # Headers open as spreadsheet cells. Reject formula prefixes (including
        # fullwidth variants), control/invisible characters, and ambiguous spaces.
        if (not isinstance(name,str) or not 1<=len(name)<=256 or name!=name.strip()
                or not unicodedata.normalize("NFKC",name)[0].isalnum()
                or any(unicodedata.category(c).startswith("C") for c in name)
                or name in roles or not isinstance(role,str) or role=="ignore"):
            raise ValueError("use distinct, safe column names and real purposes")
        names.append(name);roles[name]=role
    checked=_roles(KINDS[route],names,roles)
    buf=io.StringIO(newline="")
    csv.writer(buf,lineterminator="\r\n").writerow(names)
    raw=buf.getvalue().encode("utf-8-sig")
    if _columns(raw)!=names:
        raise ValueError("column names cannot be read back")
    return {"columns":names,"roles":checked,"records":0,"csv_sha256":hashlib.sha256(raw).hexdigest(),
            "data_base64":base64.b64encode(raw).decode(),"training_started":False}
