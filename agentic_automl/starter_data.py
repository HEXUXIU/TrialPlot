"""Two reviewed, bounded public practice sources, no remote download or fit."""
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

TEXT_SHA="afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343"
TEXT_BYTES=84188
DIGITS_SHA="87ff0c9e40dc7e2c0e34e7257799c2e3f3aec1a016363bb11cad869ec428a826"
MEMBERS={
 "amazon_cells":(58226,"47003fc0a0d4840b00e96e715b6189bad09e7443a3da41c4cbe12ffc79f86ae3"),
 "imdb":(85285,"aef2e49e3da25714d61175e3a6e68eeef74a20a2f914318dc3be9947ea86512d"),
 "yelp":(61320,"c76468b7b5c6e56a0804d728345c5f84aa2142ddb214420f61cc9cfd4c00d2ea")}
CATALOG={
 "sentiment-practice":{
  "route":"text-classification","name":"英文评论的正负面倾向","source":"UCI Sentiment Labelled Sentences",
  "citation":"Kotzias, D. (2015). Sentiment Labelled Sentences [Dataset]. UCI Machine Learning Repository. Cite the accompanying KDD 2015 paper From Group to Individual Labels using Deep Features.",
  "doi":"https://doi.org/10.24432/C57604","license":"CC BY 4.0",
  "official_url":"https://archive.ics.uci.edu/dataset/331/sentiment%2Blabelled%2Bsentences",
  "archive_url":"https://archive.ics.uci.edu/static/public/331/sentiment%2Blabelled%2Bsentences.zip",
  "source_sha256":TEXT_SHA,"source_bytes":TEXT_BYTES,"rows":3000,"availability":"owner_supplied_pinned_archive",
  "match":"一条英文商品、电影或餐馆评论 → 正向或负向。适合练习文字分类。",
  "limits":"不是中文评论、文章事实核查或其他领域的专业判断。三个收集来源需要分别考虑；原表有重复文字。使用之前先核对，不证明泛化。"},
 "digits-practice":{
  "route":"image-classification","name":"低分辨率手写数字 0 和 1","source":"UCI Optical Recognition of Handwritten Digits / scikit-learn load_digits",
  "citation":"Alpaydin, E., & Kaynak, C. (1998). Optical Recognition of Handwritten Digits [Dataset]. UCI Machine Learning Repository.",
  "doi":"https://doi.org/10.24432/C50P49","license":"CC BY 4.0",
  "official_url":"https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits",
  "distribution_url":"https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html",
  "source_sha256":DIGITS_SHA,"rows":40,"full_source_rows":1797,"availability":"bundled_source_not_yet_checked",
  "hash_scope":"C-order unsigned bytes of 1797×8×8 intensity values (0–16), followed by 1797 class codes.",
  "match":"8×8 灰度手写数字 → 0 或 1；从本机已安装的示例数据选每类前 20 张。",
  "limits":"原始 32×32 字迹被压成 8×8 计数，不是原始照片。只是 UCI 测试集子集中的二分类练习；没有书写者标识，不能证明适用于其他照片或手写者。"}
}


def choices(route):
    return [{"id":key,**item} for key,item in CATALOG.items() if item["route"]==route]


def _sha(raw):return hashlib.sha256(raw).hexdigest()


def prepare_text(encoded):
    if not isinstance(encoded,str) or len(encoded)>4*((TEXT_BYTES+2)//3):
        raise ValueError("choose the exact reviewed archive")
    raw=base64.b64decode(encoded,validate=True)
    if len(raw)!=TEXT_BYTES or _sha(raw)!=TEXT_SHA:raise ValueError("archive fingerprint differs")
    result=io.StringIO(newline="")
    writer=csv.writer(result,lineterminator="\n");writer.writerow(["文字","类别","来源","资料出处"])
    with ZipFile(io.BytesIO(raw)) as archive:
        for source,(size,digest) in MEMBERS.items():
            name=f"sentiment labelled sentences/{source}_labelled.txt"
            info=archive.getinfo(name)
            if info.file_size!=size or archive.namelist().count(name)!=1:raise ValueError("unexpected member")
            body=archive.read(info)
            if len(body)!=size or _sha(body)!=digest:raise ValueError("member fingerprint differs")
            rows=body.decode("utf-8").split("\n")
            if rows[-1]=="":rows.pop()
            if len(rows)!=1000:raise ValueError("source record count changed")
            for row in rows:
                text,sep,label=row.rpartition("\t");label=label.strip()
                if not sep or not text.strip() or label not in ("0","1"):raise ValueError("unexpected source answer")
                writer.writerow((text,"正向" if label=="1" else "负向",source,"UCI Sentiment Labelled Sentences · Kotzias (2015) · CC BY 4.0 · https://doi.org/10.24432/C57604"))
    csv_raw=result.getvalue().encode("utf-8")
    from .text_check import check_text_data
    with TemporaryDirectory(prefix="trialplot-public-text-") as d:
        sheet=Path(d)/"practice.csv";sheet.write_bytes(csv_raw)
        audit=check_text_data(sheet,"文字","类别",source_column="来源",text_policy="verbatim")
    if audit["records"]!=3000 or audit["source_count"]!=3:raise ValueError("text audit differs")
    return {"starter":"sentiment-practice","source_sha256":TEXT_SHA,"csv_sha256":_sha(csv_raw),
            "records":audit["records"],"answer_categories":audit["answer_categories"],"source_count":audit["source_count"],
            "normalized_distinct":audit["normalized_text"]["distinct_texts"],"data_base64":base64.b64encode(csv_raw).decode(),
            "training_started":False}


def prepare_images():
    import numpy as np
    from PIL import Image
    from sklearn.datasets import load_digits
    data=load_digits()
    images=np.asarray(data.images);target=np.asarray(data.target)
    if (images.shape!=(1797,8,8) or target.shape!=(1797,) or not np.all((images>=0)&(images<=16)&(images==np.floor(images)))
            or not np.all((target>=0)&(target<=9)&(target==np.floor(target)))):
        raise ValueError("installed bundled digits do not match reviewed structure")
    source=images.astype("uint8").tobytes()+target.astype("uint8").tobytes()
    if _sha(source)!=DIGITS_SHA:raise ValueError("installed bundled digits differ from reviewed source")
    groups=[]
    for label in (0,1):
        g=[]
        for i in np.flatnonzero(target==label)[:20]:
            # Explicitly convert integer counts to grayscale bytes by nearest rounding.
            image=Image.fromarray((images[i]*255/16).round().astype("uint8"))
            b=io.BytesIO();image.save(b,format="PNG")
            g.append(base64.b64encode(b.getvalue()).decode())
        groups.append(g)
    from .web_image import audit
    evidence=audit(groups)
    if evidence["records"]!=40 or evidence["answer_categories"]!=2:raise ValueError("image audit differs")
    return {"starter":"digits-practice","source_sha256":DIGITS_SHA,"groups":groups,
            "records":40,"answer_categories":2,"label_order":["0","1"],"audit":evidence,"training_started":False}
