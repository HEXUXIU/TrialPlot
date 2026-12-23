"""Bounded text-classification development: source shift with matched label counts."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import unicodedata
import zipfile

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

ARCHIVE_SHA="afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343"
SOURCES={"amazon_cells":"47003fc0a0d4840b00e96e715b6189bad09e7443a3da41c4cbe12ffc79f86ae3",
         "imdb":"aef2e49e3da25714d61175e3a6e68eeef74a20a2f914318dc3be9947ea86512d",
         "yelp":"c76468b7b5c6e56a0804d728345c5f84aa2142ddb214420f61cc9cfd4c00d2ea"}
SEEDS=(1401,1402,1403,1404)
BUDGETS=(120,480)
VALIDATION=160
REVIEW=200
NAMES=("word_tfidf_logistic","char_tfidf_logistic","word_count_complement_nb")


def canonical(text):
    return " ".join(unicodedata.normalize("NFKC",text).casefold().split())


def parse(raw):
    # Physical LF only: IMDb has embedded Unicode line-separator
    # characters that belong to its sentence, not a new record.
    lines=raw.decode("utf-8").split("\n")
    if lines[-1]=="":
        lines.pop()
    rows=[]
    for line in lines:
        text,sep,label=line.rpartition("\t")
        key=canonical(text)
        if not sep or not key or label.strip() not in ("0","1"):
            raise ValueError("malformed labelled sentence")
        rows.append((key,int(label.strip())))
    return rows


def read_source(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=ARCHIVE_SHA:
        raise ValueError("unexpected UCI sentiment archive fingerprint")
    domains={}
    with zipfile.ZipFile(path) as z:
        for source,sha in SOURCES.items():
            raw=z.read(f"sentiment labelled sentences/{source}_labelled.txt")
            if hashlib.sha256(raw).hexdigest()!=sha:
                raise ValueError("unexpected sentence file fingerprint")
            rows=parse(raw)
            if Counter(y for _,y in rows)!={0:500,1:500}:
                raise ValueError("unexpected domain counts")
            domains[source]=rows
    return domains


def unique_domains(domains):
    groups=defaultdict(list)
    for source,rows in domains.items():
        for key,label in rows:
            groups[key].append((source,label))
    retained={source:[] for source in domains}
    cross=conflicting=0
    for key,entries in groups.items():
        sources={s for s,_ in entries}
        labels={y for _,y in entries}
        if len(sources)>1:
            cross+=1
        if len(labels)>1:
            conflicting+=1
        # Retain once only within a single source and one consistent label.
        if len(sources)==1 and len(labels)==1:
            retained[entries[0][0]].append((key,entries[0][1]))
    audit={"raw_records":sum(map(len,domains.values())),"canonical_vectors":len(groups),
           "repeated_vectors":sum(len(v)>1 for v in groups.values()),
           "repeated_records":sum(len(v) for v in groups.values() if len(v)>1),
           "cross_source_vectors_removed":cross,"conflicting_vectors_removed":conflicting,
           "retained_records":sum(map(len,retained.values())),
           "per_source_records":{k:len(v) for k,v in retained.items()}}
    return retained,audit


def balanced_take(rows,n,rng):
    if n%2:
        raise ValueError("balanced count must be even")
    selected=[]
    for label in (0,1):
        pool=[i for i,(_,y) in enumerate(rows) if y==label]
        if len(pool)<n//2:
            raise ValueError("insufficient balanced records")
        selected.extend(rng.permutation(pool)[:n//2].tolist())
    chosen=set(selected)
    return [rows[i] for i in sorted(chosen)],[r for i,r in enumerate(rows) if i not in chosen]


def partitions(domains,source,seed,budget):
    rng=np.random.default_rng(seed)
    review,remaining=balanced_take(domains[source],REVIEW,rng)
    val_within,remaining=balanced_take(remaining,VALIDATION,rng)
    fit_within,_=balanced_take(remaining,budget,rng)
    # Separate equal-source, equal-class training and validation budgets.
    # The two other domains never contribute target-domain records.
    fit_cross,val_cross=[],[]
    for d in sorted(domains):
        if d==source:continue
        val,remaining=balanced_take(domains[d],VALIDATION//2,rng)
        fit,_=balanced_take(remaining,budget//2,rng)
        fit_cross.extend(fit)
        val_cross.extend(val)
    return review,(fit_within,val_within),(fit_cross,val_cross)


def candidates():
    def logistic():
        return LogisticRegression(C=1.,max_iter=1000,random_state=17)
    return (
        make_pipeline(TfidfVectorizer(ngram_range=(1,2),max_features=20000,token_pattern=r"(?u)\b\w+\b"),
                      logistic()),
        make_pipeline(TfidfVectorizer(analyzer="char",ngram_range=(3,5),max_features=20000),logistic()),
        make_pipeline(CountVectorizer(ngram_range=(1,2),max_features=20000,token_pattern=r"(?u)\b\w+\b"),
                      ComplementNB(alpha=1.)),
    )


def validate_fit(fit,val):
    x,y=zip(*fit)
    xv,yv=zip(*val)
    models=candidates()
    scores=[]
    for model in models:
        # Vocabulary, document frequencies and classifier learn only fit rows.
        model.fit(x,y)
        scores.append(float(balanced_accuracy_score(yv,model.predict(xv))))
    choice=max(range(len(models)),key=scores.__getitem__)
    return models[choice],choice,scores


def evaluate(fit,val,review):
    sets=[{x for x,_ in rows} for rows in (fit,val,review)]
    if any(a&b for i,a in enumerate(sets) for b in sets[i+1:]):
        raise ValueError("same canonical text in separate partitions")
    selected,choice,scores=validate_fit(fit,val)
    xr,yr=zip(*review)
    pred=selected.predict(xr)
    counts=[sum(int(a==b and a==label) for a,b in zip(yr,pred)) for label in (0,1)]
    return [NAMES[choice],scores,counts,float(balanced_accuracy_score(yr,pred))]


def run(path):
    domains,audit=unique_domains(read_source(path))
    records=[]
    with threadpool_limits(limits=1):
        for source in domains:
            for seed in SEEDS:
                for budget in BUDGETS:
                    review,within,cross=partitions(domains,source,seed,budget)
                    records.append([source,seed,budget,VALIDATION,len(review),
                                    evaluate(*within,review),evaluate(*cross,review)])
    return {"scope":"development_only_matched_balanced_label_counts_cross_source",
            "archive_sha256":ARCHIVE_SHA,"audit":audit,"candidate_names":NAMES,
            "columns":["review_source","seed","fit_labels","validation_labels","review_labels",
                       "within_source","other_two_sources"],
            "evaluation_columns":["selected_recipe","validation_balanced_accuracy","review_correct_by_class",
                                  "review_balanced_accuracy"],"records":records}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    print(json.dumps(run(parser.parse_args().archive),sort_keys=True,separators=(",",":"),allow_nan=False))
