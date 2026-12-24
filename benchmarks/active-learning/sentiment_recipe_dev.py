"""Development-only paired comparison of fixed sparse text recipe menus."""
import argparse
import io
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline, FeatureUnion
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from sentiment_transfer_dev import (ARCHIVE_SHA, BUDGETS, NAMES, SEEDS,
                                    candidates, partitions, read_source, unique_domains)

ADDED = ("joint_word_char_logistic", "binary_word_nbsvm")
ALL_NAMES = (*NAMES, *ADDED)


class LogCountRatio(TransformerMixin, BaseEstimator):
    """Binary feature reweighting from fit-only smoothed class counts."""
    def fit(self, X, y):
        y = np.asarray(y)
        if set(y) != {0, 1}:
            raise ValueError("development ratio requires two known binary categories")
        p = 1.0 + np.asarray(X[y == 1].sum(axis=0)).ravel()
        q = 1.0 + np.asarray(X[y == 0].sum(axis=0)).ravel()
        self.ratio_ = np.log(p/p.sum()) - np.log(q/q.sum())
        return self

    def transform(self, X):
        if X.shape[1] != len(self.ratio_):
            raise ValueError("feature count differs from fitted vocabulary")
        return X.multiply(self.ratio_).tocsr()


def additional():
    # Menus and hyperparameters fixed for this comparison, no target-domain tuning.
    word = dict(ngram_range=(1,2), token_pattern=r"(?u)\b\w+\b",max_features=20_000)
    char = dict(analyzer="char",ngram_range=(3,5),max_features=20_000)
    joint = FeatureUnion([("word",TfidfVectorizer(**word)),("char",TfidfVectorizer(**char))])
    return (make_pipeline(joint,LogisticRegression(C=1,max_iter=1000,random_state=17)),
            make_pipeline(CountVectorizer(binary=True,**word),LogCountRatio(),
                          LinearSVC(C=1,max_iter=5000,dual="auto",random_state=17)))


def _bytes(model):
    buf = io.BytesIO()
    joblib.dump(model,buf,compress=3)
    return buf.tell()


def compare(fit,val,review):
    sets=[{x for x,_ in rows} for rows in (fit,val,review)]
    if any(a&b for i,a in enumerate(sets) for b in sets[i+1:]):
        raise ValueError("same canonical text in separate partitions")
    xf,yf=zip(*fit)
    xv,yv=zip(*val)
    models=(*candidates(),*additional())
    scores=[]
    for model in models:
        model.fit(xf,yf)
        scores.append(float(balanced_accuracy_score(yv,model.predict(xv))))
    base=max(range(len(NAMES)),key=scores.__getitem__)
    expanded=max(range(len(models)),key=scores.__getitem__)
    xr,yr=zip(*review)
    def record(i):
        pred=models[i].predict(xr)
        counts=[sum(int(a==b and a==label) for a,b in zip(yr,pred)) for label in (0,1)]
        return [ALL_NAMES[i],counts,float(balanced_accuracy_score(yr,pred)),_bytes(models[i])]
    return [scores,record(base),record(expanded)]


def run(path):
    domains,audit=unique_domains(read_source(path))
    records=[]
    with threadpool_limits(limits=1):
        for source in domains:
            for seed in SEEDS:
                for budget in BUDGETS:
                    review,within,cross=partitions(domains,source,seed,budget)
                    for arm,data in (("same",within),("other_two",cross)):
                        records.append([source,seed,budget,arm,*compare(*data,review)])
    return {"scope":"development_only_reused_source_splits_not_confirmatory",
            "archive_sha256":ARCHIVE_SHA,"audit":audit,"candidate_names":ALL_NAMES,
            "columns":["review_source","seed","fit_labels","arm","validation_balanced_accuracy",
                       "baseline_selection","expanded_selection"],
            "selection_columns":["recipe","review_correct_by_class","review_balanced_accuracy",
                                 "compressed_model_bytes"],"records":records}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    print(json.dumps(run(parser.parse_args().archive),sort_keys=True,separators=(",",":"),allow_nan=False))
