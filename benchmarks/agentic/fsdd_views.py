"""Matched-label speaker-disjoint speech digit development, analysis only."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from audit_fsdd import ARCHIVE_SHA, REVISION, enumerate_members, decode_pcm

SEEDS = (2401, 2402, 2403)
BUDGETS = (80, 400)
VIEWS = ("envelope", "logmel", "mfcc")
LEARNERS = ("logistic", "rbf")


def descriptor(pcm):
    """Descriptors only; no resynthesis. Normalize DC and gain explicitly."""
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    if len(x) < 440:
        raise ValueError("recording too short")
    x -= x.mean()
    peak = np.max(np.abs(x))
    if peak == 0:
        raise ValueError("constant recording")
    x /= peak
    env = []
    for a in np.array_split(x, 20):
        env.extend((np.sqrt(np.mean(a*a)), np.mean(a[1:]*a[:-1] < 0)))
    # 25 ms Hann, 10 ms hop, 256-point FFT. Ignore final partial frame.
    frames = np.lib.stride_tricks.sliding_window_view(x, 200)[::80]
    power = np.abs(np.fft.rfft(frames*np.hanning(200), n=256))**2
    freq = np.fft.rfftfreq(256, 1/8000)
    mel = 2595*np.log10(1+freq/700)
    edges = np.linspace(0, mel[-1], 26)
    bank = np.maximum(0, np.minimum(
        (mel[:, None]-edges[:-2])/(edges[1:-1]-edges[:-2]),
        (edges[2:]-mel[:, None])/(edges[2:]-edges[1:-1])))
    logmel = np.log(np.maximum(power@bank, 1e-12))
    dct = np.cos(np.pi/24*(np.arange(24)[:, None]+.5)*np.arange(13))
    mfcc = logmel@dct
    def pool(z):
        return np.concatenate([z.mean(axis=0), z.std(axis=0),
                               *[a.mean(axis=0) for a in np.array_split(z, 4)]])
    # Include duration in all views: gain invariance is not duration invariance.
    views = (np.array(env), pool(logmel), pool(mfcc))
    result = tuple(np.r_[np.log(len(x)/8000), v] for v in views)
    if not all(np.isfinite(v).all() for v in result):
        raise ValueError("nonfinite descriptor")
    return result


def load(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("unexpected pinned archive")
    identities, features = [], []
    with zipfile.ZipFile(path) as z:
        entries, speakers = enumerate_members(z)
        ids = {s:i for i,s in enumerate(speakers)}
        for (d,s,i), name in sorted(entries.items()):
            if i < 5:
                continue
            identities.append((d,ids[s],i))
            features.append(descriptor(decode_pcm(z.read(name))))
    return np.array(identities), {v:np.stack([x[i] for x in features])
                                  for i,v in enumerate(VIEWS)}


def roles(ids, fold, budget, seed):
    if budget not in BUDGETS or not 0 <= fold < 6:
        raise ValueError("unexpected fold or budget")
    val = (fold+1)%6
    rng = np.random.default_rng(seed)
    fit = []
    for d in range(10):
        for s in range(6):
            if s in (fold,val):
                continue
            choices = np.flatnonzero((ids[:,0]==d)&(ids[:,1]==s))
            if len(choices)!=45:
                raise ValueError("unexpected recording inventory")
            fit.extend(rng.permutation(choices)[:budget//40])
    return (np.sort(fit), np.flatnonzero(ids[:,1]==val),
            np.flatnonzero(ids[:,1]==fold))


def collision_free(x, parts):
    # Compare complete rows; canonicalize signed zero.
    keys = [{tuple(row) for row in x[idx]} for idx in parts]
    return all(not keys[i]&keys[j] for i,j in ((0,1),(0,2),(1,2)))


def candidate(name):
    est = (LogisticRegression(C=1, max_iter=4000, tol=1e-6)
           if name=="logistic" else SVC(C=4))
    return make_pipeline(StandardScaler(), est)


def run(path):
    ids, features = load(path)
    y = ids[:,0]
    results = []
    with threadpool_limits(limits=1):
        for fold in range(6):
            for seed in SEEDS:
                for budget in BUDGETS:
                    fit,val,review = roles(ids,fold,budget,seed)
                    scores=[]
                    for view in VIEWS:
                        x=features[view]
                        if not collision_free(x, (fit,val,review)):
                            raise ValueError("cross-role descriptor collision")
                        for learner in LEARNERS:
                            model=candidate(learner)
                            model.fit(x[fit],y[fit])
                            scores.append({"view":view,"learner":learner,
                                "validation_correct":int(np.sum(model.predict(x[val])==y[val])),
                                "review_correct":int(np.sum(model.predict(x[review])==y[review]))})
                    # Both selection rules use validation counts only; all classes balanced.
                    best=lambda records:max(records,key=lambda row:row["validation_correct"])
                    results.append({"review_speaker_index":fold,"seed":seed,"fit_count":budget,
                        "validation_count":len(val),"review_count":len(review),
                        "fit_identity_sha256":hashlib.sha256(ids[fit].astype("<i8").tobytes()).hexdigest(),
                        "scores":scores,"envelope_selected":best(scores[:2]),"expanded_selected":best(scores)})
    return {"scope":"speaker_disjoint_development_only_not_sota",
            "source_revision":REVISION,"archive_sha256":ARCHIVE_SHA,"official_test_members_decoded":0,
            "numpy":np.__version__,"sklearn":sklearn.__version__,
            "dimensions":{v:int(x.shape[1]) for v,x in features.items()},
            "rows":results}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    print(json.dumps(run(p.parse_args().archive),sort_keys=True,separators=(",",":")))
