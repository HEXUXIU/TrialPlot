"""Offline active data acquisition benchmark; no LLM or internet required."""
import argparse, json, time, hashlib
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score
import joblib

def run(seed, strategy, out):
    rng=np.random.default_rng(seed); X,y=load_digits(return_X_y=True)
    pool,test=train_test_split(np.arange(len(y)),test_size=.2,random_state=seed,stratify=y)
    initial=rng.choice(pool, size=100,replace=False); chosen=initial.copy(); remaining=np.setdiff1d(pool,chosen)
    history=[]; start=time.monotonic()
    for budget in [100,200,400,800]:
        if len(chosen)<budget:
            n=budget-len(chosen)
            if strategy=='uncertainty':
                p=model.predict_proba(X[remaining]); entropy=-(p*np.log(np.maximum(p,1e-12))).sum(axis=1)
                take=remaining[np.argsort(-entropy,kind='stable')[:n]]
            else: take=rng.choice(remaining,n,replace=False)
            chosen=np.concatenate([chosen,take]); remaining=np.setdiff1d(remaining,take)
        assert not np.intersect1d(chosen,test).size
        model=ExtraTreesClassifier(n_estimators=100,random_state=seed,n_jobs=1).fit(X[chosen],y[chosen])
        history.append({'labels':budget,'accuracy':float(accuracy_score(y[test],model.predict(X[test])))})
    out.mkdir(parents=True,exist_ok=False); joblib.dump(model,out/'model.joblib'); np.savez_compressed(out/'indices.npz',chosen=chosen,test=test)
    assert np.array_equal(model.predict(X[test]),joblib.load(out/'model.joblib').predict(X[test]))
    return {'seed':seed,'strategy':strategy,'history':history,'seconds':time.monotonic()-start,'data_sha256':hashlib.sha256(X.tobytes()+y.tobytes()).hexdigest()}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='active-results');a=p.parse_args();out=Path(a.out);out.mkdir(exist_ok=False)
    results=[run(s,m,out/f'{s}-{m}') for s in [42,43,44,45,46] for m in ['random','uncertainty']]
    summary={m:[float(np.mean([r['history'][i]['accuracy'] for r in results if r['strategy']==m])) for i in range(4)] for m in ['random','uncertainty']}
    report={'budgets':[100,200,400,800],'mean_accuracy':summary,'runs':results,'protocol':'Fixed budgets and seeds; holdout scores logged only, never used for acquisition. Bundled labeled pool simulates an annotation oracle.'};(out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(summary,indent=2))
