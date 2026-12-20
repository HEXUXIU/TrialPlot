import argparse,json,time, pathlib, hashlib
import numpy as np
from sklearn.datasets import load_digits,load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier
from sklearn.metrics import accuracy_score
import joblib
p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['digits','breast_cancer'],default='digits'); p.add_argument('--out',default='run'); a=p.parse_args()
out=pathlib.Path(a.out); out.mkdir(exist_ok=False,parents=True)
t=time.monotonic(); d={'digits':load_digits,'breast_cancer':load_breast_cancer}[a.dataset](); X,y=d.data,d.target
np.savez_compressed(out/'data.npz',X=X,y=y)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
models={'logistic':make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)), 'forest':RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=1),'extra_trees':ExtraTreesClassifier(n_estimators=100,random_state=42,n_jobs=1)}
cv=StratifiedKFold(3,shuffle=True,random_state=42); scores={}
for name,m in models.items():
 s=time.monotonic(); scores[name]={'cv_accuracy':float(cross_val_score(m,Xtr,ytr,cv=cv).mean()),'seconds':time.monotonic()-s}
best=max(scores,key=lambda n:scores[n]['cv_accuracy']); m=models[best]; m.fit(Xtr,ytr); joblib.dump(m,out/'model.joblib'); restored=joblib.load(out/'model.joblib'); assert np.array_equal(m.predict(Xte),restored.predict(Xte))
r={'dataset':a.dataset,'samples':len(y),'source':'scikit-learn bundled dataset','sha256':hashlib.sha256((out/'data.npz').read_bytes()).hexdigest(),'trials':scores,'selected':best,'holdout_accuracy':accuracy_score(yte,m.predict(Xte)),'seconds':time.monotonic()-t}; (out/'report.json').write_text(json.dumps(r,indent=2)); print(json.dumps(r,indent=2))
