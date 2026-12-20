import json,time
import numpy as np
from sklearn.datasets import load_digits,load_wine,load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score
datasets=[("digits",load_digits,(40,100,200,400)),("wine",load_wine,(15,30,60,100)),("cancer",load_breast_cancer,(20,40,80,160))]
start=time.monotonic()
for name,load,budgets in datasets:
 X,y=load(return_X_y=True); raw=[]
 for seed in range(15):
  rng=np.random.default_rng(seed)
  train,test=train_test_split(np.arange(len(y)), test_size=.2, random_state=seed, stratify=y)
  train=rng.permutation(train)
  a,remaining=train_test_split(train, train_size=budgets[0], random_state=seed, stratify=y[train])
  remaining=rng.permutation(remaining)
  for mode in ("uniform","entropy","margin"):
   labeled=a.copy(); options=remaining.copy()
   for i,k in enumerate(budgets):
    model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000, random_state=seed))
    model.fit(X[labeled],y[labeled])
    raw.append((seed,mode,k,balanced_accuracy_score(y[test],model.predict(X[test]))))
    if i+1==len(budgets): break
    n=budgets[i+1]-k
    if mode=="uniform": take=np.arange(n)
    else:
     p=model.predict_proba(X[options])
     if mode=="entropy": score=-np.sum(p*np.log(np.maximum(p,1e-300)),axis=1)
     else:
      top=np.sort(p,axis=1)[:,-2:]
      score=top[:,0]-top[:,1]
     take=np.argsort(-score,kind="stable")[:n]
    labeled=np.concatenate((labeled,options[take])); options=np.delete(options,take)
 summary={}
 for k in budgets:
  d={m:np.array([v for s,mm,kk,v in raw if mm==m and kk==k]) for m in ("uniform","entropy","margin")}
  ds=d["entropy"]-d["uniform"]; dist=np.mean(ds[np.random.default_rng(2026).integers(len(ds),size=(10000,len(ds)))],axis=1)
  summary[k]={m:round(100*np.mean(v),3) for m,v in d.items()}
  summary[k]["entropy_minus_uniform_ci_pp"]=np.round(100*np.quantile(dist,[.025,.975]),3).tolist()
 print(json.dumps(dict(dataset=name,summary=summary,raw=raw)),flush=True)
print(json.dumps(dict(total_seconds=time.monotonic()-start)))

