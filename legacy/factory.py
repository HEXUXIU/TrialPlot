"""Generate labeled glyphs from fonts, train a student, target validation weaknesses.
No external dataset or network required. Test fonts are held out by family.
"""
import argparse, json, time, subprocess, hashlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

def generate(fonts, labels, rng):
    rows=[]
    for label in labels:
        path=fonts[rng.integers(len(fonts))]; font=ImageFont.truetype(path,int(rng.integers(19,29)))
        im=Image.new('L',(40,40)); d=ImageDraw.Draw(im); box=d.textbbox((0,0),str(label),font=font)
        d.text((20-(box[0]+box[2])/2+rng.integers(-3,4),20-(box[1]+box[3])/2+rng.integers(-3,4)),str(label),font=font,fill=255)
        im=im.rotate(float(rng.uniform(-18,18)),resample=Image.Resampling.BILINEAR).resize((16,16),Image.Resampling.BILINEAR)
        rows.append(np.asarray(im).ravel())
    return np.array(rows),np.array(labels)

def main(out):
    out.mkdir(exist_ok=False); start=time.monotonic()
    families={}
    for line in subprocess.check_output(['fc-list','--format','%{family}\t%{file}\n'],text=True).splitlines():
        family,path=line.split('\t',1)
        if family.startswith(('DejaVu','Liberation','Lato','Noto Sans Mono')): families.setdefault(family.split(',')[0],set()).add(path)
    seen=set()
    for name in sorted(families):
        families[name]-=seen; seen.update(families[name])
    families={k:v for k,v in families.items() if v}
    names=sorted(families); assert len(names)>=6
    rng=np.random.default_rng(7); rng.shuffle(names)
    groups=[names[:-4],names[-4:-2],names[-2:]]
    fonts=[sorted(p for n in g for p in families[n]) for g in groups]; assert not set(fonts[0])&set(fonts[1]+fonts[2]) and not set(fonts[1])&set(fonts[2])
    runs=[]
    for seed in range(3):
        Xv,yv=generate(fonts[1],np.tile(np.arange(10),50),np.random.default_rng(seed+100)); Xt,yt=generate(fonts[2],np.tile(np.arange(10),100),np.random.default_rng(seed+200))
        for strategy in ['uniform','critic']:
            r=np.random.default_rng(seed); X,y=generate(fonts[0],np.tile(np.arange(10),20),r); hist=[]
            for step in range(4):
                model=ExtraTreesClassifier(n_estimators=80,n_jobs=2,random_state=seed).fit(X,y)
                pred=model.predict(Xv); cm=confusion_matrix(yv,pred,labels=np.arange(10)); err=1-np.diag(cm)/cm.sum(1)
                hist.append({'samples':len(y),'validation_accuracy':accuracy_score(yv,pred),'class_error':err.tolist()})
                if step==3: break
                p=(err+.05)/(err+.05).sum() if strategy=='critic' else np.ones(10)/10
                labels=r.choice(10,200,p=p); hist[-1]['next_labels']=np.bincount(labels,minlength=10).tolist(); a,b=generate(fonts[0],labels,r); X=np.concatenate([X,a]); y=np.concatenate([y,b])
            path=out/f'{seed}-{strategy}.joblib'; joblib.dump(model,path); pred=model.predict(Xt); assert np.array_equal(pred,joblib.load(path).predict(Xt)); runs.append({'seed':seed,'strategy':strategy,'history':hist,'test_accuracy':accuracy_score(yt,pred)})
    report={'families':groups,'fonts':fonts,'runs':runs,'mean_test':{s:float(np.mean([r['test_accuracy'] for r in runs if r['strategy']==s])) for s in ['uniform','critic']},'seconds':time.monotonic()-start,'protocol':'No downloaded examples. Font-rendered labels; fixed held-out font families; test evaluated only after training. Three paired seeds.'}; (out/'report.json').write_text(json.dumps(report,indent=2)); print(json.dumps({'families':groups,'mean_test':report['mean_test'],'seconds':report['seconds']},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='factory-results'); main(Path(p.parse_args().out))
