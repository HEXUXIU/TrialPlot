import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from agentic_automl.numeric_trial import prepare_numeric
from agentic_automl.numeric_run import run_numeric,check_numeric_model
from agentic_automl.representative import representative_training_rows,cluster_representatives,enough_distinct
from test_workflow import cli


class NumericRepresentativeTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.csv=self.root/"data.csv"
        self.draft=self.root/"draft.json"
        self.rows=[[i,i%7,2*i+3,i//8] for i in range(80)]

    def save(self,method="representative"):
        self.csv.write_text("x,z,y,group\n"+"".join(",".join(map(str,r))+"\n" for r in self.rows))
        draft,x,y,split=prepare_numeric(self.csv,"y",["x","z"],"group",acquisition=method)
        self.draft.write_text(json.dumps(draft))
        return draft,np.asarray(x),split

    def test_draft_changes_only_explicit_selection(self):
        default,x,split=self.save("uniform")
        rep,_,split2=self.save()
        self.assertEqual(split,split2)
        self.assertEqual(rep.pop("acquisition"),"representative")
        self.assertIn("No clustering or training",rep.pop("acquisition_note"))
        self.assertEqual(default,rep)
        result=cli("check-numeric-target","--csv",self.csv,"--target","y",
                   "--feature-column","x","--feature-column","z","--group-column","group",
                   "--acquisition","representative")
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout),json.loads(self.draft.read_text()))

    def test_only_training_predictors_and_reference_cluster_choices(self):
        _,x,(pool,val,rev)=self.save()
        seed=17; budget=12
        with threadpool_limits(limits=1):
            order=np.random.default_rng(seed).permutation(len(pool))
            rows=np.array(pool)[order]
            scaled=StandardScaler().fit_transform(x[rows])
            km=KMeans(n_clusters=budget,n_init=1,max_iter=100,random_state=seed)
            assigned=km.fit_predict(scaled)
            expected=[]
            for j in range(budget):
                m=np.flatnonzero(assigned==j)
                delta=scaled[m]-km.cluster_centers_[j]
                expected.append(rows[m[np.einsum("ij,ij->i",delta,delta).argmin()]])
            chosen=representative_training_rows(x,pool,budget,seed)
            self.assertEqual(chosen,sorted(expected))
            x[val+rev] *= 10000
            self.assertEqual(chosen,representative_training_rows(x,pool,budget,seed))
        self.assertEqual(len(set(chosen)),budget)
        self.assertFalse(set(chosen)&set(val+rev))

    def test_review_changes_do_not_affect_training_or_acquired_records(self):
        _,_,(_,_,review)=self.save()
        a=self.root/"a"
        result=run_numeric(self.csv,self.draft,12,a)
        self.assertIn("one representative",result["selection"])
        before=(a/"numeric-model.joblib").read_bytes()
        with np.load(a/"split.npz",allow_pickle=False) as data:
            acquired=data["acquired"].tolist()
        for i in review:
            self.rows[i][2]+=500
        self.save()
        b=self.root/"b";second=run_numeric(self.csv,self.draft,12,b)
        self.assertEqual(before,(b/"numeric-model.joblib").read_bytes())
        self.assertEqual(result["validation"],second["validation"])
        self.assertNotEqual(result["review"],second["review"])
        with np.load(b/"split.npz",allow_pickle=False) as data:
            self.assertEqual(acquired,data["acquired"].tolist())

    def test_stale_method_and_invalid_budget_refuse_fit(self):
        draft,x,pool=self.save()
        with patch("agentic_automl.numeric_run.fit_menu",side_effect=AssertionError("fit")):
            draft["acquisition"]="uniform"
            self.draft.write_text(json.dumps(draft))
            with self.assertRaisesRegex(ValueError,"changed"):
                run_numeric(self.csv,self.draft,12,self.root/"out")
        self.assertFalse((self.root/"out").exists())
        with self.assertRaisesRegex(ValueError,"200"):
            representative_training_rows(np.arange(600.).reshape(300,2),list(range(300)),201,17)
        with self.assertRaisesRegex(ValueError,"distinct"):
            cluster_representatives(np.ones((20,2)),8,17)
        with self.assertRaisesRegex(ValueError,"keep-repeated"):
            prepare_numeric(self.csv,"y",["x","z"],"group",
                            keep_repeated_measurements=True,acquisition="representative")

    def test_distinct_prefix_never_rejects_a_later_distinction(self):
        x=np.r_[np.zeros(20),np.arange(1.,8.)].reshape(-1,1)
        self.assertTrue(enough_distinct(x,8))
        self.assertFalse(enough_distinct(x,9))
        for seed in range(100):
            rng=np.random.default_rng(seed)
            x=rng.integers(0,5,size=(rng.integers(4,100),2)).astype(float)
            budget=int(rng.integers(1,len(x)+1))
            self.assertEqual(enough_distinct(x,budget),len(np.unique(x,axis=0))>=budget)

    def test_saved_representative_model_can_check_separate_examples(self):
        self.save()
        out=self.root/"result"
        run_numeric(self.csv,self.draft,12,out)
        before={x.name:x.read_bytes() for x in out.iterdir()}
        new=self.root/"later.csv"
        new.write_text("x,z,y,group\n100,3,203,100\n101,4,205,101\n")
        reviewed=check_numeric_model(out,self.csv,new)
        self.assertEqual(reviewed["review_records"],2)
        self.assertFalse(reviewed["training_started"])
        self.assertEqual(before,{x.name:x.read_bytes() for x in out.iterdir()})
