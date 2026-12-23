import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from agentic_automl.numeric_trial import prepare_numeric, _linked_measurement_groups
from agentic_automl.numeric_run import run_numeric, check_numeric_model
from test_workflow import cli


class KeepRepeatsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.csv = self.root/"data.csv"
        self.rows = [(i, i, f"private-{i//8}") for i in range(80)]
        # One bridge between groups 0 and 1, another between 1 and 2.
        self.rows.extend([("-0.0", 50, "private-1"), (8, 90, "private-2")])
        self.write()

    def write(self):
        self.csv.write_text("x,y,g\n"+"".join(f"{x},{y},{g}\n" for x,y,g in self.rows))

    def prep(self, group="g", **kw):
        return prepare_numeric(self.csv,"y",["x"],group,
                               keep_repeated_measurements=True,**kw)

    def test_transitive_groups_all_rows_answer_independent(self):
        report,x,y,parts=self.prep()
        self.assertEqual(report["records"],82)
        self.assertEqual(report["distinct_measurement_vectors"],80)
        self.assertEqual(report["original_group_count"],10)
        self.assertEqual(report["linked_measurement_groups"],8)
        self.assertEqual(sorted(i for part in parts for i in part),list(range(82)))
        memberships={i:p for p,indices in enumerate(parts) for i in indices}
        self.assertEqual(len({memberships[i] for i in [*range(24),80,81]}),1)
        for i in range(82):
            for j in range(i):
                if x[i]==x[j] or self.rows[i][2]==self.rows[j][2]:
                    self.assertEqual(memberships[i],memberships[j])
        self.assertNotIn("private-",json.dumps(report))
        self.assertFalse(report["training_started"])
        r=cli("check-numeric-target","--csv",self.csv,"--target","y",
              "--feature-column","x","--group-column","g","--keep-repeated-measurements")
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertEqual(json.loads(r.stdout),report)
        self.rows=[(x,1000-y,g) for x,y,g in self.rows]
        self.write()
        self.assertEqual(self.prep()[0]["split_sha256"],report["split_sha256"])

    def test_no_group_column_still_blocks_repeat_overlap(self):
        report,_,_,parts=self.prep(None)
        self.assertIsNone(report["original_group_count"])
        self.assertEqual(report["linked_measurement_groups"],80)
        self.assertTrue(any(0 in part and 80 in part for part in parts))
        self.assertTrue(any(8 in part and 81 in part for part in parts))
        with self.assertRaisesRegex(ValueError,"repeated measurements"):
            prepare_numeric(self.csv,"y",["x"])

    def test_infeasible_connected_groups_and_nonboolean_refused(self):
        self.rows=[(i%2,i,str(i)) for i in range(80)]
        self.write()
        with self.assertRaisesRegex(ValueError,"at least 5 separate linked"):
            self.prep()
        with self.assertRaisesRegex(ValueError,"choice must be explicit"):
            prepare_numeric(self.csv,"y",["x"],keep_repeated_measurements=1)

    def test_component_matches_brute_graph(self):
        rng=random.Random(191)
        for _ in range(100):
            n=rng.randrange(1,30)
            x=[(rng.randrange(12),) for _ in range(n)]
            g=[rng.randrange(15) for _ in range(n)]
            groups={}
            for i,k in enumerate(g):
                groups.setdefault(k,[]).append(i)
            got={frozenset(p) for p in _linked_measurement_groups(x,groups).values()}
            expected=set()
            remaining=set(range(n))
            while remaining:
                closure={min(remaining)}
                while True:
                    next_set=closure|{i for i in remaining if any(x[i]==x[j] or g[i]==g[j] for j in closure)}
                    if next_set==closure:
                        break
                    closure=next_set
                remaining-=closure
                expected.add(frozenset(closure))
            self.assertEqual(got,expected)

    def test_training_and_separate_review_keep_all_answers_only_on_explicit_opt_in(self):
        report,_,_,parts=self.prep()
        draft=self.root/"draft.json";draft.write_text(json.dumps(report))
        dest=self.root/"model"
        result=run_numeric(self.csv,draft,24,dest)
        self.assertEqual(result["review_labels"],len(parts[2]))
        self.assertEqual(result["draft"],report)
        import numpy as np
        with np.load(dest/"split.npz",allow_pickle=False) as data:
            self.assertEqual(sorted([*data["training_pool"],*data["validation"],*data["review"]]),list(range(82)))
        saved={p.name:p.read_bytes() for p in dest.iterdir()}
        review=self.root/"review.csv"
        review.write_text("x,y,g\n100,10,new-a\n100,20,new-b\n101,30,new-b\n")
        with patch("joblib.load",side_effect=AssertionError("must not load")):
            with self.assertRaisesRegex(ValueError,"repeated measurements"):
                check_numeric_model(dest,self.csv,review)
        result=check_numeric_model(dest,self.csv,review,keep_repeated_measurements=True)
        self.assertEqual(result["review_records"],3)
        self.assertEqual(result["review_distinct_measurement_vectors"],2)
        self.assertTrue(result["original_kept_repeated_measurements"])
        self.assertTrue(result["review_kept_repeated_measurements"])
        r=cli("check-numeric-model","--bundle",dest,"--pool",self.csv,"--csv",review,
              "--trust-local-model","--keep-repeated-measurements")
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertEqual(json.loads(r.stdout),result)
        with patch("joblib.load",side_effect=AssertionError("must not load")):
            review.write_text("x,y,g\n-0.0,10,new-a\n-0.0,20,new-b\n")
            with self.assertRaisesRegex(ValueError,"2 matching measurements"):
                check_numeric_model(dest,self.csv,review,keep_repeated_measurements=True)
            review.write_text("x,y,g\n100,10,private-0\n100,20,new-b\n")
            with self.assertRaisesRegex(ValueError,"1 records in shared sample groups"):
                check_numeric_model(dest,self.csv,review,keep_repeated_measurements=True)
        self.assertEqual(saved,{p.name:p.read_bytes() for p in dest.iterdir()})

    def test_draft_choice_cannot_be_silently_removed_or_changed(self):
        report,_,_,_=self.prep()
        draft=self.root/"draft.json"
        with patch("agentic_automl.numeric_run.fit_menu",side_effect=AssertionError("fit")):
            for value in (False, "yes", 1):
                draft.write_text(json.dumps({**report,"keep_repeated_measurements":value}))
                with self.assertRaises(ValueError):
                    run_numeric(self.csv,draft,24,self.root/"model")
        self.assertFalse((self.root/"model").exists())
