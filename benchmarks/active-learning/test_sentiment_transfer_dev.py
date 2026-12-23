import unittest
import numpy as np
from threadpoolctl import threadpool_limits
from sentiment_transfer_dev import parse,unique_domains,partitions,validate_fit,evaluate


class SentimentTransferTest(unittest.TestCase):
    def test_physical_lines_unicode_whitespace_and_duplicates(self):
        self.assertEqual(parse("  FULL\u00a0ＷＩＤＴＨ\u2028word \t1\nno\t0\n".encode()),
                         [("full width word",1),("no",0)])
        for invalid in (b"missing tab",b"word\t2",b"\t1"):
            with self.assertRaises(ValueError):
                parse(invalid)
        data={"a":[("same",0),("same",0),("cross",0),("conflict",1),("a",1)],
              "b":[("cross",0),("conflict",0),("b",1)]}
        retained,audit=unique_domains(data)
        self.assertEqual(retained,{"a":[("same",0),("a",1)],"b":[("b",1)]})
        self.assertEqual([audit[k] for k in ("raw_records","repeated_vectors","cross_source_vectors_removed","conflicting_vectors_removed","retained_records")],
                         [8,3,2,1,3])

    def test_matched_counts_disjoint_sources_nested_budgets(self):
        domains={d:[(f"{d}-{i}",i%2) for i in range(1000)] for d in ("a","b","c")}
        review,within,cross=partitions(domains,"a",17,120)
        review2,within2,cross2=partitions(domains,"a",17,480)
        self.assertEqual(review,review2)
        self.assertEqual(len(review),200)
        for small,large,prefixes in ((within,within2,{"a"}),(cross,cross2,{"b","c"})):
            self.assertEqual([len(x) for x in small],[120,160])
            self.assertEqual([len(x) for x in large],[480,160])
            self.assertEqual(small[1],large[1])
            self.assertTrue(set(small[0])<=set(large[0]))
            self.assertFalse(set(review)&set(large[0]+large[1]))
            self.assertFalse(set(large[0])&set(large[1]))
            for rows in large:
                self.assertEqual({x[0] for x,_ in rows},prefixes)
                self.assertEqual(sum(y for _,y in rows),len(rows)//2)

    def test_fit_vocabulary_excludes_validation_and_rejects_overlap(self):
        fit=[(f"good wonderful {i}",1) for i in range(8)]+[(f"bad awful {i}",0) for i in range(8)]
        val=[("good unicornq",1),("bad specialq",0)]
        with threadpool_limits(limits=1):
            model,_,_=validate_fit(fit,val)
            vocab=model.steps[0][1].vocabulary_
            self.assertFalse(any("q" in k for k in vocab))
            with self.assertRaisesRegex(ValueError,"separate partitions"):
                evaluate(fit,val,[("good wonderful 0",1)])
