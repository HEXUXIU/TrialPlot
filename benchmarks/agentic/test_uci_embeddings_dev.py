import unittest
from unittest.mock import patch
import numpy as np

from uci_embeddings_dev import DIM,parse_vectors,top,embed


def vec(i):
    a=[0.0]*DIM
    a[i]=2.0
    return a


class UciEmbeddingTests(unittest.TestCase):
    def test_response_indices_and_cosine_rank(self):
        v=parse_vectors({"data":[{"index":1,"embedding":vec(1)},
                                 {"index":0,"embedding":vec(0)}]},2)
        np.testing.assert_array_equal(v[0,:2],[1,0])
        np.testing.assert_array_equal(v[1,:2],[0,1])
        rows=[{"id":4,"name":"first"},{"id":2,"name":"second"}]
        self.assertEqual([r["id"] for r in top(v,v[0],rows)],[4,2])
        # Exact tie has a stable ID order, independent of the source order.
        self.assertEqual([r["id"] for r in top(v,np.zeros(DIM),rows)],[2,4])

    def test_bad_batch_fails_closed(self):
        for data in (
            [{"index":0,"embedding":vec(0)},{"index":0,"embedding":vec(1)}],
            [{"index":True,"embedding":vec(0)},{"index":1,"embedding":vec(1)}],
            [{"index":0,"embedding":[0.0]*DIM},{"index":1,"embedding":vec(1)}],
            [{"index":0,"embedding":[float("nan")]*DIM},{"index":1,"embedding":vec(1)}],
            [{"index":0,"embedding":[True]*DIM},{"index":1,"embedding":vec(1)}],
            [{"index":0,"embedding":[1.0]},{"index":1,"embedding":vec(1)}],
            [{"index":0,"embedding":vec(0)}],
        ):
            with self.subTest(data_type=len(data)),self.assertRaises(ValueError):
                parse_vectors({"data":data},2)

    def test_bounded_batches_preserve_sequence(self):
        values=[f"record {i}" for i in range(70)]
        observed=[]
        def reply(port,key,endpoint,body):
            self.assertEqual((port,key,endpoint),(12345,"local","/v1/embeddings"))
            items=body["input"]
            self.assertLessEqual(len(items),32)
            observed.extend(items)
            return {"data":[{"index":i,"embedding":vec(int(v.split()[-1]))} for i,v in enumerate(items)]}
        with patch("agentic_automl.semantic_backend.request",side_effect=reply):
            got=embed(12345,"local",values)
        self.assertEqual(observed,values)
        np.testing.assert_array_equal(got[:,:70],np.eye(70))
