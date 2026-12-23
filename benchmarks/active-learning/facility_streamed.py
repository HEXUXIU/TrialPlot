"""Trade the quadratic distance table for deterministic on-demand distance rows."""
import hashlib
import json
from time import perf_counter_ns

import numpy as np
from sklearn.datasets import load_digits, load_wine, load_breast_cancer
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from facility_lazy import lazy_batch, BLOCK
from native_first_batch_centers import centers
from native_first_batch_fit import SEEDS


class RowDistances:
    """Canonical row arithmetic, independent of the requested batch shape.

    Direct coordinate differences avoid the cancellation of subtracting
    squared norms. Only a row's difference matrix is kept at a time.
    """
    def __init__(self,x):
        self.x=np.asarray(x,dtype=np.float64,order="C")
        self.rows_computed=0

    def __len__(self):
        return len(self.x)

    def _row(self,i):
        delta=self.x-self.x[i]
        self.rows_computed+=1
        return np.sqrt(np.einsum("ij,ij->i",delta,delta))

    def __getitem__(self,rows):
        if np.isscalar(rows):
            return self._row(rows)
        # The lazy search requests <= BLOCK candidates at once, except
        # for the already acquired rows (10 or 20 in this benchmark).
        out=np.empty((len(rows),len(self)),dtype=np.float64)
        for k,i in enumerate(rows):
            out[k]=self._row(i)
        return out


def benchmark():
    results={}
    with threadpool_limits(limits=1):
        for name,loader in (("digits",load_digits),("wine",load_wine),
                            ("breast_cancer",load_breast_cancer)):
            x,y=loader(return_X_y=True)
            pool,_=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=43)
            x=StandardScaler().fit_transform(x[pool])
            n=len(x)
            d=RowDistances(x)
            t=perf_counter_ns()
            dense=d[np.arange(n)]
            prepare_ns=perf_counter_ns()-t
            old=pairwise_distances(x,metric="euclidean")
            delta=float(np.max(np.abs(dense-old)))
            samples=[]
            h=hashlib.sha256()
            for seed in SEEDS[:16]:
                initial=centers(x,10,seed)
                remain=np.setdiff1d(np.arange(n),initial)
                old_remain=remain.copy()
                for b in (10,20):
                    def stored():
                        t=perf_counter_ns()
                        p,scans=lazy_batch(dense,remain,b)
                        return p,scans,perf_counter_ns()-t
                    def streamed():
                        start=d.rows_computed
                        t=perf_counter_ns()
                        p,scans=lazy_batch(d,remain,b)
                        return p,scans,d.rows_computed-start,perf_counter_ns()-t
                    if seed%2:
                        p,scans,count,ts=streamed()
                        q,base,td=stored()
                    else:
                        q,base,td=stored()
                        p,scans,count,ts=streamed()
                    np.testing.assert_array_equal(p,q)
                    assert scans==base
                    prev,_=lazy_batch(old,old_remain,b)
                    h.update(p.astype("<i8").tobytes())
                    samples.append([int(seed),b,int(scans),int(count),int(np.count_nonzero(p!=prev)),td,ts])
                    remain=np.setdiff1d(remain,p)
                    old_remain=np.setdiff1d(old_remain,prev)
            results[name]={"pool_size":n,"dimensions":x.shape[1],"distance_table_bytes":dense.nbytes,
                           "max_distance_delta_vs_previous":delta,"dense_precompute_ns":prepare_ns,
                           "max_candidate_block_bytes":BLOCK*n*8,"difference_scratch_bytes":x.nbytes,
                           "choice_sha256":h.hexdigest(),"samples":samples}
    return {"scope":"distance_row_storage_tradeoff_canonical_arithmetic",
            "columns":["seed","batch","candidate_scans","computed_distance_rows",
                       "different_positions_vs_previous_kernel","stored_ns","streamed_ns"],"results":results}


if __name__=="__main__":
    print(json.dumps(benchmark(),separators=(",",":")))
