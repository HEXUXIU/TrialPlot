"""Select one observed record per fitted cluster, using measurements only."""
MAX_REPRESENTATIVES=200


def enough_distinct(scaled,budget):
    import numpy as np
    # A short prefix can certify the lower bound. Rejection always
    # requires examining the full pool.
    if len(scaled)>2*budget and len(np.unique(scaled[:2*budget],axis=0))>=budget:
        return True
    return len(np.unique(scaled,axis=0))>=budget


def cluster_representatives(scaled, budget, seed):
    import numpy as np
    from sklearn.cluster import KMeans
    if not 1<=budget<=min(MAX_REPRESENTATIVES,len(scaled)):
        raise ValueError("representative selection supports 1–200 records within the training pool")
    if not np.isfinite(scaled).all() or not enough_distinct(scaled,budget):
        raise ValueError("not enough distinct comparable measurements for this representative batch")
    km=KMeans(n_clusters=budget,n_init=1,max_iter=100,random_state=seed)
    assigned=km.fit_predict(scaled)
    selected=[]
    for group in range(budget):
        members=np.flatnonzero(assigned==group)
        if not len(members):
            raise ValueError("could not find a separate representative for every requested answer")
        delta=scaled[members]-km.cluster_centers_[group]
        distance=np.einsum("ij,ij->i",delta,delta)
        if not np.isfinite(distance).all():
            raise ValueError("measurements cannot be safely compared; review their units")
        selected.append(members[distance.argmin()])
    return selected


def representative_training_rows(x, pool, budget, seed):
    """Only training-pool predictors enter scaling and clustering."""
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    if not 1<=budget<=min(MAX_REPRESENTATIVES,len(pool)):
        raise ValueError("representative acquisition supports at most 200 training answers")
    order=np.random.default_rng(seed).permutation(len(pool))
    rows=np.asarray(pool,dtype=np.intp)[order]
    try:
        with np.errstate(over="raise",invalid="raise",divide="raise"):
            scaled=StandardScaler().fit_transform(x[rows])
            chosen=cluster_representatives(scaled,budget,seed)
    except FloatingPointError:
        raise ValueError("measurements are too large to safely compare; review their units") from None
    return sorted(rows[chosen].tolist())
