"""Distribution-preserving lazy D² sampling in exact arithmetic (research only)."""
from dataclasses import dataclass

import numpy as np

from gradient_logdet_dev import gram_column


class SumTree:
    """Nonnegative weights; recompute each parent rather than subtract deltas."""
    def __init__(self, weights):
        self.size = len(weights)
        self.base = 1 << (self.size-1).bit_length()
        self.tree = np.zeros(2*self.base)
        self.tree[self.base:self.base+self.size] = weights
        start = self.base//2
        while start:
            self.tree[start:2*start] = self.tree[2*start:4*start:2] + self.tree[2*start+1:4*start:2]
            start //= 2

    @property
    def total(self):
        return self.tree[1]

    def get(self, index):
        return self.tree[self.base+index]

    def set(self, index, weight):
        i = self.base+index
        self.tree[i] = weight
        while i > 1:
            i //= 2
            self.tree[i] = self.tree[2*i] + self.tree[2*i+1]

    def draw(self, rng):
        if not np.isfinite(self.total) or self.total <= 0:
            raise ValueError("invalid envelope total")
        u = min(rng.random()*self.total, np.nextafter(self.total, 0))
        i = 1
        while i < self.base:
            i *= 2
            left = self.tree[i]
            if u >= left:
                u -= left
                i += 1
        index = i-self.base
        if index >= self.size or self.get(index) <= 0:
            raise ArithmeticError("rounding reached an empty envelope leaf")
        return index


@dataclass
class Work:
    distance_entries: int = 0
    proposals: int = 0
    rejections: int = 0
    refreshes: int = 0


def lazy_select(z, r, n, rng, max_rejections=32):
    """Full-pool D² law in real arithmetic, not same seed path as eager."""
    if not 1 <= n <= len(z) or len(z) != len(r) or max_rejections < 1:
        raise ValueError("invalid sampler dimensions")
    diag = np.einsum("ij,ij->i", z, z)*np.einsum("ij,ij->i", r, r)
    if not np.isfinite(diag).all():
        raise ValueError("nonfinite gradient norm")
    initial = int(diag.argmax())
    chosen = [initial]
    work = Work()
    if n == 1:
        return np.asarray(chosen), work
    selected = np.zeros(len(z), dtype=bool)
    selected[initial] = True
    bounds = np.maximum(diag+diag[initial]-2*gram_column(z, r, initial), 0.)
    if not np.isfinite(bounds).all():
        raise ValueError("nonfinite gradient distance")
    work.distance_entries += len(z)
    bounds[initial] = 0
    tree = SumTree(bounds)
    seen = np.ones(len(z), dtype=int)

    while len(chosen) < n:
        rejected = 0
        while True:
            if tree.total == 0:
                j = int(rng.choice(np.flatnonzero(~selected)))
                break
            # Refresh the complete envelope if rejection becomes expensive.
            # At most one full refresh per draw: all bounds then current.
            if rejected >= max_rejections:
                active = np.flatnonzero(~selected)
                bounds = np.zeros(len(z))
                bounds[active] = [tree.get(i) for i in active]
                for step, c in enumerate(chosen):
                    idx = active[seen[active] <= step]
                    if len(idx):
                        cross = (z[idx]@z[c])*(r[idx]@r[c])
                        dist = np.maximum(diag[idx]+diag[c]-2*cross, 0.)
                        if not np.isfinite(dist).all():
                            raise ValueError("nonfinite gradient distance")
                        bounds[idx] = np.minimum(bounds[idx], dist)
                        work.distance_entries += len(idx)
                tree = SumTree(bounds)
                seen[active] = len(chosen)
                work.refreshes += 1
                rejected = 0
                continue
            j = tree.draw(rng)
            if selected[j]:
                raise AssertionError("selected leaf has nonzero envelope")
            upper = tree.get(j)
            missing = chosen[seen[j]:]
            current = upper
            if missing:
                cross = (z[missing]@z[j])*(r[missing]@r[j])
                dist = np.maximum(diag[missing]+diag[j]-2*cross, 0.)
                if not np.isfinite(dist).all():
                    raise ValueError("nonfinite gradient distance")
                current = min(upper, float(dist.min()))
                work.distance_entries += len(missing)
                tree.set(j, current)
                seen[j] = len(chosen)
            work.proposals += 1
            if current == upper or rng.random() < current/upper:
                break
            work.rejections += 1
            rejected += 1
        selected[j] = True
        tree.set(j, 0.)
        chosen.append(j)
    return np.asarray(chosen), work
