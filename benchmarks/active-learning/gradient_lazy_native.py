"""Explicitly built, local compiled research sampler; not a product dependency."""
import ctypes
from copy import deepcopy
from pathlib import Path

import numpy as np


class NativeSampler:
    def __init__(self, library):
        self.library = ctypes.CDLL(str(Path(library).resolve()))
        self.call = self.library.tp_lazy
        p = ctypes.c_void_p
        s = ctypes.c_size_t
        self.call.argtypes = [p,p,s,s,s,s,s,p,s,p,p]
        self.call.restype = ctypes.c_int

    def select(self, z, r, n, rng, max_rejections=32):
        z, r = (np.ascontiguousarray(a, dtype=np.float64) for a in (z,r))
        if (z.ndim!=2 or r.ndim!=2 or len(z)!=len(r) or
                not 1<=n<=len(z)<=1000000 or not 1<=max_rejections<=1024 or
                not 1<=z.shape[1]<=4096 or not 1<=r.shape[1]<=4096 or
                not np.isfinite(z).all() or not np.isfinite(r).all()):
            raise ValueError("invalid native sampler input")
        # One draw may reject at most max_rejections times, then refresh.
        # Each proposal can consume two uniforms. Use a bounded local tape.
        tape_length = 2*(max_rejections+1)*n
        if tape_length > 1_000_000:
            raise ValueError("native sampler random tape exceeds research bound")
        tape = deepcopy(rng).random(tape_length)
        chosen = np.empty(n,dtype=np.int64)
        stats = np.zeros(5,dtype=np.uint64)
        status = self.call(z.ctypes.data,r.ctypes.data,len(z),z.shape[1],r.shape[1],
                           n,max_rejections,tape.ctypes.data,len(tape),chosen.ctypes.data,
                           stats.ctypes.data)
        if status:
            raise ArithmeticError("native sampler refused invalid numeric or sampling state")
        rng.random(int(stats[4]))   # commit only consumed uniforms
        return chosen, dict(zip(("distance_entries","proposals","rejections","refreshes","uniforms"),
                                map(int,stats)))
