"""Separate candidate count and seeded sampling in writer-development acquisition."""
import argparse
import json
from pathlib import Path

import numpy as np

from gradient_logdet_dev import gradient_parts, gradient_select
from pendigits_gradient_dev import run as replay

METHODS = tuple(f"{mode}_{cap}" for mode in ("spread", "badge")
                for cap in ("4", "16", "full"))


def select(method, model, x, n, rng):
    if method not in METHODS:
        raise ValueError("unknown factorial policy")
    if model is None:
        return rng.choice(len(x), n, replace=False), 0
    mode, cap = method.split("_")
    p = model.predict_proba(x)
    entropy = -np.sum(p*np.log(np.maximum(p, 1e-300)), axis=1)
    ranked = np.argsort(-entropy, kind="stable")
    candidates = ranked if cap == "full" else ranked[:min(int(cap)*n, len(x))]
    z = model.named_steps["standardscaler"].transform(x)
    g, r = gradient_parts(z[candidates], p[candidates])
    picked = gradient_select(g, r, n, mode, rng)
    return candidates[picked], (n-1)*len(candidates)


def run(archive):
    return replay(archive, methods=METHODS, select=select)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(run(parser.parse_args().archive), sort_keys=True, separators=(",", ":")))
