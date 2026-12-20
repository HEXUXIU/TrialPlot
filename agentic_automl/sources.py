"""Static data manifest: only explicitly enabled, pinned public sources."""
from hashlib import sha256
from urllib.request import Request, HTTPRedirectHandler, build_opener
import numpy as np


SEEDS_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00236/seeds_dataset.txt"
SEEDS_SHA256 = "1f3f83c0d8485ae9148061389d19628607e3f5660e3d6f40ec9102fb398bb12f"
SEEDS_CITATION = {
    "type": "pinned public catalog snapshot", "key": "uci_seeds", "url": SEEDS_URL,
    "raw_sha256": SEEDS_SHA256, "license": "CC BY 4.0", "citation": "Charytanowicz et al. (2010), doi:10.24432/C5H30K",
}


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def acquire_seeds():
    req = Request(SEEDS_URL, headers={"User-Agent": "agentic-automl/0.4"})
    with build_opener(NoRedirects()).open(req, timeout=15) as response:
        raw = response.read(16_385)
    if len(raw) > 16_384 or sha256(raw).hexdigest() != SEEDS_SHA256:
        raise ValueError("public dataset does not match its pinned checksum")
    rows = [row.split() for row in raw.decode("ascii").splitlines() if row.strip()]
    if len(rows) != 210 or not all(len(row) == 8 for row in rows):
        raise ValueError("public dataset has an unexpected schema")
    cols = ["area", "perimeter", "compactness", "kernel_length", "kernel_width",
            "asymmetry", "groove_length"]
    return np.asarray([row[:-1] for row in rows], dtype=float), np.asarray([row[-1] for row in rows]), cols
