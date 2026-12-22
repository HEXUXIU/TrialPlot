"""Development-only abstention for one bounded two-feature logistic model."""
from fractions import Fraction
import json
import math

from portable_linear_probe import probe


def guarded_answer(spec, point):
    """A label or None, for the explicitly bounded binary64 arithmetic model."""
    if not (len(point) == len(spec["center"]) == len(spec["scale"]) == len(spec["weight"]) == 2
            and all(math.isfinite(v) and abs(v) <= 128 for v in (*point, *spec["center"], spec["bias"]))
            and all(2**-7 <= s <= 128 for s in spec["scale"])
            and all(abs(w) <= 128 for w in spec["weight"])):
        return None
    # Real affine score of the binary64 inputs and coefficients, exactly.
    terms = [Fraction(w) * (Fraction(x) - Fraction(c)) / Fraction(s)
             for w, x, c, s in zip(spec["weight"], point, spec["center"], spec["scale"], strict=True)]
    terms.append(Fraction(spec["bias"]))
    score = sum(terms)
    # Each term traverses at most five rounded steps: subtract, divide,
    # multiply, dot add, intercept add. (1+u)^5-1 < 6u, and the analogous
    # lower error is smaller. A fused multiply-add only removes a rounding.
    # For subnormals add a conservative absolute allowance: at most six
    # rounding sites; the reciprocal scale and weight can each amplify
    # an absolute error by at most 128, with later rounding adding <2x.
    # 2**20 subnormal steps is larger than 6 * 128 * 128 * 2.
    radius = 6 * Fraction(1, 2**53) * sum(map(abs, terms)) + Fraction(1, 2**1054)
    if abs(score) <= radius:
        return None
    return spec["labels"][int(score > 0)]


if __name__ == "__main__":
    print(json.dumps(probe(guard=guarded_answer), indent=2))
