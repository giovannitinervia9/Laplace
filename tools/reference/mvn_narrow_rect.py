"""mpmath references for the narrow multivariate normal box (include/laplace/math/mvn_narrow_rect.hpp).

Run with python -I from the repository root. Writes tests/data/reference/mvn_narrow_rect.csv
with the same columns as mvnormal_near_singular.csv; --quick computes the first 4 cases and
writes nothing.
"""
import importlib.util
import math
import multiprocessing
import os
import sys
import time

_DIR = os.path.dirname(os.path.abspath(__file__))
_SPEC = importlib.util.spec_from_file_location(
    "mvnormal_near_singular", os.path.join(_DIR, "mvnormal_near_singular.py")
)
_NS = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_NS)
_ORIG_FACTOR = _NS.factor


def _factor_wrapper(k, r):
    if k == 1:
        return [_NS.mp.mpf(1) / 2]
    return _ORIG_FACTOR(k, r)


_NS.factor = _factor_wrapper

INF = float("inf")
OUT = "tests/data/reference/mvn_narrow_rect.csv"
HEADER = "k,r21,r31,r32,lo[3],hi[3],hi,lo,d[285]\n"


def _compute_row(case):
    return _NS.row(case)


def _cond_sd(k, r):
    """Conditional standard deviations 1 / sqrt(Q_ii), Q = R^-1, in double."""
    if k == 1:
        return [1.0]
    if k == 2:
        q = 1.0 / (1.0 - r[0] * r[0])
        s = 1.0 / math.sqrt(q)
        return [s, s]
    r21, r31, r32 = r
    det = 1.0 - r21 * r21 - r31 * r31 - r32 * r32 + 2.0 * r21 * r31 * r32
    q00 = (1.0 - r32 * r32) / det
    q11 = (1.0 - r31 * r31) / det
    q22 = (1.0 - r21 * r21) / det
    return [1.0 / math.sqrt(q00), 1.0 / math.sqrt(q11), 1.0 / math.sqrt(q22)]


def _base_lower(k, z):
    if z == 0:
        return [0.0, -0.1, 0.05][:k]
    return [z * s for s in (1.0, 0.9, 1.05)[:k]]


def narrow_cases():
    structures = [
        (1, []),
        (2, [0.6]),
        (2, [-0.6]),
        (2, [0.95]),
        (2, [0.99]),
        (3, [0.4, 0.4, 0.4]),
        (3, [0.6, -0.5, -0.4]),
        (3, [0.95, 0.95, 0.95]),
        (3, [0.99, 0.99, 0.99]),
    ]
    cases = []
    for k, r in structures:
        sd = _cond_sd(k, r)
        for H in (0.01, 1.0, 2.9, 3.1):
            for z in (0.0, 3.0, -6.0):
                lo = _base_lower(k, z)
                hi = [lo[i] + H * sd[i] for i in range(k)]
                cases.append(("P", k, r, lo, hi))
        if k >= 2:
            for H in (1.0, 2.9):
                for z in (0.0, 3.0):
                    base_lo = _base_lower(k, z)
                    base_hi = [base_lo[i] + H * sd[i] for i in range(k)]
                    hi_last = list(base_hi)
                    hi_last[k - 1] = INF
                    cases.append(("P", k, r, list(base_lo), hi_last))
                    lo_first = list(base_lo)
                    hi_first = list(base_hi)
                    lo_first[0] = -INF
                    hi_first[0] = base_lo[0]
                    cases.append(("P", k, r, lo_first, hi_first))
    return cases


if __name__ == "__main__":
    quick = "--quick" in sys.argv[1:]
    cases = narrow_cases()
    if quick:
        cases = cases[:4]
    total = len(cases)
    t0 = time.monotonic()
    with multiprocessing.Pool(16) as pool:
        if quick:
            for i, _ in enumerate(pool.imap(_compute_row, cases), 1):
                if i % 20 == 0 or i == total:
                    print(i, total, f"{time.monotonic() - t0:.1f}s", flush=True)
        else:
            with open(OUT, "w", newline="\n") as f:
                f.write(HEADER)
                for i, line in enumerate(pool.imap(_compute_row, cases), 1):
                    f.write(line + "\n")
                    if i % 20 == 0 or i == total:
                        print(i, total, f"{time.monotonic() - t0:.1f}s", flush=True)
