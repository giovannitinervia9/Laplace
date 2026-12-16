"""Reference values for laplace::math::matrix_power and matrix_power_dk
(include/laplace/math/matrix_power.hpp) to order 6.

Usage (from the repository root):  python -I tools/reference/math_matrix_power.py

Files in tests/data/reference/:
  math_matrix_power_points.csv  case,p,d,k,a
      One row per packed lower-triangle entry k of each case's symmetric
      positive definite matrix A (p x p); d and a are written as float.hex
      of the IEEE-754 doubles. Case numbers run over (p, class, d) in that
      nesting order from 0 (90 cases total).
  math_matrix_power.csv  case,order,t0,t1,t2,t3,t4,t5,out,hi,lo
      One row per (case, tuple, output entry); unused t columns are -1;
      hi is the nearest double to the reference value and lo is the nearest
      double to the remainder (float.hex).

Definition (independent of the C++ Taylor arithmetic):
  For symmetric positive definite A = Q diag(E) Q^T (mp.eigsy at 1000 bits)
  and real exponent d, F(A) = A^(-d) = Q diag(E_i^(-d)) Q^T, returned as
  its packed lower triangle. Moving packed coordinate k = (i, j) moves A_ij
  and, when i != j, A_ji as well.

Method:
  Order 0 is F(A) evaluated directly at the double matrix A and double d
  at 1000-bit precision. Orders 1 to 6 use mixed central differences (stencil)
  at 1000-bit precision with step h = 2^-100, repeated with h = 2^-110; the
  script stops with an error if the two disagree by more than 10^-30 times
  (1 + max entry of that tuple), or if any eigenvalue is <= 0.
"""
import itertools
import math
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mpmath as mp

ROOT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference"
OUT_POINTS = ROOT / "math_matrix_power_points.csv"
OUT = ROOT / "math_matrix_power.csv"

KMAX = 6
FD_PREC = 1000  # 600 bits leaves < 50 bits at order 5-6 (H2^5 = 2^-550, H2^6 = 2^-660)
H1 = mp.mpf(2) ** -100
H2 = mp.mpf(2) ** -110
TOL = mp.mpf(10) ** -30

PS = (2, 3, 4)
CLASSES = ("separated", "gap4", "gap8", "gap12", "diag_equal", "scalar")
DS = (1.0, 0.5, 0.37, -0.5, 2.5)
BASE_LAM = (mp.mpf("1.0"), mp.mpf("2.5"), mp.mpf("6.25"), mp.mpf("15.625"))
GAP_VALS = {"gap4": mp.mpf("1e-4"), "gap8": mp.mpf("1e-8"), "gap12": mp.mpf("1e-12")}
DIAG_EQUAL_LAM = (2.0, 2.0, 5.0, 9.0)


def packed(i, j):
    return i * (i + 1) // 2 + j


def hex_pair(v):
    if v == 0:
        return "0x0.0p+0", "0x0.0p+0"
    hi = float(v)
    lo = float(v - mp.mpf(hi))
    return float.hex(hi), float.hex(lo)


def random_orthogonal(p, rng):
    """Orthogonal p x p matrix at current mp precision via modified Gram-Schmidt QR."""
    cols = [[mp.mpf(rng.gauss(0.0, 1.0)) for _ in range(p)] for _ in range(p)]
    q = []
    for j in range(p):
        v = list(cols[j])
        for u in q:
            dot = sum(a * b for a, b in zip(v, u))
            v = [a - dot * b for a, b in zip(v, u)]
        nrm = mp.sqrt(sum(a * a for a in v))
        q.append([a / nrm for a in v])
    Q = mp.matrix(p, p)
    for i in range(p):
        for j in range(p):
            Q[i, j] = q[j][i]
    return Q


def make_matrix(p, cls, rng):
    """Build the packed lower triangle of A as IEEE-754 doubles."""
    n = p * (p + 1) // 2
    if cls == "diag_equal":
        a = [0.0] * n
        for i in range(p):
            a[packed(i, i)] = DIAG_EQUAL_LAM[i]
        return a
    if cls == "scalar":
        a = [0.0] * n
        for i in range(p):
            a[packed(i, i)] = 3.0
        return a
    lam = list(BASE_LAM[:p])
    if cls in GAP_VALS:
        lam[1] = lam[0] * (1 + GAP_VALS[cls])
    Q = random_orthogonal(p, rng)
    A = Q * mp.diag(lam) * Q.T
    return [float(A[i, j]) for i in range(p) for j in range(i + 1)]


def tuples_for(p, cls, d, rng):
    """Sorted coordinate tuples for one (p, cls, d) case."""
    n = p * (p + 1) // 2
    out = []
    # Order 1: all n
    out += [(k,) for k in range(n)]
    # Order 2: all sorted pairs for p <= 3; pure + 12 mixed for p == 4
    all2 = list(itertools.combinations_with_replacement(range(n), 2))
    if p <= 3:
        out += all2
    else:
        pure2 = [t for t in all2 if t[0] == t[-1]]
        mixed2 = [t for t in all2 if t[0] != t[-1]]
        rng.shuffle(mixed2)
        out += pure2 + sorted(mixed2[:12])
    # Orders 3 and 4: every pure tuple and 6 mixed sorted tuples
    for k in (3, 4):
        allk = list(itertools.combinations_with_replacement(range(n), k))
        purek = [t for t in allk if t[0] == t[-1]]
        mixedk = [t for t in allk if t[0] != t[-1]]
        rng.shuffle(mixedk)
        out += purek + sorted(mixedk[:6])
    # Orders 5 and 6: only for p == 3, classes separated and gap8, d in {0.37, -0.5}
    if p == 3 and cls in ("separated", "gap8") and d in (0.37, -0.5):
        for k in (5, 6):
            allk = list(itertools.combinations_with_replacement(range(n), k))
            purek = [t for t in allk if t[0] == t[-1]]
            mixedk = [t for t in allk if t[0] != t[-1]]
            rng.shuffle(mixedk)
            out += purek + sorted(mixedk[:3])
    return out


def sym_of(p, x):
    M = mp.matrix(p, p)
    for i in range(p):
        for j in range(i + 1):
            M[i, j] = M[j, i] = x[packed(i, j)]
    return M


def matrix_power_mp(p, d_mp, x):
    """F(A) = A^(-d) from the spectral definition at current mp precision."""
    M = sym_of(p, x)
    E, Q = mp.eigsy(M)
    for i in range(p):
        if E[i] <= 0:
            raise SystemExit(f"non-positive eigenvalue encountered (p={p}): {mp.nstr(E[i], 10)}")
    lam_pow = [mp.power(E[i], -d_mp) for i in range(p)]
    F = Q * mp.diag(lam_pow) * Q.T
    return [F[i, j] for i in range(p) for j in range(i + 1)]


def stencil(f, x0, t, h, cache):
    """Mixed central difference of f along the tuple t at x0 (vector outputs)."""
    vars_ = sorted(set(t))
    mult = [t.count(v) for v in vars_]
    acc = None
    for ks in itertools.product(*[range(m + 1) for m in mult]):
        coef = 1
        x = list(x0)
        key = []
        for v, m, k in zip(vars_, mult, ks):
            coef *= (-1) ** k * math.comb(m, k)
            off = m - 2 * k  # offset (m/2 - k) h, in units of h/2
            x[v] = x[v] + off * h / 2
            key.append((v, off))
        key = tuple(key)
        if key not in cache:
            cache[key] = f(x)
        val = cache[key]
        acc = [coef * y for y in val] if acc is None else [a + coef * y for a, y in zip(acc, val)]
    return [a / h ** len(t) for a in acc]


def emit(case_id, order, t, vals):
    tt = list(t) + [-1] * (KMAX - len(t))
    ts = ",".join(str(x) for x in tt)
    out = []
    for e, v in enumerate(vals):
        hi, lo = hex_pair(mp.mpf(v))
        out.append(f"{case_id},{order},{ts},{e},{hi},{lo}")
    return out


def case_task(args):
    case_id, p, cls, d, a_floats, seed = args
    mp.mp.prec = FD_PREC
    rng = random.Random(seed)
    x0 = [mp.mpf(v) for v in a_floats]
    d_mp = mp.mpf(d)

    def f(x):
        return matrix_power_mp(p, d_mp, x)

    val0 = f(x0)
    rows = emit(case_id, 0, (), val0)
    worst = mp.mpf(0)
    c1, c2 = {}, {}
    for t in tuples_for(p, cls, d, rng):
        d1 = stencil(f, x0, t, H1, c1)
        d2 = stencil(f, x0, t, H2, c2)
        scale = 1 + max(abs(y) for y in d1)
        dev = max(abs(y - z) for y, z in zip(d1, d2)) / scale
        worst = max(worst, dev)
        if dev > TOL:
            raise SystemExit(
                f"h-check failed: case {case_id} p {p} class {cls} d {d} tuple {t}: {mp.nstr(dev, 5)}"
            )
        rows += emit(case_id, len(t), t, d1)
    return rows, worst


def main():
    t0 = time.time()
    mp.mp.prec = 600
    mat_rng = random.Random(20261216)

    prows = []
    jobs_by_p = {p: [] for p in PS}
    case_id = 0
    for p in PS:
        for cls in CLASSES:
            a_floats = make_matrix(p, cls, mat_rng)
            for d in DS:
                d_hex = float.hex(d)
                for k, a_val in enumerate(a_floats):
                    prows.append(f"{case_id},{p},{d_hex},{k},{float.hex(a_val)}")
                jobs_by_p[p].append((case_id, p, cls, d, a_floats, 10000 + case_id))
                case_id += 1

    rows = []
    worst = mp.mpf(0)
    with ProcessPoolExecutor(max_workers=8) as ex:
        for p in PS:
            tp = time.time()
            for r, w in ex.map(case_task, jobs_by_p[p]):
                rows += r
                worst = max(worst, w)
            print(f"p = {p}: {len(jobs_by_p[p])} cases done in {time.time() - tp:.1f} s")
            sys.stdout.flush()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_POINTS, "w", encoding="utf-8", newline="\n") as f:
        f.write("case,p,d,k,a\n")
        f.write("\n".join(prows) + "\n")
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("case,order,t0,t1,t2,t3,t4,t5,out,hi,lo\n")
        f.write("\n".join(rows) + "\n")

    print(f"cases: {case_id}, points: {len(prows)}, rows: {len(rows)}")
    print(f"worst h-check disagreement (relative to 1 + max entry): {mp.nstr(worst, 5)}")
    print(f"run time: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
