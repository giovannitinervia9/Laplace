"""Reference values for the partial-autocorrelation bijector (pacf_ar_bijector;
include/laplace/bijector/pacf_ar.hpp) and its derivatives to order 6.

Usage (from the repository root):  python -I tools/reference/bijector_pacf_ar.py

Files in tests/data/reference/:
  bijector_pacf_ar_points.csv  dim,point,side,index,value
      side 0: the free vector y of the point; side 1: the constrained vector xi,
      the double nearest to h(y) computed at EXACT_PREC.
  bijector_pacf_ar.csv  dim,point,direction,quantity,order,t0,...,t5,out,hi,lo
      direction 0 inverse (at y), 1 forward (at the stored double xi);
      quantity 0 the map, 1 the log-Jacobian; t0..t5 the sorted tuple (-1 beyond
      the order); out the output entry (0 for the log-Jacobian). hi is the
      nearest double to the value, lo the nearest double to the remainder
      (float.hex).

Definitions (independent of the C++ formulas):
  inverse       r_a = tanh(y_a); Durbin-Levinson recursion c_{0,0} = r_0,
                c_{a,a} = r_a, c_{a,j} = c_{a-1,j} - r_a c_{a-1,a-1-j} (j < a),
                xi_j = c_{q-1,j}.
  inverse lj    symbolic Jacobian J_r = d xi / d r of the recursion in symbols
                r_a, its determinant J_r.det(), then log|det J_r| +
                sum_a log(1 - r_a^2) with r_a = tanh(y_a) substituted.
  forward       step-down recursion in mpmath from c_{q-1,j} = xi_j:
                r_a = c_{a,a}, d_a = (1 - r_a)(1 + r_a),
                c_{a-1,j} = (c_{a,j} + r_a c_{a,a-1-j}) / d_a (j < a),
                r_0 = c_{0,0}, y_a = atanh(r_a).
  forward lj    minus the inverse log-Jacobian definition above evaluated at
                y = g(xi).

Method. Inverse direction: exact SymPy derivatives of the definitions above,
evaluated by mpmath at 300 bits. Forward direction: mixed central differences
of the definitions at 1200 bits, step h = 2^-130, repeated with h = 2^-140;
the run stops if the two differ by more than 1e-40 times (1 + the largest
entry of that tuple and quantity). Tuples: all of orders 1 and 2; for orders
3..6 every pure tuple and up to 24 mixed ones drawn at random (seeded).
"""
import itertools
import math
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mpmath as mp
import sympy as sp

ROOT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference"
OUT_POINTS = ROOT / "bijector_pacf_ar_points.csv"
OUT = ROOT / "bijector_pacf_ar.csv"
KMAX = 6
MIXED = 24
EXACT_PREC = 300
FD_PREC = 1200
H1 = mp.mpf(2) ** -130
H2 = mp.mpf(2) ** -140
TOL = mp.mpf(10) ** -40


def hex_pair(v):
    if v == 0:
        return "0x0.0p+0", "0x0.0p+0"
    hi = float(v)
    lo = float(v - mp.mpf(hi))
    return float.hex(hi), float.hex(lo)


def tuples_for(n, rng, mixed=MIXED):
    """Sorted tuples per order: all for orders 1-2, pure + a sample beyond."""
    out = []
    for k in range(1, KMAX + 1):
        allt = list(itertools.combinations_with_replacement(range(n), k))
        if k <= 2:
            out += allt
            continue
        pure = [t for t in allt if t[0] == t[-1]]
        mixed_t = [t for t in allt if t[0] != t[-1]]
        rng.shuffle(mixed_t)
        out += pure + sorted(mixed_t[:mixed])
    return out


# ------------------------------------------------------------ symbolic map
def sym_pacf_ar(q):
    ys = list(sp.symbols(f"y0:{q}", real=True))
    rs = list(sp.symbols(f"r0:{q}", real=True))
    c = [rs[0]]
    for a in range(1, q):
        ra = rs[a]
        c = [c[j] - ra * c[a - 1 - j] for j in range(a)] + [ra]
    J_r = sp.Matrix([[sp.diff(xi_j, r_a) for r_a in rs] for xi_j in c])
    det_r = J_r.det()
    # det J_r > 0 on (-1, 1)^q (det J_r(0) = 1 and r -> xi is a diffeomorphism)
    sub = {ra: sp.tanh(ya) for ra, ya in zip(rs, ys)}
    xis = [e.subs(sub) for e in c]
    lj = (sp.log(det_r) + sum(sp.log(1 - ra ** 2) for ra in rs)).subs(sub)
    return ys, xis, lj


def emit(dim, pt, direction, q, order, t, vals):
    tt = list(t) + [-1] * (KMAX - len(t))
    ts = ",".join(str(x) for x in tt)
    out = []
    for e, v in enumerate(vals):
        hi, lo = hex_pair(mp.mpf(v))
        out.append(f"{dim},{pt},{direction},{q},{order},{ts},{e},{hi},{lo}")
    return out


def exact_rows(dim, pt, ypt, rng):
    """Inverse direction: exact derivatives of the symbolic definitions."""
    ys, xis, lj = sym_pacf_ar(dim)
    tups = tuples_for(dim, rng)
    rows = []
    for q, exprs in ((0, xis), (1, [lj])):
        memo = {(): exprs}

        def deriv(t):
            if t not in memo:
                prev = deriv(t[:-1])
                v = ys[t[-1]]
                if q == 1:
                    memo[t] = [sp.cancel(sp.diff(e, v)) for e in prev]
                else:
                    memo[t] = [sp.diff(e, v) for e in prev]
            return memo[t]

        for t in [()] + tups:
            d = deriv(t)
            f = sp.lambdify(ys, d, "mpmath")
            rows += emit(dim, pt, 0, q, len(t), t, f(*ypt))
    return rows


# ------------------------------------------------------------ forward by differences
def fwd_pacf_ar(q, xi, lj_inv_fn):
    """xi: stationary AR(q) coefficients; returns (y, forward log-Jacobian)."""
    c = list(xi)
    r = [None] * q
    for a in range(q - 1, 0, -1):
        ra = c[a]
        r[a] = ra
        da = (1 - ra) * (1 + ra)
        c = [(c[j] + ra * c[a - 1 - j]) / da for j in range(a)]
    r[0] = c[0]
    y = [mp.atanh(ra) for ra in r]
    return y, -lj_inv_fn(*y)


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


def fd_task(args):
    dim, pt, x0f, seed = args
    mp.mp.prec = FD_PREC
    rng = random.Random(seed)
    x0 = [mp.mpf(v) for v in x0f]
    ys, _, lj = sym_pacf_ar(dim)
    lj_inv_fn = sp.lambdify(ys, lj, "mpmath")

    def f(x):
        y, lj_fwd = fwd_pacf_ar(dim, x, lj_inv_fn)
        return y + [lj_fwd]

    n = len(x0)
    val = f(x0)
    rows = emit(dim, pt, 1, 0, 0, (), val[:-1]) + emit(dim, pt, 1, 1, 0, (), val[-1:])
    worst = mp.mpf(0)
    c1, c2 = {}, {}
    for t in tuples_for(n, rng):
        d1 = stencil(f, x0, t, H1, c1)
        d2 = stencil(f, x0, t, H2, c2)
        for q, sl in ((0, slice(0, n)), (1, slice(n, n + 1))):
            a, b = d1[sl], d2[sl]
            scale = 1 + max(abs(y) for y in a)
            dev = max(abs(y - z) for y, z in zip(a, b)) / scale
            worst = max(worst, dev)
            if dev > TOL:
                raise SystemExit(
                    f"h-check failed: dim {dim} point {pt} tuple {t} quantity {q}: {mp.nstr(dev, 5)}"
                )
            rows += emit(dim, pt, 1, q, len(t), t, a)
    return rows, worst


# ------------------------------------------------------------ points
def points():
    """(dim, point, y) for q = 1..5."""
    out = []
    for q in (1, 2, 3, 4, 5):
        ys = [
            [0.0] * q,
            [(-1) ** a * (0.3 + 0.2 * a) for a in range(q)],
            [(-1) ** a * (1.5 + 0.25 * a) for a in range(q)],
            [0.4 - 0.3 * a for a in range(q - 1)] + [6.0],
        ]
        out += [(q, i, y) for i, y in enumerate(ys)]
    return out


def value_of(dim, y):
    """h(y) at EXACT_PREC as the stored value xi."""
    ys, xis, _ = sym_pacf_ar(dim)
    f = sp.lambdify(ys, xis, "mpmath")
    return f(*y)


def main():
    t0 = time.time()
    mp.mp.prec = EXACT_PREC
    rows, prows = [], []
    fd_jobs = []
    for dim, pt, yf in points():
        y = [mp.mpf(x) for x in yf]
        xi = value_of(dim, y)
        for k, x in enumerate(yf):
            prows.append(f"{dim},{pt},0,{k},{float.hex(float(x))}")
        xid = [float(x) for x in xi]
        for k, x in enumerate(xid):
            prows.append(f"{dim},{pt},1,{k},{float.hex(x)}")
        seed = 100 * dim + pt
        rows += exact_rows(dim, pt, y, random.Random(seed))
        fd_jobs.append((dim, pt, xid, seed))
        print(f"dim {dim} point {pt}: exact rows done ({time.time() - t0:.0f} s)")
        sys.stdout.flush()
    worst = mp.mpf(0)
    with ProcessPoolExecutor(max_workers=12) as ex:
        for r, w in ex.map(fd_task, fd_jobs):
            rows += r
            worst = max(worst, w)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_POINTS, "w", encoding="utf-8", newline="\n") as f:
        f.write("dim,point,side,index,value\n")
        f.write("\n".join(prows) + "\n")
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("dim,point,direction,quantity,order,t0,t1,t2,t3,t4,t5,out,hi,lo\n")
        f.write("\n".join(rows) + "\n")
    print(f"rows: {len(rows)}, points: {len(prows)}")
    print(f"worst h-check disagreement (relative to 1 + max entry): {mp.nstr(worst, 5)}")
    print(f"run time: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
