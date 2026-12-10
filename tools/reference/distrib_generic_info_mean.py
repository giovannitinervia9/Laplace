"""Reference values, from the definition, for the expected information (orders 0 to 4) of poisson(mu) and
negbin2(mu, theta) at means from 30 to 1e5, read by the benchmark distrib_generic_info_mean, which measures
the generic sum over the support (expected_info_by_integral) as the mean grows.

I_ab = sum_y p(y) (-d_a d_b log p(y)), its parameter derivatives through exact truncated power series in
the parameter offsets (1 variable for poisson, 2 for negbin2), summed from the mode outwards until a term
falls 90 nats below the largest; no finite difference, no closed form.

Usage (from the repository root):  python -I tools/reference/distrib_generic_info_mean.py [workers]
Writes tests/data/reference/distrib_generic_info_mean.csv:  cell, law, mu, theta, k, pair, comp, value  (hex doubles),
and prints the number of terms per cell.
"""
import itertools
import sys
from math import factorial
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp

mp.mp.prec = 200
KMAX = 6  # 2 for the information, 4 for its derivatives
KINFO = 4
OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_generic_info_mean.csv"
MUS = [30.0, 150.0, 1e3, 1e4, 1e5]
CELLS = [("po", mu, 0.0) for mu in MUS] + [("nb2", mu, th) for th in (1000.0, 30.0) for mu in MUS] + [
    ("nb2", mu, 3.0) for mu in MUS[:4]]
DROP = 90  # nats below the largest term where a direction stops


class Ser:
    """truncated power series in nv variables to total order KMAX, as a list over the monomials"""

    def __init__(self, nv):
        self.nv = nv
        self.mono = [e for d in range(KMAX + 1) for e in itertools.product(range(d + 1), repeat=nv) if sum(e) == d]
        self.index = {e: i for i, e in enumerate(self.mono)}
        self.nm = len(self.mono)
        self.pairs = [(i, j, self.index[tuple(a + b for a, b in zip(self.mono[i], self.mono[j]))])
                      for i in range(self.nm) for j in range(self.nm)
                      if sum(self.mono[i]) + sum(self.mono[j]) <= KMAX]

    def const(self, x):
        s = [mp.mpf(0)] * self.nm
        s[0] = mp.mpf(x)
        return s

    def var(self, v, x0):
        s = self.const(x0)
        e = [0] * self.nv
        e[v] = 1
        s[self.index[tuple(e)]] = mp.mpf(1)
        return s

    @staticmethod
    def add(a, b):
        return [x + y for x, y in zip(a, b)]

    @staticmethod
    def scale(a, c):
        return [x * c for x in a]

    def mul(self, a, b):
        out = [mp.mpf(0)] * self.nm
        for i, j, k in self.pairs:
            if a[i] and b[j]:
                out[k] += a[i] * b[j]
        return out

    def compose(self, a, coeffs):
        n = list(a)
        n[0] = mp.mpf(0)
        out, p = self.const(coeffs[0]), self.const(1)
        for k in range(1, KMAX + 1):
            p = self.mul(p, n)
            out = self.add(out, self.scale(p, coeffs[k]))
        return out

    def exp(self, a):
        e0 = mp.exp(a[0])
        return self.compose(a, [e0 / factorial(k) for k in range(KMAX + 1)])

    def log(self, a):
        a0 = a[0]
        return self.compose(a, [mp.log(a0)] + [(-1) ** (k + 1) / (k * a0 ** k) for k in range(1, KMAX + 1)])

    def deriv(self, s, v):
        out = [mp.mpf(0)] * self.nm
        for i, e in enumerate(self.mono):
            if sum(e) < KMAX:
                f = list(e)
                f[v] += 1
                out[i] = s[self.index[tuple(f)]] * f[v]
        return out

    def components(self, s, k):
        out = []
        for c in itertools.combinations_with_replacement(range(self.nv), k):
            e = tuple(c.count(v) for v in range(self.nv))
            f = 1
            for x in e:
                f *= factorial(x)
            out.append(s[self.index[e]] * f)
        return out


def cell_rows(arg):
    ci, (law, mu, th) = arg
    nv = 1 if law == "po" else 2
    S = Ser(nv)
    m = S.var(0, mu)
    lm = S.log(m)
    if law == "nb2":
        t = S.var(1, th)
        lmt = S.log(S.add(m, t))
        lgt = S.compose(t, [mp.loggamma(t[0])] + [mp.polygamma(k - 1, t[0]) / factorial(k) for k in range(1, KMAX + 1)])
        base = S.add(S.scale(lgt, -1), S.mul(t, S.log(t)))
        tl = S.mul(t, lmt)
        nt = list(t)
        nt[0] = mp.mpf(0)
        pt = [S.const(1)]
        for _ in range(KMAX):
            pt.append(S.mul(pt[-1], nt))

    def logp(y):
        if law == "po":
            return S.add(S.add(S.scale(lm, y), S.scale(m, -1)), S.const(-mp.loggamma(y + 1)))
        s = S.add(base, S.add(S.scale(lm, y), S.scale(S.add(tl, S.scale(lmt, y)), -1)))
        s = S.add(s, S.const(-mp.loggamma(y + 1)))
        x = y + th
        c = [mp.loggamma(x)] + [mp.polygamma(k - 1, x) / factorial(k) for k in range(1, KMAX + 1)]
        for k in range(KMAX + 1):
            s = S.add(s, S.scale(pt[k], c[k]))
        return s

    vars_ = tuple(range(nv))
    pairs = [(a, b) for a in vars_ for b in vars_ if a <= b]
    info = {ab: S.const(0) for ab in pairs}
    y0 = int(mu)
    top = logp(y0)[0]
    nterms = 0
    for step in (1, -1):
        y = y0 if step == 1 else y0 - 1
        while y >= 0:
            lp = logp(y)
            top = max(top, lp[0])
            if lp[0] < top - DROP:
                break
            q = S.exp(lp)
            d1 = {v: S.deriv(lp, v) for v in vars_}
            for a, b in pairs:
                info[(a, b)] = S.add(info[(a, b)], S.scale(S.mul(q, S.deriv(d1[a], b)), -1))
            nterms += 1
            y += step
    hx = lambda x: float(x).hex()  # noqa: E731
    head = f"{ci},{law},{hx(mu)},{hx(th)}"
    rows = []
    for k in range(KINFO + 1):
        for pr, ab in enumerate(pairs):
            for comp, v in enumerate(S.components(info[ab], k)):
                rows.append(f"{head},{k},{pr},{comp},{hx(v)}")
    return rows, nterms


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    rows = ["cell,law,mu,theta,k,pair,comp,value"]
    with Pool(workers) as pool:
        for i, (r, n) in enumerate(pool.imap(cell_rows, list(enumerate(CELLS)))):
            rows += r
            print(i, CELLS[i], "terms", n, flush=True)
    OUT.write_text("\n".join(rows) + "\n")
    print(f"{len(CELLS)} cells, {len(rows) - 1} rows -> {OUT}")


if __name__ == "__main__":
    main()
