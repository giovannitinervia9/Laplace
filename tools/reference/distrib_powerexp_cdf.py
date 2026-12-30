"""Reference values for log F and its derivatives of powerexp_distrib (include/laplace/distrib/powerexp.hpp).

Usage (from the repository root):
    python -I tools/reference/distrib_powerexp_cdf.py [workers]

The law, with mu real, sigma > 0 the standard deviation and p > 0 the shape:

    c(p) = sqrt(Gamma(1/p) / Gamma(3/p)),   s = sigma c(p),   z = (y - mu) / s,
    f(y) = p / (2 s Gamma(1/p)) exp(-|z|^p),
    F(y) = 1/2 + sgn(y - mu) / 2 * P(1/p, |z|^p),   and F(y) = Q(1/p, |z|^p) / 2 for y < mu.

File written in tests/data/reference (every number in hexadecimal, hi + lo the two halves of the
high-precision value):
    distrib_powerexp_cdf.csv    y, K, a, b, c, hi, lo, mu, sigma, p   d^K log F, (a, b, c)
                                derivatives in (mu, sigma, p), K = a + b + c, K = 0 the value

Method. Nothing of the library's route is used: F(y) is evaluated directly through
mpmath.gammainc and checked at every point against mpmath.quad of the density written from the
definition to a relative 1e-25 (the script stops if the check fails). The derivatives are forward
differences of log F on the 84 points (mu + i h sigma, sigma + j h sigma, p + k h), i + j + k <= 6,
with h = 1e-30 at 230 digits and again with h = 1e-33 at 250 digits. A row is kept when the two agree
to 1e-22 of the largest component of its order at that point, and is dropped otherwise.
Points where F < 1e-300 are skipped.
"""
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import mpmath

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference"

PS_MAIN = [0.4, 0.75, 1.0, 1.5, 2.0, 3.0, 7.5]
ZS_MAIN = [0.03, -0.03, 0.3, -0.3, 1.0, -1.0, 2.5, -2.5, 7.0, -7.0]
PS_EXTREME = [0.75, 1.5, 3.0]
ZS_EXTREME = [-1.0, 2.5]
COMBOS = [(0.5, 1.0, PS_MAIN, ZS_MAIN), (-2.0, 2.0 ** -10, PS_EXTREME, ZS_EXTREME)]


def short(v, bits=20):
    """v rounded to `bits` significant bits, so that (y - mu)/sigma is exact in double arithmetic"""
    if v == 0:
        return 0.0
    m, e = math.frexp(v)
    return math.ldexp(round(m * 2 ** bits) / 2 ** bits, e)


def hexs(v):
    return float(v).hex()


def comps(K):
    """the sorted multi-indices of order K as (a, b, c), in the packing order of sym_tensor<3, K>"""
    return [(K - b - c, b, c) for b in range(K + 1) for c in range(K - b + 1)]


def cdf_mp(mu, sg, pv, y):
    a = mpmath.mpf(1) / pv
    logc = (mpmath.loggamma(a) - mpmath.loggamma(3 * a)) / 2
    r = y - mu
    az = abs(r) / sg
    t = mpmath.exp(pv * (mpmath.log(az) - logc)) if az > 0 else mpmath.mpf(0)
    if r < 0:
        return mpmath.gammainc(a, t, mpmath.inf, regularized=True) / 2
    return (mpmath.mpf(1) + mpmath.gammainc(a, 0, t, regularized=True)) / 2


def pdf_definition(mu, sg, pv, x):
    a = mpmath.mpf(1) / pv
    c = mpmath.sqrt(mpmath.gamma(a) / mpmath.gamma(3 * a))
    s = sg * c
    z = abs(x - mu) / s
    return pv / (2 * s * mpmath.gamma(a)) * mpmath.exp(-(z ** pv))


def check_cdf_quad(mu, sg, pv, y, f_val):
    """Verify F(y) against mpmath.quad of the density from the definition, to relative 1e-25."""
    pdf = lambda x: pdf_definition(mu, sg, pv, x)
    if y < mu:
        f_quad = mpmath.quad(pdf, [-mpmath.inf, y - sg, y])
    else:
        f_quad = mpmath.quad(pdf, [-mpmath.inf, mu - sg, mu, y])
    rel = abs(f_val - f_quad) / abs(f_val)
    if rel > mpmath.mpf("1e-25"):
        raise RuntimeError(
            f"quadrature check failed at mu={float(mu)} sigma={float(sg)} p={float(pv)} "
            f"y={float(y)}: F={f_val}, quad={f_quad}, rel={rel}"
        )


def eval_all(mu, sg, pv, y, dps, h):
    """log F and its derivatives to order 6 by forward differences with the relative step h"""
    mpmath.mp.dps = dps
    mu_m, sg_m, pv_m, y_m, h = mpmath.mpf(mu), mpmath.mpf(sg), mpmath.mpf(pv), mpmath.mpf(y), mpmath.mpf(h)
    grid = [(i, j, k) for i in range(7) for j in range(7 - i) for k in range(7 - i - j)]
    lf = {(i, j, k): mpmath.log(cdf_mp(mu_m + i * h * sg_m, sg_m + j * h * sg_m, pv_m + k * h, y_m)) for i, j, k in grid}
    out = {}
    for (a, b, c) in grid:
        d = mpmath.fsum((-1) ** (a + b + c - i - j - k) * math.comb(a, i) * math.comb(b, j) * math.comb(c, k) * lf[i, j, k]
                        for i in range(a + 1) for j in range(b + 1) for k in range(c + 1))
        out[(a + b + c, a, b, c)] = d / (h ** (a + b + c) * sg_m ** (a + b))
    return out


def one_point(arg):
    """every component at one (mu, sigma, p, zeta); returns the rows and how many were dropped"""
    mu, sg, pv, zv = arg
    y = mu + sg * zv
    mpmath.mp.dps = 60
    f_val = cdf_mp(mpmath.mpf(mu), mpmath.mpf(sg), mpmath.mpf(pv), mpmath.mpf(y))
    if f_val < mpmath.mpf("1e-300"):
        return [], 0
    check_cdf_quad(mpmath.mpf(mu), mpmath.mpf(sg), mpmath.mpf(pv), mpmath.mpf(y), f_val)

    lo_prec = eval_all(mu, sg, pv, y, 230, "1e-30")
    hi_prec = eval_all(mu, sg, pv, y, 250, "1e-33")
    mpmath.mp.dps = 90
    rows, dropped = [], 0
    for K in range(0, 7):
        scale = max([abs(hi_prec[(K, a, b, c)]) for (a, b, c) in comps(K)] + [mpmath.mpf(0)])
        if scale == 0:
            scale = mpmath.mpf(1)
        for (a, b, c) in comps(K):
            v = hi_prec[(K, a, b, c)]
            if abs(v - lo_prec[(K, a, b, c)]) > scale * mpmath.mpf("1e-22"):
                dropped += 1
                continue
            hi = float(v)
            lo = float(v - mpmath.mpf(hi))
            if not (math.isfinite(hi) and math.isfinite(lo)):
                dropped += 1
                continue
            rows.append((hexs(y), K, a, b, c, hexs(hi), hexs(lo), hexs(mu), hexs(sg), hexs(pv)))
    return rows, dropped


def write_cdf(workers):
    args = []
    for (mu, sg, ps, zs) in COMBOS:
        for pv in ps:
            for zv in zs:
                args.append((mu, sg, pv, short(zv)))
    print(f"{len(args)} points, {workers} workers")
    rows, dropped = [], 0
    if workers > 1:
        with Pool(workers) as pool:
            for i, (r, d) in enumerate(pool.imap(one_point, args)):
                rows += r
                dropped += d
                if (i + 1) % 10 == 0:
                    print(f"  {i + 1}/{len(args)} points, {len(rows)} rows")
    else:
        for a in args:
            r, d = one_point(a)
            rows += r
            dropped += d
    path = OUT / "distrib_powerexp_cdf.csv"
    with open(path, "w", newline="\n") as f:
        f.write("y,K,a,b,c,hi,lo,mu,sigma,p\n")
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")
    print(f"{path}: {len(rows)} rows, {dropped} dropped")


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    workers = max(1, min(workers, 8))
    write_cdf(workers)


if __name__ == "__main__":
    main()
