"""Reference values of the distribution function of Q = sum_j lambda_j X_j, with X_j independent
chi-square variables of nu_j degrees of freedom and weights lambda_j > 0.

Usage (from the repository root):  python -I tools/reference/weighted_chi_square.py [processes]

File tests/data/reference/weighted_chi_square.csv, header then one row per case:
    set, q, log_cdf_hi, log_cdf_lo, log_ccdf_hi, log_ccdf_lo, m, lambda_1, nu_1, ..., lambda_m, nu_m
all numbers but the set and m in hexadecimal doubles; hi + lo is log P(Q <= q) or log P(Q > q).

Method: the definition, by two routes, with 200 bits kept after every cancellation.
  convolution   two terms: P(Q > q) = P(lambda_1 X_1 > q) + int_0^q f_1(x) P(lambda_2 X_2 > q - x) dx, and
                P(Q <= q) in the same way, by tanh-sinh quadrature on panels; f_1 is the density of
                lambda_1 X_1. Three terms: f_1 is replaced by the density of the sum of the first two, which
                is a confluent hypergeometric function 1F1.
  transform     any number of terms: the Laplace transform of P(Q <= q) in q,
                (1/p) prod_j (1 + 2 lambda_j p)^(-nu_j / 2), expanded in powers of 1/p and inverted term by
                term; the series converges for every q, alternates, and is summed with the bits that it cancels.
One case in five, among those of two terms that both routes reach, is computed by both, and the two must agree to 1e-40, relative, on the logarithms.
Neither is a method of the library or of its benchmark.
"""
import math
import multiprocessing
import sys
from pathlib import Path

from mpmath import mp, mpf

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "weighted_chi_square.csv"
BITS = 200
X_MAX = 3000  # the transform route is used for q / (2 min lambda) up to here


def transform(q, terms):
    """(P(Q <= q), P(Q > q)) by the series in powers of q."""
    lam = [mpf(l) for l, _ in terms]
    a = [mpf(n) / 2 for _, n in terms]
    x = float(q / (2 * min(lam)))
    extra = 0
    while True:
        mp.prec = int(2 * BITS + 3.0 * x + extra)
        q = mpf(q)
        d = [-q / (2 * l) for l in lam]
        half_n = mp.fsum(a)
        w = [mpf(0)] * len(lam)
        b, g, total, biggest, k = mpf(1), mpf(1), mpf(1), mpf(1), 0
        while True:
            k += 1
            w = [dj * (wj + b) for dj, wj in zip(d, w)]
            b = mp.fsum(aj * wj for aj, wj in zip(a, w)) / k
            g /= half_n + k
            t = b * g
            total += t
            biggest = max(biggest, abs(t))
            if k > 4 * x and abs(t) < abs(total) * mpf(2) ** (-2 * BITS):
                break
        log_front = half_n * mp.log(q) - mp.loggamma(half_n + 1) - mp.fsum(aj * mp.log(2 * l) for aj, l in zip(a, lam))
        cdf = mp.exp(log_front) * total
        ccdf = 1 - cdf
        # bits left in the smaller of the two
        left = mp.prec - mp.log(biggest / abs(total), 2) if total != 0 else -1
        left -= max(0, -mp.log(abs(ccdf), 2)) if ccdf != 0 else 10 ** 9
        if left >= BITS + 20:
            return cdf, ccdf
        extra = 2 * extra + 1500


def convolution(q, terms):
    """(P(Q <= q), P(Q > q)) for two or three terms by one integral."""
    mp.prec = BITS + 60
    q = mpf(q)
    terms = sorted(((mpf(l), mpf(n)) for l, n in terms))
    (l2, n2), first = terms[-1], terms[:-1]  # the largest weight outside the density
    if len(first) == 1:
        (l1, n1) = first[0]
        h = n1 / 2
        front = -h * mp.log(2 * l1) - mp.loggamma(h)

        def body(x):
            return mp.exp(front - x / (2 * l1))

        def upper(x):
            return mp.gammainc(h, x / (2 * l1), mp.inf, regularized=True)

        small = l1
    else:
        (la, na), (lb, nb) = first
        h = (na + nb) / 2
        front = -na / 2 * mp.log(2 * la) - nb / 2 * mp.log(2 * lb) - mp.loggamma(h)
        rate = 1 / (2 * la) - 1 / (2 * lb)

        def body(x):
            return mp.exp(front - x / (2 * lb)) * mp.hyp1f1(na / 2, h, -rate * x)

        def upper(x):  # P(lambda_a X_a + lambda_b X_b > x)
            return convolution(x, first)[1]

        small = la

    def tail(x, up):
        u = x / (2 * l2)
        a, b = (u, mp.inf) if up else (0, u)
        return mp.gammainc(n2 / 2, a, b, regularized=True) * front_size[0]

    # panels: geometric in x from the scale of the first terms and in q - x towards the other end
    lo = [q]
    e = 0
    while lo[-1] > min(small, q) / 64:
        lo.append(q / mpf(4) ** e / 2)
        e += 1
    pts = sorted(set(lo[1:]) | {q - q / mpf(4) ** i / 2 for i in range(0, e)} | {q})
    # x = v^(1/h) near 0 removes the power h - 1 of the density where it is negative; the same for the tail at x = q
    x0 = pts[0]
    front_size = [mpf(1)]
    parts = 2 + int(mp.sqrt(sum(n for _, n in terms)))
    out = []
    for up in (False, True):
        # mpmath stops on an absolute error, so the integrand is divided by its own size
        front_size[0] = mpf(1)
        size = max(x ** h * body(x) * tail(q - x, up) for a, b in zip([mpf(0)] + pts[:-1], pts) for x in [(a + b) / 2])
        front_size[0] = 1 / size
        g = min(h, mpf(1))
        s, wrong = mp.quad(lambda v: v ** (h / g - 1) * body(v ** (1 / g)) / g * tail(q - v ** (1 / g), up),
                           [0, x0 ** g], error=True)
        for a, b in zip(pts[:-2], pts[1:-1]):
            m = [a + (b - a) * i / parts for i in range(parts + 1)]
            v, e = mp.quad(lambda x: x ** (h - 1) * body(x) * tail(q - x, up), m, error=True)
            s, wrong = s + v, wrong + e
        c, r = min(n2 / 2, mpf(1)), q - pts[-2]
        v, e = mp.quad(lambda v: (q - v ** (1 / c)) ** (h - 1) * body(q - v ** (1 / c)) * tail(v ** (1 / c), up)
                       * v ** (1 / c - 1) / c, [0, r ** c], error=True)
        s, wrong = s + v, wrong + e
        if up:
            s += upper(q) / size
        assert wrong < mpf(10) ** -45 * s, (q, terms, up, wrong / s)
        out.append(s * size)
    return out[0], out[1]


def tail_logs(pair):
    cdf, ccdf = pair
    small_cdf = cdf < ccdf
    s = cdf if small_cdf else ccdf
    big = mp.log1p(-s)
    return (mp.log(cdf), big) if small_cdf else (big, mp.log(ccdf))


def split(v):
    hi = float(v)
    return hi, float(v - mpf(hi))


def value(case):
    index, case = case
    name, q, terms = case
    x = q / (2 * min(l for l, _ in terms))
    routes = []
    if x <= X_MAX:
        routes.append(tail_logs(transform(q, terms)))
    if not routes or (index % 5 == 0 and len(terms) == 2 and min(n for _, n in terms) >= 0.3):
        routes.append(tail_logs(convolution(q, terms)))
    mp.prec = BITS
    gap = 0.0
    if len(routes) == 2:
        gap = float(max(abs(a - b) / abs(a) for a, b in zip(*routes)))
    return case, [split(v) for v in routes[0]], gap


def smooth_law(k, delta):
    """The law of a smooth whose effective degrees of freedom are k + delta (Wood, 2013): k - 1 weights of 1 and two others."""
    top = (delta + 1 + math.sqrt(1 - delta * delta)) / 2
    return ([(1.0, float(k - 1))] if k > 1 else []) + [(top, 1.0), (delta + 1 - top, 1.0)]


def cases():
    laws = []
    for k in (1, 2, 4, 9):
        for delta in (0.01, 0.3, 0.9):
            laws.append(("smooth", smooth_law(k, delta)))
    for ratio in (0.999, 0.5, 1e-2, 1e-4, 1e-6, 1e-8, 1e-12):
        laws.append(("ratio", [(1.0, 1.0), (ratio, 1.0)]))
        laws.append(("ratio", [(1.0, 0.3), (ratio, 7.0)]))
    laws.append(("ratio", [(1.0, 2.0), (1e-3, 1.0), (1e-6, 3.0)]))
    for nu in ((0.01, 0.02), (0.1, 5.0), (30.0, 0.05), (2.7, 0.6)):
        laws.append(("fractional", [(1.0, nu[0]), (0.2, nu[1])]))
    laws.append(("many", [(1.0 / (j * j), 1.0) for j in range(1, 21)]))
    laws.append(("many", [(0.8 ** j, 1.0) for j in range(30)]))
    laws.append(("many", [(1.0 + 0.1 * j, 1.0 + 0.5 * (j % 3)) for j in range(40)]))
    laws.append(("dominant", [(1.0, 1.0)] + [(0.01 * (1 + 0.03 * j), 1.0) for j in range(25)]))
    laws.append(("dominant", [(1.0, 0.5), (0.001, 60.0)]))
    laws.append(("large", [(1.0, 200.0), (0.5, 300.0)]))
    laws.append(("large", [(1.0, 2000.0), (0.9, 1000.0), (0.8, 500.0)]))
    laws.append(("equal", [(0.7, 1.0)] * 100))  # 0.7 times a chi-square of 100 degrees of freedom
    laws.append(("scale", [(3e-150, 2.0), (1e-150, 3.0)]))
    laws.append(("scale", [(3e150, 2.0), (1e150, 3.0)]))
    out = []
    for name, terms in laws:
        mean = math.fsum(l * n for l, n in terms)
        sd = math.sqrt(math.fsum(2 * l * l * n for l, n in terms))
        top = max(l for l, _ in terms)
        qs = [mean * f for f in (1e-8, 1e-3, 0.05, 0.3, 0.7, 0.95, 1.0, 1.05)]
        qs += [mean + sd * f for f in (0.5, 1.5, 4.0)] + [mean + top * f for f in (60.0, 300.0, 1400.0, 5000.0)]
        qs += [mean - sd] if mean > sd else []
        for q in sorted(set(qs)):
            # the substitution at the ends of the integral is too steep for smaller degrees of freedom
            if (len(terms) <= 3 and min(n for _, n in terms) >= 0.3) or q / (2 * min(l for l, _ in terms)) <= X_MAX:
                out.append((name, q, terms))
    return out


if __name__ == "__main__":
    todo = cases()
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    worst, rows, both = 0.0, {}, 0
    with multiprocessing.Pool(n) as pool:
        for i, (case, logs, gap) in enumerate(pool.imap_unordered(value, enumerate(todo), chunksize=1)):
            assert gap < 1e-40, (case, gap)
            worst, both = max(worst, gap), both + (gap > 0)
            name, q, terms = case
            num = [q] + [v for pair in logs for v in pair]
            rows[(name, q, tuple(terms))] = ",".join([name] + [v.hex() for v in num] + [str(len(terms))]
                                                     + [v.hex() for t in terms for v in t])
            print(f"{i + 1}/{len(todo)} {name} m={len(terms)} q={q:.4g} log cdf {logs[0][0]:.4g} log ccdf {logs[1][0]:.4g} gap {gap:.1e}", flush=True)
    with open(OUT, "w", newline="\n") as f:
        f.write("set,q,log_cdf_hi,log_cdf_lo,log_ccdf_hi,log_ccdf_lo,m,lambda_1,nu_1,...\n")
        for name, q, terms in todo:
            f.write(rows[(name, q, tuple(terms))] + "\n")
    print(f"{len(todo)} cases, {both} by both routes, largest relative difference {worst:.2e}")
