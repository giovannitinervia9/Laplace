"""High-precision mpmath reference values for the derivatives of the log-density
of a multivariate Gaussian unit with observed, censored and missing components
(covariance and precision log-Cholesky forms).

The unit's value is log f(y_o) + log Pr(lower_c <= Y_c <= upper_c | y_o). The
covariance matrix is formed from its definition and an elimination on the
observed components gives log f(y_o), and the conditional mean m and covariance
V of the censored ones. The log-probability enters as its Taylor polynomial of
degree 5 in (m, V), whose coefficients come from the quadrature of the
rectangle probability: for at most three components V = D + l l' with D
diagonal, so the probability is an integral in one variable of products of
normal distribution functions, and its derivatives in m are integrals of the
derivatives of these; a derivative in V is half a second derivative in m on the
diagonal and a mixed one off it. The polynomial is compared with the
probability itself, by quadrature, at a displaced (m, V) where the terms of
every degree would show. The derivatives in the parameters are central
differences, as in mv_unit_reference.py and mv_unit_triples_reference.py, whose
layouts the two files share, with the d upper ends after the d lower ones.

Usage:
    python -I tools/reference/mv_unit_censored_reference.py
"""

import itertools
from multiprocessing import Pool
from pathlib import Path
import random
import sys
import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mv_unit_reference as unit  # noqa: E402
import mv_unit_triples_reference as triples  # noqa: E402

INF = float("inf")
NAN = float("nan")
DEGREE = 5
H = mp.mpf(2) ** -5  # step of the trapezoidal rule
RANGE = 24
SMALLEST_SHARE = 1e-4  # of D_ii in V_ii: below it factor() gives up


def factor(V, smallest=SMALLEST_SHARE):
    """l and the square roots of D of V = D + l l', or None when there is none."""
    k = len(V)
    if k == 1:
        l = [mp.sqrt(V[0][0]) / 2]
    elif k == 2:
        a = mp.sqrt(V[0][0]) * mp.sqrt(abs(V[1][0]) / mp.sqrt(V[0][0] * V[1][1]))
        l = [a, V[1][0] / a] if a else [mp.mpf(0)] * 2
    else:
        p = V[1][0] * V[2][0] * V[2][1]
        if p <= 0:
            return None
        a = mp.sqrt(V[1][0] * V[2][0] / V[2][1])
        l = [a, V[1][0] / a, V[2][0] / a]
    D = [V[i][i] - l[i] ** 2 for i in range(k)]
    if min(D[i] / V[i][i] for i in range(k)) < smallest:
        return None
    return l, [mp.sqrt(x) for x in D]


def integrals(lo, hi, V, order):
    """The derivatives of Pr(lo <= X <= hi), X ~ N(m, V), in m at m = 0, by exponents."""
    k = len(V)
    l, r = factor(V)
    exps = [e for e in itertools.product(range(order + 1), repeat=k) if sum(e) <= order]
    acc = {e: mp.mpf(0) for e in exps}
    c0 = 1 / mp.sqrt(2 * mp.pi)
    # near a singular V the factors change over sqrt(D_ii) / l_i: at least 3 steps there
    step = H
    while step > min(r[i] / abs(l[i]) if l[i] else 1 for i in range(k)) / 3:
        step /= 2
    n = int(RANGE / step)
    for q in range(-n, n + 1):
        t = q * step
        g = []
        for i in range(k):
            a = [mp.mpf(0)] * (order + 1)
            zs = [None if mp.isinf(c) else (c - l[i] * t) / r[i] for c in (lo[i], hi[i])]
            # the smaller tail of both ends, so that the difference keeps its digits
            if zs[0] is None:
                a[0] = mp.ncdf(zs[1])
            elif zs[1] is None:
                a[0] = mp.ncdf(-zs[0])
            elif zs[0] > 0:
                a[0] = mp.ncdf(-zs[0]) - mp.ncdf(-zs[1])
            else:
                a[0] = mp.ncdf(zs[1]) - mp.ncdf(zs[0])
            for z, sign in zip(zs, (1, -1)):
                if z is None:
                    continue
                f = sign * c0 * mp.exp(-z * z / 2)
                h0, h1 = mp.mpf(1), z
                for j in range(1, order + 1):
                    f /= r[i]
                    a[j] += f * h0
                    h0, h1 = h1, z * h1 - j * h0
            g.append(a)
        w = step * c0 * mp.exp(-t * t / 2)
        for e in exps:
            acc[e] += w * mp.fprod(g[i][e[i]] for i in range(k))
    return acc


def log_probability(m, V, lo, hi):
    k = len(m)
    return mp.log(integrals([lo[i] - m[i] for i in range(k)], [hi[i] - m[i] for i in range(k)], V, 0)[(0,) * k])


def full(k, packed):
    return [[packed[max(i, j) * (max(i, j) + 1) // 2 + min(i, j)] for j in range(k)] for i in range(k)]


def taylor(m0, V0, lo, hi):
    """The polynomial of degree 5 of log Pr in (m, V packed by rows), as a function."""
    k = len(m0)
    I = integrals([lo[i] - m0[i] for i in range(k)], [hi[i] - m0[i] for i in range(k)], full(k, V0), 2 * DEGREE)
    F = I[(0,) * k]
    pairs = [(i, j) for i in range(k) for j in range(i + 1)]
    n = k + len(pairs)
    moment, log_d, terms = {}, {}, []

    def M(t):
        if t not in moment:
            e, c = [0] * k, mp.mpf(1)
            for x in t:
                if x < k:
                    e[x] += 1
                else:
                    i, j = pairs[x - k]
                    e[i] += 1
                    e[j] += 1
                    if i == j:
                        c /= 2
            moment[t] = c * I[tuple(e)] / F
        return moment[t]

    for r in range(1, DEGREE + 1):
        for t in itertools.combinations_with_replacement(range(n), r):
            v = M(t)
            for S in range((1 << (r - 1)) - 1):
                A = (t[0],) + tuple(t[q] for q in range(1, r) if S >> (q - 1) & 1)
                v -= log_d[A] * M(tuple(t[q] for q in range(1, r) if not S >> (q - 1) & 1))
            log_d[t] = v
            c = v
            for x in set(t):
                c /= mp.factorial(t.count(x))
            terms.append((t, c))
    value = mp.log(F)
    centre = list(m0) + list(V0)

    def poly(m, V):
        x = [a - b for a, b in zip(list(m) + list(V), centre)]
        mono = {(): mp.mpf(1)}
        s = value
        for t, c in terms:
            p = mono[t[:-1]] * x[t[-1]]
            if len(t) < DEGREE:
                mono[t] = p
            s += c * p
        return s

    # the error is of degree 6, in units of the distance of V from a singular matrix
    l, r = factor(full(k, V0))
    eps = mp.mpf("1e-5") * min(mp.mpf(1), min(20 * r[i] ** 2 / V0[i * (i + 1) // 2 + i] for i in range(k)))
    sd = [mp.sqrt(V0[i * (i + 1) // 2 + i]) for i in range(k)]
    m1 = [m0[i] + eps * (i + 1) * sd[i] for i in range(k)]
    V1 = [V0[q] + eps * (1 + mp.mpf(q) / 7) * sd[i] * sd[j] for q, (i, j) in enumerate(pairs)]
    gap = abs(poly(m1, V1) - log_probability(m1, full(k, V1), lo, hi))
    assert gap < mp.mpf("1e-22"), gap
    return poly


def states(record, d):
    lower, upper = record[:d], record[d:]
    obs = [i for i in range(d) if lower[i] == upper[i]]
    missing = [mp.isnan(a) or (mp.isinf(a) and mp.isinf(b)) for a, b in zip(lower, upper)]
    cen = [i for i in range(d) if i not in obs and not missing[i]]
    return obs, cen


def conditional(form, d, lower, obs, cen, theta):
    """log f(y_o), and the mean and the packed covariance of Y_c given y_o."""
    L = mp.zeros(d)
    idx = d
    for i in range(d):
        for j in range(i + 1):
            L[i, j] = mp.exp(theta[idx]) if i == j else theta[idx]
            idx += 1
    S = L * L.T
    if form == "prec":
        S = S ** -1
    rows = obs + cen
    o, n = len(obs), len(rows)
    W = [[S[i, j] for j in rows] + [lower[i] - theta[i] if i in obs else mp.mpf(0)] for i in rows]
    logf = mp.mpf(0)
    for q in range(o):
        piv = W[q][q]
        logf -= (mp.log(2 * mp.pi * piv) + W[q][n] ** 2 / piv) / 2
        for i in range(q + 1, n):
            f = W[i][q] / piv
            for j in range(q, n + 1):
                W[i][j] -= f * W[q][j]
    m = [theta[i] - W[o + a][n] for a, i in enumerate(cen)]
    V = [W[o + a][o + b] for a in range(len(cen)) for b in range(a + 1)]
    return logf, m, V


def build_eval(form, d, record, theta0):
    y = [mp.mpf(x) for x in record]
    lower, upper = y[:d], y[d:]
    obs, cen = states(y, d)
    lo, hi = [lower[i] for i in cen], [upper[i] for i in cen]
    _, m0, V0 = conditional(form, d, lower, obs, cen, theta0)
    poly = taylor(m0, V0, lo, hi)

    def eval_l(theta):
        logf, m, V = conditional(form, d, lower, obs, cen, theta)
        return logf + poly(m, V)

    return eval_l


def make_unit(form, pattern, log_p, rng, make_base, fix=lambda th: th, smallest=0.05):
    """Parameters and a record of ends. pattern: o observed, m missing (NaN), n missing (open), l, r, i censored on the
    left, on the right, in an interval; the conditional log-probability is log_p, up to rounding of the ends."""
    d = len(pattern)
    obs = [i for i, s in enumerate(pattern) if s == "o"]
    cen = [i for i, s in enumerate(pattern) if s in "lri"]
    while True:
        mu, y0, th = make_base(d, rng)
        th = fix(th)
        par = mu + th
        _, m, V = conditional(form, d, [mp.mpf(v) for v in y0], obs, cen, [mp.mpf(x) for x in par])
        if factor(full(len(cen), V), smallest) is not None:
            break
    sd = [mp.sqrt(V[a * (a + 1) // 2 + a]) for a in range(len(cen))]

    def ends(t):
        lower = [NAN if s == "m" else -INF for s in pattern]
        upper = [INF] * d
        for i in obs:
            lower[i] = upper[i] = y0[i]
        for a, i in enumerate(cen):
            e = t * (1 + mp.mpf(a) / 10)
            if pattern[i] == "l":
                upper[i] = float(m[a] - e * sd[a])
            elif pattern[i] == "r":
                lower[i] = float(m[a] + e * sd[a])
            else:
                lower[i], upper[i] = float(m[a] - (e + 1) * sd[a]), float(m[a] - e * sd[a])
        return lower, upper

    a, b = mp.mpf(-6), mp.mpf(14)
    for _ in range(14):
        c = (a + b) / 2
        lower, upper = ends(c)
        p = log_probability(m, full(len(cen), V), [mp.mpf(lower[i]) for i in cen], [mp.mpf(upper[i]) for i in cen])
        if p > log_p:
            a = c
        else:
            b = c
    lower, upper = ends(a)
    return par, lower + upper


# form, pattern, log Pr of the censored components given the observed ones
PATTERNS = [("ol", -0.5), ("lr", -5.9), ("lr", -6.1), ("oir", -2.0), ("lll", -5.9), ("lll", -6.1),
            ("mlo", -40.0), ("olri", -1.0), ("lonl", -6.1), ("rlol", -5.9), ("rlol", -40.0)]
TRIPLES = [("ll", -5.9, "identity"), ("ll", -6.1, "identity"), ("lrl", -5.9, "identity"), ("lrl", -6.1, "identity"),
           ("olil", -1.0, "identity"), ("rlm", -30.0, "all"), ("olr", -2.0, "all")]

# conditional correlations of about r between the censored components, which follow the observed one, if any; the law
# of these rows is written "near_singular"
NEAR = [("ll", -2.0, 0.99), ("ll", -20.0, 0.99), ("lr", -20.0, 0.99), ("ll", -20.0, 0.999), ("lll", -2.0, 0.99),
        ("lll", -20.0, 0.99), ("lll", -20.0, 0.999), ("oll", -10.0, 0.99)]
# both sides of the values where the route of the derivatives changes: -6 for one censored component, -30 for two, -50
# for three
SWITCH = [("ol", -5.9), ("ol", -6.1), ("ll", -29.9), ("ll", -30.1), ("lrl", -29.9), ("lrl", -30.1)]
# written "far_tail"
DEEP = [("lll", -49.9), ("lll", -50.1)]
SWITCH_TRIPLES = [("ol", -6.1), ("ll", -29.9), ("ll", -30.1), ("lrl", -29.9), ("lrl", -30.1)]
NEAR_TRIPLES = [("ll", -2.0, 0.99), ("ll", -20.0, 0.99), ("lll", -20.0, 0.99)]


def near_singular(form, d, o, r):
    """theta of a covariance whose conditional block after the first o components has correlations near r"""

    def fix(_):
        load = [mp.sqrt(mp.mpf(r)) * (1 - (1 - mp.mpf(r)) * a / 5) for a in range(d - o)]
        sd = [mp.mpf(1), mp.mpf("1.3"), mp.mpf("0.8")]
        S = mp.zeros(d)
        for i in range(o):
            for j in range(o, d):
                S[i, j] = S[j, i] = mp.mpf(3) / 10
            S[i, i] = 1
        for a in range(d - o):
            for b in range(d - o):
                corr = 1 if a == b else load[a] * load[b]
                S[o + a, o + b] = sd[a] * sd[b] * corr + sum(S[i, o + a] * S[i, o + b] for i in range(o))
        L = mp.cholesky(S if form == "cov" else S ** -1)
        return [float(mp.log(L[i, i]) if i == j else L[i, j]) for i in range(d) for j in range(i + 1)]

    return fix


def kernel_case(job):
    index, form, pattern, log_p, *near = job
    mp.mp.dps = 90
    rng = random.Random(20261224 + index)
    if near:
        fix = near_singular(form, len(pattern), pattern.count("o"), near[0])
        par, record = make_unit(form, pattern, log_p, rng, unit.make_base_params, fix, SMALLEST_SHARE)
    else:
        par, record = make_unit(form, pattern, log_p, rng, unit.make_base_params)
    M, xi = unit.make_M_xi(len(par), 2, "indefinite", None, rng)
    eval_l = build_eval(form, len(pattern), record, [mp.mpf(x) for x in par])
    unit.build_eval_l = lambda *_: eval_l
    line = unit.evaluate_case("gaussian", form, len(pattern), 2, record, par, M, xi, mp.mpf("1e-13"))
    return line.replace("gaussian", "near_singular" if near else "far_tail" if log_p < -45 else "gaussian")


def triples_case(job):
    index, form, pattern, log_p, mode, *near = job
    mp.mp.dps = 130 if near else 90
    rng = random.Random(20261324 + index)
    d = len(pattern)
    links = triples.elliptical_links(d, False, mode)

    def fix(th):
        th = list(th)
        for i in range(d):
            q = i * (i + 1) // 2 + i
            if links[d + q] == triples.LINK_EXP:
                th[q] = abs(th[q]) + 0.1
        return th

    if near:
        fix = near_singular(form, d, pattern.count("o"), near[0])
    par, record = make_unit(form, pattern, log_p, rng, triples.make_base_params, fix, SMALLEST_SHARE if near else 0.05)
    c_w, U, V, W, xi = triples.make_triples_and_dirs(len(par), 2, 2, links, None, rng)
    centre = [triples.apply_link_mp(mp.mpf(triples.inv_link_float(t, c)), c) for t, c in zip(par, links)]
    eval_l = build_eval(form, d, record, centre)
    triples.build_eval_l_elliptical = lambda *_: eval_l
    line = triples.evaluate_case("gaussian", form, d, 0, record, par, links, c_w, U, V, W, xi,
                                 mp.mpf("1e-18" if near else "1e-13"))
    return line.replace("gaussian", "near_singular" if near else "far_tail" if log_p < -45 else "gaussian")


def main():
    data = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference"
    forms = ("cov", "prec")
    jobs = [(f, *p) for f in forms for p in PATTERNS]
    jobs += [(f, *p) for f in forms for p in NEAR]
    jobs += [(f, *p) for f in forms for p in SWITCH]
    jobs += [(f, *p) for f in forms for p in DEEP]
    jobs3 = [(f, *p) for f in forms for p in TRIPLES]
    jobs3 += [(f, p, log_p, "identity", r) for f in forms for p, log_p, r in NEAR_TRIPLES]
    jobs3 += [(f, *p, "identity") for f in forms for p in SWITCH_TRIPLES]
    jobs3 += [(f, *p, "identity") for f in forms for p in DEEP]
    with Pool(8) as pool:
        lines = pool.map(kernel_case, [(i, *j) for i, j in enumerate(jobs)], chunksize=1)
        lines3 = pool.map(triples_case, [(i, *j) for i, j in enumerate(jobs3)], chunksize=1)
    with open(data / "mv_unit_censored.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("# law,form,d,A,y,par,M,xi,value,d1,d2,c3,C,n; y holds the d lower and the d upper ends\n")
        f.writelines(line + "\n" for line in lines)
    with open(data / "mv_unit_triples_censored.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("# law,form,d,P,size,y,eta,link,c,U,V,W,xi,d4,d5; y holds the d lower and the d upper ends\n")
        f.writelines(line + "\n" for line in lines3)


if __name__ == "__main__":
    main()
