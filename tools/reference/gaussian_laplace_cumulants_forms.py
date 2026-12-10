"""SymPy checks of the formulas behind the cumulants of the Gaussian-lasso law to order 7
(include/laplace/math/gaussian_laplace.hpp). Run with python -I; prints one line per check and
exits with status 1 on a failure.

The law proportional to N(beta; m, Sigma) exp(-sum_i lam_i |beta_i|) is a mixture over the 2^k
orthants of truncated normals. Its cumulants are formed from three identities over a tuple
t = (t_1, ..., t_r) of coordinates (positions 1..r, S a set of positions):

(a) central moments from cumulants of a centred law (kappa of one position is zero, m(empty) = 1):
        m(S) = sum_{B containing min S, B subset of S} kappa(B) m(S \\ B);
    and its inverse, the cumulants from the central moments:
        kappa(S) = m(S) - sum_{B containing min S, B != S} kappa(B) m(S \\ B).
(b) the shift of moments about a point a to moments about b:
        M_b(S) = sum_{A subset of S} M_a(A) prod_{q in S \\ A} (a - b)_{t_q}.
(c) the running mixture: after components of total weight W with mean mu and central moments M,
    a component of weight w, mean nu and central moments N enters with f = w / (W + w), g = 1 - f,
    d = nu - mu: the new mean is mu + f d and the new central moments are
        M' = g shift(M, a - b = -f d) + f shift(N, a - b = g d).

Checks:
1. (a) and its inverse against the cumulants of SymPy's log of the moment generating function,
   in two variables to order 7 (generic symbols for the moments).
2. (c) against the central moments of a mixture of three components formed directly, in two
   variables to order 7 (generic symbols for weights, means and central moments).
3. k = 1: the cumulants of the tilted law from SymPy's own integrals of beta^r times the
   integrand on the two half-lines, against the pipeline (the two truncated-normal pieces'
   cumulants, from SymPy's integrals over each piece, to central moments by (a), mixed by (c),
   to cumulants by the inverse of (a)), at rational parameters, to 40 digits.
"""
import itertools
import sys
import sympy as sp

R = 7
ok = True


def report(name, good):
    global ok
    ok = ok and good
    print(("ok   " if good else "FAIL ") + name)


def tuples(k, r):
    return list(itertools.combinations_with_replacement(range(k), r))


def subsets_with_first(S):
    """subsets B of the positions S (a tuple of positions) that contain S[0]"""
    rest = S[1:]
    for n in range(len(rest) + 1):
        for c in itertools.combinations(rest, n):
            yield (S[0],) + c


def moments_from_cumulants(kap, t):
    """central moments m[tuple] of a centred law from cumulants kap[tuple], over the positions of t"""
    memo = {}

    def m(S):
        if len(S) == 0:
            return sp.Integer(1)
        if len(S) == 1:
            return sp.Integer(0)
        if S in memo:
            return memo[S]
        v = 0
        for B in subsets_with_first(S):
            if len(B) < 2:
                continue
            rest = tuple(q for q in S if q not in B)
            v += kap[tuple(sorted(t[q] for q in B))] * m(rest)
        memo[S] = sp.expand(v)
        return memo[S]

    return m(tuple(range(len(t))))


def cumulants_from_moments(mom, t):
    memo = {}

    def kap(S):
        if S in memo:
            return memo[S]
        v = mom[tuple(sorted(t[q] for q in S))]
        for B in subsets_with_first(S):
            if B == S or len(B) < 2:
                continue
            rest = tuple(q for q in S if q not in B)
            if len(rest) < 2:
                continue
            v -= kap(B) * mom[tuple(sorted(t[q] for q in rest))]
        memo[S] = sp.expand(v)
        return memo[S]

    return kap(tuple(range(len(t))))


def shift(M, t, delta):
    """moments over t about b from moments M about a, delta = a - b"""
    r = len(t)
    v = 0
    for n in range(r + 1):
        for A in itertools.combinations(range(r), n):
            p = M[tuple(sorted(t[q] for q in A))] if n > 0 else 1
            for q in range(r):
                if q not in A:
                    p *= delta[t[q]]
            v += p
    return v


# 1. cumulants <-> central moments in two variables, against the log mgf
k = 2
s = sp.symbols("s0:2")
kap = {(): 0}
for r in range(1, R + 1):
    for t in tuples(k, r):
        kap[t] = 0 if r == 1 else sp.Symbol("k_" + "".join(map(str, t)))
# the mgf of the centred law from its cumulant generating function, to order R
K = sum(kap[t] * sp.prod([s[i] for i in t]) * sp.factorial(len(t)) / sp.prod([sp.factorial(t.count(i)) for i in set(t)])
        / sp.factorial(len(t)) for r in range(2, R + 1) for t in tuples(k, r))
lam_ = sp.Symbol("e")
Ms = sp.series(sp.exp(K.subs({s[0]: lam_ * s[0], s[1]: lam_ * s[1]})), lam_, 0, R + 1).removeO()
Ms = sp.expand(Ms.subs(lam_, 1))
good = True
mom = {(): 1}
for r in range(1, R + 1):
    for t in tuples(k, r):
        # E[prod y_t] = coefficient of prod s^c / prod c! times prod c!
        c = [t.count(i) for i in range(k)]
        coef = sp.Poly(Ms, *s).coeff_monomial(s[0] ** c[0] * s[1] ** c[1]) * sp.factorial(c[0]) * sp.factorial(c[1])
        mt = moments_from_cumulants(kap, t)
        good = good and sp.expand(coef - mt) == 0
        mom[t] = mt
for r in range(2, R + 1):
    for t in tuples(k, r):
        good = good and sp.expand(cumulants_from_moments(mom, t) - kap[t]) == 0
report("(a) and its inverse against the log mgf, two variables, orders 2..7", good)

# 2. the running mixture against the direct mixture, two variables, three components
nc = 3
w = sp.symbols("w0:3", positive=True)
mu = [[sp.Symbol(f"mu{c}_{i}") for i in range(k)] for c in range(nc)]
Mc = []
for c in range(nc):
    d = {(): 1}
    for r in range(1, R + 1):
        for t in tuples(k, r):
            d[t] = 0 if r == 1 else sp.Symbol(f"M{c}_" + "".join(map(str, t)))
    Mc.append(d)
W = sum(w)
mbar = [sum(w[c] * mu[c][i] for c in range(nc)) / W for i in range(k)]
# running
Wr, mr, Mr = w[0], list(mu[0]), dict(Mc[0])
for c in range(1, nc):
    f = w[c] / (Wr + w[c])
    g = 1 - f
    d = [mu[c][i] - mr[i] for i in range(k)]
    newM = {(): 1}
    for r in range(1, R + 1):
        for t in tuples(k, r):
            newM[t] = g * shift(Mr, t, [-f * x for x in d]) + f * shift(Mc[c], t, [g * x for x in d])
    Mr = newM
    mr = [mr[i] + f * d[i] for i in range(k)]
    Wr = Wr + w[c]
good = all(sp.simplify(mr[i] - mbar[i]) == 0 for i in range(k))
for r in range(2, R + 1):
    for t in tuples(k, r):
        direct = sum(w[c] * shift(Mc[c], t, [mu[c][i] - mbar[i] for i in range(k)]) for c in range(nc)) / W
        good = good and sp.simplify(sp.together(Mr[t] - direct)) == 0
report("(c) the running mixture against the direct one, two variables, three components, orders 1..7", good)

# 3. k = 1: the tilted law's cumulants from SymPy's integrals against the pipeline
x = sp.Symbol("x", real=True)
DPS = 40
good = True
for (m0, s0, l0) in [(sp.Rational(1, 3), sp.Rational(3, 2), sp.Rational(2)), (sp.Rational(-5, 2), 1, sp.Rational(1, 2)),
                     (sp.Rational(7, 2), sp.Rational(1, 2), sp.Rational(5))]:
    dens = sp.exp(-(x - m0) ** 2 / (2 * s0 ** 2))
    pieces = [(dens * sp.exp(l0 * x), -sp.oo, 0), (dens * sp.exp(-l0 * x), 0, sp.oo)]
    raw_piece = []
    for (h, a, b) in pieces:
        raw_piece.append([sp.integrate(x ** r * h, (x, a, b)) for r in range(R + 1)])
    # the whole law from its definition
    raw = [(raw_piece[0][r] + raw_piece[1][r]) for r in range(R + 1)]
    raw = [sp.N(v, DPS + 20) for v in raw]
    mean = raw[1] / raw[0]
    cm = {(): 1, (0,): 0}
    for r in range(2, R + 1):
        cm[(0,) * r] = sum(sp.binomial(r, j) * raw[j] / raw[0] * (-mean) ** (r - j) for j in range(r + 1))
    ref = {(0,) * r: cumulants_from_moments(cm, (0,) * r) for r in range(2, R + 1)}
    # the pipeline: each piece's cumulants, to central moments, mixed, to cumulants
    comps = []
    for p in range(2):
        rp = [sp.N(v, DPS + 20) for v in raw_piece[p]]
        mp_ = rp[1] / rp[0]
        cmp_ = {(): 1, (0,): 0}
        for r in range(2, R + 1):
            cmp_[(0,) * r] = sum(sp.binomial(r, j) * rp[j] / rp[0] * (-mp_) ** (r - j) for j in range(r + 1))
        kp = {(0,) * r: cumulants_from_moments(cmp_, (0,) * r) for r in range(2, R + 1)}
        kp[(0,)] = 0
        kp[()] = 0
        mom_p = {(): 1, (0,): 0}
        for r in range(2, R + 1):
            mom_p[(0,) * r] = moments_from_cumulants(kp, (0,) * r)
        comps.append((rp[0], mp_, mom_p))
    Wr, mr, Mr = comps[0]
    wc, nu, N = comps[1]
    f = wc / (Wr + wc)
    g = 1 - f
    d = nu - mr
    newM = {(): 1}
    for r in range(1, R + 1):
        t = (0,) * r
        newM[t] = g * shift(Mr, t, [-f * d]) + f * shift(N, t, [g * d])
    got = {(0,) * r: cumulants_from_moments(newM, (0,) * r) for r in range(2, R + 1)}
    var = ref[(0, 0)]
    for r in range(2, R + 1):
        t = (0,) * r
        err = abs(got[t] - ref[t]) / var ** sp.Rational(r, 2)
        good = good and err < sp.Float(10) ** -(DPS - 5)
    good = good and abs(mr + f * d - mean) < sp.Float(10) ** -(DPS - 5) * sp.sqrt(var)
report("k = 1: SymPy's integrals of the tilted law against the pieces mixed by (a), (c), orders 1..7", good)

sys.exit(0 if ok else 1)
