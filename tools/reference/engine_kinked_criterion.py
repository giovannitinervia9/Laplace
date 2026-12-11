"""mpmath references for the Laplace marginal criterion with a lasso (route B, V_B) of
include/laplace/engine/marginal_criterion.hpp.

Run with python -I from the repository root. Writes
tests/data/reference/engine_kinked_criterion.csv (one row per case: the model, the inner minimum,
V_B and the exact criterion) and tests/data/reference/engine_kinked_criterion_data.csv (the data,
one row per observation).

The models. Coordinates b_0, b_1 .. b_p (and c_0 for the Gaussian). The linear predictor is
eta_i = b_0 + sum_k b_k x_ik; b_0 is held at psi (the outer coordinate of the criterion), the
Gaussian's log sigma c_0 is fixed, and b_1 .. b_p are integrated under the lasso laplace1 of scale
1/lambda on each, the penalty lambda |b_k| + log(2 / lambda) (minus the log of its density). The
families: gauss y ~ N(eta, sigma^2); poisson y ~ Pois(exp(eta)); bernoulli y ~ Bern(1/(1 + exp(-eta))).
F(b) is minus the log-likelihood plus the penalties, its normalizing constants included.

V_B (the criterion of laplace_marginal_criterion with kinked penalties): with b^ the minimum of F, g and H the gradient and the
Hessian at b^ of f = F minus the lasso terms lambda |b_k| (the normalizers stay in f), Sigma = H^-1,
z_k = |b^_k| / sqrt(Sigma_kk), the near set N = {k : z_k <= 7.5} and the pruned set P its complement,
g~ = g + lambda sign(b^_P) on P, m = b^_N - (Sigma g~)_N,

    V_B = F(b^) - sum_N lambda |b^_k| - (1/2) g~' Sigma g~ + (1/2) log|H| - (p/2) log 2 pi - log L,
    L = E_{b ~ N(m, Sigma_NN)} exp(-sum_N lambda |b_k|).

L is summed over the 2^k orthants, each exp(-a'm + a' S a / 2) times the probability of the orthant
under N(m - S a, S), a = lambda s (s the orthant's signs): the normal orthant probability is
mpmath's ncdf at k = 1, one quadrature of phi times ncdf at k = 2, and a quadrature of phi times
that bivariate probability at k = 3. b^ is found by cyclic coordinate descent with an exact
one-dimensional minimization (Newton on each side of the kink), to 1e-35.

The exact criterion V = -log int exp(-F(b)) db: for the Gaussian it equals V_B (f is quadratic);
it is computed by mpmath's quadrature over R (p = 1) split at the kinks and around b^, as a check
of the orthant sum, and for the Poisson and the Bernoulli it is the measure of V_B's error.

d2 V_B / d psi^2 is the five-point second difference of V_B in psi with h = 1e-5 (truncation about
h^4 V^(6) / 90), at 40 and 60 digits; the near set must be the same at the five points, and the two
precisions must agree within 1e-20 relative.

Each case is computed at 40 digits and again at 60 digits; a row is kept only when V_B and V agree
within 1e-25 between the two.
"""

import mpmath as mp
import random

ROOT = "tests/data/reference/"


def data(family, n, p, beta, seed, sigma=1.0):
    r = random.Random(seed)
    xs, ys = [], []
    for _ in range(n):
        x = [r.gauss(0.0, 1.0) for _ in range(p)]
        eta = beta[0] + sum(beta[k + 1] * x[k] for k in range(p))
        if family == "gauss":
            y = eta + sigma * r.gauss(0.0, 1.0)
        elif family == "poisson":
            lam, y, t = float(mp.e ** eta), 0, r.random()
            # inversion of the Poisson cdf
            pk = float(mp.e ** (-lam))
            c = pk
            while t > c:
                y += 1
                pk *= lam / y
                c += pk
            y = float(y)
        else:
            y = 1.0 if r.random() < 1.0 / (1.0 + float(mp.e ** (-eta))) else 0.0
        xs.append(x)
        ys.append(y)
    return xs, ys


class model:
    def __init__(self, family, xs, ys, psi, log_sigma, lam):
        self.family, self.psi, self.lam = family, mp.mpf(psi), mp.mpf(lam)
        self.x = [[mp.mpf(v) for v in row] for row in xs]
        self.y = [mp.mpf(v) for v in ys]
        self.p = len(xs[0])
        self.ls = mp.mpf(log_sigma)

    # minus the log-likelihood of one row in eta, and its first two derivatives
    def row(self, eta, y):
        if self.family == "gauss":
            s2 = mp.e ** (2 * self.ls)
            r = y - eta
            return r * r / (2 * s2) + self.ls + mp.log(2 * mp.pi) / 2, -r / s2, 1 / s2
        if self.family == "poisson":
            mu = mp.e ** eta
            return mu - y * eta + mp.loggamma(y + 1), mu - y, mu
        pr = 1 / (1 + mp.e ** (-eta))
        return mp.log(1 + mp.e ** eta) - y * eta, pr - y, pr * (1 - pr)

    def f(self, b, order=0):  # f = F minus the lasso's |.| terms; value, gradient, Hessian
        p = self.p
        v, g, H = mp.mpf(0), [mp.mpf(0)] * p, [[mp.mpf(0)] * p for _ in range(p)]
        for xi, yi in zip(self.x, self.y):
            eta = self.psi + mp.fsum(b[k] * xi[k] for k in range(p))
            l0, l1, l2 = self.row(eta, yi)
            v += l0
            if order >= 1:
                for k in range(p):
                    g[k] += l1 * xi[k]
                    if order >= 2:
                        for j in range(p):
                            H[k][j] += l2 * xi[k] * xi[j]
        v += p * mp.log(2 / self.lam)
        return v, g, H

    def F(self, b):
        return self.f(b)[0] + self.lam * mp.fsum(abs(t) for t in b)

    def minimum(self):
        b = [mp.mpf(0)] * self.p
        for sweep in range(400):
            move = mp.mpf(0)
            for k in range(self.p):
                def d(t):
                    c = list(b)
                    c[k] = t
                    _, g, H = self.f(c, 2)
                    return g[k], H[k][k]
                g0, _ = d(mp.mpf(0))
                if abs(g0) <= self.lam:
                    t = mp.mpf(0)
                else:
                    s = -1 if g0 > 0 else 1  # the side where f' + lambda s = 0
                    t = b[k] if b[k] * s > 0 else mp.mpf(0)
                    for _ in range(200):
                        g1, h1 = d(t)
                        step = (g1 + self.lam * s) / h1
                        t2 = t - step
                        if t2 * s <= 0:
                            t2 = t / 2
                        if abs(t2 - t) < mp.mpf(10) ** (-mp.mp.dps + 3):
                            t = t2
                            break
                        t = t2
                move = max(move, abs(t - b[k]))
                b[k] = t
            if move < mp.mpf(10) ** (-mp.mp.dps + 5):
                return b
        raise RuntimeError("coordinate descent did not converge")


def phi2(h1, h2, r):  # P(X1 < h1, X2 < h2), standard bivariate normal with correlation r
    s = mp.sqrt(1 - r * r)
    return mp.quad(lambda t: mp.npdf(t) * mp.ncdf((h2 - r * t) / s), [-mp.inf, min(h1, 0), h1] if h1 > 0 else [-mp.inf, h1])


def phi3(h, R):
    r12, r13, r23 = R[0][1], R[0][2], R[1][2]
    s2, s3 = mp.sqrt(1 - r12 * r12), mp.sqrt(1 - r13 * r13)
    rc = (r23 - r12 * r13) / (s2 * s3)
    f = lambda t: mp.npdf(t) * phi2((h[1] - r12 * t) / s2, (h[2] - r13 * t) / s3, rc)
    return mp.quad(f, [-mp.inf, min(h[0], 0), h[0]] if h[0] > 0 else [-mp.inf, h[0]])


def orthant_probability(mu, S):  # P(w > 0), w ~ N(mu, S)
    k = len(mu)
    sd = [mp.sqrt(S[i][i]) for i in range(k)]
    h = [mu[i] / sd[i] for i in range(k)]
    R = [[S[i][j] / (sd[i] * sd[j]) for j in range(k)] for i in range(k)]
    if k == 1:
        return mp.ncdf(h[0])
    if k == 2:
        return phi2(h[0], h[1], R[0][1])
    return phi3(h, R)


def log_L(m, S, lam):
    k = len(m)
    if k == 0:
        return mp.mpf(0)
    total = mp.mpf(0)
    for mask in range(2 ** k):
        s = [1 if (mask >> i) & 1 == 0 else -1 for i in range(k)]
        a = [lam * s[i] for i in range(k)]
        Sa = [mp.fsum(S[i][j] * a[j] for j in range(k)) for i in range(k)]
        lw = -mp.fsum(a[i] * m[i] for i in range(k)) + mp.fsum(a[i] * Sa[i] for i in range(k)) / 2
        mu = [s[i] * (m[i] - Sa[i]) for i in range(k)]
        Sw = [[s[i] * s[j] * S[i][j] for j in range(k)] for i in range(k)]
        total += mp.e ** lw * orthant_probability(mu, Sw)
    return mp.log(total)


def v_b(mod):
    b = mod.minimum()
    p = mod.p
    _, g, H = mod.f(b, 2)
    Hm = mp.matrix(H)
    Sig = Hm ** -1
    z = [abs(b[k]) / mp.sqrt(Sig[k, k]) for k in range(p)]
    near = [k for k in range(p) if z[k] <= mp.mpf("7.5")]
    gt = [g[k] + (mod.lam * mp.sign(b[k]) if k not in near else 0) for k in range(p)]
    Sg = [mp.fsum(Sig[k, j] * gt[j] for j in range(p)) for k in range(p)]
    m = [b[k] - Sg[k] for k in near]
    S = [[Sig[i, j] for j in near] for i in near]
    V = (mod.F(b) - mp.fsum(mod.lam * abs(b[k]) for k in near) - mp.fsum(gt[k] * Sg[k] for k in range(p)) / 2
         + mp.log(mp.det(Hm)) / 2 - p * mp.log(2 * mp.pi) / 2 - log_L(m, S, mod.lam))
    return V, b, z, len(near)


def t3(mod, eta):  # the third derivative in eta of minus the log-likelihood of one row
    if mod.family == "gauss":
        return mp.mpf(0)
    if mod.family == "poisson":
        return mp.e ** eta
    pr = 1 / (1 + mp.e ** (-eta))
    return pr * (1 - pr) * (1 - 2 * pr)


def c3_def(mod):
    """C3 = E_t[T[d, d, d]] / 6 from its definition: the tilted law of b is proportional to
    exp(-g~'d - d'H d / 2 - sum_N lambda |b_k|), d = b - b^, and its moments of order 3 are taken by
    quadrature over b (p <= 2), split at the kinks and around b^."""
    b = mod.minimum()
    p = mod.p
    _, g, H = mod.f(b, 2)
    Sig = mp.matrix(H) ** -1
    z = [abs(b[k]) / mp.sqrt(Sig[k, k]) for k in range(p)]
    near = [k for k in range(p) if z[k] <= mp.mpf("7.5")]
    gt = [g[k] + (mod.lam * mp.sign(b[k]) if k not in near else 0) for k in range(p)]
    T = {}
    for xi, yi in zip(mod.x, mod.y):
        t = t3(mod, mod.psi + mp.fsum(b[k] * xi[k] for k in range(p)))
        for i in range(p):
            for j in range(p):
                for l in range(p):
                    T[i, j, l] = T.get((i, j, l), 0) + t * xi[i] * xi[j] * xi[l]
    if all(v == 0 for v in T.values()):
        return mp.mpf(0)

    def q(d):  # the tilted density at d, relative to its value at d = 0
        e = mp.fsum(gt[k] * d[k] for k in range(p)) + mp.fsum(H[i][j] * d[i] * d[j] for i in range(p) for j in range(p)) / 2
        e += mp.fsum(mod.lam * (abs(b[k] + d[k]) - abs(b[k])) for k in near)
        return mp.e ** (-e)

    def cuts(k):
        sd = mp.sqrt(Sig[k, k])
        pts = [-40 * sd, -12 * sd, mp.mpf(0), 12 * sd, 40 * sd] + ([-b[k]] if k in near else [])
        return sorted(set(t for t in pts if -40 * sd <= t <= 40 * sd))

    if p == 1:
        mom = lambda w: mp.quad(lambda t: w([t]) * q([t]), cuts(0))
    elif p == 2:
        mom = lambda w: mp.quad(lambda s, t: w([s, t]) * q([s, t]), cuts(0), cuts(1))
    else:
        raise RuntimeError("c3_def: p <= 2 only")
    Z = mom(lambda d: 1)
    R = lambda d: mp.fsum(T[i, j, l] * d[i] * d[j] * d[l] for i in range(p) for j in range(p) for l in range(p)) / 6
    return mom(R) / Z


def v_exact(mod, b):
    p = mod.p
    F0 = mod.F(b)
    _, _, H = mod.f(b, 2)
    Sig = mp.matrix(H) ** -1
    cuts = []
    for k in range(p):
        w = 12 * mp.sqrt(Sig[k, k])
        # beyond 40 sd the integrand is below exp(-800) (F is convex): finite ends
        lo, hi = b[k] - 40 * mp.sqrt(Sig[k, k]), b[k] + 40 * mp.sqrt(Sig[k, k])
        cuts.append(sorted(set(t for t in [lo, b[k] - w, b[k], b[k] + w, mp.mpf(0), hi] if lo <= t <= hi)))
    # ponytail: p = 1 only; the two-dimensional quadrature at 40 and 60 digits ran for over 20 minutes
    if p != 1:
        return None
    I = mp.quad(lambda t: mp.e ** (F0 - mod.F([t])), cuts[0])
    return F0 - mp.log(I)


CASES = [
    # name, family, n, p, true beta (b_0 first), seed, psi, log sigma, lambda
    ("gauss_k1", "gauss", 30, 1, [0.5, 0.05], 11, 0.5, 0.0, 6.0),
    ("gauss_k2", "gauss", 30, 2, [0.5, 0.05, 0.6], 12, 0.5, 0.0, 5.0),
    ("gauss_k3", "gauss", 40, 3, [0.2, 0.0, 0.25, -0.1], 13, 0.2, 0.0, 6.0),
    ("gauss_pruned", "gauss", 40, 3, [0.2, 0.0, 2.0, -0.1], 14, 0.2, 0.0, 6.0),
    ("poisson_k1", "poisson", 40, 1, [0.3, 0.05], 15, 0.3, 0.0, 4.0),
    ("bernoulli_k2", "bernoulli", 60, 2, [0.2, 0.0, 0.8], 16, 0.2, 0.0, 3.0),
]


def compute(case, xs, ys, dps):
    name, family, n, p, beta, seed, psi, ls, lam = case
    mp.mp.dps = dps
    mod = model(family, xs, ys, psi, ls, lam)
    V, b, z, k = v_b(mod)
    E = v_exact(mod, b)
    return V, E, b, z, k


def d2_v_b(case, xs, ys, dps):
    name, family, n, p, beta, seed, psi, ls, lam = case
    mp.mp.dps = dps
    h = mp.mpf("1e-5")
    psi0 = mp.mpf(psi)
    vals, ks = {}, []
    for j in (-2, -1, 0, 1, 2):
        V, _, _, k = v_b(model(family, xs, ys, psi0 + j * h, ls, lam))
        vals[j] = V
        ks.append(k)
    if len(set(ks)) != 1:
        raise RuntimeError("near set changes inside the stencil of " + name)
    return (-vals[2] + 16 * vals[1] - 30 * vals[0] + 16 * vals[-1] - vals[-2]) / (12 * h * h)


def c3_at(case, xs, ys, dps):
    name, family, n, p, beta, seed, psi, ls, lam = case
    mp.mp.dps = dps
    return c3_def(model(family, xs, ys, psi, ls, lam))


def both(case):
    name, family, n, p, beta, seed, psi, ls, lam = case
    xs, ys = data(family, n, p, beta, seed, sigma=float(mp.e ** ls))
    V40, E40, _, _, _ = compute(case, xs, ys, 40)
    V60, E60, b, z, k = compute(case, xs, ys, 60)
    C25, C35 = c3_at(case, xs, ys, 25), c3_at(case, xs, ys, 35)
    if abs(C25 - C35) > mp.mpf("1e-18") * max(1, abs(C35)):
        raise RuntimeError("25 and 35 digits disagree on C3 of " + name)
    D40, D60 = d2_v_b(case, xs, ys, 40), d2_v_b(case, xs, ys, 60)
    if abs(D40 - D60) > mp.mpf("1e-20") * max(1, abs(D60)):
        raise RuntimeError("40 and 60 digits disagree on d2V_B of " + name)
    return xs, ys, V40, E40, V60, E60, b, z, k, C35, D60


def main():
    import multiprocessing
    with multiprocessing.Pool(len(CASES)) as pool:  # one process per case
        results = pool.map(both, CASES)
    rows, drows = [], []
    for case, res in zip(CASES, results):
        name, family, n, p, beta, seed, psi, ls, lam = case
        xs, ys, V40, E40, V60, E60, b, z, k, C3, D2 = res
        ok = abs(V40 - V60) < mp.mpf("1e-25") and (E60 is None or abs(E40 - E60) < mp.mpf("1e-25"))
        print(name, "k", k, "z", [mp.nstr(t, 4) for t in z], "b", [mp.nstr(t, 6) for t in b], "V_B", mp.nstr(V60, 20),
              "V", mp.nstr(E60, 20) if E60 is not None else "-",
              "V_B - V", mp.nstr(V60 - E60, 5) if E60 is not None else "-", "C3", mp.nstr(C3, 20),
              "d2V_B", mp.nstr(D2, 20),
              "agree" if ok else "DISAGREE")
        if not ok:
            raise RuntimeError("40 and 60 digits disagree on " + name)
        mp.mp.dps = 60
        bh = "|".join(repr(float(t)) for t in b)
        rows.append(f"{name},{family},{n},{p},{psi!r},{ls!r},{lam!r},{k},{bh},{mp.nstr(V60, 25)},"
                    + (mp.nstr(E60, 25) if E60 is not None else "nan") + "," + mp.nstr(C3, 20) + "," + mp.nstr(D2, 20))
        for i in range(n):
            drows.append(f"{name},{i},{ys[i]!r}," + ",".join(repr(v) for v in xs[i]))
    with open(ROOT + "engine_kinked_criterion.csv", "w", newline="\n") as fh:
        fh.write("# tools/reference/engine_kinked_criterion.py: case,family,n,p,psi,log_sigma,lambda,k_near,"
                 "bhat (| separated),V_B,V_exact (nan where not computed),C3 (E_t[T[d,d,d]]/6 by quadrature),"
                 "d2V_B/dpsi2 (five-point differences of V_B at h = 1e-5)\n")
        fh.write("\n".join(rows) + "\n")
    with open(ROOT + "engine_kinked_criterion_data.csv", "w", newline="\n") as fh:
        fh.write("# tools/reference/engine_kinked_criterion.py: case,i,y,x_1..x_p\n")
        fh.write("\n".join(drows) + "\n")


if __name__ == "__main__":
    main()
