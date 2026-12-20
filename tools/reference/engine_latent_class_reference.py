"""References of a latent class per group (row_reduction_kind::log_sum_exp), from the definition.

Group g has one class k, drawn once with probabilities pi = softmax(a_0, .., a_{K-2}, 0); given the class the units
of the group are independent with law f_k. The group's likelihood is the sum over its classes,
L_g = sum_k pi_k prod_{i in g} f_k(y_i), and F(c) = -sum_g log L_g. Three models, r_g a random intercept per group:

  p2: K = 2, y ~ Poisson(mu_k), log mu_k = b_k0 + b_k1 x + r_g; c = (b00, b01, b10, b11, a, r_0 .. r_5), N = 11.
      Groups 0-4 simulated (NumPy default_rng(53), the sizes of SIZES_P2); group 5 is fixed, with counts far in
      class 0's upper tail, so that its log-likelihood ratio between the classes is large (|Delta| printed).
  p3: K = 3, y ~ Poisson(mu_k), mu_0 = exp(eta_0), mu_1 = exp(eta_1), mu_2 = eta_1 (identity),
      eta_k = b_k0 + b_k1 x + r_g; c = (b00, b01, b10, b11, a0, a1, r_0 .. r_3), N = 10; default_rng(57).
  g2: K = 2, y ~ N(mu_k, sigma), mu_k = b_k0 + b_k1 x + r_g, log sigma = s shared by the classes;
      c = (b00, b01, b10, b11, s, a, r_0 .. r_3), N = 10; default_rng(59).

1. Inner (every model): F, its gradient and Hessian by mpmath's differences (mp.diff) at 60 digits at X_INNER.
   With it, the complete-data information sum_g sum_k p_gk (-hess A_gk) at X_INNER, each Hessian by mp.diff of
   A_gk at 40 digits (engine_latent_class_complete_<m>.csv: kind C, i, j, hi, lo, the lower triangle).
2. Criterion (p2, unless --inner-only): with r_g ~ N(0, tau^2), tau = exp(u), the inner objective
   F(c) + sum_g (r_g^2 / (2 tau^2) + log tau + log(2 pi) / 2), Newton from X_START to its minimum chat, and
   V(u) = F(chat; u) + (1/2) log det H - (N/2) log(2 pi), H the Hessian at chat; V' and V'' by mp.diff of V (each
   evaluation an inner solve), at u0 = log 0.4, at 40 and 60 digits; exits with status 1 if Newton does not
   converge, H is not positive definite, or the two precisions differ by more than 1e-20 max(1, |value|).

Writes tests/data/reference/engine_latent_class_data_<m>.csv (group, x, y), engine_latent_class_inner_<m>.csv
(kind, i, j, hi, lo: x the point, F, g, H the lower triangle) and engine_latent_class_criterion_p2.csv (kind, i,
hi, lo: V, dV, d2V, xhat). Run with python -I from the repository root; mpmath 1.3.0, NumPy.
"""
import os
import sys

import mpmath as mp
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REF = os.path.join(ROOT, "tests", "data", "reference")


def log_poisson(y, mu):
    return y * mp.log(mu) - mu - mp.loggamma(y + 1)


def log_gauss(y, mu, sigma):
    return -mp.log(2 * mp.pi) / 2 - mp.log(sigma) - (y - mu) ** 2 / (2 * sigma ** 2)


def lse(v):
    m = max(v)
    return m + mp.log(sum(mp.exp(t - m) for t in v))


def simulate_p2():
    sizes = (6, 8, 5, 7, 6)
    truth = dict(b=((0.2, 0.3), (1.6, 0.3)), pi0=0.5, tau=0.3)
    rng = np.random.default_rng(53)
    r = rng.normal(0.0, truth["tau"], len(sizes))
    rows = []
    for g, n in enumerate(sizes):
        k = 0 if rng.random() < truth["pi0"] else 1
        for _ in range(n):
            x = float(rng.normal())
            b0, b1 = truth["b"][k]
            rows.append((g, x, float(rng.poisson(np.exp(b0 + b1 * x + r[g])))))
    for x, y in ((0.25, 60.0), (-0.5, 20.0), (1.0, 25.0), (0.0, 15.0)):  # group 5: nearly certainly class 1
        rows.append((5, x, y))
    return rows


def simulate_p3():
    truth = dict(b=((0.1, 0.4), (1.5, 0.2)), pi=(0.3, 0.3, 0.4), tau=0.2)
    rng = np.random.default_rng(57)
    r = rng.normal(0.0, truth["tau"], 4)
    rows = []
    for g in range(4):
        k = int(rng.choice(3, p=truth["pi"]))
        for _ in range(5):
            x = float(rng.normal())
            e0 = truth["b"][0][0] + truth["b"][0][1] * x + r[g]
            e1 = truth["b"][1][0] + truth["b"][1][1] * x + r[g]
            mu = (np.exp(e0), np.exp(e1), e1)[k]
            rows.append((g, x, float(rng.poisson(mu))))
    return rows


def simulate_g2():
    truth = dict(b=((0.0, 1.0), (2.0, -0.5)), sigma=0.7, pi0=0.5, tau=0.5)
    rng = np.random.default_rng(59)
    r = rng.normal(0.0, truth["tau"], 4)
    rows = []
    for g in range(4):
        k = 0 if rng.random() < truth["pi0"] else 1
        for _ in range(6):
            x = float(rng.normal())
            b0, b1 = truth["b"][k]
            rows.append((g, x, float(b0 + b1 * x + r[g] + truth["sigma"] * rng.normal())))
    return rows


class model:
    def __init__(self, name, rows, n_global, x_inner, x_start=None):
        self.name, self.rows, self.n_global = name, rows, n_global
        self.G = 1 + max(g for g, _, _ in rows)
        self.N = n_global + self.G
        self.x_inner, self.x_start = x_inner, x_start

    def class_terms(self, c, g):  # A_k without the prior: sum over the group's units of log f_k
        raise NotImplementedError

    def log_pi(self, c):
        raise NotImplementedError

    def loglik(self, c):
        lp = self.log_pi(c)
        return sum(lse([lp[k] + a for k, a in enumerate(self.class_terms(c, g))]) for g in range(self.G))

    def delta(self, c):  # per group, the largest minus the smallest A_k
        lp = self.log_pi(c)
        out = []
        for g in range(self.G):
            A = [lp[k] + a for k, a in enumerate(self.class_terms(c, g))]
            out.append(max(A) - min(A))
        return out


class p2(model):
    def class_terms(self, c, g):
        b00, b01, b10, b11 = c[:4]
        r = c[5 + g]
        t0 = t1 = mp.mpf(0)
        for gg, x, y in self.rows:
            if gg == g:
                t0 += log_poisson(y, mp.exp(b00 + b01 * x + r))
                t1 += log_poisson(y, mp.exp(b10 + b11 * x + r))
        return [t0, t1]

    def log_pi(self, c):
        a = c[4]
        h = lse([a, mp.mpf(0)])
        return [a - h, -h]


class p3(model):
    def class_terms(self, c, g):
        b00, b01, b10, b11 = c[:4]
        r = c[6 + g]
        t = [mp.mpf(0)] * 3
        for gg, x, y in self.rows:
            if gg == g:
                e0, e1 = b00 + b01 * x + r, b10 + b11 * x + r
                t = [t[0] + log_poisson(y, mp.exp(e0)), t[1] + log_poisson(y, mp.exp(e1)), t[2] + log_poisson(y, e1)]
        return t

    def log_pi(self, c):
        u = [c[4], c[5], mp.mpf(0)]
        h = lse(u)
        return [v - h for v in u]


class g2(model):
    def class_terms(self, c, g):
        b00, b01, b10, b11, s = c[:5]
        r = c[6 + g]
        sigma = mp.exp(s)
        t0 = t1 = mp.mpf(0)
        for gg, x, y in self.rows:
            if gg == g:
                t0 += log_gauss(y, b00 + b01 * x + r, sigma)
                t1 += log_gauss(y, b10 + b11 * x + r, sigma)
        return [t0, t1]

    def log_pi(self, c):
        a = c[5]
        h = lse([a, mp.mpf(0)])
        return [a - h, -h]


MODELS = [
    p2("p2", simulate_p2(), 5, ("0.15", "0.3", "1.5", "0.25", "0.2", "0.1", "-0.2", "0.05", "0.15", "-0.1", "0.3"),
       ("0.1", "0.25", "1.4", "0.35", "0", "0", "0", "0", "0", "0", "0")),
    p3("p3", simulate_p3(), 6, ("0.2", "0.35", "1.4", "0.15", "0.3", "-0.2", "0.1", "-0.15", "0.05", "0.2")),
    g2("g2", simulate_g2(), 6, ("0.1", "0.9", "1.8", "-0.4", "-0.3", "0.2", "0.3", "-0.4", "0.1", "0.2")),
]


def objective(m, c, u=None):
    F = -m.loglik(c)
    if u is not None:
        for g in range(m.G):
            F += c[m.n_global + g] ** 2 / (2 * mp.exp(2 * u)) + u + mp.log(2 * mp.pi) / 2
    return F


def gradient(m, c, u=None):
    f = lambda *v: objective(m, list(v), u)
    return mp.matrix([mp.diff(f, c, tuple(int(k == i) for k in range(m.N))) for i in range(m.N)])


def hessian(m, c, u=None):
    f = lambda *v: objective(m, list(v), u)
    H = mp.matrix(m.N, m.N)
    for i in range(m.N):
        for j in range(i + 1):
            H[i, j] = H[j, i] = mp.diff(f, c, tuple((k == i) + (k == j) for k in range(m.N)))
    return H


def inner(m, u):
    # Newton with backtracking on F; H shifted towards the identity while it is not positive definite
    N = m.N
    x = [mp.mpf(v) for v in m.x_start]
    f = objective(m, x, u)
    for _ in range(100):
        H = hessian(m, x, u)
        shift = mp.mpf(0)
        while True:
            try:
                mp.cholesky(H + shift * mp.eye(N))
                break
            except (ZeroDivisionError, ValueError):
                shift = max(2 * shift, mp.mpf("1e-3"))
        step = mp.lu_solve(H + shift * mp.eye(N), gradient(m, x, u))
        t = mp.mpf(1)
        while True:
            xn = [x[j] - t * step[j] for j in range(N)]
            fn = objective(m, xn, u)
            if fn <= f + mp.mpf(10) ** (-(mp.mp.dps - 10)) or t < mp.mpf("1e-12"):
                break
            t /= 2
        x, f = xn, fn
        if shift == 0 and t == 1 and mp.norm(step) < mp.mpf(10) ** (-(mp.mp.dps - 8)):
            break
    else:
        print("no convergence")
        sys.exit(1)
    H = hessian(m, x, u)
    try:
        mp.cholesky(H)
    except (ZeroDivisionError, ValueError):
        print("H not positive definite")
        sys.exit(1)
    return x, H


def V(m, u):
    x, H = inner(m, u)
    return objective(m, x, u) + mp.log(mp.det(H)) / 2 - m.N * mp.log(2 * mp.pi) / 2


def at(m, dps):
    mp.mp.dps = dps + 20
    u0 = mp.log(mp.mpf("0.4"))
    v = V(m, u0)
    d1 = mp.diff(lambda t: V(m, t), u0, 1)
    d2 = mp.diff(lambda t: V(m, t), u0, 2)
    xh, _ = inner(m, u0)
    print(m.name, "Delta at xhat:", [mp.nstr(t, 4) for t in m.delta(xh)])
    mp.mp.dps = dps
    return [+v], [+d1], [+d2], [+t for t in xh]


def split(v):
    h = float(v)
    return h, float(v - mp.mpf(h))


def write_data(m):
    with open(os.path.join(REF, "engine_latent_class_data_%s.csv" % m.name), "w", newline="\n") as fh:
        fh.write("group,x,y\n")
        for g, x, y in m.rows:
            fh.write("%d,%s,%s\n" % (g, float(x).hex(), float(y).hex()))


def write_inner(m):
    mp.mp.dps = 60
    c = [mp.mpf(float(v)) for v in m.x_inner]  # the point as doubles, as the test reads it
    F, g, H = objective(m, c), gradient(m, c), hessian(m, c)
    with open(os.path.join(REF, "engine_latent_class_inner_%s.csv" % m.name), "w", newline="\n") as fh:
        fh.write("kind,i,j,hi,lo\n")
        for i, v in enumerate(c):
            fh.write("x,%d,0,%s,%s\n" % ((i,) + tuple(t.hex() for t in split(v))))
        fh.write("F,0,0,%s,%s\n" % tuple(t.hex() for t in split(F)))
        for i in range(m.N):
            fh.write("g,%d,0,%s,%s\n" % ((i,) + tuple(t.hex() for t in split(g[i]))))
        for i in range(m.N):
            for j in range(i + 1):
                fh.write("H,%d,%d,%s,%s\n" % ((i, j) + tuple(t.hex() for t in split(H[i, j]))))
    print(m.name, "inner: F", mp.nstr(F, 20), "Delta:", [mp.nstr(t, 4) for t in m.delta(c)])


def complete_data(m, c):
    # sum over the groups and classes of p_gk (-hess A_gk), each Hessian by mp.diff of A_gk = log pi_k + class term
    N = m.N
    C = mp.matrix(N, N)
    for g in range(m.G):
        A = [m.log_pi(c)[k] + t for k, t in enumerate(m.class_terms(c, g))]
        F = lse(A)
        for k in range(len(A)):
            pk = mp.exp(A[k] - F)
            f = lambda *v: m.log_pi(list(v))[k] + m.class_terms(list(v), g)[k]
            for i in range(N):
                for j in range(i + 1):
                    C[i, j] -= pk * mp.diff(f, c, tuple((t == i) + (t == j) for t in range(N)))
                    C[j, i] = C[i, j]
    return C


def write_complete(m):
    mp.mp.dps = 40
    c = [mp.mpf(float(v)) for v in m.x_inner]
    C = complete_data(m, c)
    with open(os.path.join(REF, "engine_latent_class_complete_%s.csv" % m.name), "w", newline="\n") as fh:
        fh.write("kind,i,j,hi,lo\n")
        for i in range(m.N):
            for j in range(i + 1):
                fh.write("C,%d,%d,%s,%s\n" % ((i, j) + tuple(t.hex() for t in split(C[i, j]))))
    print(m.name, "complete-data information: min eigenvalue", mp.nstr(min(mp.eigsy(C)[0]), 4))


def write_criterion(m):
    lo_, hi_ = at(m, 40), at(m, 60)
    worst = mp.mpf(0)
    for a_, b_ in zip(lo_, hi_):
        for p, q in zip(a_, b_):
            worst = max(worst, abs(p - q) / max(1, abs(q)))
    print("40 vs 60 digits:", mp.nstr(worst, 3))
    if worst > mp.mpf("1e-20"):
        print("precisions differ")
        sys.exit(1)
    mp.mp.dps = 60
    with open(os.path.join(REF, "engine_latent_class_criterion_%s.csv" % m.name), "w", newline="\n") as fh:
        fh.write("kind,i,hi,lo\n")
        for kind, vals in zip(("V", "dV", "d2V", "xhat"), hi_):
            for i, v in enumerate(vals):
                h, l = split(v)
                fh.write("%s,%d,%s,%s\n" % (kind, i, h.hex(), l.hex()))
    print("V", mp.nstr(hi_[0][0], 20), "dV", mp.nstr(hi_[1][0], 20), "d2V", mp.nstr(hi_[2][0], 20))
    print("xhat", [mp.nstr(t, 8) for t in hi_[3]])


def main():
    for m in MODELS:
        write_data(m)
        write_inner(m)
        write_complete(m)
    if "--inner-only" not in sys.argv:
        write_criterion(MODELS[0])


if __name__ == "__main__":
    main()
