"""mpmath references for the Laplace marginal criterion without outer coordinates
(include/laplace/engine/marginal_criterion.hpp): a Poisson lasso of held strength.

Run with python -I from the repository root. Writes tests/data/reference/engine_criterion_empty_outer.csv (one row per
case) and tests/data/reference/engine_criterion_empty_outer_data.csv (one row per observation).

The model. y_i ~ Pois(exp(b_0 + b_1 x_i)); b_0 has no penalty, b_1 has the lasso laplace1 of scale 1/lambda, the
penalty lambda |b_1| + log(2 / lambda). Both are integrated, nothing is on the criterion.

The value is V_B + C3 as engine_kinked_criterion.py defines them, whose data(), log_L() and row() are used here, with
lambda_0 = 0 for the intercept, which belongs to the coordinates away from a kink. With b^ the minimum of F, g and H the
gradient and the Hessian there of F without its |.| term, Sigma = H^-1, near = (|b^_1| / sqrt(Sigma_11) <= 7.5):
g~_0 = g_0 (zero at the minimum), g~_1 = g_1 when near and g_1 + lambda sign(b^_1) when not,

    V_B = F(b^) - [near] lambda |b^_1| - (1/2) g~' Sigma g~ + (1/2) log|H| - log 2 pi - log L,

L = E exp(-lambda |b_1|) under N(b^_1 - (Sigma g~)_1, Sigma_11) when near and 1 when not; C3 = E_t[T[d, d, d]] / 6 with T the
third derivative of F at b^ and t the tilted law of d = b - b^, by quadrature over the two coordinates.

The exact criterion V = -log int int exp(-F) db_0 db_1. The integral over b_0 is closed: with Y = sum y_i and
A(b_1) = sum exp(b_1 x_i), int exp(Y b_0 - A e^(b_0)) db_0 = Gamma(Y) / A^Y; the one over b_1 is a quadrature split at the kink.

Every number is computed at two precisions, which must agree within 1e-18.
"""

import importlib.util
import os

import mpmath as mp

ROOT = "tests/data/reference/"
spec = importlib.util.spec_from_file_location(
    "kinked", os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine_kinked_criterion.py"))
kinked = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kinked)

# name, n, true (b_0, b_1), seed, lambda
CASES = [("near", 40, [0.3, 0.05], 21, 4.0), ("away", 60, [0.3, 1.0], 22, 4.0)]


def derivatives(x, y, b):  # of F without lambda |b_1|: value without the prior's constant, gradient, Hessian, T
    v, g, H = mp.mpf(0), [mp.mpf(0)] * 2, mp.matrix(2, 2)
    T = {}
    for xi, yi in zip(x, y):
        mu, z = mp.e ** (b[0] + b[1] * xi), (mp.mpf(1), xi)
        v += mu - yi * (b[0] + b[1] * xi) + mp.loggamma(yi + 1)
        for i in range(2):
            g[i] += (mu - yi) * z[i]
            for j in range(2):
                H[i, j] += mu * z[i] * z[j]
                for k in range(2):
                    T[i, j, k] = T.get((i, j, k), mp.mpf(0)) + mu * z[i] * z[j] * z[k]
    return v, g, H, T


def minimum(x, y, lam):
    Y = mp.fsum(y)

    def profile(t):  # b_0 at its minimum given b_1 = t, and the derivative there of the smooth part in b_1
        b0 = mp.log(Y / mp.fsum(mp.e ** (t * xi) for xi in x))
        return b0, derivatives(x, y, [b0, t])[1][1]

    b0, d = profile(mp.mpf(0))
    if abs(d) <= lam:
        return [b0, mp.mpf(0)]
    s = -1 if d > 0 else 1
    t = mp.findroot(lambda t: profile(t)[1] + lam * s, (s * mp.mpf("1e-3"), s * mp.mpf(5)), solver="anderson",
                    tol=mp.mpf(10) ** (-2 * mp.mp.dps + 10))
    if t * s <= 0:
        raise RuntimeError("the root is on the other side of the kink")
    return [profile(t)[0], t]


def criterion(x, y, lam):
    b = minimum(x, y, lam)
    v, g, H, T = derivatives(x, y, b)
    S = H ** -1
    near = abs(b[1]) / mp.sqrt(S[1, 1]) <= mp.mpf("7.5")
    gt = [g[0], g[1] + (0 if near else lam * mp.sign(b[1]))]
    Sg = [S[i, 0] * gt[0] + S[i, 1] * gt[1] for i in range(2)]
    F = v + lam * abs(b[1]) + mp.log(2 / lam)
    vb = F - (gt[0] * Sg[0] + gt[1] * Sg[1]) / 2 + mp.log(mp.det(H)) / 2 - mp.log(2 * mp.pi)
    if near:
        vb -= lam * abs(b[1]) + kinked.log_L([b[1] - Sg[1]], [[S[1, 1]]], lam)

    def q(d0, d1):
        e = gt[0] * d0 + gt[1] * d1 + (H[0, 0] * d0 * d0 + 2 * H[0, 1] * d0 * d1 + H[1, 1] * d1 * d1) / 2
        return mp.e ** (-e - (lam * (abs(b[1] + d1) - abs(b[1])) if near else 0))

    def third(d):
        return mp.fsum(T[i, j, k] * d[i] * d[j] * d[k] for i in range(2) for j in range(2) for k in range(2)) / 6

    sd0, sd1 = 1 / mp.sqrt(H[0, 0]), mp.sqrt(S[1, 1])
    cuts1 = sorted({-20 * sd1, -6 * sd1, mp.mpf(0), 6 * sd1, 20 * sd1} | ({-b[1]} if near else set()))

    def moment(w):  # d_0 around its conditional mean given d_1
        def over_d0(d1):
            c = -H[0, 1] * d1 / H[0, 0]
            return mp.quad(lambda d0: w(d0, d1) * q(d0, d1), [c - 20 * sd0, c - 6 * sd0, c, c + 6 * sd0, c + 20 * sd0])
        return mp.quad(over_d0, cuts1)

    c3 = moment(lambda d0, d1: third((d0, d1))) / moment(lambda d0, d1: 1)
    return b, vb, c3, near


def exact(x, y, lam, b):
    Y = mp.fsum(y)
    const = mp.fsum(mp.loggamma(yi + 1) for yi in y) + mp.log(2 / lam) - mp.loggamma(Y)

    def G(t):
        return lam * abs(t) - t * mp.fsum(yi * xi for xi, yi in zip(x, y)) + Y * mp.log(mp.fsum(mp.e ** (t * xi) for xi in x))

    G0 = G(b[1])
    cuts = sorted({b[1] - 6, b[1] - 1, b[1] - mp.mpf("0.3"), b[1], b[1] + mp.mpf("0.3"), b[1] + 1, b[1] + 6, mp.mpf(0)})
    return const + G0 - mp.log(mp.quad(lambda t: mp.e ** (G0 - G(t)), cuts))


def compute(case, xs, ys, dps):
    mp.mp.dps = dps
    x, y, lam = [mp.mpf(r[0]) for r in xs], [mp.mpf(v) for v in ys], mp.mpf(case[4])
    b, vb, c3, near = criterion(x, y, lam)
    return b, vb, c3, near, exact(x, y, lam, b)


def main():
    rows, drows = [], []
    for case in CASES:
        name, n, beta, seed, lam = case
        xs, ys = kinked.data("poisson", n, 1, beta, seed)
        a, r = compute(case, xs, ys, 25), compute(case, xs, ys, 32)
        for u, v in zip((*a[0], a[1], a[2], a[4]), (*r[0], r[1], r[2], r[4])):
            if abs(u - v) > mp.mpf("1e-18") * max(1, abs(v)):
                raise RuntimeError(f"25 and 32 digits disagree on {name}: {u} {v}")
        b, vb, c3, near, v = r
        print(name, "b", mp.nstr(b[0], 17), mp.nstr(b[1], 17), "near", near, "V_B", mp.nstr(vb, 20), "C3", mp.nstr(c3, 20), "V",
              mp.nstr(v, 20), "V_B - V", mp.nstr(vb - v, 5), "V_B + C3 - V", mp.nstr(vb + c3 - v, 5))
        rows.append(f"{name},{n},{lam!r},{int(near)},{mp.nstr(b[0], 20)},{mp.nstr(b[1], 20)},{mp.nstr(vb, 20)},"
                    f"{mp.nstr(c3, 20)},{mp.nstr(v, 20)}")
        drows += [f"{name},{ys[i]!r},{xs[i][0]!r}" for i in range(n)]
    with open(ROOT + "engine_criterion_empty_outer.csv", "w", newline="\n") as fh:
        fh.write("# tools/reference/engine_criterion_empty_outer.py: case,n,lambda,near,b_0,b_1,V_B,C3,V_exact\n")
        fh.write("\n".join(rows) + "\n")
    with open(ROOT + "engine_criterion_empty_outer_data.csv", "w", newline="\n") as fh:
        fh.write("# tools/reference/engine_criterion_empty_outer.py: case,y,x\n")
        fh.write("\n".join(drows) + "\n")


if __name__ == "__main__":
    main()
