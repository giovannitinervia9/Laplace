"""Reference joint scaled score u = I^(-d) s of a Student t and its derivatives to order 4 in the predictors.

Student t with location mu, scale sigma and degrees of freedom nu, on three predictors
eta = (eta_0, eta_1, eta_2) with mu = eta_0, sigma = exp(eta_1), nu = exp(eta_2). For a block U of
predictors, s_j = dl/deta_(U_j) (the log-density differentiated by SymPy) and
I_ab = sum_(j,k) Ifish_jk(theta) dtheta_j/deta_(U_a) dtheta_k/deta_(U_b), with Ifish the expected information
in (mu, sigma, nu) in closed form:
    I_mumu = (nu + 1) / ((nu + 3) sigma^2),   I_sigsig = 2 nu / ((nu + 3) sigma^2),
    I_signu = -2 / ((nu + 1) (nu + 3) sigma), I_nunu = (psi'(nu/2) - psi'((nu + 1)/2)) / 4
                                                       - (nu + 5) / (2 nu (nu + 1) (nu + 3)),
and I_mumu's cross entries 0; the closed form is checked against mp.quad of E[score score'] at two points.
u = V diag(lambda^(-d)) V' s with I = V diag(lambda) V' by mp.eigsy. Every derivative of u in eta of total
order 0 to 4 is taken by mp.diff, at 40 and 60 decimal digits; the two must agree to 1e-20 relative to
max(1, |value|), else the script exits with status 1.

Blocks: U = (1, 2) (log sigma, log nu; n_u = 2) and U = (0, 1, 2) (n_u = 3); d in {1, 0.5, 0.37, -0.5};
two points (y, eta_0, eta_1, eta_2).

Writes tests/data/reference/engine_joint_score.csv (header block,d,point,j,tuple,hi,lo; tuple the sorted
predictor indices joined by ';', empty for the value) and engine_joint_score_points.csv (point,y,eta0,eta1,eta2
as hex doubles). Run with python -I from the repository root (SymPy 1.14.0, mpmath 1.3.0).
"""

import itertools
import sys

import mpmath as mp
import sympy as sp

BLOCKS = {"b2": (1, 2), "b3": (0, 1, 2)}
D_VALUES = ("1", "0.5", "0.37", "-0.5")
POINTS = (("0.7", "0.2", "-0.3", "1.2"), ("-1.9", "-0.4", "0.25", "0.6"))

y_s, e0, e1, e2 = sp.symbols("y e0 e1 e2", real=True)
mu_s, sig_s, nu_s = e0, sp.exp(e1), sp.exp(e2)
logpdf = (sp.loggamma((nu_s + 1) / 2) - sp.loggamma(nu_s / 2) - sp.log(nu_s * sp.pi) / 2 - sp.log(sig_s)
          - (nu_s + 1) / 2 * sp.log(1 + ((y_s - mu_s) / sig_s) ** 2 / nu_s))
ETA = (e0, e1, e2)
score_f = [sp.lambdify((y_s, e0, e1, e2), sp.diff(logpdf, v), "mpmath") for v in ETA]


def fisher(mu, sig, nu):
    i_mm = (nu + 1) / ((nu + 3) * sig ** 2)
    i_ss = 2 * nu / ((nu + 3) * sig ** 2)
    i_sn = -2 / ((nu + 1) * (nu + 3) * sig)
    i_nn = (mp.psi(1, nu / 2) - mp.psi(1, (nu + 1) / 2)) / 4 - (nu + 5) / (2 * nu * (nu + 1) * (nu + 3))
    return [[i_mm, 0, 0], [0, i_ss, i_sn], [0, i_sn, i_nn]]


def check_fisher():
    th = sp.symbols("m s n", positive=True)
    lp = (sp.loggamma((th[2] + 1) / 2) - sp.loggamma(th[2] / 2) - sp.log(th[2] * sp.pi) / 2 - sp.log(th[1])
          - (th[2] + 1) / 2 * sp.log(1 + ((y_s - th[0]) / th[1]) ** 2 / th[2]))
    sc = [sp.lambdify((y_s,) + th, sp.diff(lp, t), "mpmath") for t in th]
    for (m, s, n) in (("0.3", "1.4", "4.5"), ("-1", "0.6", "2.2")):
        m, s, n = mp.mpf(m), mp.mpf(s), mp.mpf(n)
        dens = lambda y: mp.exp(sp.lambdify(y_s, lp.subs({th[0]: m, th[1]: s, th[2]: n}), "mpmath")(y))
        ref = fisher(m, s, n)
        for a in range(3):
            for b in range(a, 3):
                v = mp.quad(lambda y: sc[a](y, m, s, n) * sc[b](y, m, s, n) * dens(y), [-mp.inf, m, mp.inf])
                if abs(v - ref[a][b]) > mp.mpf(10) ** (-mp.mp.dps + 8) * max(1, abs(v)):
                    print("FAIL: closed-form information differs from quadrature at", a, b, v, ref[a][b])
                    sys.exit(1)


def u_vec(block, d, y, x):
    mu, sig, nu = x[0], mp.exp(x[1]), mp.exp(x[2])
    jac = (1, sig, nu)
    fi = fisher(mu, sig, nu)
    n = len(block)
    I = mp.matrix(n, n)
    for a in range(n):
        for b in range(n):
            I[a, b] = fi[block[a]][block[b]] * jac[block[a]] * jac[block[b]]
    lam, V = mp.eigsy(I)
    F = V * mp.diag([l ** (-d) for l in lam]) * V.T
    s = mp.matrix([score_f[block[j]](y, *x) for j in range(n)])
    return F * s


def tuples():
    for m in range(5):
        for t in itertools.combinations_with_replacement(range(3), m):
            yield t


def compute(dps):
    mp.mp.dps = dps
    out = {}
    for bname, block in BLOCKS.items():
        for dstr in D_VALUES:
            d = mp.mpf(dstr)
            for pi, pt in enumerate(POINTS):
                y = mp.mpf(pt[0])
                x0 = [mp.mpf(v) for v in pt[1:]]
                for j in range(len(block)):
                    f = lambda a, b, c, j=j: u_vec(block, d, y, [a, b, c])[j]
                    for t in tuples():
                        orders = tuple(t.count(k) for k in range(3))
                        out[(bname, dstr, pi, j, t)] = mp.diff(f, x0, orders) if t else f(*x0)
    return out


def hilo(v):
    hi = float(v)
    return hi.hex(), float(v - mp.mpf(hi)).hex()


def main():
    mp.mp.dps = 40
    check_fisher()
    lo, hi = compute(40), compute(60)
    worst = mp.mpf(0)
    for k in hi:
        r = abs(hi[k] - lo[k]) / max(1, abs(hi[k]))
        worst = max(worst, r)
        if r > mp.mpf("1e-20"):
            print("FAIL: 40 and 60 digits differ at", k, r)
            sys.exit(1)
    with open("tests/data/reference/engine_joint_score.csv", "w", newline="\n") as f:
        f.write("block,d,point,j,tuple,hi,lo\n")
        for k in sorted(hi):
            h, l = hilo(hi[k])
            f.write("%s,%s,%d,%d,%s,%s,%s\n" % (k[0], k[1], k[2], k[3], ";".join(map(str, k[4])), h, l))
    with open("tests/data/reference/engine_joint_score_points.csv", "w", newline="\n") as f:
        f.write("point,y,eta0,eta1,eta2\n")
        for pi, pt in enumerate(POINTS):
            f.write("%d,%s\n" % (pi, ",".join(float(mp.mpf(v)).hex() for v in pt)))
    print("ok, max rel diff (40 vs 60 digits):", mp.nstr(worst, 6))


if __name__ == "__main__":
    main()
