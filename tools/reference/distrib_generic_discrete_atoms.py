"""mpmath references for the generic discrete expectation over laws with atoms that a sweep from the
parent's centre may not reach: atom_mixture with one atom at 0, adjusted or inflated, over a discrete
parent, from the DEFINITION.

Usage (from the repository root):  python -I tools/reference/distrib_generic_discrete_atoms.py

The atom's mass is pi0 = e^u / (1 + e^u) and the parent's cell pi1 = 1 / (1 + e^u) (the alr coordinate
u); with p the parent's mass and R = 1 - p(0),

    adjusted:  q(0) = pi0,            q(y) = pi1 p(y) / R  (y >= 1),
    inflated:  q(0) = pi0 + pi1 p(0), q(y) = pi1 p(y)      (y >= 1).

Every quantity is a sum over the whole support (betabinom) or until the terms fall below 2^-(PREC + 20)
of the largest past the mean (negbin2), at PREC bits:

    E[Y], E[Y^2], E[1] and E[1 / (1 + Y)] (whose integrand is not zero at the atom), and the expected
    information sum_y q s s^T in (parent's parameters, u),

with the parent's scores in closed form by digammas (betabinom in (mu, sigma); negbin2 in (mu, theta),
the shape theta) and the wrapper's scores by the chain rule through q above.

Writes tests/data/reference/distrib_generic_discrete_atoms.csv, one row per quantity:
    mode (adj, infl), parent (bb, nb2), p1, p2, n, u, what, i, j, value
with what = mean, second (E[Y^2]), total (E[1]), recip (E[1 / (1 + Y)]) or info (component i <= j), p1, p2, u, value as hexadecimal doubles,
n an integer (0 for negbin2).
"""
from pathlib import Path

import mpmath as mp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_generic_discrete_atoms.csv"
PREC = 200

# betabinom (0.3, 0.01, 1000): the parent's mass near 300, the atom at 0 beyond the sweep's stop;
# negbin2 (0.5, 1): the sweep reaches the atom
CELLS = [("bb", (0.3, 0.01, 1000)), ("nb2", (0.5, 1.0))]
US = (-3.0, 0.0, 3.0)


def nb_terms(m, r):
    m, r = mp.mpf(m), mp.mpf(r)
    lr0, lm0, psr = r * mp.log(r / (r + m)), mp.log(m / (r + m)), mp.digamma(r)
    out, big, y = [], mp.mpf(0), 0
    while True:
        p = mp.exp(mp.loggamma(y + r) - mp.loggamma(r) - mp.loggamma(y + 1) + lr0 + y * lm0)
        big = max(big, p)
        out.append((p, [y / m - (y + r) / (r + m),
                        mp.digamma(y + r) - psr + mp.log(r / (r + m)) + 1 - (y + r) / (r + m)]))
        if y > m and p < big * mp.mpf(2) ** (-PREC - 20):
            return out
        y += 1


def bb_terms(mu, s, n):
    mu, s = mp.mpf(mu), mp.mpf(s)
    a, b = mu / s, (1 - mu) / s
    l0 = mp.loggamma(n + 1) + mp.loggamma(a + b) - mp.loggamma(a) - mp.loggamma(b) - mp.loggamma(n + a + b)
    psa, psb, dn = mp.digamma(a), mp.digamma(b), mp.digamma(n + 1 / s) - mp.digamma(1 / s)
    out = []
    for y in range(n + 1):
        p = mp.exp(l0 + mp.loggamma(y + a) + mp.loggamma(n - y + b) - mp.loggamma(y + 1) - mp.loggamma(n - y + 1))
        Ha, Hb = mp.digamma(y + a) - psa, mp.digamma(n - y + b) - psb
        out.append((p, [(Ha - Hb) / s, -(mu * Ha + (1 - mu) * Hb - dn) / (s * s)]))
    return out


def quantities(terms, mode, u):
    p0, s0 = terms[0]
    u = mp.mpf(u)
    pi0, pi1 = mp.exp(u) / (1 + mp.exp(u)), 1 / (1 + mp.exp(u))
    R = 1 - p0
    dlogR = [-p0 * s0[k] / R for k in range(2)]
    I = [[mp.mpf(0)] * 3 for _ in range(3)]
    mean = second = total = recip = mp.mpf(0)
    for y, (p, s) in enumerate(terms):
        if mode == "adj":
            q, sc = (pi0, [0, 0, pi1]) if y == 0 else (pi1 * p / R, [s[0] - dlogR[0], s[1] - dlogR[1], -pi0])
        elif y == 0:
            q = pi0 + pi1 * p0
            sc = [pi1 * p0 * s0[0] / q, pi1 * p0 * s0[1] / q, pi0 * pi1 * (1 - p0) / q]
        else:
            q, sc = pi1 * p, [s[0], s[1], -pi0]
        mean += q * y
        second += q * y * y
        total += q
        recip += q / (1 + y)
        for i in range(3):
            for j in range(3):
                I[i][j] += q * sc[i] * sc[j]
    return mean, second, total, recip, I


def hexd(x):
    return float(x).hex()


if __name__ == "__main__":
    mp.mp.prec = PREC
    rows = ["mode,parent,p1,p2,n,u,what,i,j,value"]
    for parent, par in CELLS:
        terms = bb_terms(*par) if parent == "bb" else nb_terms(*par)
        n = par[2] if parent == "bb" else 0
        for mode in ("adj", "infl"):
            for u in US:
                mean, second, total, recip, I = quantities(terms, mode, u)
                head = f"{mode},{parent},{hexd(par[0])},{hexd(par[1])},{n},{hexd(u)}"
                rows.append(f"{head},mean,0,0,{hexd(mean)}")
                rows.append(f"{head},second,0,0,{hexd(second)}")
                rows.append(f"{head},total,0,0,{hexd(total)}")
                rows.append(f"{head},recip,0,0,{hexd(recip)}")
                for i in range(3):
                    for j in range(i, 3):
                        rows.append(f"{head},info,{i},{j},{hexd(I[i][j])}")
        print("done", parent, par, flush=True)
    with open(OUT, "w", newline="\n") as f:
        f.write("\n".join(rows) + "\n")
    print("wrote", OUT)
