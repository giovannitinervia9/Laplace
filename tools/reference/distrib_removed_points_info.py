"""mpmath references for the expected information of a discrete law renormalized off a finite set of its
points, and its derivatives to order 4, from the DEFINITION: the truncation y >= L of a law, and the law
with every atom adjusted.

Usage (from the repository root):  python -I tools/reference/distrib_removed_points_info.py

With p the parent's mass:

    truncation y >= L:  q(y) = p(y) / R for y >= L,  R = 1 - sum_(y < L) p(y);
    adjusted atoms at c_j with alr coordinates u_j:  q(c_j) = pi_j,  q(y) = pi_N p(y) / R otherwise,
        R = 1 - sum_j p(c_j),  pi_j = e^(u_j) / (1 + sum_m e^(u_m)),  pi_N = 1 / (1 + sum_m e^(u_m)),

and I_ab = sum_y q(y) (-d_a d_b log q(y)) over the support, until the terms fall below 2^-(PREC + 20) of
the first one past the last removed point. The derivatives come from exact truncated power series in the
parameter offsets (the parent's parameters, then u), built by the machinery of
distrib_atom_inflated_info.py (log-gamma through its Taylor coefficients; logarithms, exponentials and
reciprocals of series through their own expansions): no finite difference, no Bell polynomial and no
information of the parent is involved. The parents are poisson (mu) and negbin2 (mu, theta), with the
log masses written in that script.

The cells: a few inside the closed route's region and, for each parameter line (parent, theta, L) along
which the ratio A = tr(I) / (R tr(I_T)) crosses 10, the two points mu = mu* (1 -+ 0.01) on either side of
the crossing mu* (A > 10 below it, A < 10 above it).

Writes tests/data/reference/distrib_removed_points_info.csv, one row per component:
    wrapper (trunc, adj), parent (nb2, po), p1, p2, L, c, u, k, pair, comp, value
with L the truncation point (0 for adj), c and u the atom points and coordinates joined by ";" (0 for
trunc), p1, p2, c, u and value hexadecimal doubles (p2 = 0 for poisson), k the derivative order 0 .. 4,
pair the packed index of (a, b) with a <= b over the law's parameters (the parent's, then u), comp the
packed index of the sorted multi-index of order k in lexicographic order (0 at k = 0).
"""
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import distrib_atom_inflated_info as S  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_removed_points_info.csv"

# the crossings of A = 10 along mu: (parent, theta, L, mu*)
CROSSINGS = [
    ("po", 0.0, 1, 0.20714650294424986),
    ("nb2", 0.1, 1, 0.020699640646549802),
    ("nb2", 1.0, 1, 0.11079410305660856),
    ("nb2", 10.0, 1, 0.19068418262150025),
    ("po", 0.0, 2, 0.89800423744845914),
    ("nb2", 0.1, 2, 0.07175422892803246),
    ("nb2", 1.0, 2, 0.44508687061448604),
    ("nb2", 10.0, 2, 0.81870640161331476),
    ("po", 0.0, 4, 2.5777847505020102),
    ("nb2", 0.1, 4, 0.18945811695846701),
    ("nb2", 1.0, 4, 1.112172649397142),
]

# (wrapper, parent, parameters, L, atom points, alr coordinates)
CELLS = [
    ("trunc", "po", (0.5,), 1, (), ()),
    ("trunc", "po", (2.0,), 2, (), ()),
    ("trunc", "po", (10.0,), 4, (), ()),
    ("trunc", "po", (50.0,), 2, (), ()),
    ("trunc", "nb2", (0.5, 1.0), 2, (), ()),
    ("trunc", "nb2", (5.0, 1.0), 4, (), ()),
    ("trunc", "nb2", (33.0, 1.6), 1, (), ()),
    ("adj", "po", (2.0,), 0, (0.0,), (-1.0,)),
    ("adj", "po", (3.0,), 0, (0.0, 3.0), (0.5, -1.0)),
    ("adj", "po", (3.0,), 0, (0.0, 2.5), (0.0, 1.0)),
    ("adj", "nb2", (2.0, 1.5), 0, (0.0,), (2.0,)),
    ("adj", "nb2", (0.5, 1.0), 0, (0.0, 1.0), (0.5, -0.5)),
] + [
    ("trunc", p, (round(m * s, 6),) if p == "po" else (round(m * s, 6), t), L, (), ())
    for p, t, L, m in CROSSINGS for s in (0.99, 1.01)
] + [
    ("adj", p, (round(m * s, 6),) if p == "po" else (round(m * s, 6), t), 0, (0.0,), (0.0,))
    for p, t, L, m in CROSSINGS if L == 1 for s in (0.99, 1.01)
]


def cell_rows(cell):
    wrapper, parent, par, L, points, us = cell
    pt = 1 if parent == "po" else 2
    na = len(points)
    ylast = max([L] + [int(c) for c in points])
    logp = S.po_log_masses(par[0], ylast) if parent == "po" else S.nb_log_masses(par[0], par[1], ylast)
    vars = tuple(range(pt + na))
    pairs = [(a, b) for a in vars for b in vars if a <= b]
    info = {ab: S.const(0) for ab in pairs}

    def add_term(logq):
        q = S.s_exp(logq)
        d1 = {v: S.s_deriv(logq, v) for v in vars}
        for a, b in pairs:
            info[(a, b)] = S.add(info[(a, b)], S.scale(S.mul(q, S.s_deriv(d1[a], b)), -1))

    if wrapper == "trunc":
        R = S.const(1)
        for y in range(L):
            R = S.add(R, S.scale(S.s_exp(logp[y]), -1))
        lr = S.s_log(R)
        for y in range(L, len(logp)):
            add_term(S.add(logp[y], S.scale(lr, -1)))
    else:
        e = [S.s_exp(S.var(pt + j, us[j])) for j in range(na)]
        tot = S.const(1)
        for x in e:
            tot = S.add(tot, x)
        inv = S.s_inv(tot)
        on = {int(c) for c in points if c == int(c) and 0 <= c < len(logp)}
        R = S.const(1)
        for y in on:
            R = S.add(R, S.scale(S.s_exp(logp[y]), -1))
        lpn = S.scale(S.add(S.s_log(tot), S.s_log(R)), -1)  # log pi_N - log R
        for j in range(na):
            add_term(S.s_log(S.mul(e[j], inv)))
        for y, lp in enumerate(logp):
            if y not in on:
                add_term(S.add(lpn, lp))
    p1 = float(par[0]).hex()
    p2 = float(par[1]).hex() if len(par) > 1 else (0.0).hex()
    cs = ";".join(float(c).hex() for c in points) or (0.0).hex()
    uu = ";".join(float(u).hex() for u in us) or (0.0).hex()
    rows = []
    for k in range(S.KINFO + 1):
        for pr, ab in enumerate(pairs):
            for comp, v in enumerate(S.deriv_components(info[ab], k, vars)):
                rows.append(f"{wrapper},{parent},{p1},{p2},{L},{cs},{uu},{k},{pr},{comp},{float(v).hex()}")
    return rows


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    rows = ["wrapper,parent,p1,p2,L,c,u,k,pair,comp,value"]
    with Pool(workers) as pool:
        for cell, r in zip(CELLS, pool.map(cell_rows, CELLS)):
            rows += r
            print(cell, len(r), flush=True)
    OUT.write_text("\n".join(rows) + "\n")
    print(f"{len(rows) - 1} rows -> {OUT}")


if __name__ == "__main__":
    main()
