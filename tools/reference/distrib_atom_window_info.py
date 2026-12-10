"""Reference values, from the definition, for the expected information (orders 0 to 4) and E[1], E[Y] of
three wrapped discrete laws:

  bb_ii     atom_mixture over betabinom, two inflated atoms;
  nb2_ai    atom_mixture over negbin2, an adjusted atom then an inflated one;
  nb2_trunc truncated negbin2 on [L, inf) with L > 64, so that more than 64 points are removed.

atom_mixture, atoms c_j with alr coordinates u_j, p the parent's mass, R = 1 - sum over the adjusted
points of p(c_j), pi_j = e^(u_j) / (1 + sum e^u), pi_N = 1 / (1 + sum e^u):
    adjusted:  q(c_j) = pi_j;   inflated:  q(c_j) = pi_j + pi_N p(c_j) / R;   elsewhere q(y) = pi_N p(y) / R.
truncated: q(y) = p(y) / Z for y >= L, Z = 1 - sum_(y < L) p(y).
I_ab = sum_y q(y) (-d_a d_b log q(y)) and its parameter derivatives are computed through exact truncated
power series in the parameter offsets (the parent's parameters, then the u_j) with mpmath at 200 bits,
by the series machinery of distrib_atom_inflated_info.py; no finite difference and no closed form.

Usage (from the repository root):  python -I tools/reference/distrib_atom_window_info.py [workers]
Writes tests/data/reference/distrib_atom_window_info.csv:
    law, p1, p2, n, L, c0, c1, u0, u1, k, pair, comp, value
k = -1: comp 0 E[1], comp 1 E[Y]; k = 0 .. 4: pair the packed (a <= b), comp the packed sorted multi-index
of order k (0 at k = 0). Hex doubles for p1, p2, c, u and value.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import distrib_atom_inflated_info as S  # noqa: E402
import mpmath as mp  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_atom_window_info.csv"

# (law, parent, parameters, L, points, modes, alr coordinates)
CELLS = [
    ("bb_ii", "bb", (0.3, 0.01, 1000), 0, (0.0, 1000.0), "ii", (-3.0, -3.0)),
    ("bb_ii", "bb", (0.3, 0.01, 1000), 0, (0.0, 1000.0), "ii", (0.0, 0.0)),
    ("bb_ii", "bb", (0.3, 0.01, 1000), 0, (0.0, 1000.0), "ii", (3.0, 3.0)),
    ("bb_ii", "bb", (0.3, 0.2, 20), 0, (0.0, 20.0), "ii", (0.0, 1.0)),
    ("bb_ii", "bb", (0.3, 0.2, 20), 0, (3.0, 20.0), "ii", (-1.0, 0.5)),
    ("nb2_ai", "nb2", (2.0, 1.5), 0, (0.0, 1.0), "ai", (0.5, -0.5)),
    ("nb2_ai", "nb2", (2.0, 1.5), 0, (0.0, 3.0), "ai", (-1.0, 1.0)),
    ("nb2_ai", "nb2", (20.0, 5.0), 0, (0.0, 10.0), "ai", (1.0, -2.0)),
    ("nb2_ai", "nb2", (500.0, 30.0), 0, (0.0, 3000.0), "ai", (-1.0, 1.0)),
    ("nb2_trunc", "nb2", (500.0, 30.0), 300, (), "", ()),
    ("nb2_trunc", "nb2", (200.0, 5.0), 100, (), "", ()),
    ("nb2_trunc", "nb2", (80.0, 50.0), 70, (), "", ()),
    ("nb2_trunc", "nb2", (100.0, 20.0), 65, (), "", ()),
]


def cell_rows(cell):
    law, parent, par, L, points, modes, us = cell
    pt = 1 if parent == "po" else 2
    na = len(points)
    ylast = max([L] + [int(c) for c in points])
    if parent == "nb2":
        logp = S.nb_log_masses(par[0], par[1], ylast)
    else:
        logp = S.bb_log_masses(par[0], par[1], par[2])
    vars_ = tuple(range(pt + na))
    pairs = [(a, b) for a in vars_ for b in vars_ if a <= b]
    info = {ab: S.const(0) for ab in pairs}
    tot = mean = mp.mpf(0)

    def add_term(logq, y):
        nonlocal tot, mean
        q = S.s_exp(logq)
        tot += q[0]
        mean += q[0] * y
        d1 = {v: S.s_deriv(logq, v) for v in vars_}
        for a, b in pairs:
            info[(a, b)] = S.add(info[(a, b)], S.scale(S.mul(q, S.s_deriv(d1[a], b)), -1))

    if na == 0:  # truncation on [L, inf)
        Z = S.const(1)
        for y in range(L):
            Z = S.add(Z, S.scale(S.s_exp(logp[y]), -1))
        lz = S.s_log(Z)
        for y in range(L, len(logp)):
            add_term(S.add(logp[y], S.scale(lz, -1)), y)
    else:
        e = [S.s_exp(S.var(pt + j, us[j])) for j in range(na)]
        den = S.const(1)
        for x in e:
            den = S.add(den, x)
        inv = S.s_inv(den)
        R = S.const(1)
        for j in range(na):
            if modes[j] == "a":
                R = S.add(R, S.scale(S.s_exp(logp[int(points[j])]), -1))
        lpn = S.scale(S.add(S.s_log(den), S.s_log(R)), -1)  # log pi_N - log R
        atom_of = {int(c): j for j, c in enumerate(points)}
        for y, lp in enumerate(logp):
            if y in atom_of:
                j = atom_of[y]
                if modes[j] == "a":
                    logq = S.s_log(S.mul(e[j], inv))
                else:
                    logq = S.s_log(S.add(S.mul(e[j], inv), S.s_exp(S.add(lpn, lp))))
            else:
                logq = S.add(lpn, lp)
            add_term(logq, y)
    hx = lambda x: float(x).hex()  # noqa: E731
    c = list(points) + [0.0] * (2 - na)
    u = list(us) + [0.0] * (2 - na)
    n = par[2] if parent == "bb" else 0
    head = f"{law},{hx(par[0])},{hx(par[1])},{n},{L},{hx(c[0])},{hx(c[1])},{hx(u[0])},{hx(u[1])}"
    rows = [f"{head},-1,0,0,{hx(tot)}", f"{head},-1,0,1,{hx(mean)}"]
    for k in range(S.KINFO + 1):
        for pr, ab in enumerate(pairs):
            for comp, v in enumerate(S.deriv_components(info[ab], k, vars_)):
                rows.append(f"{head},{k},{pr},{comp},{hx(v)}")
    return rows


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    rows = ["law,p1,p2,n,L,c0,c1,u0,u1,k,pair,comp,value"]
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap(cell_rows, CELLS)):
            rows += r
            print(i, CELLS[i][:5], len(r), flush=True)
    OUT.write_text("\n".join(rows) + "\n")
    print(f"{len(CELLS)} cells, {len(rows) - 1} rows -> {OUT}")


if __name__ == "__main__":
    main()
