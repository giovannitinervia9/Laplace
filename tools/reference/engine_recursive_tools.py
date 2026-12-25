"""Functions of the reference scripts of the recursions, which load this file; it writes nothing by itself.

derivatives(f, x, outer): F(x) = f(x), its gradient g and its Hessian H (r >= c); with outer, also tau_c = tr(W D3F[e_c]),
T[v_a] (r >= c), T[v_a, v_b] and q_ab = tr(W D4F[v_a, v_b]) for the pairs (1, 1), (1, 2), (2, 2), with
W = w1 w1' + w2 w2' and v1, v2 of vectors(n), by mp.diff. write_reference() computes them at 40 and 60 digits, exits with
status 1 where they differ by more than 1e-20 max(1, |value|), and writes the rows model,kind,i,j,hi,lo.
unit_functions() gives the Student t unit (nu = 5) and its scores, differentiated by SymPy; data() the two series of
engine_recursive_gaspq.py.
"""

import importlib.util
import sys

import mpmath as mp

PAIRS = ((0, 0), (0, 1), (1, 1))


def load(name):
    spec = importlib.util.spec_from_file_location(name, "tools/reference/%s.py" % name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def vectors(n):
    w1 = [mp.mpf(float(0.3 * (c + 1) / n)) for c in range(n)]
    w2 = [mp.mpf(0.2 if c % 2 == 0 else -0.2) for c in range(n)]
    v1 = [mp.mpf(0.1 + 0.05 * c) for c in range(n)]
    v2 = [mp.mpf(0.15 if c % 2 == 0 else -0.15) for c in range(n)]
    return w1, w2, v1, v2


def directional(f, x, dirs):
    """The derivative of f at x along each direction of dirs, one order per entry; equal directions are merged."""
    distinct, orders = [], []
    for d in dirs:
        for k, e in enumerate(distinct):
            if e is d:
                orders[k] += 1
                break
        else:
            distinct.append(d)
            orders.append(1)

    def g(*s):
        return f([xi + mp.fsum(sk * d[i] for sk, d in zip(s, distinct)) for i, xi in enumerate(x)])

    if len(orders) == 1:
        return mp.diff(g, 0, orders[0])
    return mp.diff(g, (0,) * len(orders), tuple(orders))


def derivatives(f, x, outer):
    """Rows (kind, i, j, value) of f at x; with outer, tau, T, TT and q too."""
    n = len(x)
    e = [[mp.mpf(1 if i == j else 0) for j in range(n)] for i in range(n)]
    rows = [("F", 0, 0, f(x))]
    rows += [("g", i, 0, directional(f, x, (e[i],))) for i in range(n)]
    rows += [("H", i, j, directional(f, x, (e[i], e[j]))) for i in range(n) for j in range(i + 1)]
    if not outer:
        return rows
    w1, w2, v1, v2 = vectors(n)
    v = (v1, v2)
    rows += [("tau", c, 0, sum(directional(f, x, (w, w, e[c])) for w in (w1, w2))) for c in range(n)]
    rows += [("T", a, i * n + j, directional(f, x, (v[a], e[i], e[j])))
             for a in range(2) for i in range(n) for j in range(i + 1)]
    rows += [("TT", ab, c, directional(f, x, (v[a], v[b], e[c]))) for ab, (a, b) in enumerate(PAIRS) for c in range(n)]
    rows += [("q", ab, 0, sum(directional(f, x, (w, w, v[a], v[b])) for w in (w1, w2)))
             for ab, (a, b) in enumerate(PAIRS)]
    return rows


def write_reference(path, models, outer):
    """models: name -> (objective, point as floats). Computes at 40 and 60 digits, compares and writes."""
    lines = ["model,kind,i,j,hi,lo"]
    for name, (f, x0) in models.items():
        for i, v in enumerate(x0):
            lines.append("%s,x0,%d,0,%s,%s" % (name, i, float(v).hex(), (0.0).hex()))
        res = {}
        for dps in (40, 60):
            with mp.workdps(dps):
                res[dps] = derivatives(f, [mp.mpf(v) for v in x0], outer)
        with mp.workdps(60):
            worst = max(abs(a[3] - b[3]) / max(mp.mpf(1), abs(b[3])) for a, b in zip(res[40], res[60]))
            print("%s: 40 against 60 digits %s" % (name, mp.nstr(worst, 3)), flush=True)
            if worst > mp.mpf("1e-20"):
                sys.exit(1)
            for kind, i, j, v in res[60]:
                hi = float(v)
                lines.append("%s,%s,%d,%d,%s,%s" % (name, kind, i, j, hi.hex(), float(v - mp.mpf(hi)).hex()))
    with open(path, "w", newline="\n") as out:
        out.write("\n".join(lines) + "\n")


def unit_functions(mu_of):
    """l(y, e0, e1), its scores in e0 and e1 and the expected information in e0, for mu = mu_of(e0, e1)."""
    import sympy as sp

    y, e0, e1 = sp.symbols("y e0 e1", real=True)
    nu = sp.Integer(5)
    mu, sigma = mu_of(sp, e0, e1), sp.exp(e1)
    const = sp.loggamma((nu + 1) / 2) - sp.loggamma(nu / 2) - sp.log(nu * sp.pi) / 2
    ell = const - e1 - (nu + 1) / 2 * sp.log(1 + (y - mu) ** 2 / (nu * sigma ** 2))
    info = (nu + 1) / ((nu + 3) * sigma ** 2) * sp.diff(mu, e0) ** 2
    return [sp.lambdify((y, e0, e1), q, modules="mpmath") for q in (ell, sp.diff(ell, e0), sp.diff(ell, e1), info)]


def data(mod):
    return [[(mp.mpf(float(z)), mp.mpf(float(w)), mp.mpf(float(y))) for z, w, y in zip(*s)]
            for s in zip(mod.Z_DATA, mod.W_DATA, mod.Y_DATA)]
