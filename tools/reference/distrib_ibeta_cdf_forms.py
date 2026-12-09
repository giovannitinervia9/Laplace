"""Closed forms of the derivatives of log F and log(1 - F) for the distributions whose cdf is a
regularized incomplete beta function with one shape fixed by the count: negbin2, negbin1 and
binomial. Derived with SymPy; each form is checked here against SymPy's own derivative.
The library does not use these forms: evaluated in doubles they are unstable beyond shapes of
order one, losing more digits with each order (docs/numerics.md, the entry on the parameter
derivatives of the discrete cdf), and the library keeps the generic sum of the mass.

Usage (from the repository root):  python -I tools/reference/distrib_ibeta_cdf_forms.py

The side. S is I_x(a, b) (sigma = +1) or 1 - I_x(a, b) (sigma = -1), b fixed, L = log S, and
    h = x^(a-1) (1 - x)^(b-1) / (B(a, b) S),     d L / dx = sigma h.
With G = log h = (a-1) log x + (b-1) log(1 - x) - log B(a, b) - L, every derivative of h is h times
a polynomial in the derivatives of G, which close on the symbols
    h,   e = dG/da = log x - psi(a) + psi(a + b) - l_1,
    c_p = d^p G / da^p = -(psi^(p-1)(a) - psi^(p-1)(a + b)) - l_p   (p >= 2),
with l_p = d^p L / da^p (laplace::math::log_ibeta_dK or log_ibetac_dK, component j = 0). The
rules are
    D_a h = h e,   D_x h = h ((a-1)/x - (b-1)/(1-x) - sigma h),
    D_a e = c_2,   D_x e = 1/x - sigma h e,
    D_a c_p = c_(p+1),   D_x c_p = -sigma D_a^p h,
and P_(i,m) = d^(i+m) L / da^i dx^m = sigma D_a^i D_x^(m-1) h for m >= 1, P_(i,0) = l_i.

Check 1 (rules): P_(i,m) from the rules against SymPy's derivative of sigma h written with an
abstract L(a, x), its x-derivatives replaced by sigma h and its derivatives, at random values of
L, its a-derivatives, a, b and x (60 digits).

The laws (original frame, b = k + 1 for the negative binomials):
    negbin2 (mu, theta):  a = theta,       x = theta / (theta + mu)
    negbin1 (mu, theta):  a = mu / theta,  x = 1 / (1 + theta)
    binomial (mu):        a = k + 1, b = n - k fixed, x = mu; log F is the sigma = -1 side,
                          log(1 - F) the sigma = +1 side.
For the negative binomials log F is sigma = +1, log(1 - F) sigma = -1. The derivatives in the
law's parameters compose the P_(i,m) with the derivatives of the inner maps (bivariate Faa di
Bruno); the script writes them through a Taylor polynomial of L in (a, x) of degree 6, which is
exact to order 6.

Check 2 (laws): the composition against SymPy's derivative of L(a(mu, theta), x(mu, theta)) with
L a concrete analytic test function, at a random point (60 digits).

Prints the number of terms of each form, the measure of their size.
"""
import random

import mpmath
import sympy as sp

KMAX = 6
a, b, x, h, sig = sp.symbols("a b x h sigma")
e = sp.Symbol("e")
c = {p: sp.Symbol(f"c{p}") for p in range(2, KMAX + 2)}
mu, th = sp.symbols("mu theta", positive=True)


# ---------------------------------------------------------------- the rules
def D_a(expr):
    out = sp.diff(expr, a) + sp.diff(expr, h) * h * e + sp.diff(expr, e) * c[2]
    for p in range(2, KMAX + 1):
        out += sp.diff(expr, c[p]) * c[p + 1]
    return sp.expand(out)


def Da_pow_h(p):
    r = h
    for _ in range(p):
        r = D_a(r)
    return r


def D_x(expr):
    out = sp.diff(expr, x) + sp.diff(expr, h) * h * ((a - 1) / x - (b - 1) / (1 - x) - sig * h)
    out += sp.diff(expr, e) * (1 / x - sig * h * e)
    for p in range(2, KMAX + 1):
        if expr.has(c[p]):
            out += sp.diff(expr, c[p]) * (-sig * Da_pow_h(p))
    return sp.expand(out)


def P(i, m):
    """d^(i+m) L / da^i dx^m for m >= 1 as a polynomial in the symbols"""
    r = h
    for _ in range(m - 1):
        r = D_x(r)
    for _ in range(i):
        r = D_a(r)
    return sp.expand(sig * r)


# ---------------------------------------------------------------- check 1
def check_rules(forms):
    Lf = sp.Function("L")(a, x)
    B = sp.gamma(a) * sp.gamma(b) / sp.gamma(a + b)
    hexpr = x ** (a - 1) * (1 - x) ** (b - 1) / B * sp.exp(-Lf)

    def xder_to_h(expr):
        # replace every derivative of L with at least one x by the derivative of sigma h
        for _ in range(3 * KMAX):
            ds = [d for d in expr.atoms(sp.Derivative) if d.expr == Lf and dict(d.variable_count).get(x, 0) > 0]
            if not ds:
                return expr
            rep = {}
            for d in ds:
                vc = dict(d.variable_count)
                i, m = vc.get(a, 0), vc[x]
                r = sig * hexpr
                if i:
                    r = sp.diff(r, a, i)
                if m - 1:
                    r = sp.diff(r, x, m - 1)
                rep[d] = r
            expr = expr.subs(rep)
        raise RuntimeError("no fixed point")

    rnd = random.Random(1)
    mpmath.mp.dps = 60
    for (i, m), form in forms.items():
        direct = sig * hexpr
        if i:
            direct = sp.diff(direct, a, i)
        if m - 1:
            direct = sp.diff(direct, x, m - 1)
        direct = xder_to_h(direct)
        for trial in range(2):
            s = rnd.choice([1, -1])
            vals = {a: sp.Float(rnd.uniform(0.7, 3.0), 60), b: sp.Float(rnd.uniform(1.0, 4.0), 60),
                    x: sp.Float(rnd.uniform(0.15, 0.85), 60), sig: s}
            ld = {p: sp.Float(rnd.uniform(-2.0, 2.0), 60) for p in range(0, KMAX + 1)}
            sub_direct = {sp.Derivative(Lf, (a, p)): ld[p] for p in range(1, KMAX + 1)}
            dv = direct.xreplace(sub_direct).xreplace({Lf: ld[0]})
            assert not dv.atoms(sp.Derivative), dv.atoms(sp.Derivative)
            dv = sp.N(dv.subs(vals), 50)
            hv = sp.N(hexpr.subs(Lf, ld[0]).subs(vals), 50)
            fv = {h: hv, e: sp.N((sp.log(x) - sp.polygamma(0, a) + sp.polygamma(0, a + b)).subs(vals), 50) - ld[1]}
            for p in range(2, KMAX + 2):
                fv[c[p]] = (-(sp.N((sp.polygamma(p - 1, a) - sp.polygamma(p - 1, a + b)).subs(vals), 50))
                            - (ld[p] if p <= KMAX else 0))
            got = sp.N(form.subs(vals).subs(fv), 50)
            err = abs(got - dv) / max(abs(dv), 1)
            assert err < sp.Float("1e-35"), ((i, m), got, dv)
    return True


# ---------------------------------------------------------------- the laws
def law_maps():
    return {
        "negbin2": (th, th / (th + mu)),
        "negbin1": (mu / th, 1 / (1 + th)),
    }


def law_forms(name, K):
    """d^K / dmu^(K-s) dtheta^s of L(a(mu, theta), x(mu, theta)) in the symbols P_(i,m)"""
    A, X = law_maps()[name]
    a0, x0 = sp.symbols("a0 x0")
    Ps = {(i, m): sp.Symbol(f"P{i}{m}") for i in range(KMAX + 1) for m in range(KMAX + 1) if 0 < i + m <= KMAX}
    taylor = sum(Ps[(i, m)] * (A - a0) ** i * (X - x0) ** m / (sp.factorial(i) * sp.factorial(m))
                 for (i, m) in Ps if i + m <= K)
    out = {}
    for s in range(K + 1):
        d = taylor
        if K - s:
            d = sp.diff(d, mu, K - s)
        if s:
            d = sp.diff(d, th, s)
        d = sp.expand(d.subs({a0: A, x0: X}))
        out[s] = sp.collect(d, list(Ps.values()), evaluate=False)
    return out, Ps


def check_laws():
    # L(a, x) concrete and analytic: the composition must equal the direct derivative
    rnd = random.Random(2)
    Lc = sp.sin(a) * sp.exp(x) + a ** 2 * x ** 3 + sp.log(1 + a * x)
    for name in ("negbin2", "negbin1"):
        A, X = law_maps()[name]
        pt = {mu: sp.Rational(rnd.randint(2, 30), 7), th: sp.Rational(rnd.randint(2, 30), 11)}
        for K in range(1, KMAX + 1):
            forms, Ps = law_forms(name, K)
            pv = {}
            for (i, m), sym in Ps.items():
                d = Lc
                if i:
                    d = sp.diff(d, a, i)
                if m:
                    d = sp.diff(d, x, m)
                pv[sym] = d.subs({a: A.subs(pt), x: X.subs(pt)})
            for s, coll in forms.items():
                got = sum(coef.subs(pt) * pv[sym] for sym, coef in coll.items())
                direct = Lc.subs({a: A, x: X})
                if K - s:
                    direct = sp.diff(direct, mu, K - s)
                if s:
                    direct = sp.diff(direct, th, s)
                dv = sp.N(direct.subs(pt), 50)
                gv = sp.N(got, 50)
                assert abs(gv - dv) <= sp.Float("1e-40") * max(1, abs(dv)), (name, K, s, gv, dv)


def main():
    forms = {}
    print("P_(i,m) = d^(i+m) log S / da^i dx^m, m >= 1: number of monomials in (h, e, c_p, a, b, x, sigma)")
    for n in range(1, KMAX + 1):
        row = []
        for m in range(1, n + 1):
            i = n - m
            forms[(i, m)] = P(i, m)
            row.append(f"P{i}{m}: {len(sp.Add.make_args(forms[(i, m)]))}")
        print(f"  order {n}: " + ", ".join(row))
    print("  e.g. P01 =", forms[(0, 1)], "; P02 =", sp.factor(forms[(0, 2)]), "; P11 =", forms[(1, 1)])
    check_rules(forms)
    print("check 1 (rules against SymPy's derivative): passed for every P_(i,m), i + m <= 6")

    print("laws: number of P_(i,m) terms in each component (K - s in mu, s in theta)")
    for name in ("negbin2", "negbin1"):
        for K in range(1, KMAX + 1):
            forms_l, _ = law_forms(name, K)
            sizes = [f"s={s}: {len(coll)} P, {sum(len(sp.Add.make_args(v)) for v in coll.values())} coef terms"
                     for s, coll in forms_l.items()]
            print(f"  {name} K={K}: " + "; ".join(sizes))
    f1, _ = law_forms("negbin2", 1)
    print("  negbin2 order 1:", {s: {str(k): sp.factor(v) for k, v in coll.items()} for s, coll in f1.items()})
    f1, _ = law_forms("negbin1", 1)
    print("  negbin1 order 1:", {s: {str(k): sp.factor(v) for k, v in coll.items()} for s, coll in f1.items()})
    check_laws()
    print("check 2 (laws: composition against SymPy's derivative of L(a(mu, theta), x(mu, theta))): passed, K = 1..6")
    print("binomial: d^K log S / dmu^K = P_(0,K) with sigma = -1 for log F, +1 for log(1 - F)")


if __name__ == "__main__":
    main()
