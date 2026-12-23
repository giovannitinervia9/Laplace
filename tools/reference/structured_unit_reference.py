"""High-precision mpmath reference values for unit-level derivatives of the
multivariate Gaussian and Student t distributions (covariance and precision
forms) over matrix structures other than the log-Cholesky one.

The log-density is evaluated from the definition: the matrix of the structure,
its Cholesky factor, the quadratic form. Derivatives are central differences at
200 digits, as in mv_unit_reference.py, whose functions are used here.

Usage:
    python -I tools/reference/structured_unit_reference.py
"""

import importlib.util
from pathlib import Path
import random
import mpmath as mp

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("mv_unit_reference", HERE / "mv_unit_reference.py")
unit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(unit)


def ar1(d, t):
    rho = mp.tanh(t[0])
    return [[rho ** abs(i - j) for j in range(d)] for i in range(d)]


def compound_symmetry(d, t):
    a = -mp.mpf(1) / (d - 1)
    rho = a + (1 - a) / (1 + mp.exp(-t[0]))
    return [[mp.mpf(1) if i == j else rho for j in range(d)] for i in range(d)]


def matrix_log(d, t):
    """exp(X), X symmetric with packed lower triangle t; Taylor series after halving."""
    X = mp.zeros(d)
    k = 0
    for i in range(d):
        for j in range(i + 1):
            X[i, j] = X[j, i] = t[k]
            k += 1
    n_half = 20
    X = X / mp.mpf(2) ** n_half
    term = mp.eye(d)
    acc = mp.eye(d)
    for n in range(1, 40):
        term = term * X / n
        acc += term
    for _ in range(n_half):
        acc = acc * acc
    return [[acc[i, j] for j in range(d)] for i in range(d)]


def diagonal(d, t):
    return [[mp.exp(2 * t[i]) if i == j else mp.mpf(0) for j in range(d)] for i in range(d)]


def factor_analytic(d, t):
    """One factor: loadings (e^t_0, t_1, ..., t_(d-1)), specific variances e^(2 t_(d+i))."""
    a = [mp.exp(t[0])] + list(t[1:d])
    return [[a[i] * a[j] + (mp.exp(2 * t[d + i]) if i == j else 0) for j in range(d)] for i in range(d)]


def scaled(corr, common):
    def matrix(d, t):
        n_s = 1 if common else d
        R = corr(d, t[n_s:])
        e = [mp.exp(t[0 if common else i]) for i in range(d)]
        return [[e[i] * e[j] * R[i][j] for j in range(d)] for i in range(d)]

    return matrix


# name: (matrix, number of parameters)
STRUCTURES = {
    "diagonal": (diagonal, lambda d: d),
    "factor_analytic": (factor_analytic, lambda d: 2 * d),
    "matrix_log": (matrix_log, lambda d: d * (d + 1) // 2),
    "scaled_ar1": (scaled(ar1, False), lambda d: d + 1),
    "common_scaled_compound_symmetry": (scaled(compound_symmetry, True), lambda d: 2),
}


def make_builder(matrix):
    def build_eval_l(law, d, form, y_mp):
        d_mp = mp.mpf(d)
        cache = {}

        def factor(theta):
            key = tuple(theta)
            if key not in cache:
                M = matrix(d, theta)
                L = [[mp.mpf(0)] * d for _ in range(d)]
                for i in range(d):
                    for j in range(i + 1):
                        s = M[i][j] - mp.fsum(L[i][k] * L[j][k] for k in range(j))
                        L[i][j] = mp.sqrt(s) if i == j else s / L[j][j]
                cache[key] = (L, mp.fsum(mp.log(L[i][i]) for i in range(d)))
            return cache[key]

        def eval_l(phi):
            n_theta = len(phi) - d - (1 if law == "student_t" else 0)
            L, sum_log = factor(phi[d:d + n_theta])
            r = [y_mp[i] - phi[i] for i in range(d)]
            if form == "cov":
                z = []
                for i in range(d):
                    z.append((r[i] - mp.fsum(L[i][j] * z[j] for j in range(i))) / L[i][i])
                half_log_det = -sum_log
            else:
                z = [mp.fsum(L[i][j] * r[i] for i in range(j, d)) for j in range(d)]
                half_log_det = sum_log
            delta = mp.fsum(v * v for v in z)
            if law == "gaussian":
                return half_log_det - (delta + d_mp * mp.log(2 * mp.pi)) / 2
            nu = phi[-1]
            c = mp.loggamma((nu + d_mp) / 2) - mp.loggamma(nu / 2) - d_mp / 2 * mp.log(nu * mp.pi)
            return half_log_det + c - (nu + d_mp) / 2 * mp.log1p(delta / nu)

        return eval_l

    return build_eval_l


def main():
    mp.mp.dps = 200
    h = mp.mpf("1e-30")
    A = 2
    rng = random.Random(20261223)
    out_path = HERE.parents[1] / "tests" / "data" / "reference" / "structured_unit.csv"

    # (structure, d, distance factor of y from mu, nu, kind of M)
    specs = [
        ("scaled_ar1", 2, 1.0, 4.0, "indefinite"),
        ("scaled_ar1", 3, 1e3, 3.0, "pd"),
        ("scaled_ar1", 4, 1.0, 1e3, "indefinite"),
        ("common_scaled_compound_symmetry", 3, 1.0, 6.0, "indefinite"),
    ]
    # structures whose kernel exists for the Student t alone
    student_specs = [
        ("diagonal", 3, 1.0, 5.0, "indefinite"),
        ("diagonal", 4, 1e3, 3.0, "pd"),
        ("factor_analytic", 3, 1.0, 10.0, "pd"),
        ("matrix_log", 2, 1.0, 4.0, "indefinite"),
    ]
    with open(out_path, "w", encoding="utf-8", newline="\n") as fout:
        fout.write("# law,form_structure,d,A,y,par,M,xi,value,d1,d2,c3,C,n\n")
        for law in ("gaussian", "student_t"):
            for form in ("cov", "prec"):
                for name, d, f, nu, kind in specs + (student_specs if law == "student_t" else []):
                    matrix, n_params = STRUCTURES[name]
                    unit.build_eval_l = make_builder(matrix)
                    mu = [rng.gauss(0.0, 1.0) for _ in range(d)]
                    y = [mu[i] + f * rng.gauss(0.0, 1.0) for i in range(d)]
                    par = mu + [0.4 * rng.gauss(0.0, 1.0) for _ in range(n_params(d))]
                    shape = nu if law == "student_t" else None
                    if shape is not None:
                        par.append(shape)
                    M, xi = unit.make_M_xi(len(par), A, kind, shape, rng)
                    line = unit.evaluate_case(law, form, d, A, y, par, M, xi, h).split(",")
                    line[1] = form + "_" + name
                    fout.write(",".join(line) + "\n")
                    print(law, form, name, d, flush=True)


if __name__ == "__main__":
    main()
