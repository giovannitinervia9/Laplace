"""High-precision mpmath reference values for unit-level derivatives and
weighted triple directional derivatives of the multivariate power exponential
distribution (covariance and precision forms, log-Cholesky and structured
parameterizations).

The log-density is evaluated from the definition: the Cholesky factor of the
scale or precision matrix, the quadratic form, and the normalizing constant.
Derivatives are central differences at 200 digits, using mv_unit_reference.py,
structured_unit_reference.py, and mv_unit_triples_reference.py.

Usage:
    python -I tools/reference/mv_unit_powerexp_reference.py
"""

import importlib.util
from pathlib import Path
import random
import mpmath as mp

HERE = Path(__file__).resolve().parent


def _load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


unit = _load_module("mv_unit_reference", "mv_unit_reference.py")
structured = _load_module("structured_unit_reference", "structured_unit_reference.py")
triples = _load_module("mv_unit_triples_reference", "mv_unit_triples_reference.py")

_LOG_Z_CACHE = {}


def log_z(d, b):
    key = (d, b)
    res = _LOG_Z_CACHE.get(key)
    if res is None:
        d_mp = mp.mpf(d)
        b_mp = mp.mpf(b)
        half_d = d_mp / 2
        ratio = d_mp / (2 * b_mp)
        res = (
            (1 + ratio) * mp.log(2)
            + half_d * mp.log(mp.pi)
            + mp.loggamma(1 + ratio)
            - mp.log(d_mp)
            - mp.loggamma(half_d)
        )
        _LOG_Z_CACHE[key] = res
    return res


def log_cholesky_factor(d, theta):
    L = [[mp.mpf(0)] * d for _ in range(d)]
    sum_log = mp.mpf(0)
    idx = 0
    for i in range(d):
        Li = L[i]
        for j in range(i):
            Li[j] = theta[idx]
            idx += 1
        s_i = theta[idx]
        idx += 1
        sum_log += s_i
        Li[i] = mp.exp(s_i)
    return L, sum_log


def factor_of(matrix):
    def factor(d, theta):
        M = matrix(d, theta)
        L = [[mp.mpf(0)] * d for _ in range(d)]
        for i in range(d):
            for j in range(i + 1):
                s = M[i][j] - mp.fsum(L[i][k] * L[j][k] for k in range(j))
                L[i][j] = mp.sqrt(s) if i == j else s / L[j][j]
        return L, mp.fsum(mp.log(L[i][i]) for i in range(d))

    return factor


def make_builder(factor):
    def build_eval_l(law, d, form, y_mp):
        del law
        cache = {}

        def cached_factor(theta):
            key = tuple(theta)
            if key not in cache:
                cache[key] = factor(d, theta)
            return cache[key]

        def eval_l(phi):
            theta = phi[d:-1]
            b = phi[-1]
            L, sum_log = cached_factor(theta)
            r = [y_mp[i] - phi[i] for i in range(d)]
            if form == "cov":
                z = []
                for i in range(d):
                    z.append((r[i] - mp.fsum(L[i][j] * z[j] for j in range(i))) / L[i][i])
                half = -sum_log
            else:
                z = [mp.fsum(L[i][j] * r[i] for i in range(j, d)) for j in range(d)]
                half = sum_log
            delta = mp.fsum(v * v for v in z)
            return -log_z(d, b) + half - (delta ** b) / 2

        return eval_l

    return build_eval_l


def check_constant():
    try:
        with mp.workdps(30):
            for d, b in ((1, 0.6), (2, 0.8), (3, 1.5)):
                d_mp = mp.mpf(d)
                b_mp = mp.mpf(b)
                area = 2 * mp.pi ** (d_mp / 2) / mp.gamma(d_mp / 2)
                integral = mp.quad(
                    lambda r: (r ** (d - 1) if d > 1 else mp.mpf(1)) * mp.exp(-(r ** (2 * b_mp)) / 2),
                    [0, 1, 4, 16, 64, 256, 2048],
                )
                num = area * integral
                exact = mp.exp(log_z(d, b_mp))
                rel = abs(num - exact) / exact
                assert rel < mp.mpf("1e-15"), f"log_z check failed for d={d}, b={b}: rel={rel}"
    finally:
        _LOG_Z_CACHE.clear()


def main():
    mp.mp.dps = 200
    h = mp.mpf("1e-30")
    A = 2
    T = 2
    rng = random.Random(20261226)

    check_constant()

    out_dir = HERE.parents[1] / "tests" / "data" / "reference"
    out_dir.mkdir(parents=True, exist_ok=True)

    log_chol_specs = [
        (2, 1.0, 0.6, "pd"),
        (2, 1.0, 1.0, "indefinite"),
        (2, 1e-6, 0.8, "pd"),
        (2, 1e3, 1.5, "pd"),
        (3, 1.0, 2.5, "singular"),
        (3, 1e-3, 1.5, "indefinite"),
        (2, 1.0, 6.0, "pd"),
        (4, 1.0, 0.8, "pd"),
    ]
    structured_specs = [
        ("scaled_ar1", 2, 1.0, 0.8, "indefinite"),
        ("scaled_ar1", 3, 1e3, 1.5, "pd"),
        ("scaled_ar1", 4, 1.0, 2.5, "indefinite"),
        ("common_scaled_compound_symmetry", 3, 1.0, 0.7, "indefinite"),
        ("diagonal", 3, 1.0, 1.5, "indefinite"),
        ("diagonal", 4, 1e-3, 0.8, "pd"),
        ("factor_analytic", 3, 1.0, 2.0, "pd"),
        ("matrix_log", 2, 1.0, 0.8, "indefinite"),
    ]
    triples_specs = [
        (2, 1.0, 0.8, "identity"),
        (3, 1.0, 1.5, "identity"),
        (2, 1e-3, 1.5, "identity"),
        (2, 1e3, 0.8, "identity"),
        (4, 1.0, 2.5, "identity"),
        (2, 1.0, 0.8, "single_exp"),
        (3, 1.0, 1.5, "all"),
    ]

    unit_path = out_dir / "mv_unit_powerexp.csv"
    with open(unit_path, "w", encoding="utf-8", newline="\n") as fout:
        fout.write("# law,form,d,A,y,par,M,xi,value,d1,d2,c3,C,n\n")
        fout.flush()

        unit.build_eval_l = make_builder(log_cholesky_factor)
        for form in ("cov", "prec"):
            for d, f, b, kind in log_chol_specs:
                mu, y0, theta = unit.make_base_params(d, rng)
                y = [float(mu[i] + f * (y0[i] - mu[i])) for i in range(d)]
                par = mu + theta + [float(b)]
                P = len(par)
                M, xi = unit.make_M_xi(P, A, kind, b, rng)
                fout.write(unit.evaluate_case("powerexp", form, d, A, y, par, M, xi, h) + "\n")
                fout.flush()
                print("powerexp", form, d, b, kind, flush=True)

        for form in ("cov", "prec"):
            for name, d, f, b, kind in structured_specs:
                matrix, n_params = structured.STRUCTURES[name]
                unit.build_eval_l = make_builder(factor_of(matrix))
                mu = [rng.gauss(0.0, 1.0) for _ in range(d)]
                y = [float(mu[i] + f * rng.gauss(0.0, 1.0)) for i in range(d)]
                par = mu + [0.4 * rng.gauss(0.0, 1.0) for _ in range(n_params(d))] + [float(b)]
                M, xi = unit.make_M_xi(len(par), A, kind, b, rng)
                fields = unit.evaluate_case("powerexp", form, d, A, y, par, M, xi, h).split(",")
                fields[1] = form + "_" + name
                fout.write(",".join(fields) + "\n")
                fout.flush()
                print("powerexp", form, name, d, b, kind, flush=True)

    triples_path = out_dir / "mv_unit_powerexp_triples.csv"
    triples.build_eval_l_elliptical = make_builder(log_cholesky_factor)
    with open(triples_path, "w", encoding="utf-8", newline="\n") as fout:
        fout.write("# law,form,d,P,size,y,eta,link,c,U,V,W,xi,d4,d5\n")
        fout.flush()

        for form in ("cov", "prec"):
            for d, f, b, mode in triples_specs:
                mu, y0, th = triples.make_base_params(d, rng)
                links = triples.elliptical_links(d, True, mode)
                par = mu + th + [float(b)]
                for i in range(d):
                    diag_idx = d + i * (i + 1) // 2 + i
                    if links[diag_idx] == triples.LINK_EXP:
                        par[diag_idx] = abs(par[diag_idx]) + 0.1
                y = [float(par[i] + f * (y0[i] - par[i])) for i in range(d)]
                P = len(par)
                c_w, U, V, W, xi = triples.make_triples_and_dirs(P, T, A, links, b, rng)
                fields = triples.evaluate_case(
                    "student", form, d, 0, y, par, links, c_w, U, V, W, xi, h
                ).split(",")
                fields[0] = "powerexp"
                fout.write(",".join(fields) + "\n")
                fout.flush()
                print("powerexp triples", form, d, b, mode, flush=True)


if __name__ == "__main__":
    main()
