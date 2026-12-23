"""High-precision mpmath reference values for the derivatives of the log-density
of the observed components of a multivariate Gaussian or Student t, in the
parameters of the complete law (covariance and precision log-Cholesky forms).

The density is evaluated from its definition: the covariance matrix is formed,
its rows and columns of the observed components are taken, and their determinant
and quadratic form come from an elimination. The derivatives are central
differences, as in mv_unit_reference.py and mv_unit_triples_reference.py, whose
layouts the two files share. A missing component of y is written as nan.

Usage:
    python -I tools/reference/mv_unit_missing_reference.py
"""

from pathlib import Path
import random
import sys
import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mv_unit_reference as unit  # noqa: E402
import mv_unit_triples_reference as triples  # noqa: E402

NAN = float("nan")


def build_eval_observed(law, d, form, y_mp):
    obs = [i for i in range(d) if not mp.isnan(y_mp[i])]
    o = len(obs)

    def eval_l(theta):
        L = mp.zeros(d)
        idx = d
        for i in range(d):
            for j in range(i + 1):
                L[i, j] = mp.exp(theta[idx]) if i == j else theta[idx]
                idx += 1
        S = L * L.T
        if form == "prec":
            S = S ** -1
        # elimination on Sigma_oo with the residual as an extra column
        W = [[S[i, j] for j in obs] + [y_mp[i] - theta[i]] for i in obs]
        log_det = mp.mpf(0)
        delta = mp.mpf(0)
        for k in range(o):
            piv = W[k][k]
            log_det += mp.log(piv)
            delta += W[k][o] ** 2 / piv
            for i in range(k + 1, o):
                f = W[i][k] / piv
                for j in range(k, o + 1):
                    W[i][j] -= f * W[k][j]
        if law == "gaussian":
            return -(log_det + delta + o * mp.log(2 * mp.pi)) / 2
        nu = theta[idx]
        c = mp.loggamma((nu + o) / 2) - mp.loggamma(nu / 2) - mp.mpf(o) / 2 * mp.log(nu * mp.pi)
        return c - log_det / 2 - (nu + o) / 2 * mp.log1p(delta / nu)

    return eval_l


def hide(y, missing):
    return [NAN if i in missing else v for i, v in enumerate(y)]


def main():
    mp.mp.dps = 120
    h = mp.mpf("1e-18")
    unit.build_eval_l = build_eval_observed
    triples.build_eval_l_elliptical = build_eval_observed
    rng = random.Random(20261224)
    data = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference"
    A = 2

    # (d, missing, distance of y from mu, nu)
    specs = [
        (2, (0,), 1.0, 5.0),
        (2, (1,), 1.0, 2.5),
        (3, (1,), 1.0, 5.0),
        (3, (0, 2), 1e3, 5.0),
        (4, (0, 2), 1.0, 1e3),
    ]
    with open(data / "mv_unit_missing.csv", "w", encoding="utf-8", newline="\n") as fout:
        fout.write("# law,form,d,A,y,par,M,xi,value,d1,d2,c3,C,n; a missing component of y is nan\n")
        for law in ("gaussian", "student_t"):
            for form in ("cov", "prec"):
                for d, missing, f, nu in specs:
                    mu, y0, theta = unit.make_base_params(d, rng)
                    y = hide([float(mu[i] + f * (y0[i] - mu[i])) for i in range(d)], missing)
                    par = mu + theta + ([nu] if law == "student_t" else [])
                    M, xi = unit.make_M_xi(len(par), A, "indefinite", nu if law == "student_t" else None, rng)
                    fout.write(unit.evaluate_case(law, form, d, A, y, par, M, xi, h) + "\n")

    # (d, missing, nu, links)
    specs = [
        (2, (0,), 5.0, "identity"),
        (3, (1,), 2.5, "identity"),
        (4, (0, 2), 5.0, "identity"),
        (3, (0,), 5.0, "all"),
        (3, (1,), 5.0, "all"),
    ]
    with open(data / "mv_unit_triples_missing.csv", "w", encoding="utf-8", newline="\n") as fout:
        fout.write("# law,form,d,P,size,y,eta,link,c,U,V,W,xi,d4,d5; a missing component of y is nan\n")
        for law in ("gaussian", "student"):
            for form in ("cov", "prec"):
                for d, missing, nu, mode in specs:
                    has_nu = law == "student"
                    mu, y0, theta = triples.make_base_params(d, rng)
                    links = triples.elliptical_links(d, has_nu, mode)
                    par = mu + theta + ([nu] if has_nu else [])
                    for i in range(d):
                        diag = d + i * (i + 1) // 2 + i
                        if links[diag] == triples.LINK_EXP:
                            par[diag] = abs(par[diag]) + 0.1
                    y = hide([float(v) for v in y0], missing)
                    c_w, U, V, W, xi = triples.make_triples_and_dirs(
                        len(par), 2, A, links, nu if has_nu else None, rng)
                    fout.write(triples.evaluate_case(law, form, d, 0, y, par, links, c_w, U, V, W, xi, h) + "\n")


if __name__ == "__main__":
    main()
