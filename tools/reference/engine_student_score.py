#!/usr/bin/env python3
"""Independent reference for the Poisson GLMM with Student t copula normal-score effects.

Computes the Laplace approximation V (mpmath) and the 2D numerical integral Vexact (scipy)
on the scale of the effects b, and writes tests/data/reference/engine_student_score.csv.
"""

from pathlib import Path
import math

import mpmath as mp
import numpy as np
from scipy.integrate import trapezoid
from scipy.special import gammaln, ndtr
from scipy.stats import t as student_t


X_ROWS = (-1.0, -0.6, -0.2, 0.2, 0.6, 1.0)
GROUP_X = ((0.6, 0.9), (-1.1, -0.4), (1.8, 1.2), (-0.3, 0.8))
SD1 = 0.5
SD2 = 0.4
RHO = 0.6
NU = 5
B0 = 0.7


def generate_y():
    groups = []
    for x1, x2 in GROUP_X:
        b1 = SD1 * x1
        b2 = SD2 * x2
        yg = [int(round(math.exp(B0 + b1 + b2 * xi))) for xi in X_ROWS]
        groups.append(yg)
    return groups


def student_score_mp(x, nu_mp):
    """Return zeta = T_nu^-1(Phi(x)) by findroot on betainc on the smaller tail."""
    if x == 0:
        return mp.mpf("0")
    ax = abs(x)
    # 2 * P(Z > ax) = erfc(ax / sqrt(2)); 2 * P(T_nu > z) = I_{nu / (nu + z^2)}(nu / 2, 1 / 2)
    target = mp.erfc(ax / mp.sqrt(2))
    z0_float = float(-student_t.ppf(ndtr(-float(ax)), float(nu_mp)))
    if not math.isfinite(z0_float) or z0_float <= 0.0:
        z0 = ax
    else:
        z0 = mp.mpf(repr(z0_float))

    half_nu = nu_mp / 2
    half = mp.mpf("0.5")

    def f(z):
        t_arg = nu_mp / (nu_mp + z * z)
        return mp.betainc(half_nu, half, 0, t_arg, regularized=True) - target

    z = mp.findroot(f, z0)
    return z if x > 0 else -z


def group_laplace_mp(y_group):
    """Compute the Laplace contribution of one group in mpmath."""
    mp.mp.dps = 60
    sd1 = mp.mpf("0.5")
    sd2 = mp.mpf("0.4")
    rho = mp.mpf("0.6")
    nu = mp.mpf("5")
    b0 = mp.mpf("0.7")
    xs = [mp.mpf(str(v)) for v in X_ROWS]
    ys = [mp.mpf(v) for v in y_group]
    log_y_fact = [mp.loggamma(v + 1) for v in ys]

    one_m_r2 = 1 - rho * rho
    log_det_r = mp.log(one_m_r2)
    c_t2 = mp.loggamma(mp.mpf("3.5")) - mp.loggamma(mp.mpf("2.5")) - mp.log(nu * mp.pi) - log_det_r / 2
    c_t1 = mp.loggamma(mp.mpf("3")) - mp.loggamma(mp.mpf("2.5")) - mp.log(nu * mp.pi) / 2
    half_log_2pi = mp.log(2 * mp.pi) / 2
    sum_log_sd = mp.log(sd1) + mp.log(sd2)

    def h(b1, b2):
        loglik = mp.mpf("0")
        for yi, xi, lyf in zip(ys, xs, log_y_fact):
            ei = b0 + b1 + b2 * xi
            loglik += yi * ei - mp.exp(ei) - lyf

        x1 = b1 / sd1
        x2 = b2 / sd2
        z1 = student_score_mp(x1, nu)
        z2 = student_score_mp(x2, nu)

        quad = (z1 * z1 - 2 * rho * z1 * z2 + z2 * z2) / one_m_r2
        log_t2 = c_t2 - mp.mpf("3.5") * mp.log(1 + quad / nu)
        log_t1_sum = (c_t1 - 3 * mp.log(1 + z1 * z1 / nu)) + (c_t1 - 3 * mp.log(1 + z2 * z2 / nu))
        log_phi_sum = (-half_log_2pi - x1 * x1 / 2) + (-half_log_2pi - x2 * x2 / 2)

        return -loglik - log_t2 + log_t1_sum - log_phi_sum + sum_log_sd

    step = mp.mpf("1e-10")
    tol = mp.mpf("1e-25")

    def grad_hess(b1, b2):
        f0 = h(b1, b2)
        fp0 = h(b1 + step, b2)
        fm0 = h(b1 - step, b2)
        f0p = h(b1, b2 + step)
        f0m = h(b1, b2 - step)
        fpp = h(b1 + step, b2 + step)
        fpm = h(b1 + step, b2 - step)
        fmp = h(b1 - step, b2 + step)
        fmm = h(b1 - step, b2 - step)

        g1 = (fp0 - fm0) / (2 * step)
        g2 = (f0p - f0m) / (2 * step)
        h11 = (fp0 - 2 * f0 + fm0) / (step * step)
        h22 = (f0p - 2 * f0 + f0m) / (step * step)
        h12 = (fpp - fpm - fmp + fmm) / (4 * step * step)
        return f0, g1, g2, h11, h12, h22

    b1 = mp.mpf("0")
    b2 = mp.mpf("0")
    for _ in range(50):
        f0, g1, g2, h11, h12, h22 = grad_hess(b1, b2)
        det = h11 * h22 - h12 * h12
        db1 = (h22 * g1 - h12 * g2) / det
        db2 = (-h12 * g1 + h11 * g2) / det
        alpha = mp.mpf("1")
        while alpha > mp.mpf("1e-12"):
            nb1 = b1 - alpha * db1
            nb2 = b2 - alpha * db2
            if h(nb1, nb2) <= f0:
                break
            alpha /= 2
        b1 -= alpha * db1
        b2 -= alpha * db2
        if mp.sqrt((alpha * db1) ** 2 + (alpha * db2) ** 2) < tol:
            break

    f_min, _, _, h11, h12, h22 = grad_hess(b1, b2)
    det_h = h11 * h22 - h12 * h12
    v_group = f_min - mp.log(2 * mp.pi) + mp.log(det_h) / 2
    mp.mp.dps = 40
    return +v_group


def group_exact_quadrature(y_group):
    """Compute -log integral exp(-h(b)) db1 db2 on a 2D grid in double precision."""
    x_grid = np.linspace(-8.5, 8.5, 341)
    # Smaller tail for Student score zeta = T_5^-1(Phi(x)).
    z_grid = np.where(x_grid <= 0.0, student_t.ppf(ndtr(x_grid), NU), -student_t.ppf(ndtr(-x_grid), NU))

    x1, x2 = np.meshgrid(x_grid, x_grid, indexing="ij")
    z1, z2 = np.meshgrid(z_grid, z_grid, indexing="ij")
    b1 = SD1 * x1
    b2 = SD2 * x2

    loglik = np.zeros_like(b1)
    for yi, xi in zip(y_group, X_ROWS):
        ei = B0 + b1 + b2 * xi
        loglik += yi * ei - np.exp(ei) - gammaln(yi + 1.0)

    one_m_r2 = 1.0 - RHO * RHO
    c_t2 = gammaln(3.5) - gammaln(2.5) - math.log(NU * math.pi) - 0.5 * math.log(one_m_r2)
    c_t1 = gammaln(3.0) - gammaln(2.5) - 0.5 * math.log(NU * math.pi)
    half_log_2pi = 0.5 * math.log(2.0 * math.pi)
    sum_log_sd = math.log(SD1) + math.log(SD2)

    quad = (z1 * z1 - 2.0 * RHO * z1 * z2 + z2 * z2) / one_m_r2
    log_t2 = c_t2 - 3.5 * np.log1p(quad / NU)
    log_t1_sum = (c_t1 - 3.0 * np.log1p(z1 * z1 / NU)) + (c_t1 - 3.0 * np.log1p(z2 * z2 / NU))
    log_phi_sum = (-half_log_2pi - 0.5 * x1 * x1) + (-half_log_2pi - 0.5 * x2 * x2)

    h_grid = -loglik - log_t2 + log_t1_sum - log_phi_sum + sum_log_sd
    h_min = float(np.min(h_grid))
    integral = trapezoid(trapezoid(np.exp(-(h_grid - h_min)), x_grid, axis=1), x_grid, axis=0) * SD1 * SD2
    return h_min - math.log(integral)


def main():
    groups_y = generate_y()
    v_total = mp.mpf("0")
    v_exact_total = 0.0

    for g, y_group in enumerate(groups_y):
        v_g = group_laplace_mp(y_group)
        v_ex_g = group_exact_quadrature(y_group)
        diff_g = float(v_g) - v_ex_g
        print(f"group {g}: V={float(v_g):.15g}, Vexact={v_ex_g:.15g}, V - Vexact={diff_g:.6g}")
        v_total += v_g
        v_exact_total += v_ex_g

    v_float = float(v_total)
    print(f"total:   V={v_float:.15g}, Vexact={v_exact_total:.15g}, V - Vexact={v_float - v_exact_total:.6g}")

    out_path = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "engine_student_score.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    y_all = [v for yg in groups_y for v in yg]
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("field,values\n")
        f.write("y," + ",".join(float(v).hex() for v in y_all) + "\n")
        f.write("V," + v_float.hex() + "\n")
        f.write("Vexact," + float(v_exact_total).hex() + "\n")


if __name__ == "__main__":
    main()
