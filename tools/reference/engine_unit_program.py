"""Reference derivatives (orders 3 to 5) of the unit log-density for the four nested and smooth
unit models, computed directly from the definition via high-precision central differences with
mpmath (400 decimal digits, step h = 1e-40).

Usage (from the repository root):  python -I tools/reference/engine_unit_program.py

Writes tests/data/reference/engine_unit_program.csv (LF line endings, hexadecimal doubles):
    # beta,<6 hex doubles>
    unit,<model>,<index>,<e0>,<e1>,<e2>,<e3>,<t>,<y>
    d,<model>,<index>,<m>,<b_1>-<b_2>-...,<hex value>
"""

import itertools
import math
from pathlib import Path
import random

import mpmath as mp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "engine_unit_program.csv"
SEED = 20261223
N_UNITS = 6
DPS = 400
MODELS = ("nested_gaussian", "nested_gamma", "smooth_gaussian", "smooth_gamma")


def plogis(z):
    """Logistic function 1 / (1 + exp(-z))."""
    return 1 / (1 + mp.exp(-z))


def gaussian1_logpdf(y, mu, sigma):
    """Log-density of gaussian1(mu, sigma)."""
    return -mp.log(sigma) - mp.log(2 * mp.pi) / 2 - (y - mu) ** 2 / (2 * sigma ** 2)


def gamma1_logpdf(y, mu, phi):
    """Log-density of gamma1(mu, phi) with shape s = 1 / phi."""
    s = 1 / phi
    return s * mp.log(s / mu) + (s - 1) * mp.log(y) - s * y / mu - mp.loggamma(s)


def legendre_smooth(u, beta_mp):
    """Evaluate S(u) = sum_{m=0}^5 beta_m sqrt((2m + 1) / 4) P_m((u + 1.5) / 2 - 1)."""
    z = (u + mp.mpf("1.5")) / 2 - 1
    p_prev = mp.mpf(1)
    p_curr = z
    total = beta_mp[0] * mp.sqrt(mp.mpf(1) / 4) * p_prev
    total += beta_mp[1] * mp.sqrt(mp.mpf(3) / 4) * p_curr
    for m in range(2, 6):
        p_next = ((2 * m - 1) * z * p_curr - (m - 1) * p_prev) / m
        total += beta_mp[m] * mp.sqrt(mp.mpf(2 * m + 1) / 4) * p_next
        p_prev, p_curr = p_curr, p_next
    return total


def unit_mu(model, e0, e1, e2, t, beta_mp):
    """Compute the mean mu of a unit at the unmoved predictors."""
    if model in ("nested_gaussian", "nested_gamma"):
        a_val = mp.exp(e0)
        s_val = mp.exp(e2 / 2) + mp.mpf(0.1)
        c_val = a_val * plogis((t - e1) / s_val)
        if model == "nested_gaussian":
            return c_val + a_val / (1 + c_val * c_val)
        return c_val + mp.mpf(0.2) * a_val
    u0 = e0 * mp.exp(-e1 * t)
    f0 = legendre_smooth(u0, beta_mp)
    if model == "smooth_gaussian":
        sigma = mp.exp(e2)
        return f0 + mp.mpf(0.1) * sigma * mp.exp(f0 / 2)
    return mp.exp(f0 + e0 / 4)


def make_log_density(model, t_mp, y_mp, u0_mp, beta_mp):
    """Return L(b) evaluating the unit log-density at base vector b."""
    c_01 = mp.mpf(0.1)
    c_02 = mp.mpf(0.2)
    inv_fact = [mp.mpf(1) / math.factorial(k) for k in range(5)]

    if model == "nested_gaussian":
        def eval_l(b):
            e0, e1, e2, e3 = b
            a_val = mp.exp(e0)
            s_val = mp.exp(e2 / 2) + c_01
            c_val = a_val * plogis((t_mp - e1) / s_val)
            mu = c_val + a_val / (1 + c_val * c_val)
            sigma = mp.exp(e3)
            return gaussian1_logpdf(y_mp, mu, sigma)
        return eval_l

    if model == "nested_gamma":
        def eval_l(b):
            e0, e1, e2, e3 = b
            a_val = mp.exp(e0)
            s_val = mp.exp(e2 / 2) + c_01
            c_val = a_val * plogis((t_mp - e1) / s_val)
            mu = c_val + c_02 * a_val
            phi = mp.exp(e3)
            return gamma1_logpdf(y_mp, mu, phi)
        return eval_l

    if model == "smooth_gaussian":
        def eval_l(b):
            e0, e1, e2 = b[0], b[1], b[2]
            u = e0 * mp.exp(-e1 * t_mp)
            du = u - u0_mp
            f = legendre_smooth(u, beta_mp)
            du_pow = mp.mpf(1)
            for k in range(5):
                if b[3 + k] != 0:
                    f += b[3 + k] * du_pow * inv_fact[k]
                du_pow *= du
            sigma = mp.exp(e2)
            mu = f + c_01 * sigma * mp.exp(f / 2)
            return gaussian1_logpdf(y_mp, mu, sigma)
        return eval_l

    def eval_l(b):
        e0, e1, e2 = b[0], b[1], b[2]
        u = e0 * mp.exp(-e1 * t_mp)
        du = u - u0_mp
        f = legendre_smooth(u, beta_mp)
        du_pow = mp.mpf(1)
        for k in range(5):
            if b[3 + k] != 0:
                f += b[3 + k] * du_pow * inv_fact[k]
            du_pow *= du
        mu = mp.exp(f + e0 / 4)
        phi = mp.exp(e2)
        return gamma1_logpdf(y_mp, mu, phi)
    return eval_l


def central_diff_deriv(multi, b0, h, nb, eval_l, cache):
    """Compute the partial derivative for sorted multi-index via product of central differences."""
    order = len(multi)
    total = mp.mpf(0)
    for signs in itertools.product((-1, 1), repeat=order):
        steps = [0] * nb
        prod_sign = 1
        for idx, sgn in zip(multi, signs):
            steps[idx] += sgn
            prod_sign *= sgn
        key = tuple(steps)
        val = cache.get(key)
        if val is None:
            pt = [b0[j] + steps[j] * h for j in range(nb)]
            val = eval_l(pt)
            cache[key] = val
        total += prod_sign * val
    return total / ((2 * h) ** order)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    beta = [-0.5 + 0.2 * math.sin(m + 1) for m in range(6)]
    rng = random.Random(SEED)

    lines = ["# beta," + ",".join(b.hex() for b in beta)]

    with mp.workdps(DPS):
        h = mp.mpf("1e-40")
        thresh_factor = mp.mpf("1e-60")
        beta_mp = [mp.mpf(b) for b in beta]

        for model in MODELS:
            smooth = model.startswith("smooth_")
            nb = 8 if smooth else 4

            for u_idx in range(N_UNITS):
                e0 = rng.uniform(0.3, 1.5)
                e1 = rng.uniform(0.1, 0.9)
                e2 = rng.uniform(-0.6, 0.8)
                e3 = 0.0 if smooth else rng.uniform(-0.7, 0.5)
                t_val = rng.uniform(0.2, 2.0)

                e0_mp = mp.mpf(e0)
                e1_mp = mp.mpf(e1)
                e2_mp = mp.mpf(e2)
                e3_mp = mp.mpf(e3)
                t_mp = mp.mpf(t_val)

                mu_mp = unit_mu(model, e0_mp, e1_mp, e2_mp, t_mp, beta_mp)
                y_val = float(mu_mp * mp.mpf(1.0 + rng.uniform(-0.3, 0.3)))
                y_mp = mp.mpf(y_val)

                u0_mp = e0_mp * mp.exp(-e1_mp * t_mp) if smooth else mp.mpf(0)
                eval_l = make_log_density(model, t_mp, y_mp, u0_mp, beta_mp)

                if smooth:
                    b0 = [e0_mp, e1_mp, e2_mp] + [mp.mpf(0)] * 5
                else:
                    b0 = [e0_mp, e1_mp, e2_mp, e3_mp]

                lines.append(
                    f"unit,{model},{u_idx},{e0.hex()},{e1.hex()},{e2.hex()},{e3.hex()},{t_val.hex()},{y_val.hex()}"
                )

                cache = {}
                for order in (3, 4, 5):
                    order_vals = []
                    max_abs = mp.mpf(0)
                    for multi in itertools.combinations_with_replacement(range(nb), order):
                        dv = central_diff_deriv(multi, b0, h, nb, eval_l, cache)
                        av = abs(dv)
                        if av > max_abs:
                            max_abs = av
                        order_vals.append((multi, dv))

                    cutoff = thresh_factor * max_abs
                    if max_abs > 0:
                        for multi, dv in order_vals:
                            if abs(dv) >= cutoff:
                                tag = "-".join(str(b) for b in multi)
                                lines.append(f"d,{model},{u_idx},{order},{tag},{float(dv).hex()}")

                print(f"{model} unit {u_idx + 1}/{N_UNITS}", flush=True)

    with open(OUT, "w", newline="\n", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")
    print(f"{OUT.name}: {len(lines)} lines", flush=True)


if __name__ == "__main__":
    main()
