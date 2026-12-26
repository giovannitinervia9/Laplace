"""High-precision mpmath reference values for the log-odds bijector and its
inverse for the probit, cauchit, cloglog and loglog ordinal links.

For a link CDF F(u) with survival S(u) = 1 - F(u) and inverse g = F^{-1},
the forward map from log-odds v to u is u(v) = g(1 / (1 + exp(-v))) and its
inverse is psi(u) = log(F(u) / S(u)). Each CSV records central-difference
derivatives of order k = 0..7 as double-double pairs (hi, lo) for:
  which = 0: u(v)
  which = 1: psi(u)
  which = 2: -log psi'(u(v))
  which = 3: log psi'(u)
where psi'(u) = f(u) / (F(u) S(u)) and f = F'.

Usage:
    python -I tools/reference/bijector_log_odds.py
"""

import math
from pathlib import Path
import random
import mpmath as mp


LINKS = ("probit", "cauchit", "cloglog", "loglog")


def link_F(link, z):
    if link == "probit":
        return mp.erfc(-z / mp.sqrt(2)) / 2
    if link == "cauchit":
        return mp.atan2(mp.mpf(1), -z) / mp.pi
    if link == "cloglog":
        return -mp.expm1(-mp.exp(z))
    if link == "loglog":
        return mp.exp(-mp.exp(-z))
    raise ValueError(f"unknown link {link}")


def link_S(link, z):
    if link == "probit":
        return mp.erfc(z / mp.sqrt(2)) / 2
    if link == "cauchit":
        return mp.atan2(mp.mpf(1), z) / mp.pi
    if link == "cloglog":
        return mp.exp(-mp.exp(z))
    if link == "loglog":
        return -mp.expm1(-mp.exp(-z))
    raise ValueError(f"unknown link {link}")


def link_pdf(link, u):
    if link == "probit":
        return mp.exp(-u * u / 2) / mp.sqrt(2 * mp.pi)
    if link == "cauchit":
        return mp.mpf(1) / (mp.pi * (1 + u * u))
    if link == "cloglog":
        return mp.exp(u - mp.exp(u))
    if link == "loglog":
        return mp.exp(-u - mp.exp(-u))
    raise ValueError(f"unknown link {link}")


def eval_psi(link, u):
    return mp.log(link_F(link, u) / link_S(link, u))


def eval_log_psi_prime(link, u):
    return mp.log(link_pdf(link, u) / (link_F(link, u) * link_S(link, u)))


def eval_u_probit(v):
    if abs(v) > 2:
        sign = mp.mpf(1) if v > 0 else mp.mpf(-1)
        u = sign * mp.sqrt(2 * abs(v))
    else:
        u = mp.mpf("0.6") * v

    tol = mp.mpf(10) ** -(mp.mp.dps - 20)
    sqrt_2pi = mp.sqrt(2 * mp.pi)
    sqrt_2 = mp.sqrt(2)

    for _ in range(200):
        F_u = mp.erfc(-u / sqrt_2) / 2
        S_u = mp.erfc(u / sqrt_2) / 2
        phi_u = mp.exp(-u * u / 2) / sqrt_2pi
        res = mp.log(F_u / S_u) - v
        deriv = phi_u / (F_u * S_u)
        step = res / deriv
        u = u - step
        if abs(step) < tol:
            return u
    raise RuntimeError(f"Newton iteration did not converge for probit at v={v}")


def eval_u(link, v):
    if link == "probit":
        return eval_u_probit(v)
    if link == "cauchit":
        p = mp.mpf(1) / (1 + mp.exp(-v))
        return mp.tan(mp.pi * (p - mp.mpf("0.5")))
    if link == "cloglog":
        q = mp.mpf(1) / (1 + mp.exp(v))
        return mp.log(-mp.log(q))
    if link == "loglog":
        p = mp.mpf(1) / (1 + mp.exp(-v))
        return -mp.log(-mp.log(p))
    raise ValueError(f"unknown link {link}")


def central_diffs_0_to_7(vals_by_shift, s):
    out = []
    two_s = 2 * s
    for k in range(8):
        acc = mp.mpf(0)
        for p in range(k + 1):
            sign = -1 if (p & 1) else 1
            acc += sign * math.comb(k, p) * vals_by_shift[k - 2 * p]
        out.append(acc / (two_s ** k))
    return out


def make_u_points(link, rng):
    pts = [0.0, 0.5, -0.5, 1.0, -1.0]
    for _ in range(14):
        pts.append(rng.uniform(-3.0, 3.0))
    if link == "probit":
        for _ in range(14):
            pts.append(rng.uniform(-30.0, 30.0))
    elif link == "cloglog":
        for _ in range(14):
            pts.append(rng.uniform(-60.0, 6.3))
    elif link == "loglog":
        for _ in range(14):
            pts.append(rng.uniform(-6.3, 60.0))
    elif link == "cauchit":
        for _ in range(14):
            sign = rng.choice((-1.0, 1.0))
            e = rng.uniform(-20.0, 60.0)
            pts.append(sign * (2.0 ** e))
    else:
        raise ValueError(f"unknown link {link}")
    return pts


def make_v_points(rng):
    pts = [0.0, 0.5, -0.5, 1.0, -1.0]
    for _ in range(10):
        pts.append(rng.uniform(-3.0, 3.0))
    for _ in range(10):
        pts.append(rng.uniform(-400.0, 400.0))
    return pts


def format_rows(x, which, derivs, min_normal):
    x_hex = float(x).hex()
    rows = []
    for k, val in enumerate(derivs):
        if val == 0 or abs(val) < min_normal:
            continue
        hi = float(val)
        lo = float(val - mp.mpf(hi))
        rows.append(f"{x_hex},{which},{k},{hi.hex()},{lo.hex()}\n")
    return rows


def main():
    mp.mp.dps = 900
    s = mp.mpf("1e-40")
    min_normal = mp.ldexp(1, -1022)
    ref_dir = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)

    shifts = range(-7, 8)

    for link in LINKS:
        rng = random.Random(20261226)
        u_points = make_u_points(link, rng)
        v_points = make_v_points(rng)

        out_path = ref_dir / f"bijector_{link}_log_odds.csv"
        with open(out_path, "w", encoding="utf-8", newline="\n") as fout:
            fout.write("# x,which,k,hi,lo\n")

            for v in v_points:
                v_mp = mp.mpf(v)
                u_vals = {m: eval_u(link, v_mp + m * s) for m in shifts}
                d0 = central_diffs_0_to_7(u_vals, s)
                for row in format_rows(v, 0, d0, min_normal):
                    fout.write(row)

                neg_lp_vals = {m: -eval_log_psi_prime(link, u_vals[m]) for m in shifts}
                d2 = central_diffs_0_to_7(neg_lp_vals, s)
                for row in format_rows(v, 2, d2, min_normal):
                    fout.write(row)

            for u in u_points:
                u_mp = mp.mpf(u)
                psi_vals = {m: eval_psi(link, u_mp + m * s) for m in shifts}
                d1 = central_diffs_0_to_7(psi_vals, s)
                for row in format_rows(u, 1, d1, min_normal):
                    fout.write(row)

                lp_vals = {m: eval_log_psi_prime(link, u_mp + m * s) for m in shifts}
                d3 = central_diffs_0_to_7(lp_vals, s)
                for row in format_rows(u, 3, d3, min_normal):
                    fout.write(row)


if __name__ == "__main__":
    main()
