"""High-precision mpmath reference values for the log cell probability
h(c, w) = log(F(c) - F(c - w)) (w > 0) and its mixed partial derivatives
of total order 0 <= i + j <= 5 for the logit, probit, cauchit, cloglog and
loglog ordinal links.

Each derivative is computed by the product of two central differences at
500-digit precision and written as a double-double pair (hi, lo).

Usage:
    python -I tools/reference/distrib_ordinal_cell.py
"""

import math
from pathlib import Path
import mpmath as mp


LINKS = ("logit", "probit", "cauchit", "cloglog", "loglog")
W_VALUES = (1e-8, 1e-4, 0.01, 0.1, 0.5, 0.95, 1.0, 1.05, 2.0, 4.0, 8.0, 20.0)
M_VALUES = (0.0, 0.3, -0.3, 1.5, -1.5, 4.0, -4.0, 10.0, -10.0, 30.0, -30.0)


def link_F(link, z):
    if link == "logit":
        return mp.mpf(1) / (1 + mp.exp(-z))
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
    if link == "logit":
        return mp.mpf(1) / (1 + mp.exp(z))
    if link == "probit":
        return mp.erfc(z / mp.sqrt(2)) / 2
    if link == "cauchit":
        return mp.atan2(mp.mpf(1), z) / mp.pi
    if link == "cloglog":
        return mp.exp(-mp.exp(z))
    if link == "loglog":
        return -mp.expm1(-mp.exp(-z))
    raise ValueError(f"unknown link {link}")


def eval_h(link, c, w):
    Fc = link_F(link, c)
    Sc = link_S(link, c)
    if Fc < Sc:
        diff = Fc - link_F(link, c - w)
    else:
        diff = link_S(link, c - w) - Sc
    return mp.log(diff)


def main():
    mp.mp.dps = 500
    min_normal = mp.ldexp(1, -1022)
    zero_hex = (0.0).hex()

    pairs = [(order - j, j) for order in range(6) for j in range(order + 1)]

    out_path = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_ordinal_cell.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8", newline="\n") as fout:
        fout.write("# link,c,w,i,j,hi,lo\n")

        for link in LINKS:
            for w_raw in W_VALUES:
                w = float(w_raw)
                w_mp = mp.mpf(w)
                s = mp.mpf("1e-30") * min(mp.mpf(1), w_mp)
                two_s = 2 * s

                for m_raw in M_VALUES:
                    c = float(m_raw) + 0.5 * w
                    c_mp = mp.mpf(c)

                    if link == "cloglog" and (c_mp - w_mp) > 6:
                        continue
                    if link == "loglog" and c_mp < -6:
                        continue

                    cache = {}

                    def h_shifted(dc, dw):
                        key = (dc, dw)
                        val = cache.get(key)
                        if val is None:
                            val = eval_h(link, c_mp + dc * s, w_mp + dw * s)
                            cache[key] = val
                        return val

                    c_hex = c.hex()
                    w_hex = w.hex()

                    for i, j in pairs:
                        acc = mp.mpf(0)
                        for p in range(i + 1):
                            bi = math.comb(i, p)
                            dc = i - 2 * p
                            for q in range(j + 1):
                                bj = math.comb(j, q)
                                dw = j - 2 * q
                                sign = -1 if ((p + q) & 1) else 1
                                acc += sign * bi * bj * h_shifted(dc, dw)
                        val = acc / (two_s ** (i + j))

                        if val == 0 or abs(val) < min_normal:
                            hi_hex = zero_hex
                            lo_hex = zero_hex
                        else:
                            hi = float(val)
                            lo = float(val - mp.mpf(hi))
                            hi_hex = hi.hex()
                            lo_hex = lo.hex()

                        fout.write(f"{link},{c_hex},{w_hex},{i},{j},{hi_hex},{lo_hex}\n")


if __name__ == "__main__":
    main()
