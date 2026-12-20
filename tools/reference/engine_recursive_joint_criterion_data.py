"""Simulated panel for the gas_joint criterion reference (engine_recursive_joint_criterion.py).

Four series of 50 points, Student t with nu = 5: z_t, w_t ~ N(0, 1), eta_0 = b0 + b1 z + r_s + f_t,
eta_1 = g0 + g1 w, sigma = exp(eta_1), f_{t+1} = xi f_t + kappa_own u_{0,t} + kappa_cross u_{1,t} with the
scores scaled at d = 0.5 (u = I^(-1/2) s, I the expected information of (eta_0, eta_1)), f_0 = 0, at
(b0, b1, g0, g1, kappa_own, kappa_cross, xi) = (0.3, -0.3, -1, 0.3, 0.2, 0.05, 0.6) and r_s ~ N(0, 0.4^2).
NumPy default_rng(seed 23). Writes tests/data/reference/engine_recursive_joint_criterion_data.csv
(header series,t,y,z,w; y, z, w as hex doubles). Run with python -I from the repository root.
"""

import numpy as np

N_SERIES, T_POINTS, NU = 4, 50, 5.0


def main():
    rng = np.random.default_rng(23)
    b0, b1, g0, g1, k_own, k_cross, xi = 0.3, -0.3, -1.0, 0.3, 0.2, 0.05, 0.6
    i_sig = 2 * NU / (NU + 3)
    rows = []
    for s in range(N_SERIES):
        r = rng.normal(0.0, 0.4)
        f = 0.0
        for t in range(T_POINTS):
            z, w = rng.normal(), rng.normal()
            eta_mu = b0 + b1 * z + r + f
            sigma = np.exp(g0 + g1 * w)
            y = eta_mu + sigma * rng.standard_t(NU)
            res = y - eta_mu
            q = NU * sigma * sigma + res * res
            s_mu = (NU + 1) * res / q
            s_sig = -1 + (NU + 1) * res * res / q
            i_mu = (NU + 1) / ((NU + 3) * sigma * sigma)
            f = xi * f + k_own * s_mu / np.sqrt(i_mu) + k_cross * s_sig / np.sqrt(i_sig)
            rows.append((s, t, float(y), float(z), float(w)))
    with open("tests/data/reference/engine_recursive_joint_criterion_data.csv", "w", newline="\n") as out:
        out.write("series,t,y,z,w\n")
        for s, t, y, z, w in rows:
            out.write("%d,%d,%s,%s,%s\n" % (s, t, y.hex(), z.hex(), w.hex()))


if __name__ == "__main__":
    main()
