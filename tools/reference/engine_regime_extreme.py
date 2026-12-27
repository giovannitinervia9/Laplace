"""Reference of hidden Markov chains with small leaving probabilities or states whose posterior is 0 in double precision.

Two series of 6 Poisson counts: (2, 1, 12, 25, 27, 3) and (24, 11, 1, 0, 3, 22). Every model is a K-state Poisson
chain with state mean exp(b_k + r_s), uniform initial law, constant transition matrix with G_jm proportional to
exp(-gamma_jm) for m != j and G_jj proportional to 1, and coordinates (b_0 .. b_S, gamma (K S), r_0, r_1) with
r = (0.1, -0.15). F(x) = -sum over the series of the log-likelihood, by the forward recursion on probabilities.
Models:
  k2_leave2, k2_leave6: K = 2, b = (0.7, 3.2), leaving probabilities 1e-2 and 1e-6.
  k3_leave2, k3_leave6: K = 3, b = (0.0, 1.8, 3.4), leaving probabilities 1e-2 and 1e-6.
  k2_zero_first: K = 2, b = (7.6, 1.5), leaving probability 1e-2.
  k2_zero_last: K = 2, b = (1.5, 7.6), leaving probability 1e-2.
  k3_zero: K = 3, b = (0.7, 7.6, 3.2), leaving probability 1e-2.
    (a mean near 2000 at counts up to 27: the density is below exp(-1700) times the other)
  k3_far_first, k3_far_last: K = 3, b = (6.3, 0.7, 3.2) and (0.7, 3.2, 6.3), leaving probability 1e-2.
    (a mean near 545: its density is positive in double precision, below exp(-350), with scores near -545)
  sym_leave2, sym_leave6, sym_zero_first, sym_zero_last: K = 2 with one transition coordinate gamma for both states,
    coordinates (b_0, b_1, gamma, r_0, r_1), at the b and gamma of the k2_* models.

Writes tests/data/reference/engine_regime_extreme_data.csv and tests/data/reference/engine_regime_extreme.csv.
Run with python -I from the repository root.
"""

import importlib.util

import mpmath as mp

SERIES = (
    (2, 1, 12, 25, 27, 3),
    (24, 11, 1, 0, 3, 22),
)


def load(name):
    spec = importlib.util.spec_from_file_location(name, "tools/reference/%s.py" % name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def leave_gamma(K, leave):
    with mp.workdps(60):
        l = mp.mpf(leave)
        g = float(mp.log((mp.mpf(1) - l) * (K - 1) / l))
    return [g] * (K * (K - 1))


def make_model(K):
    S = K - 1

    def f(x):
        b = x[:K]
        gam = x[K:K + K * S]
        r = x[K + K * S:]
        G = []
        for j in range(K):
            row = [mp.mpf(1) if m == j else mp.exp(-gam[j * S + (m if m < j else m - 1)]) for m in range(K)]
            tot = mp.fsum(row)
            G.append([v / tot for v in row])
        total = mp.mpf(0)
        for s, ys in enumerate(SERIES):
            rs = r[s]
            alpha = None
            for yv in ys:
                lf = mp.log(mp.factorial(yv))
                probs = [mp.exp(-mp.exp(b[k] + rs) + yv * (b[k] + rs) - lf) for k in range(K)]
                if alpha is None:
                    alpha = [p / K for p in probs]
                else:
                    alpha = [probs[k] * mp.fsum(alpha[j] * G[j][k] for j in range(K)) for k in range(K)]
            total -= mp.log(mp.fsum(alpha))
        return total

    return f


def write_data(path):
    lines = ["series,t,x,y"]
    xhex = (0.0).hex()
    for s, ys in enumerate(SERIES):
        for t, yv in enumerate(ys):
            lines.append("%d,%d,%s,%d" % (s, t, xhex, yv))
    with open(path, "w", newline="\n") as out:
        out.write("\n".join(lines) + "\n")


def main():
    tools = load("engine_recursive_tools")
    write_data("tests/data/reference/engine_regime_extreme_data.csv")
    r = [0.1, -0.15]
    g2_2 = leave_gamma(2, "1e-2")
    g2_6 = leave_gamma(2, "1e-6")
    g3_2 = leave_gamma(3, "1e-2")
    g3_6 = leave_gamma(3, "1e-6")
    f2 = make_model(2)
    f3 = make_model(3)

    def f_sym(x):
        return f2([x[0], x[1], x[2], x[2], x[3], x[4]])

    models = {
        "k2_leave2": (f2, [0.7, 3.2] + g2_2 + r),
        "k2_leave6": (f2, [0.7, 3.2] + g2_6 + r),
        "k3_leave2": (f3, [0.0, 1.8, 3.4] + g3_2 + r),
        "k3_leave6": (f3, [0.0, 1.8, 3.4] + g3_6 + r),
        "k2_zero_first": (f2, [7.6, 1.5] + g2_2 + r),
        "k2_zero_last": (f2, [1.5, 7.6] + g2_2 + r),
        "k3_zero": (f3, [0.7, 7.6, 3.2] + g3_2 + r),
        "k3_far_first": (f3, [6.3, 0.7, 3.2] + g3_2 + r),
        "k3_far_last": (f3, [0.7, 3.2, 6.3] + g3_2 + r),
        "sym_leave2": (f_sym, [0.7, 3.2, g2_2[0]] + r),
        "sym_leave6": (f_sym, [0.7, 3.2, g2_6[0]] + r),
        "sym_zero_first": (f_sym, [7.6, 1.5, g2_2[0]] + r),
        "sym_zero_last": (f_sym, [1.5, 7.6, g2_2[0]] + r),
    }
    tools.write_reference("tests/data/reference/engine_regime_extreme.csv", models, True)
    print("ok")


if __name__ == "__main__":
    main()
