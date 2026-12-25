"""The marginal criterion of a Gaussian model with one smooth, at given weights of its penalty, from the definition, with
mpmath at 200 bits.

    y_i = a + sum_j b_j B_j(x_i) + error,   the errors independent Gaussian with standard deviation 0.1,
    log p(b | lambda) = -lambda b'S b / 2 + (r log(lambda) + log|S|_+ - r log(2 pi)) / 2,

with B_1 ... B_K the cubic B-splines on K - 3 equal intervals of [0, 1] (the last one is left out, because the constant a
is in the model), S the matrix of the integrals of the products of their second derivatives, r = K - 2 its rank and |S|_+
the product of its nonzero eigenvalues. The criterion at u = log(lambda) is minus the logarithm of the integral of the
density of y times p(b | lambda) over a and b, which is Gaussian. S is exact: a straight line has penalty zero. The numbers
of the basis and of S in the file are the doubles nearest to the exact ones.

Usage (from the repository root):  python -I tools/reference/model_flat_smooth.py

Writes tests/data/reference/model_flat_smooth.csv (LF line endings, hexadecimal doubles), two kinds of lines:
    basis,K,n,basis by rows (n rows of K - 1)...,S by rows...
    data,K,name,number of weights,y...,u and criterion of each weight...
"""

import random
from pathlib import Path

import mpmath as mp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "model_flat_smooth.csv"
mp.mp.prec = 200
N, SIGMA = 80, 0.1


def knots(K):
    return [mp.mpf(0)] * 4 + [mp.mpf(i) / (K - 3) for i in range(1, K - 3)] + [mp.mpf(1)] * 4


def bspline(t, j, degree, x, derivative=0):
    """The B-spline j of the knots t, or its derivative, by the recursion of the degree; x = 1 belongs to the last interval."""
    def ratio(a, b):
        return a / b if b != 0 else mp.mpf(0)
    if degree == 0:
        inside = t[j] <= x < t[j + 1] or (x == 1 and t[j] < t[j + 1] == 1)
        return mp.mpf(1 if inside else 0)
    left, right = t[j + degree] - t[j], t[j + degree + 1] - t[j + 1]
    if derivative:
        return degree * (ratio(bspline(t, j, degree - 1, x, derivative - 1), left) -
                         ratio(bspline(t, j + 1, degree - 1, x, derivative - 1), right))
    return ratio((x - t[j]) * bspline(t, j, degree - 1, x), left) + \
        ratio((t[j + degree + 1] - x) * bspline(t, j + 1, degree - 1, x), right)


def penalty(K):
    """The second derivatives are straight lines in each interval, so Gauss's rule with two points is exact."""
    t, h, S = knots(K), mp.mpf(1) / (K - 3), mp.zeros(K - 1)
    for i in range(K - 3):
        for s in (-1, 1):
            x = h * (i + (1 + s / mp.sqrt(3)) / 2)
            d = [bspline(t, j, 3, x, 2) for j in range(K - 1)]
            for a in range(K - 1):
                for b in range(K - 1):
                    S[a, b] += d[a] * d[b] * h / 2
    return S


def criterion(X, S, null, y, u):
    n, p = X.rows, X.cols
    r, lam, s2 = p - 2, mp.exp(mp.mpf(u)), mp.mpf(SIGMA) ** 2
    H = X.T * X / s2
    for a in range(p - 1):
        for b in range(p - 1):
            H[a + 1, b + 1] += lam * S[a, b]
    x = mp.lu_solve(H, X.T * y / s2)
    e, b = y - X * x, x[1:, 0]
    unit = null / mp.sqrt((null.T * null)[0])
    log_pdet = mp.log(mp.det(S + unit * unit.T))
    return ((e.T * e)[0] / s2 + lam * (b.T * S * b)[0] + mp.log(mp.det(H)) - r * mp.mpf(u) - log_pdet
            + (n + r - p) * mp.log(2 * mp.pi)) / 2 + n * mp.log(mp.mpf(SIGMA))


def main():
    lines = []
    for K in (8, 20):
        t, S = knots(K), penalty(K)
        x = [i / (N - 1) for i in range(N)]
        B = mp.matrix([[bspline(t, j, 3, mp.mpf(v)) for j in range(K - 1)] for v in x])
        X = mp.matrix([[mp.mpf(1)] + list(B[i, :]) for i in range(N)])
        # the straight line that is zero at the knot of the function left out
        middle = [(t[j + 1] + t[j + 2] + t[j + 3]) / 3 for j in range(K)]
        null = mp.matrix([middle[j] - middle[K - 1] for j in range(K - 1)])
        assert max(abs(v) for v in S * null) < mp.mpf(10) ** -50
        lines.append(["basis", str(K), str(N)] + [float(v).hex() for v in B] + [float(v).hex() for v in S])
        for name, curve, weights in (("flat", 0.0, (0, 10, 15, 18, 20, 21.5, 24, 25.7)), ("curved", 1.0, (-10, -5, 0, 3))):
            r = random.Random(20261225)
            y = [1 + 2 * v + curve * float(mp.sin(6 * v)) + SIGMA * r.gauss(0, 1) for v in x]
            values = [criterion(X, S, null, mp.matrix(y), u) for u in weights]
            print(K, name, [mp.nstr(v, 17) for v in values], flush=True)
            lines.append(["data", str(K), name, str(len(weights))] + [v.hex() for v in y]
                         + [q.hex() for u, v in zip(weights, values) for q in (float(u), float(v))])
    OUT.write_text("\n".join(",".join(q) for q in lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
