"""The marginal criterion of a Gaussian model with one curve for each level of a factor, minimized directly, with mpmath at
200 bits.

    y_i = a + c [g_i = 2] + f_{g_i}(x_i) + error,   the errors independent Gaussian with standard deviation sigma,
    f_l = sum_k b_lk B_k,   sum_i f_l(x_i) = 0 over ALL the rows i, whichever their level,

with and without c, the effect of the second level. B_1 ... B_K are the cubic B-splines on K - 3 equal intervals from the
smallest to the largest x. A curve is written as sum_{k<K} t_lk (B_k - m_k), m_k the mean of B_k over the rows, and

    log p(t_l | lambda_l) = -lambda_l t_l'S t_l / 2 + (r log(lambda_l) + log|S|_+ - r log(2 pi)) / 2,

where S holds the integrals of the products of the second derivatives of B_1 ... B_{K-1}, r = K - 2 is its rank and |S|_+ the
product of its nonzero eigenvalues. The criterion is minus the logarithm of the integral of the density of y times the two
p over a, c, t_1 and t_2. Newton's method minimizes it in (log lambda_1, log lambda_2, log sigma), with central differences
whose error is far below a double.

Usage (from the repository root):  python -I tools/reference/model_smooth_by_factor.py

Writes tests/data/reference/model_smooth_by_factor.csv (LF line endings, hexadecimal doubles):
    data,n,x...,level (1 or 2)...,y...
    fit,effect of the level (0 or 1),criterion,a,c,log lambda_1,log lambda_2,sigma,number of points,
        points...,f_1 at the points...,f_2 at the points...
"""

import importlib.util
import random
from pathlib import Path

import mpmath as mp

HERE = Path(__file__).resolve()
OUT = HERE.parents[2] / "tests" / "data" / "reference" / "model_smooth_by_factor.csv"
found = importlib.util.spec_from_file_location("model_flat_smooth", HERE.with_name("model_flat_smooth.py"))
flat = importlib.util.module_from_spec(found)
found.loader.exec_module(flat)  # the B-splines on [0, 1] and the matrix S
mp.mp.prec = 200
N, K = 60, 7


class model:
    def __init__(self, x, level, y, effect):
        self.low, self.width = min(x), max(x) - min(x)
        rows = [self.basis(v) for v in x]
        self.mean = [mp.fsum(r[k] for r in rows) / N for k in range(K - 1)]
        self.effect, self.fixed = effect, 1 + effect
        size = self.fixed + 2 * (K - 1)
        X = mp.zeros(N, size)
        for i in range(N):
            X[i, 0] = 1
            if effect:
                X[i, 1] = level[i] - 1
            for k in range(K - 1):
                X[i, self.fixed + (level[i] - 1) * (K - 1) + k] = rows[i][k] - self.mean[k]
        t, Y = flat.knots(K), mp.matrix(y)
        self.S = flat.penalty(K) / self.width ** 3  # from [0, 1] to the range of x
        # the straight line that is zero at the knot of the function left out spans the kernel of S
        middle = [(t[j + 1] + t[j + 2] + t[j + 3]) / 3 for j in range(K)]
        null = mp.matrix([middle[j] - middle[K - 1] for j in range(K - 1)])
        assert max(abs(v) for v in self.S * null) < mp.mpf(10) ** -45
        unit = null / mp.sqrt((null.T * null)[0])
        self.log_pdet = mp.log(mp.det(self.S + unit * unit.T))
        self.XX, self.Xy, self.yy = X.T * X, X.T * Y, (Y.T * Y)[0]

    def basis(self, v):
        t, s = flat.knots(K), (mp.mpf(v) - self.low) / self.width
        return [flat.bspline(t, j, 3, s) for j in range(K - 1)]

    def solve(self, u):
        s2 = mp.exp(2 * u[2])
        H = self.XX / s2
        for l in range(2):
            o = self.fixed + l * (K - 1)
            for a in range(K - 1):
                for b in range(K - 1):
                    H[o + a, o + b] += mp.exp(u[l]) * self.S[a, b]
        return H, mp.lu_solve(H, self.Xy / s2), s2

    def criterion(self, u):
        H, b, s2 = self.solve(u)
        r = K - 2
        exponent = self.yy / s2 - (b.T * self.Xy)[0] / s2  # at the mode, the penalties included
        return (exponent + mp.log(mp.det(H)) - r * (u[0] + u[1]) - 2 * self.log_pdet
                + (N + 2 * r - H.rows) * mp.log(2 * mp.pi)) / 2 + N * u[2]

    def minimize(self, u):
        h, best = mp.mpf(10) ** -15, self.criterion(u)
        for _ in range(60):
            def at(*moves):
                v = list(u)
                for k, s in moves:
                    v[k] += s * h
                return self.criterion(v)
            g = mp.matrix([(at((k, 1)) - at((k, -1))) / (2 * h) for k in range(3)])
            Q = mp.zeros(3)
            for a in range(3):
                Q[a, a] = (at((a, 1)) - 2 * best + at((a, -1))) / h ** 2
                for b in range(a):
                    Q[a, b] = Q[b, a] = (at((a, 1), (b, 1)) - at((a, 1), (b, -1)) - at((a, -1), (b, 1))
                                         + at((a, -1), (b, -1))) / (4 * h ** 2)
            values, vectors = mp.eigsy(Q)
            step = vectors * mp.matrix([-c / max(abs(e), mp.mpf("0.01")) for c, e in zip(vectors.T * g, values)])
            size = max(abs(v) for v in step)
            if size < mp.mpf(10) ** -20:
                assert min(values) > 0
                return u
            step *= min(1, 1 / size)
            while self.criterion([p + s for p, s in zip(u, step)]) > best and max(abs(v) for v in step) > mp.mpf(10) ** -18:
                step /= 2
            u = [p + s for p, s in zip(u, step)]
            best = self.criterion(u)
        raise RuntimeError("no minimum")


def main():
    r = random.Random(20261227)
    level = [1 if i % 5 < 2 else 2 for i in range(N)]
    x = [r.random() ** (2 if l == 1 else 0.7) for l in level]  # the levels have different means of x
    y = [(float(mp.sin(5 * v)) if l == 1 else 1.5 * float(mp.cos(6 * v)) - 0.8) + 0.2 * r.gauss(0, 1) for v, l in zip(x, level)]
    lines = [["data", str(N)] + [v.hex() for v in x] + [str(l) for l in level] + [v.hex() for v in y]]
    points = [min(x) + (max(x) - min(x)) * q / 8 for q in range(9)]
    for effect in (0, 1):
        m = model(x, level, y, effect)
        u = m.minimize([mp.mpf(-3), mp.mpf(-3), mp.log(mp.mpf("0.3"))])
        b = m.solve(u)[1]
        rows = [[v - w for v, w in zip(m.basis(p), m.mean)] for p in points]
        curves = [mp.fsum(row[k] * b[m.fixed + l * (K - 1) + k] for k in range(K - 1)) for l in range(2) for row in rows]
        out = [m.criterion(u), b[0], b[1] if effect else mp.mpf(0), u[0], u[1], mp.exp(u[2])]
        print(effect, [mp.nstr(v, 17) for v in out], flush=True)
        lines.append(["fit", str(effect)] + [float(v).hex() for v in out] + [str(len(points))]
                     + [float(v).hex() for v in points + curves])
    OUT.write_text("\n".join(",".join(q) for q in lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
