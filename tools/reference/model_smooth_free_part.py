"""Gaussian models with a smooth whose part without a penalty is maximized over (maximum likelihood) or integrated over a measure
that the rows give (restricted likelihood), minimized directly with mpmath at 200 bits.

    y = X c + sum_l w_l f_l(x) + error,   errors independent Gaussian with standard deviation sigma,   f_l = sum_k b_lk B_k,

B_1 ... B_7 the cubic B-splines with equally spaced knots on [0, 1] and past its ends, w_l the indicator of the rows of a curve
or a number. The penalty is lambda_l |D b_l|^2, D the differences of order o, so the curves without a penalty are the
polynomials of degree below o. A curve is a polynomial, which goes with X, plus a curve with

    sum_i f_l(x_i) = 0 over all the rows,    sum_i w_li^2 f_l(x_i) (x_i^p - m_p) = 0,  p = 1 ... o - 1,

m_p the mean of x^p over all the rows. On these curves (a space of dimension 7 - o) b_l has the density proportional to
exp(-lambda_l |D b_l|^2 / 2). Maximum likelihood maximizes over c and the polynomials. The restricted likelihood integrates over
them: over c with density 1, and over the polynomials with density 1 in the coefficients of polynomials whose curves, less what a
multiple of w_l gives, are orthogonal over the rows of w_l and have mean square 1 there.

Usage (from the repository root):  python -I tools/reference/model_smooth_free_part.py

Writes tests/data/reference/model_smooth_free_part.csv (LF line endings, hexadecimal doubles):
    data,n,x...,level (1 or 2)...,w...,y...
    <case>,order,curves,log-likelihood,sigma,log lambda (per curve)...,fitted mean at the rows...
Cases: ml, ml_levels, ml_number, reml, reml_levels.
"""

import random
from pathlib import Path

import mpmath as mp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "model_smooth_free_part.csv"
mp.mp.prec = 200
N, K = 60, 7


def basis(x):
    h = mp.mpf(1) / (K - 3)
    b = [mp.mpf(1) if (j - 3) * h <= x < (j - 2) * h else mp.mpf(0) for j in range(K + 3)]
    for d in range(1, 4):
        b = [(x - (j - 3) * h) / (d * h) * b[j] + ((j - 2 + d) * h - x) / (d * h) * b[j + 1] for j in range(K + 3 - d)]
    return b


def null_space(C):
    """columns that C (by rows) takes to zero, by elimination with pivots"""
    A, pivots = C.copy(), []
    for r in range(A.rows):
        c = max((j for j in range(A.cols) if j not in pivots), key=lambda j: abs(A[r, j]))
        A[r, :] = A[r, :] / A[r, c]
        for s in range(A.rows):
            if s != r:
                A[s, :] = A[s, :] - A[s, c] * A[r, :]
        pivots.append(c)
    free = [j for j in range(A.cols) if j not in pivots]
    Z = mp.zeros(A.cols, len(free))
    for k, j in enumerate(free):
        Z[j, k] = 1
        for r, c in enumerate(pivots):
            Z[c, k] = -A[r, j]
    return Z


def dot(a, b):
    return mp.fsum(p * q for p, q in zip(a, b))


class case:
    def __init__(self, x, y, fixed, weights, order, restricted):
        self.y, self.restricted = mp.matrix(y), restricted
        B = mp.matrix([basis(v) for v in x])
        D = mp.zeros(K - order, K)
        for r in range(K - order):
            for a in range(order + 1):
                D[r, r + a] = (-1) ** a * mp.binomial(order, a)
        columns, self.G, self.half_log_det = [list(c) for c in fixed], [], mp.mpf(0)
        for w in weights:
            powers = []
            for p in range(1, order):
                m = mp.fsum(v ** p for v in x) / N
                powers.append([v ** p - m for v in x])
            C = mp.zeros(order, K)
            for k in range(K):
                C[0, k] = mp.fsum(B[i, k] for i in range(N))
                for r, q in enumerate(powers):
                    C[r + 1, k] = mp.fsum(w[i] ** 2 * B[i, k] * q[i] for i in range(N))
            Z = null_space(C)
            R = mp.cholesky((D * Z).T * (D * Z))
            BZ = B * Z
            for i in range(N):
                for k in range(BZ.cols):
                    BZ[i, k] *= w[i]
            half = forward(R, BZ.T)  # half' half is the covariance of the curve at lambda = 1
            self.G.append(half.T * half)
            rows, done = mp.fsum(1 for v in w if v != 0), []
            for q in powers:
                c = [a * b for a, b in zip(w, q)]
                if restricted:  # orthogonal to w and to the powers before, mean square 1
                    for e in [w] + done:
                        f = dot(c, e) / dot(e, e)
                        c = [a - f * b for a, b in zip(c, e)]
                    s = mp.sqrt(dot(c, c) / rows)
                    c = [a / s for a in c]
                    done.append(c)
                columns.append(c)
        self.X = mp.matrix(columns).T

    def value(self, u, whole=False):
        V = mp.exp(2 * u[-1]) * mp.eye(N)
        for g, t in zip(self.G, u):
            V = V + mp.exp(-t) * g
        L = mp.cholesky(V)
        A, z = forward(L, self.X), forward(L, self.y)
        H = A.T * A
        c = mp.lu_solve(H, A.T * z)
        e = z - A * c
        v = -mp.fsum(mp.log(L[i, i]) for i in range(N)) - (e.T * e)[0] / 2 - N * mp.log(2 * mp.pi) / 2
        if self.restricted:
            v += self.X.cols * mp.log(2 * mp.pi) / 2 - mp.log(mp.det(H)) / 2
        if not whole:
            return -v
        residual = mp.exp(2 * u[-1]) * mp.lu_solve(V, self.y - self.X * c)
        return v, self.y - residual

    def minimize(self, u):
        h, best = mp.mpf(10) ** -14, self.value(u)
        m = len(u)
        for _ in range(60):
            def at(*moves):
                v = list(u)
                for k, s in moves:
                    v[k] += s * h
                return self.value(v)
            up, down = [at((a, 1)) for a in range(m)], [at((a, -1)) for a in range(m)]
            g = mp.matrix([(p - q) / (2 * h) for p, q in zip(up, down)])
            H = mp.zeros(m, m)
            for a in range(m):
                H[a, a] = (up[a] - 2 * best + down[a]) / h ** 2
                for b in range(a):
                    H[a, b] = H[b, a] = (at((a, 1), (b, 1)) - up[a] - up[b] + 2 * best - down[a] - down[b] + at((a, -1), (b, -1))) / (2 * h ** 2)
            shift = mp.mpf(0)
            while True:
                try:
                    mp.cholesky(H + shift * mp.eye(m))
                    break
                except ValueError:
                    shift = max(2 * shift, mp.mpf("0.1"))
            step, t = mp.lu_solve(H + shift * mp.eye(m), -g), mp.mpf(1)
            t = min(t, 2 / max(abs(s) for s in step)) if max(abs(s) for s in step) > 2 else t
            while (trial := self.value([a + t * s for a, s in zip(u, step)])) > best and t > mp.mpf(10) ** -12:
                t /= 2
            u, best = [a + t * s for a, s in zip(u, step)], min(best, trial)
            if max(abs(s) for s in step) < mp.mpf(10) ** -18:
                return u
        raise SystemExit("no convergence")


def forward(L, M):
    out = M.copy()
    for c in range(M.cols):
        for i in range(M.rows):
            out[i, c] = (out[i, c] - mp.fsum(L[i, j] * out[j, c] for j in range(i))) / L[i, i]
    return out


def main():
    r = random.Random(11)
    x = [round(r.random(), 6) for _ in range(N)]
    level = [1 + (r.random() < 0.4) for _ in range(N)]
    w = [round(0.5 + r.random(), 6) for _ in range(N)]
    y = [round(float(mp.sin(6 * a)) + (0.8 - 1.5 * a if l == 2 else 0) + 0.3 * r.gauss(0, 1), 6) for a, l in zip(x, level)]
    row = lambda v: [float(a).hex() for a in v]
    lines = [["data", str(N)] + row(x) + [str(l) for l in level] + row(w) + row(y)]
    x, w, y = ([mp.mpf(a) for a in v] for v in (x, w, y))
    one = [mp.mpf(1)] * N
    first, second = [mp.mpf(l == 1) for l in level], [mp.mpf(l == 2) for l in level]
    for name, order, fixed, weights, restricted in (
            ("ml", 2, [one], [one], False), ("ml", 3, [one], [one], False), ("ml", 1, [one], [one], False),
            ("ml_levels", 2, [one, second], [first, second], False), ("ml_number", 2, [w], [w], False),
            ("reml", 2, [one], [one], True), ("reml", 3, [one], [one], True), ("reml_levels", 2, [one, second], [first, second], True)):
        m = case(x, y, fixed, weights, order, restricted)
        u = m.minimize([mp.mpf(0)] * len(weights) + [mp.log(mp.mpf("0.3"))])
        v, mean = m.value(u, whole=True)
        print(name, order, mp.nstr(v, 12), [mp.nstr(a, 8) for a in u], flush=True)
        lines.append([name, str(order), str(len(weights)), float(v).hex(), float(mp.exp(u[-1])).hex()] + row(u[:-1]) + row(mean))
    OUT.write_text("\n".join(",".join(l) for l in lines) + "\n", encoding="ascii", newline="\n")


if __name__ == "__main__":
    main()
