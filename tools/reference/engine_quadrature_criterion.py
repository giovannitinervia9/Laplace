"""Reference values of the marginal criterion by adaptive Gauss-Hermite points (include/laplace/engine/quadrature_criterion.hpp).

Usage (from the repository root):  python -I tools/reference/engine_quadrature_criterion.py [processes]

Writes tests/data/reference/engine_quadrature_criterion.csv: case, quantity (value, gradient, hessian, integral), i, j, value (hi, lo),
hex doubles. The value comes from its definition alone, with mpmath at 60 digits: the mode of the rows and the density of
the normal scores z, the width P, the Cholesky factor of P^-1 that starts from the first effect, the sum
over the points. Gradient and Hessian are central differences of that value. `integral` is minus the log-likelihood with the
integral of each group computed by mpmath (one effect only, not with the cauchit link, whose rows have no fast end).

The width P is minus the second derivative of the rows and the density of z, in z at the mode, when the information is the
observed one: D (I + H) D with H minus the second derivative of the density of z in b. With the expected information it is
S^-1 + D I D.

Rows: x = (-0.5, 0.3, 1.0) in each group. Outer coordinates: log of the scale and of the degrees of freedom of each law that has
them, atanh of the correlation, log of the degrees of freedom of the coupling, then the coefficients.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

from mpmath import diff, erfinv, exp, expm1, fsum, gamma, log, loggamma, lu_solve, matrix, mp, mpf, norm, pi, quad, sqrt, tanh

mp.dps = 60
X = [mpf(-1) / 2, mpf(3) / 10, mpf(1)]
HALF_L2PI = log(2 * pi) / 2
COUNTS = [[2, 0, 3], [0, 1, 1], [4, 2, 7]]
BINARY = [[1, 0, 1], [0, 0, 1], [1, 1, 0]]
SAME = [[1, 1, 1], [0, 0, 1], [0, 0, 0]]
AWAY = [[mpf(1) / 2, mpf(-1), mpf(2)], [mpf(5) / 2, mpf(3), mpf(11) / 4], [mpf(1), mpf(5) / 4, mpf(-1) / 4]]
REAL = [[mpf(1) / 2, mpf(-1), mpf(2)], [mpf(-3) / 4, mpf(1) / 4, mpf(3) / 2], [mpf(1), mpf(5) / 4, mpf(-1) / 4]]


def points(n):
    """the zeros of He_n and weights of sum 1"""
    def he(k, x):
        a, b = mpf(1), x
        for j in range(1, k):
            a, b = b, x * b - j * a
        return b if k > 0 else a
    c = [mpf(0)] * (n + 1)
    v = mpf(1)
    for k in range(n // 2 + 1):
        c[2 * k] = v
        v = -v * (n - 2 * k) * (n - 2 * k - 1) / (2 * (k + 1))
    xs = [x.real for x in mp.polyroots(c, maxsteps=500, extraprec=400)] if n > 1 else [mpf(0)]
    return sorted(xs), [mp.factorial(n) / (n * he(n - 1, x)) ** 2 for x in sorted(xs)]


def t_logf(x, n):
    return loggamma((n + 1) / 2) - loggamma(n / 2) - log(n * pi) / 2 - (n + 1) / 2 * log(1 + x * x / n)


def t_score(x, n):
    central = x * gamma((n + 1) / 2) / gamma(n / 2) / sqrt(n * pi) * mp.hyp2f1(mpf(1) / 2, (n + 1) / 2, mpf(3) / 2, -x * x / n)
    return sqrt(mpf(2)) * erfinv(2 * central)


def t_slope(x, n):
    return exp(t_logf(x, n) + t_score(x, n) ** 2 / 2 + HALF_L2PI)


def t_quantile(z, n):
    x, enough = z, mpf(10) ** (6 - mp.dps)
    with mp.workdps(mp.dps + 30):  # far in a tail the central probability is close to 1
        for _ in range(300):
            step = (t_score(x, n) - z) / t_slope(x, n)
            while abs(step) > 1 + abs(x):
                step /= 2
            x -= step
            if abs(step) < enough * (1 + abs(x)):
                return x
    raise SystemExit("no quantile")


class Case:
    """response, information, laws of the effects, coupling, points, outer point"""

    def __init__(self, name, response, information, laws, coupling, K, u, data):
        self.name, self.response, self.information, self.laws, self.coupling = name, response, information, laws, coupling
        self.K, self.u, self.data = K, [mpf(a) / 100 for a in u], data
        self.q = len(laws)
        x, w = points(K)
        self.points = [((a,), v) for a, v in zip(x, w)] if self.q == 1 else [((a, b), v * r) for a, v in zip(x, w) for b, r in zip(x, w)]
        self.start = [[mpf(0)] * self.q for _ in data]

    def split(self, u):
        k, laws = 0, []
        for law in self.laws:
            laws.append((exp(u[k]), exp(u[k + 1]) if law == "student_t1" else None))
            k += 2 if law == "student_t1" else 1
        a = nu = None
        if self.coupling:
            a, k = u[k], k + 1
            if self.coupling == "student":
                nu, k = exp(u[k]), k + 1
        return laws, a, nu, u[k:]

    def rows(self, y, b, beta):
        out = []
        for yi, x in zip(y, X):
            if self.response == "location_scale":
                ls = beta[1] + b[1]
                out.append(-(yi - beta[0] - b[0]) ** 2 * exp(-2 * ls) / 2 - ls - HALF_L2PI)
                continue
            e = beta[0] + b[0] + (beta[1] + (b[1] if self.q == 2 else 0)) * x
            if self.response == "poisson":
                out.append(yi * e - exp(e) - loggamma(mpf(yi) + 1))
            elif self.response == "cauchit":
                out.append(log(mpf(1) / 2 + (1 if yi else -1) * mp.atan(e) / pi))
            else:  # Bernoulli, complementary log-log link
                out.append(log(-expm1(-exp(e))) if yi else -exp(e))
        return fsum(out)

    def curvature(self, y, b, laws, a, nu, beta):
        """minus the second derivatives in the effects of the rows and the density of the normal scores"""
        f = lambda *t: self.log_joint(y, t, laws, a, nu, beta)
        if self.q == 1:
            return matrix([[-diff(f, b[0], 2)]])
        h = [-diff(f, (b[0], b[1]), n) for n in ((2, 0), (1, 1), (0, 2))]
        return matrix([[h[0], h[1]], [h[1], h[2]]])

    def info(self, b, beta):
        if self.response == "location_scale":
            return matrix([[len(X) * exp(-2 * (beta[1] + b[1])), 0], [0, 2 * len(X)]])
        e = [beta[0] + b[0] + beta[1] * x for x in X]
        return matrix([[fsum(exp(2 * v) / expm1(exp(v)) for v in e)]])

    @staticmethod
    def score(law, b):
        return b / law[0] if law[1] is None else t_score(b / law[0], law[1])

    @staticmethod
    def slope(law, b):
        return 1 / law[0] if law[1] is None else t_slope(b / law[0], law[1]) / law[0]

    @staticmethod
    def back(law, z):
        return law[0] * (z if law[1] is None else t_quantile(z, law[1]))

    def log_scores(self, z, a, nu):
        if self.q == 1:
            return -z[0] ** 2 / 2 - HALF_L2PI
        r = tanh(a) if a is not None else mpf(0)
        d = 1 - r * r
        if nu is None:
            return -2 * HALF_L2PI - log(d) / 2 - (z[0] ** 2 - 2 * r * z[0] * z[1] + z[1] ** 2) / (2 * d)
        s = [t_quantile(v, nu) for v in z]
        form = (s[0] ** 2 - 2 * r * s[0] * s[1] + s[1] ** 2) / d
        joint = loggamma((nu + 2) / 2) - loggamma(nu / 2) - log(nu * pi) - log(d) / 2 - (nu + 2) / 2 * log(1 + form / nu)
        return joint - fsum(t_logf(v, nu) for v in s) - fsum(v * v / 2 for v in z) - 2 * HALF_L2PI

    def log_joint(self, y, b, laws, a, nu, beta):
        return self.rows(y, b, beta) + self.log_scores([self.score(w, v) for w, v in zip(laws, b)], a, nu)

    def mode(self, g, laws, a, nu, beta):
        y, b = self.data[g], list(self.start[g])
        f = lambda *t: self.log_joint(y, t, laws, a, nu, beta)
        for _ in range(200):
            if self.q == 1:
                step = [-diff(f, b[0]) / abs(diff(f, b[0], 2))]  # uphill where the curvature has the wrong sign
            else:
                gr = matrix([diff(f, tuple(b), n) for n in ((1, 0), (0, 1))])
                h = [diff(f, tuple(b), n) for n in ((2, 0), (1, 1), (0, 2))]
                step = list(lu_solve(matrix([[h[0], h[1]], [h[1], h[2]]]), gr))
            size = norm(matrix(step))
            shorten = min(mpf(1), 1 / size) if size else mpf(1)
            b = [v - shorten * s for v, s in zip(b, step)]
            if size < mpf(10) ** (-mp.dps + 14):
                self.start[g] = b
                return b
        raise SystemExit("no mode")

    def value(self, u):
        laws, a, nu, beta = self.split(u)
        total = mpf(0)
        for g, y in enumerate(self.data):
            b = self.mode(g, laws, a, nu, beta)
            m = [self.score(w, v) for w, v in zip(laws, b)]
            D = [1 / self.slope(w, v) for w, v in zip(laws, b)]
            if self.information == "observed":
                info, prior = self.curvature(y, b, laws, a, nu, beta), [0, 0]
            else:
                info, r = self.info(b, beta), tanh(a) if a is not None else mpf(0)
                prior = [1 / (1 - r * r), -r / (1 - r * r)]
            if self.q == 1:
                P = prior[0] + D[0] ** 2 * info[0, 0]
                det, C = P, [[1 / sqrt(P)]]
            else:
                p11, p22 = [prior[0] + D[i] ** 2 * info[i, i] for i in range(2)]
                p12 = prior[1] + D[0] * D[1] * info[0, 1]
                det = p11 * p22 - p12 ** 2
                C = [[sqrt(p22 / det), 0], [-p12 / det / sqrt(p22 / det), 1 / sqrt(p22)]]
            terms = []
            for x, w in self.points:
                z = [m[i] + fsum(C[i][j] * x[j] for j in range(self.q)) for i in range(self.q)]
                at = [self.back(law, v) for law, v in zip(laws, z)]
                terms.append(w * exp(self.rows(y, at, beta) + self.log_scores(z, a, nu) + fsum(v * v for v in x) / 2))
            total += log(det) / 2 - log(fsum(terms)) - self.q * HALF_L2PI
        return total

    def integral(self):
        laws, a, nu, beta = self.split(self.u)
        out = mpf(0)
        for y in self.data:
            def f(t):  # the effect is scale * sinh(t): no quantile
                e, (scale, nu1) = mp.sinh(t), laws[0]
                density = t_logf(e, nu1) if nu1 is not None else -e * e / 2 - HALF_L2PI
                if scale * e > 20:
                    return mpf(0)  # below exp(-exp(18)) with counts, and with 0/1 rows: each group has a 0
                return exp(self.rows(y, [scale * e], beta) + density) * mp.cosh(t)
            out -= log(quad(f, [-30, -10, -5, -2, -1, 0, 1, 2, 5, 10, 30] if laws[0][1] else [-4, -2, -1, 0, 1, 2, 4]))
        return out


CASES = [  # the outer points are in hundredths
    ("poisson_gaussian_1", "poisson", "observed", ["gaussian1"], None, 1, [-35, 20, -40], COUNTS),
    ("poisson_gaussian_7", "poisson", "observed", ["gaussian1"], None, 7, [-35, 20, -40], COUNTS),
    ("cloglog_student_9", "cloglog", "observed", ["student_t1"], None, 9, [20, 130, -30, 45], BINARY),
    ("cloglog_student_9_expected", "cloglog", "expected", ["student_t1"], None, 9, [20, 130, -30, 45], BINARY),
    ("poisson_two_gaussian_coupling_5", "poisson", "observed", ["student_t1", "gaussian1"], "gaussian", 5, [-35, 160, -70, 50, 20, -40], COUNTS),
    ("poisson_two_separate_3", "poisson", "observed", ["gaussian1", "gaussian1"], None, 3, [-35, -70, 20, -40], COUNTS),
    ("scale_two_student_coupling_3_expected", "location_scale", "expected", ["gaussian1", "student_t1"], "student", 3, [-20, -60, 170, -30, 140, 25, 10], REAL),
    ("scale_two_gaussian_coupling_4", "location_scale", "observed", ["gaussian1", "gaussian1"], "gaussian", 4, [-90, -120, 35, 25, 10], REAL),
    # rows of negative information at the mode of some group, and maps from z to b that are not linear
    ("cauchit_student_9", "cauchit", "observed", ["student_t1"], None, 9, [-50, 130, -300, 45], SAME),
    ("scale_two_student_coupling_3", "location_scale", "observed", ["gaussian1", "student_t1"], "student", 3, [-150, -60, 170, -30, 140, 25, 10], AWAY),
]


def two_doubles(v):
    hi = float(v)
    return f"{hi.hex()},{float(v - mpf(hi)).hex()}"


def work(job):
    case, shift = CASES[job[0]], job[1]
    c = Case(*case)
    if shift == "integral":
        return job, c.integral()
    h = mpf(10) ** -12
    return job, c.value([a + h * k for a, k in zip(c.u, shift)])


if __name__ == "__main__":
    jobs = []
    for i, case in enumerate(CASES):
        A = len(case[6])
        unit = lambda *s: tuple(sum(v for j, v in s if j == k) for k in range(A))
        shifts = [unit()] + [unit((a, s)) for a in range(A) for s in (-1, 1)]
        shifts += [unit((a, s), (b, t)) for a in range(A) for b in range(a) for s in (-1, 1) for t in (-1, 1)]
        jobs += [(i, s) for s in shifts] + ([(i, "integral")] if len(case[3]) == 1 and case[1] != "cauchit" else [])
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        V = {}
        for n, (job, v) in enumerate(pool.imap_unordered(work, jobs)):
            V[job] = v
            if n % 20 == 0:
                print(n, "of", len(jobs), flush=True)
    rows, h = ["case,quantity,i,j,hi,lo"], mpf(10) ** -12
    for i, case in enumerate(CASES):
        A = len(case[6])
        at = lambda *s: V[(i, tuple(sum(v for j, v in s if j == k) for k in range(A)))]
        rows.append(f"{case[0]},value,0,0,{two_doubles(at())}")
        if (i, "integral") in V:
            rows.append(f"{case[0]},integral,0,0,{two_doubles(V[(i, 'integral')])}")
        for a in range(A):
            rows.append(f"{case[0]},gradient,{a},0,{two_doubles((at((a, 1)) - at((a, -1))) / (2 * h))}")
        for a in range(A):
            for b in range(a + 1):
                if a == b:
                    d = (at((a, 1)) - 2 * at() + at((a, -1))) / h ** 2
                else:
                    d = (at((a, 1), (b, 1)) - at((a, 1), (b, -1)) - at((a, -1), (b, 1)) + at((a, -1), (b, -1))) / (4 * h ** 2)
                rows.append(f"{case[0]},hessian,{a},{b},{two_doubles(d)}")
    path = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "engine_quadrature_criterion.csv"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    print(len(rows) - 1, "rows")
