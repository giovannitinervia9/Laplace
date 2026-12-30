"""Reference values for fitted_model::term_test_table(), computed directly with mpmath at 200 bits.

Cases:
  - wald: Gaussian linear regression by maximum likelihood on 1, x and group (levels b and c).
  - score_smooth: Gaussian response with a cubic B-spline smooth of x (dimension 7, second differences).
  - score_random: Gaussian response with x and random intercepts by id (12 levels).
  - no_variance, a_line: the two above for responses whose estimated penalty is without bound, or nearly.
  - gamma, negbin, student: a dispersion, or a scale and the degrees of freedom, estimated with random
    intercepts by id of standard deviation 0.4, and the correction of the statistic for that.
  - varying_sigma: the response of wald with random intercepts by group, of standard deviation 0.4, and log sigma
    linear in x.
  - poisson: Poisson counts with log link, linear x and Gaussian random intercepts by id with sigma = 0.4 held.

Usage (from the repository root):  python -I tools/reference/model_term_tests.py

Writes tests/data/reference/model_term_tests.csv (LF line endings, hexadecimal doubles):
    data,n,x...,group (from 1)...,id (from 1)...,y...,count...,
        response of no_variance...,response of a_line...,response of gamma...,response of negbin...,response of student...
    <case>,<term>,statistic,degrees,p
"""

import math
import random
from pathlib import Path

import mpmath as mp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "model_term_tests.csv"
mp.mp.prec = 200
N, K = 60, 7


def basis(x):
    h = mp.mpf(1) / (K - 3)
    b = [mp.mpf(1) if (j - 3) * h <= x < (j - 2) * h else mp.mpf(0) for j in range(K + 3)]
    for d in range(1, 4):
        b = [(x - (j - 3) * h) / (d * h) * b[j] + ((j - 2 + d) * h - x) / (d * h) * b[j + 1] for j in range(K + 3 - d)]
    return b


def poisson_draw(rng, mean):
    u = rng.random()
    p = math.exp(-mean)
    s = p
    k = 0
    while u > s:
        k += 1
        p *= mean / k
        s += p
    return k


def solve(A, B):
    return mp.inverse(A) * B


def cols_matrix(columns):
    return mp.matrix(columns).T


def rss(X, y):
    beta = solve(X.T * X, X.T * y)
    r = y - X * beta
    return (r.T * r)[0]


def project_off(X):
    return mp.eye(X.rows) - X * solve(X.T * X, X.T)


def symmetrize(M):
    return (M + M.T) / 2


def wald_cases(x, group, y):
    one = [mp.mpf(1)] * N
    gb = [mp.mpf(1 if g == 1 else 0) for g in group]
    gc = [mp.mpf(1 if g == 2 else 0) for g in group]
    X_full = cols_matrix([one, x, gb, gc])
    rss_full = rss(X_full, y)
    out = []
    for name, cols, q in (
            ("intercept", [x, gb, gc], 1),
            ("x", [one, gb, gc], 1),
            ("group", [one, x], 2)):
        w_stat = N * (rss(cols_matrix(cols), y) - rss_full) / rss_full
        p = mp.gammainc(mp.mpf(q) / 2, w_stat / 2, mp.inf, regularized=True)
        out.append(("wald", name, w_stat, mp.mpf(q), p))
    return out


def score_case(name, term, y, X0, Z, F=None):
    P0 = project_off(X0)
    P = P0
    if F is not None:
        pf = P0 * F
        f = pf / mp.norm(pf)
        P = P0 - f * f.T
        s = (f.T * y)[0] ** 2
        k = 1
    else:
        s = mp.mpf(0)
        k = 0

    PZ = P * Z
    G = symmetrize(PZ.T * PZ)
    vals, vecs = mp.eigsy(G)
    top = max(vals)
    d, z = [], []
    for i in range(len(vals)):
        if vals[i] > mp.mpf("1e-20") * top:
            di = vals[i]
            ui = PZ * vecs[:, i] / mp.sqrt(di)
            d.append(di)
            z.append((ui.T * y)[0])

    aim = mp.mpf(2)
    low, high = mp.mpf(-200), mp.mpf(200)
    for _ in range(250):
        mid = (low + high) / 2
        c = mp.exp(mid)
        if mp.fsum(di / (di + c) for di in d) > aim:
            low = mid
        else:
            high = mid
    c = mp.exp((low + high) / 2)
    h = [di / (di + c) for di in d]

    py = P0 * y
    total = (py.T * py)[0]
    m = N - X0.cols
    ratio = (s + mp.fsum(hi * zi * zi for hi, zi in zip(h, z))) / total
    stat = m * ratio
    degrees = mp.mpf(k + 2)

    terms = []
    if k > 0:
        terms.append((1 - ratio, mp.mpf(k)))
    for hi in h:
        terms.append((hi - ratio, mp.mpf(1)))
    rem = m - k - len(d)
    if rem > 0:
        terms.append((-ratio, mp.mpf(rem)))

    with mp.workprec(100):
        def integrand(t):
            if t == 0:
                return mp.fsum(nu * a for a, nu in terms)
            log_cf = mp.fsum(-nu / 2 * mp.log(1 - 2j * t * a) for a, nu in terms)
            return mp.im(mp.exp(log_cf)) / t

        p = mp.mpf("0.5") + mp.quad(integrand, [0, 1, 4, 16, 64, 256, 1024, mp.inf]) / mp.pi

    return (name, term, stat, degrees, p)


def poisson_case(x, id_col, count):
    levels = 12
    dim = 2 + levels
    s2 = mp.mpf("0.16")
    theta = mp.zeros(dim, 1)
    theta[0] = mp.log(mp.fsum(count) / N)

    def grad_hess(th):
        g = mp.zeros(dim, 1)
        H = mp.zeros(dim, dim)
        b0, b1 = th[0], th[1]
        for i in range(N):
            k = 2 + id_col[i]
            eta = b0 + b1 * x[i] + th[k]
            mu = mp.exp(eta)
            r = count[i] - mu
            g[0] += r
            g[1] += r * x[i]
            g[k] += r
            H[0, 0] += mu
            H[0, 1] += mu * x[i]
            H[1, 0] += mu * x[i]
            H[1, 1] += mu * x[i] ** 2
            H[0, k] += mu
            H[k, 0] += mu
            H[1, k] += mu * x[i]
            H[k, 1] += mu * x[i]
            H[k, k] += mu
        for j in range(levels):
            k = 2 + j
            g[k] -= th[k] / s2
            H[k, k] += 1 / s2
        return g, H

    for _ in range(100):
        g, H = grad_hess(theta)
        step = solve(H, g)
        theta = theta + step
        if max(abs(step[j]) for j in range(dim)) < mp.mpf("1e-40"):
            break
    else:
        raise SystemExit("poisson Newton did not converge")

    _, H = grad_hess(theta)
    C = solve(H, mp.eye(dim))
    C_b = mp.matrix([[C[2 + i, 2 + j] for j in range(levels)] for i in range(levels)])
    S = mp.eye(levels) / s2
    C_b_inv = symmetrize(solve(C_b, mp.eye(levels)))
    A = symmetrize(C_b_inv - S)
    e_vec = mp.matrix([theta[2 + j] for j in range(levels)])
    u = C_b_inv * e_vec

    return known_scale("poisson", A, S, u)


def varying_sigma_case(x, group, y):
    """y Gaussian with mean b0 + b1 x + e_group, the standard deviation of e held at 0.4, and log sigma = g0 + g1 x at the
    maximum of the likelihood that integrates b0, b1 and e; sigma is then held there."""
    M = mp.matrix([[1, x[i]] + [mp.mpf(group[i] == k) for k in range(3)] for i in range(N)])
    S = mp.zeros(5, 5)
    for k in range(3):
        S[2 + k, 2 + k] = 1 / mp.mpf("0.16")

    def projection(g, M, S):
        w = [mp.exp(-2 * (g[0] + g[1] * x[i])) for i in range(N)]
        WM = mp.matrix([[w[i] * M[i, j] for j in range(M.cols)] for i in range(N)])
        P = -(WM * mp.inverse(M.T * WM + S) * WM.T)
        for i in range(N):
            P[i, i] += w[i]
        return P, w

    def slope(g0, g1):
        P, w = projection((g0, g1), M, S)
        Py = P * y
        d = [(P[i, i] - Py[i] ** 2) / w[i] for i in range(N)]
        return [mp.fsum(d), mp.fsum(d[i] * x[i] for i in range(N))]

    g = mp.findroot(slope, (mp.mpf("-0.4"), mp.mpf(0)), tol=mp.mpf("1e-60"))
    P, _ = projection(g, M[:, :2], mp.zeros(2, 2))
    Z = M[:, 2:]
    return known_scale("varying_sigma", symmetrize(Z.T * P * Z), S[2:, 2:], Z.T * (P * y), term="group")


def dispersion_case(name, y, x, id_col, log_density, start, slopes):
    """The mean exp(b0 + b1 x + e_id), or b0 + b1 x + e_id for Student's t, with the standard deviation of e held at 0.4, at the
    maximum of the log-likelihood less the penalty in all the coefficients and in the logs of the other parameters."""
    k = len(start)
    M = mp.matrix([[1, x[i]] + [mp.mpf(id_col[i] == a) for a in range(12)] for i in range(N)])
    centre = mp.fsum(y) / N
    theta = mp.matrix([centre if name == "student" else mp.log(centre)] + [0] * 13 + [mp.log(v) for v in start])

    def derivatives(th):
        g, H = mp.zeros(14 + k, 1), mp.zeros(14 + k, 14 + k)
        for i in range(N):
            eta = mp.fsum(M[i, a] * th[a] for a in range(14))
            at = [eta] + [th[14 + a] for a in range(k)]
            f = lambda *v: log_density(y[i], v[0], [mp.exp(a) for a in v[1:]])
            order = lambda *which: tuple(sum(w == a for w in which) for a in range(1 + k))
            row = [(a, 0, M[i, a]) for a in range(14) if M[i, a] != 0] + [(14 + a, 1 + a, mp.mpf(1)) for a in range(k)]
            d1 = [mp.diff(f, tuple(at), order(a)) for a in range(1 + k)]
            d2 = [[mp.diff(f, tuple(at), order(a, b)) for b in range(1 + k)] for a in range(1 + k)]
            for a, pa, va in row:
                g[a] += va * d1[pa]
                for b, pb, vb in row:
                    H[a, b] -= va * vb * d2[pa][pb]
        information = H.copy()
        for a in range(2, 14):
            g[a] -= th[a] / mp.mpf("0.16")
            H[a, a] += 1 / mp.mpf("0.16")
        return g, H, information

    for _ in range(100):
        g, H, information = derivatives(theta)
        step = solve(H, g)
        largest = max(abs(a) for a in step)
        theta += step / max(1, 2 * largest)
        if largest < mp.mpf("1e-25"):
            break
    else:
        raise SystemExit(name + ": Newton did not converge")
    X, Z, Q = (0, 2), (2, 14), (14, 14 + k)
    block = lambda a, b: information[a[0]:a[1], b[0]:b[1]]
    A = symmetrize(block(Z, Z) - block(Z, X) * solve(block(X, X), block(X, Z)))
    S = mp.eye(12) / mp.mpf("0.16")
    b = theta[2:14]
    u = (A + S) * b
    psi = [mp.exp(a) for a in theta[14:14 + k]] if k > 1 else [mp.exp(theta[14])]
    eta = M * theta[0:14]
    g = mp.matrix([v * q for v, q in zip(slopes([mp.exp(a) for a in eta], psi), psi)])
    D = 2 / (g.T * solve(block(Q, Q), g))[0]
    print(name, "other parameters", [mp.nstr(v, 8) for v in psi], "D", mp.nstr(D, 8))
    return known_scale(name, A, S, u, D, (u.T * b)[0])


def gamma_log_density(y, eta, psi):
    s = 1 / psi[0]
    return s * mp.log(s) - s * eta - mp.loggamma(s) + (s - 1) * mp.log(y) - s * y * mp.exp(-eta)


def negbin_log_density(y, eta, psi):
    t, mu = psi[0], mp.exp(eta)
    return mp.loggamma(y + t) - mp.loggamma(t) - mp.loggamma(y + 1) + t * mp.log(t / (t + mu)) + y * mp.log(mu / (t + mu))


def student_log_density(y, eta, psi):
    s, n = psi
    constant = mp.loggamma((n + 1) / 2) - mp.loggamma(n / 2) - mp.log(n * mp.pi) / 2 - mp.log(s)
    return constant - (n + 1) / 2 * mp.log(1 + ((y - eta) / s) ** 2 / n)


def negbin_slopes(mu, psi):
    """the mean over the rows of the derivative of log W in theta, weighted by the information on eta, mu^2 W"""
    W = lambda m, t: 1 / (m + m * m / t)
    w = [m * m * W(m, psi[0]) for m in mu]
    return [mp.fsum(a * mp.diff(lambda t: mp.log(W(m, t)), psi[0]) for a, m in zip(w, mu)) / mp.fsum(w)]


def student_slopes(_, psi):
    """2 E[s ds] / E[s^2] - d log E[s^2], s the score of the location, by quadrature"""
    score = lambda r, s, n: (n + 1) * r / (n * s * s + r * r)
    density = lambda r, s, n: mp.exp(student_log_density(r, 0, (s, n)))
    line = [-mp.inf, -5, 0, 5, mp.inf]
    square = lambda s, n: mp.quad(lambda r: density(r, s, n) * score(r, s, n) ** 2, line)
    out = []
    with mp.workprec(110):
        for which in ((1, 0), (0, 1)):
            slope = lambda r: mp.diff(lambda s, n: score(r, s, n), tuple(psi), which)
            d = mp.quad(lambda r: density(r, *psi) * score(r, *psi) * slope(r), line)
            out.append((2 * d - mp.diff(square, tuple(psi), which)) / square(*psi))
    return out


def known_scale(name, A, S, u, D=None, whole=0, term="id"):
    """With D, the statistic over 1 + whole / D, and D less the number of weights as the degrees of the rest."""
    levels = A.rows
    aim = min(mp.mpf(2), mp.mpf(sum(v > mp.mpf('1e-20') for v in mp.eigsy(A, eigvals_only=True))) / 2)
    low, high = mp.mpf(-200), mp.mpf(200)
    for _ in range(250):
        mid = (low + high) / 2
        c = mp.exp(mid)
        M = solve(A + c * S, A)
        if mp.fsum(M[i, i] for i in range(levels)) > aim:
            low = mid
        else:
            high = mid
    c = mp.exp((low + high) / 2)

    AcS_inv = symmetrize(solve(A + c * S, mp.eye(levels)))
    T = (u.T * AcS_inv * u)[0]

    a_vals, a_vecs = mp.eigsy(A)
    A_half = mp.zeros(levels, levels)
    for i in range(levels):
        if a_vals[i] > 0:
            rt = mp.sqrt(a_vals[i])
            v = a_vecs[:, i]
            A_half += rt * (v * v.T)
    W_mat = symmetrize(A_half * AcS_inv * A_half)
    g_vals, _ = mp.eigsy(W_mat)
    weights = [v for v in g_vals if v > mp.mpf("1e-20")]

    ratio = T / (D + whole) if D else 0
    terms = [(w - ratio, 1) for w in weights] + ([(-ratio, D - len(weights))] if D else [])
    shift = 0 if D else T
    with mp.workprec(100):
        def integrand(t):
            if t == 0:
                return mp.fsum(a * nu for a, nu in terms) - shift
            log_cf = -1j * t * shift + mp.fsum(-mp.mpf(nu) / 2 * mp.log(1 - 2j * t * a) for a, nu in terms)
            return mp.im(mp.exp(log_cf)) / t

        step = 2 * mp.pi / T
        pts = [mp.mpf(0)]
        while pts[-1] + step < 400:
            pts.append(pts[-1] + step)
        pts.append(mp.mpf(400))
        pts.append(mp.inf)
        p = mp.mpf("0.5") + mp.quad(integrand, pts) / mp.pi
    if len(weights) == 2 and not D:  # the integral above falls slowly: over the angle of the two Gaussian numbers instead
        turn = lambda v: mp.exp(-T / (2 * (weights[0] * mp.cos(v) ** 2 + weights[1] * mp.sin(v) ** 2)))
        p = mp.quad(turn, [0, mp.pi / 4, mp.pi / 2]) * 2 / mp.pi
    T = ratio * D if D else T

    return (name, term, T, aim, p)


def main():
    rng = random.Random(57)
    x_raw = [float(rng.random()) for _ in range(N)]
    x_raw[0], x_raw[1] = 0.0, 1.0
    _w_raw = [float(rng.random()) for _ in range(N)]
    group = [i % 3 for i in range(N)]
    id_col = [i % 12 for i in range(N)]
    e_id = [float(rng.gauss(0, 1)) for _ in range(12)]
    z_err = [float(rng.gauss(0, 1)) for _ in range(N)]
    y_raw = [float(0.5 + 0.4 * x_raw[i] + 0.3 * (group[i] == 1) + 0.35 * e_id[id_col[i]] + 0.8 * z_err[i])
             for i in range(N)]
    # the errors without most of what the levels of id have in common, and those without most of a curve in x
    level = [sum(z_err[i] for i in range(N) if id_col[i] == k) / 5 for k in range(12)]
    level_raw = [float(0.5 + 0.4 * x_raw[i] + 0.8 * (z_err[i] - 0.8 * level[id_col[i]])) for i in range(N)]
    z_col = mp.matrix(z_err)
    bases = mp.matrix([basis(mp.mpf(a)) for a in x_raw]), mp.matrix([[1, a] for a in x_raw])
    fits = [M * solve(M.T * M, M.T * z_col) for M in bases]
    line_raw = [float(0.5 + 0.4 * x_raw[i] + 0.8 * (z_err[i] - 0.9 * float(fits[0][i] - fits[1][i]))) for i in range(N)]
    count_raw = [poisson_draw(rng, math.exp(0.3 + 0.4 * x_raw[i] + 0.3 * e_id[id_col[i]])) for i in range(N)]

    mean = [math.exp(0.6 + 0.4 * x_raw[i] + 0.2 * e_id[id_col[i]]) for i in range(N)]
    amount_raw = [rng.gammavariate(2.0, m / 2.0) for m in mean]
    visits_raw = [poisson_draw(rng, rng.gammavariate(1.5, 2.0 * m / 1.5)) for m in mean]
    heavy_raw = [mean[i] + 0.5 * rng.gauss(0, 1) / math.sqrt(rng.gammavariate(1.0, 2.0) / 2.0) for i in range(N)]

    hex_row = lambda v: [float(a).hex() for a in v]
    lines = [
        ["data", str(N)]
        + hex_row(x_raw)
        + [str(g + 1) for g in group]
        + [str(k + 1) for k in id_col]
        + hex_row(y_raw)
        + [str(c) for c in count_raw]
        + hex_row(level_raw)
        + hex_row(line_raw)
        + hex_row(amount_raw)
        + [str(c) for c in visits_raw]
        + hex_row(heavy_raw)
    ]

    x = [mp.mpf(a) for a in x_raw]
    y = mp.matrix([mp.mpf(a) for a in y_raw])
    count = [mp.mpf(c) for c in count_raw]
    one = [mp.mpf(1)] * N

    results = []
    results.extend(wald_cases(x, group, y))

    B = mp.matrix([basis(v) for v in x])
    D = mp.zeros(K - 2, K)
    for r in range(K - 2):
        D[r, r] = mp.mpf(1)
        D[r, r + 1] = mp.mpf(-2)
        D[r, r + 2] = mp.mpf(1)
    Z_smooth = B * solve(D * D.T, D).T
    results.append(score_case("score_smooth", "x", y, cols_matrix([one]), Z_smooth, cols_matrix([x])))

    Z_random = mp.zeros(N, 12)
    for i in range(N):
        Z_random[i, id_col[i]] = mp.mpf(1)
    results.append(score_case("score_random", "id", y, cols_matrix([one, x]), Z_random))

    results.append(score_case("no_variance", "id", mp.matrix(level_raw), cols_matrix([one, x]), Z_random))
    results.append(score_case("a_line", "x", mp.matrix(line_raw), cols_matrix([one]), Z_smooth, cols_matrix([x])))

    results.append(poisson_case(x, id_col, count))
    results.append(varying_sigma_case(x, group, y))
    results.append(dispersion_case("gamma", [mp.mpf(a) for a in amount_raw], x, id_col, gamma_log_density, [0.5],
                                   lambda mu, psi: [-1 / psi[0]]))
    results.append(dispersion_case("negbin", [mp.mpf(a) for a in visits_raw], x, id_col, negbin_log_density, [2],
                                   negbin_slopes))
    results.append(dispersion_case("student", [mp.mpf(a) for a in heavy_raw], x, id_col, student_log_density, [0.28, 1.5],
                                   student_slopes))

    for case_name, term, stat, degrees, p in results:
        print(case_name, term, mp.nstr(stat, 12), mp.nstr(degrees, 6), mp.nstr(p, 12), flush=True)
        lines.append([case_name, term, float(stat).hex(), float(degrees).hex(), float(p).hex()])

    OUT.write_text("\n".join(",".join(l) for l in lines) + "\n", encoding="ascii", newline="\n")


if __name__ == "__main__":
    main()
