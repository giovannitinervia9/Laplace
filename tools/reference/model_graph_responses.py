"""Reference log-likelihoods of vector laws and copulas whose correlation, or its inverse, has the zeros of a graph.

Usage (from the repository root):  python -I tools/reference/model_graph_responses.py

Four coordinates on the cycle 1-2, 2-3, 3-4, 1-4, whose pairs 1-3 and 2-4 are zero: this graph has no closed form for
the maximum of the likelihood, and none is needed, since the parameters are given. mpmath at 60 digits, from the
definitions:

  - the graph: T is unit lower triangular with the free coordinate of the pair (i, j) in place T_ij, and
    T_ij = -sum_{l < j} T_il T_jl where i, j is not a pair; C = L L' with L the rows of T scaled to norm one;
  - over the inverse: the correlation R is C^-1 scaled to ones on its diagonal, so R^-1 has the zeros of C;
  - mvgaussian2 and mvstudent2 with scales: location mu and scale matrix diag(sd) R diag(sd);
  - the copulas: scores z_k with Phi(z_k) = F_k(y_k), or T_nu(z_k) = F_k(y_k), and the density
    f_d(z; R) prod f_k(y_k) / f(z_k), where f_d is the Gaussian or Student t density with matrix R.

Margins of the copulas: gaussian1 (mean, standard deviation) and gamma1 (mean mu, variance phi mu^2), alternating.

Writes tests/data/reference/model_graph_responses.csv (LF, hexadecimal doubles):
    data,<4 columns of 6 responses, by rows>
    theta,<4 free coordinates, of the pairs (2,1), (3,2), (4,1), (4,3)>
    sd,<4 scales>  margin,<4 times two parameters>  nu,<degrees of freedom>
    <case>,<log-likelihood of the 6 rows>,<the 6 correlations (2,1), (3,1), (3,2), (4,1), (4,2), (4,3)>
"""

from pathlib import Path

import mpmath as mp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "model_graph_responses.csv"
mp.mp.dps = 60

# all the numbers are doubles, and mpf takes them exactly
Y = [
    [0.3, 1.7, -0.4, 0.9],
    [1.9, 2.6, 0.8, 2.2],
    [-1.1, 0.4, -1.6, 0.35],
    [0.6, 0.9, 1.4, 1.5],
    [2.4, 4.1, 0.1, 0.7],
    [-0.2, 1.2, -0.9, 3.3],
]
THETA = {(1, 0): -0.6, (2, 1): -0.45, (3, 0): 0.35, (3, 2): -0.7}
SD = [1.2, 1.1, 0.9, 1.3]
MU = [0.5, 1.5, 0.0, 1.25]
SECOND = [1.25, 0.5, 0.875, 0.4]  # standard deviation of gaussian1, dispersion of gamma1
NU = 4.5
D = 4


def graph():
    t = mp.eye(D)
    for i in range(D):
        for j in range(i):
            t[i, j] = mp.mpf(THETA[i, j]) if (i, j) in THETA else -mp.fsum(t[i, l] * t[j, l] for l in range(j))
    for i in range(D):
        r = mp.sqrt(mp.fsum(t[i, l] ** 2 for l in range(i + 1)))
        for l in range(i + 1):
            t[i, l] /= r
    return t * t.T


def scaled_to_ones(m):
    return mp.matrix([[m[i, j] / mp.sqrt(m[i, i] * m[j, j]) for j in range(D)] for i in range(D)])


def log_density(z, s, nu):
    q = (z.T * mp.inverse(s) * z)[0]
    half = mp.log(mp.det(s)) / 2
    if nu is None:
        return -D * mp.log(2 * mp.pi) / 2 - half - q / 2
    return (mp.loggamma((nu + D) / 2) - mp.loggamma(nu / 2) - D * mp.log(nu * mp.pi) / 2 - half
            - (nu + D) / 2 * mp.log1p(q / nu))


def log_one(z, nu):
    if nu is None:
        return -mp.log(2 * mp.pi) / 2 - z * z / 2
    return (mp.loggamma((nu + 1) / 2) - mp.loggamma(nu / 2) - mp.log(nu * mp.pi) / 2
            - (nu + 1) / 2 * mp.log1p(z * z / nu))


def probability(z, nu):
    if nu is None:
        return mp.erfc(-z / mp.sqrt(2)) / 2
    tail = mp.betainc(nu / 2, mp.mpf(1) / 2, 0, nu / (nu + z * z), regularized=True) / 2
    return 1 - tail if z > 0 else tail


def score(p, nu):
    z = mp.findroot(lambda x: probability(x, nu) - p, (-40, 40), solver="anderson", tol=mp.mpf(10) ** -100, maxsteps=500)
    assert abs(probability(z, nu) - p) < mp.mpf(10) ** -45
    return z


def margin(k, y):
    """the log-density and the distribution function of margin k"""
    a, b, y = mp.mpf(MU[k]), mp.mpf(SECOND[k]), mp.mpf(y)
    if k % 2 == 0:
        z = (y - a) / b
        return log_one(z, None) - mp.log(b), probability(z, None)
    shape, scale = 1 / b, a * b
    return ((shape - 1) * mp.log(y) - y / scale - shape * mp.log(scale) - mp.loggamma(shape),
            mp.gammainc(shape, 0, y / scale, regularized=True))


def vector_law(r, nu):
    s = mp.matrix(D, D)
    for i in range(D):
        for j in range(D):
            s[i, j] = mp.mpf(SD[i]) * mp.mpf(SD[j]) * r[i, j]
    return mp.fsum(log_density(mp.matrix([mp.mpf(row[k]) - mp.mpf(MU[k]) for k in range(D)]), s, nu) for row in Y)


def copula(r, nu):
    total = mp.mpf(0)
    for row in Y:
        z = []
        for k in range(D):
            f, p = margin(k, row[k])
            z.append(score(p, nu))
            total += f - log_one(z[-1], nu)
        total += log_density(mp.matrix(z), r, nu)
    return total


def main():
    c = graph()
    inverse = scaled_to_ones(mp.inverse(c))
    zero = mp.mpf(10) ** -50
    back = mp.inverse(inverse)
    assert abs(c[2, 0]) < zero and abs(c[3, 1]) < zero and abs(back[2, 0]) < zero and abs(back[3, 1]) < zero
    nu = mp.mpf(NU)
    cases = [
        ("mvgaussian2_inverse", vector_law(inverse, None), inverse),
        ("mvstudent2_inverse", vector_law(inverse, nu), inverse),
        ("gaussian_copula_graph", copula(c, None), c),
        ("gaussian_copula_inverse", copula(inverse, None), inverse),
        ("student_copula_graph", copula(c, nu), c),
        ("student_copula_inverse", copula(inverse, nu), inverse),
    ]
    hexes = lambda values: ",".join(float(v).hex() for v in values)
    lines = ["data," + hexes(v for row in Y for v in row), "theta," + hexes(THETA[p] for p in sorted(THETA)),
             "sd," + hexes(SD), "margin," + hexes(v for pair in zip(MU, SECOND) for v in pair), "nu," + hexes([NU])]
    for name, value, r in cases:
        lines.append(f"{name}," + hexes([value] + [r[i, j] for i in range(D) for j in range(i)]))
        print(name, mp.nstr(value, 17))
    OUT.write_text("\n".join(lines) + "\n", newline="\n")


if __name__ == "__main__":
    main()
