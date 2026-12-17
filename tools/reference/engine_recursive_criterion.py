"""Reference Laplace marginal criterion V(u), V'(u), V''(u), and inner mode xhat for a recursive Student-t GAS model.

Three independent series s in {0, 1, 2}, each with 20 time points t = 0..19, Student-t
observations with nu = 5 degrees of freedom, location predictor eta_0 = b0 + b1 * z + r_s + f_t,
log-scale predictor eta_1 = g0 + g1 * w, sigma = exp(eta_1), score
s_t = (nu + 1) * (y - eta_0) / (nu * sigma^2 + (y - eta_0)^2), and state recursion
f_{t+1} = kappa * u_t + xi * f_t from f_0 = 0, with u_t = s_t (d = 0) or u_t = K^{-1} s_t with
K = (nu + 1) / ((nu + 3) * sigma^2) (d = 1). Coordinates x = (b0, b1, g0, g1, kappa, xi, r_0, r_1, r_2)
on the identity chart (N = 9).

Inner objective F(x; u) = -sum l_t + sum_s (r_s^2 / (2 * tau^2) + log(tau) + log(2 * pi) / 2)
with tau = exp(u). Marginal criterion V(u) = F(xhat; u) + (1/2) * log det H - (9/2) * log(2 * pi),
where H is the 9 x 9 Hessian of F in x at the inner minimum xhat. The inner optimum is the lowest F
over the starts in X_STARTS_STR, the second of which lies in the basin of a lower minimum at d = 1.

Evaluated at u0 = log(0.4) for d in {0, 1} at 40 and 60 decimal digits (inner solve at working
precision at least dps + 20); exits with status 1 if no start converges, if H at xhat is not
positive definite, or if V, V', or V'' differ by more than 1e-20 * max(1, |value|) between the two
precisions.

Writes tests/data/reference/engine_recursive_criterion.csv (header d,kind,i,hi,lo) and
tests/data/reference/engine_recursive_criterion_data.csv (header series,t,y,z,w).
Run with python -I from the repository root.
"""

import sys
import time
import mpmath as mp

N_SERIES = 3
T_POINTS = 20
X_STARTS_STR = (
    ("0.3", "-0.4", "-0.2", "0.25", "0.1", "0.5", "0.0", "0.0", "0.0"),
    ("0.4", "-0.17", "-1.5", "0.1", "0.9", "-0.5", "-0.4", "0.1", "0.3"),
)
N_COORD = 9
SCORE_POWERS = (0, 1)


def generate_data():
    data = []
    with mp.workdps(60):
        for s in range(N_SERIES):
            series = []
            for t in range(T_POINTS):
                z = mp.sin(mp.mpf("1.3") * t + s)
                w = mp.cos(mp.mpf("0.7") * t + 2 * s)
                y = (
                    mp.mpf("0.3")
                    - mp.mpf("0.4") * z
                    + mp.mpf("0.5") * mp.sin(mp.mpf("2.1") * t + mp.mpf("0.5") * s)
                    + mp.mpf("0.3") * mp.sin(mp.mpf("0.37") * t * t + s)
                    + mp.mpf("0.2") * (s - 1)
                )
                series.append((float(y), float(z), float(w)))
            data.append(series)
    return data


def objective(x, u, d, data):
    nu = mp.mpf(5)
    const_t = mp.loggamma((nu + 1) / 2) - mp.loggamma(nu / 2) - mp.log(nu * mp.pi) / 2
    b0, b1, g0, g1, kappa, xi, r0, r1, r2 = x
    r_list = (r0, r1, r2)
    total_ll = mp.mpf(0)
    for s in range(N_SERIES):
        r_s = r_list[s]
        f = mp.mpf(0)
        for t in range(T_POINTS):
            y_f, z_f, w_f = data[s][t]
            y = mp.mpf(y_f)
            z = mp.mpf(z_f)
            w = mp.mpf(w_f)
            eta_mu = b0 + b1 * z + r_s + f
            eta_sigma = g0 + g1 * w
            sigma = mp.exp(eta_sigma)
            sigma2 = sigma * sigma
            res = y - eta_mu
            ell_t = const_t - eta_sigma - (nu + 1) / 2 * mp.log(1 + (res * res) / (nu * sigma2))
            total_ll += ell_t
            s_t = (nu + 1) * res / (nu * sigma2 + res * res)
            if d == 0:
                u_t = s_t
            else:
                k_info = (nu + 1) / ((nu + 3) * sigma2)
                u_t = s_t / k_info
            f = kappa * u_t + xi * f
    tau = mp.exp(u)
    pen = (r0 * r0 + r1 * r1 + r2 * r2) / (2 * tau * tau) + N_SERIES * (u + mp.log(2 * mp.pi) / 2)
    return -total_ll + pen


def grad_objective(x, u, d, data):
    g = []
    for i in range(len(x)):
        def f1(a, idx=i):
            xx = list(x)
            xx[idx] = a
            return objective(xx, u, d, data)

        g.append(mp.diff(f1, x[i]))
    return g


def hess_objective(x, u, d, data):
    n = len(x)
    H = [[mp.mpf(0)] * n for _ in range(n)]
    for i in range(n):
        def f1(a, idx=i):
            xx = list(x)
            xx[idx] = a
            return objective(xx, u, d, data)

        H[i][i] = mp.diff(f1, x[i], 2)
    for i in range(n):
        for j in range(i + 1, n):
            def f2(a, b, idx1=i, idx2=j):
                xx = list(x)
                xx[idx1] = a
                xx[idx2] = b
                return objective(xx, u, d, data)

            val = mp.diff(f2, (x[i], x[j]), (1, 1))
            H[i][j] = val
            H[j][i] = val
    return H


def cholesky_factor(H):
    n = len(H)
    L = [[mp.mpf(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = H[i][j]
            for k in range(j):
                s -= L[i][k] * L[j][k]
            if i == j:
                if s <= 0:
                    return None
                L[i][j] = mp.sqrt(s)
            else:
                L[i][j] = s / L[j][j]
    return L


def cholesky_solve(L, b):
    n = len(L)
    y = [mp.mpf(0)] * n
    for i in range(n):
        s = b[i]
        for k in range(i):
            s -= L[i][k] * y[k]
        y[i] = s / L[i][i]
    x = [mp.mpf(0)] * n
    for i in range(n - 1, -1, -1):
        s = y[i]
        for k in range(i + 1, n):
            s -= L[k][i] * x[k]
        x[i] = s / L[i][i]
    return x


def solve_inner(u, d, data, x_init, L_init, inner_dps):
    with mp.workdps(inner_dps):
        u_w = mp.mpf(u)
        tol = mp.mpf(10) ** (-inner_dps + 10)
        chord_threshold = mp.mpf("1e-10")
        n = len(x_init)
        x = [mp.mpf(v) for v in x_init]
        L = L_init
        g = grad_objective(x, u_w, d, data)
        gmax = max(abs(v) for v in g)
        converged = gmax < tol

        for _ in range(60):
            if gmax < tol:
                converged = True
                break
            if L is not None and gmax < chord_threshold:
                dx = cholesky_solve(L, [-v for v in g])
                x_try = [x[i] + dx[i] for i in range(n)]
                g_try = grad_objective(x_try, u_w, d, data)
                gmax_try = max(abs(v) for v in g_try)
                if gmax_try < gmax * mp.mpf("0.5"):
                    x, g, gmax = x_try, g_try, gmax_try
                    continue

            H = hess_objective(x, u_w, d, data)
            L_step = cholesky_factor(H)
            if L_step is not None:
                L = L_step
            else:
                L = None
                lam = mp.mpf("1e-6")
                for _ in range(40):
                    Hd = [[H[i][j] + (lam if i == j else mp.mpf(0)) for j in range(n)] for i in range(n)]
                    L_step = cholesky_factor(Hd)
                    if L_step is not None:
                        break
                    lam *= 4
                if L_step is None:
                    raise RuntimeError("d=%d inner solve failed: could not damp indefinite Hessian" % (d,))

            dx = cholesky_solve(L_step, [-v for v in g])
            if gmax >= mp.mpf("1e-6"):
                f0 = objective(x, u_w, d, data)
                alpha = mp.mpf(1)
                accepted = False
                for _ in range(30):
                    x_try = [x[i] + alpha * dx[i] for i in range(n)]
                    if objective(x_try, u_w, d, data) < f0:
                        x = x_try
                        accepted = True
                        break
                    alpha *= mp.mpf("0.5")
                if not accepted:
                    raise RuntimeError("d=%d inner solve failed: line search could not decrease F" % (d,))
            else:
                x = [x[i] + dx[i] for i in range(n)]

            g = grad_objective(x, u_w, d, data)
            gmax = max(abs(v) for v in g)

        if not converged and gmax >= tol:
            raise RuntimeError("d=%d inner solve did not converge (max |grad| = %s, tol = %s)" % (d, gmax, tol))

        H = hess_objective(x, u_w, d, data)
        L_final = cholesky_factor(H)
        if L_final is None:
            raise RuntimeError("d=%d Hessian at inner minimum is not positive definite" % (d,))

        f_val = objective(x, u_w, d, data)
        half_log_det = sum(mp.log(L_final[i][i]) for i in range(n))
        v_val = f_val + half_log_det - mp.mpf(n) / 2 * mp.log(2 * mp.pi)
        return v_val, x, L_final


def compute_for_d(d, data, dps):
    with mp.workdps(dps):
        u0 = mp.log(mp.mpf("0.4"))
        best = None
        for k, start_str in enumerate(X_STARTS_STR):
            x_start = [mp.mpf(float(s)) for s in start_str]
            try:
                v, xhat, L = solve_inner(u0, d, data, x_start, None, dps + 20)
            except RuntimeError as exc:
                print("d=%d start %d failed: %s" % (d, k, exc), file=sys.stderr)
                continue
            f = objective(xhat, u0, d, data)
            print("d=%d start %d: F %s V %s" % (d, k, mp.nstr(f, 20), mp.nstr(v, 20)), file=sys.stderr)
            if best is None or f < best[0]:
                best = (f, v, xhat, L)
        if best is None:
            raise RuntimeError("d=%d no start converged" % d)
        _, v0, xhat0, L0 = best

        def v_of_u(u):
            inner_dps = max(mp.mp.dps, dps + 20)
            v, _, _ = solve_inner(u, d, data, xhat0, L0, inner_dps)
            return v

        dv = mp.diff(v_of_u, u0, 1)
        d2v = mp.diff(v_of_u, u0, 2)
        return v0, dv, d2v, xhat0


def split(x):
    hi = float(x)
    lo = float(x - mp.mpf(hi))
    return hi, lo


def main():
    t0 = time.perf_counter()
    data = generate_data()
    tol = mp.mpf("1e-20")
    results = {}
    max_rel = mp.mpf(0)

    try:
        for d in SCORE_POWERS:
            v40, dv40, d2v40, x40 = compute_for_d(d, data, 40)
            v60, dv60, d2v60, x60 = compute_for_d(d, data, 60)
            with mp.workdps(60):
                for name, a40, a60 in (("V", v40, v60), ("dV", dv40, dv60), ("d2V", d2v40, d2v60)):
                    scale = max(mp.mpf(1), abs(a60))
                    rel = abs(a60 - a40) / scale
                    if rel > max_rel:
                        max_rel = rel
                    if abs(a60 - a40) > tol * scale:
                        print("FAIL d=%d %s diff %s (scale %s)" % (d, name, abs(a60 - a40), scale), file=sys.stderr)
                        sys.exit(1)
                for i in range(N_COORD):
                    scale = max(mp.mpf(1), abs(x60[i]))
                    if abs(x60[i] - x40[i]) > tol * scale:
                        print("FAIL d=%d xhat[%d] diff %s" % (d, i, abs(x60[i] - x40[i])), file=sys.stderr)
                        sys.exit(1)
            results[d] = (v60, dv60, d2v60, x60)
    except RuntimeError as exc:
        print("FAIL: %s" % (exc,), file=sys.stderr)
        sys.exit(1)

    with mp.workdps(60):
        with open("tests/data/reference/engine_recursive_criterion.csv", "w", newline="\n") as out:
            out.write("d,kind,i,hi,lo\n")
            for d in SCORE_POWERS:
                v_val, dv_val, d2v_val, xhat = results[d]
                for kind, val in (("V", v_val), ("dV", dv_val), ("d2V", d2v_val)):
                    hi, lo = split(val)
                    out.write("%d,%s,0,%s,%s\n" % (d, kind, hi.hex(), lo.hex()))
                for i, xi in enumerate(xhat):
                    hi, lo = split(xi)
                    out.write("%d,xhat,%d,%s,%s\n" % (d, i, hi.hex(), lo.hex()))

    with open("tests/data/reference/engine_recursive_criterion_data.csv", "w", newline="\n") as out:
        out.write("series,t,y,z,w\n")
        for s in range(N_SERIES):
            for t in range(T_POINTS):
                y_f, z_f, w_f = data[s][t]
                out.write("%d,%d,%s,%s,%s\n" % (s, t, y_f.hex(), z_f.hex(), w_f.hex()))

    elapsed = time.perf_counter() - t0
    print("ok, max rel diff (40 vs 60 digits): %s, elapsed: %.2f s" % (max_rel, elapsed))


if __name__ == "__main__":
    main()
