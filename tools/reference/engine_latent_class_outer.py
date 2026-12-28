"""Outer-pass references of a latent class per group (row_reduction_kind::log_sum_exp), from the definition.

Extends tools/reference/engine_latent_class_reference.py (p2, p3, g2) with three wider models:

  g3: K = 3, y ~ N(mu_k, sigma_k), mu_k = b_k0 + b_k1 x + r_g, log sigma_k = s_k;
      c = (b00, b01, b10, b11, b20, b21, s0, s1, s2, a0, a1, r_0 .. r_2), N = 14; default_rng(61).
  k5: K = 5, y ~ Poisson(mu_k), log mu_k = b_k + r_g;
      c = (b0 .. b4, a0 .. a3, r_0 .. r_2), N = 12; default_rng(67).
  f2: K = 2, y ~ N(mu_k, sigma), log sigma = s, mu_0 = (a0 + r_g) exp(-b0 x),
      mu_1 = (a1 + r_g) / (1 + exp(exp(b1) x + c1));
      c = (a0, b0, a1, b1, c1, s, a, r_0 .. r_2), N = 10; default_rng(71).

For each model and point (p2, p3, g2, f2: "ordinary"; g3, k5: "ordinary", "close", "rare"), with
f(c) = -sum_g log L_g, Hi = diag(d) + w w' (d_s = 0.5 + 0.1 (s mod 5), w_s = 0.3 cos(s)), and directions
v0_s = cos(1 + s), v1_s = sin(2 + 0.7 s) (taken as doubles first, then exact in mpmath), computes:
  - F, g (gradient), H (Hessian), C (complete-data information);
  - tau_s = sum_{r,t} Hi_rt f_rts, T[v_a]_rs = sum_t f_rst v_{a,t} (lower triangle, a = 0, 1),
    q_ab = sum_{r,s} Hi_rs sum_{t,u} f_rstu v_{a,t} v_{b,u} (pairs (0,0), (0,1), (1,1)).
Each derivative is differentiated group by group along lines via mp.diff, at 40 and at 60 digits; exits with
status 1 if the two precisions differ by more than 1e-20 max(1, |value|).

Writes tests/data/reference/engine_latent_class_data_<m>.csv for g3, k5, f2, and
engine_latent_class_outer_<m>.csv (point,kind,i,j,hi,lo) for all six models. Run with python -I from the
repository root; mpmath 1.3.0, NumPy.
"""
import importlib.util
import math
import os
import sys

import mpmath as mp
import numpy as np

_REF_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine_latent_class_reference.py")
_SPEC = importlib.util.spec_from_file_location("engine_latent_class_reference", _REF_SCRIPT)
_BASE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BASE)

lse = _BASE.lse
log_poisson = _BASE.log_poisson
log_gauss = _BASE.log_gauss
split = _BASE.split
REF = _BASE.REF
model = _BASE.model
write_data = _BASE.write_data


def simulate_g3():
    truth = dict(b=((-0.5, 0.8), (0.6, -0.4), (1.5, 0.3)), sigma=(0.6, 0.8, 0.7), pi=(0.3, 0.4, 0.3), tau=0.4)
    rng = np.random.default_rng(61)
    r = rng.normal(0.0, truth["tau"], 3)
    rows = []
    for g in range(3):
        k = int(rng.choice(3, p=truth["pi"]))
        for _ in range(4):
            x = float(rng.normal())
            b0, b1 = truth["b"][k]
            rows.append((g, x, float(b0 + b1 * x + r[g] + truth["sigma"][k] * rng.normal())))
    return rows


def simulate_k5():
    truth = dict(b=(0.0, 0.5, 1.0, 1.4, 1.8), pi=(0.2, 0.2, 0.2, 0.2, 0.2), tau=0.3)
    rng = np.random.default_rng(67)
    r = rng.normal(0.0, truth["tau"], 3)
    rows = []
    for g in range(3):
        k = int(rng.choice(5, p=truth["pi"]))
        for _ in range(4):
            x = float(rng.normal())
            rows.append((g, x, float(rng.poisson(np.exp(truth["b"][k] + r[g])))))
    return rows


def simulate_f2():
    truth = dict(a0=1.8, b0=0.6, a1=2.2, b1=0.2, c1=-0.5, sigma=0.5, pi0=0.5, tau=0.3)
    rng = np.random.default_rng(71)
    r = rng.normal(0.0, truth["tau"], 3)
    rows = []
    for g in range(3):
        k = 0 if rng.random() < truth["pi0"] else 1
        for _ in range(4):
            x = float(rng.uniform(0.0, 2.0))
            if k == 0:
                mu = (truth["a0"] + r[g]) * np.exp(-truth["b0"] * x)
            else:
                mu = (truth["a1"] + r[g]) / (1.0 + np.exp(np.exp(truth["b1"]) * x + truth["c1"]))
            rows.append((g, x, float(mu + truth["sigma"] * rng.normal())))
    return rows


class g3(model):
    def class_terms(self, c, g):
        b00, b01, b10, b11, b20, b21, s0, s1, s2 = c[:9]
        r = c[11 + g]
        sig = (mp.exp(s0), mp.exp(s1), mp.exp(s2))
        b = ((b00, b01), (b10, b11), (b20, b21))
        t = [mp.mpf(0)] * 3
        for gg, x, y in self.rows:
            if gg == g:
                for k in range(3):
                    t[k] += log_gauss(y, b[k][0] + b[k][1] * x + r, sig[k])
        return t

    def log_pi(self, c):
        u = [c[9], c[10], mp.mpf(0)]
        h = lse(u)
        return [v - h for v in u]


class k5(model):
    def class_terms(self, c, g):
        b = c[:5]
        r = c[9 + g]
        t = [mp.mpf(0)] * 5
        for gg, x, y in self.rows:
            if gg == g:
                for k in range(5):
                    t[k] += log_poisson(y, mp.exp(b[k] + r))
        return t

    def log_pi(self, c):
        u = [c[5], c[6], c[7], c[8], mp.mpf(0)]
        h = lse(u)
        return [v - h for v in u]


class f2(model):
    def class_terms(self, c, g):
        a0, b0, a1, b1, c1, s = c[:6]
        r = c[7 + g]
        sigma = mp.exp(s)
        eb1 = mp.exp(b1)
        t0 = t1 = mp.mpf(0)
        for gg, x, y in self.rows:
            if gg == g:
                mu0 = (a0 + r) * mp.exp(-b0 * x)
                mu1 = (a1 + r) / (1 + mp.exp(eb1 * x + c1))
                t0 += log_gauss(y, mu0, sigma)
                t1 += log_gauss(y, mu1, sigma)
        return [t0, t1]

    def log_pi(self, c):
        a = c[6]
        h = lse([a, mp.mpf(0)])
        return [a - h, -h]


def _g3_points():
    ord_pt = [-0.4, 0.7, 0.5, -0.3, 1.3, 0.25, -0.4, -0.2, -0.35, 0.15, -0.25, 0.2, -0.3, 0.1]
    close_pt = list(ord_pt)
    close_pt[2] = ord_pt[0] + 1e-6
    close_pt[3] = ord_pt[1] + 1e-6
    close_pt[7] = ord_pt[6] + 1e-6
    rare_pt = list(ord_pt)
    rare_pt[9] = -30.0
    return [("ordinary", ord_pt), ("close", close_pt), ("rare", rare_pt)]


def _k5_points():
    ord_pt = [0.1, 0.55, 0.95, 1.35, 1.7, 0.2, -0.1, 0.3, -0.25, 0.15, -0.2, 0.1]
    close_pt = list(ord_pt)
    close_pt[1] = ord_pt[0] + 1e-6
    rare_pt = list(ord_pt)
    rare_pt[7] = -30.0
    return [("ordinary", ord_pt), ("close", close_pt), ("rare", rare_pt)]


def _f2_points():
    ord_pt = [1.6, 0.55, 2.0, 0.15, -0.4, -0.6, 0.2, 0.2, -0.15, 0.1]
    return [("ordinary", ord_pt)]


def _inputs_double(N, point_vals):
    c_f = [float(v) for v in point_vals]
    d_f = [float(0.5 + 0.1 * (s % 5)) for s in range(N)]
    w_f = [float(0.3 * math.cos(s)) for s in range(N)]
    v0_f = [float(math.cos(1 + s)) for s in range(N)]
    v1_f = [float(math.sin(2 + 0.7 * s)) for s in range(N)]
    return c_f, d_f, w_f, v0_f, v1_f


def _shift_basis(c, terms):
    out = list(c)
    for idx, val in terms:
        out[idx] = out[idx] + val
    return out


def _shift_vec(c, active, vec, t):
    out = list(c)
    for idx in active:
        out[idx] = out[idx] + t * vec[idx]
    return out


def _shift_two_vecs(c, active, v1, t1, v2, t2):
    out = list(c)
    for idx in active:
        out[idx] = out[idx] + t1 * v1[idx] + t2 * v2[idx]
    return out


def _shift_three_vecs(c, active, v1, t1, v2, t2, v3, t3):
    out = list(c)
    for idx in active:
        out[idx] = out[idx] + t1 * v1[idx] + t2 * v2[idx] + t3 * v3[idx]
    return out


def evaluate_at(m, c_f, d_f, w_f, v0_f, v1_f, dps):
    mp.mp.dps = dps
    N = m.N
    c = [mp.mpf(v) for v in c_f]
    d = [mp.mpf(v) for v in d_f]
    w = [mp.mpf(v) for v in w_f]
    vs = [[mp.mpf(v) for v in v0_f], [mp.mpf(v) for v in v1_f]]

    F = mp.mpf(0)
    grad = [mp.mpf(0)] * N
    H = mp.matrix(N, N)
    C = mp.matrix(N, N)
    tau = [mp.mpf(0)] * N
    T = [mp.matrix(N, N), mp.matrix(N, N)]
    q = {(0, 0): mp.mpf(0), (0, 1): mp.mpf(0), (1, 1): mp.mpf(0)}

    for g in range(m.G):
        active = list(range(m.n_global)) + [m.n_global + g]

        def fg(cv):
            lp = m.log_pi(cv)
            return -lse([lp[k] + a for k, a in enumerate(m.class_terms(cv, g))])

        F += fg(c)

        # gradient
        for s in active:
            grad[s] += mp.diff(lambda t, s=s: fg(_shift_basis(c, ((s, t),))), 0, 1)

        # Hessian
        for i_idx, r in enumerate(active):
            H[r, r] += mp.diff(lambda t, r=r: fg(_shift_basis(c, ((r, t),))), 0, 2)
            for s in active[:i_idx]:
                val = mp.diff(lambda t1, t2, r=r, s=s: fg(_shift_basis(c, ((r, t1), (s, t2)))), (0, 0), (1, 1))
                H[r, s] += val
                H[s, r] += val

        # complete-data information
        lp0 = m.log_pi(c)
        A0 = [lp0[k] + a for k, a in enumerate(m.class_terms(c, g))]
        Fg0 = lse(A0)
        for k in range(len(A0)):
            pk = mp.exp(A0[k] - Fg0)

            def agk(cv, k=k):
                return m.log_pi(cv)[k] + m.class_terms(cv, g)[k]

            for i_idx, r in enumerate(active):
                C[r, r] -= pk * mp.diff(lambda t, r=r: agk(_shift_basis(c, ((r, t),))), 0, 2)
                for s in active[:i_idx]:
                    val = pk * mp.diff(
                        lambda t1, t2, r=r, s=s: agk(_shift_basis(c, ((r, t1), (s, t2)))), (0, 0), (1, 1)
                    )
                    C[r, s] -= val
                    C[s, r] -= val

        # tau_s = sum_j d_j f_jjs + f_{w,w,s}
        w_nonzero = any(w[idx] != 0 for idx in active)
        for s in active:
            acc = mp.mpf(0)
            for j in active:
                if j == s:
                    acc += d[j] * mp.diff(lambda t, s=s: fg(_shift_basis(c, ((s, t),))), 0, 3)
                else:
                    acc += d[j] * mp.diff(
                        lambda t1, t2, j=j, s=s: fg(_shift_basis(c, ((j, t1), (s, t2)))), (0, 0), (2, 1)
                    )
            if w_nonzero:
                acc += mp.diff(
                    lambda t1, t2, s=s: fg(_shift_basis(_shift_vec(c, active, w, t1), ((s, t2),))), (0, 0), (2, 1)
                )
            tau[s] += acc

        # T[v_a]_{rs}
        for a in range(2):
            va = vs[a]
            if not any(va[idx] != 0 for idx in active):
                continue
            for i_idx, r in enumerate(active):
                T[a][r, r] += mp.diff(
                    lambda t1, t2, r=r, va=va: fg(_shift_basis(_shift_vec(c, active, va, t2), ((r, t1),))),
                    (0, 0),
                    (2, 1),
                )
                for s in active[:i_idx]:
                    val = mp.diff(
                        lambda t1, t2, t3, r=r, s=s, va=va: fg(
                            _shift_basis(_shift_vec(c, active, va, t3), ((r, t1), (s, t2)))
                        ),
                        (0, 0, 0),
                        (1, 1, 1),
                    )
                    T[a][r, s] += val
                    T[a][s, r] += val

        # q_ab
        for a, b in ((0, 0), (0, 1), (1, 1)):
            va, vb = vs[a], vs[b]
            if not any(va[idx] != 0 for idx in active) or not any(vb[idx] != 0 for idx in active):
                continue
            acc = mp.mpf(0)
            if a == b:
                for j in active:
                    acc += d[j] * mp.diff(
                        lambda t1, t2, j=j, va=va: fg(_shift_basis(_shift_vec(c, active, va, t2), ((j, t1),))),
                        (0, 0),
                        (2, 2),
                    )
                if w_nonzero:
                    acc += mp.diff(
                        lambda t1, t2, va=va: fg(_shift_two_vecs(c, active, w, t1, va, t2)), (0, 0), (2, 2)
                    )
            else:
                for j in active:
                    acc += d[j] * mp.diff(
                        lambda t1, t2, t3, j=j, va=va, vb=vb: fg(
                            _shift_basis(_shift_two_vecs(c, active, va, t2, vb, t3), ((j, t1),))
                        ),
                        (0, 0, 0),
                        (2, 1, 1),
                    )
                if w_nonzero:
                    acc += mp.diff(
                        lambda t1, t2, t3, va=va, vb=vb: fg(_shift_three_vecs(c, active, w, t1, va, t2, vb, t3)),
                        (0, 0, 0),
                        (2, 1, 1),
                    )
            q[(a, b)] += acc

    return dict(F=F, g=grad, H=H, C=C, tau=tau, T0=T[0], T1=T[1], q=q)


def _compare(lo_res, hi_res, N):
    worst = mp.mpf(0)

    def upd(a, b):
        nonlocal worst
        diff = abs(a - b) / max(mp.mpf(1), abs(b))
        if diff > worst:
            worst = diff

    upd(lo_res["F"], hi_res["F"])
    for i in range(N):
        upd(lo_res["g"][i], hi_res["g"][i])
        upd(lo_res["tau"][i], hi_res["tau"][i])
        for j in range(i + 1):
            upd(lo_res["H"][i, j], hi_res["H"][i, j])
            upd(lo_res["C"][i, j], hi_res["C"][i, j])
            upd(lo_res["T0"][i, j], hi_res["T0"][i, j])
            upd(lo_res["T1"][i, j], hi_res["T1"][i, j])
    for pair in ((0, 0), (0, 1), (1, 1)):
        upd(lo_res["q"][pair], hi_res["q"][pair])
    return worst


def _write_rows(fh, point, N, c_f, d_f, w_f, v0_f, v1_f, res):
    def wline(kind, i, j, val):
        h, l = split(val)
        fh.write("%s,%s,%d,%d,%s,%s\n" % (point, kind, i, j, h.hex(), l.hex()))

    for i in range(N):
        wline("x", i, 0, mp.mpf(c_f[i]))
    for i in range(N):
        wline("d", i, 0, mp.mpf(d_f[i]))
    for i in range(N):
        wline("w", i, 0, mp.mpf(w_f[i]))
    for i in range(N):
        wline("v0", i, 0, mp.mpf(v0_f[i]))
    for i in range(N):
        wline("v1", i, 0, mp.mpf(v1_f[i]))
    wline("F", 0, 0, res["F"])
    for i in range(N):
        wline("g", i, 0, res["g"][i])
    for i in range(N):
        for j in range(i + 1):
            wline("H", i, j, res["H"][i, j])
    for i in range(N):
        for j in range(i + 1):
            wline("C", i, j, res["C"][i, j])
    for i in range(N):
        wline("tau", i, 0, res["tau"][i])
    for i in range(N):
        for j in range(i + 1):
            wline("T0", i, j, res["T0"][i, j])
    for i in range(N):
        for j in range(i + 1):
            wline("T1", i, j, res["T1"][i, j])
    for a, b in ((0, 0), (0, 1), (1, 1)):
        wline("q", a, b, res["q"][(a, b)])


def main():
    new_models = [
        (g3("g3", simulate_g3(), 11, None), _g3_points()),
        (k5("k5", simulate_k5(), 9, None), _k5_points()),
        (f2("f2", simulate_f2(), 7, None), _f2_points()),
    ]
    for m, _ in new_models:
        write_data(m)

    all_models = [
        (m, [("ordinary", [float(v) for v in m.x_inner])]) for m in _BASE.MODELS
    ] + new_models

    for m, points in all_models:
        out_path = os.path.join(REF, "engine_latent_class_outer_%s.csv" % m.name)
        with open(out_path, "w", newline="\n") as fh:
            fh.write("point,kind,i,j,hi,lo\n")
            for pname, pvals in points:
                c_f, d_f, w_f, v0_f, v1_f = _inputs_double(m.N, pvals)
                lo_res = evaluate_at(m, c_f, d_f, w_f, v0_f, v1_f, 40)
                hi_res = evaluate_at(m, c_f, d_f, w_f, v0_f, v1_f, 60)
                worst = _compare(lo_res, hi_res, m.N)
                extra = ""
                if pname == "close":
                    mp.mp.dps = 60
                    min_ev = min(mp.eigsy(hi_res["H"])[0])
                    extra = ", min eig(H) %s" % mp.nstr(min_ev, 4)
                print("%s %s: 40 vs 60 max diff %s%s" % (m.name, pname, mp.nstr(worst, 3), extra), flush=True)
                if worst > mp.mpf("1e-20"):
                    print("precisions differ for %s %s" % (m.name, pname), flush=True)
                    sys.exit(1)
                mp.mp.dps = 60
                _write_rows(fh, pname, m.N, c_f, d_f, w_f, v0_f, v1_f, hi_res)


if __name__ == "__main__":
    main()
