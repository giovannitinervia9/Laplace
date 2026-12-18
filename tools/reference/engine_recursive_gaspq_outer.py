"""Reference order-3 and order-4 outer passes of recursive GAS(p, q) models with scaled score.

Uses the two-series Student t (nu = 5) data and objective of engine_recursive_gaspq.py for three
models (p2q1_free, p2q2_shared_level, p4q4_free) at each model's X0 for d in ("0", "1"), with
W = w1 w1' + w2 w2' (w1_c = (c + 1) / N * 0.3, w2_c = (-1)^c * 0.2) and directions
v1_c = 0.1 + 0.05 * c, v2_c = (-1)^c * 0.15. Computes tau_c = sum_{k=1,2} D3F[w_k, w_k, e_c],
T[v_a]_{r,c} = D3F[v_a, e_r, e_c] (r >= c), T[v_a, v_b]_c = D3F[v_a, v_b, e_c], and
q_{a,b} = sum_{k=1,2} D4F[w_k, w_k, v_a, v_b] for pairs (1,1), (1,2), (2,2) by mp.diff at 40 and
60 decimal digits; exits with status 1 if any entry differs by more than 1e-20 * max(1, |value|).

Writes tests/data/reference/engine_recursive_gaspq_outer.csv (header model,d,kind,i,j,hi,lo: v1,
v2, w1 and w2 rows per model with d = -, i = c, j = 0, then tau, T, TT and q rows per (model, d)
as hi and lo hex doubles). Run with python -I from the repository root.
"""

import importlib.util
import sys
import time
import mpmath as mp

MODELS = ("p2q1_free", "p2q2_shared_level", "p4q4_free")
D_VALUES = ("0", "1")
PAIRS = ((0, 0), (0, 1), (1, 1))


def load_gaspq_module():
    spec = importlib.util.spec_from_file_location(
        "engine_recursive_gaspq", "tools/reference/engine_recursive_gaspq.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_weights(n_coords):
    n = mp.mpf(n_coords)
    w1 = [mp.mpf(c + 1) / n * mp.mpf("0.3") for c in range(n_coords)]
    w2 = [(mp.mpf(1) if c % 2 == 0 else mp.mpf(-1)) * mp.mpf("0.2") for c in range(n_coords)]
    return w1, w2


def make_directions(n_coords):
    v1 = [mp.mpf("0.1") + mp.mpf("0.05") * c for c in range(n_coords)]
    v2 = [(mp.mpf(1) if c % 2 == 0 else mp.mpf(-1)) * mp.mpf("0.15") for c in range(n_coords)]
    return v1, v2


def compute_outer(gaspq_mod, model, d_str, dps):
    with mp.workdps(dps):
        x0 = [gaspq_mod.to_double_mpf(s) for s in gaspq_mod.MODEL_SPECS[model][4]]
        d = gaspq_mod.to_double_mpf(d_str)
        n_coords = len(x0)
        w1, w2 = make_weights(n_coords)
        v1, v2 = make_directions(n_coords)
        dirs = (v1, v2)

        tau_entries = []
        for c in range(n_coords):
            total = mp.mpf(0)
            for wk in (w1, w2):
                def g(s, t, vec=wk, idx=c):
                    xx = [x0[m] + s * vec[m] for m in range(n_coords)]
                    xx[idx] += t
                    return gaspq_mod.objective(xx, model, d)

                total += mp.diff(g, (0, 0), (2, 1))
            tau_entries.append((c, 0, total))

        t_entries = []
        for a_idx in range(2):
            va = dirs[a_idx]
            for r in range(n_coords):
                for c in range(r + 1):
                    if r == c:
                        def g(s, t, vec=va, idx=r):
                            xx = [x0[m] + s * vec[m] for m in range(n_coords)]
                            xx[idx] += t
                            return gaspq_mod.objective(xx, model, d)

                        val = mp.diff(g, (0, 0), (1, 2))
                    else:
                        def g(s, t, u, vec=va, ir=r, ic=c):
                            xx = [x0[m] + s * vec[m] for m in range(n_coords)]
                            xx[ir] += t
                            xx[ic] += u
                            return gaspq_mod.objective(xx, model, d)

                        val = mp.diff(g, (0, 0, 0), (1, 1, 1))
                    t_entries.append((a_idx, r * n_coords + c, val))

        tt_entries = []
        for ab, (a_idx, b_idx) in enumerate(PAIRS):
            va = dirs[a_idx]
            vb = dirs[b_idx]
            for c in range(n_coords):
                if a_idx == b_idx:
                    def g(s, t, vec=va, idx=c):
                        xx = [x0[m] + s * vec[m] for m in range(n_coords)]
                        xx[idx] += t
                        return gaspq_mod.objective(xx, model, d)

                    val = mp.diff(g, (0, 0), (2, 1))
                else:
                    def g(s, t, u, vec_a=va, vec_b=vb, idx=c):
                        xx = [x0[m] + s * vec_a[m] + t * vec_b[m] for m in range(n_coords)]
                        xx[idx] += u
                        return gaspq_mod.objective(xx, model, d)

                    val = mp.diff(g, (0, 0, 0), (1, 1, 1))
                tt_entries.append((ab, c, val))

        q_entries = []
        for ab, (a_idx, b_idx) in enumerate(PAIRS):
            va = dirs[a_idx]
            vb = dirs[b_idx]
            total = mp.mpf(0)
            for wk in (w1, w2):
                if a_idx == b_idx:
                    def g(s, t, wvec=wk, vvec=va):
                        xx = [x0[m] + s * wvec[m] + t * vvec[m] for m in range(n_coords)]
                        return gaspq_mod.objective(xx, model, d)

                    total += mp.diff(g, (0, 0), (2, 2))
                else:
                    def g(s, t, u, wvec=wk, vec_a=va, vec_b=vb):
                        xx = [x0[m] + s * wvec[m] + t * vec_a[m] + u * vec_b[m] for m in range(n_coords)]
                        return gaspq_mod.objective(xx, model, d)

                    total += mp.diff(g, (0, 0, 0), (2, 1, 1))
            q_entries.append((ab, 0, total))

        return tau_entries, t_entries, tt_entries, q_entries, v1, v2, w1, w2


def split(x):
    hi = float(x)
    lo = float(x - mp.mpf(hi))
    return hi, lo


def main():
    t0 = time.perf_counter()
    gaspq_mod = load_gaspq_module()
    tol = mp.mpf("1e-20")
    results = {}
    vectors = {}
    max_rel = mp.mpf(0)
    for model in MODELS:
        for d_str in D_VALUES:
            tau40, t40, tt40, q40, _, _, _, _ = compute_outer(gaspq_mod, model, d_str, 40)
            tau60, t60, tt60, q60, v1, v2, w1, w2 = compute_outer(gaspq_mod, model, d_str, 60)
            vectors[model] = (v1, v2, w1, w2)
            with mp.workdps(60):
                for kind, e40, e60 in (
                    ("tau", tau40, tau60),
                    ("T", t40, t60),
                    ("TT", tt40, tt60),
                    ("q", q40, q60),
                ):
                    for (i40, j40, val40), (i60, j60, val60) in zip(e40, e60):
                        assert i40 == i60 and j40 == j60
                        scale = max(mp.mpf(1), abs(val60))
                        rel = abs(val60 - val40) / scale
                        if rel > max_rel:
                            max_rel = rel
                        if rel > tol:
                            print(
                                "FAIL %s d=%s %s[%d,%d] rel diff %s" % (model, d_str, kind, i60, j60, rel),
                                file=sys.stderr,
                            )
                            sys.exit(1)
            results[(model, d_str)] = (tau60, t60, tt60, q60)

    with mp.workdps(60):
        with open("tests/data/reference/engine_recursive_gaspq_outer.csv", "w", newline="\n") as out:
            out.write("model,d,kind,i,j,hi,lo\n")
            for model in MODELS:
                v1, v2, w1, w2 = vectors[model]
                for kind, vec in (("v1", v1), ("v2", v2), ("w1", w1), ("w2", w2)):
                    for c, val in enumerate(vec):
                        hi, lo = split(val)
                        out.write("%s,-,%s,%d,0,%s,%s\n" % (model, kind, c, hi.hex(), lo.hex()))
            for model in MODELS:
                for d_str in D_VALUES:
                    tau60, t60, tt60, q60 = results[(model, d_str)]
                    for kind, entries in (("tau", tau60), ("T", t60), ("TT", tt60), ("q", q60)):
                        for i_idx, j_idx, val in entries:
                            hi, lo = split(val)
                            out.write("%s,%s,%s,%d,%d,%s,%s\n" % (model, d_str, kind, i_idx, j_idx, hi.hex(), lo.hex()))

    elapsed = time.perf_counter() - t0
    print("ok, max rel diff (40 vs 60 digits): %s, elapsed: %.2f s" % (max_rel, elapsed))


if __name__ == "__main__":
    main()
