"""Reference values for composite formula nodes (value and derivatives of orders 1 to 5)
computed directly from one substituted SymPy expression and evaluated with mpmath at 200 bits.

Usage (from the repository root):  python -I tools/reference/engine_formula_node.py

Writes tests/data/reference/engine_formula_node.csv (LF line endings, hexadecimal doubles):
    case,e0,e1,e2,t,hi0,lo0,...,hi55,lo55
"""

import itertools
import math
from pathlib import Path
import random

import mpmath as mp
import sympy as sp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "engine_formula_node.csv"
SEED = 20261222
N_POINTS = 40
PREC = 200


def split_dd(v):
    """Split an mpmath value into (hi, lo) doubles."""
    if v == 0:
        return 0.0, 0.0
    hi = float(v)
    if not math.isfinite(hi):
        return hi, 0.0
    lo = float(v - mp.mpf(hi))
    return hi, lo


def logistic(x):
    """Logistic function L(x) = 1 / (1 + exp(-x))."""
    return 1 / (1 + sp.exp(-x))


def diff_cached(multi, param_syms, cache):
    """Compute partial derivative for a sorted multi-index using cached prefixes."""
    if multi in cache:
        return cache[multi]
    prev = diff_cached(multi[:-1], param_syms, cache)
    deriv = sp.diff(prev, param_syms[multi[-1]])
    cache[multi] = deriv
    return deriv


def build_cases():
    """Return list of (name, param_syms, data_syms, expr) for the composite node cases."""
    e0, e1, e2, t = sp.symbols("e0 e1 e2 t")
    p = sp.exp(e0 / 2 + sp.sin(e2) / 5)
    return [
        ("twice", [e0, e1, e2], [t], e0 * logistic((t - e1) / e0)),
        ("earlier", [e0, e1, e2], [t], e0 * logistic((t - e1) / sp.exp(e2))),
        ("both", [e0, e1, e2], [t], p * logistic((t - e1) / p) + p * e2),
    ]


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tuples = []
    for order in range(6):
        tuples.extend(itertools.combinations_with_replacement(range(3), order))
    assert len(tuples) == 56

    rng = random.Random(SEED)
    header = ["case", "e0", "e1", "e2", "t"]
    for k in range(len(tuples)):
        header.append(f"hi{k}")
        header.append(f"lo{k}")

    rows = []
    for name, param_syms, data_syms, expr in build_cases():
        all_syms = list(param_syms) + list(data_syms)
        cache = {(): expr}
        exprs = [diff_cached(m, param_syms, cache) for m in tuples]
        func = sp.lambdify(all_syms, exprs, modules="mpmath", cse=True)

        for _ in range(N_POINTS):
            e0_v = rng.uniform(0.5, 6.0)
            e1_v = rng.uniform(-3.0, 3.0)
            e2_v = rng.uniform(-1.0, 1.5)
            t_v = rng.uniform(-6.0, 8.0)
            with mp.workprec(PREC):
                vals = func(mp.mpf(e0_v), mp.mpf(e1_v), mp.mpf(e2_v), mp.mpf(t_v))
                fields = [name, e0_v.hex(), e1_v.hex(), e2_v.hex(), t_v.hex()]
                for w in vals:
                    hi, lo = split_dd(w)
                    fields.append(hi.hex())
                    fields.append(lo.hex())
            rows.append(",".join(fields))
        print(f"done: {name}", flush=True)

    with open(OUT, "w", newline="\n", encoding="utf-8") as f:
        f.write(",".join(header) + "\n")
        for row in rows:
            f.write(row + "\n")
    print(f"{OUT.name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
