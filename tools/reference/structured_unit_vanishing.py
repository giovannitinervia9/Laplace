"""High-precision mpmath reference values for unit-level derivatives of the
multivariate Gaussian and Student t distributions (covariance and precision
forms) over one-factor factor_analytic_pdmat at vanishing specific variances.

Usage (from the repository root):
    python -I tools/reference/structured_unit_vanishing.py
"""

import importlib.util
from pathlib import Path
import random
import mpmath as mp

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("structured_unit_reference", HERE / "structured_unit_reference.py")
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)
unit = ref.unit


def main():
    mp.mp.dps = 260
    h = mp.mpf("1e-30")
    A = 2
    rng = random.Random(20261226)
    out_path = HERE.parents[1] / "tests" / "data" / "reference" / "structured_unit_vanishing.csv"

    cases = [
        ("factor_analytic_one", 3, {1: -20.0}),
        ("factor_analytic_one", 4, {2: -40.0}),
        ("factor_analytic_two", 3, {0: -9.0, 2: -9.0}),
        ("factor_analytic_two", 4, {1: -20.0, 3: -20.0}),
    ]
    unit.build_eval_l = ref.make_builder(ref.factor_analytic)

    with open(out_path, "w", encoding="utf-8", newline="\n") as fout:
        fout.write("# law,form_structure,d,A,y,par,M,xi,value,d1,d2,c3,C,n\n")
        for law in ("gaussian", "student_t"):
            for form in ("cov", "prec"):
                for name, d, repl in cases:
                    mu = [rng.gauss(0.0, 1.0) for _ in range(d)]
                    y = [mu[i] + rng.gauss(0.0, 1.0) for i in range(d)]
                    theta = [0.4 * rng.gauss(0.0, 1.0) for _ in range(2 * d)]
                    for i, val in repl.items():
                        theta[d + i] = val
                    par = mu + theta
                    shape = 5.0 if law == "student_t" else None
                    if shape is not None:
                        par.append(shape)
                    M, xi = unit.make_M_xi(len(par), A, "indefinite", shape, rng)
                    line = unit.evaluate_case(law, form, d, A, y, par, M, xi, h).split(",")
                    line[1] = form + "_" + name
                    fout.write(",".join(line) + "\n")
                    print(law, form, name, d, flush=True)


if __name__ == "__main__":
    main()
