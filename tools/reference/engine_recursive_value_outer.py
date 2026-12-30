"""Reference of the outer passes of gas_pq and gas_joint recursions whose step coefficients are read from values of the
model: tau, T[v_a], T[v_a, v_b] and q_ab (engine_recursive_tools.py defines them, with W, v1 and v2) of the models
pq_d0, pq_d1 and joint of engine_recursive_value.py, at their points.

Writes tests/data/reference/engine_recursive_value_outer.csv (header model,kind,i,j,hi,lo; 40 against 60 digits within
1e-20). Run with python -I from the repository root.
"""

import importlib.util


def load(name):
    spec = importlib.util.spec_from_file_location(name, "tools/reference/%s.py" % name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    models = load("engine_recursive_value").models()
    load("engine_recursive_tools").write_reference(
        "tests/data/reference/engine_recursive_value_outer.csv",
        {k: models[k] for k in ("pq_d0", "pq_d1", "joint")}, True)
    print("ok")
