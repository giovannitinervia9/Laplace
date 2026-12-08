"""The fifth-order chain rule of include/laplace/engine/predictor_tensor.hpp, chain_rule_d5, written by shape.

For a node o = f(i_1, ..., i_M) whose inputs i_p depend on the linear predictors, the derivative of o along
the five predictor positions a, b, c, d, e is the sum over the 52 set partitions of {a, b, c, d, e}: a
partition into k blocks B_1, ..., B_k contributes sum_{p_1 ... p_k} f_{p_1 ... p_k} prod_j i_{p_j, B_j}.
Grouped by the sizes of the blocks the partitions are 5 (1 partition), 4+1 (5), 3+2 (10), 3+1+1 (10),
2+2+1 (15), 2+1+1+1 (10) and 1+1+1+1+1 (1). Each partition is listed once, with its blocks in a canonical
order (larger blocks first, blocks of equal size in lexicographic order), the j-th block going to the j-th
summed input; since f's derivatives are symmetric and every input index runs over 1..M, this counts each
term of the chain rule once.

The script prints the list that chain_rule_d5's explicit route transcribes, and checks it in exact rational
arithmetic: for M = 1 to 4 inputs given as random polynomials in five distinct predictor variables (their
multilinear parts, which alone reach a fifth mixed derivative at the origin), some of them independent of
some predictors (the supports of the C++ code), and f a random polynomial of degree 5 in the inputs whose
derivatives SymPy takes, the sum by shape equals the coefficient of x_a x_b x_c x_d x_e of the composite.
Run with python -I from the repository root.
"""

import itertools
import random

import sympy as sp

POS = "abcde"


def set_partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for part in set_partitions(rest):
        for k in range(len(part)):
            yield part[:k] + [[first] + part[k]] + part[k + 1:]
        yield [[first]] + part


def canonical(part):
    blocks = ["".join(sorted(b)) for b in part]
    return sorted(blocks, key=lambda b: (-len(b), b))


PARTITIONS = sorted({tuple(canonical(p)) for p in set_partitions(list(POS))}, key=lambda p: ([-len(b) for b in p], p))
assert len(PARTITIONS) == 52
SHAPES = {}
for p in PARTITIONS:
    SHAPES.setdefault("+".join(str(len(b)) for b in p), []).append(p)
assert [len(v) for v in SHAPES.values()] == [1, 5, 10, 10, 15, 10, 1]


def random_poly(vars_, deg, rng):
    terms = 0
    for k in range(deg + 1):
        for mono in itertools.combinations_with_replacement(vars_, k):
            terms += sp.Rational(rng.randint(-9, 9), rng.randint(1, 5)) * sp.Mul(*mono)
    return terms


def times(g, h):  # product of two multilinear polynomials (dicts mask -> coefficient), squares dropped
    r = {}
    for m1, c1 in g.items():
        for m2, c2 in h.items():
            if m1 & m2 == 0:
                r[m1 | m2] = r.get(m1 | m2, 0) + c1 * c2
    return r


def check(M, rng):
    """The fifth mixed derivative at the origin depends only on the multilinear parts of the inputs, so the
    inputs are multilinear polynomials in the five predictors (dicts bit mask -> coefficient, bit j for
    position j of abcde) and the composite is formed with the squares dropped: its coefficient on abcde is
    the derivative. f is a SymPy polynomial of degree 5 in the inputs; its derivatives come from SymPy."""
    u = sp.symbols("u0:%d" % M)
    inputs = []
    for p in range(M):
        zero = sum(1 << j for j in range(5) if rng.random() < 0.25)  # input p does not depend on these
        inputs.append({m: sp.Rational(rng.randint(-9, 9), rng.randint(1, 5)) for m in range(32) if m & zero == 0})
    f = sp.Poly(random_poly(u, 5, rng), *u)
    comp = {}
    for powers, c in f.terms():
        term = {0: c}
        for p, k in enumerate(powers):
            for _ in range(k):
                term = times(term, inputs[p])
        for m, v in term.items():
            comp[m] = comp.get(m, 0) + v
    want = comp.get(31, 0)
    at_inputs = {u[p]: inputs[p].get(0, 0) for p in range(M)}
    fe = f.as_expr()

    def fd(ps):  # f's derivative along the inputs ps at the inputs' value at the origin
        return sp.diff(fe, *[u[p] for p in ps]).subs(at_inputs)

    def idv(p, block):  # input p's derivative along the predictors of a block, at the origin
        return inputs[p].get(sum(1 << POS.index(c) for c in block), 0)

    got = 0
    for part in PARTITIONS:
        for ps in itertools.product(range(M), repeat=len(part)):
            got += fd(ps) * sp.Mul(*[idv(p, b) for p, b in zip(ps, part)])
    return sp.simplify(got - want) == 0


if __name__ == "__main__":
    for shape, parts in SHAPES.items():
        print(shape, len(parts), " ".join("|".join(p) for p in parts))
    rng = random.Random(20261208)
    ok = all(check(M, rng) for M in (1, 2, 3, 4) for _ in range(2))
    print("the 52 terms by shape against the composite's fifth mixed derivative, M = 1 to 4:", "ok" if ok else "FAILED")
    assert ok
