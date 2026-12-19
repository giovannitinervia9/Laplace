// The inner recursion passes of engine_test::held_skewnormal, instantiated once for every recursion test (recursion_instances.hpp).
#include "recursion_models.hpp"

LAPLACE_TEST_RECURSION_INNER(, engine_test::held_skewnormal)
LAPLACE_TEST_RECURSION_INNER_AT(, engine_test::held_skewnormal, 1)
