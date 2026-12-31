// Shared by the files of the hidden chain of two Poisson states against its list (test_catalogue_forms_regime*.cpp). The
// passes of the chain are those of the unit of the library; the row and outer passes of the mixture without a chain, which
// the list compiles too, are in test_catalogue_forms_regime_rows.cpp and _outer.cpp. Here all are declared only.
#pragma once

#include "../engine/engine_instances.hpp"
#include "../engine/regime_common.hpp"
#include "catalogue_form_common.hpp"

#include <laplace/engine/detail/recursion_instances.hpp>

namespace catalogue_form_test {
using regime_mixture = regime_test::poisson_mixture;
using regime_passes = le::detail_recursion::chain_law<regime_mixture>;
}  // namespace catalogue_form_test

LAPLACE_RECURSION_INNER_S(extern, catalogue_form_test::regime_passes, 2)
LAPLACE_RECURSION_INNER_S(extern, catalogue_form_test::regime_passes, 3)
LAPLACE_RECURSION_INNER_S(extern, catalogue_form_test::regime_passes, 4)
LAPLACE_RECURSION_INNER_V(extern, catalogue_form_test::regime_passes, 2)
LAPLACE_RECURSION_INNER_V(extern, catalogue_form_test::regime_passes, 3)
LAPLACE_RECURSION_INNER_V(extern, catalogue_form_test::regime_passes, 4)
LAPLACE_RECURSION_OUTER_S(extern, catalogue_form_test::regime_passes, 2)
LAPLACE_RECURSION_OUTER_S(extern, catalogue_form_test::regime_passes, 3)
LAPLACE_RECURSION_OUTER_S(extern, catalogue_form_test::regime_passes, 4)
LAPLACE_RECURSION_OUTER_V(extern, catalogue_form_test::regime_passes, 2)
LAPLACE_RECURSION_OUTER_V(extern, catalogue_form_test::regime_passes, 3)
LAPLACE_RECURSION_OUTER_V(extern, catalogue_form_test::regime_passes, 4)

LAPLACE_TEST_ENGINE_ALL(extern, catalogue_form_test::regime_mixture, false)
