// A named value read by the shares of a multinomial has one set of coefficients.
#include <doctest/doctest.h>

#include "new_rows_common.hpp"

#include <algorithm>

using namespace new_rows_test;

TEST_CASE("shares: a named value in the equation of mu is shared across categories") {
  lm::model_description shared = with_law("g", lm::multinomial_distrib());
  const auto common = shared.value("common", lm::linear_term("x"));
  shared.parameter("mu") = lm::intercept_term() + common;
  const lm::lowered_model ls = lowered(shared);
  CHECK(ls.coordinates.size() == 3);
  const auto n_common =
      std::ranges::count_if(ls.coordinates, [](const lm::lowered_coordinate& c) { return c.equation == "common"; });
  CHECK(n_common == 1);

  lm::model_description separate = with_law("g", lm::multinomial_distrib());
  separate.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  CHECK(lowered(separate).coordinates.size() == 4);
}
