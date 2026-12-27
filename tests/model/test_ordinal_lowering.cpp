// Lowering of the ordinal law: one-hot factor response, free-scale parameters and shared vs separate terms.
#include <doctest/doctest.h>

#include "new_rows_common.hpp"

#include <string>
#include <vector>

using namespace new_rows_test;

namespace {

labels parameter_names(const lm::lowered_model& l) {
  labels names;
  for (const lm::lowered_parameter& p : l.parameters) names.push_back(p.name);
  return names;
}

}  // namespace

TEST_CASE("ordinal lowering: factor response, free scale and link") {
  const auto l = lowered(with_law("g", lm::ordinal_distrib({.link = lm::probit_map()})));
  CHECK(l.spec.y == numbers{1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1});
  CHECK(parameter_names(l) == labels{"mu[1]", "mu[2]"});
  CHECK(l.response_coordinates == labels{"a", "b", "c"});
  REQUIRE(l.parameters.size() == 2);
  for (const lm::lowered_parameter& p : l.parameters) {
    CHECK(p.free_scale);
    CHECK(p.link == lm::probit_map());
  }
}

TEST_CASE("ordinal lowering: separate slopes and a common named value") {
  lm::model_description separate = with_law("g", lm::ordinal_distrib());
  separate.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  CHECK(lowered(separate).coordinates.size() == 4);

  lm::model_description shared = with_law("g", lm::ordinal_distrib());
  const auto common = shared.value("common", lm::linear_term("x"));
  shared.parameter("mu") = lm::intercept_term() + common;
  CHECK(lowered(shared).coordinates.size() == 3);
}
