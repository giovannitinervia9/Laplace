// The default link of every parameter of every law, evaluated by the scalar bijectors: its inverse must fall strictly
// inside the open domain of the parameter, far from zero as well.
#include "catalogue_common.hpp"

#include <doctest/doctest.h>

#include <laplace/bijector/scalar.hpp>

#include <cmath>
#include <string>

using namespace catalogue_test;
using laplace::bijector::scalar_bijector;
using laplace::bijector::scalar_bijector_map;

namespace {

scalar_bijector bijector_of(const lm::map_description& map) {
  if (map.name == "identity") return {scalar_bijector_map::identity};
  if (map.name == "log") return {scalar_bijector_map::log};
  if (map.name == "exp") return {scalar_bijector_map::exp};
  if (map.name == "logit") return {scalar_bijector_map::logit};
  if (map.name == "lower_bounded") return scalar_bijector::lower_bounded(map.numbers.at(0));
  if (map.name == "upper_bounded") return scalar_bijector::upper_bounded(map.numbers.at(0));
  if (map.name == "bounded") return scalar_bijector::bounded(map.numbers.at(0), map.numbers.at(1));
  FAIL("no bijector for the map " << map.name);
  return {};
}

}  // namespace

TEST_CASE("law catalogue: the inverse of a default link is inside the domain") {
  int checked = 0;
  for (const std::string& name : lm::distrib_catalogue().names())
    for (const lm::distrib_parameter& p : lm::distrib_catalogue().entry(name).parameters) {
      CAPTURE(name);
      CAPTURE(p.name);
      if (p.default_link.name == "alr") continue;  // shares of a vector law: a map of all of them together
      const scalar_bijector link = bijector_of(p.default_link);
      double previous = -HUGE_VAL;
      for (const double u : {-30.0, 0.0, 30.0}) {
        const double v = link.inverse(u);
        CHECK(v > p.lower);
        CHECK(v < p.upper);
        CHECK(v > previous);
        previous = v;
        ++checked;
      }
    }
  CHECK(checked == 3 * 89);
}
