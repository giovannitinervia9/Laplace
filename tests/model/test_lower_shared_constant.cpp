// Which smooths lose their constant when several equations read them: lower_plain_model() against the sets worked out by
// hand from the equations, and the coefficients that check() counts.
#include <doctest/doctest.h>

#include "lower_common.hpp"

#include <algorithm>
#include <string>
#include <vector>

using namespace lower_test;

namespace {

lm::term_sum one() { return lm::intercept_term(); }

// the smooths of columns that lose the constant, `equation | term`
labels losing(const lm::model_description& d) {
  labels out;
  for (const lm::lowered_smooth& s : lowered(d).smooths)
    if (s.dropped_column >= 0 || !s.transform.empty()) out.push_back(s.equation + " | " + s.term);
  return out;
}

lm::model_description of(const lm::distrib_description& law = lm::named_distrib("gaussian1")) {
  lm::model_description d;
  d.response("y", law);
  return d;
}

// mu = v, log sigma = 1 + v
labels losing_in_one(const lm::term_sum& smooth) {
  lm::model_description d = of();
  const auto v = d.value("v", smooth);
  d.parameter("mu") = v;
  d.parameter("sigma") = one() + v;
  return losing(d);
}
// mu = 1 + v, log sigma = 1 + v
labels losing_in_both(const lm::term_sum& smooth) {
  lm::model_description d = of();
  const auto v = d.value("v", smooth);
  d.parameter("mu") = one() + v;
  d.parameter("sigma") = one() + v;
  return losing(d);
}

}  // namespace

TEST_CASE("lowering: a smooth in a value keeps the constant that one equation determines") {
  const std::vector<lm::term_sum> smooths = {
      lm::smooth_term("x", {.dimension = 5}),
      lm::smooth_term("x", {.basis = lm::smooth_basis::cyclic, .dimension = 5, .period = 6.0}),
      lm::smooth_term("x", {.basis = lm::smooth_basis::fourier, .dimension = 3, .period = 9.0}),
      lm::smooth_term("x", {.basis = lm::smooth_basis::legendre, .dimension = 4}),
      lm::smooth_term("x", {.dimension = 5, .penalty = lm::oscillator_penalty(1.0)}),
      lm::tensor_smooth_term({"x", "z"}, {.margins = {{.dimension = 4}, {.dimension = 4}}})};
  for (std::size_t k = 0; k < smooths.size(); ++k) {
    CAPTURE(k);
    CHECK(losing_in_one(smooths[k]).empty());
    CHECK(losing_in_both(smooths[k]).size() == 1);
  }
  // the curves of the levels never have a constant of their own
  CHECK(losing_in_one(lm::smooth_term("x", {.dimension = 4, .penalty = lm::derivative_penalty(1), .by = "g"})).size() == 1);
}

TEST_CASE("lowering: the constant of a smooth is compared over all the equations") {
  const auto s = [](const char* column) { return lm::smooth_term(column, {.dimension = 5}); };
  {
    // rows (1, 0) for x, (1, 1) for v and (0, 1) for z: the third is the difference of the others
    lm::model_description d = of();
    const auto v = d.value("v", lm::smooth_term("of_g", {.dimension = 5, .penalty = lm::derivative_penalty(1)}));
    d.parameter("mu") = s("x") + v;
    d.parameter("sigma") = v + s("z");
    CHECK(losing(d) == labels{"sigma | smooth(z)"});
  }
  {
    // a constant in a value that both equations read, beside a smooth of the first alone
    lm::model_description d = of();
    const auto c = d.value("c", one());
    d.parameter("mu") = c + s("x");
    d.parameter("sigma") = c;
    CHECK(losing(d).empty());
    d.parameter("sigma") = one() + c;  // c is (1, 1), the constant of sigma (0, 1)
    CHECK(losing(d) == labels{"mu | smooth(x)"});
  }
  {
    // one constant with a shared name stands once, not once for each equation
    lm::model_description d = of();
    d.parameter("mu") = lm::intercept_term().share("intercept", "a") + s("x");
    d.parameter("sigma") = lm::intercept_term().share("intercept", "a");
    CHECK(losing(d).empty());
  }
  {
    // a value inside a value
    lm::model_description d = of();
    const auto inner = d.value("inner", s("x"));
    const auto outer = d.value("outer", lm::linear_term("z") + inner);
    d.parameter("mu") = outer;
    d.parameter("sigma") = one() + inner;
    CHECK(losing(d).empty());
    d.parameter("mu") = one() + outer;
    CHECK(losing(d) == labels{"inner | smooth(x)"});
  }
}

TEST_CASE("lowering: a smooth that a number multiplies, over all the equations") {
  lm::model_description d = of();
  const auto v = d.value("v", lm::smooth_term("x", {.dimension = 5, .by = "z"}));
  d.parameter("mu") = one() + v;
  d.parameter("sigma") = one() + lm::linear_term("z") + v;
  CHECK(losing(d).empty());
  d.parameter("mu") = one() + lm::linear_term("z") + v;
  CHECK(losing(d) == labels{"v | smooth(x, by = z)"});
}

#ifdef LAPLACE_TEST_HAS_FORMULA  // a smooth of a value reads a formula
TEST_CASE("lowering: the constant beside a smooth of a value, and in its argument") {
  const lm::smooth_of_term_options o{.dimension = 5, .range = lm::value_range{-9.0, 9.0}};
  {
    lm::model_description d = of();
    const auto v = d.value("v", lm::smooth_of_term(lm::linear_term("x"), o));
    d.parameter("mu") = v;
    d.parameter("sigma") = one() + v;
    CHECK(lowered(d).held.empty());
    d.parameter("mu") = one() + v;
    CHECK(lowered(d).held.size() == 1);
  }
  {
    // the argument alone does not determine the constant of its curve: the smooth over it takes up a shift
    lm::model_description d = of();
    const auto v = d.value("v", lm::smooth_term("x", {.dimension = 5}));
    d.parameter("mu") = one() + v;
    d.parameter("sigma") = one() + lm::smooth_of_term(v, o);
    CHECK(losing(d) == labels{"v | smooth(x)"});
    d.parameter("mu") = one();  // no other equation has the curve
    CHECK(losing(d).empty());
  }
}
#endif
