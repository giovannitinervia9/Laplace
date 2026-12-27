// validate(): the constant, and a column, that an equation has itself and also reads through a named value.
#include "validate_common.hpp"

using namespace validate_test;
using lm::formula_term;
using lm::intercept_term;
using lm::linear_term;

namespace {

// the mean is `mean(eta)` and the scale `scale(eta)`, where eta is `value`
template <class M, class S>
lm::model_description reading(const lm::term_sum& value, M&& mean, S&& scale) {
  lm::model_description m = with_law("y", lm::named_distrib("gaussian1"));
  const auto eta = m.value("eta", value);
  m.parameter("mu") = lm::term_sum(mean(eta));
  m.parameter("sigma") = lm::term_sum(scale(eta));
  return m;
}
const auto itself = [](const auto& eta) { return eta; };
const auto constant = [](const auto&) { return intercept_term(); };
lm::term_sum line() { return intercept_term() + linear_term("x"); }

const std::string apart = ", and the other equations do not tell the coefficients apart. Keep one of them";
const std::string twice = "the constant enters more than once, in `intercept`, `intercept` of `eta`" + apart;

}  // namespace

TEST_CASE("validate constants: a value that another equation reads by itself is told from the constant beside it") {
  const auto beside = [](const auto& eta) { return intercept_term() + eta; };
  check_valid(reading(line(), itself, beside));
  check_valid(reading(intercept_term(), itself, beside));  // the mean has the constant of eta by itself
  check_valid(reading(line(), beside, itself));
  // with a column of its own that eta has too
  check_valid(reading(line(), itself, [](const auto& eta) { return intercept_term() + linear_term("x") + eta; }));
  check_valid(reading(linear_term("g", {.coding = lm::factor_coding::full}), itself, beside));
  // read only through a formula beside the other constant
  check_valid(reading(line(), beside, [](const auto& eta) { return formula_term("exp(e)", {{"e", eta}}); }));

  lm::model_description two = with_law({"y", "y2"}, lm::mvgaussian_distrib());
  const auto eta = two.value("eta", line());
  two.parameter("y.mu") = eta;
  two.parameter("correlation") = intercept_term() + eta;
  check_valid(two);
}

TEST_CASE("validate constants: a value multiplied by a coefficient") {
  const auto multiple = [](const auto& eta) {
    return intercept_term() + formula_term("b * e", {{"b", intercept_term()}, {"e", eta}});
  };
  check_valid(reading(line(), itself, multiple));
  // the predictor of the mean is one number: a + b m0 is one too
  check_error(reading(intercept_term(), itself, multiple), code::not_identified,
              "parameter `sigma`: `formula(b * e)` is the same number in all the rows, so it cannot be told from the constant "
              "of the equation. Remove one of the two");
  // nothing to estimate in the multiple
  check_valid(reading(intercept_term(), itself, [](const auto& eta) {
    return intercept_term() + formula_term("exp(e)", {{"e", eta}});
  }));
  check_valid(reading(intercept_term(), itself, [](const auto& eta) {
    return intercept_term() + formula_term("b * e * x", {{"b", intercept_term()}, {"e", eta}});
  }));
}

TEST_CASE("validate constants: a value that nothing tells from the constant beside it") {
  const auto beside = [](const auto& eta) { return intercept_term() + eta; };
  // no other equation reads it
  check_error(reading(line(), constant, beside), code::not_identified, "parameter `sigma`: " + twice);
  check_error(reading(line(), [](const auto&) { return line(); },
                      [](const auto& eta) { return linear_term("x") + eta; }),
              code::not_identified,
              "parameter `sigma`: the column `x` enters more than once, in `linear(x)`, `linear(x)` of `eta`" + apart);
  // read by a curve, which can take up a shift of its argument
  const auto curve = [](const auto& eta) { return lm::smooth_of_term(eta, {.range = lm::value_range{0.0, 1.0}}); };
  check_error(reading(line(), curve, beside), code::not_identified, "parameter `sigma`: " + twice);
  // three constants in two equations
  try {
    lm::validate(reading(line(), beside, beside), small_table());
    FAIL_CHECK("nothing was refused");
  } catch (const lm::model_validation_error& e) {
    REQUIRE(e.errors().size() == 2);
    CHECK(std::string(e.errors()[0].what()) == "parameter `mu`: " + twice);
    CHECK(std::string(e.errors()[1].what()) == "parameter `sigma`: " + twice);
  }
  // two of them in the equation itself, as without a value
  check_error(reading(line(), itself, [](const auto& eta) { return intercept_term() + eta + intercept_term(); }),
              code::not_identified,
              "parameter `sigma`: the constant enters more than once, in `intercept`, `intercept` of `eta`, `intercept`. Keep "
              "one of them; a factor beside a constant takes the coding `treatment` or `sum`");
}

TEST_CASE("validate constants: a value read twice in one equation") {
  check_error(reading(line(), itself, [](const auto& eta) { return eta + eta; }), code::not_identified,
              "parameter `sigma`: it reads the value `eta` twice. Read it once; a multiple of it is a formula");
}
