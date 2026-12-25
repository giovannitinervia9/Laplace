// Equations of hyperparameters: what is refused, with the whole message, by lower_penalties() and by check().
#include "equation_common.hpp"
#include "plan_common.hpp"

using namespace equation_test;

namespace {

void both_refuse(const lm::model_description& m, code expected, const std::string& text,
                 std::size_t others = 0) {
  const lm::data_table data = small_table();
  CAPTURE(text);
  check_penalties_refused(m, expected, text, data);
  const std::vector<std::string> found = plan_test::refusals(m, data);
  CHECK(std::ranges::count(found, std::to_string(static_cast<int>(expected)) + ": " + text) == 1);
  CHECK(found.size() == others + 1);
}

lm::term_sum line() { return lm::intercept_term() + lm::linear_term("of_g"); }

lm::model_description own_laws(const std::function<void(lm::block_handle&)>& say) {
  lm::model_description d;
  auto u = d.effects("u", {.by = "g"});
  u.coordinate("level", lm::named_distrib("gaussian1").hold("sigma", 1.0));
  u.coordinate("slope", lm::named_distrib("gaussian1"));
  say(u);
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = lm::intercept_term() + u["level"] + u["slope"] * lm::column("x");
  return d;
}

}  // namespace

TEST_CASE("hyperparameter equations: refused names, laws and levels") {
  both_refuse(own_laws([](auto& u) { u.hyper("level.sigma") = line(); }), code::contradictory_statement,
              "block `u`: its hyperparameter `level.sigma` has a setting in the law and an equation");
  both_refuse(own_laws([](auto& u) { u.hyper("sigma") = line(); }), code::unknown_name,
              "block `u`: it has no hyperparameter `sigma`: each coordinate has a law, and its hyperparameters have the name of "
              "the coordinate in front, as in `level.sigma`");
  both_refuse(own_laws([](auto& u) { u.hyper("slope.mu") = line(); }), code::not_applicable,
              "block `u`: `mu` of `gaussian1` is the location of a block of coefficients, which can only be held. Put what is "
              "common to the coefficients in the equation");
  both_refuse(with_block([](auto& u) { u.hyper("tau") = line(); }), code::unknown_name,
              "block `u`: `mvgaussian` has no parameter `tau`; its parameters are `mu`, `1.mu`, `sd`, `sd[1]`");
  both_refuse(with_block([](auto& u) {
                u.across_levels(lm::ar1_correlation(), {.order = "of_g"});
                u.hyper("sd") = line();
              }),
              code::unsupported_combination,
              "block `u`: one copy of its law spans the levels, so its hyperparameter `sd` cannot change with the level. "
              "Estimate it or hold it",
              1);  // check() refuses the dependence across the levels on the marginal criterion as well
}

TEST_CASE("hyperparameter equations: refused coefficients") {
  lm::model_description d;
  const auto eta = d.value("eta", lm::linear_term("of_g"));
  auto u = d.effects("u", {.by = "g", .size = 1});
  u.hyper("sd") = lm::intercept_term() + eta;
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = lm::intercept_term() + eta + u[1];
  both_refuse(d, code::unsupported_combination,
              "block `u`: the equation of `sd[1]` reads the value `eta`, which an equation of the model reads too: its "
              "coefficients would be on the criterion and in the predictors at once. Declare another value with the same "
              "terms");
  both_refuse(with_block([](auto& u) { u.hyper("sd") = lm::term_sum(lm::linear_term("of_g").role(lm::integrated)); }),
              code::not_applicable,
              "block `u`: the equation of `sd[1]`, term `linear(of_g)`: its coefficients are on the criterion and cannot be "
              "integrated");

  check_penalties_refused(
      with_block([](auto& u) { u.hyper("sd") = lm::intercept_term() + lm::linear_term("of_g").hold("size", 1.0); }),
      code::unknown_name,
      "block `u`: the equation of `sd[1]`, term `linear(of_g)`: it has no coefficient `size`; its coefficients are `of_g`");
}
