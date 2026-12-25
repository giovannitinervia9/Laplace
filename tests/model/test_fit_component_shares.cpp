// Probabilities of component weights and hidden-state moves in constant_parameter_table().
#include "../../src/model/fit_setup.hpp"
#include "fit_common.hpp"

#include <algorithm>
#include <cmath>
#include <string>

using namespace fit_test;

namespace {

double poisson(et::rng& r, double mean) {
  double k = 0.0, p = r.unif();
  for (const double limit = std::exp(-mean); p > limit; p *= r.unif()) k += 1.0;
  return k;
}

lm::model_description two_means(const lm::distrib_description& law) {
  lm::model_description m;
  m.response("count", law);
  m.parameter("mu").per_component() = lm::intercept_term();
  return m;
}

lm::data_table mixture_data() {
  et::rng r(51);
  numbers y;
  for (int i = 0; i < 400; ++i) y.push_back(poisson(r, r.unif() < 0.4 ? 1.5 : 8.0));
  lm::data_table t;
  t.add_column("count", std::move(y));
  return t;
}

lm::data_table hidden_state_data() {
  et::rng r(53);
  numbers y, time;
  int state = 0;
  for (int i = 0; i < 500; ++i) {
    if (r.unif() < (state == 0 ? 0.1 : 0.3)) state = 1 - state;
    y.push_back(poisson(r, state == 0 ? 1.0 : 7.0)), time.push_back(i);
  }
  lm::data_table t;
  t.add_column("count", std::move(y));
  t.add_column("time", std::move(time));
  return t;
}

void check_two_shares(const lm::fitted_model& f, const std::string& first, const std::string& second,
                      const std::string& coef_equation) {
  const double p1 = constant(f, first), p2 = constant(f, second);
  check_close("shares sum to 1", p1 + p2, 1.0, 1e-15);
  const double c = coefficient(f, coef_equation, "intercept");
  const double se_c = coefficient(f, coef_equation, "intercept", "standard_error");
  check_close("share from log-ratio", p1, 1.0 / (1.0 + std::exp(-c)), 1e-12);
  const double expected_se = p1 * (1.0 - p1) * se_c;
  check_close("first share error", constant(f, first, "standard_error"), expected_se, 1e-12);
  check_close("second share error", constant(f, second, "standard_error"), expected_se, 1e-12);
}

}  // namespace

TEST_CASE("fit: probabilities_of_ratios matches multinomial closed form and handles large ratios") {
  const numbers counts{30.0, 50.0, 20.0};
  const double N = 100.0;
  const numbers ratios{std::log(counts[0] / counts[2]), std::log(counts[1] / counts[2])};
  const numbers cov{1.0 / counts[0] + 1.0 / counts[2], 1.0 / counts[2],
                    1.0 / counts[2], 1.0 / counts[1] + 1.0 / counts[2]};
  const auto est = lm::detail_fit::probabilities_of_ratios(ratios, cov);
  REQUIRE(est.value.size() == 3);
  REQUIRE(est.error.size() == 3);
  for (std::size_t k = 0; k < 3; ++k) {
    const double p = counts[k] / N;
    check_close("multinomial p[" + std::to_string(k) + "]", est.value[k], p, 1e-14);
    check_close("multinomial se[" + std::to_string(k) + "]", est.error[k], std::sqrt(p * (1.0 - p) / N), 1e-14);
  }

  const auto large = lm::detail_fit::probabilities_of_ratios({800.0, 0.0}, {1.0, 0.0, 0.0, 1.0});
  REQUIRE(large.value.size() == 3);
  check_close("large p[0]", large.value[0], 1.0, 1e-15);
  check_close("large p[1]", large.value[1], 0.0, 1e-15);
  check_close("large p[2]", large.value[2], 0.0, 1e-15);
  for (std::size_t k = 0; k < 3; ++k) {
    CHECK(std::isfinite(large.value[k]));
    CHECK(std::isfinite(large.error[k]));
  }
}

TEST_CASE("fit: mixture weights in constant_parameter_table") {
  const lm::fitted_model f = lm::fit(two_means(lm::named_distrib("poisson").mixture(2)), mixture_data());
  CHECK(f.certificate().state == lm::certificate_state::converged);
  check_two_shares(f, "component_weight[1]", "component_weight[2]", "component_weight[1]");
}

TEST_CASE("fit: hidden-state moves in constant_parameter_table") {
  const lm::fitted_model f =
      lm::fit(two_means(lm::named_distrib("poisson").hidden_states(2, {.order = "time"})), hidden_state_data());
  CHECK(f.certificate().state == lm::certificate_state::converged);
  check_two_shares(f, "transition[1, 2]", "transition[1, 1]", "transition[1, 2]");
  check_two_shares(f, "transition[2, 1]", "transition[2, 2]", "transition[2, 1]");
}

TEST_CASE("fit: mixture weights on the penalized-likelihood route") {
  lm::model_description m = two_means(lm::named_distrib("poisson").mixture(2));
  m.component_weight(1) = lm::intercept_term().role(lm::integrated);
  const lm::fitted_model f = lm::fit(m, mixture_data());
  CHECK(f.plan().route == lm::fit_route::penalized_likelihood);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  check_two_shares(f, "component_weight[1]", "component_weight[2]", "component_weight[1]");
}

TEST_CASE("fit: non-constant component weight is absent from constant_parameter_table") {
  et::rng r(55);
  lm::data_table t = mixture_data();
  numbers x;
  for (std::int64_t i = 0; i < t.rows(); ++i) x.push_back(2.0 * r.unif() - 1.0);
  t.add_column("x", std::move(x));
  lm::model_description m = two_means(lm::named_distrib("poisson").mixture(2));
  m.component_weight(1) = lm::intercept_term() + lm::linear_term("x");
  const lm::fitted_model f = lm::fit(m, t);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  const auto& names = f.constant_parameter_table().text("parameter");
  CHECK(std::ranges::find(names, "component_weight[1]") == names.end());
}
