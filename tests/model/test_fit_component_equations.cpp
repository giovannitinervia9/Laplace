// fit() on laws with components: shared coefficients across components, a base constant with a difference, and a free first state.
#include "../../src/model/fit_setup.hpp"
#include "fit_common.hpp"

#include <laplace/model/plain_lowering.hpp>
#include <laplace/model/validate.hpp>

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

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

lm::start_value start(const std::string& equation, double value) { return {equation, "intercept", "intercept", value}; }

std::size_t place_of(const lm::lowered_model& low, const std::string& equation) {
  const auto at = std::ranges::find(low.coordinates, equation, &lm::lowered_coordinate::equation);
  REQUIRE(at != low.coordinates.end());
  return static_cast<std::size_t>(at - low.coordinates.begin());
}

lm::data_table shared_slope_data(bool with_x) {
  et::rng r(61);
  numbers y, x;
  for (int i = 0; i < 400; ++i) {
    const double xi = 2.0 * r.unif() - 1.0;
    const double a = r.unif() < 0.4 ? 0.3 : 2.0;
    x.push_back(xi);
    y.push_back(poisson(r, std::exp(a + 0.5 * xi)));
  }
  lm::data_table t;
  t.add_column("count", std::move(y));
  if (with_x) t.add_column("x", std::move(x));
  return t;
}

}  // namespace

TEST_CASE("fit: a mixture of two Poisson laws with a shared slope") {
  const lm::data_table t = shared_slope_data(true);
  lm::model_description m;
  m.response("count", lm::named_distrib("poisson").mixture(2));
  const auto slope = m.value("slope", lm::linear_term("x"));
  m.parameter("mu").component(1) = lm::intercept_term() + slope;
  m.parameter("mu").component(2) = lm::intercept_term() + slope;

  const lm::fitted_model f = lm::fit(m, t);
  const lm::fitted_model g = lm::fit(m, t, {.starts = {start("mu[1]", 0.3), start("mu[2]", 2.0)}});
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  CAPTURE(g.certificate().reason);
  CHECK(g.certificate().state == lm::certificate_state::converged);

  const auto& ct = f.coefficient_table();
  std::vector<std::size_t> x_rows;
  for (std::size_t i = 0; i < ct.row_count(); ++i)
    if (ct.text("label")[i] == "x") x_rows.push_back(i);
  REQUIRE(x_rows.size() == 1);
  CHECK(std::fabs(ct.numbers("estimate")[x_rows[0]] - 0.5) < 0.2);
  CHECK(coefficient(f, "mu[1]", "intercept") < coefficient(f, "mu[2]", "intercept"));
  check_close("criterion", f.criterion().value, g.criterion().value, 1e-9);
}

TEST_CASE("fit: the constant of a component beside a shared one is the difference of the two") {
  const lm::data_table t = shared_slope_data(false);
  const lm::distrib_description law = lm::named_distrib("poisson").mixture(2);
  lm::model_description m;
  m.response("count", law);
  const auto base = m.value("base", lm::intercept_term());
  m.parameter("mu").component(1) = base;
  m.parameter("mu").component(2) = base + lm::intercept_term();
  // both components start from the same mean, which no search can leave
  CHECK(error_of([&] { lm::fit(m, t); }).code() == lm::model_error_code::missing_statement);

  const lm::fitted_model f = lm::fit(m, t, {.starts = {start("base", 0.3), start("mu[2]", 1.7)}});
  const lm::fitted_model g = lm::fit(two_means(law), t, {.starts = {start("mu[1]", 0.3), start("mu[2]", 2.0)}});
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  check_close("criterion", f.criterion().value, g.criterion().value, 1e-9);
  check_close("second mean", coefficient(f, "base", "intercept") + coefficient(f, "mu[2]", "intercept"),
              coefficient(g, "mu[2]", "intercept"), 1e-6);
}

#ifdef LAPLACE_TEST_HAS_GAUSSIAN_MIXTURE
TEST_CASE("fit: two spreads around one mean start from the mean of both shares, the narrow component first") {
  et::rng r(66);
  numbers y;
  for (int i = 0; i < 400; ++i) y.push_back(1.0 + r.norm() * (r.unif() < 0.6 ? 0.5 : 3.0));
  lm::data_table s;
  s.add_column("y", std::move(y));
  lm::model_description spreads;
  spreads.response("y", lm::named_distrib("gaussian1").mixture(2));
  spreads.parameter("mu") = lm::intercept_term();
  spreads.parameter("sigma").per_component() = lm::intercept_term();
  const lm::lowered_model low =
      lm::lower_plain_model(spreads, s, lm::validate(spreads, s, lm::missing_rule::refuse));
  const auto starts = lm::detail_fit::component_start_values(s, low, lm::find_compiled_form(low.law).form, {});
  REQUIRE(starts.size() == 1);
  const auto at = [&](const char* e) { return starts[0][place_of(low, e)]; };
  CHECK(std::fabs(at("mu") - 1.0) < 0.3);
  CHECK(at("sigma[1]") < at("sigma[2]") - 1.0);
}
#endif

TEST_CASE("fit: two hidden states with a free first state") {
  et::rng r(62);
  numbers y, time;
  std::vector<int> s;
  labels names;
  for (int k = 0; k < 60; ++k) {
    names.push_back("s" + std::to_string(k));
    int state = r.unif() < 0.7 ? 0 : 1;
    for (int i = 0; i < 8; ++i) {
      if (i > 0 && r.unif() < (state == 0 ? 0.2 : 0.3)) state = 1 - state;
      y.push_back(poisson(r, state == 0 ? 1.0 : 7.0));
      time.push_back(static_cast<double>(i));
      s.push_back(k);
    }
  }
  lm::data_table t;
  t.add_column("count", std::move(y));
  t.add_column("time", std::move(time));
  t.add_factor("s", std::move(s), std::move(names));

  const lm::model_description m =
      two_means(lm::named_distrib("poisson").hidden_states(2, {.order = "time", .series = "s", .initial = lm::free_initial()}));
  const lm::fitted_model f = lm::fit(m, t);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);

  const double p1 = constant(f, "initial_state[1]");
  const double p2 = constant(f, "initial_state[2]");
  check_close("initial state probabilities sum to 1", p1 + p2, 1.0, 1e-15);
  const double c = coefficient(f, "initial_state[1]", "intercept");
  const double se_c = coefficient(f, "initial_state[1]", "intercept", "standard_error");
  check_close("initial_state[1] from log-ratio", p1, 1.0 / (1.0 + std::exp(-c)), 1e-12);
  const double expected_se = p1 * (1.0 - p1) * se_c;
  check_close("initial_state[1] error", constant(f, "initial_state[1]", "standard_error"), expected_se, 1e-12);
  check_close("initial_state[2] error", constant(f, "initial_state[2]", "standard_error"), expected_se, 1e-12);
  CHECK(std::fabs(p1 - 0.7) < 0.25);

  const lm::model_description uniform =
      two_means(lm::named_distrib("poisson").hidden_states(2, {.order = "time", .series = "s"}));
  const lm::fitted_model fu = lm::fit(uniform, t);
  CAPTURE(fu.certificate().reason);
  CHECK(fu.certificate().state == lm::certificate_state::converged);
  for (const std::string& name : fu.constant_parameter_table().text("parameter"))
    CHECK(!name.starts_with("initial_state"));
  for (const std::string& eq : fu.coefficient_table().text("equation")) CHECK(!eq.starts_with("initial_state"));
}
