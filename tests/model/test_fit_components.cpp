// fit() on laws with components, on the marginal criterion and from starts that the user gives: against the engine run by hand on the rows of the lowering.
#include "../../src/model/fitted_model_data.hpp"
#include "fit_common.hpp"

#include <laplace/model/plain_lowering.hpp>
#include <laplace/model/validate.hpp>

#include <numeric>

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

// the coordinates of the equation, one
int place_of(const lm::lowered_model& low, const std::string& equation) {
  const auto at = std::ranges::find(low.coordinates, equation, &lm::lowered_coordinate::equation);
  REQUIRE(at != low.coordinates.end());
  return static_cast<int>(at - low.coordinates.begin());
}

// fit() from the two constants `a` and `b`, and the engine by hand from the same point
lm::fitted_model compare(const lm::model_description& m, const lm::data_table& t, double a, double b,
                         const labels& on_criterion) {
  const auto low = lm::lower_plain_model(m, t, lm::validate(m, t, lm::missing_rule::refuse));
  numbers x(low.coordinates.size(), 0.0);
  x[static_cast<std::size_t>(place_of(low, "mu[1]"))] = a;
  x[static_cast<std::size_t>(place_of(low, "mu[2]"))] = b;
  std::vector<int> outer, held;
  for (const std::string& e : on_criterion) outer.push_back(place_of(low, e));
  std::ranges::sort(outer);
  for (const lm::held_coordinate& h : low.held) held.push_back(h.coordinate);
  const hand_fit h(with_compiled_law(low.spec, low.law), {}, {}, outer, held, x);

  const lm::fitted_model f =
      lm::fit(m, t, {.method = lm::fit_method::marginal_laplace, .starts = {start("mu[1]", a), start("mu[2]", b)}});
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  check_close("criterion", f.criterion().value, h.report.optimizer.value, 1e-12);
  for (const labels& equations : {labels{"mu[1]", "mu[2]"}, on_criterion})
    for (const std::string& e : equations) {
      const int j = place_of(low, e);
      const double sign = low.coordinates[static_cast<std::size_t>(j)].negated ? -1.0 : 1.0;
      check_close("coefficient of " + e, coefficient(f, e, "intercept"), sign * h.x(static_cast<std::size_t>(j)), 1e-9);
      CHECK(coefficient(f, e, "intercept", "standard_error") > 0.0);
    }
  CHECK(f.coefficient_table().row_count() == 2 + on_criterion.size());
  check_close("mean of a component", constant(f, "mu[2]"), std::exp(coefficient(f, "mu[2]", "intercept")), 1e-14);
  CHECK(f.row_table().numbers("mu[1]").at(0) < f.row_table().numbers("mu[2]").at(0));
  return f;
}

double sum(const numbers& v) { return std::accumulate(v.begin(), v.end(), 0.0); }

}  // namespace

TEST_CASE("fit: a mixture of two Poisson laws, from the user's starts") {
  et::rng r(51);
  numbers y;
  for (int i = 0; i < 400; ++i) y.push_back(poisson(r, r.unif() < 0.4 ? 1.5 : 8.0));
  lm::data_table t;
  t.add_column("count", y);
  const auto f = compare(two_means(lm::named_distrib("poisson").mixture(2)), t, 0.0, 2.0, {"component_weight[1]"});
  check_close("sum of the log-densities", sum(f.row_table().numbers("log_density")), f.conditional_log_likelihood(), 1e-12);
  CHECK(std::fabs(constant(f, "mu[1]") - 1.5) < 0.5);
  CHECK(std::fabs(constant(f, "mu[2]") - 8.0) < 1.0);
  CHECK(std::fabs(coefficient(f, "component_weight[1]", "intercept") - std::log(0.4 / 0.6)) < 0.6);
}

TEST_CASE("fit: two latent classes without effects of their grouping") {
  et::rng r(52);
  numbers y;
  std::vector<int> g;
  labels names;
  for (int k = 0; k < 40; ++k) {
    names.push_back("g" + std::to_string(k));
    const double mean = r.unif() < 0.5 ? 2.0 : 5.0;
    for (int i = 0; i < 6; ++i) y.push_back(poisson(r, mean)), g.push_back(k);
  }
  lm::data_table t;
  t.add_column("count", y);
  t.add_factor("g", g, names);
  const auto m = two_means(lm::named_distrib("poisson").latent_classes(2, {.by = "g"}));
  const auto f = compare(m, t, 0.5, 1.8, {"component_weight[1]"});
  const auto low = lm::lower_plain_model(m, t, lm::validate(m, t, lm::missing_rule::refuse));
  REQUIRE(low.coordinates.size() == 3);

  // the same model with one coordinate for each level, which no row reads and which is held at 0
  le::row_model_spec wide = low.spec;
  REQUIRE(wide.group_width == 0);
  wide.group_width = 1;
  numbers x(43, 0.0);
  x[static_cast<std::size_t>(place_of(low, "mu[1]"))] = 0.5;
  x[static_cast<std::size_t>(place_of(low, "mu[2]"))] = 1.8;
  std::vector<int> held(40);
  std::iota(held.begin(), held.end(), 3);
  const hand_fit h(with_compiled_law(wide, low.law), {}, {}, {place_of(low, "component_weight[1]")}, held, x);
  check_close("criterion with coordinates that no row reads", f.criterion().value, h.report.optimizer.value, 1e-12);
  for (const std::string& e : labels{"mu[1]", "mu[2]", "component_weight[1]"})
    check_close("coefficient of " + e, coefficient(f, e, "intercept"), h.x(static_cast<std::size_t>(place_of(low, e))), 1e-9);
  CHECK(std::fabs(constant(f, "mu[1]") - 2.0) < 0.6);
  CHECK(std::fabs(constant(f, "mu[2]") - 5.0) < 0.8);
}

TEST_CASE("fit: two hidden states, whose moves have the sign of the description") {
  et::rng r(53);
  numbers y, time;
  int state = 0;
  for (int i = 0; i < 500; ++i) {
    if (r.unif() < (state == 0 ? 0.1 : 0.3)) state = 1 - state;
    y.push_back(poisson(r, state == 0 ? 1.0 : 7.0)), time.push_back(i);
  }
  lm::data_table t;
  t.add_column("count", y);
  t.add_column("time", time);
  const auto m = two_means(lm::named_distrib("poisson").hidden_states(2, {.order = "time"}));
  const auto f = compare(m, t, 0.0, 2.0, {"transition[1, 2]", "transition[2, 1]"});
  check_close("sum of the log-densities", sum(f.row_table().numbers("log_density")), f.conditional_log_likelihood(), 1e-12);
  CHECK(std::fabs(coefficient(f, "transition[1, 2]", "intercept") - std::log(0.1 / 0.9)) < 0.7);
  CHECK(std::fabs(coefficient(f, "transition[2, 1]", "intercept") - std::log(0.3 / 0.7)) < 0.7);

  // a start of a move has the sign of the description too
  const lm::fitted_model again = lm::fit(m, t, {.method = lm::fit_method::marginal_laplace, .starts = lm::start_from(f)});
  CHECK(again.certificate().criterion_search->iterations <= 1);
  check_close("criterion from its own estimates", again.criterion().value, f.criterion().value, 1e-9);
}

TEST_CASE("fit: components that start equal are refused") {
  lm::data_table t;
  t.add_column("count", numbers{0, 1, 7, 9, 1, 0, 8, 6, 2, 10});
  const auto m = two_means(lm::named_distrib("poisson").mixture(2));
  const auto equal = error_of([&] { lm::fit(m, t, {.starts = {start("mu[1]", 1.0), start("mu[2]", 1.0)}}); });
  CHECK(equal.code() == code::missing_statement);
  CHECK(std::string(equal.what()).find("components 1 and 2") != std::string::npos);
}

TEST_CASE("fit: components that read one value in different ways are not equal") {
  lm::data_table t;
  const numbers count{0, 1, 7, 9, 1, 0, 8, 6, 2, 10, 2, 7}, time{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  t.add_column("count", count);
  t.add_column("time", time);
  const lm::fit_options options{.method = lm::fit_method::penalized_likelihood, .starts = {start("c", 2.0)}};
  for (const bool chain : {false, true}) {
    CAPTURE(chain);
    // the means exp(c) and c; with `alike`, exp(c) for both
    const auto model = [&](bool alike) {
      lm::model_description m;
      m.response("count", chain ? lm::named_distrib("poisson").hidden_states(2, {.order = "time"}) : lm::named_distrib("poisson").mixture(2));
      const auto c = m.value("c", lm::intercept_term());
      m.parameter("mu").component(1) = c;
      m.parameter("mu").component(2) = c;
      if (!alike) m.parameter("mu").component(2).link(lm::identity_map());
      return m;
    };
    const lm::fitted_model f = lm::fit(model(false), t, options);
    CHECK(f.certificate().state == lm::certificate_state::converged);
    const lm::result_table means = f.fitted_value_table();
    const double c = coefficient(f, "c", "intercept");
    check_close("first mean", means.numbers("mu[1]")[0], std::exp(c), 1e-14);
    check_close("second mean", means.numbers("mu[2]")[0], c, 1e-14);

    const auto equal = error_of([&] { lm::fit(model(true), t, options); });
    CHECK(equal.code() == code::missing_statement);
    CHECK(std::string(equal.what()).find("components 1 and 2") != std::string::npos);
  }
}

TEST_CASE("fit: components that differ in an offset are not equal") {
  lm::data_table t;
  const numbers count{0, 1, 7, 9, 1, 0, 8, 6, 2, 10, 2, 7}, shift(12, 1.5);
  t.add_column("count", count);
  t.add_column("shift", shift);
  lm::model_description m;
  m.response("count", lm::named_distrib("poisson").mixture(2));
  const auto c = m.value("c", lm::intercept_term());
  m.parameter("mu").component(1) = c;
  m.parameter("mu").component(2) = c + lm::offset_term("shift");
  const lm::fitted_model f = lm::fit(m, t, {.method = lm::fit_method::penalized_likelihood, .starts = {start("c", 0.5)}});
  CHECK(f.certificate().state == lm::certificate_state::converged);
}
