// search_stalled_recursion() and fit() on score-driven recursions whose outer Newton search stalls.
#include "recursion_equation_data.hpp"

#include "../../src/model/fit_setup.hpp"
#include "without_formula.hpp"

#include <laplace/model/block_penalties.hpp>
#include <laplace/model/model_plan.hpp>
#include <laplace/model/penalty_lowering.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;

namespace {

namespace df = laplace::model::detail_fit;

lm::model_term one() { return lm::intercept_term().role(lm::on_criterion); }

lo::newton_optimizer<> newton_with(double tolerance) {
  lo::newton_optimizer<> opt;
  opt.stop_rule.tolerance = tolerance;
  return opt;
}

struct sample {
  numbers y, day, x;
  std::vector<int> g;
  lm::data_table table;

  sample() = default;
  sample(const sample&) = delete;
  sample& operator=(const sample&) = delete;
};

// 20 series of 60 counts, one past state, whose persistence differs between the series
struct small_sample : sample {
  explicit small_sample(int seed) {
    et::rng r(static_cast<std::uint64_t>(seed));
    labels names;
    for (int s = 0; s < 20; ++s) {
      names.push_back("s" + std::to_string(s));
      const double xi = std::tanh(0.4 + 0.3 * r.norm());
      double state = 0.0;
      for (int t = 0; t < 60; ++t) {
        x.push_back(r.norm());
        const double m = std::exp(0.8 + state);
        y.push_back(fit_test::detail::poisson_draw(r, m));
        state = xi * state + 0.25 * (y.back() - m);
        day.push_back(static_cast<double>(t + 1));
        g.push_back(s);
      }
    }
    table.add_column("y", y);
    table.add_column("day", day);
    table.add_factor("g", g, names);
  }
};

struct count_sample : sample {
  count_sample() {
    et::rng r(16);
    labels names;
    for (int s = 0; s < 30; ++s) {
      names.push_back("s" + std::to_string(s));
      const double x2 = std::tanh(0.2);
      const double x1 = std::tanh(0.4 + 0.25 * r.norm()) * (1.0 - x2);
      double s1 = 0.0, s2 = 0.0, sc = 0.0;
      for (int i = 0; i < 150; ++i) {
        const double st = i ? 0.25 * sc + x1 * s1 + x2 * s2 : 0.0;
        const double m = std::exp(0.8 + st);
        const double yi = fit_test::detail::poisson_draw(r, m);
        sc = yi - m;
        s2 = s1;
        s1 = st;
        y.push_back(yi);
        day.push_back(static_cast<double>(i + 1));
        g.push_back(s);
      }
    }
    table.add_column("y", y);
    table.add_column("day", day);
    table.add_factor("g", g, names);
  }
};

lm::model_description count_model(int past_states) {
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu") =
      one() + lm::score_driven_term({.order = "day", .series = "g", .state_lags = past_states})
                  .coefficient("kappa[1]", one())
                  .coefficient("xi[1]", one() + lm::random_term("g"));
  return m;
}

struct stalled_fit {
  df::fit_setup setup;
  lo::newton_optimizer<> inner;
  lo::newton_optimizer<> outer;
  le::law_criterion criterion;
  le::marginal_fit_report report;

  stalled_fit(const lm::model_description& m, const lm::data_table& d)
      : setup(df::prepare_fit(m, d, lm::check(m, d, {}), {})),
        inner(newton_with(1e-12)),
        outer(newton_with(1e-9)),
        criterion(setup.model, lm::make_lowered_penalty_terms(setup.penalties, 0),
                  lm::lowered_outer_hyperparameters(setup.penalties), setup.on_criterion,
                  std::vector<int>{}, setup.starts.front(), inner) {
    numbers u0;
    double lowest = std::numeric_limits<double>::infinity();
    for (const auto& x : setup.starts) {
      numbers u = setup.hyper_start;
      for (const int j : setup.on_criterion) u.push_back(x[static_cast<std::size_t>(j)]);
      const double v = criterion.value(vector_of(u));
      if (v < lowest || u0.empty()) {
        lowest = v;
        u0 = std::move(u);
      }
    }
    report = le::fit_marginal(criterion, vector_of(u0), outer);
  }
  stalled_fit(const stalled_fit&) = delete;
  stalled_fit& operator=(const stalled_fit&) = delete;
};

le::marginal_fit_report copy_report(const le::marginal_fit_report& r) {
  le::marginal_fit_report c = r;
  c.optimizer.point = lo::optimizer_vector("copy_point", r.optimizer.point.extent(0));
  Kokkos::deep_copy(c.optimizer.point, r.optimizer.point);
  c.optimizer.gradient = lo::optimizer_vector("copy_gradient", r.optimizer.gradient.extent(0));
  Kokkos::deep_copy(c.optimizer.gradient, r.optimizer.gradient);
  return c;
}

void check_same(const le::marginal_fit_report& a, const le::marginal_fit_report& b) {
  CHECK(a.optimizer.value == b.optimizer.value);
  CHECK(a.optimizer.status == b.optimizer.status);
  CHECK(a.optimizer.iterations == b.optimizer.iterations);
  REQUIRE(a.optimizer.point.extent(0) == b.optimizer.point.extent(0));
  for (std::size_t j = 0; j < a.optimizer.point.extent(0); ++j) CHECK(a.optimizer.point(j) == b.optimizer.point(j));
  REQUIRE(a.optimizer.gradient.extent(0) == b.optimizer.gradient.extent(0));
  for (std::size_t j = 0; j < a.optimizer.gradient.extent(0); ++j)
    CHECK(a.optimizer.gradient(j) == b.optimizer.gradient(j));
  CHECK(a.inner_point_at_optimum == b.inner_point_at_optimum);
  CHECK(a.outer_hessian == b.outer_hessian);
}

}  // namespace

TEST_CASE("fit: a stalled search on a recursion goes on from the mode of its point") {
  const small_sample d(64);
  stalled_fit s(count_model(1), d.table);
  REQUIRE(s.report.optimizer.status == lo::optimizer_status::stalled);
  check_close("stalled criterion value", s.report.optimizer.value, 2276.79316, 1e-8);

  le::marginal_fit_report r = copy_report(s.report);
  REQUIRE(le::search_stalled_recursion(r, s.criterion, s.outer));
  CHECK(lo::optimizer_succeeded(r.optimizer.status));
  check_close("criterion value after stalled search", r.optimizer.value, 2272.086431, 1e-8);
  CHECK(r.optimizer.iterations > s.report.optimizer.iterations);
  CHECK_FALSE(r.criterion_at_optimum);
  for (std::size_t j = 0; j < r.optimizer.gradient.extent(0); ++j) {
    CAPTURE(j);
    CHECK(std::fabs(r.optimizer.gradient(j)) <= 1e-3);
  }
  CHECK(s.criterion.recursion_starts());
  check_close("value at reported mode", s.criterion.value_at_mode(r.optimizer.point, r.inner_point_at_optimum),
              r.optimizer.value, 1e-9);

  const le::marginal_fit_report before = copy_report(r);
  const long inner_fits_before = s.criterion.counts().inner_fits;
  CHECK_FALSE(le::search_stalled_recursion(r, s.criterion, s.outer));
  check_same(r, before);
  CHECK(s.criterion.counts().inner_fits == inner_fits_before);
}

TEST_CASE("fit: a fit that stalled reaches the same optimum as from a smaller standard deviation") {
  const small_sample d(64);
  const lm::model_description m = count_model(1);
  const lm::fitted_model f = lm::fit(m, d.table, {.inner_tolerance = 1e-12, .outer_tolerance = 1e-9});
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  check_close("fitted criterion value", f.criterion().value, 2272.086431, 1e-8);

  std::vector<lm::start_value> starts;
  for (lm::start_value v : lm::start_from(f)) {
    if (v.term.starts_with("random(")) {
      v.value = 0.1;
      starts.push_back(std::move(v));
    }
  }
  REQUIRE_FALSE(starts.empty());
  const lm::fitted_model from_small =
      lm::fit(m, d.table, {.inner_tolerance = 1e-12, .outer_tolerance = 1e-9, .starts = std::move(starts)});
  CAPTURE(from_small.certificate().reason);
  REQUIRE(from_small.certificate().state == lm::certificate_state::converged);
  check_close("criterion from smaller standard deviation", f.criterion().value, from_small.criterion().value, 1e-8);
}

TEST_CASE("fit: a search that ends above the value already found is not taken" * doctest::test_suite("slow") * doctest::skip(without_formula)) {
  const count_sample d;
  stalled_fit s(count_model(2), d.table);
  REQUIRE(s.report.optimizer.status == lo::optimizer_status::stalled);
  check_close("stalled criterion value", s.report.optimizer.value, 8023.826745, 1e-8);

  // The search converges at 8079.816, at another mode of the effects, above the value already found.
  le::marginal_fit_report r = copy_report(s.report);
  CHECK_FALSE(le::search_stalled_recursion(r, s.criterion, s.outer));
  check_same(r, s.report);
}

TEST_CASE("fit: a stop asked during the search that follows a stall") {
  const small_sample d(64);
  stalled_fit s(count_model(1), d.table);
  REQUIRE(s.report.optimizer.status == lo::optimizer_status::stalled);

  le::marginal_fit_report r = copy_report(s.report);
  lo::newton_optimizer<> stop_outer = s.outer;
  int calls = 0;
  stop_outer.trace = [&](const lo::optimizer_trace_point&) {
    ++calls;
    return lo::optimizer_request::stop;
  };
  CHECK_FALSE(le::search_stalled_recursion(r, s.criterion, stop_outer));
  CHECK(calls == 1);
  CHECK(r.optimizer.status == lo::optimizer_status::stopped_by_request);
  CHECK(r.optimizer.value == s.report.optimizer.value);
  REQUIRE(r.optimizer.point.extent(0) == s.report.optimizer.point.extent(0));
  for (std::size_t j = 0; j < r.optimizer.point.extent(0); ++j)
    CHECK(r.optimizer.point(j) == s.report.optimizer.point(j));
  CHECK(r.inner_point_at_optimum == s.report.inner_point_at_optimum);
  CHECK_FALSE(s.criterion.stop_requested());
}
