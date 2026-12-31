// Predicted inner-fit starts and trial refusal in laplace_marginal_criterion (engine/marginal_criterion.hpp): a search
// refuses points that would start too far, value() outside a search is unaffected, refused points are not cached, a
// throwing callback leaves refusal off, and models with nothing integrated add no passes. Host code: the kernels are
// launched by the library's functions.

#include <laplace/distrib/laplace1.hpp>

#include "stop_request_checks.hpp"

namespace {

namespace ld = laplace::distrib;
using namespace stop_request_test;
using criterion = le::laplace_marginal_criterion<le::distrib_list<ld::gaussian1_distrib>>;
// fit_marginal() refuses points only through this concept: a renamed member would switch the refusal off silently
static_assert(le::detail_marginal_fit::has_trial_refusal<criterion>);

le::row_model_spec scale_spec(int sample) {
  rng r(900 + sample);
  const int n = 1000;
  std::vector<std::vector<double>> x(7, std::vector<double>(n, 1.0));
  std::vector<double> y(n);
  for (int i = 0; i < n; ++i) {
    for (int k = 1; k < 7; ++k) x[k][i] = r.norm();
    y[i] = 1.0 + 4.0 * x[1][i] + std::exp(-2.0 + 0.9 * x[1][i] - 0.6 * x[4][i]) * r.norm();
  }
  le::row_model_spec q;
  q.n_predictors = 2, q.n_global = 9, q.y = y;
  q.design = {le::design_column(0, x[0], 0), le::design_column(0, x[1], 1)};
  for (int k = 0; k < 7; ++k) q.design.push_back(le::design_column(1, x[k], 2 + k));
  q.nodes = {link_node(1)}, q.param_value = {0, 2};
  return q;
}

struct scale_model {
  le::row_model m;
  std::vector<le::penalty_term> pen;
  explicit scale_model(int sample)
      : m(le::build_row_model(scale_spec(sample), 2)),
        pen{univariate_prior(ld::gaussian1_distrib{}, 3, 6, 1, {-1}, {0.42})} {}
  criterion make() const { return criterion(m, pen, {}, {0, 1}, {}, std::vector<double>(9, 0.0)); }
};

const std::vector<double> u0 = {0.0, 0.0};

}  // namespace

TEST_CASE("predicted start: a search refuses the points that would start too far, and ends where it ended") {
  // the values of searches whose inner fits start from the previous mode
  constexpr double expected[6] = {-576.112964962, -573.015774877, -522.74445327,
                                  -562.845109761, -581.613012182, -509.01427932};
  constexpr long bound_steps = 400;
  constexpr double bound_value = 2e-6;
  long refused_sum = 0;
  long steps_sum = 0;
  long predicted_sum = 0;
  long solves_sum = 0;
  long passes_sum = 0;
  for (int sample = 1; sample <= 6; ++sample) {
    const scale_model sm(sample);
    auto c = sm.make();
    const auto r = le::fit_marginal(c, vec(u0));
    CHECK(lo::optimizer_succeeded(r.optimizer.status));
    CHECK(r.counts.inner_failures == 0);
    CHECK(r.counts.start_value_passes > 0);
    CHECK(r.counts.start_solves > 0);
    CHECK(r.counts.predicted_starts > 0);
    CHECK(std::abs(r.optimizer.value - expected[sample - 1]) <= bound_value);
    refused_sum += r.counts.refused_trials;
    steps_sum += r.counts.inner_iterations;
    predicted_sum += r.counts.predicted_starts;
    solves_sum += r.counts.start_solves;
    passes_sum += r.counts.start_value_passes;
  }
  MESSAGE("samples 1..6: inner_iterations ", steps_sum, ", refused_trials ", refused_sum, ", predicted_starts ",
          predicted_sum, ", start_solves ", solves_sum, ", start_value_passes ", passes_sum);
  CHECK(refused_sum > 0);
  CHECK(steps_sum <= bound_steps);
}

TEST_CASE("predicted start: the value far from a fit is that of a new criterion") {
  const scale_model sm(3);  // a sample whose search refuses a trial
  auto c = sm.make();
  const auto r = le::fit_marginal(c, vec(u0));
  REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
  REQUIRE(r.counts.refused_trials > 0);
  const long refused = c.counts().refused_trials;
  for (const std::vector<double>& u : {std::vector<double>{0.0, 0.0}, {5.0, -3.0}, {-20.0, 30.0}}) {
    const double v = c.value(vec(u));
    auto fresh = sm.make();
    const double w = fresh.value(vec(u));
    if (u[0] == 0.0 && u[1] == 0.0) REQUIRE(std::isfinite(w));
    if (std::isfinite(w)) {
      CHECK(std::isfinite(v));
      CHECK(std::abs(v - w) <= 1e-8 * (1.0 + std::abs(w)));
    } else {
      CHECK(std::isinf(v));
      CHECK(std::isinf(w));
    }
    CHECK(c.counts().refused_trials == refused);
  }
}

TEST_CASE("predicted start: a refused point is not kept") {
  const scale_model sm(1);
  auto c = sm.make();
  c.set_trial_refusal(true);
  lo::optimizer_vector g("g", 2);
  lo::dense_curvature_matrix H("H", 2, 2);
  REQUIRE(std::isfinite(c.value_gradient_curvature(vec({1.0, 4.0}), g, H)));
  const double inf = std::numeric_limits<double>::infinity();
  CHECK(c.value(vec({1.0, 40.0})) == inf);
  CHECK(c.counts().refused_trials == 1);
  CHECK_FALSE(c.has_point());
  c.set_trial_refusal(false);
  const double v = c.value(vec({1.0, 40.0}));
  auto fresh = sm.make();
  const double w = fresh.value(vec({1.0, 40.0}));
  if (std::isfinite(w)) {
    CHECK(std::isfinite(v));
    CHECK(std::abs(v - w) <= 1e-8 * (1.0 + std::abs(w)));
  } else {
    CHECK(v == inf);
    CHECK(w == inf);
  }
}

TEST_CASE("predicted start: a callback that throws leaves the refusal off") {
  const scale_model sm(1);
  auto c = sm.make();
  lo::newton_optimizer<> outer;
  outer.trace = [](const lo::optimizer_trace_point&) -> lo::optimizer_request {
    throw std::runtime_error("stop");
  };
  CHECK_THROWS_AS(le::fit_marginal(c, vec(u0), outer), std::runtime_error);
  const long refused = c.counts().refused_trials;
  const long fits = c.counts().inner_fits;
  (void)c.value(vec({1.0, 40.0}));
  CHECK(c.counts().refused_trials == refused);
  CHECK(c.counts().inner_fits > fits);
}

TEST_CASE("predicted start: with nothing integrated no pass is added") {
  const scale_model sm(1);
  criterion c(sm.m, {}, {}, {0, 1, 2, 3, 4, 5, 6, 7, 8}, {}, std::vector<double>(9, 0.0));
  std::vector<double> start(9, 0.0);
  start[0] = 1.0;
  start[1] = 4.0;
  const auto r = le::fit_marginal(c, vec(start));
  CHECK(lo::optimizer_succeeded(r.optimizer.status));
  CHECK(r.counts.start_value_passes == 0);
  CHECK(r.counts.start_solves == 0);
  CHECK(r.counts.predicted_starts == 0);
  CHECK(r.counts.refused_trials == 0);
}

TEST_CASE("value at a mode: the evaluation of the search again, whatever was evaluated after it") {
  const scale_model sm(3);
  auto c = sm.make();
  const auto r = le::fit_marginal(c, vec(u0));
  REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
  REQUIRE(r.outer_hessian_available);
  const std::vector<double>& mode = r.inner_point_at_optimum;
  (void)c.value(vec({5.0, -3.0}));
  const long steps = c.counts().inner_iterations;
  const double v = c.value_at_mode(r.optimizer.point, mode);
  CHECK(std::abs(v - r.optimizer.value) <= 1e-14 * (1.0 + std::abs(v)));
  CHECK(c.has_point());
  CHECK(c.inner_point() == mode);
  CHECK(c.counts().inner_iterations == steps);
  CHECK_THROWS_AS(c.value_at_mode(r.optimizer.point, std::vector<double>(3, 0.0)), std::invalid_argument);

  // a point that is not a mode has its own value, and the next evaluation runs an inner fit again
  std::vector<double> other = mode;
  other[3] += 0.1;
  CHECK(c.value_at_mode(r.optimizer.point, other) > v);
  CHECK(std::abs(c.value(vec({1.0, 4.0})) - sm.make().value(vec({1.0, 4.0}))) <= 1e-8 * (1.0 + std::abs(v)));
  CHECK(c.counts().inner_iterations > steps);
}
