// The largest step of a hyperparameter in the outer search (penalty_hyperparameter::max_outer_step). Host code: the
// kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/penalty_design.hpp>

#include "engine_models.hpp"
#include "fit_accessor_checks.hpp"

#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace engine_test;
using fit_accessor_test::vec;
namespace lo = laplace::optimizers;
using list = le::distrib_list<laplace::distrib::gaussian1_distrib>;
using criterion = le::laplace_marginal_criterion<list>;
constexpr double inf = std::numeric_limits<double>::infinity();

// y = b0 + u_g + e, u_g ~ N(0, exp(-0.5 + 1000 w_g)^2), w_g uniform in [-0.001, 0.001]; coordinates: b0, log sigma, u
struct group_model {
  std::vector<double> w;
  le::row_model_spec spec;
  le::row_model m;
  explicit group_model(int sample) : spec(make(sample)), m(le::build_row_model(spec, 2)) {}

  // log sd_g = u_0 + u_1 (unit w_g)
  std::vector<le::penalty_term> designed(double unit) const {
    const auto whole = group_gaussian_prior(spec, 0, 0, 1.0);
    le::hyperparameter_design d;
    d.map = log_link(), d.outer = {0, 1};
    for (const double v : w) d.rows.push_back(1.0), d.rows.push_back(unit * v);
    std::vector<le::hyperparameter_design> designs;
    for (std::size_t j = 0; j < whole.theta_source.size(); ++j) {
      le::hyperparameter_design held;
      held.value = whole.theta_value[j];
      designs.push_back(whole.theta_source[j] >= 0 ? d : held);
    }
    return le::make_design_penalty_terms(*whole.penalty, whole.replicates, designs);
  }
  criterion with_design(double unit, std::optional<double> max_outer_step = {}) const {
    const le::penalty_hyperparameter coefficient{.map = {}, .max_outer_step = max_outer_step};
    return criterion(m, designed(unit), {coefficient, coefficient}, {0, 1}, {}, start());
  }
  criterion with_prior(std::optional<double> max_outer_step = {}) const {
    return criterion(m, {group_gaussian_prior(spec, 0, 0, 1.0)}, {{.map = log_link(), .max_outer_step = max_outer_step}}, {0, 1},
                     {}, start());
  }
  std::vector<double> start() const { return std::vector<double>(static_cast<std::size_t>(m.n_coordinates()), 0.0); }

 private:
  le::row_model_spec make(int sample) {
    rng r(970 + sample);
    const int G = 200, n = 8 * G;
    std::vector<double> effect(G), y;
    std::vector<int> group;
    w.resize(G);
    for (int g = 0; g < G; ++g) w[g] = 2e-3 * (r.unif() - 0.5), effect[g] = std::exp(-0.5 + 1000.0 * w[g]) * r.norm();
    for (int i = 0; i < n; ++i) group.push_back(i % G), y.push_back(1.0 + effect[i % G] + 0.5 * r.norm());
    const std::vector<double> ones(static_cast<std::size_t>(n), 1.0);
    le::row_model_spec q;
    q.n_predictors = 2, q.n_global = 2, q.y = y, q.group = group, q.n_groups = G, q.group_width = 1;
    q.design = {le::design_column(0, ones, 0), le::design_column(1, ones, 1)};
    q.design.push_back(le::design_group_effect(q, 0, ones, 0));
    q.nodes = {link_node(1)}, q.param_value = {0, 2};
    return q;
  }
};

}  // namespace

TEST_CASE("outer step: a coefficient of an explanatory variable has no bound, whatever the units of the variable") {
  const group_model g(3);
  criterion far = g.with_design(1.0), near = g.with_design(1000.0);
  const auto a = le::fit_marginal(far, vec({0.0, 0.0, 0.0, 0.0})).optimizer;
  const auto b = le::fit_marginal(near, vec({0.0, 0.0, 0.0, 0.0})).optimizer;
  CHECK(lo::optimizer_succeeded(a.status));
  CHECK(lo::optimizer_succeeded(b.status));
  CHECK(std::abs(a.value - 1457.50856673) <= 1e-7);
  CHECK(std::abs(a.value - b.value) <= 1e-8);
  CHECK(std::abs(a.point(1)) > 500.0);
  CHECK(std::abs(a.point(1) / b.point(1) - 1000.0) <= 0.01);

  // with a bound of 5 on that coefficient, and of 1 on every modified step, the search uses its whole budget on the way
  criterion bounded = g.with_design(1.0, 5.0);
  lo::newton_optimizer<> fixed;
  fixed.modified_step_growth = 1.0;
  const auto c = le::fit_marginal(bounded, vec({0.0, 0.0, 0.0, 0.0}), fixed).optimizer;
  CHECK(c.status == lo::optimizer_status::iteration_budget);
  CHECK(c.value > a.value + 1.0);
}

TEST_CASE("outer step: the default, the coefficients on the criterion, the refusals") {
  const group_model g(1);
  CHECK(g.with_prior().max_component_step(0) == 5.0);
  const criterion d = g.with_design(1.0), given = g.with_design(1.0, 2.0);
  for (const int a : {0, 1}) {
    CHECK(d.max_component_step(a) == inf);
    CHECK(given.max_component_step(a) == 2.0);
  }
  // one column of ones is the hyperparameter itself
  std::vector<double> ones(g.w.size(), 1.0);
  const auto whole = group_gaussian_prior(g.spec, 0, 0, 1.0);
  std::vector<le::hyperparameter_design> designs;
  for (std::size_t j = 0; j < whole.theta_source.size(); ++j) {
    le::hyperparameter_design one;
    if (whole.theta_source[j] >= 0) one.outer = {0}, one.rows = ones;
    else one.value = whole.theta_value[j];
    designs.push_back(one);
  }
  const auto terms = le::make_design_penalty_terms(*whole.penalty, whole.replicates, designs);
  CHECK(terms.front().design_coefficients.empty());
  CHECK(criterion(g.m, terms, {{.map = log_link()}}, {0, 1}, {}, g.start()).max_component_step(0) == 5.0);
  const criterion c = g.with_prior(3.0);
  CHECK(c.max_component_step(0) == 3.0);
  CHECK(c.max_component_step(1) == inf);
  CHECK(c.max_component_step(2) == inf);
  for (const double refused : {0.0, -1.0, std::nan("")}) {
    std::string message;
    try {
      g.with_prior(refused);
    } catch (const std::invalid_argument& e) {
      message = e.what();
    }
    CAPTURE(refused);
    CHECK(message.find("must be positive") != std::string::npos);
  }
  // a list filled by hand
  auto wrong = g.designed(1.0);
  wrong.front().design_coefficients.push_back(-1);
  std::string message;
  try {
    criterion(g.m, wrong, {le::penalty_hyperparameter{}, le::penalty_hyperparameter{}}, {0, 1}, {}, g.start());
  } catch (const std::invalid_argument& e) {
    message = e.what();
  }
  CHECK(message.find("a negative outer index in design_coefficients") != std::string::npos);
}

TEST_CASE("outer step: no step moves a hyperparameter by more than its bound") {
  const group_model g(1);
  criterion near = g.with_prior(), far = g.with_prior(), free = g.with_prior(inf);
  const auto expected = le::fit_marginal(near, vec({0.0, 0.0, 0.0})).optimizer;
  CHECK(lo::optimizer_succeeded(expected.status));
  double largest = 0.0, last = 0.0;
  lo::newton_optimizer<> newton;
  newton.trace = [&](const lo::optimizer_trace_point& p) { largest = std::max(largest, std::abs(p.point(0) - last)), last = p.point(0); };
  for (const bool bounded : {true, false}) {
    largest = 0.0, last = 12.0;
    const auto r = le::fit_marginal(bounded ? far : free, vec({12.0, 0.0, 0.0}), newton).optimizer;
    CAPTURE(bounded);
    MESSAGE("largest step ", largest, ", iterations ", r.iterations);
    if (bounded) {
      CHECK(largest <= 5.0 * (1.0 + 1e-12));
      CHECK(lo::optimizer_succeeded(r.status));
      CHECK(std::abs(r.value - expected.value) <= 1e-6);
    }
  }
}
