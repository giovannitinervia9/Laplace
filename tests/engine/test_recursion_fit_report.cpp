// What fit_marginal() hands over for a score-driven recursion (engine/marginal_criterion.hpp), whose fit ends with a check
// of the starting values that evaluates the criterion once more: the outer Hessian and the mode are those of the fit that
// is returned; and the derivative of the mode against differences of the mode.
// Host code: the kernels are launched by the library's functions.

#include "recursion_models.hpp"
#include "fit_accessor_checks.hpp"

#include <cstdint>
#include <memory>

namespace {

namespace ld = laplace::distrib;
using namespace engine_test;
using namespace fit_accessor_test;
using criterion = le::laplace_marginal_criterion<recursive_distribs>;

constexpr double bound_algebra = 1e-13;
constexpr double bound_jacobian = 5e-9;

// Simulated gas(1, 1) Student t (nu = 5) specification with group effects (atanh chart for xi when xi_atanh is true,
// identity otherwise).
le::row_model_spec path_spec(int n_series, int T, double kappa, double xi, std::uint64_t seed,
                             std::vector<double>* truth = nullptr, bool xi_atanh = true) {
  constexpr double b0 = 0.3;
  constexpr double b1 = -0.4;
  constexpr double g0 = -0.2;
  constexpr double g1 = 0.25;

  rng r(seed);
  std::vector<double> u_group(static_cast<std::size_t>(n_series));
  for (int g = 0; g < n_series; ++g) u_group[static_cast<std::size_t>(g)] = 0.3 * r.norm();
  if (truth != nullptr) {
    *truth = {b0, b1, g0, g1, kappa, xi_atanh ? std::atanh(xi) : xi};
    truth->insert(truth->end(), u_group.begin(), u_group.end());
  }

  const int n = n_series * T;
  std::vector<int> ser;
  std::vector<double> ord, y, z, w;
  ser.reserve(static_cast<std::size_t>(n));
  ord.reserve(static_cast<std::size_t>(n));
  y.reserve(static_cast<std::size_t>(n));
  z.reserve(static_cast<std::size_t>(n));
  w.reserve(static_cast<std::size_t>(n));

  for (int s_idx = 0; s_idx < n_series; ++s_idx) {
    double f = 0.0;
    const double ug = u_group[static_cast<std::size_t>(s_idx)];
    for (int t = 0; t < T; ++t) {
      const double zv = r.norm();
      const double wv = r.norm();
      const double mu = b0 + b1 * zv + ug + f;
      const double sigma = std::exp(g0 + g1 * wv);
      const double e = r.norm() / std::sqrt(2.0 * r.gamma(2.5) / 5.0);
      const double yv = mu + sigma * e;
      const double res = yv - mu;
      const double score = 6.0 * res / (5.0 * sigma * sigma + res * res);
      f = kappa * score + xi * f;
      ser.push_back(s_idx);
      ord.push_back(static_cast<double>(t));
      y.push_back(yv);
      z.push_back(zv);
      w.push_back(wv);
    }
  }

  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  le::row_model_spec s;
  s.n_predictors = 4;
  s.y = y;
  s.n_global = 6;
  s.group = ser;
  s.n_groups = n_series;
  s.group_width = 1;
  s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
              le::design_column(1, w, 3),   le::design_column(2, one, 4), le::design_column(3, one, 5)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  le::pointwise_node sig;
  sig.kind = le::pointwise_node_kind::link;
  sig.input[0] = 1;
  sig.link = log_link();
  s.nodes = {sig};  // value 4
  int xi_val = 3;
  if (xi_atanh) {
    le::pointwise_node ch;
    ch.kind = le::pointwise_node_kind::link;
    ch.input[0] = 3;
    ch.link = laplace::bijector::scalar_bijector{laplace::bijector::scalar_bijector_map::atanh};
    s.nodes.push_back(ch);  // value 5
    xi_val = 5;
  }
  s.param_value = {0, 4};
  s.distrib_instance = le::make_row_distrib_instance(
      ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0));
  s.reduction.kind = le::row_reduction_kind::recursion;
  s.reduction.recursion.series = ser;
  s.reduction.recursion.order = ord;
  s.reduction.recursion.state_predictor = 0;
  s.reduction.recursion.step_value = {2, xi_val};
  return s;
}

}  // namespace

TEST_CASE("fit report: a recursion, the starting values kept and replaced at the final check") {
  for (const bool weak : {false, true}) {
    const auto s = weak ? path_spec(6, 40, 0.02, 0.7, 4, nullptr, false) : path_spec(10, 60, 0.6, 0.7, 1, nullptr, false);
    const auto m = le::build_row_model(s, 2, 16);
    const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
    const auto starts = le::row_model_start_values<recursive_distribs>(m);
    criterion crit(m, pen, {{log_link()}}, {}, {}, starts[1], tight());
    lo::newton_optimizer<> outer;
    outer.stop_rule.tolerance = 1e-10;
    const auto r = le::fit_marginal(crit, vec({std::log(0.1)}), outer);
    REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
    REQUIRE(r.recursion_start_checked);
    CHECK(r.recursion_start_restarted == weak);
    REQUIRE(r.outer_hessian_available);
    CHECK(r.inner_point_at_optimum == r.inner_point);
    CHECK(r.inner_pivots.smallest > 0.0);
    CHECK_FALSE(r.criterion_at_optimum);  // the switch of the starts, set back at the end, drops the evaluation
    // evaluated again from the mode, with the starts off
    criterion at(m, pen, {{log_link()}}, {}, {}, r.inner_point, tight());
    at.set_recursion_starts(false);
    lo::optimizer_vector g("g", 1);
    lo::dense_curvature_matrix H("H", 1, 1);
    REQUIRE(std::isfinite(at.value_gradient_curvature(r.optimizer.point, g, H)));
    const double eh = std::abs(H(0, 0) - r.outer_hessian[0]) / std::abs(H(0, 0));
    MESSAGE("recursion, restarted ", r.recursion_start_restarted, ": Hessian ", r.outer_hessian[0], ", evaluated again ", eh);
    // without the weak series the standard deviation of the group effects goes to 0: an exponential end, whose second
    // derivative is read from the gradient. The one evaluated again is about 1e-10 and carries the rounding of its terms
    CHECK(r.exponential_ends.size() == (weak ? 0 : 1));
    if (weak)
      CHECK(eh <= 1e-10);
    else
      CHECK(std::abs(H(0, 0) - r.outer_hessian[0]) <= 1e-12);
  }
}

TEST_CASE("fit accessors: a recursion") {
  const auto s = path_spec(10, 60, 0.6, 0.7, 1, nullptr, false);
  const auto m = le::build_row_model(s, 2, 16);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  auto make = [&](const std::vector<double>& start) {
    auto c = std::make_unique<criterion>(m, pen, std::vector<le::penalty_hyperparameter>{{log_link()}}, std::vector<int>{2},
                                         std::vector<int>{}, start, tight());
    c->set_recursion_starts(false);
    return c;
  };
  auto crit = make(le::row_model_start_values<recursive_distribs>(m)[1]);
  const std::vector<double> u = {std::log(0.3), -0.2};
  REQUIRE(std::isfinite(crit->value(vec(u))));
  std::vector<char> keep(m.n_coordinates(), 1);
  keep[2] = 0;
  const auto e = check_against_dense(*crit, keep, le::inner_curvature_directions::all_free);
  const auto xhat = crit->inner_point();
  const double ej = mode_derivative_error(crit->mode_derivative_matrix(), u, 1e-3, [&] { return make(xhat); });
  report("recursion", e, ej);
  CHECK(e.solve <= bound_algebra);
  CHECK(e.entry <= bound_algebra);
  CHECK(e.freedom <= bound_algebra);
  CHECK(e.split <= bound_algebra);
  CHECK(e.products <= bound_algebra);
  CHECK(ej <= bound_jacobian);
}

TEST_CASE("predicted start: a recursion starts its inner fits from the previous mode") {
  const auto s = path_spec(10, 60, 0.6, 0.7, 1, nullptr, false);
  const auto m = le::build_row_model(s, 2, 16);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  criterion crit(m, pen, {{log_link()}}, {2}, {}, le::row_model_start_values<recursive_distribs>(m)[1], tight());
  const auto r = le::fit_marginal(crit, vec({std::log(0.1), 0.0}));
  CHECK(lo::optimizer_succeeded(r.optimizer.status));
  CHECK(r.counts.start_value_passes == 0);
  CHECK(r.counts.start_solves == 0);
  CHECK(r.counts.predicted_starts == 0);
  CHECK(r.counts.refused_trials == 0);
}
