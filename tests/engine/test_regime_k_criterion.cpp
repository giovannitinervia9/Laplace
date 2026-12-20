// The Laplace criterion of a three-state Poisson hidden Markov model with a random intercept per series against the
// mpmath reference (tools/reference/engine_regime_k_criterion.py: the forward recursion, an inner Newton and V' and
// V'' by numerical differentiation at 40 and 60 digits): V, V', V'' and the inner mode at u0 = log 0.4 on the dense,
// selected and automatic inverse routes. V' reads the outer pass of order 3 and V'' the pass of order 4.
#include "regime_k_common.hpp"

#include <laplace/engine/marginal_criterion.hpp>

#include <cmath>

namespace {
using namespace regime_k_test;
namespace lo = laplace::optimizers;

lo::optimizer_vector vec(const std::vector<double>& v) {
  lo::optimizer_vector x("v", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  return nt;
}

std::vector<double> reference(const std::string& kind) {
  std::vector<double> v;
  for (const auto& c : read_csv("engine_regime_k_criterion.csv"))
    if (c[0] == kind) v.push_back(hex(c[2]) + hex(c[3]));
  return v;
}

// The chain of 3 states of the reference: log mu_k = b_k + r_s, one transition value gamma read by all six
// off-diagonal slots; coordinates b0, b1, b2, gamma, then r_s
le::row_model_spec criterion_spec() {
  const regime_data d = read_data("engine_regime_k_criterion_data.csv");
  constexpr int K = 3, S = K - 1;
  const int n = static_cast<int>(d.y.size());
  int n_series = 0;
  for (int s : d.series) n_series = std::max(n_series, s + 1);
  const std::vector<double> one(n, 1.0);
  le::row_model_spec m;
  m.n_predictors = K + S;
  m.y = d.y;
  m.n_global = K + 1;
  m.group = d.series, m.n_groups = n_series, m.group_width = 1;
  for (int k = 0; k < K; ++k) m.design.push_back(le::design_column(k, one, k));
  for (int k = 0; k < K; ++k) m.design.push_back(le::design_group_effect(m, k, one, 0));
  for (int k = 0; k < K; ++k) m.nodes.push_back(engine_test::link_node(k));
  m.distrib_instance = le::make_row_distrib_instance(poisson_mixture3{});
  m.param_value.clear();
  for (int k = 0; k < K; ++k) m.param_value.push_back(K + S + k);
  for (int k = 0; k < S; ++k) m.param_value.push_back(K + k);
  m.reduction.kind = le::row_reduction_kind::recursion;
  auto& r = m.reduction.recursion;
  r.series = d.series;
  r.order = d.t;
  r.step = static_cast<int>(le::recursion_step_kind::regime);
  r.state_predictor = K;
  for (int k = 0; k < S; ++k) r.filtered_predictors.push_back(K + k);
  for (int e = 0; e < K * S; ++e) r.step_slot.push_back(K);
  return m;
}
}  // namespace

TEST_CASE("engine regime: 3 states, the criterion against mpmath") {
  const auto s = criterion_spec();
  const auto m = le::build_row_model(s, poisson_mixture3::n_params);
  const std::vector<le::penalty_term> pen = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{engine_test::log_link()}};
  const std::vector<double> x0 = {0.1, 1.1, 2.3, 2.0, 0.0, 0.0, 0.0, 0.0};
  const double u0 = std::log(0.4);
  const auto V = reference("V"), dV = reference("dV"), d2V = reference("d2V"), xhat = reference("xhat");
  REQUIRE(V.size() == 1);
  REQUIRE(xhat.size() == x0.size());
  REQUIRE(m.n_coordinates() == static_cast<int>(x0.size()));
  for (auto route : {le::latent_inverse_route::dense, le::latent_inverse_route::selected,
                     le::latent_inverse_route::automatic}) {
    le::laplace_marginal_criterion<regime3_distribs> crit(m, pen, hyper, {}, {}, x0, tight());
    crit.set_latent_inverse_route(route);
    lo::optimizer_vector g("g", 1);
    lo::dense_curvature_matrix H("H", 1, 1);
    const double v = crit.value_gradient_curvature(vec({u0}), g, H);
    REQUIRE(std::isfinite(v));
    const auto xh = crit.inner_point();
    double ex = 0.0;
    for (std::size_t j = 0; j < xh.size(); ++j)
      ex = std::max(ex, std::abs(xh[j] - xhat[j]) / std::max(1.0, std::abs(xhat[j])));
    const double ev = std::abs(v - V[0]) / std::max(1.0, std::abs(V[0])),
                 eg = std::abs(g(0) - dV[0]) / std::max(1.0, std::abs(dV[0])),
                 eh = std::abs(H(0, 0) - d2V[0]) / std::max(1.0, std::abs(d2V[0]));
    MESSAGE("MEASURE route ", static_cast<int>(route), ": V ", v, " error ", ev, ", V' error ", eg, ", V'' error ", eh,
            ", xhat error ", ex);
    // gcc: V 0, V' 7.2e-15 (dense, automatic) and 3.6e-15 (selected), V'' 1.1e-15, xhat 2.2e-16; V' = -0.041 is a
    // difference of terms of order 1 to 10, and the routes differ from each other by as much as from the reference
    CHECK(ev <= 1e-15);
    CHECK(eg <= 2e-14);
    CHECK(eh <= 1e-14);
    CHECK(ex <= 2e-15);
  }
  le::laplace_marginal_criterion<regime3_distribs> crit(m, pen, hyper, {}, {}, x0, tight());
  CHECK_THROWS_AS(crit.set_determinant_information(le::marginal_determinant_information::expected),
                  std::invalid_argument);
}
