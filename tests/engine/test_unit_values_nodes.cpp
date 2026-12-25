// The laws of the units with smooths of moving values, a response through a Box-Cox node, a finite mixture and a
// censored law.
#include "censored_fit.hpp"
#include "engine_instances.hpp"
#include "mixture_common.hpp"
#include "multi_smooth_models.hpp"
#include "unit_values_common.hpp"

namespace {
using namespace unit_values_test;
namespace uv = unit_values_test;
constexpr double bound = 1e-13;

// box-cox: z = (y^lambda - 1) / lambda ~ N(b0 + b1 x + u_g, exp(c0)), lambda the third predictor
le::row_model_spec box_cox_spec() {
  constexpr int n = 120, G = 12;
  std::vector<double> x(n), y(n), one(n, 1.0);
  le::row_model_spec s;
  s.group.resize(n);
  for (int i = 0; i < n; ++i) {
    x[i] = -1.0 + 2.0 * i / (n - 1.0);
    y[i] = std::exp(0.4 + 0.3 * x[i] + 0.25 * std::sin(3.0 * i + 1.0));
    s.group[i] = i % G;
  }
  s.n_predictors = 3;
  s.n_global = 4;
  s.n_groups = G, s.group_width = 1;
  s.y = y;
  s.data_column = {y};
  s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2),
              le::design_column(2, one, 3)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.nodes = {engine_test::link_node(1), {}, {}};
  s.nodes[1].kind = le::pointwise_node_kind::box_cox_of_data;
  s.nodes[2].kind = le::pointwise_node_kind::box_cox_log_jacobian;
  for (int k = 1; k < 3; ++k) s.nodes[k].input[0] = 2, s.nodes[k].data_column = 0;
  s.param_value = {0, 3};
  s.response_value = 4;
  s.contribution_value = 5;
  return s;
}
}  // namespace

TEST_CASE("engine unit values: smooths of moving values") {
  const auto c = multi_smooth_test::make_model("two", 200, 10, 11u);
  const le::row_model m = le::build_row_model(c.spec, 2);
  const std::vector<double> x = uv::padded(c.x0, m);
  const auto basis = multi_smooth_test::spline_owner().host();
  const double* const b0 = x.data() + c.spec.smooths[0].coefficient_first;
  const double* const b1 = x.data() + c.spec.smooths[1].coefficient_first;
  const auto law = [&](int i, const double* eta) {
    const double mu = basis.expansion(eta[0], b0), sigma = std::exp(basis.expansion(eta[1], b1));
    return host_unit{{mu, sigma}, log_normal(c.spec.y[i], mu, sigma)};
  };
  check_units<engine_test::engine_smooth_distribs>("smooths", m, c.spec, x, law, bound);
}

TEST_CASE("engine unit values: a response through a Box-Cox node, with its log Jacobian") {
  const auto s = box_cox_spec();
  const le::row_model m = le::build_row_model(s, 2);
  const auto law = [&](int i, const double* eta) {
    const double sigma = std::exp(eta[1]), l = std::log(s.y[i]), z = std::expm1(eta[2] * l) / eta[2];
    return host_unit{{eta[0], sigma}, log_normal(z, eta[0], sigma) + (eta[2] - 1.0) * l, {}, z};
  };
  check_units<le::response_distrib_list<ld::gaussian1_distrib>>("box-cox", m, s, uv::padded({0.6, 0.35, -0.9, 0.3}, m),
                                                                law, bound);
}

TEST_CASE("engine unit values: a finite mixture gives the log-density of its components") {
  const auto s = mixture_test::poisson_mixture_spec(150, 10, 13u);
  const le::row_model m = le::build_row_model(s, 3);
  const auto law = [&](int i, const double* eta) {
    const double mu0 = std::exp(eta[0]), mu1 = std::exp(eta[1]);
    const std::vector<double> l = {log_poisson(s.y[i], mu0), log_poisson(s.y[i], mu1)};
    return host_unit{{mu0, mu1, eta[2]}, log_mixture(l, eta + 2), l};
  };
  const auto v = check_units<le::distrib_list<mixture_test::poisson_mixture>>(
      "mixture", m, s, uv::padded({0.2, 0.4, 1.8, -0.3, -0.6}, m), law, bound);
  CHECK(v.n_components == 2);
  CHECK(v.n_groups == 0);
}

TEST_CASE("engine unit values: a censored Weibull law") {
  using namespace censored_fit_test;
  const auto s = censored_spec(WEIBULL, 160, 0, 17u);
  const le::row_model m = le::build_row_model(s, 2);
  const auto law = [&](int i, const double* eta) {
    // the unit's own log-likelihood, from a specification that holds this unit alone
    le::row_model_spec one;
    one.y = {s.y[i]};
    one.data_column = {{s.data_column[0][i]}};
    one.design = {s.design[0], le::design_column(0, {0.0}, 1)};
    return host_unit{{std::exp(eta[0]), std::exp(eta[1])}, -minus_loglik(WEIBULL, one, {eta[0], 0.0, eta[1], 0.0})};
  };
  check_units<le::distrib_list<cens_weibull>>("censored", m, s, {0.5, 0.6, 0.3, 0.4}, law, bound);
}
