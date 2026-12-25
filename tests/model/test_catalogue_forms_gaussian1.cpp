// gaussian1 in the forms plain, smooth and response of the catalogue against their lists.
#include "catalogue_form_common.hpp"

#include <laplace/distrib/gaussian1.hpp>

#include <memory>

namespace {
using namespace catalogue_form_test;
namespace lb = laplace::basis;
using D = ld::gaussian1_distrib;

// mu = s(x + b x^2), b ~ N(0, 0.1^2), s a cubic B-spline of 8 coefficients with a second-difference penalty
small_model smooth_model(std::shared_ptr<lb::bspline_basis_owner>& spline) {
  constexpr int n = 200, J = 8;
  engine_test::rng r(21);
  std::vector<double> x(n), x2(n), one(n, 1.0);
  spline = std::make_shared<lb::bspline_basis_owner>(lb::bspline_basis_owner::uniform_clamped(-1.5, 2.0, J, 3));
  small_model a;
  auto& s = a.spec;
  s.y.resize(n);
  for (int i = 0; i < n; ++i)
    x[i] = 2.0 * r.unif() - 1.0, x2[i] = x[i] * x[i], s.y[i] = std::sin(2.0 * (0.35 + 0.8 * x[i])) + 0.4 * r.norm();
  s.n_predictors = 2, s.n_global = 1 + J + 1;
  s.offset = {x, {}};
  s.design = {le::design_column(0, x2, 0), le::design_column(1, one, 1 + J)};
  le::pointwise_node sm;
  sm.kind = le::pointwise_node_kind::smooth_of_value;
  sm.input[0] = 0;
  le::smooth_of_value_block block;
  block.coefficient_first = 1;
  block.basis = le::smooth_basis_kind::bspline;
  block.spline = spline->host();
  s.smooths = {block};
  s.nodes = {sm, engine_test::link_node(1)};  // values 2, 3
  s.param_value = {2, 3};
  a.x0 = {0.0, -0.9, -0.9, -0.5, 0.2, 0.9, 1.0, 0.7, 0.5, std::log(0.4)};
  std::vector<double> S(J * J, 0.0);
  const double d[3] = {1.0, -2.0, 1.0};
  for (int j = 0; j + 2 < J; ++j)
    for (int p = 0; p < 3; ++p)
      for (int q = 0; q < 3; ++q) S[(j + p) + J * (j + q)] += d[p] * d[q];
  a.penalties = {engine_test::smooth_prior(1, J, S, 0, 0.5), engine_test::univariate_prior(D{}, 0, 1, 1, {-1}, {0.1})};
  a.hyperparameters = {{}}, a.u0 = 0.5;
  return a;
}

// a Box-Cox transformed response with a group intercept
small_model response_model() {
  constexpr int n = 120, G = 12;
  le::row_model_spec s;
  std::vector<double> x(n), one(n, 1.0);
  s.y.resize(n), s.group.resize(n);
  for (int i = 0; i < n; ++i) {
    x[i] = -1.0 + 2.0 * i / (n - 1.0), s.group[i] = i % G;
    s.y[i] = std::exp(0.4 + 0.3 * x[i] + 0.25 * std::sin(3.0 * i + 1.0));
  }
  s.n_predictors = 3, s.n_global = 4, s.n_groups = G, s.group_width = 1;
  s.data_column = {s.y};
  s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2),
              le::design_column(2, one, 3)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  le::pointwise_node bc, jac;
  bc.kind = le::pointwise_node_kind::box_cox_of_data, bc.input[0] = 2, bc.data_column = 0;
  jac.kind = le::pointwise_node_kind::box_cox_log_jacobian, jac.input[0] = 2, jac.data_column = 0;
  s.nodes = {engine_test::link_node(1), bc, jac};  // values 3, 4, 5
  s.param_value = {0, 3}, s.response_value = 4, s.contribution_value = 5;
  small_model a = with_group_prior(std::move(s), {0.6, 0.35, -0.9, 0.3});
  a.u0 = std::log(0.2);
  return a;
}
}  // namespace

TEST_CASE("compiled forms: gaussian1, plain") {
  check_plain<D>("gaussian1", gaussian_model());
}

TEST_CASE("compiled forms: gaussian1 for a smooth of a value") {
  std::shared_ptr<lb::bspline_basis_owner> spline;
  const small_model a = smooth_model(spline);
  compare_form<le::smooth_distrib_list<D>>(
      list_case(D{}, a), catalogue_case(lm::named_distrib("gaussian1"), {.capabilities = {.rows = true, .smooth_of_value = true}}, a));
}

TEST_CASE("compiled forms: gaussian1 for a response through a node") {
  const small_model a = response_model();
  compare_form<le::response_distrib_list<D>>(
      list_case(D{}, a),
      catalogue_case(lm::named_distrib("gaussian1"), {.capabilities = {.rows = true, .response_through_node = true}}, a));
}
