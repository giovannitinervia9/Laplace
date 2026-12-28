// gaussian1 in the form of the catalogue for a smooth of a value against its list.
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
}  // namespace

TEST_CASE("compiled forms: gaussian1 for a smooth of a value") {
  std::shared_ptr<lb::bspline_basis_owner> spline;
  const small_model a = smooth_model(spline);
  compare_form<le::smooth_distrib_list<D>>(
      list_case(D{}, a), catalogue_case(lm::named_distrib("gaussian1"), {.capabilities = {.rows = true, .smooth_of_value = true}}, a));
}
