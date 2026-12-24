// Agreement of d = 1 mvgaussian1_distrib with scalar gaussian1_distrib across
// value, gradient, observed and expected information, and order-3 and order-4
// observed outer passes for formula, smooth_of_value, and combined nodes.
#include <doctest/doctest.h>

#include <laplace/basis/legendre.hpp>
#include <laplace/bijector/log_cholesky.hpp>
#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include "engine_instances.hpp"
#include "engine_models.hpp"
#include "formula_models.hpp"
#include "vector_instances.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace ld = laplace::distrib;
namespace lb = laplace::bijector;
namespace lbas = laplace::basis;
namespace lp = laplace::pdmat;

using log_chol = lp::unstructured_pdmat<lb::log_cholesky_bijector>;
using mvg1_t = ld::mvgaussian1_distrib<log_chol>;
using both_smooth_list = le::smooth_distrib_list<ld::gaussian1_distrib, mvg1_t>;

constexpr double bound_scalar = 1e-14;

void compare_scalar_and_vector(const char* name, const le::row_model_spec& base, int mean_value, int sigma_pred,
                               const std::vector<double>& x) {
  le::row_model_spec ss = base;
  ss.distrib = 0;
  ss.response_dimension = 1;
  le::pointwise_node log_sig;
  log_sig.kind = le::pointwise_node_kind::link;
  log_sig.input[0] = sigma_pred;
  log_sig.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
  ss.nodes.push_back(log_sig);
  const int sig_val = ss.n_predictors + static_cast<int>(ss.nodes.size()) - 1;
  ss.param_value = {mean_value, sig_val};

  le::row_model_spec sv = base;
  sv.distrib = 1;
  sv.response_dimension = 1;
  sv.param_value = {mean_value, sigma_pred};
  sv.distrib_instance = le::make_row_distrib_instance(mvg1_t(log_chol(1)));

  const le::row_model ms = le::build_row_model(ss, 2, 8);
  const le::row_model mv = le::build_row_model(sv, 2, 8);

  const auto qs = formula_node_test::model_quantities<both_smooth_list>(ms, x, 4, true, false);
  const auto qv = formula_node_test::model_quantities<both_smooth_list>(mv, x, 4, true, false);
  REQUIRE(qs.size() == qv.size());
  for (std::size_t k = 0; k < qs.size(); ++k) {
    REQUIRE(qs[k].first == qv[k].first);
    const double err = formula_node_test::relative_diff(qv[k].second, qs[k].second);
    std::printf("MEASURE %s %s %.3e\n", name, qs[k].first.c_str(), err);
    INFO(std::string(name), " ", qs[k].first);
    CHECK(err <= bound_scalar);
  }
}

}  // namespace

TEST_CASE("vector_scalar_nodes: d=1 formula mean matches scalar gaussian1") {
  constexpr int n = 60, G = 6, R = 4;
  engine_test::rng r(2026122341ULL);
  std::vector<double> one(n, 1.0), t(n), y(n);
  std::vector<int> group(n);
  std::vector<std::vector<double>> cov(R, std::vector<double>(n));

  for (int i = 0; i < n; ++i) {
    group[i] = i % G;
    t[i] = -1.0 + 3.0 * r.unif();
    for (int p = 0; p < R; ++p) cov[p][i] = 2.0 * r.unif() - 1.0;
    y[i] = 1.5 / (1.0 + std::exp(-(t[i] - 0.3))) + 0.5 * r.norm();
  }

  le::row_model_spec s;
  s.n_predictors = R;
  s.n_global = 2 * R;
  s.n_groups = G;
  s.group_width = 1;
  s.group = group;
  s.y = y;
  s.data_column = {t};
  for (int p = 0; p < R; ++p) {
    s.design.push_back(le::design_column(p, one, 2 * p));
    s.design.push_back(le::design_column(p, cov[p], 2 * p + 1));
  }
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  const int vmean = le::add_formula_node(s, "A * plogis((t - xm) / exp(ls))", {{"A", 0}, {"xm", 1}, {"ls", 2}},
                                         {{"t", 0}});

  std::vector<double> x(static_cast<std::size_t>(2 * R + G));
  for (double& v : x) v = 0.4 * r.unif() - 0.2;
  x[0] = 1.4;
  x[4] = 0.0;
  compare_scalar_and_vector("scalar_vs_vec_formula", s, vmean, 3, x);
}

TEST_CASE("vector_scalar_nodes: d=1 Legendre smooth mean matches scalar gaussian1") {
  constexpr int n = 60, G = 6, R = 2, J = 6;
  engine_test::rng r(2026122342ULL);
  std::vector<double> one(n, 1.0), y(n);
  std::vector<int> group(n);
  std::vector<std::vector<double>> cov(R, std::vector<double>(n));

  for (int i = 0; i < n; ++i) {
    group[i] = i % G;
    for (int p = 0; p < R; ++p) cov[p][i] = 2.0 * r.unif() - 1.0;
    y[i] = 0.4 + 0.5 * cov[0][i] + 0.6 * r.norm();
  }

  le::row_model_spec s;
  s.n_predictors = R;
  s.n_global = 2 * R + J;
  s.n_groups = G;
  s.group_width = 1;
  s.group = group;
  s.y = y;
  for (int p = 0; p < R; ++p) {
    s.design.push_back(le::design_column(p, one, 2 * p));
    s.design.push_back(le::design_column(p, cov[p], 2 * p + 1));
  }
  s.design.push_back(le::design_group_effect(s, 0, one, 0));

  le::pointwise_node sm;
  sm.kind = le::pointwise_node_kind::smooth_of_value;
  sm.input[0] = 0;
  s.smooths.resize(1);
  s.smooths[0].coefficient_first = 2 * R;
  s.smooths[0].basis = le::smooth_basis_kind::legendre;
  s.smooths[0].legendre = lbas::make_legendre_basis(-3.0, 3.0, J - 1);
  s.nodes.push_back(sm);
  const int vmean = R;

  std::vector<double> x(static_cast<std::size_t>(2 * R + J + G));
  for (int j = 0; j < 2 * R; ++j) x[j] = 0.5 * r.unif() - 0.25;
  for (int j = 0; j < J; ++j) x[2 * R + j] = r.unif() - 0.5;
  for (int j = 2 * R + J; j < static_cast<int>(x.size()); ++j) x[j] = 0.5 * r.unif() - 0.25;
  compare_scalar_and_vector("scalar_vs_vec_smooth", s, vmean, 1, x);
}

TEST_CASE("vector_scalar_nodes: d=1 formula + smooth + formula mean matches scalar gaussian1") {
  constexpr int n = 60, G = 6, R = 5, J = 6;
  engine_test::rng r(2026122343ULL);
  std::vector<double> one(n, 1.0), y(n);
  std::vector<int> group(n);
  std::vector<std::vector<double>> cov(R, std::vector<double>(n));

  for (int i = 0; i < n; ++i) {
    group[i] = i % G;
    for (int p = 0; p < R; ++p) cov[p][i] = 2.0 * r.unif() - 1.0;
    y[i] = 0.2 + 0.5 * cov[0][i] + 0.6 * r.norm();
  }

  le::row_model_spec s;
  s.n_predictors = R;
  s.n_global = 2 * R + J;
  s.n_groups = G;
  s.group_width = 1;
  s.group = group;
  s.y = y;
  for (int p = 0; p < R; ++p) {
    s.design.push_back(le::design_column(p, one, 2 * p));
    s.design.push_back(le::design_column(p, cov[p], 2 * p + 1));
  }
  s.design.push_back(le::design_group_effect(s, 0, one, 0));

  const int vu = le::add_formula_node(s, "x + 0.3 * x * d", {{"x", 0}, {"d", 1}});
  le::pointwise_node sm;
  sm.kind = le::pointwise_node_kind::smooth_of_value;
  sm.input[0] = vu;
  s.smooths.resize(1);
  s.smooths[0].coefficient_first = 2 * R;
  s.smooths[0].basis = le::smooth_basis_kind::legendre;
  s.smooths[0].legendre = lbas::make_legendre_basis(-3.0, 3.0, J - 1);
  s.nodes.push_back(sm);
  const int vz = R + static_cast<int>(s.nodes.size()) - 1;
  const int vmean = le::add_formula_node(s, "b + lam * z", {{"b", 2}, {"lam", 3}, {"z", vz}});

  std::vector<double> x(static_cast<std::size_t>(2 * R + J + G));
  for (int j = 0; j < 2 * R; ++j) x[j] = 0.4 * r.unif() - 0.2;
  for (int j = 0; j < J; ++j) x[2 * R + j] = r.unif() - 0.5;
  for (int j = 2 * R + J; j < static_cast<int>(x.size()); ++j) x[j] = 0.4 * r.unif() - 0.2;
  x[6] = 0.7;  // lam intercept
  compare_scalar_and_vector("scalar_vs_vec_formula_smooth", s, vmean, 4, x);
}
