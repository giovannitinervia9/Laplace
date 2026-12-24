// Tests of smooth_of_value nodes (Legendre and B-spline) in vector-response models
// without formula nodes, plus acceptance by check_row_model_distrib on a plain distrib_list.
#include <doctest/doctest.h>

#include <laplace/basis/bspline.hpp>
#include <laplace/basis/legendre.hpp>

#include "vector_instances.hpp"
#include "vector_unit_checks.hpp"

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lb = laplace::bijector;
namespace lbas = laplace::basis;
using namespace vector_unit_test;

constexpr double bound_fd = 2e-9;
constexpr double bound_exact = 1e-14;

vector_case<mvg1_t> make_legendre_smooth_case() {
  std::mt19937_64 rng(2026122321ULL);
  constexpr int d = 2, P = 5, R = 4, n = 30, G = 5, J = 6;

  vector_case<mvg1_t> c;
  c.name = "mvg1_legendre_smooth";
  c.law = mvg1_t(log_chol(d));

  le::row_model_spec& s = c.spec;
  s.n_predictors = R;
  s.n_global = 2 * R + J;
  s.n_groups = G;
  s.group_width = 1;
  s.group.resize(n);
  s.response_dimension = d;
  s.y.resize(static_cast<std::size_t>(n) * d);
  std::vector<double> one(n, 1.0);
  std::vector<std::vector<double>> cov(R, std::vector<double>(n));

  for (int i = 0; i < n; ++i) {
    s.group[i] = i % G;
    for (int r = 0; r < R; ++r) cov[r][i] = rand_uniform(rng, -1.0, 1.0);
    s.y[static_cast<std::size_t>(i) * d] = 0.3 + 0.5 * cov[0][i] + 0.7 * rand_normal(rng);
    s.y[static_cast<std::size_t>(i) * d + 1] = 0.6 + 0.3 * cov[0][i] + 0.7 * rand_normal(rng);
  }

  for (int r = 0; r < R; ++r) {
    s.design.push_back(le::design_column(r, one, 2 * r));
    s.design.push_back(le::design_column(r, cov[r], 2 * r + 1));
  }
  s.design.push_back(le::design_group_effect(s, 0, one, 0));

  le::pointwise_node sm;
  sm.kind = le::pointwise_node_kind::smooth_of_value;
  sm.input[0] = 0;
  s.smooths.resize(1);
  s.smooths[0].coefficient_first = 2 * R;
  s.smooths[0].basis = le::smooth_basis_kind::legendre;
  s.smooths[0].legendre = lbas::make_legendre_basis(-3.0, 3.0, J - 1);

  s.nodes = {sm, make_link_node(R, lb::scalar_bijector::softplus(1.0))};
  s.param_value = {R, R + 1, 1, 2, 3};
  s.distrib = 0;
  s.distrib_instance = le::make_row_distrib_instance(c.law);

  c.model = le::build_row_model(s, P, 8);
  const int N = c.model.n_coordinates();
  c.x.resize(N);
  for (int j = 0; j < 2 * R; ++j) c.x[j] = rand_uniform(rng, -0.3, 0.3);
  for (int j = 0; j < J; ++j) c.x[2 * R + j] = rand_uniform(rng, -0.5, 0.5);
  for (int j = 2 * R + J; j < N; ++j) c.x[j] = rand_uniform(rng, -0.3, 0.3);
  return c;
}

}  // namespace

TEST_CASE("vector_smooth: Legendre smooth of predictor (direct and through softplus) FD") {
  const auto c = make_legendre_smooth_case();
  check_rows_fd(c, bound_fd, bound_exact);
  check_outer_fd(c, 2026122322ULL, bound_fd, bound_exact);
}

TEST_CASE("vector_smooth: B-spline smooth of log link of predictor FD") {
  std::mt19937_64 rng(2026122323ULL);
  constexpr int d = 2, P = 5, R = 5, n = 30, G = 5, J = 8;

  vector_case<mvg1_t> c;
  c.name = "mvg1_bspline_smooth";
  c.law = mvg1_t(log_chol(d));

  const auto owner = lbas::bspline_basis_owner::uniform_clamped(-3.0, 3.0, J, 5);

  le::row_model_spec& s = c.spec;
  s.n_predictors = R;
  s.n_global = 2 * R + J;
  s.n_groups = G;
  s.group_width = 1;
  s.group.resize(n);
  s.response_dimension = d;
  s.y.resize(static_cast<std::size_t>(n) * d);
  std::vector<double> one(n, 1.0);
  std::vector<std::vector<double>> cov(R, std::vector<double>(n));

  for (int i = 0; i < n; ++i) {
    s.group[i] = i % G;
    for (int r = 0; r < R; ++r) cov[r][i] = rand_uniform(rng, -1.0, 1.0);
    s.y[static_cast<std::size_t>(i) * d] = 0.2 + 0.4 * cov[0][i] + 0.7 * rand_normal(rng);
    s.y[static_cast<std::size_t>(i) * d + 1] = -0.3 + 0.4 * cov[1][i] + 0.7 * rand_normal(rng);
  }

  for (int r = 0; r < R; ++r) {
    s.design.push_back(le::design_column(r, one, 2 * r));
    s.design.push_back(le::design_column(r, cov[r], 2 * r + 1));
  }
  s.design.push_back(le::design_group_effect(s, 0, one, 0));

  le::pointwise_node sm;
  sm.kind = le::pointwise_node_kind::smooth_of_value;
  sm.input[0] = R;  // output of log link node 0
  s.smooths.resize(1);
  s.smooths[0].coefficient_first = 2 * R;
  s.smooths[0].basis = le::smooth_basis_kind::bspline;
  s.smooths[0].spline = owner.host();

  s.nodes = {make_link_node(0, lb::scalar_bijector{lb::scalar_bijector_map::log}), sm};
  s.param_value = {R + 1, 1, 2, 3, 4};
  s.distrib = 0;
  s.distrib_instance = le::make_row_distrib_instance(c.law);

  c.model = le::build_row_model(s, P, 8);
  const int N = c.model.n_coordinates();
  c.x.resize(N);
  for (int j = 0; j < 2 * R; ++j) c.x[j] = rand_uniform(rng, -0.25, 0.25);
  for (int j = 0; j < J; ++j) c.x[2 * R + j] = rand_uniform(rng, -0.5, 0.5);
  for (int j = 2 * R + J; j < N; ++j) c.x[j] = rand_uniform(rng, -0.25, 0.25);

  check_rows_fd(c, bound_fd, bound_exact);
  check_outer_fd(c, 2026122324ULL, bound_fd, bound_exact);
}

TEST_CASE("vector_smooth: plain distrib_list accepts smooth vector model") {
  const auto c = make_legendre_smooth_case();
  CHECK_NOTHROW(le::check_row_model_distrib<le::distrib_list<mvg1_t>>(c.model));
}
