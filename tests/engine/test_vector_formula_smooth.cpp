// Finite-difference tests of a vector-response mvgaussian2 model combining a formula
// feeding a Legendre smooth_of_value node and a second formula reading that smooth.
#include <doctest/doctest.h>

#include <laplace/basis/legendre.hpp>

#include "vector_instances.hpp"
#include "vector_unit_checks.hpp"
#include "vector_wide_common.hpp"

#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lbas = laplace::basis;
using namespace vector_unit_test;

constexpr double bound_fd = 2e-9;
constexpr double bound_exact = 1e-14;

}  // namespace

TEST_CASE("vector_formula_smooth: mvgaussian2 formula -> Legendre smooth -> formula FD") {
  std::mt19937_64 rng(2026122331ULL);
  constexpr int d = 2, P = 5, R = 7, n = 30, G = 5, J = 6;

  vector_case<mvg2_t> c;
  c.name = "mvg2_formula_smooth";
  c.law = mvg2_t(log_chol(d));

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
    s.y[static_cast<std::size_t>(i) * d + 1] = -0.1 + 0.3 * cov[2][i] + 0.7 * rand_normal(rng);
  }

  for (int r = 0; r < R; ++r) {
    s.design.push_back(le::design_column(r, one, 2 * r));
    s.design.push_back(le::design_column(r, cov[r], 2 * r + 1));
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
  const int vm1 = le::add_formula_node(s, "b + lam * z", {{"b", 2}, {"lam", 3}, {"z", vz}});

  s.param_value = {vz, vm1, 4, 5, 6};
  s.distrib = 0;
  s.distrib_instance = le::make_row_distrib_instance(c.law);

  c.model = le::build_row_model(s, P, 8);
  const int N = c.model.n_coordinates();
  c.x.resize(N);
  for (int j = 0; j < 2 * R; ++j) c.x[j] = rand_uniform(rng, -0.25, 0.25);
  for (int j = 0; j < J; ++j) c.x[2 * R + j] = rand_uniform(rng, -0.5, 0.5);
  for (int j = 2 * R + J; j < N; ++j) c.x[j] = rand_uniform(rng, -0.25, 0.25);
  c.x[6] = 0.7;  // lam intercept

  check_rows_fd(c, bound_fd, bound_exact);
  check_outer_fd(c, 2026122332ULL, bound_fd, bound_exact);
  vector_wide_test::check_storages(c);
}

TEST_CASE("vector_formula_smooth: two smooths of a value with a vector response are refused by name") {
  constexpr int d = 2, P = 5, n = 12, J = 4;
  const mvg2_t law{log_chol(d)};
  le::row_model_spec s;
  s.n_predictors = P;
  s.n_global = P + 2 * J;
  s.response_dimension = d;
  for (int i = 0; i < n * d; ++i) s.y.push_back(0.1 * i - 1.0);
  for (int r = 0; r < P; ++r) s.design.push_back(le::design_column(r, std::vector<double>(n, 1.0), r));
  s.smooths.resize(2);
  for (int k = 0; k < 2; ++k) {
    le::pointwise_node sm;
    sm.kind = le::pointwise_node_kind::smooth_of_value;
    sm.input[0] = k;
    s.nodes.push_back(sm);
    s.smooths[k].coefficient_first = P + k * J;
    s.smooths[k].basis = le::smooth_basis_kind::legendre;
    s.smooths[k].legendre = lbas::make_legendre_basis(-3.0, 3.0, J - 1);
  }
  s.param_value = {P, P + 1, 2, 3, 4};
  s.distrib = 0;
  s.distrib_instance = le::make_row_distrib_instance(law);
  std::string message;
  try {
    le::build_row_model(s, P, 4);
  } catch (const std::invalid_argument& e) {
    message = e.what();
  }
  CHECK(message.find("several smooth_of_value nodes with a multivariate distrib are not in this version") != std::string::npos);
}
