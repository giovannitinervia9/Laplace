// Tests of nested formulas, library nodes over formulas, unsubstituted high-arity
// compositions, and direction-capacity refusal in vector-response models.
#include <doctest/doctest.h>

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
namespace lb = laplace::bijector;
using namespace vector_unit_test;

constexpr double bound_fd = 2e-9;
constexpr double bound_exact = 1e-14;

}  // namespace

TEST_CASE("vector_formula_nested: link -> formula -> formula -> link FD") {
  std::mt19937_64 rng(2026122311ULL);
  constexpr int d = 2, P = 5, R = 5, n = 30, G = 5;

  vector_case<mvg1_t> c;
  c.name = "mvg1_nested_chain";
  c.law = mvg1_t(log_chol(d));

  le::row_model_spec& s = c.spec;
  s.n_predictors = R;
  s.n_global = 2 * R;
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
    s.y[static_cast<std::size_t>(i) * d] = 0.4 + 0.3 * cov[0][i] + 0.7 * rand_normal(rng);
    s.y[static_cast<std::size_t>(i) * d + 1] = 0.5 + 0.2 * cov[1][i] + 0.7 * rand_normal(rng);
  }

  for (int r = 0; r < R; ++r) {
    s.design.push_back(le::design_column(r, one, 2 * r));
    s.design.push_back(le::design_column(r, cov[r], 2 * r + 1));
  }
  s.design.push_back(le::design_group_effect(s, 0, one, 0));

  // Node 0 (value 5): log link of predictor 1.
  s.nodes.push_back(make_link_node(1, lb::scalar_bijector{lb::scalar_bijector_map::log}));
  // Node 1 (value 6): formula a * b of (node 0, predictor 0).
  const int v1 = le::add_formula_node(s, "a * b", {{"a", 5}, {"b", 0}});
  // Node 2 (value 7): formula c + d * d of (node 1, predictor 1).
  const int v2 = le::add_formula_node(s, "c + d * d", {{"c", v1}, {"d", 1}});
  // Node 3 (value 8): logit link reading node 2.
  s.nodes.push_back(make_link_node(v2, lb::scalar_bijector{lb::scalar_bijector_map::logit}));
  const int v3 = R + 3;

  s.param_value = {v2, v3, 2, 3, 4};
  s.distrib = 0;
  s.distrib_instance = le::make_row_distrib_instance(c.law);

  c.model = le::build_row_model(s, P, 8);
  const int N = c.model.n_coordinates();
  c.x.resize(N);
  for (int j = 0; j < N; ++j) c.x[j] = rand_uniform(rng, -0.3, 0.3);

  check_rows_fd(c, bound_fd, bound_exact);
  check_outer_fd(c, 2026122312ULL, bound_fd, bound_exact);
  vector_wide_test::check_storages(c);
}

TEST_CASE("vector_formula_nested: composition of 9 predictors (unsubstituted) FD") {
  std::mt19937_64 rng(2026122313ULL);
  constexpr int d = 2, P = 5, R = 12, n = 10;

  vector_case<mvg1_t> c;
  c.name = "mvg1_nested_9pred";
  c.law = mvg1_t(log_chol(d));

  le::row_model_spec& s = c.spec;
  s.n_predictors = R;
  s.n_global = 2 * R;
  s.response_dimension = d;
  s.y.resize(static_cast<std::size_t>(n) * d);
  std::vector<double> one(n, 1.0);
  std::vector<std::vector<double>> cov(R, std::vector<double>(n));

  for (int i = 0; i < n; ++i) {
    for (int r = 0; r < R; ++r) cov[r][i] = rand_uniform(rng, -1.0, 1.0);
    s.y[static_cast<std::size_t>(i) * d] = 0.2 + 0.5 * rand_normal(rng);
    s.y[static_cast<std::size_t>(i) * d + 1] = -0.1 + 0.5 * rand_normal(rng);
  }
  for (int r = 0; r < R; ++r) {
    s.design.push_back(le::design_column(r, one, 2 * r));
    s.design.push_back(le::design_column(r, cov[r], 2 * r + 1));
  }

  const int f1 = le::add_formula_node(s, "a + b * c + d * e", {{"a", 0}, {"b", 1}, {"c", 2}, {"d", 3}, {"e", 4}});
  const int f2 = le::add_formula_node(s, "g * f + h * i + sin(j)", {{"g", 5}, {"f", f1}, {"h", 6}, {"i", 7}, {"j", 8}});
  s.param_value = {f2, f1, 9, 10, 11};
  s.distrib = 0;
  s.distrib_instance = le::make_row_distrib_instance(c.law);

  c.model = le::build_row_model(s, P, 8);
  const int N = c.model.n_coordinates();
  c.x.resize(N);
  for (int j = 0; j < N; ++j) c.x[j] = rand_uniform(rng, -0.25, 0.25);

  check_rows_fd(c, bound_fd, bound_exact);
  check_outer_fd(c, 2026122314ULL, bound_fd, bound_exact);
  vector_wide_test::check_storages(c);
}

TEST_CASE("vector_formula_nested: refusal when value depends on 13 directions") {
  constexpr int d = 2, P = 5, R = 16, n = 8;
  le::row_model_spec s;
  s.n_predictors = R;
  s.n_global = R;
  s.response_dimension = d;
  s.y.assign(static_cast<std::size_t>(n) * d, 0.0);
  std::vector<double> one(n, 1.0);
  for (int r = 0; r < R; ++r) s.design.push_back(le::design_column(r, one, r));

  const int f1 = le::add_formula_node(s, "a + b + c + d + e + f + g",
                                      {{"a", 0}, {"b", 1}, {"c", 2}, {"d", 3}, {"e", 4}, {"f", 5}, {"g", 6}});
  const int f2 = le::add_formula_node(s, "u + h + i + j + k + l + m",
                                      {{"u", f1}, {"h", 7}, {"i", 8}, {"j", 9}, {"k", 10}, {"l", 11}, {"m", 12}});
  s.param_value = {f2, f1, 13, 14, 15};
  s.distrib = 0;
  s.distrib_instance = le::make_row_distrib_instance(mvg1_t(log_chol(d)));

  const le::row_model m = le::build_row_model(s, P, 8);
  bool threw = false;
  try {
    le::check_row_model_distrib<le::distrib_list<mvg1_t>>(m);
  } catch (const std::invalid_argument& e) {
    threw = true;
    const std::string msg = e.what();
    INFO(msg);
    CHECK(msg.find("directions") != std::string::npos);
  }
  CHECK(threw);
}
