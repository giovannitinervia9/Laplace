// Wide linear-predictor test models (location_sum_distrib<P> and its equivalent student_t1
// rewrite), shared by tests/engine/test_node_layer.cpp and benchmarks/engine_node_layer.cpp.
#pragma once

#include <laplace/basis/bspline.hpp>

#include "engine_models.hpp"
#include "wide_test_distrib.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace engine_test {

using wide_distribs =
    laplace::engine::distrib_list<location_sum_distrib<4>, location_sum_distrib<5>, location_sum_distrib<6>,
                                  location_sum_distrib<7>, location_sum_distrib<8>, location_sum_distrib<12>,
                                  laplace::distrib::student_t1_distrib>;

enum : int { WIDE_STUDENT = 6 };

inline int wide_distrib_index(int P) {
  switch (P) {
    case 4: return 0;
    case 5: return 1;
    case 6: return 2;
    case 7: return 3;
    case 8: return 4;
    case 12: return 5;
    default: throw std::invalid_argument("wide_distrib_index: unsupported P = " + std::to_string(P));
  }
}

struct force_runtime_guard {
  bool prev;
  explicit force_runtime_guard(bool enable) : prev(laplace::engine::detail_scratch::force_runtime_layer) {
    laplace::engine::detail_scratch::force_runtime_layer = enable;
  }
  ~force_runtime_guard() { laplace::engine::detail_scratch::force_runtime_layer = prev; }
  force_runtime_guard(const force_runtime_guard&) = delete;
  force_runtime_guard& operator=(const force_runtime_guard&) = delete;
};

namespace detail_wide_models {

struct wide_data {
  std::vector<double> x0;
  std::vector<double> w;
  std::vector<std::vector<double>> xj;
  std::vector<double> y;
};

inline wide_data generate_wide_data(int P, int n, std::uint64_t seed) {
  rng r(seed);
  wide_data d;
  d.x0.resize(n);
  d.w.resize(n);
  d.xj.assign(P - 3, std::vector<double>(n));
  d.y.resize(n);
  const double nu = 5.0;
  for (int i = 0; i < n; ++i) {
    d.x0[i] = r.norm();
    d.w[i] = r.norm();
    double mu = 1.0 + 0.5 * d.x0[i];
    for (int j = 3; j < P; ++j) {
      d.xj[j - 3][i] = r.norm();
      mu += location_sum_matrix(0, j) * 0.3 * d.xj[j - 3][i];
    }
    const double sigma = std::exp(-0.3 + 0.5 * d.w[i]);
    d.y[i] = mu + sigma * r.norm() / std::sqrt(2.0 * r.gamma(nu / 2.0) / nu);
  }
  return d;
}

}  // namespace detail_wide_models

// E = P linear predictors, location_sum_distrib<P>. Coordinates: b0, b1, c0, c1, d0, g_3 .. g_{P-1}.
inline laplace::engine::row_model_spec wide_spec(int P, int n, std::uint64_t seed) {
  const auto d = detail_wide_models::generate_wide_data(P, n, seed);
  const std::vector<double> one(n, 1.0);
  laplace::engine::row_model_spec m;
  m.n_predictors = P;
  m.distrib = wide_distrib_index(P);
  m.n_global = 5 + (P - 3);
  m.y = d.y;
  m.design = {laplace::engine::design_column(0, one, 0), laplace::engine::design_column(0, d.x0, 1),
              laplace::engine::design_column(1, one, 2), laplace::engine::design_column(1, d.w, 3),
              laplace::engine::design_column(2, one, 4)};
  for (int j = 3; j < P; ++j)
    m.design.push_back(laplace::engine::design_column(j, d.xj[j - 3], 5 + j - 3));
  m.nodes = {link_node(1), link_node(2)};  // values P and P + 1
  m.param_value.resize(P);
  m.param_value[0] = 0;
  m.param_value[1] = P;
  m.param_value[2] = P + 1;
  for (int j = 3; j < P; ++j) m.param_value[j] = j;
  return m;
}

// Equivalent student_t1 model with E = 3 on the same data and coordinates.
inline laplace::engine::row_model_spec rewrite_spec(int P, int n, std::uint64_t seed) {
  const auto d = detail_wide_models::generate_wide_data(P, n, seed);
  const std::vector<double> one(n, 1.0);
  laplace::engine::row_model_spec m;
  m.n_predictors = 3;
  m.distrib = WIDE_STUDENT;
  m.n_global = 5 + (P - 3);
  m.y = d.y;
  m.design = {laplace::engine::design_column(0, one, 0), laplace::engine::design_column(0, d.x0, 1),
              laplace::engine::design_column(1, one, 2), laplace::engine::design_column(1, d.w, 3),
              laplace::engine::design_column(2, one, 4)};
  for (int j = 3; j < P; ++j) {
    const double aj = location_sum_matrix(0, j);
    std::vector<double> col(n);
    for (int i = 0; i < n; ++i) col[i] = aj * d.xj[j - 3][i];
    m.design.push_back(laplace::engine::design_column(0, col, 5 + j - 3));
  }
  m.nodes = {link_node(1), link_node(2)};  // values 3 and 4
  m.param_value = {0, 3, 4};
  return m;
}

// The same model with k more linear predictors that nothing reads and that have no design columns (identically
// 0): every node input and every param_value that names a node (a value >= R) moves up by k; offsets, if any, get
// k empty columns. Its likelihood and every derivative in the coordinates are those of s.
inline laplace::engine::row_model_spec pad_predictors(laplace::engine::row_model_spec s, int k) {
  const int R = s.n_predictors;
  s.n_predictors = R + k;
  for (auto& nd : s.nodes) {
    const int ni = nd.n_inputs();
    for (int p = 0; p < ni; ++p)
      if (nd.input[p] >= R) nd.input[p] += k;
  }
  for (auto& v : s.param_value)
    if (v >= R) v += k;
  if (!s.offset.empty()) {
    for (int j = 0; j < k; ++j) s.offset.emplace_back();
  }
  return s;
}

using wide_smooth_distribs =
    laplace::engine::smooth_distrib_list<location_sum_distrib<5>, location_sum_distrib<6>>;

// E = P linear predictors of wide_spec(P) except the last: parameter P - 1 reads a smooth_of_value node of input
// value 1 (the linear predictor c0 + c1 w) on the B-spline basis of owner, whose J coefficients are the global
// coordinates 5 + (P - 4) .. 5 + (P - 4) + J - 1. R = P - 1 linear predictors (no design column for j = P - 1),
// nodes {link_node(1), link_node(2), smooth}, values P - 1, P, P + 1; param_value = {0, P - 1, P, 3, ..., P - 2,
// P + 1}. distrib = P - 5 (index into wide_smooth_distribs).
inline laplace::engine::row_model_spec wide_smooth_spec(int P, int n, std::uint64_t seed,
                                                        const laplace::basis::bspline_basis_owner& owner, int J) {
  const auto d = detail_wide_models::generate_wide_data(P, n, seed);
  const std::vector<double> one(n, 1.0);
  laplace::engine::row_model_spec m;
  m.n_predictors = P - 1;
  m.distrib = P - 5;
  m.n_global = 5 + (P - 4) + J;
  m.y = d.y;
  m.design = {laplace::engine::design_column(0, one, 0), laplace::engine::design_column(0, d.x0, 1),
              laplace::engine::design_column(1, one, 2), laplace::engine::design_column(1, d.w, 3),
              laplace::engine::design_column(2, one, 4)};
  for (int j = 3; j <= P - 2; ++j)
    m.design.push_back(laplace::engine::design_column(j, d.xj[j - 3], 5 + j - 3));
  laplace::engine::pointwise_node sm;
  sm.kind = laplace::engine::pointwise_node_kind::smooth_of_value;
  sm.input[0] = 1;
  m.smooths.resize(1);
  m.smooths[0].coefficient_first = 5 + (P - 4);
  m.smooths[0].basis = laplace::engine::smooth_basis_kind::bspline;
  m.smooths[0].spline = owner.host();
  m.nodes = {link_node(1), link_node(2), sm};  // values P - 1, P, P + 1
  m.param_value.resize(P);
  m.param_value[0] = 0;
  m.param_value[1] = P - 1;
  m.param_value[2] = P;
  for (int j = 3; j <= P - 2; ++j) m.param_value[j] = j;
  m.param_value[P - 1] = P + 1;
  return m;
}

}  // namespace engine_test

#ifndef LAPLACE_TEST_NO_EXTERN_INSTANCES  // see engine_models.hpp
// the row kernels of the wide distribs, compiled once (engine_instances.hpp)
LAPLACE_TEST_ENGINE_ALL(extern, engine_test::location_sum_distrib<4>, false)
LAPLACE_TEST_ENGINE_ALL(extern, engine_test::location_sum_distrib<5>, false)
LAPLACE_TEST_ENGINE_ALL(extern, engine_test::location_sum_distrib<6>, false)
LAPLACE_TEST_ENGINE_ALL(extern, engine_test::location_sum_distrib<7>, false)
LAPLACE_TEST_ENGINE_ALL(extern, engine_test::location_sum_distrib<8>, false)
LAPLACE_TEST_ENGINE_ALL(extern, engine_test::location_sum_distrib<12>, false)
LAPLACE_TEST_ENGINE_ALL(extern, engine_test::location_sum_distrib<5>, true)
LAPLACE_TEST_ENGINE_ALL(extern, engine_test::location_sum_distrib<6>, true)
#endif
