// The sparse pattern of row_model_objective when coordinates are held:
// each has its diagonal entry alone, and the entries of the others are those of the objective that holds nothing.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/bijector/log_cholesky.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/pdmat/unstructured.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#include "engine_models.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
namespace lpen = laplace::penalty;
using namespace engine_test;

struct held_fixture {
  le::row_model model;
  std::vector<le::penalty_term> penalties;
};

held_fixture held_model() {
  const auto s = gauss_spec(300, 8, 31);
  auto m = le::build_row_model(s, 2, 7);
  using chol = lp::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;
  chol S;
  S.dim = 4, S.b = laplace::bijector::log_cholesky_bijector{4};
  using mvg = ld::mvgaussian1_distrib<chol>;
  const int n_th = S.n_params();
  const auto p_cou = le::make_penalty_term(lpen::distrib_penalty<mvg>{mvg(S)}, {{0, 1, 3, 5}},
                                           std::vector<int>(n_th, -1), std::vector<double>(n_th, 0.0));
  return {std::move(m), {group_gaussian_prior(s, 0, -1, 0.7), p_cou}};
}

lo::optimizer_vector eval_point(int n) {
  lo::optimizer_vector x("x", n);
  for (int j = 0; j < n; ++j) x(j) = 0.1 * std::sin(1.0 + j);
  return x;
}

}  // namespace

TEST_CASE("inner objective: a held coordinate has its diagonal entry alone") {
  const auto hm = held_model();
  const int N = hm.model.n_coordinates();
  REQUIRE(N == 12);
  const auto x = eval_point(N);

  le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> o0(hm.model, hm.penalties, {},
                                                                           le::row_curvature::observed);
  le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> o(hm.model, hm.penalties, {},
                                                                          le::row_curvature::observed, {1, 3});
  le::row_model_objective<engine_distribs, lo::dense_curvature_matrix> od(hm.model, hm.penalties, {},
                                                                          le::row_curvature::observed, {1, 3});

  lo::optimizer_vector g0("g0", N), g("g", N), gd("gd", N);
  lo::sparse_curvature_matrix H0("H0", N, N), H("H", N, N);
  lo::dense_curvature_matrix D("D", N, N);

  const double v0 = o0.observed_value_gradient_curvature(x, g0, H0);
  const double v = o.observed_value_gradient_curvature(x, g, H);
  (void)od.observed_value_gradient_curvature(x, gd, D);

  for (int c : {1, 3}) {
    REQUIRE(H.col_ptr[c + 1] - H.col_ptr[c] == 1);
    CHECK(H.row_idx[H.col_ptr[c]] == c);
    CHECK(H.values[H.col_ptr[c]] == 1.0);
  }

  for (int c = 0; c < N; ++c) {
    if (c == 1 || c == 3) continue;
    for (int p = H.col_ptr[c]; p < H.col_ptr[c + 1]; ++p) {
      CHECK(H.row_idx[p] != 1);
      CHECK(H.row_idx[p] != 3);
    }
  }

  double max_h0 = 0.0;
  for (double a : H0.values) max_h0 = std::max(max_h0, std::abs(a));

  for (int c = 0; c < N; ++c) {
    if (c == 1 || c == 3) continue;
    std::vector<int> expected_rows;
    std::vector<double> expected_vals;
    for (int p = H0.col_ptr[c]; p < H0.col_ptr[c + 1]; ++p) {
      const int r = H0.row_idx[p];
      if (r == 1 || r == 3) continue;
      expected_rows.push_back(r);
      expected_vals.push_back(H0.values[p]);
    }
    const std::vector<int> got_rows(H.row_idx.begin() + H.col_ptr[c], H.row_idx.begin() + H.col_ptr[c + 1]);
    REQUIRE(got_rows == expected_rows);
    for (std::size_t k = 0; k < got_rows.size(); ++k)
      CHECK(std::abs(H.values[H.col_ptr[c] + static_cast<int>(k)] - expected_vals[k]) <= 1e-14 * max_h0);
  }

  for (int c = 0; c < N; ++c) {
    const auto b = H.row_idx.begin() + H.col_ptr[c];
    const auto e = H.row_idx.begin() + H.col_ptr[c + 1];
    for (int p = H.col_ptr[c]; p < H.col_ptr[c + 1]; ++p)
      CHECK(std::abs(H.values[p] - D(H.row_idx[p], c)) <= 1e-14 * max_h0);
    for (int r = c; r < N; ++r)
      if (!std::binary_search(b, e, r)) CHECK(D(r, c) == 0.0);
  }

  CHECK(std::abs(v - v0) <= 1e-14 * std::abs(v0));
  double max_g0 = 0.0;
  for (int j = 0; j < N; ++j) max_g0 = std::max(max_g0, std::abs(g0(j)));
  CHECK(g(1) == 0.0);
  CHECK(g(3) == 0.0);
  for (int j = 0; j < N; ++j) {
    if (j == 1 || j == 3) continue;
    CHECK(std::abs(g(j) - g0(j)) <= 1e-13 * max_g0);
  }

  CHECK_NOTHROW((void)o.pattern_position(1, 1));
  CHECK_NOTHROW((void)o.pattern_position(3, 3));
  CHECK_THROWS_AS((void)o.pattern_position(1, 0), std::logic_error);
  CHECK_THROWS_AS((void)o.pattern_position(3, 1), std::logic_error);
  CHECK_THROWS_AS((void)o.pattern_position(5, 1), std::logic_error);
  CHECK_NOTHROW((void)o0.pattern_position(5, 1));
}

TEST_CASE("inner objective: one matrix written by objectives with other held coordinates") {
  const auto hm = held_model();
  const int N = hm.model.n_coordinates();
  REQUIRE(N == 12);
  const auto x = eval_point(N);

  le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> o0(hm.model, hm.penalties, {},
                                                                           le::row_curvature::observed, {0});
  le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> o1(hm.model, hm.penalties, {},
                                                                           le::row_curvature::observed, {1});

  lo::optimizer_vector g("g", N);
  lo::sparse_curvature_matrix H("H", N, N), H_ref("H_ref", N, N);

  (void)o0.observed_value_gradient_curvature(x, g, H);
  const std::size_t nnz0 = H.row_idx.size();
  (void)o1.observed_value_gradient_curvature(x, g, H);
  REQUIRE(H.row_idx.size() == nnz0);

  (void)o1.observed_value_gradient_curvature(x, g, H_ref);
  CHECK(H.n == H_ref.n);
  CHECK(H.col_ptr == H_ref.col_ptr);
  CHECK(H.row_idx == H_ref.row_idx);
  if (Kokkos::DefaultHostExecutionSpace().concurrency() == 1) {
    CHECK(H.values == H_ref.values);
  } else {
    REQUIRE(H.values.size() == H_ref.values.size());
    double max_ref = 0.0;
    for (double a : H_ref.values) max_ref = std::max(max_ref, std::abs(a));
    for (std::size_t q = 0; q < H.values.size(); ++q)
      CHECK(std::abs(H.values[q] - H_ref.values[q]) <= 1e-14 * max_ref);
  }
}
