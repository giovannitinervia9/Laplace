// Tests for unit_diagonal_inverse_pdmat (include/laplace/pdmat/unit_diagonal_inverse.hpp).
#include <doctest/doctest.h>

#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/graph.hpp>
#include <laplace/pdmat/unit_diagonal_inverse.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include "correlation_reference.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

namespace lp = laplace::pdmat;

template <class S>
void check_host_identities(const S& s, const std::vector<double>& theta) {
  const int p = s.dim;
  const int np = lp::packed_size(p);
  std::vector<double> m(np), mi(np), l(np), w(std::max(1, s.scratch_size()));
  s.matrix(theta.data(), m.data(), w.data());
  s.inverse(theta.data(), mi.data(), w.data());
  s.cholesky(theta.data(), l.data(), w.data());

  auto at = [&](const std::vector<double>& a, int i, int j) {
    return i >= j ? a[lp::packed_index(i, j)] : a[lp::packed_index(j, i)];
  };

  double err_inv = 0.0;
  double err_chol = 0.0;
  for (int i = 0; i < p; ++i) {
    CHECK(mi[lp::packed_index(i, i)] == 1.0);
    for (int j = 0; j < p; ++j) {
      double prod = 0.0;
      for (int k = 0; k < p; ++k) prod += at(m, i, k) * at(mi, k, j);
      err_inv = std::fmax(err_inv, std::fabs(prod - (i == j ? 1.0 : 0.0)));
      double ll = 0.0;
      for (int k = 0; k <= std::min(i, j); ++k) ll += l[lp::packed_index(i, k)] * l[lp::packed_index(j, k)];
      err_chol = std::fmax(err_chol, std::fabs(ll - at(m, i, j)));
    }
  }
  CHECK(err_inv < 1e-12);
  CHECK(err_chol < 1e-12);

  // Diagonal of M^-1 derivatives must be exactly 0.
  int i1[1] = {0};
  int i2[2] = {0, 0};
  std::vector<double> d1(np), d2(np);
  CHECK(s.inverse_d1(theta.data(), i1, d1.data(), w.data()));
  CHECK(s.inverse_d2(theta.data(), i2, d2.data(), w.data()));
  for (int i = 0; i < p; ++i) {
    CHECK(d1[lp::packed_index(i, i)] == 0.0);
    CHECK(d2[lp::packed_index(i, i)] == 0.0);
  }

  std::vector<double> recovered(s.n_params());
  s.params_from_matrix(m.data(), recovered.data());
  for (int k = 0; k < s.n_params(); ++k) CHECK(std::fabs(recovered[k] - theta[k]) < 1e-9);
}

}  // namespace

TEST_CASE("correlation structures: unit_diagonal_inverse reference cases") {
  // about twice the errors measured with gcc; rows M, M^-1, L, log det, columns orders 0 to 6

  const lp::unit_diagonal_inverse_pdmat<lp::ar1_pdmat> inv_ar1(lp::ar1_pdmat(4));
  const double bound_inv_ar1[4][7] = {{4, 4, 4, 4, 7.3, 6.4, 20},
      {4, 4.1, 7.7, 38, 170, 790, 3800},
      {4, 4, 6, 14, 41, 68, 360},
      {23, 4.1, 6.3, 28, 120, 470, 1900}};
  laplace_test_corr::check_case("inv_ar1", inv_ar1, bound_inv_ar1);

  const lp::unit_diagonal_inverse_pdmat<lp::unstructured_corr_pdmat> inv_corr(lp::unstructured_corr_pdmat(3));
  const double bound_inv_corr[4][7] = {{4, 5.7, 7.5, 14, 23, 28, 54},
      {4, 4, 12, 57, 440, 2000, 3600},
      {4, 4, 4.1, 11, 39, 160, 760},
      {5.8, 4, 4, 27, 83, 65, 660}};
  laplace_test_corr::check_case("inv_corr", inv_corr, bound_inv_corr);

  const lp::graph_pdmat chain(4, {{1, 0}, {2, 1}, {3, 2}});
  const lp::unit_diagonal_inverse_pdmat<lp::graph_pdmat> inv_graph(chain);
  const double bound_inv_graph[4][7] = {{4, 4, 4, 8.2, 15, 160, 84},
      {4, 4, 6.4, 8, 30, 24, 85},
      {4, 4, 4, 5.1, 20, 28, 45},
      {5.7, 4, 5.4, 4, 15, 8.5, 26}};
  laplace_test_corr::check_case("inv_graph", inv_graph, bound_inv_graph);
}

TEST_CASE("correlation structures: unit_diagonal_inverse host identities and zeros") {
  const lp::unit_diagonal_inverse_pdmat<lp::ar1_pdmat> inv_ar1(lp::ar1_pdmat(4));
  check_host_identities(inv_ar1, {0.3});
  check_host_identities(inv_ar1, {-1.2});

  const lp::unit_diagonal_inverse_pdmat<lp::unstructured_corr_pdmat> inv_corr(lp::unstructured_corr_pdmat(3));
  check_host_identities(inv_corr, {0.2, -0.4, 0.5});
  check_host_identities(inv_corr, {1.5, -1.0, 0.8});

  const lp::graph_pdmat chain(4, {{1, 0}, {2, 1}, {3, 2}});
  const lp::unit_diagonal_inverse_pdmat<lp::graph_pdmat> inv_graph(chain);
  const std::vector<double> th = {0.5, -0.7, 0.4};
  check_host_identities(inv_graph, th);

  // Zeros of the underlying graph structure are preserved exactly in M and its derivatives.
  const int np = lp::packed_size(4);
  std::vector<double> m(np), dm(np), w(inv_graph.scratch_size());
  inv_graph.matrix(th.data(), m.data(), w.data());
  int i1[1] = {1};
  CHECK(inv_graph.matrix_d1(th.data(), i1, dm.data(), w.data()));
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < i; ++j)
      if (!chain.has_edge(i, j)) {
        CHECK(m[lp::packed_index(i, j)] == 0.0);
        CHECK(dm[lp::packed_index(i, j)] == 0.0);
      }
}
