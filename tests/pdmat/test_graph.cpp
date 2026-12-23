// Tests for graph_pdmat (include/laplace/pdmat/graph.hpp).
#include <doctest/doctest.h>

#include <laplace/pdmat/graph.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include "correlation_reference.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace {

namespace lp = laplace::pdmat;

void check_graph_host(const lp::graph_pdmat& g, const std::vector<double>& theta) {
  const int p = g.dim;
  const int np = lp::packed_size(p);
  std::vector<double> m(np), mi(np), l(np), w(std::max(1, g.scratch_size()));
  g.matrix(theta.data(), m.data(), w.data());
  g.inverse(theta.data(), mi.data(), w.data());
  g.cholesky(theta.data(), l.data(), w.data());

  auto at = [&](const std::vector<double>& a, int i, int j) {
    return i >= j ? a[lp::packed_index(i, j)] : a[lp::packed_index(j, i)];
  };

  double err_inv = 0.0;
  double err_chol = 0.0;
  for (int i = 0; i < p; ++i) {
    CHECK(m[lp::packed_index(i, i)] == 1.0);
    for (int j = 0; j < i; ++j)
      if (!g.has_edge(i, j)) CHECK(m[lp::packed_index(i, j)] == 0.0);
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

  if (g.n_params() > 0) {
    int i1[1] = {0};
    int i2[2] = {0, g.n_params() - 1};
    std::vector<double> d1(np), d2(np);
    CHECK(g.matrix_d1(theta.data(), i1, d1.data(), w.data()));
    CHECK(g.matrix_d2(theta.data(), i2, d2.data(), w.data()));
    for (int i = 0; i < p; ++i) {
      CHECK(d1[lp::packed_index(i, i)] == 0.0);
      CHECK(d2[lp::packed_index(i, i)] == 0.0);
      for (int j = 0; j < i; ++j)
        if (!g.has_edge(i, j)) {
          CHECK(d1[lp::packed_index(i, j)] == 0.0);
          CHECK(d2[lp::packed_index(i, j)] == 0.0);
        }
    }
  }

  std::vector<double> recovered(g.n_params());
  g.params_from_matrix(m.data(), recovered.data());
  for (int k = 0; k < g.n_params(); ++k) CHECK(std::fabs(recovered[k] - theta[k]) < 1e-9);
}

}  // namespace

TEST_CASE("correlation structures: graph_pdmat reference cases") {
  // about twice the errors measured with gcc; rows M, M^-1, L, log det, columns orders 0 to 6

  const lp::graph_pdmat chain(4, {{1, 0}, {2, 1}, {3, 2}});
  const double bound_chain[4][7] = {{4, 4, 4, 4, 8.7, 8.5, 16},
      {4, 4, 4, 7.5, 35, 95, 340},
      {4, 4, 4, 4.2, 7.1, 11, 16},
      {4, 4, 4, 4, 4, 5.5, 5.2}};
  laplace_test_corr::check_case("chain", chain, bound_chain);

  const lp::graph_pdmat cycle(5, {{1, 0}, {2, 1}, {3, 2}, {4, 0}, {4, 3}});
  const double bound_cycle[4][7] = {{4, 4, 4, 4, 7.1, 9.5, 16},
      {4.1, 7.7, 11, 14, 29, 36, 190},
      {4, 4, 4, 4.8, 7.1, 11, 16},
      {4, 4, 4, 4, 4, 9.9, 5}};
  laplace_test_corr::check_case("cycle", cycle, bound_cycle);
}

TEST_CASE("correlation structures: graph_pdmat host identities and complete graph") {
  const lp::graph_pdmat chain(4, {{1, 0}, {2, 1}, {3, 2}});
  check_graph_host(chain, {0.2, -0.25, 0.18});
  check_graph_host(chain, {0.9, -1.1, 0.85});

  const lp::graph_pdmat cycle(5, {{1, 0}, {2, 1}, {3, 2}, {4, 0}, {4, 3}});
  check_graph_host(cycle, {0.8, -1.0, 0.9, -0.7, 1.1});

  // Complete graph on 3 nodes matches unstructured_corr_pdmat at params_from_matrix.
  const lp::graph_pdmat k3(3, {{1, 0}, {2, 0}, {2, 1}});
  const lp::unstructured_corr_pdmat uc(3);
  const std::vector<double> u_corr = {0.4, -0.6, 0.8};
  std::vector<double> m_uc(lp::packed_size(3)), m_g(lp::packed_size(3));
  std::vector<double> w_uc(uc.scratch_size()), w_g(k3.scratch_size());
  uc.matrix(u_corr.data(), m_uc.data(), w_uc.data());
  std::vector<double> th_g(k3.n_params());
  k3.params_from_matrix(m_uc.data(), th_g.data());
  k3.matrix(th_g.data(), m_g.data(), w_g.data());
  for (int e = 0; e < lp::packed_size(3); ++e) CHECK(std::fabs(m_g[e] - m_uc[e]) < 1e-13);
}

TEST_CASE("correlation structures: graph_pdmat constructor validation") {
  CHECK_THROWS_AS(lp::graph_pdmat(0, {}), std::invalid_argument);
  CHECK_THROWS_AS(lp::graph_pdmat(-2, {}), std::invalid_argument);
  CHECK_THROWS_AS(lp::graph_pdmat(17, {}), std::invalid_argument);
  CHECK_THROWS_AS(lp::graph_pdmat(4, {{-1, 0}}), std::invalid_argument);
  CHECK_THROWS_AS(lp::graph_pdmat(4, {{0, 4}}), std::invalid_argument);
  CHECK_THROWS_AS(lp::graph_pdmat(4, {{2, 2}}), std::invalid_argument);
  CHECK_THROWS_AS(lp::graph_pdmat(4, {{1, 0}, {1, 0}}), std::invalid_argument);
  CHECK_THROWS_AS(lp::graph_pdmat(4, {{1, 0}, {0, 1}}), std::invalid_argument);
}
