// Tests of unit_diagonal_scaled_pdmat over unit_diagonal_inverse_pdmat<graph_pdmat>.
#include <doctest/doctest.h>

#include <laplace/pdmat/graph.hpp>

#include "correlation_reference.hpp"
#include "scaled_inverse_common.hpp"

#include <algorithm>
#include <vector>

namespace lp = laplace::pdmat;
namespace sit = scaled_inverse_test;

namespace {

// About twice the errors measured with gcc, in units of 2^-52 of the largest entry with the scales taken out;
// rows M, M^-1, L, log det, columns orders 0 to 6.
constexpr double bound_inv_scaled_graph[4][7] = {{4, 4, 4.1, 7.8, 14, 160, 58},
    {4, 4, 4, 4, 4, 13, 11},
    {4, 4, 4, 4.8, 13, 27, 43},
    {14, 4, 5.1, 4, 4, 4.1, 25}};

}  // namespace

TEST_CASE("correlation structures: scaled unit_diagonal_inverse reference cases, graph") {
  const lp::graph_pdmat chain(4, {{1, 0}, {2, 1}, {3, 2}});
  const auto s = sit::make_scaled_inverse(chain);
  laplace_test_corr::check_case("inv_scaled_graph", s, bound_inv_scaled_graph, 4);
}

TEST_CASE("correlation structures: scaled unit_diagonal_inverse scales and starts, graph") {
  const lp::graph_pdmat chain(4, {{1, 0}, {2, 1}, {3, 2}});
  const auto s = sit::make_scaled_inverse(chain);
  sit::check_scales_and_starts(s, {0.2, -0.3, 0.5, -0.1, 0.5, -0.7, 0.4}, 1e-9);
  sit::check_scales_and_starts(s, {6.8, -7.2, 0.3, 2.1, 0.5, -0.7, 0.4}, 1e-9);
}

TEST_CASE("correlation structures: scaled unit_diagonal_inverse zeros, graph") {
  const lp::graph_pdmat chain(4, {{1, 0}, {2, 1}, {3, 2}});
  const auto s = sit::make_scaled_inverse(chain);
  const std::vector<std::vector<double>> thetas = {
      {0.2, -0.3, 0.5, -0.1, 0.5, -0.7, 0.4},
      {6.8, -7.2, 0.3, 2.1, 0.5, -0.7, 0.4},
  };
  const int np = lp::packed_size(4);
  const int q = s.n_params();
  std::vector<double> buf(np), w(std::max(1, s.scratch_size()));

  auto check_non_edges = [&]() {
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < i; ++j)
        if (!chain.has_edge(i, j)) CHECK(buf[lp::packed_index(i, j)] == 0.0);
  };

  for (const auto& th : thetas) {
    s.matrix(th.data(), buf.data(), w.data());
    check_non_edges();

    for (int k = 0; k < q; ++k) {
      const int i1[1] = {k};
      if (s.matrix_d1(th.data(), i1, buf.data(), w.data())) check_non_edges();
    }

    for (int k1 = 0; k1 < q; ++k1) {
      for (int k2 = k1; k2 < q; ++k2) {
        const int i2[2] = {k1, k2};
        if (s.matrix_d2(th.data(), i2, buf.data(), w.data())) check_non_edges();
      }
    }

    for (int k = 0; k < q; ++k) {
      const int i6[6] = {k, k, k, k, k, k};
      if (s.matrix_d6(th.data(), i6, buf.data(), w.data())) check_non_edges();
    }
  }
}
