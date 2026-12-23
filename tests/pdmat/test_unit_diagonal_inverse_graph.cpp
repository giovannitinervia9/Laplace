// Reference cases of unit_diagonal_inverse_pdmat (include/laplace/pdmat/unit_diagonal_inverse.hpp) over
// graph_pdmat. One structure per file: nvcc takes minutes on each.
#include <doctest/doctest.h>

#include <laplace/pdmat/graph.hpp>
#include <laplace/pdmat/unit_diagonal_inverse.hpp>

#include "correlation_reference.hpp"

namespace lp = laplace::pdmat;

TEST_CASE("correlation structures: unit_diagonal_inverse reference cases, graph") {
  // about twice the errors measured with gcc, or 1.5 times those of the CUDA build where these are larger;
  // rows M, M^-1, L, log det, columns orders 0 to 6

  const lp::graph_pdmat chain(4, {{1, 0}, {2, 1}, {3, 2}});
  const lp::unit_diagonal_inverse_pdmat<lp::graph_pdmat> inv_graph(chain);
  const double bound_inv_graph[4][7] = {{4, 4, 4, 8.2, 15, 160, 84},
      {4, 4, 6.4, 13, 30, 24, 85},
      {4, 4, 4, 5.1, 20, 28, 45},
      {5.7, 4, 5.4, 4, 15, 8.5, 26}};
  laplace_test_corr::check_case("inv_graph", inv_graph, bound_inv_graph);
}
