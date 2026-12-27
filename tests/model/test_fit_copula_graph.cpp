// Gaussian copula with a graph structure on the inverse of its correlation, entered locally by enter_copula_form().
#include "fit_vector_common.hpp"

#include <laplace/distrib/elliptical_copula.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mvgaussian2.hpp>
#include <laplace/model/register_copula.hpp>
#include <laplace/pdmat/graph.hpp>
#include <laplace/pdmat/unit_diagonal_inverse.hpp>

#include <cmath>
#include <utility>
#include <vector>

namespace {

using namespace fit_vector_test;
namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;

using graph_copula =
    ld::elliptical_copula_distrib<ld::mvgaussian2_distrib<lp::unit_diagonal_inverse_pdmat<lp::graph_pdmat>>,
                                  ld::gaussian1_distrib>;

[[maybe_unused]] const bool entered = lm::enter_copula_form<graph_copula, le::distrib_list>({"gaussian1"});

lm::distrib_description copula_law(std::vector<std::pair<int, int>> pairs) {
  const lm::distrib_description g = lm::named_distrib("gaussian1");
  return lm::copula_distrib(
      {g, g, g}, lm::gaussian_coupling(lm::correlation_inverse_structure(lm::graph_correlation(std::move(pairs)))));
}

}  // namespace

TEST_CASE("fit: Gaussian copula with graph inverse correlation matches Gaussian closed forms") {
  const vector_data v = sample(200, {1.0, 0.0, 0.0, 0.5, 0.8, 0.0, 0.4, 0.3, 0.9}, 3, 106);

  const lm::fitted_model full = fitted(v, copula_law({{1, 2}, {1, 3}, {2, 3}}));
  check_close("full graph copula log-likelihood", full.conditional_log_likelihood(),
              gaussian_maximum(v, v.covariance), value_bound);

  matrix V = v.covariance;
  V[2] = V[6] = v.covariance[1] * v.covariance[5] / v.covariance[4];
  const matrix inv_v = invert(V, 3).inverse;
  check_close("inverse V (a, c) entry", inv_v[2], 0.0, 1e-12);
  check_close("inverse V (c, a) entry", inv_v[6], 0.0, 1e-12);

  const lm::fitted_model chain = fitted(v, copula_law({{1, 2}, {2, 3}}));
  check_close("chain graph copula log-likelihood", chain.conditional_log_likelihood(), gaussian_maximum(v, V),
              value_bound);
  CHECK(std::isfinite(free_value(chain, "precision_correlation[1]")));
  CHECK(std::isfinite(free_value(chain, "precision_correlation[2]")));

  const lm::result_table c = chain.correlation_table();  // (a, b), (a, c), (b, c)
  REQUIRE(c.row_count() == 3);
  const auto r = [&](std::size_t i, std::size_t j) { return V[i * 3 + j] / std::sqrt(V[i * 3 + i] * V[j * 3 + j]); };
  check_close("chain correlation (a, b)", c.numbers("estimate")[0], r(0, 1), estimate_bound);
  check_close("chain correlation (a, c)", c.numbers("estimate")[1], r(0, 2), estimate_bound);
  check_close("chain correlation (b, c)", c.numbers("estimate")[2], r(1, 2), estimate_bound);
}
