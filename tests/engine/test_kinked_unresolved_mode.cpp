// A kinked criterion refuses a mode whose off-kink decrement exceeds what the inner tolerance and the rounding of the
// inner objective allow, rather than returning a value dominated by cancellation between F and g~' H^-1 g~ / 2.

#include <doctest/doctest.h>

#include <laplace/distrib/laplace1.hpp>
#include <laplace/engine/marginal_criterion.hpp>

#include "engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace kinked_unresolved_mode_test {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
using namespace engine_test;
using criterion = le::laplace_marginal_criterion<engine_distribs>;

lo::optimizer_vector point(double a) {
  lo::optimizer_vector v("u", 1);
  v(0) = a;
  return v;
}

}  // namespace kinked_unresolved_mode_test

using namespace kinked_unresolved_mode_test;

TEST_CASE("kinked criterion: a mode that rounding does not resolve is refused") {
  rng r(11);
  const int n = 400, B = 8;
  std::vector<std::vector<double>> x(3, std::vector<double>(n));
  std::vector<std::vector<double>> bin(B, std::vector<double>(n, 0.0));
  std::vector<double> y(n);
  for (int i = 0; i < n; ++i) {
    for (auto& col : x) col[i] = r.norm();
    bin[i % B][i] = 1.0;
    y[i] = 1.3 + 0.37 * (i % B) + 0.5 * x[0][i] + 0.4 * r.norm();
  }
  le::row_model_spec q;
  q.n_predictors = 2, q.distrib = 0, q.n_global = B + 4, q.y = y;
  for (int b = 0; b < B; ++b) q.design.push_back(le::design_column(0, bin[b], b));
  for (int j = 0; j < 3; ++j) q.design.push_back(le::design_column(0, x[j], B + j));
  q.design.push_back(le::design_column(1, std::vector<double>(n, 1.0), B + 3));
  q.nodes = {link_node(1)}, q.param_value = {0, 2};
  const auto m = le::build_row_model(q, 2);
  std::vector<double> S(B * B, 0.0);
  for (int d = 0; d + 2 < B; ++d) {
    const double w[3] = {1.0, -2.0, 1.0};
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) S[(d + a) + B * (d + b)] += w[a] * w[b];
  }
  std::vector<le::penalty_term> pen = {
      smooth_prior(0, B, S, 0, 0.0),
      univariate_prior(ld::laplace1_distrib{}, B, 3, 1, {-1}, {1.0 / 0.2}),
  };
  std::vector<le::penalty_hyperparameter> h(1);
  lo::newton_optimizer<> inner;
  inner.stop_rule.tolerance = 1e-6;
  criterion c(m, pen, h, {}, {}, std::vector<double>(static_cast<std::size_t>(m.n_coordinates()), 0.0), inner);

  std::vector<double> us;
  for (int u = 0; u <= 44; u += 2) us.push_back(static_cast<double>(u));
  us.push_back(100.0);
  us.push_back(250.0);

  const double limit = 208.46671;
  const double inf = std::numeric_limits<double>::infinity();
  const double eps = std::numeric_limits<double>::epsilon();

  for (const double u : us) {
    const double v = c.value(point(u));
    INFO("u = ", u, ", V = ", v);
    if (u >= 14.0 && u <= 24.0) {
      CHECK(std::isfinite(v));
      CHECK(std::abs(v - limit) <= 0.01);
    }
    if (u == 24.0) CHECK(c.counts().kink_mode_not_resolved == 0);
    if (u >= 26.0) CHECK((v == inf || std::abs(v - limit) <= 0.5));
    if (std::isfinite(v)) {
      const double bound = 10.0 * std::max(1e-6, eps * std::abs(c.inner_value()));
      CHECK(c.inner_decrement() <= bound);
    }
  }
  CHECK(c.counts().kink_mode_not_resolved >= 1);
}
