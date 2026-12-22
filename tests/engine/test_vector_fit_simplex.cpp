// Inner fits of simplex laws: multinomial against closed-form group log-ratios, and
// 2-category Dirichlet against the scalar beta_distrib.
#include "vector_fit_common.hpp"

#include <laplace/distrib/beta.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

using namespace vector_fit_test;

constexpr double bound_estimate = 1e-13;
constexpr double bound_value = 5e-14;

using simplex_distribs = le::distrib_list<mult_t, dir_t>;
using beta_distribs = le::distrib_list<ld::beta_distrib>;

}  // namespace

TEST_CASE("engine vector: multinomial fit against closed-form group log-ratios") {
  constexpr int K = 4;
  constexpr int trials = 25;
  constexpr int G = 3;
  constexpr int per_group = 40;
  constexpr int n = G * per_group;
  constexpr int P = K - 1;
  engine_test::rng r(2026122204ULL);

  const double probs[G][K] = {
      {0.15, 0.25, 0.35, 0.25},
      {0.40, 0.20, 0.15, 0.25},
      {0.20, 0.35, 0.25, 0.20},
  };

  std::vector<double> y(static_cast<std::size_t>(n) * K, 0.0);
  std::vector<int> group(n, 0);
  double totals[G][K] = {};
  for (int i = 0; i < n; ++i) {
    const int g = i / per_group;
    group[static_cast<std::size_t>(i)] = g;
    for (int t = 0; t < trials; ++t) {
      const double u = r.unif();
      double cdf = 0.0;
      int cat = K - 1;
      for (int c = 0; c < K - 1; ++c) {
        cdf += probs[g][c];
        if (u < cdf) {
          cat = c;
          break;
        }
      }
      y[static_cast<std::size_t>(i) * K + cat] += 1.0;
      totals[g][cat] += 1.0;
    }
  }

  le::row_model_spec s;
  s.n_predictors = P;
  s.distrib = 0;
  s.response_dimension = K;
  s.y = y;
  s.n_global = G * P;
  for (int a = 0; a < P; ++a) add_factor_design(s, a, group, G, G * a);
  s.param_value = {0, 1, 2};
  s.distrib_instance = le::make_row_distrib_instance(mult_t(K, static_cast<double>(trials)));

  const le::row_model m = le::build_row_model(s, P, 8);
  double obj = 0.0;
  const std::vector<double> est = fit_from_data<simplex_distribs>(m, obj);

  std::vector<double> closed(static_cast<std::size_t>(G * P), 0.0);
  for (int a = 0; a < P; ++a) {
    const double base = std::log(totals[0][a] / totals[0][K - 1]);
    closed[static_cast<std::size_t>(G * a)] = base;
    for (int g = 1; g < G; ++g)
      closed[static_cast<std::size_t>(G * a + g)] = std::log(totals[g][a] / totals[g][K - 1]) - base;
  }

  double err = 0.0;
  for (std::size_t j = 0; j < closed.size(); ++j)
    err = std::max(err, std::abs(est[j] - closed[j]) / (1.0 + std::abs(closed[j])));
  MESSAGE("multinomial 4 categories: max relative estimate error ", err);
  CHECK(err <= bound_estimate);
}

TEST_CASE("engine vector: 2-category dirichlet fit matches scalar beta_distrib") {
  constexpr int n = 200;
  engine_test::rng r(2026122205ULL);

  std::vector<double> one(n, 1.0), x(n), u(n), y_dir(static_cast<std::size_t>(n) * 2);
  for (int i = 0; i < n; ++i) {
    x[static_cast<std::size_t>(i)] = r.unif() - 0.5;
    const double eta = 0.3 + 0.5 * x[static_cast<std::size_t>(i)] + 0.8 * r.norm();
    const double ui = 1.0 / (1.0 + std::exp(-eta));
    u[static_cast<std::size_t>(i)] = ui;
    y_dir[static_cast<std::size_t>(i) * 2] = ui;
    y_dir[static_cast<std::size_t>(i) * 2 + 1] = 1.0 - ui;
  }

  // Dirichlet(2): eta on predictor 0 (direct), phi on predictor 1 through log link.
  le::row_model_spec sd;
  sd.n_predictors = 2;
  sd.distrib = 1;
  sd.response_dimension = 2;
  sd.y = y_dir;
  sd.n_global = 4;
  sd.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2),
               le::design_column(1, x, 3)};
  sd.nodes = {make_link_node(1, lb::scalar_bijector_map::log)};
  sd.param_value = {0, 2};
  sd.distrib_instance = le::make_row_distrib_instance(dir_t(2));
  const le::row_model md = le::build_row_model(sd, 2, 8);

  // Scalar beta_distrib: mu on predictor 0 through logit link, phi on predictor 1 through log link.
  le::row_model_spec sb;
  sb.n_predictors = 2;
  sb.distrib = 0;
  sb.y = u;
  sb.n_global = 4;
  sb.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2),
               le::design_column(1, x, 3)};
  sb.nodes = {make_link_node(0, lb::scalar_bijector_map::logit), make_link_node(1, lb::scalar_bijector_map::log)};
  sb.param_value = {2, 3};
  const le::row_model mb = le::build_row_model(sb, 2, 8);

  double obj_d = 0.0, obj_b = 0.0;
  const std::vector<double> est_d = fit_from_data<simplex_distribs>(md, obj_d);
  const std::vector<double> est_b = fit_from_data<beta_distribs>(mb, obj_b);

  double est_err = 0.0;
  for (std::size_t j = 0; j < est_b.size(); ++j)
    est_err = std::max(est_err, std::abs(est_d[j] - est_b[j]) / (1.0 + std::abs(est_b[j])));
  const double val_err = std::abs(obj_d - obj_b) / std::abs(obj_b);

  MESSAGE("dirichlet(2) vs beta: max relative estimate diff ", est_err, ", objective rel diff ", val_err);
  CHECK(est_err <= bound_estimate);
  CHECK(val_err <= bound_value);
}
