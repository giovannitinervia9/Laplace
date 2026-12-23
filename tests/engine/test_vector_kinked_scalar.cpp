// The criterion of a scalar Gaussian with a lasso and the cubic correction, against the same model written as a
// multivariate Gaussian with d = 1: value, gradient and Hessian, on both integrals of the near law.
#include "vector_kinked_common.hpp"

namespace {

using namespace vector_kinked_test;

using both_list = le::distrib_list<ld::gaussian1_distrib, mvg1_t>;

struct evaluation {
  std::vector<double> value, gradient, hessian;
  long near = 0;
};

evaluation evaluate(const le::row_model& m, le::marginal_kink_integral route) {
  const std::vector<le::penalty_term> pen = {
      engine_test::univariate_prior(ld::laplace1_distrib{}, 1, 4, 1, {-1}, {1.0 / 25.0}),
      engine_test::univariate_prior(ld::gaussian1_distrib{}, 6, 1, 1, {0}, {1.0})};
  le::laplace_marginal_criterion<both_list> c(m, pen, {le::penalty_hyperparameter{engine_test::log_link()}}, {0}, {},
                                              std::vector<double>(7, 0.0), tight());
  c.set_kink_orthant_limit(4);
  c.set_kink_integral(route);
  c.set_kink_correction(le::marginal_kink_correction::cubic);
  lo::optimizer_vector g("g", 2);
  lo::dense_curvature_matrix H("H", 2, 2);
  evaluation e;
  e.value = {c.value_gradient_curvature(vec({std::log(0.5), 1.0}), g, H)};
  REQUIRE(std::isfinite(e.value[0]));
  e.near = c.counts().kink_coordinates_near;
  e.gradient = {g(0), g(1)};
  e.hessian = {H(0, 0), H(0, 1), H(1, 0), H(1, 1)};
  return e;
}

double difference(const std::vector<double>& a, const std::vector<double>& b) {
  double d = 0.0, scale = 1.0;
  for (std::size_t i = 0; i < a.size(); ++i) d = std::max(d, std::abs(a[i] - b[i])), scale = std::max(scale, std::abs(b[i]));
  return d / scale;
}

}  // namespace

TEST_CASE("engine vector kinked: d = 1 against the scalar Gaussian, a lasso with the cubic correction") {
  constexpr int n = 200;
  constexpr double bound = 1e-14;
  engine_test::rng r(2026122364ULL);
  std::vector<double> one(n, 1.0), z(n), y(n);
  std::vector<std::vector<double>> x(4, std::vector<double>(n));
  for (int i = 0; i < n; ++i) {
    for (auto& c : x) c[i] = r.norm();
    z[i] = r.unif() - 0.5;
    y[i] = 1.0 + 0.8 * x[0][i] + std::exp(-0.2 + 0.8 * z[i]) * r.norm();
  }
  le::row_model_spec s;
  s.n_predictors = 2;
  s.y = y;
  s.n_global = 7;
  s.design = {le::design_column(0, one, 0),  le::design_column(0, x[0], 1), le::design_column(0, x[1], 2),
              le::design_column(0, x[2], 3), le::design_column(0, x[3], 4), le::design_column(1, one, 5),
              le::design_column(1, z, 6)};
  le::row_model_spec v = s;
  s.distrib = 0;
  s.nodes = {make_link_node(1, lb::scalar_bijector_map::log)};
  s.param_value = {0, 2};
  v.distrib = 1;
  v.response_dimension = 1;
  v.param_value = {0, 1};
  v.distrib_instance = le::make_row_distrib_instance(mvg1_t(log_chol(1)));
  const le::row_model ms = le::build_row_model(s, 2, 8), mv = le::build_row_model(v, 2, 8);
  for (const auto route : {le::marginal_kink_integral::orthant_sum, le::marginal_kink_integral::expectation_propagation}) {
    const evaluation a = evaluate(mv, route), b = evaluate(ms, route);
    const double ev = difference(a.value, b.value), eg = difference(a.gradient, b.gradient), eh = difference(a.hessian, b.hessian);
    MESSAGE("d = 1, route ", static_cast<int>(route), ": near ", a.near, ", value ", ev, ", gradient ", eg, ", Hessian ", eh);
    CHECK(a.near >= 1);
    CHECK(a.near == b.near);
    CHECK(ev <= bound);
    CHECK(eg <= bound);
    CHECK(eh <= bound);
  }
}
