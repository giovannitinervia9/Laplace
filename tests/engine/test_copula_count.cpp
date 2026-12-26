// Engine tests for a Gaussian copula with two Poisson components: inner fit and objective derivatives.
#include "vector_fit_common.hpp"

#include <laplace/distrib/elliptical_copula.hpp>
#include <laplace/distrib/poisson.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

using namespace vector_fit_test;
using corr = lp::unstructured_corr_pdmat;
using law_t = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<corr>, ld::poisson_distrib>;
using count_list = le::distrib_list<law_t>;

le::row_model_spec make_count_spec(int n, const double* true_par, std::uint64_t seed) {
  const law_t law(corr(2), {0, 0});
  std::vector<double> y(static_cast<std::size_t>(2 * n));
  std::vector<double> w(static_cast<std::size_t>(std::max(1, law.rng_scratch_size())));
  for (int i = 0; i < n; ++i) {
    law.rng(true_par, seed, static_cast<std::uint64_t>(i), &y[static_cast<std::size_t>(2 * i)], w.data());
  }

  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  le::row_model_spec s;
  s.n_predictors = 3;
  s.distrib = 0;
  s.response_dimension = 2;
  s.y = std::move(y);
  s.n_global = 3;
  for (int r = 0; r < 3; ++r) s.design.push_back(le::design_column(r, one, r));
  s.nodes = {make_link_node(0, lb::scalar_bijector_map::log), make_link_node(1, lb::scalar_bijector_map::log)};
  s.param_value = {3, 4, 2};
  s.distrib_instance = le::make_row_distrib_instance(law);
  return s;
}

}  // namespace

TEST_CASE("engine copula count: two Poisson components fit and objective derivatives") {
  constexpr int n = 200;
  constexpr int P = 3;
  const double true_par[P] = {2.5, 4.0, 0.5};
  const std::vector<double> x_true = {std::log(true_par[0]), std::log(true_par[1]), true_par[2]};

  const le::row_model_spec s = make_count_spec(n, true_par, 2026122501ULL);
  const le::row_model m = le::build_row_model(s, 3, 8);
  const std::vector<double> start = le::row_model_start_value<count_list>(m);

  le::row_model_objective<count_list, lo::dense_curvature_matrix> o(m, {});
  const auto fit = le::fit_inner(o, vec(start), tight()).optimizer;
  REQUIRE(lo::optimizer_succeeded(fit.status));

  lo::optimizer_vector g("g", P);
  lo::dense_curvature_matrix H("H", P, P);
  const double f_opt = o.value_gradient_curvature(fit.point, g, H);
  const double f_true = o.value_gradient_curvature(vec(x_true), g, H);
  (void)o.value_gradient_curvature(fit.point, g, H);

  double g_inf = 0.0;
  for (int i = 0; i < P; ++i) g_inf = std::fmax(g_inf, std::fabs(g(i)));
  MESSAGE("f_opt=", f_opt, " f_true=", f_true, " grad_inf=", g_inf);
  CHECK(g_inf < 1e-6);
  CHECK(f_opt <= f_true);

  // Gradient and Hessian at another point against central differences.
  const std::vector<double> x_chk = {std::log(2.0), std::log(3.5), 0.3};
  lo::optimizer_vector g0("g0", P), gp("gp", P), gm("gm", P);
  lo::dense_curvature_matrix H0("H0", P, P), Htmp("Htmp", P, P);
  (void)o.value_gradient_curvature(vec(x_chk), g0, H0);

  constexpr double h = 1e-6;
  for (int j = 0; j < P; ++j) {
    std::vector<double> xp = x_chk, xm = x_chk;
    xp[static_cast<std::size_t>(j)] += h;
    xm[static_cast<std::size_t>(j)] -= h;
    const double fp = o.value_gradient_curvature(vec(xp), gp, Htmp);
    const double fm = o.value_gradient_curvature(vec(xm), gm, Htmp);
    const double g_fd = (fp - fm) / (2.0 * h);
    CHECK(std::fabs(g0(j) - g_fd) <= 1e-7 * std::fmax(1.0, std::fabs(g0(j))));
    for (int i = 0; i < P; ++i) {
      const double h_fd = (gp(i) - gm(i)) / (2.0 * h);
      CHECK(std::fabs(H0(i, j) - h_fd) <= 1e-6 * std::fmax(1.0, std::fabs(H0(i, j))));
    }
  }
}
