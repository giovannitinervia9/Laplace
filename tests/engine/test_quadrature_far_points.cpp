// Engine adaptive Gauss-Hermite quadrature where the far points of an effect with heavy tails put a mean at 0 or at infinity:
// the derivatives against central differences, and the value with many points against that with more.
#include "quadrature_common.hpp"

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/exponential.hpp>

using namespace quadrature_test;

namespace {

template <class List>
void check_far_points(const le::row_model_spec& spec, std::initializer_list<int> points,
                      int n_params = 1) {
  const auto model = le::build_row_model(spec, n_params, 7);
  const std::vector<double> u = {-0.35, std::log(2.5), 0.20, -0.40};
  const std::vector<double> x0(static_cast<std::size_t>(model.n_coordinates()), 0.0);
  const int A = static_cast<int>(u.size());
  double last = 0.0;
  for (const int K : points) {
    CAPTURE(K);
    auto setup = build_penalty(spec, {margin_law::student}, coupling_kind::separate, true);
    le::quadrature_criterion<List> crit(model, std::move(setup.penalties), std::move(setup.hyper), {0, 1}, {},
                                                x0, tight());
    crit.integrate_by_points(std::move(setup.effects), K);
    lo::optimizer_vector g("g", A), gp("gp", A), gm("gm", A);
    lo::dense_curvature_matrix H("H", A, A);
    const double V = crit.value_gradient_curvature(vec(u), g, H);
    REQUIRE(std::isfinite(V));
    if (K > 41) CHECK(std::abs(V - last) <= 1.5e-4);  // 1.2e-4 with the exponential response
    last = V;
    double worst_g = 0.0, worst_H = 0.0;
    const double h = 1e-4;
    for (int a = 0; a < A; ++a) {
      REQUIRE(std::isfinite(g(a)));
      auto up = u, um = u;
      up[static_cast<std::size_t>(a)] += h, um[static_cast<std::size_t>(a)] -= h;
      const double vp = crit.value_gradient(vec(up), gp), vm = crit.value_gradient(vec(um), gm);
      worst_g = std::max(worst_g, std::abs(g(a) - (vp - vm) / (2.0 * h)));
      for (int b = 0; b < A; ++b) {
        REQUIRE(std::isfinite(H(b, a)));
        worst_H = std::max(worst_H, std::abs(H(b, a) - (gp(b) - gm(b)) / (2.0 * h)));
      }
    }
    MESSAGE(std::string("K="), K, ": V ", V, ", gradient against differences ", worst_g, ", Hessian ", worst_H);
    CHECK(worst_g <= 5e-8);
    CHECK(worst_H <= 5e-8);
  }
}

}  // namespace

TEST_CASE("engine quadrature: far points with counts") {
  check_far_points<le::distrib_list<ld::poisson_distrib>>(
      poisson_spec(1, {{2.0, 0.0, 3.0}, {0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}}, default_x()), {15, 31, 41, 51, 61, 91});
}

TEST_CASE("engine quadrature: far points with a positive response") {
  check_far_points<le::distrib_list<ld::exponential_distrib>>(
      one_predictor_spec(0, log_link(), 1, {{1.3, 0.4, 2.0}, {0.2, 0.7, 0.1}, {3.0, 1.0, 5.0}}, default_x()),
      {15, 31, 41, 51, 61, 91});
}

// The zeros of a law adjusted at 0 do not depend on the mean, so a group of zeros keeps its likelihood where the mean is
// infinite, and a group of ones where the mean is 0.
TEST_CASE("engine quadrature: far points with a probability of zero of its own") {
  auto m = one_predictor_spec(0, log_link(), 1,
                              {{2.0, 0.0, 3.0}, {0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {1.0, 1.0, 1.0}},
                              {{-1.0, 0.0, 1.0}, {-1.0, 0.0, 1.0}, {-1.0, 0.0, 1.0}, {-1.0, 0.0, 1.0}});
  m.n_predictors = 2;
  m.design[1] = le::design_column(1, std::vector<double>(m.y.size(), 1.0), 1);
  m.param_value = {2, 1};
  m.distrib_instance = le::make_row_distrib_instance(ld::zero_adjusted(ld::poisson_distrib{1.0}, 0.0));
  check_far_points<le::distrib_list<ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::adjusted>>>(
      m, {15, 41, 91}, 2);
}

TEST_CASE("engine quadrature: far points with inflated zeros") {
  auto m = one_predictor_spec(0, log_link(), 1, {{2.0, 0.0, 3.0}, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}}, default_x());
  m.n_predictors = 2;
  m.design[1] = le::design_column(1, std::vector<double>(m.y.size(), 1.0), 1);
  m.param_value = {2, 1};
  using inflated_poisson = ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::inflated>;
  m.distrib_instance = le::make_row_distrib_instance(
      inflated_poisson{.parent = ld::poisson_distrib{1.0}, .atom_alr = {0.0}, .point = {0.0}});
  check_far_points<le::distrib_list<inflated_poisson>>(
      m, {15, 41, 91}, 2);
}
