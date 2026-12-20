// The Laplace criterion of a latent class per group (Poisson, K = 2, a random intercept per group, one group nearly
// certainly of class 1) against the mpmath reference (tools/reference/engine_latent_class_reference.py: the sum over
// the classes, an inner Newton and V' and V'' by numerical differentiation at 40 and 60 digits): V, V', V'' and the
// inner mode at u0 = log 0.4 on the dense, selected and automatic inverse routes. V' reads the outer pass of order 3
// and V'' the pass of order 4.
#include "latent_class_common.hpp"

#include <laplace/engine/marginal_criterion.hpp>

#include <cmath>

namespace {
using namespace latent_class_test;
namespace lo = laplace::optimizers;

lo::optimizer_vector vec(const std::vector<double>& v) {
  lo::optimizer_vector x("v", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  return nt;
}

std::vector<double> reference(const std::string& kind) {
  std::vector<double> v;
  for (const auto& c : read_csv("engine_latent_class_criterion_p2.csv"))
    if (c[0] == kind) v.push_back(hex(c[2]) + hex(c[3]));
  return v;
}
}  // namespace

TEST_CASE("latent class: the criterion against mpmath") {
  const auto s = latent_reference_spec("p2");
  const auto m = le::build_row_model(s, p2_mixture::n_params);
  const std::vector<le::penalty_term> pen = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{engine_test::log_link()}};
  // the inner objective of a mixture has several minima: from the reference's start (0.1, 0.25, 1.4, 0.35, 0, ...)
  // the engine's Newton reaches one with pi_0 = 1/3 (V 99.71), mpmath's another with pi_0 = 1/2 (V 99.45); the
  // start is the reference's mode rounded to one decimal, inside its basin
  const std::vector<double> x0 = {0.4, 0.3, 2.2, 0.4, 0.0, -0.3, -0.2, -0.1, -0.8, 0.4, 1.0};
  const double u0 = std::log(0.4);
  const auto V = reference("V"), dV = reference("dV"), d2V = reference("d2V"), xhat = reference("xhat");
  REQUIRE(V.size() == 1);
  REQUIRE(xhat.size() == x0.size());
  for (auto route : {le::latent_inverse_route::dense, le::latent_inverse_route::selected,
                     le::latent_inverse_route::automatic}) {
    le::laplace_marginal_criterion<latent_list<p2_mixture>> crit(m, pen, hyper, {}, {}, x0, tight());
    crit.set_latent_inverse_route(route);
    lo::optimizer_vector g("g", 1);
    lo::dense_curvature_matrix H("H", 1, 1);
    const double v = crit.value_gradient_curvature(vec({u0}), g, H);
    REQUIRE(std::isfinite(v));
    CHECK(std::isfinite(g(0)));
    CHECK(std::isfinite(H(0, 0)));
    const auto xh = crit.inner_point();
    double ex = 0.0;
    for (std::size_t j = 0; j < xh.size(); ++j)
      ex = std::max(ex, std::abs(xh[j] - xhat[j]) / std::max(1.0, std::abs(xhat[j])));
    const double ev = std::abs(v - V[0]) / std::max(1.0, std::abs(V[0])),
                 eg = std::abs(g(0) - dV[0]) / std::max(1.0, std::abs(dV[0])),
                 eh = std::abs(H(0, 0) - d2V[0]) / std::max(1.0, std::abs(d2V[0]));
    MESSAGE("route ", static_cast<int>(route), ": V ", v, " error ", ev, ", V' error ", eg, ", V'' error ", eh,
            ", xhat error ", ex);
    // gcc, every route: V 1.4e-16, V' 1.9e-16, V'' 1.8e-16, xhat 1.7e-16 (group 5 has |Delta| = 124 at the mode)
    CHECK(ev <= 1e-15);
    CHECK(eg <= 2e-15);
    CHECK(eh <= 1e-14);
    CHECK(ex <= 2e-15);
  }
  // a latent class per group has no expected information: the criterion refuses it in the determinant
  le::laplace_marginal_criterion<latent_list<p2_mixture>> crit(m, pen, hyper, {}, {}, x0, tight());
  CHECK_THROWS_AS(crit.set_determinant_information(le::marginal_determinant_information::expected),
                  std::invalid_argument);
}
