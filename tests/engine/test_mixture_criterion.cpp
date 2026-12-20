// The Laplace criterion of a two-component Poisson mixture regression with a random intercept against the
// mpmath reference written from the definition (tools/reference/engine_mixture_criterion.py: SymPy's
// derivatives of the log of the mixture's sum, inner Newton and V' and V'' by numerical differentiation at
// 40 and 60 digits): V, V', V'' and the inner mode at u0 = log 0.5 on the dense, selected and automatic
// inverse routes.
#include <doctest/doctest.h>

#include "mixture_common.hpp"

#include <fstream>
#include <sstream>
#include <string>

namespace {
using namespace mixture_test;
using list = le::distrib_list<poisson_mixture>;

le::row_model_spec reference_spec() {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/engine_mixture_criterion_data.csv");
  REQUIRE(in.good());
  std::string line;
  std::getline(in, line);
  le::row_model_spec m;
  m.n_predictors = 3;
  m.distrib = 0;
  m.n_global = 5;
  std::vector<double> x;
  while (std::getline(in, line)) {
    std::stringstream ss(line);
    std::string g, xs, ys;
    std::getline(ss, g, ','), std::getline(ss, xs, ','), std::getline(ss, ys, ',');
    m.group.push_back(std::stoi(g));
    x.push_back(std::strtod(xs.c_str(), nullptr));
    m.y.push_back(std::strtod(ys.c_str(), nullptr));
  }
  const int n = static_cast<int>(m.y.size());
  m.n_groups = 4, m.group_width = 1;
  std::vector<double> one(n, 1.0);
  m.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2),
              le::design_column(1, x, 3), le::design_column(2, one, 4)};
  m.design.push_back(le::design_group_effect(m, 0, one, 0));
  m.design.push_back(le::design_group_effect(m, 1, one, 0));
  m.nodes = {engine_test::link_node(0), engine_test::link_node(1)};
  m.distrib_instance = le::make_row_distrib_instance(poisson_mixture{});
  m.param_value = {3, 4, 2};
  return m;
}

std::vector<double> reference(const std::string& kind) {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/engine_mixture_criterion.csv");
  REQUIRE(in.good());
  std::string line;
  std::getline(in, line);
  std::vector<double> v;
  while (std::getline(in, line)) {
    std::stringstream ss(line);
    std::string k, i, hi, lo;
    std::getline(ss, k, ','), std::getline(ss, i, ','), std::getline(ss, hi, ','), std::getline(ss, lo, ',');
    if (k == kind) v.push_back(std::strtod(hi.c_str(), nullptr) + std::strtod(lo.c_str(), nullptr));
  }
  return v;
}
}  // namespace

TEST_CASE("engine mixture: the Poisson mixture's criterion against mpmath") {
  const auto s = reference_spec();
  const auto m = le::build_row_model(s, poisson_mixture::n_params, 7);
  const std::vector<le::penalty_term> pen = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{engine_test::log_link()}};
  const std::vector<double> x0 = {0.1, 0.3, 1.5, -0.2, -0.5, 0.0, 0.0, 0.0, 0.0};
  const double u0 = std::log(0.5);
  const auto V = reference("V"), dV = reference("dV"), d2V = reference("d2V"), xhat = reference("xhat");
  REQUIRE(xhat.size() == x0.size());
  for (auto route : {le::latent_inverse_route::dense, le::latent_inverse_route::selected,
                     le::latent_inverse_route::automatic}) {
    le::laplace_marginal_criterion<list> crit(m, pen, hyper, {}, {}, x0, tight());
    crit.set_latent_inverse_route(route);
    lo::optimizer_vector g("g", 1);
    lo::dense_curvature_matrix H("H", 1, 1);
    const double v = crit.value_gradient_curvature(vec({u0}), g, H);
    const auto xh = crit.inner_point();
    double ex = 0.0;
    for (std::size_t j = 0; j < xh.size(); ++j) ex = std::max(ex, std::abs(xh[j] - xhat[j]) / (1.0 + std::abs(xhat[j])));
    const double ev = std::abs(v - V[0]) / std::abs(V[0]), eg = std::abs(g(0) - dV[0]) / (1.0 + std::abs(dV[0])),
                 eh = std::abs(H(0, 0) - d2V[0]) / (1.0 + std::abs(d2V[0]));
    MESSAGE("route ", static_cast<int>(route), ": V ", v, " error ", ev, ", V' error ", eg, ", V'' error ", eh,
            ", xhat error ", ex);
    // gcc, every route: V 2.0e-16, V' 1.4e-15, V'' 1.5e-15, xhat 6.1e-16
    CHECK(ev <= 2e-15);
    CHECK(eg <= 1e-14);
    CHECK(eh <= 1e-14);
    CHECK(ex <= 5e-15);
  }
}
