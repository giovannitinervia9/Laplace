// The smooth_of_value pointwise node (pointwise_node.hpp, row_model.hpp, row_kernels.hpp):
//   - value, gradient, observed information and expected information against mpmath references
//     on Gaussian with a cubic B-spline (SG), Gaussian with a Legendre basis (SL) and gamma with
//     a cubic B-spline of a node output (GB);
//   - agreement of the four row kernels on the objective value;
//   - the Laplace marginal criterion's outer gradient and Hessian under a smoothing prior against
//     central differences;
//   - node and input declarations and build_row_model refusals.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/basis/bspline.hpp>
#include <laplace/basis/legendre.hpp>
#include <laplace/distrib/laplace1.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/pointwise_node.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/row_model.hpp>

#include "engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace smooth_of_value_test {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
namespace lb = laplace::basis;
using namespace engine_test;

constexpr double bound_value = 2e-15;  // measured 0 on gcc
constexpr double bound_gradient = 1e-15;  // measured 2.9e-16 on gcc (SG)
constexpr double bound_observed = 1e-15;  // measured 1.7e-16 on gcc, 3.3e-16 on CUDA (SG)
constexpr double bound_expected = 1e-15;  // measured 1.7e-16 on gcc (SG)
constexpr double bound_kernel_agree = 2e-16;  // measured 0 on gcc
constexpr double bound_criterion_grad = 2e-9;  // measured 1.0e-9 on CUDA (GB), 6.5e-10 on gcc 1 to 16 threads; the differences' noise
constexpr double bound_criterion_hess = 1e-9;  // measured 6.3e-10 on CUDA (GB), 3.8e-10 on gcc 1 to 16 threads
constexpr double bound_criterion_grad_expected = 1.5e-9;  // measured 1.0e-9 on CUDA, 8.2e-10 on gcc 1 to 16 threads (GB)
constexpr double bound_criterion_hess_expected = 9e-10;  // measured 5.7e-10 on CUDA, 4.0e-10 on gcc 1 to 16 threads (GB)
constexpr double bound_c3_grad = 1.5e-11;  // measured 4.5e-12 on gcc, 1, 4 and 12 threads (none)
constexpr double bound_r3_criterion_grad = 5e-9;  // measured 3.3e-9 on gcc 1 to 16 threads, 2.4e-9 on CUDA; the differences' rounding (V 257)
constexpr double bound_r3_criterion_hess = 3e-10;  // measured 1.6e-11 to 1.7e-10 on gcc 1 to 16 threads (fit_inner polished), 2.8e-11 on CUDA

std::vector<std::string> split(const std::string& line, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(line);
  std::string f;
  while (std::getline(ss, f, sep)) out.push_back(f);
  return out;
}

struct reference_values {
  double F = 0.0;
  std::map<int, double> g;
  std::map<std::pair<int, int>, double> H;
  std::map<std::pair<int, int>, double> I;
};

struct model_data {
  std::vector<double> x;
  std::vector<double> y;
};

std::map<std::string, reference_values> read_references() {
  std::map<std::string, reference_values> refs;
  std::ifstream fc(std::string(LAPLACE_REFERENCE_DIR) + "/engine_smooth_of_value.csv");
  REQUIRE(fc.is_open());
  std::string line;
  while (std::getline(fc, line)) {
    if (line.empty() || line[0] == '#') continue;
    const auto f = split(line, ',');
    REQUIRE(f.size() == 5);
    auto& r = refs[f[0]];
    const std::string& q = f[1];
    const int a = std::stoi(f[2]);
    const int b = std::stoi(f[3]);
    const double val = std::strtod(f[4].c_str(), nullptr);
    if (q == "F") r.F = val;
    else if (q == "g") r.g[a] = val;
    else if (q == "H") r.H[{a, b}] = val;
    else if (q == "I") r.I[{a, b}] = val;
  }
  return refs;
}

std::map<std::string, model_data> read_data() {
  std::map<std::string, model_data> data;
  std::ifstream fd(std::string(LAPLACE_REFERENCE_DIR) + "/engine_smooth_of_value_data.csv");
  REQUIRE(fd.is_open());
  std::string line;
  while (std::getline(fd, line)) {
    if (line.empty() || line[0] == '#') continue;
    const auto f = split(line, ',');
    REQUIRE(f.size() == 4);
    auto& d = data[f[0]];
    d.x.push_back(std::strtod(f[2].c_str(), nullptr));
    d.y.push_back(std::strtod(f[3].c_str(), nullptr));
  }
  return data;
}

struct model_case {
  le::row_model_spec spec;
  std::unique_ptr<lb::bspline_basis_owner> owner;
  std::vector<double> point;
  int J = 0;
};

model_case build_case(const std::string& model, const model_data& d) {
  const int n = static_cast<int>(d.x.size());
  REQUIRE(n == 24);
  REQUIRE(static_cast<int>(d.y.size()) == n);
  const std::vector<double> one(n, 1.0);

  model_case mc;
  le::row_model_spec& s = mc.spec;
  s.n_predictors = 1;
  s.y = d.y;
  s.design = {le::design_column(0, one, 0), le::design_column(0, d.x, 1)};

  if (model == "SG") {
    mc.J = 8;
    s.distrib = GAUSS;
    s.n_global = 2 + mc.J;
    mc.owner = std::make_unique<lb::bspline_basis_owner>(lb::bspline_basis_owner::uniform_clamped(-1.5, 2.5, 8, 3));
    le::pointwise_node sm;
    sm.kind = le::pointwise_node_kind::smooth_of_value;
    sm.input[0] = 0;
    s.smooths.resize(1);
    s.smooths[0].coefficient_first = 2;
    s.smooths[0].basis = le::smooth_basis_kind::bspline;
    s.smooths[0].spline = mc.owner->host();
    s.nodes = {sm, link_node(1)};
    s.param_value = {0, 2};
    mc.point = {0.35, 0.8};
    for (int j = 0; j < mc.J; ++j) mc.point.push_back(-0.5 + 0.2 * std::sin(static_cast<double>(j + 1)));
  } else if (model == "SL") {
    mc.J = 6;
    s.distrib = GAUSS;
    s.n_global = 2 + mc.J;
    le::pointwise_node sm;
    sm.kind = le::pointwise_node_kind::smooth_of_value;
    sm.input[0] = 0;
    s.smooths.resize(1);
    s.smooths[0].coefficient_first = 2;
    s.smooths[0].basis = le::smooth_basis_kind::legendre;
    s.smooths[0].legendre = lb::make_legendre_basis(-1.5, 2.5, 5);
    s.nodes = {sm, link_node(1)};
    s.param_value = {0, 2};
    mc.point = {0.35, 0.8};
    for (int j = 0; j < mc.J; ++j) mc.point.push_back(-0.5 + 0.2 * std::sin(static_cast<double>(j + 1)));
  } else if (model == "GB") {
    mc.J = 7;
    s.distrib = GAMMA;
    s.n_global = 2 + mc.J;
    mc.owner = std::make_unique<lb::bspline_basis_owner>(lb::bspline_basis_owner::uniform_clamped(0.2, 4.0, 7, 3));
    le::pointwise_node sm;
    sm.kind = le::pointwise_node_kind::smooth_of_value;
    sm.input[0] = 1;
    s.smooths.resize(1);
    s.smooths[0].coefficient_first = 2;
    s.smooths[0].basis = le::smooth_basis_kind::bspline;
    s.smooths[0].spline = mc.owner->host();
    s.nodes = {link_node(0), sm, link_node(2)};
    s.param_value = {1, 3};
    mc.point = {0.3, 0.5};
    for (int j = 0; j < mc.J; ++j) mc.point.push_back(-1.0 + 0.15 * std::cos(static_cast<double>(j + 1)));
  } else {
    throw std::invalid_argument("unknown model: " + model);
  }
  return mc;
}

le::row_model_spec smooth_student_spec(const lb::bspline_basis_owner& owner) {
  le::row_model_spec s = engine_test::student_spec(200, 31u);
  s.n_global = 5 + 7;
  le::pointwise_node sm;
  sm.kind = le::pointwise_node_kind::smooth_of_value;
  sm.input[0] = 1;
  s.smooths.resize(1);
  s.smooths[0].coefficient_first = 5;
  s.smooths[0].basis = le::smooth_basis_kind::bspline;
  s.smooths[0].spline = owner.host();
  s.nodes = {sm, link_node(3), link_node(2)};
  s.param_value = {0, 4, 5};
  return s;
}

Kokkos::View<const double*, le::row_model_view::mem> device_point(const std::vector<double>& x) {
  Kokkos::View<double*, Kokkos::HostSpace> h("smooth_x_host", x.size());
  for (std::size_t j = 0; j < x.size(); ++j) h(j) = x[j];
  return Kokkos::create_mirror_view_and_copy(le::row_model_view::mem(), h);
}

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

TEST_CASE("engine smooth_of_value: value, gradient and observed information against mpmath") {
  const auto refs = read_references();
  const auto data = read_data();
  for (const std::string& name : {std::string("SG"), std::string("SL"), std::string("GB")}) {
    INFO(name);
    const auto& ref = refs.at(name);
    const auto mc = build_case(name, data.at(name));
    const le::row_model m = le::build_row_model(mc.spec, 2);
    const int N = m.n_coordinates();
    REQUIRE(N == static_cast<int>(mc.point.size()));

    le::row_assembly out;
    le::assemble_row_model<engine_smooth_distribs>(m, device_point(mc.point), le::row_quantity::observed_information, out);

    const double err_f = std::abs(out.value - ref.F) / std::max(1.0, std::abs(ref.F));

    double g_max = 0.0, g_ref_max = 0.0;
    for (int a = 0; a < N; ++a) {
      const double r = ref.g.at(a);
      g_max = std::max(g_max, std::abs(out.gradient[a] - r));
      g_ref_max = std::max(g_ref_max, std::abs(r));
    }
    const double err_g = g_max / std::max(1.0, g_ref_max);

    double h_max = 0.0, h_ref_max = 0.0;
    REQUIRE(static_cast<int>(out.information.size()) == m.view.information_size);
    for (int q = 0; q < m.view.information_size; ++q) {
      const int r = m.information_row[q];
      const int c = m.information_column[q];
      const double rv = ref.H.at({r, c});
      h_max = std::max(h_max, std::abs(out.information[q] - rv));
      h_ref_max = std::max(h_ref_max, std::abs(rv));
    }
    const double err_h = h_max / std::max(1.0, h_ref_max);

    MESSAGE(name, ": value error ", err_f, ", gradient error ", err_g, ", observed information error ", err_h);
    CHECK(err_f <= bound_value);
    CHECK(err_g <= bound_gradient);
    CHECK(err_h <= bound_observed);
  }
}

TEST_CASE("engine smooth_of_value: the expected information against mpmath") {
  const auto refs = read_references();
  const auto data = read_data();
  for (const std::string& name : {std::string("SG"), std::string("SL"), std::string("GB")}) {
    INFO(name);
    const auto& ref = refs.at(name);
    const auto mc = build_case(name, data.at(name));
    const le::row_model m = le::build_row_model(mc.spec, 2);

    le::row_assembly out;
    le::assemble_row_model<engine_smooth_distribs>(m, device_point(mc.point), le::row_quantity::expected_information, out);

    double i_max = 0.0, i_ref_max = 0.0;
    REQUIRE(static_cast<int>(out.information.size()) == m.view.information_size);
    for (int q = 0; q < m.view.information_size; ++q) {
      const int r = m.information_row[q];
      const int c = m.information_column[q];
      const double rv = ref.I.at({r, c});
      i_max = std::max(i_max, std::abs(out.information[q] - rv));
      i_ref_max = std::max(i_ref_max, std::abs(rv));
    }
    const double err_i = i_max / std::max(1.0, i_ref_max);

    MESSAGE(name, ": expected information error ", err_i);
    CHECK(err_i <= bound_expected);
  }
}

TEST_CASE("engine smooth_of_value: the four kernels agree on the value") {
  const auto data = read_data();
  for (const std::string& name : {std::string("SG"), std::string("SL"), std::string("GB")}) {
    INFO(name);
    const auto mc = build_case(name, data.at(name));
    const le::row_model m = le::build_row_model(mc.spec, 2);
    const auto xd = device_point(mc.point);

    le::row_assembly av, ag, ao, ae;
    le::assemble_row_model<engine_smooth_distribs>(m, xd, le::row_quantity::value, av);
    le::assemble_row_model<engine_smooth_distribs>(m, xd, le::row_quantity::gradient, ag);
    le::assemble_row_model<engine_smooth_distribs>(m, xd, le::row_quantity::observed_information, ao);
    le::assemble_row_model<engine_smooth_distribs>(m, xd, le::row_quantity::expected_information, ae);

    const double vals[4] = {av.value, ag.value, ao.value, ae.value};
    double worst = 0.0;
    for (int a = 0; a < 4; ++a) {
      for (int b = a + 1; b < 4; ++b) {
        const double denom = std::max(1.0, std::max(std::abs(vals[a]), std::abs(vals[b])));
        worst = std::max(worst, std::abs(vals[a] - vals[b]) / denom);
      }
    }
    MESSAGE(name, ": worst relative value difference across the four kernels ", worst);
    CHECK(worst <= bound_kernel_agree);
  }
}

TEST_CASE("engine smooth_of_value: the criterion's gradient and Hessian against differences") {
  const auto data = read_data();
  for (const std::string& name : {std::string("SG"), std::string("GB")}) {
    INFO(name);
    const auto mc = build_case(name, data.at(name));
    const le::row_model m = le::build_row_model(mc.spec, 2);
    const int J = mc.J;

    std::vector<double> S(J * J, 0.0);
    for (int j = 0; j + 2 < J; ++j) {
      const double d[3] = {1.0, -2.0, 1.0};
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) S[(j + a) + J * (j + b)] += d[a] * d[b];
    }

    const double log_lambda = 0.5;
    const std::vector<le::penalty_term> pen = {smooth_prior(2, J, S, 0, log_lambda)};
    const std::vector<le::penalty_hyperparameter> hyper = {{}};

    le::laplace_marginal_criterion<engine_smooth_distribs> crit(m, pen, hyper, {}, {}, mc.point, tight());
    REQUIRE(crit.n_outer() == 1);
    lo::optimizer_vector g("g", 1);
    lo::dense_curvature_matrix H("H", 1, 1);
    const double v0 = crit.value_gradient_curvature(vec({log_lambda}), g, H);
    REQUIRE(std::isfinite(v0));
    const double g0 = g(0);
    const double H0 = H(0, 0);
    const std::vector<double> xhat0 = crit.inner_point();

    const double h = 1e-5;
    le::laplace_marginal_criterion<engine_smooth_distribs> cp(m, pen, hyper, {}, {}, xhat0, tight());
    le::laplace_marginal_criterion<engine_smooth_distribs> cm(m, pen, hyper, {}, {}, xhat0, tight());
    lo::optimizer_vector gp("gp", 1), gm("gm", 1);
    const double vp = cp.value_gradient(vec({log_lambda + h}), gp);
    const double vm = cm.value_gradient(vec({log_lambda - h}), gm);
    REQUIRE(std::isfinite(vp));
    REQUIRE(std::isfinite(vm));

    const double fd_g = (vp - vm) / (2.0 * h);
    const double fd_H = (gp(0) - gm(0)) / (2.0 * h);
    const double err_g = std::abs(g0 - fd_g) / std::max(1.0, std::abs(g0));
    const double err_H = std::abs(H0 - fd_H) / std::max(1.0, std::abs(H0));

    MESSAGE(name, ": criterion V ", v0, ", gradient error ", err_g, " (g ", g0, ", fd ", fd_g, "), Hessian error ",
            err_H, " (H ", H0, ", fd ", fd_H, ")");
    CHECK(err_g <= bound_criterion_grad);
    CHECK(err_H <= bound_criterion_hess);

    {
      le::laplace_marginal_criterion<engine_smooth_distribs> crit(m, pen, hyper, {}, {}, mc.point, tight());
      crit.set_determinant_information(le::marginal_determinant_information::expected);
      REQUIRE(crit.n_outer() == 1);
      lo::optimizer_vector g("g", 1);
      lo::dense_curvature_matrix H("H", 1, 1);
      const double v0 = crit.value_gradient_curvature(vec({log_lambda}), g, H);
      REQUIRE(std::isfinite(v0));
      const double g0 = g(0);
      const double H0 = H(0, 0);
      const std::vector<double> xhat0 = crit.inner_point();

      le::laplace_marginal_criterion<engine_smooth_distribs> cp(m, pen, hyper, {}, {}, xhat0, tight());
      cp.set_determinant_information(le::marginal_determinant_information::expected);
      le::laplace_marginal_criterion<engine_smooth_distribs> cm(m, pen, hyper, {}, {}, xhat0, tight());
      cm.set_determinant_information(le::marginal_determinant_information::expected);
      lo::optimizer_vector gp("gp", 1), gm("gm", 1);
      const double vp = cp.value_gradient(vec({log_lambda + h}), gp);
      const double vm = cm.value_gradient(vec({log_lambda - h}), gm);
      REQUIRE(std::isfinite(vp));
      REQUIRE(std::isfinite(vm));

      const double fd_g = (vp - vm) / (2.0 * h);
      const double fd_H = (gp(0) - gm(0)) / (2.0 * h);
      const double err_g_expected = std::abs(g0 - fd_g) / std::max(1.0, std::abs(g0));
      const double err_H_expected = std::abs(H0 - fd_H) / std::max(1.0, std::abs(H0));

      MESSAGE(name, " (expected): criterion V ", v0, ", gradient error ", err_g_expected, " (g ", g0, ", fd ", fd_g,
              "), Hessian error ", err_H_expected, " (H ", H0, ", fd ", fd_H, ")");
      CHECK(err_g_expected <= bound_criterion_grad_expected);
      CHECK(err_H_expected <= bound_criterion_hess_expected);
    }
  }
}

TEST_CASE("engine smooth_of_value: declarations and refusals") {
  const auto data = read_data();
  const auto sg = build_case("SG", data.at("SG"));
  const auto sl = build_case("SL", data.at("SL"));

  const auto& nd_bs = sg.spec.nodes[0];
  const auto dn = le::declare_node(nd_bs);
  CHECK(dn.n_inputs == 1);
  CHECK(dn.max_order == 5);
  CHECK_FALSE(dn.has_inverse);
  CHECK(dn.n_group_kinks == 0);

  const auto di_bs = le::declare_smooth_input(sg.spec.smooths[0]);
  CHECK(di_bs.kink_placement == le::node_kink_placement::fixed_axis);
  CHECK(di_bs.regularity == 1);  // C^1 at the ends under the linear outside rule, C^2 at the interior knots

  const auto di_leg = le::declare_smooth_input(sl.spec.smooths[0]);
  CHECK(di_leg.regularity == ld::infinitely_smooth);
  CHECK(di_leg.kink_placement == le::node_kink_placement::none);

  CHECK_THROWS_WITH_AS(le::declare_node_input(nd_bs, 0), doctest::Contains("declare_smooth_input()"),
                       std::invalid_argument);

  {
    auto s = sg.spec;
    s.nodes.push_back(sg.spec.nodes[0]);
    CHECK_THROWS_WITH_AS(le::build_row_model(s, 2), doctest::Contains("has no block in smooths"),
                         std::invalid_argument);
    s.smooths.push_back(s.smooths[0]);
    CHECK_THROWS_WITH_AS(le::build_row_model(s, 2), doctest::Contains("shares coefficients with an earlier smooth"),
                         std::invalid_argument);
    s.nodes.pop_back();
    CHECK_THROWS_WITH_AS(le::build_row_model(s, 2), doctest::Contains("more blocks than the model has"),
                         std::invalid_argument);
  }
  {
    auto s = sg.spec;
    s.n_predictors = 4;
    s.nodes[1].input[0] = 4;
    s.param_value = {0, 5};
    CHECK_NOTHROW(le::build_row_model(s, 2));
  }
  {
    auto s = sg.spec;
    s.smooths.resize(1);
    s.smooths[0].coefficient_first = 5;
    CHECK_THROWS_WITH_AS(le::build_row_model(s, 2),
                         doctest::Contains("has coefficients outside the global coordinates"), std::invalid_argument);
  }
  {
    auto s = sg.spec;
    s.smooths[0].basis = le::smooth_basis_kind::legendre;
    s.smooths[0].legendre = lb::make_legendre_basis(-1.5, 2.5, 40);
    s.n_global = 2 + 41;
    CHECK_THROWS_WITH_AS(le::build_row_model(s, 2), doctest::Contains("active columns"), std::invalid_argument);
  }
}

TEST_CASE("engine smooth_of_value: the cubic correction with a lasso, value and gradient against differences") {
  const auto data = read_data();
  auto mc = build_case("SG", data.at("SG"));
  const int J = mc.J;
  const int g = 2 + J;
  mc.spec.n_global += 1;
  const int n = static_cast<int>(mc.spec.y.size());
  std::vector<double> z(n);
  for (int i = 0; i < n; ++i) z[i] = std::sin(3.0 * static_cast<double>(i + 1));
  mc.spec.design.push_back(le::design_column(0, z, g));
  mc.point.push_back(0.0);

  const le::row_model m = le::build_row_model(mc.spec, 2);

  std::vector<double> S(J * J, 0.0);
  for (int j = 0; j + 2 < J; ++j) {
    const double d[3] = {1.0, -2.0, 1.0};
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) S[(j + a) + J * (j + b)] += d[a] * d[b];
  }

  const double log_lambda = 0.5;
  const std::vector<le::penalty_term> pen = {
      smooth_prior(2, J, S, 0, log_lambda),
      univariate_prior(ld::laplace1_distrib{}, g, 1, 1, {-1}, {1.0 / 25.0}),
  };
  const std::vector<le::penalty_hyperparameter> hyper = {{}};

  le::laplace_marginal_criterion<engine_smooth_distribs> crit(m, pen, hyper, {}, {}, mc.point, tight());
  REQUIRE(crit.n_outer() == 1);

  auto check_correction = [&](const char* label, le::marginal_kink_correction corr) {
    crit.set_kink_correction(corr);
    // differences of order 4: with a step of 1e-5 one unit in the last place of the value is already 9e-11 of the slope
    const double h = 1e-3;
    const auto slope = [&](double step) {
      const double vp = crit.value(vec({log_lambda + step}));
      const double vm = crit.value(vec({log_lambda - step}));
      REQUIRE(std::isfinite(vp));
      REQUIRE(std::isfinite(vm));
      return (vp - vm) / (2.0 * step);
    };
    const double fd = (4.0 * slope(h) - slope(2.0 * h)) / 3.0;

    double worst = 0.0;
    const le::latent_inverse_route routes[3] = {le::latent_inverse_route::dense, le::latent_inverse_route::selected,
                                                le::latent_inverse_route::automatic};
    for (auto route : routes) {
      crit.set_latent_inverse_route(route);
      crit.value(vec({log_lambda + 0.01}));  // leave the cached point so that the route is applied
      const long near0 = crit.counts().kink_coordinates_near;
      lo::optimizer_vector gr("g", 1);
      const double v = crit.value_gradient(vec({log_lambda}), gr);
      const long near = crit.counts().kink_coordinates_near - near0;
      REQUIRE(std::isfinite(v));
      REQUIRE(near >= 1);
      const double e = std::abs(gr(0) - fd) / std::max(1.0, std::abs(fd));
      MESSAGE("SG with lasso (", std::string(label), "), route ", static_cast<int>(route), ": V ", v, ", g ", gr(0), ", fd ", fd,
              ", error ", e, ", near ", near);
      worst = std::max(worst, e);
    }
    CHECK(worst <= bound_c3_grad);
  };

  check_correction("cubic", le::marginal_kink_correction::cubic);
  check_correction("none", le::marginal_kink_correction::none);
}

TEST_CASE("engine smooth_of_value: three linear predictors, the criterion's gradient and Hessian against differences") {
  const int J = 7;
  const auto owner = lb::bspline_basis_owner::uniform_clamped(-2.0, 2.0, J, 3);
  const le::row_model_spec spec = smooth_student_spec(owner);
  const le::row_model m = le::build_row_model(spec, 3);

  std::vector<double> x0 = {1.0, 0.5, 0.0, 1.0, 1.6};
  for (int j = 0; j < J; ++j) x0.push_back(-0.3 + 0.1 * std::sin(static_cast<double>(j + 1)));

  {
    const auto xd = device_point(x0);
    le::row_assembly av, ag, ao, ae;
    le::assemble_row_model<engine_smooth_distribs>(m, xd, le::row_quantity::value, av);
    le::assemble_row_model<engine_smooth_distribs>(m, xd, le::row_quantity::gradient, ag);
    le::assemble_row_model<engine_smooth_distribs>(m, xd, le::row_quantity::observed_information, ao);
    le::assemble_row_model<engine_smooth_distribs>(m, xd, le::row_quantity::expected_information, ae);

    const double vals[4] = {av.value, ag.value, ao.value, ae.value};
    double worst = 0.0;
    for (int a = 0; a < 4; ++a) {
      for (int b = a + 1; b < 4; ++b) {
        const double denom = std::max(1.0, std::max(std::abs(vals[a]), std::abs(vals[b])));
        worst = std::max(worst, std::abs(vals[a] - vals[b]) / denom);
      }
    }
    MESSAGE("smooth Student: worst relative value difference across the four kernels ", worst);
    CHECK(worst <= bound_kernel_agree);
  }

  std::vector<double> S(J * J, 0.0);
  for (int j = 0; j + 2 < J; ++j) {
    const double d[3] = {1.0, -2.0, 1.0};
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) S[(j + a) + J * (j + b)] += d[a] * d[b];
  }

  const double log_lambda = 0.5;
  const std::vector<le::penalty_term> pen = {smooth_prior(5, J, S, 0, log_lambda)};
  const std::vector<le::penalty_hyperparameter> hyper = {{}};

  // u = c2 + c3 w enters only through the smooth, so its two coefficients are held: free, they are not identified against the spline
  le::laplace_marginal_criterion<engine_smooth_distribs> crit(m, pen, hyper, {}, {2, 3}, x0, tight());
  REQUIRE(crit.n_outer() == 1);
  lo::optimizer_vector g("g", 1);
  lo::dense_curvature_matrix H("H", 1, 1);
  const double v0 = crit.value_gradient_curvature(vec({log_lambda}), g, H);
  REQUIRE(std::isfinite(v0));
  const double g0 = g(0);
  const double H0 = H(0, 0);
  const std::vector<double> xhat0 = crit.inner_point();

  const double h = 1e-5;
  le::laplace_marginal_criterion<engine_smooth_distribs> cp(m, pen, hyper, {}, {2, 3}, xhat0, tight());
  le::laplace_marginal_criterion<engine_smooth_distribs> cm(m, pen, hyper, {}, {2, 3}, xhat0, tight());
  lo::optimizer_vector gp("gp", 1), gm("gm", 1);
  const double vp = cp.value_gradient(vec({log_lambda + h}), gp);
  const double vm = cm.value_gradient(vec({log_lambda - h}), gm);
  REQUIRE(std::isfinite(vp));
  REQUIRE(std::isfinite(vm));

  const double fd_g = (vp - vm) / (2.0 * h);
  const double fd_H = (gp(0) - gm(0)) / (2.0 * h);
  const double err_g = std::abs(g0 - fd_g) / std::max(1.0, std::abs(g0));
  const double err_H = std::abs(H0 - fd_H) / std::max(1.0, std::abs(H0));

  MESSAGE("smooth Student: criterion V ", v0, ", gradient error ", err_g, " (g ", g0, ", fd ", fd_g,
          "), Hessian error ", err_H, " (H ", H0, ", fd ", fd_H, ")");
  CHECK(err_g <= bound_r3_criterion_grad);
  CHECK(err_H <= bound_r3_criterion_hess);
}

TEST_CASE("engine smooth_of_value: a plain distrib_list refuses a smooth model") {
  const auto data = read_data();
  const auto mc = build_case("SG", data.at("SG"));
  const le::row_model m = le::build_row_model(mc.spec, 2);
  const auto xd = device_point(mc.point);

  const int J = mc.J;
  std::vector<double> S(J * J, 0.0);
  for (int j = 0; j + 2 < J; ++j) {
    const double d[3] = {1.0, -2.0, 1.0};
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) S[(j + a) + J * (j + b)] += d[a] * d[b];
  }
  const double log_lambda = 0.5;
  const std::vector<le::penalty_term> pen = {smooth_prior(2, J, S, 0, log_lambda)};
  const std::vector<le::penalty_hyperparameter> hyper = {{}};

  le::row_assembly out;
  std::vector<double> outer;
  CHECK_THROWS_WITH_AS(le::check_row_model_distrib<engine_distribs>(m),
                       doctest::Contains("whose kernels are compiled only for a smooth_distrib_list"),
                       std::invalid_argument);
  CHECK_THROWS_WITH_AS(le::assemble_row_model<engine_distribs>(m, xd, le::row_quantity::value, out),
                       doctest::Contains("whose kernels are compiled only for a smooth_distrib_list"),
                       std::invalid_argument);
  CHECK_THROWS_WITH_AS(
      le::assemble_outer_row_model<engine_distribs>(m, 3, xd, le::outer_information_view{}, le::outer_matrix_view{}, 0,
                                                    outer),
      doctest::Contains("whose kernels are compiled only for a smooth_distrib_list"), std::invalid_argument);
  CHECK_THROWS_WITH_AS(([&]() {
                         le::laplace_marginal_criterion<engine_distribs> crit(m, pen, hyper, {}, {}, mc.point, tight());
                         (void)crit;
                       }()),
                       doctest::Contains("whose kernels are compiled only for a smooth_distrib_list"),
                       std::invalid_argument);

  CHECK_NOTHROW(le::check_row_model_distrib<engine_smooth_distribs>(m));
  CHECK_NOTHROW(le::assemble_row_model<engine_smooth_distribs>(m, xd, le::row_quantity::value, out));

  const le::row_model_spec spec = engine_test::student_spec(200, 31u);
  const le::row_model m2 = le::build_row_model(spec, 3);
  CHECK_NOTHROW(le::check_row_model_distrib<engine_distribs>(m2));
}

}  // namespace smooth_of_value_test
