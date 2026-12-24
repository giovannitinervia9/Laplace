// Tests of outer passes (orders 3 to 5) with formula nodes: standard models, smooth_of_value
// models (including a formula reading the smooth's value against central differences), and a
// latent-class model.

#include <doctest/doctest.h>

#include <laplace/basis/bspline.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/row_model.hpp>

#include "engine_models.hpp"
#include "formula_models.hpp"
#include "latent_class_common.hpp"
#include "wide_models.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace formula_node_outer_test {

namespace le = laplace::engine;
namespace lb = laplace::basis;
using namespace engine_test;
using namespace formula_node_test;

constexpr double bound_outer = 5e-15;  // worst 1.72e-15 (gcc)
constexpr double bound_fd = 2e-10;     // worst 4.9e-11 (gcc)

namespace {

std::vector<double> perturbed(std::vector<double> x) {
  for (std::size_t j = 0; j < x.size(); ++j) x[j] += 0.05 * std::sin(0.7 * static_cast<double>(j + 1));
  return x;
}

std::vector<double> gauss_point(int G) {
  std::vector<double> x(static_cast<std::size_t>(4 + G), 0.0);
  x[0] = 1.0;
  x[1] = 0.5;
  x[2] = -0.3;
  x[3] = 0.8;
  return perturbed(std::move(x));
}

std::vector<double> gamma_point(int G) {
  std::vector<double> x(static_cast<std::size_t>(4 + G), 0.0);
  x[0] = 3.0;
  x[1] = 5.0;
  x[2] = std::log(1.5);
  x[3] = -2.0;
  return perturbed(std::move(x));
}

std::vector<double> student_point() { return perturbed({1.0, 0.5, -0.3, 0.8, std::log(5.0)}); }

std::vector<std::string> split(const std::string& line, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(line);
  std::string f;
  while (std::getline(ss, f, sep)) out.push_back(f);
  return out;
}

struct model_data {
  std::vector<double> x;
  std::vector<double> y;
};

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
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);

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

Kokkos::View<double*, le::row_model_view::mem> to_dev(const std::vector<double>& v) {
  Kokkos::View<double*, le::row_model_view::mem> d("x", v.size());
  auto h = Kokkos::create_mirror_view(d);
  for (std::size_t j = 0; j < v.size(); ++j) h(j) = v[j];
  Kokkos::deep_copy(d, h);
  return d;
}

}  // namespace

TEST_CASE("engine formula node: outer passes of orders 3 to 5") {
  const auto sg = gauss_spec(300, 12, 3u);
  const auto sm = gamma_spec(300, 12, 12u);
  const auto st = student_spec(300, 31u);
  const auto xg = gauss_point(12);
  const auto xm = gamma_point(12);
  const auto xt = student_point();

  for (bool rt : {false, true}) {
    force_runtime_guard g(rt);
    const std::string tag = rt ? "rt_" : "ct_";
    check_twin<engine_distribs>((tag + "gauss").c_str(), sg, 2, xg, 5, true, bound_outer);
    check_twin<engine_distribs>((tag + "gamma").c_str(), sm, 2, xm, 5, true, bound_outer);
    check_twin<engine_distribs>((tag + "student").c_str(), st, 3, xt, 5, true, bound_outer);
  }

  const auto data = read_data();
  for (const std::string& name : {std::string("SG"), std::string("GB")}) {
    const auto mc = build_case(name, data.at(name));
    for (bool rt : {false, true}) {
      force_runtime_guard g(rt);
      const std::string tag = (rt ? "rt_" : "ct_") + name;
      check_twin<engine_smooth_distribs>(tag.c_str(), mc.spec, 2, mc.point, 5, true, bound_outer);
    }
  }

  {
    const auto g2_spec = latent_class_test::latent_reference_spec("g2");
    const auto g2_ref = latent_class_test::read_inner("g2");
    check_twin<latent_class_test::latent_list<latent_class_test::g2_mixture>>("latent_g2", g2_spec, 5, g2_ref.x, 4,
                                                                              false, bound_outer);
  }
}

TEST_CASE("engine formula node: a formula of the smooth's value") {
  const auto data = read_data();
  const auto mc = build_case("SG", data.at("SG"));
  le::row_model_spec s = formula_twin(mc.spec);
  // Node 0 is smooth_of_value (value 1), node 1 is exp(a) on value 1 (value 2).
  // Append a second formula node reading the smooth's value (value 1) as the mean.
  const int v_mean = le::add_formula_node(s, "f + 0.1 * exp(f)", {{"f", 1}});
  s.param_value = {v_mean, 2};

  const le::row_model m = le::build_row_model(s, 2, 7);
  const int N = m.n_coordinates();
  const int I = m.view.information_size;
  const std::vector<double>& x = mc.point;
  REQUIRE(static_cast<int>(x.size()) == N);

  const double h = 1e-5;
  for (bool rt : {false, true}) {
    force_runtime_guard g(rt);
    const std::string tag = rt ? "rt_smooth_formula" : "ct_smooth_formula";
    const auto xd = to_dev(x);
    le::row_assembly ag, ao;
    le::assemble_row_model<engine_smooth_distribs>(m, xd, le::row_quantity::gradient, ag);
    le::assemble_row_model<engine_smooth_distribs>(m, xd, le::row_quantity::observed_information, ao);

    std::vector<double> fd_g(static_cast<std::size_t>(N), 0.0);
    std::vector<double> fd_H(static_cast<std::size_t>(N) * N, 0.0);
    for (int j = 0; j < N; ++j) {
      std::vector<double> xp = x;
      std::vector<double> xm = x;
      xp[static_cast<std::size_t>(j)] += h;
      xm[static_cast<std::size_t>(j)] -= h;
      const auto xpd = to_dev(xp);
      const auto xmd = to_dev(xm);

      le::row_assembly vp, vm, gp, gm;
      le::assemble_row_model<engine_smooth_distribs>(m, xpd, le::row_quantity::value, vp);
      le::assemble_row_model<engine_smooth_distribs>(m, xmd, le::row_quantity::value, vm);
      le::assemble_row_model<engine_smooth_distribs>(m, xpd, le::row_quantity::gradient, gp);
      le::assemble_row_model<engine_smooth_distribs>(m, xmd, le::row_quantity::gradient, gm);

      fd_g[static_cast<std::size_t>(j)] = (vp.value - vm.value) / (2.0 * h);
      for (int r = 0; r < N; ++r) {
        fd_H[static_cast<std::size_t>(r) * N + j] =
            (gp.gradient[static_cast<std::size_t>(r)] - gm.gradient[static_cast<std::size_t>(r)]) / (2.0 * h);
      }
    }

    std::vector<double> fd_info(static_cast<std::size_t>(I), 0.0);
    for (int q = 0; q < I; ++q) {
      const int r = m.information_row[static_cast<std::size_t>(q)];
      const int c = m.information_column[static_cast<std::size_t>(q)];
      fd_info[static_cast<std::size_t>(q)] = fd_H[static_cast<std::size_t>(r) * N + c];
    }

    const double err_g = relative_diff(ag.gradient, fd_g);
    const double err_i = relative_diff(ao.information, fd_info);
    std::printf("MEASURE %s grad %.3e\n", tag.c_str(), err_g);
    std::printf("MEASURE %s info %.3e\n", tag.c_str(), err_i);
    INFO(tag);
    CHECK(err_g <= bound_fd);
    CHECK(err_i <= bound_fd);
  }
}

}  // namespace formula_node_outer_test
