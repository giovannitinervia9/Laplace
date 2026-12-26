// Tests of the rule deciding when the observed outer passes compile and use a unit log-density program:
//   - a model with a smooth_of_value node compiles no unit program on the host in automatic mode;
//   - a model without one follows the run-time layer at orders 3 and 4 and compiles at order 5;
//   - explicit user modes (1 and 2) override the automatic rule for both models;
//   - observed outer passes of orders 3 and 4 on the smooth model agree between modes 0 and 2.

#include <doctest/doctest.h>

#include <laplace/basis/legendre.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/row_model.hpp>

#include "engine_models.hpp"
#include "formula_nested_models.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace formula_program_rule_test {

namespace le = laplace::engine;
namespace ld = laplace::distrib;
namespace lb = laplace::basis;

using exec = Kokkos::DefaultExecutionSpace;
using mem = le::row_model_view::mem;
using smooth_gauss_list = le::smooth_distrib_list<ld::gaussian1_distrib>;

constexpr double bound_routes = 5e-15;
constexpr bool on_host = Kokkos::SpaceAccessibility<Kokkos::HostSpace, exec::memory_space>::accessible;

namespace {

struct unit_program_mode_guard {
  int prev;
  explicit unit_program_mode_guard(int mode) : prev(le::detail_formula_node::unit_program_mode) {
    le::detail_formula_node::unit_program_mode = mode;
  }
  ~unit_program_mode_guard() { le::detail_formula_node::unit_program_mode = prev; }
  unit_program_mode_guard(const unit_program_mode_guard&) = delete;
  unit_program_mode_guard& operator=(const unit_program_mode_guard&) = delete;
};

double plogis(double z) { return 1.0 / (1.0 + std::exp(-z)); }

std::array<double, 6> smooth_beta() {
  std::array<double, 6> beta{};
  for (int m = 0; m < 6; ++m) beta[static_cast<std::size_t>(m)] = -0.5 + 0.2 * std::sin(static_cast<double>(m + 1));
  return beta;
}

double eval_legendre_smooth(double u, const std::array<double, 6>& beta) {
  const auto basis = lb::make_legendre_basis(-1.5, 2.5, 5);
  double row[6] = {};
  basis.row(u, row);
  double s = 0.0;
  for (int m = 0; m < 6; ++m) s += beta[static_cast<std::size_t>(m)] * row[m];
  return s;
}

le::row_model_spec draw_nested_model(const std::string& name, int n, std::uint64_t seed,
                                     const std::array<double, 6>& beta) {
  engine_test::rng r(seed);
  const bool smooth = name == "smooth_gaussian" || name == "smooth_gamma";
  std::vector<std::array<double, 4>> e(static_cast<std::size_t>(n));
  std::vector<double> t(static_cast<std::size_t>(n));
  std::vector<double> y(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    const double e0 = 0.3 + 1.2 * r.unif();
    const double e1 = 0.1 + 0.8 * r.unif();
    const double e2 = -0.6 + 1.4 * r.unif();
    const double e3 = smooth ? 0.0 : (-0.7 + 1.2 * r.unif());
    const double ti = 0.2 + 1.8 * r.unif();
    double mu = 0.0;
    if (!smooth) {
      const double A = std::exp(e0);
      const double s = std::exp(e2 / 2.0) + 0.1;
      const double c = A * plogis((ti - e1) / s);
      mu = name == "nested_gaussian" ? (c + A / (1.0 + c * c)) : (c + 0.2 * A);
    } else {
      const double u = e0 * std::exp(-e1 * ti);
      const double f = eval_legendre_smooth(u, beta);
      mu = name == "smooth_gaussian" ? (f + 0.1 * std::exp(e2) * std::exp(f / 2.0)) : std::exp(f + e0 / 4.0);
    }
    e[static_cast<std::size_t>(i)] = {e0, e1, e2, e3};
    t[static_cast<std::size_t>(i)] = ti;
    y[static_cast<std::size_t>(i)] = mu * (1.0 + (-0.3 + 0.6 * r.unif()));
  }
  le::row_model_spec sp = formula_nested_test::nested_spec(name, e, t, y);
  sp.distrib = 0;
  return sp;
}

bool compiled(const le::row_model& m, int order) {
  le::detail_formula_node::prepare_formula_programs(m, order, true);
  REQUIRE(m.view.unit_formula >= 0);
  REQUIRE(m.formula_storage != nullptr);
  return m.formula_storage->specs[static_cast<std::size_t>(m.view.unit_formula)]
             .program[static_cast<std::size_t>(order)]
             .max_order == order;
}

}  // namespace

TEST_CASE("engine unit program rule: a small model with a smooth does not compile one on the host") {
  unit_program_mode_guard ug(0);
  const auto beta = smooth_beta();
  const le::row_model_spec sp = draw_nested_model("smooth_gaussian", 40, 20261225u, beta);

  for (int ord : {3, 4}) {
    const le::row_model m = le::build_row_model(sp, ld::gaussian1_distrib::n_params, 7);
    INFO("order=", ord);
    CHECK(compiled(m, ord) == !on_host);
  }
  {
    const le::row_model m = le::build_row_model(sp, ld::gaussian1_distrib::n_params, 7);
    CHECK_FALSE(compiled(m, 5));
  }
}

TEST_CASE("engine unit program rule: a model with a smooth, by its units and linear predictors") {
  using le::detail_formula_node::wants_unit_program;
  constexpr int units = le::detail_formula_node::unit_program_smooth_rows;
  constexpr int predictors = le::detail_formula_node::unit_program_smooth_predictors;
  unit_program_mode_guard ug(0);
  for (const bool runtime : {false, true}) {
    for (int ord : {3, 4}) {
      INFO("order=", ord, " runtime=", runtime);
      CHECK(wants_unit_program(true, runtime, ord, units, predictors));
      CHECK(wants_unit_program(true, runtime, ord, units - 1, predictors) == !on_host);
      CHECK(wants_unit_program(true, runtime, ord, units, predictors + 1) == !on_host);
      CHECK(wants_unit_program(true, runtime, ord, 100 * units, predictors + 1) == !on_host);
    }
    CHECK_FALSE(wants_unit_program(true, runtime, 5, units, predictors));
  }
  // the preparation of a pass follows the rule: the counts that it reads are set in the view of a small model
  const le::row_model_spec sp = draw_nested_model("smooth_gaussian", 40, 20261225u, smooth_beta());
  for (int ord : {3, 4}) {
    INFO("order=", ord);
    le::row_model many = le::build_row_model(sp, ld::gaussian1_distrib::n_params, 7);
    many.view.n = units;
    CHECK(compiled(many, ord));
    le::row_model wide = le::build_row_model(sp, ld::gaussian1_distrib::n_params, 7);
    wide.view.n = units, wide.view.R = predictors + 1;
    CHECK(compiled(wide, ord) == !on_host);
    unit_program_mode_guard asked(2);
    CHECK(compiled(wide, ord));
  }
}

TEST_CASE("engine unit program rule: a model without a smooth") {
  unit_program_mode_guard ug(0);
  const auto beta = smooth_beta();
  const le::row_model_spec sp = draw_nested_model("nested_gaussian", 40, 20261223u, beta);

  for (int ord : {3, 4}) {
    const le::row_model m = le::build_row_model(sp, ld::gaussian1_distrib::n_params, 7);
    INFO("order=", ord);
    CHECK(compiled(m, ord) == le::row_runtime_layer(m.view));
  }
  {
    const le::row_model m = le::build_row_model(sp, ld::gaussian1_distrib::n_params, 7);
    CHECK(compiled(m, 5));
  }
}

TEST_CASE("engine unit program rule: the mode set by the user wins") {
  const auto beta = smooth_beta();
  const le::row_model_spec sp_smooth = draw_nested_model("smooth_gaussian", 40, 20261225u, beta);
  const le::row_model_spec sp_nested = draw_nested_model("nested_gaussian", 40, 20261223u, beta);

  {
    unit_program_mode_guard ug(1);
    for (int ord : {3, 4, 5}) {
      INFO("mode=1 order=", ord);
      CHECK_FALSE(compiled(le::build_row_model(sp_smooth, ld::gaussian1_distrib::n_params, 7), ord));
      CHECK_FALSE(compiled(le::build_row_model(sp_nested, ld::gaussian1_distrib::n_params, 7), ord));
    }
  }
  {
    unit_program_mode_guard ug(2);
    for (int ord : {3, 4, 5}) {
      INFO("mode=2 order=", ord);
      CHECK(compiled(le::build_row_model(sp_smooth, ld::gaussian1_distrib::n_params, 7), ord));
      CHECK(compiled(le::build_row_model(sp_nested, ld::gaussian1_distrib::n_params, 7), ord));
    }
  }
}

TEST_CASE("engine unit program rule: the passes give the same numbers") {
  const auto beta = smooth_beta();
  const le::row_model_spec sp = draw_nested_model("smooth_gaussian", 40, 20261225u, beta);
  const std::vector<double> x = formula_nested_test::nested_point("smooth_gaussian", beta);

  const le::row_model m_probe = le::build_row_model(sp, ld::gaussian1_distrib::n_params, 7);
  const int N = m_probe.n_coordinates();
  const int I = m_probe.view.information_size;

  Kokkos::View<double*, mem> xd("xd", N), Hi("Hi", I);
  Kokkos::View<double**, Kokkos::LayoutLeft, mem> V("V", N, 6);
  auto hx = Kokkos::create_mirror_view(xd);
  for (int j = 0; j < N; ++j) hx(j) = x[static_cast<std::size_t>(j)];
  Kokkos::deep_copy(xd, hx);
  auto hh = Kokkos::create_mirror_view(Hi);
  for (int q = 0; q < I; ++q)
    hh(q) = m_probe.information_row[static_cast<std::size_t>(q)] ==
                    m_probe.information_column[static_cast<std::size_t>(q)]
                ? 1e-2
                : 1e-3 * std::cos(0.37 * q);
  Kokkos::deep_copy(Hi, hh);
  auto hv = Kokkos::create_mirror_view(V);
  for (int c = 0; c < 6; ++c)
    for (int j = 0; j < N; ++j) hv(j, c) = 0.1 * std::sin(0.11 * (j + 1) * (c + 1) + 0.3);
  Kokkos::deep_copy(V, hv);

  for (int ord : {3, 4}) {
    std::vector<double> out0, out2;
    {
      unit_program_mode_guard ug(0);
      const le::row_model m = le::build_row_model(sp, ld::gaussian1_distrib::n_params, 7);
      le::assemble_outer_row_model<smooth_gauss_list, 5>(m, ord, xd, Hi, V, 2, out0,
                                                         le::marginal_determinant_information::observed);
    }
    {
      unit_program_mode_guard ug(2);
      const le::row_model m = le::build_row_model(sp, ld::gaussian1_distrib::n_params, 7);
      le::assemble_outer_row_model<smooth_gauss_list, 5>(m, ord, xd, Hi, V, 2, out2,
                                                         le::marginal_determinant_information::observed);
    }
    REQUIRE(out0.size() == out2.size());
    double scale = 1.0;
    double max_diff = 0.0;
    for (std::size_t k = 0; k < out0.size(); ++k) {
      CHECK(std::isfinite(out0[k]));
      CHECK(std::isfinite(out2[k]));
      scale = std::fmax(scale, std::fmax(std::fabs(out0[k]), std::fabs(out2[k])));
      max_diff = std::fmax(max_diff, std::fabs(out0[k] - out2[k]));
    }
    INFO("order=", ord);
    CHECK(max_diff / scale <= bound_routes);
  }
}

}  // namespace formula_program_rule_test
