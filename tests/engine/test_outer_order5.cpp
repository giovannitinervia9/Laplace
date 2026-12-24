// The order-5 outer pass (outer_rows.hpp, MaxOrder = 5) on smooth models: a Gaussian with a group effect and
// a link node, the gamma with a logistic curve fed by a link node, a Student t, and a Poisson with a group effect.
//   - h_ab against central differences of the order-4 q_ab along m (exact: only Q depends on x);
//   - k_ab with J = 3 and a symmetric third-cumulant tensor that is not rank one, against the polarization
//     sum of J = 1 calls (k_ab with one vector u and kappa = 1 is Q5[u, u, u, v_a, v_b]);
//   - the order-4 outputs of the order-5 pass equal those of the order-4 pass;
//   - phi = Q4[., E3] (the output at fourth_third_moment) against central differences on the host of T[E3];
//   - the refusals: order 5 with MaxOrder = 4, J outside 0 to the capacity, the expected information at order 5,
//     a third-cumulant tensor whose size is not J^3, V without room for m and the J vectors.
// Host code: the kernels are launched by the library's functions.
#include <doctest/doctest.h>

#include <laplace/basis/bspline.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/engine/outer_rows.hpp>

#include "engine_models.hpp"
#include "outer_order5_checks.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lb = laplace::basis;
using namespace engine_test;
using namespace outer_order5_test;
enum : int { POISSON5 = 3 };

le::row_model_spec poisson_spec(int n, int G, std::uint64_t seed) {
  rng r(seed);
  le::row_model_spec m;
  m.n_predictors = 1;
  m.distrib = POISSON5;
  m.n_global = 2;
  m.n_groups = G, m.group_width = 1;
  std::vector<double> one(n, 1.0), x(n);
  m.group.resize(n), m.y.resize(n);
  for (int i = 0; i < n; ++i) {
    x[i] = r.unif() - 0.5, m.group[i] = static_cast<int>(r.next() % G);
    const double lam = std::exp(0.5 + 0.8 * x[i]);
    double L = std::exp(-lam), p = 1.0;  // Knuth
    int k = 0;
    do {
      ++k;
      p *= r.unif();
    } while (p > L);
    m.y[i] = k - 1;
  }
  m.design = {le::design_column(0, one, 0), le::design_column(0, x, 1)};
  m.design.push_back(le::design_group_effect(m, 0, one, 0));
  m.nodes = {link_node(0)};
  m.param_value = {1};
  return m;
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

// A model with a formula evaluates orders 0 to K of its curve with program K, compiled for that K, so the outputs
// that the passes of orders 4 and 5 share agree to rounding; the other models run the same code in both and agree exactly.
constexpr double bound_two_programs = 5e-15;  // relative; measured at most 2.2e-16 (gcc)

void report(const char* name, const order5_errors& e, double bound_prefix = 0.0) {
  MESSAGE(std::string(name), ": h_ab error ", e.h_err, " of ", e.h_scale, "; k_ab error ", e.k_err, " of ", e.k_scale,
          "; order-4 outputs differ by ", e.prefix, " of ", e.prefix_scale);
  CHECK(e.prefix <= bound_prefix * e.prefix_scale);
  CHECK(e.h_scale > 0.0);
  CHECK(e.h_err <= 1e-8 * e.h_scale);  // measured at most 1.1e-9 of the scale (gamma logistic, gcc)
  CHECK(e.k_scale > 0.0);
  CHECK(e.k_err <= 3e-14 * e.k_scale);  // measured at most 3.8e-15 of the scale (Gaussian)
}

void report_phi(const char* name, const phi_errors& e, double bound_orders = 2e-16) {
  MESSAGE(std::string(name), ": phi error ", e.err, " of ", e.scale, "; order 5 against order 4 ", e.orders);
  CHECK(e.scale > 0.0);
  CHECK(e.err <= 1.1e-9 * e.scale);  // measured 7.1e-10 of the scale on gcc and CUDA (Student t)
  CHECK(e.orders <= bound_orders * e.scale);  // measured 0 on gcc, 6.9e-17 of the scale on CUDA
}

}  // namespace

TEST_CASE("engine order 5: the order-5 outer pass on a Gaussian with a group effect and a link node") {
  report("gaussian", check_case(gauss_spec(120, 6, 11u), {0.5, 0.3, 0.1, -0.2}));
}

#ifdef LAPLACE_TEST_HAS_FORMULA
TEST_CASE("engine order 5: the order-5 outer pass on the gamma with a logistic curve fed by a link node") {
  report("gamma logistic", check_case(gamma_spec(120, 5, 12u), {3.0, 5.0, std::log(1.5), -2.0}), bound_two_programs);
}
#endif

TEST_CASE("engine order 5: the order-5 outer pass on a Student t") {
  report("student t", check_case(student_spec(120, 13u), {0.2, 0.4, 0.1, -0.1, 1.0}));
}

TEST_CASE("engine order 5: the order-5 outer pass on a Poisson with a group effect") {
  report("poisson", check_case(poisson_spec(150, 6, 14u), {0.4, 0.6}));
}

TEST_CASE("engine order 5: the order-5 outer pass on a Gaussian whose scale is a smooth of the mean") {
  const int n = 40;
  const int J = 8;
  std::vector<double> one(n, 1.0), x(n), y(n);
  for (int i = 0; i < n; ++i) {
    x[i] = -1.0 + 2.0 * static_cast<double>(i) / 39.0;
    y[i] = 0.3 + 0.8 * x[i] + 0.5 * std::sin(7.0 * static_cast<double>(i));
  }
  const auto owner = lb::bspline_basis_owner::uniform_clamped(-1.5, 2.5, J, 3);
  le::pointwise_node sm;
  sm.kind = le::pointwise_node_kind::smooth_of_value;
  sm.input[0] = 0;

  le::row_model_spec s;
  s.n_predictors = 1;
  s.distrib = GAUSS;
  s.n_global = 2 + J;
  s.y = y;
  s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1)};
  s.nodes = {sm, link_node(1)};
  s.smooths.resize(1);
  s.smooths[0].coefficient_first = 2;
  s.smooths[0].basis = le::smooth_basis_kind::bspline;
  s.smooths[0].spline = owner.host();
  s.param_value = {0, 2};

  std::vector<double> x0 = {0.35, 0.8};
  for (int j = 0; j < J; ++j) x0.push_back(-0.5 + 0.2 * std::sin(static_cast<double>(j + 1)));

  report("smooth Gaussian", check_case(s, x0));
  report_phi("smooth Gaussian", check_phi(s, x0));
}

TEST_CASE("engine order 5: the order-5 outer pass on a gamma whose shape is a smooth of a link node") {
  const int n = 40;
  const int J = 7;
  std::vector<double> one(n, 1.0), x(n), y(n);
  for (int i = 0; i < n; ++i) {
    x[i] = -1.0 + 2.0 * static_cast<double>(i) / 39.0;
    y[i] = std::exp(0.3 + 0.5 * x[i]) * (1.0 + 0.4 * std::sin(5.0 * static_cast<double>(i)));
  }
  const auto owner = lb::bspline_basis_owner::uniform_clamped(0.2, 4.0, J, 3);
  le::pointwise_node sm;
  sm.kind = le::pointwise_node_kind::smooth_of_value;
  sm.input[0] = 1;

  le::row_model_spec s;
  s.n_predictors = 1;
  s.distrib = GAMMA;
  s.n_global = 2 + J;
  s.y = y;
  s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1)};
  s.nodes = {link_node(0), sm, link_node(2)};
  s.smooths.resize(1);
  s.smooths[0].coefficient_first = 2;
  s.smooths[0].basis = le::smooth_basis_kind::bspline;
  s.smooths[0].spline = owner.host();
  s.param_value = {1, 3};

  std::vector<double> x0 = {0.3, 0.5};
  for (int j = 0; j < J; ++j) x0.push_back(-1.0 + 0.15 * std::cos(static_cast<double>(j + 1)));

  report("smooth gamma", check_case(s, x0));
  report_phi("smooth gamma", check_phi(s, x0));
}

TEST_CASE("engine order 5: the order-5 outer pass on a Student t whose scale is a smooth of a linear predictor (three predictors)") {
  const auto owner = lb::bspline_basis_owner::uniform_clamped(-2.0, 2.0, 7, 3);
  const le::row_model_spec s = smooth_student_spec(owner);
  std::vector<double> x0 = {1.0, 0.5, 0.0, 1.0, 1.6};
  for (int j = 0; j < 7; ++j) x0.push_back(-0.3 + 0.1 * std::sin(static_cast<double>(j + 1)));

  report("smooth Student", check_case(s, x0));
  report_phi("smooth Student", check_phi(s, x0));
}

TEST_CASE("engine order 5: phi, the fourth derivatives against the third moment, against differences on the host") {
  report_phi("gaussian", check_phi(gauss_spec(120, 6, 11u), {0.5, 0.3, 0.1, -0.2}));
#ifdef LAPLACE_TEST_HAS_FORMULA
  report_phi("gamma logistic", check_phi(gamma_spec(120, 5, 12u), {3.0, 5.0, std::log(1.5), -2.0}), bound_two_programs);
#endif
  report_phi("student t", check_phi(student_spec(120, 13u), {0.2, 0.4, 0.1, -0.1, 1.0}));
  report_phi("poisson", check_phi(poisson_spec(150, 6, 14u), {0.4, 0.6}));
}

TEST_CASE("engine order 5: the refusals of the order-5 pass") {
  const pass_case c = make_case(gauss_spec(40, 4, 15u), {0.5, 0.3, 0.1, -0.2}, 1);
  const std::vector<double> w1(c.N, 0.1);
  CHECK_THROWS_WITH_AS(run_pass<4>(c, 5, c.x, {w1}, {1.0}, c.mvec),
                       "assemble_outer_row_model: order 5 is compiled only with MaxOrder = 5", std::invalid_argument);
  const int Jbig = le::outer_cumulant_vector_capacity + 1;
  std::vector<std::vector<double>> wbig(Jbig, w1);
  std::vector<double> kbig(static_cast<std::size_t>(Jbig) * Jbig * Jbig, 0.0);
  CHECK_THROWS_AS(run_pass(c, 5, c.x, wbig, kbig, c.mvec), std::invalid_argument);
  CHECK_THROWS_WITH_AS(run_pass(c, 5, c.x, {w1}, {1.0}, c.mvec, le::marginal_determinant_information::expected),
                       "assemble_outer_row_model: the order-5 pass reads the observed derivatives only",
                       std::invalid_argument);
  CHECK_THROWS_WITH_AS(run_pass(c, 4, c.x, {w1}, {1.0}, c.mvec, le::marginal_determinant_information::expected),
                       "assemble_outer_row_model: the order-4 pass with a third cumulant reads the observed derivatives only",
                       std::invalid_argument);
  CHECK_THROWS_AS(run_pass(c, 5, c.x, {w1}, {1.0, 2.0}, c.mvec), std::invalid_argument);
  // V without room for the J vectors, and a negative J, through the library's function directly
  dvec xd("x", c.N), Hi("Hi", c.I), kd("kappa", 1), k0("kappa", 0);
  dmat V("V", c.N, c.A + 1);  // the directions and m, not w_1
  std::vector<double> out;
  CHECK_THROWS_WITH_AS((le::assemble_outer_row_model<order5_distribs, 5>(
                           c.m, 5, xd, Hi, V, c.A, out, le::marginal_determinant_information::observed, 1, kd)),
                       "assemble_outer_row_model: V must hold the directions, m and the J vectors", std::invalid_argument);
  CHECK_THROWS_AS((le::assemble_outer_row_model<order5_distribs, 5>(
                      c.m, 5, xd, Hi, V, c.A, out, le::marginal_determinant_information::observed, -1, k0)),
                  std::invalid_argument);
}
