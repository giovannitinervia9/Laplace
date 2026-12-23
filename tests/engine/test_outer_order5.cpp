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

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lb = laplace::basis;
using namespace engine_test;
using order5_distribs = le::smooth_distrib_list<laplace::distrib::gaussian1_distrib, laplace::distrib::gamma1_distrib,
                                                laplace::distrib::student_t1_distrib, laplace::distrib::poisson_distrib>;
enum : int { POISSON5 = 3 };
using dvec = Kokkos::View<double*, le::row_model_view::mem>;
using dmat = Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem>;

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
  s.smooth.coefficient_first = 5;
  s.smooth.basis = le::smooth_basis_kind::bspline;
  s.smooth.spline = owner.host();
  s.nodes = {sm, link_node(3), link_node(2)};
  s.param_value = {0, 4, 5};
  return s;
}

struct pass_case {
  le::row_model m;
  int N = 0, I = 0, A = 2;
  std::vector<double> x, hi, v, mvec, w;  // v: N x A, w: N x J (column-major)
};

pass_case make_case(const le::row_model_spec& s, const std::vector<double>& x0, int J) {
  pass_case c;
  c.m = le::build_row_model(s, static_cast<int>(s.param_value.size()));
  c.N = c.m.n_coordinates(), c.I = c.m.view.information_size;
  c.x.assign(c.N, 0.0);
  for (std::size_t j = 0; j < x0.size(); ++j) c.x[j] = x0[j];
  c.hi.resize(c.I);
  for (int q = 0; q < c.I; ++q)
    c.hi[q] = c.m.information_row[q] == c.m.information_column[q] ? 2e-2 : 3e-3 * std::cos(0.37 * q);
  c.v.resize(static_cast<std::size_t>(c.N) * c.A);
  for (int a = 0; a < c.A; ++a)
    for (int j = 0; j < c.N; ++j) c.v[a * c.N + j] = std::sin(0.11 * (j + 1) * (a + 1) + 0.3);
  c.mvec.resize(c.N);
  for (int j = 0; j < c.N; ++j) c.mvec[j] = 0.05 * std::cos(0.7 * j + 0.2);
  c.w.resize(static_cast<std::size_t>(c.N) * J);
  for (int k = 0; k < J; ++k)
    for (int j = 0; j < c.N; ++j) c.w[k * c.N + j] = 0.1 * std::sin(0.53 * (j + 1) + 1.1 * k);
  return c;
}

// one pass: order 4 or 5, at x, with the directions, m and the J vectors ws (each of length N) and kappa (J^3)
template <int MaxOrder = 5>
std::vector<double> run_pass(const pass_case& c, int order, const std::vector<double>& x,
                             const std::vector<std::vector<double>>& ws, const std::vector<double>& kappa,
                             const std::vector<double>& mvec,
                             le::marginal_determinant_information info = le::marginal_determinant_information::observed) {
  const int J = static_cast<int>(ws.size());
  dvec xd("x", c.N), Hi("Hi", c.I), kd("kappa", kappa.size());
  dmat V("V", c.N, c.A + 1 + J);
  auto hx = Kokkos::create_mirror_view(xd);
  for (int j = 0; j < c.N; ++j) hx(j) = x[j];
  Kokkos::deep_copy(xd, hx);
  auto hh = Kokkos::create_mirror_view(Hi);
  for (int q = 0; q < c.I; ++q) hh(q) = c.hi[q];
  Kokkos::deep_copy(Hi, hh);
  auto hv = Kokkos::create_mirror_view(V);
  for (int j = 0; j < c.N; ++j) {
    for (int a = 0; a < c.A; ++a) hv(j, a) = c.v[a * c.N + j];
    hv(j, c.A) = mvec[j];
    for (int k = 0; k < J; ++k) hv(j, c.A + 1 + k) = ws[k][j];
  }
  Kokkos::deep_copy(V, hv);
  auto hk = Kokkos::create_mirror_view(kd);
  for (std::size_t q = 0; q < kappa.size(); ++q) hk(q) = kappa[q];
  Kokkos::deep_copy(kd, hk);
  std::vector<double> out;
  le::assemble_outer_row_model<order5_distribs, MaxOrder>(c.m, order, xd, Hi, V, c.A, out, info, order >= 4 ? J : 0,
                                                          kd);
  return out;
}

struct order5_errors {
  double h_err = 0.0, h_scale = 0.0, k_err = 0.0, k_scale = 0.0, prefix = 0.0, prefix_scale = 0.0;
};

order5_errors check_case(const le::row_model_spec& s, const std::vector<double>& x0) {
  const int J = 3;
  const pass_case c = make_case(s, x0, J);
  std::vector<std::vector<double>> ws(J, std::vector<double>(c.N));
  for (int k = 0; k < J; ++k)
    for (int j = 0; j < c.N; ++j) ws[k][j] = c.w[k * c.N + j];
  // a symmetric tensor that is not rank one
  std::vector<double> kappa(J * J * J);
  for (int a = 0; a < J; ++a)
    for (int b = 0; b < J; ++b)
      for (int d = 0; d < J; ++d) {
        int t[3] = {a, b, d};
        std::sort(t, t + 3);
        kappa[(a * J + b) * J + d] = 0.3 + 0.7 * t[0] - 0.4 * t[1] * t[2] + 0.2 * (t[0] == t[2]);
      }
  const le::outer_pass_layout lo{c.N, c.A, c.I};
  const std::vector<double> o5 = run_pass(c, 5, c.x, ws, kappa, c.mvec);
  const std::vector<double> o4 = run_pass(c, 4, c.x, {}, {}, c.mvec);
  order5_errors e;
  for (int q = 0; q < lo.size(4); ++q) {
    e.prefix = std::max(e.prefix, std::abs(o5[q] - o4[q]));
    e.prefix_scale = std::max(e.prefix_scale, std::abs(o4[q]));
  }
  // h_ab against the derivative of q_ab along m
  const double eps = 1e-5;
  std::vector<double> xp = c.x, xm = c.x;
  for (int j = 0; j < c.N; ++j) xp[j] += eps * c.mvec[j], xm[j] -= eps * c.mvec[j];
  const std::vector<double> op = run_pass(c, 4, xp, {}, {}, c.mvec), om = run_pass(c, 4, xm, {}, {}, c.mvec);
  for (int ab = 0; ab < lo.n_pairs(); ++ab) {
    const double fd = (op[lo.fourth_pair(ab)] - om[lo.fourth_pair(ab)]) / (2.0 * eps);
    e.h_scale = std::max(e.h_scale, std::abs(o5[lo.fifth_mean_pair(ab)]));
    e.h_err = std::max(e.h_err, std::abs(o5[lo.fifth_mean_pair(ab)] - fd));
  }
  // k_ab by polarization: F(u) = k_ab with one vector u and kappa = 1; Q(a, b, d) = Q5[a, b, d, v_a, v_b]
  std::map<std::vector<int>, std::vector<double>> memo;  // F at the integer combination sum_k n_k w_k
  auto F = [&](std::vector<int> n) {
    auto it = memo.find(n);
    if (it != memo.end()) return it->second;
    std::vector<double> u(c.N, 0.0);
    for (int k = 0; k < J; ++k)
      for (int j = 0; j < c.N; ++j) u[j] += n[k] * ws[k][j];
    const std::vector<double> o = run_pass(c, 5, c.x, {u}, {1.0}, c.mvec);
    std::vector<double> r(lo.n_pairs());
    for (int ab = 0; ab < lo.n_pairs(); ++ab) r[ab] = o[lo.fifth_cumulant_pair(ab)];
    return memo[n] = r;
  };
  auto unit = [&](int a, int b, int d) {
    std::vector<int> n(J, 0);
    if (a >= 0) ++n[a];
    if (b >= 0) ++n[b];
    if (d >= 0) ++n[d];
    return n;
  };
  for (int ab = 0; ab < lo.n_pairs(); ++ab) {
    double want = 0.0;
    for (int a = 0; a < J; ++a)
      for (int b = 0; b < J; ++b)
        for (int d = 0; d < J; ++d) {
          const double Q = (F(unit(a, b, d))[ab] - F(unit(a, b, -1))[ab] - F(unit(a, d, -1))[ab] - F(unit(b, d, -1))[ab] +
                            F(unit(a, -1, -1))[ab] + F(unit(b, -1, -1))[ab] + F(unit(d, -1, -1))[ab]) /
                           6.0;
          want += kappa[(a * J + b) * J + d] * Q;
        }
    e.k_scale = std::max(e.k_scale, std::abs(want));
    e.k_err = std::max(e.k_err, std::abs(o5[lo.fifth_cumulant_pair(ab)] - want));
  }
  return e;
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

// phi = Q4[., E] with E = 3 sym(m (x) Hi) + sum_jkl kappa_jkl w_j (x) w_k (x) w_l, the output at
// fourth_third_moment(order) of an observed pass of order 4 or 5 given m and J vectors, against central
// differences on the host of G(x) = T(x)[E] = 3 m' tau + sum_jkl kappa_jkl T[w_j, w_k] . w_l along each
// coordinate; tau and T[w_j, w_k] come from an order-4 pass at x +- eps e_s whose directions are the w_j and
// which has no third cumulant. Also: phi of the order-5 pass equals that of the order-4 pass.
struct phi_errors {
  double err = 0.0, scale = 0.0, orders = 0.0;
};

phi_errors check_phi(const le::row_model_spec& s, const std::vector<double>& x0) {
  const int J = 3;
  const pass_case c = make_case(s, x0, J);
  std::vector<std::vector<double>> ws(J, std::vector<double>(c.N));
  for (int k = 0; k < J; ++k)
    for (int j = 0; j < c.N; ++j) ws[k][j] = c.w[k * c.N + j];
  std::vector<double> kappa(J * J * J);
  for (int a = 0; a < J; ++a)
    for (int b = 0; b < J; ++b)
      for (int d = 0; d < J; ++d) {
        int t[3] = {a, b, d};
        std::sort(t, t + 3);
        kappa[(a * J + b) * J + d] = 0.3 + 0.7 * t[0] - 0.4 * t[1] * t[2] + 0.2 * (t[0] == t[2]);
      }
  const le::outer_pass_layout lo{c.N, c.A, c.I};
  const std::vector<double> o4 = run_pass(c, 4, c.x, ws, kappa, c.mvec), o5 = run_pass(c, 5, c.x, ws, kappa, c.mvec);
  REQUIRE(static_cast<int>(o4.size()) == lo.fourth_third_moment(4) + c.N);
  REQUIRE(static_cast<int>(o5.size()) == lo.fourth_third_moment(5) + c.N);
  // the twin: directions w, no third cumulant
  pass_case cw = c;
  cw.A = J, cw.v = c.w;
  const le::outer_pass_layout lw{c.N, J, c.I};
  auto G = [&](const std::vector<double>& x) {
    const std::vector<double> o = run_pass(cw, 4, x, {}, {}, c.mvec);
    double g = 0.0;
    for (int r = 0; r < c.N; ++r) g += 3.0 * c.mvec[r] * o[lw.tau() + r];
    for (int a = 0; a < J; ++a)
      for (int b = 0; b < J; ++b) {
        const int i = std::min(a, b), k = std::max(a, b), ab = i * J - i * (i - 1) / 2 + (k - i);
        for (int d = 0; d < J; ++d)
          for (int r = 0; r < c.N; ++r) g += kappa[(a * J + b) * J + d] * o[lw.third_pair(ab) + r] * ws[d][r];
      }
    return g;
  };
  phi_errors e;
  const double eps = 1e-5;
  for (int t = 0; t < c.N; ++t) {
    std::vector<double> xp = c.x, xm = c.x;
    xp[t] += eps, xm[t] -= eps;
    const double fd = (G(xp) - G(xm)) / (2.0 * eps);
    const double phi = o4[lo.fourth_third_moment(4) + t];
    e.scale = std::max(e.scale, std::abs(phi));
    e.err = std::max(e.err, std::abs(phi - fd));
    e.orders = std::max(e.orders, std::abs(o5[lo.fourth_third_moment(5) + t] - phi));
  }
  return e;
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
  s.smooth.coefficient_first = 2;
  s.smooth.basis = le::smooth_basis_kind::bspline;
  s.smooth.spline = owner.host();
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
  s.smooth.coefficient_first = 2;
  s.smooth.basis = le::smooth_basis_kind::bspline;
  s.smooth.spline = owner.host();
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
