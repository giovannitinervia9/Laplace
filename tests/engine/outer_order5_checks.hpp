// Checks of the outer passes of orders 4 and 5 (outer_rows.hpp) on a model: the order-5 outputs against differences of
// order 4 and against polarization, and phi against differences on the host.
#pragma once

#include <doctest/doctest.h>

#include <laplace/distrib/poisson.hpp>
#include <laplace/engine/outer_rows.hpp>

#include "engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <vector>

namespace outer_order5_test {

namespace le = laplace::engine;
using order5_distribs = le::smooth_distrib_list<laplace::distrib::gaussian1_distrib, laplace::distrib::gamma1_distrib,
                                                laplace::distrib::student_t1_distrib, laplace::distrib::poisson_distrib>;
using dvec = Kokkos::View<double*, le::row_model_view::mem>;
using dmat = Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem>;

struct pass_case {
  le::row_model m;
  int N = 0, I = 0, A = 2;
  std::vector<double> x, hi, v, mvec, w;  // v: N x A, w: N x J (column-major)
};

inline pass_case make_case(const le::row_model_spec& s, const std::vector<double>& x0, int J) {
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

inline order5_errors check_case(const le::row_model_spec& s, const std::vector<double>& x0) {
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

// phi = Q4[., E] with E = 3 sym(m (x) Hi) + sum_jkl kappa_jkl w_j (x) w_k (x) w_l, the output at
// fourth_third_moment(order) of an observed pass of order 4 or 5 given m and J vectors, against central
// differences on the host of G(x) = T(x)[E] = 3 m' tau + sum_jkl kappa_jkl T[w_j, w_k] . w_l along each
// coordinate; tau and T[w_j, w_k] come from an order-4 pass at x +- eps e_s whose directions are the w_j and
// which has no third cumulant. Also: phi of the order-5 pass equals that of the order-4 pass.
struct phi_errors {
  double err = 0.0, scale = 0.0, orders = 0.0;
};

inline phi_errors check_phi(const le::row_model_spec& s, const std::vector<double>& x0) {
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

}  // namespace outer_order5_test
