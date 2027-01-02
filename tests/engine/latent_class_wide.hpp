// Shared helpers for the wide latent-class tests (g3, k5) and the outer-pass mpmath references
// (tools/reference/engine_latent_class_outer.py).
#pragma once

#include "latent_class_common.hpp"
#include "recursion_outer4_common.hpp"

#include <stdexcept>

namespace latent_class_test {

using g3_mixture = ld::finite_mixture_distrib<ld::gaussian1_distrib, 3>;
using k5_mixture = ld::finite_mixture_distrib<ld::poisson_distrib, 5>;

inline constexpr double inner_bound = 1e-14, outer_bound = 5e-14;

// g3 or k5 on the data d
inline le::row_model_spec wide_spec(const std::string& name, const latent_data& d) {
  const int n = static_cast<int>(d.y.size());
  int G = 0;
  for (int g : d.group) G = std::max(G, g + 1);
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  le::row_model_spec m;
  m.y = d.y;
  m.group = d.group, m.n_groups = G, m.group_width = 1;
  m.reduction.kind = le::row_reduction_kind::log_sum_exp;
  if (name == "g3") {
    // coordinates: b00, b01, b10, b11, b20, b21, s0, s1, s2, a0, a1, r_0 .. r_{G-1}
    // predictors: 0 mu0, 1 s0, 2 mu1, 3 s1, 4 mu2, 5 s2, 6 a0, 7 a1
    m.n_predictors = 8, m.n_global = 11, m.distrib = 0, m.latent_classes = 3;
    m.design = {le::design_column(0, one, 0), le::design_column(0, d.x, 1), le::design_column(1, one, 6),
                le::design_column(2, one, 2), le::design_column(2, d.x, 3), le::design_column(3, one, 7),
                le::design_column(4, one, 4), le::design_column(4, d.x, 5), le::design_column(5, one, 8),
                le::design_column(6, one, 9), le::design_column(7, one, 10)};
    m.design.push_back(le::design_group_effect(m, 0, one, 0));
    m.design.push_back(le::design_group_effect(m, 2, one, 0));
    m.design.push_back(le::design_group_effect(m, 4, one, 0));
    m.nodes = {engine_test::link_node(1), engine_test::link_node(3), engine_test::link_node(5)};  // values 8, 9, 10
    m.distrib_instance = le::make_row_distrib_instance(g3_mixture{});
    m.param_value = {0, 8, 2, 9, 4, 10, 6, 7};
  } else {
    // k5: coordinates b0..b4, a0..a3, r_0 .. r_{G-1}; predictors 0..4 log mu_k, 5..8 weights a_j
    m.n_predictors = 9, m.n_global = 9, m.distrib = 0, m.latent_classes = 5;
    for (int k = 0; k < 5; ++k) {
      m.design.push_back(le::design_column(k, one, k));
      m.design.push_back(le::design_group_effect(m, k, one, 0));
      m.nodes.push_back(engine_test::link_node(k));  // values 9 .. 13
    }
    for (int j = 0; j < 4; ++j) m.design.push_back(le::design_column(5 + j, one, 5 + j));
    m.distrib_instance = le::make_row_distrib_instance(k5_mixture{});
    m.param_value = {9, 10, 11, 12, 13, 5, 6, 7, 8};
  }
  return m;
}

inline le::row_model_spec wide_spec(const std::string& name) { return wide_spec(name, read_data(name)); }

struct outer_reference {
  std::vector<double> x, d, w, v0, v1;
  double F = 0.0;
  std::vector<double> g, H, C, tau, T0, T1;
  std::vector<double> q;  // length 3: (0, 0), (0, 1), (1, 1)
};

inline outer_reference read_outer_reference(const std::string& name, const std::string& point) {
  const auto rows = read_csv("engine_latent_class_outer_" + name + ".csv");
  outer_reference r;
  int N = 0;
  for (const auto& c : rows)
    if (c[0] == point && c[1] == "x") ++N;
  REQUIRE(N > 0);
  const auto n = static_cast<std::size_t>(N);
  r.x.assign(n, 0.0), r.d.assign(n, 0.0), r.w.assign(n, 0.0);
  r.v0.assign(n, 0.0), r.v1.assign(n, 0.0);
  r.g.assign(n, 0.0), r.tau.assign(n, 0.0);
  r.H.assign(n * n, 0.0), r.C.assign(n * n, 0.0);
  r.T0.assign(n * n, 0.0), r.T1.assign(n * n, 0.0);
  r.q.assign(3, 0.0);
  for (const auto& c : rows) {
    if (c[0] != point) continue;
    const std::string& kind = c[1];
    const int i = std::stoi(c[2]), j = std::stoi(c[3]);
    const double v = hex(c[4]) + hex(c[5]);
    if (kind == "x") r.x[static_cast<std::size_t>(i)] = v;
    else if (kind == "d") r.d[static_cast<std::size_t>(i)] = v;
    else if (kind == "w") r.w[static_cast<std::size_t>(i)] = v;
    else if (kind == "v0") r.v0[static_cast<std::size_t>(i)] = v;
    else if (kind == "v1") r.v1[static_cast<std::size_t>(i)] = v;
    else if (kind == "F") r.F = v;
    else if (kind == "g") r.g[static_cast<std::size_t>(i)] = v;
    else if (kind == "tau") r.tau[static_cast<std::size_t>(i)] = v;
    else if (kind == "H") r.H[static_cast<std::size_t>(i) * n + j] = r.H[static_cast<std::size_t>(j) * n + i] = v;
    else if (kind == "C") r.C[static_cast<std::size_t>(i) * n + j] = r.C[static_cast<std::size_t>(j) * n + i] = v;
    else if (kind == "T0") r.T0[static_cast<std::size_t>(i) * n + j] = r.T0[static_cast<std::size_t>(j) * n + i] = v;
    else if (kind == "T1") r.T1[static_cast<std::size_t>(i) * n + j] = r.T1[static_cast<std::size_t>(j) * n + i] = v;
    else if (kind == "q") r.q[static_cast<std::size_t>(le::packed_pair(i, j, 2))] = v;
  }
  return r;
}

inline std::vector<double> dense_layout(const le::row_model& m, const double* data) {
  const int N = m.n_coordinates();
  std::vector<double> M(static_cast<std::size_t>(N) * N, 0.0);
  for (std::size_t q = 0; q < m.information_row.size(); ++q) {
    const int r = m.information_row[q], c = m.information_column[q];
    M[static_cast<std::size_t>(r) * N + c] += data[q];
    if (r != c) M[static_cast<std::size_t>(c) * N + r] += data[q];
  }
  return M;
}

// largest |got - ref| over max(1, largest |ref|)
inline double object_error(const std::vector<double>& got, const std::vector<double>& ref) {
  REQUIRE(got.size() == ref.size());
  double worst = 0.0, scale = 1.0;
  for (std::size_t k = 0; k < got.size(); ++k) {
    CHECK(std::isfinite(got[k]));
    worst = std::max(worst, std::abs(got[k] - ref[k]));
    scale = std::max(scale, std::abs(ref[k]));
  }
  return worst / scale;
}

template <class D>
void check_reference(const le::row_model& m, const std::string& name, const std::string& point,
                     double bound_inner = inner_bound, double bound_outer = outer_bound,
                     bool with_outer = true) {
  const outer_reference r = read_outer_reference(name, point);
  const int N = m.n_coordinates();
  REQUIRE(static_cast<int>(r.x.size()) == N);

  const auto v = run<D>(m, r.x, le::row_quantity::value);
  const auto g = run<D>(m, r.x, le::row_quantity::gradient);
  const auto h = run<D>(m, r.x, le::row_quantity::observed_information);
  const auto c = run<D>(m, r.x, le::row_quantity::complete_data_information);
  const double eF = std::abs(v.value - r.F) / std::max(1.0, std::abs(r.F));
  const double eg = object_error(g.gradient, r.g);
  const double eH = object_error(dense_information(m, h), r.H);
  const double eC = object_error(dense_information(m, c), r.C);
  MESSAGE(name << " [" << point << "] F: " << eF << ", g: " << eg << ", H: " << eH << ", C: " << eC);
  CHECK(std::isfinite(v.value));
  CHECK(eF <= bound_inner);
  CHECK(eg <= bound_inner);
  CHECK(eH <= bound_inner);
  CHECK(eC <= bound_inner);
  if (!with_outer) return;

  std::vector<double> Hi(static_cast<std::size_t>(N) * N, 0.0);
  for (int row = 0; row < N; ++row)
    for (int col = 0; col < N; ++col)
      Hi[static_cast<std::size_t>(row) * N + col] = (row == col ? r.d[row] : 0.0) + r.w[row] * r.w[col];
  const std::vector<std::vector<double>> dirs = {r.v0, r.v1};

  const std::vector<double> tau3 = outer4_test::run_outer_tau<latent_list<D>>(m, r.x, Hi);
  const std::vector<double> out4 = outer4_test::run_outer_order4<latent_list<D>>(m, r.x, Hi, dirs);
  const le::outer_pass_layout lo{N, 2, m.view.information_size};
  REQUIRE(static_cast<int>(tau3.size()) == N);
  REQUIRE(static_cast<int>(out4.size()) == lo.size(4));

  const std::vector<double> tau4(out4.begin(), out4.begin() + N);
  CHECK(object_error(tau4, tau3) <= 1e-13);

  const double etau = object_error(tau3, r.tau);
  const double eT0 = object_error(dense_layout(m, out4.data() + lo.third_direction(0)), r.T0);
  const double eT1 = object_error(dense_layout(m, out4.data() + lo.third_direction(1)), r.T1);
  const std::vector<double> q4 = {out4[static_cast<std::size_t>(lo.fourth_pair(0))],
                                  out4[static_cast<std::size_t>(lo.fourth_pair(1))],
                                  out4[static_cast<std::size_t>(lo.fourth_pair(2))]};
  const double eq = object_error(q4, r.q);
  MESSAGE(name << " [" << point << "] tau: " << etau << ", T0: " << eT0 << ", T1: " << eT1 << ", q: " << eq);
  CHECK(etau <= bound_outer);
  CHECK(eT0 <= bound_outer);
  CHECK(eT1 <= bound_outer);
  CHECK(eq <= bound_outer);
}

}  // namespace latent_class_test

// The row kernels of the g3 and k5 mixtures on a model without latent classes: the passes of their lists reach them, no
// test runs them, and nvcc takes long on a law of 8 or 9 parameters. Specializations that throw take their place
// (test_latent_class_inst_*.cpp).
#define LAPLACE_TEST_PLAIN_ROWS(D, Q)                                                                         \
  template <>                                                                                                 \
  void laplace::engine::assemble_rows<D, laplace::engine::row_quantity::Q, false, false>(                     \
      const laplace::engine::row_model_view&, const D&,                                                       \
      const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&,                               \
      const laplace::engine::row_model_view::dview&)
#define LAPLACE_TEST_PLAIN_OUTER(D, O, I)                                                                     \
  template <>                                                                                                 \
  void laplace::engine::assemble_outer_rows<D, O, laplace::engine::marginal_determinant_information::I,       \
                                            false, false>(                                                    \
      const laplace::engine::row_model_view&, const D&,                                                       \
      const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&,                               \
      const laplace::engine::outer_information_view&, const laplace::engine::outer_matrix_view&, int,         \
      const laplace::engine::row_model_view::dview&, int,                                                     \
      const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&)
// BODY: a semicolon to declare them, a body to define them
#define LAPLACE_TEST_PLAIN_ROWS_ALL(D, BODY)              \
  LAPLACE_TEST_PLAIN_ROWS(D, value) BODY                  \
  LAPLACE_TEST_PLAIN_ROWS(D, gradient) BODY               \
  LAPLACE_TEST_PLAIN_ROWS(D, observed_information) BODY   \
  LAPLACE_TEST_PLAIN_ROWS(D, expected_information) BODY
#define LAPLACE_TEST_PLAIN_OUTER_ALL(D, BODY)   \
  LAPLACE_TEST_PLAIN_OUTER(D, 3, observed) BODY \
  LAPLACE_TEST_PLAIN_OUTER(D, 3, expected) BODY \
  LAPLACE_TEST_PLAIN_OUTER(D, 4, observed) BODY \
  LAPLACE_TEST_PLAIN_OUTER(D, 4, expected) BODY
#define LAPLACE_TEST_NOT_COMPILED \
  { throw std::logic_error("engine tests: the kernels of this mixture without latent classes are not compiled"); }

#ifndef LAPLACE_TEST_NO_EXTERN_INSTANCES
LAPLACE_TEST_PLAIN_ROWS_ALL(latent_class_test::g3_mixture, ;)
LAPLACE_TEST_PLAIN_OUTER_ALL(latent_class_test::g3_mixture, ;)
LAPLACE_TEST_PLAIN_ROWS_ALL(latent_class_test::k5_mixture, ;)
LAPLACE_TEST_PLAIN_OUTER_ALL(latent_class_test::k5_mixture, ;)
LAPLACE_TEST_LATENT_ALL(extern, latent_class_test::g3_mixture)
LAPLACE_TEST_LATENT_ALL(extern, latent_class_test::k5_mixture)
#endif
