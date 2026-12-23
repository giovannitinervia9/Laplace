// Shared model builders, device wrappers, and error helpers for the
// vector-unit row and outer tests.
#pragma once

#include <laplace/bijector/log_cholesky.hpp>
#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/dirichlet.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/mvgaussian2.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/engine/detail/vector_unit_outer.hpp>
#include <laplace/engine/detail/vector_unit_rows.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace vector_unit_test {

namespace le = laplace::engine;
namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
namespace lb = laplace::bijector;

using log_chol = lp::unstructured_pdmat<lb::log_cholesky_bijector>;
using mvg1_t = ld::mvgaussian1_distrib<log_chol>;
using mvg2_t = ld::mvgaussian2_distrib<log_chol>;
using mvt1_t = ld::mvstudent_t1_distrib<log_chol>;
using dir_t = ld::dirichlet_distrib;

template <class D>
struct vector_case {
  std::string name;
  D law;
  le::row_model_spec spec;
  le::row_model model;
  std::vector<double> x;
};

inline le::pointwise_node make_link_node(int input, const lb::scalar_bijector& bij) {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::link;
  nd.input[0] = input;
  nd.link = bij;
  return nd;
}

inline double rand_uniform(std::mt19937_64& rng, double lo, double hi) {
  const double u = static_cast<double>((rng() >> 11) + 1) * (1.0 / 9007199254740994.0);
  return lo + (hi - lo) * u;
}

inline double rand_normal(std::mt19937_64& rng) {
  const double u1 = rand_uniform(rng, 0.0, 1.0);
  const double u2 = rand_uniform(rng, 0.0, 1.0);
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.2831853071795864769 * u2);
}

// (a) mvgaussian1 over log-Cholesky, d = 2, P = R = 5, n = 40, every predictor
// with an intercept and one covariate (global), a group of 8 with two random
// intercepts (one on mu_1, one on both mu_2 and s_1), weights in [0.5, 2],
// and an offset on mu_1.
inline vector_case<mvg1_t> make_model_mvgaussian1() {
  std::mt19937_64 rng(2026122211ULL);
  constexpr int d = 2, P = 5, R = 5, n = 40, G = 8;

  vector_case<mvg1_t> c;
  c.name = "mvgaussian1";
  c.law = mvg1_t(log_chol(d));

  le::row_model_spec& s = c.spec;
  s.n_predictors = R;
  s.n_global = 2 * R;
  s.n_groups = G;
  s.group_width = 2;
  s.group.resize(n);
  s.weight.resize(n);
  s.offset.resize(R);
  s.offset[0].resize(n);
  s.y.resize(n);
  std::vector<double> y1(n);
  std::vector<double> one(n, 1.0);
  std::vector<std::vector<double>> cov(R, std::vector<double>(n));

  for (int i = 0; i < n; ++i) {
    s.group[i] = i % G;
    s.weight[i] = rand_uniform(rng, 0.5, 2.0);
    s.offset[0][i] = rand_uniform(rng, -0.4, 0.4);
    for (int r = 0; r < R; ++r) cov[r][i] = rand_uniform(rng, -1.0, 1.0);
    s.y[i] = 0.4 + 0.5 * cov[0][i] + s.offset[0][i] + 0.7 * rand_normal(rng);
    y1[i] = -0.3 + 0.4 * cov[1][i] + 0.8 * rand_normal(rng);
  }
  s.data_column = {y1};
  s.distrib_data = {0};

  for (int r = 0; r < R; ++r) {
    s.design.push_back(le::design_column(r, one, 2 * r));
    s.design.push_back(le::design_column(r, cov[r], 2 * r + 1));
  }
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.design.push_back(le::design_group_effect(s, 1, one, 1));
  s.design.push_back(le::design_group_effect(s, 2, one, 1));
  s.param_value = {0, 1, 2, 3, 4};

  c.model = le::build_row_model(s, P, 8);
  const int N = c.model.n_coordinates();
  c.x.resize(N);
  for (int j = 0; j < N; ++j) c.x[j] = rand_uniform(rng, -0.35, 0.35);
  return c;
}

// (b) dirichlet, d = 3, P = 3, R = 3, phi through a log link node; n = 30,
// groups of 5 with one effect on eta_1.
inline vector_case<dir_t> make_model_dirichlet() {
  std::mt19937_64 rng(2026122222ULL);
  constexpr int d = 3, P = 3, R = 3, n = 30, G = 5;

  vector_case<dir_t> c;
  c.name = "dirichlet";
  c.law = dir_t(d);

  le::row_model_spec& s = c.spec;
  s.n_predictors = R;
  s.n_global = 2 * R;
  s.n_groups = G;
  s.group_width = 1;
  s.group.resize(n);
  s.y.resize(n);
  std::vector<double> y1(n), y2(n);
  std::vector<double> one(n, 1.0);
  std::vector<std::vector<double>> cov(R, std::vector<double>(n));

  for (int i = 0; i < n; ++i) {
    s.group[i] = i % G;
    for (int r = 0; r < R; ++r) cov[r][i] = rand_uniform(rng, -1.0, 1.0);
    const double u0 = rand_uniform(rng, 0.2, 1.0);
    const double u1 = rand_uniform(rng, 0.2, 1.0);
    const double u2 = rand_uniform(rng, 0.2, 1.0);
    const double sum = u0 + u1 + u2;
    s.y[i] = u0 / sum;
    y1[i] = u1 / sum;
    y2[i] = u2 / sum;
  }
  s.data_column = {y1, y2};
  s.distrib_data = {0, 1};

  for (int r = 0; r < R; ++r) {
    s.design.push_back(le::design_column(r, one, 2 * r));
    s.design.push_back(le::design_column(r, cov[r], 2 * r + 1));
  }
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.nodes = {make_link_node(2, lb::scalar_bijector{lb::scalar_bijector_map::log})};
  s.param_value = {0, 1, 3};

  c.model = le::build_row_model(s, P, 8);
  const int N = c.model.n_coordinates();
  c.x.resize(N);
  for (int j = 0; j < N; ++j) c.x[j] = rand_uniform(rng, -0.35, 0.35);
  c.x[4] = 1.4;  // intercept of log(phi) so phi is around 4
  return c;
}

// (c) mvgaussian2 over log-Cholesky, d = 2, P = 5, R = 4: s_1 and s_2 read the
// same predictor (predictor 2), L_21 through a softplus link node (predictor 3);
// no groups.
inline vector_case<mvg2_t> make_model_mvgaussian2() {
  std::mt19937_64 rng(2026122233ULL);
  constexpr int d = 2, P = 5, R = 4, n = 35;

  vector_case<mvg2_t> c;
  c.name = "mvgaussian2";
  c.law = mvg2_t(log_chol(d));

  le::row_model_spec& s = c.spec;
  s.n_predictors = R;
  s.n_global = 2 * R;
  s.y.resize(n);
  std::vector<double> y1(n);
  std::vector<double> one(n, 1.0);
  std::vector<std::vector<double>> cov(R, std::vector<double>(n));

  for (int i = 0; i < n; ++i) {
    for (int r = 0; r < R; ++r) cov[r][i] = rand_uniform(rng, -1.0, 1.0);
    s.y[i] = 0.2 + 0.4 * cov[0][i] + 0.7 * rand_normal(rng);
    y1[i] = -0.2 + 0.3 * cov[1][i] + 0.7 * rand_normal(rng);
  }
  s.data_column = {y1};
  s.distrib_data = {0};

  for (int r = 0; r < R; ++r) {
    s.design.push_back(le::design_column(r, one, 2 * r));
    s.design.push_back(le::design_column(r, cov[r], 2 * r + 1));
  }
  s.nodes = {make_link_node(3, lb::scalar_bijector::softplus(1.0))};
  s.param_value = {0, 1, 2, 4, 2};

  c.model = le::build_row_model(s, P, 8);
  const int N = c.model.n_coordinates();
  c.x.resize(N);
  for (int j = 0; j < N; ++j) c.x[j] = rand_uniform(rng, -0.35, 0.35);
  return c;
}

// (d) mvstudent_t1 over log-Cholesky, d = 2, P = R = 6, nu through a log link
// node with its own predictor (intercept and covariate, nu about 3 to 10),
// n = 40, groups of 8 with one random intercept on mu_1 and one on nu's predictor.
inline vector_case<mvt1_t> make_model_mvstudent_t1() {
  std::mt19937_64 rng(2026122244ULL);
  constexpr int d = 2, P = 6, R = 6, n = 40, G = 8;

  vector_case<mvt1_t> c;
  c.name = "mvstudent_t1";
  c.law = mvt1_t(log_chol(d));

  le::row_model_spec& s = c.spec;
  s.n_predictors = R;
  s.n_global = 2 * R;
  s.n_groups = G;
  s.group_width = 2;
  s.group.resize(n);
  s.y.resize(n);
  std::vector<double> y1(n);
  std::vector<double> one(n, 1.0);
  std::vector<std::vector<double>> cov(R, std::vector<double>(n));

  for (int i = 0; i < n; ++i) {
    s.group[i] = i % G;
    for (int r = 0; r < R; ++r) cov[r][i] = rand_uniform(rng, -1.0, 1.0);
    s.y[i] = 0.3 + 0.5 * cov[0][i] + 0.8 * rand_normal(rng);
    y1[i] = -0.4 + 0.4 * cov[1][i] + 0.8 * rand_normal(rng);
  }
  s.data_column = {y1};
  s.distrib_data = {0};

  for (int r = 0; r < R; ++r) {
    s.design.push_back(le::design_column(r, one, 2 * r));
    s.design.push_back(le::design_column(r, cov[r], 2 * r + 1));
  }
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.design.push_back(le::design_group_effect(s, 5, one, 1));
  s.nodes = {make_link_node(5, lb::scalar_bijector{lb::scalar_bijector_map::log})};
  s.param_value = {0, 1, 2, 3, 4, 6};

  c.model = le::build_row_model(s, P, 8);
  const int N = c.model.n_coordinates();
  c.x.resize(N);
  for (int j = 0; j < N; ++j) c.x[j] = rand_uniform(rng, -0.25, 0.25);
  c.x[10] = 1.7;  // intercept of log(nu) so nu stays around 3 to 10
  return c;
}

// The model of a bivariate case with missing components: unit i misses the first, the second, both or none, by i mod 4.
template <class D>
vector_case<D> with_missing(vector_case<D> c) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (std::size_t i = 0; i < c.spec.y.size(); ++i) {
    if (i % 4 == 1 || i % 4 == 3) c.spec.y[i] = nan;
    if (i % 4 == 2 || i % 4 == 3) c.spec.data_column[0][i] = nan;
  }
  c.name += " missing";
  c.model = le::build_row_model(c.spec, static_cast<int>(c.spec.param_value.size()), 8);
  return c;
}

template <class D, le::row_quantity Q>
le::row_assembly run_vector_rows(const le::row_model& m, const D& law, const std::vector<double>& x) {
  const int N = m.n_coordinates();
  const int I = m.view.information_size;
  constexpr bool g = Q != le::row_quantity::value;
  constexpr bool h = Q == le::row_quantity::observed_information || Q == le::row_quantity::expected_information;
  const int size = 1 + (g ? N : 0) + (h ? I : 0);

  Kokkos::View<double*, le::row_model_view::mem> xd("vec_x", N);
  auto hx = Kokkos::create_mirror_view(xd);
  for (int j = 0; j < N; ++j) hx(j) = x[j];
  Kokkos::deep_copy(xd, hx);

  le::row_model_view::dview acc("vec_acc", size);
  le::assemble_vector_rows<D, Q>(m.view, law, xd, acc);
  auto hacc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), acc);

  le::row_assembly out;
  out.value = hacc(0);
  out.gradient.assign(g ? N : 0, 0.0);
  for (int j = 0; g && j < N; ++j) out.gradient[j] = hacc(1 + j);
  out.information.assign(h ? I : 0, 0.0);
  for (int j = 0; h && j < I; ++j) out.information[j] = hacc(1 + N + j);
  return out;
}

template <class D, int Order>
std::vector<double> run_vector_outer(const le::row_model& m, const D& law, const std::vector<double>& x,
                                     const std::vector<double>& hi, const std::vector<double>& v_colmajor, int nA) {
  const int N = m.n_coordinates();
  const int I = m.view.information_size;
  const int effA = Order == 4 ? nA : 0;
  const le::outer_pass_layout lo{N, effA, I};
  const int total = lo.size(Order);

  Kokkos::View<double*, le::row_model_view::mem> xd("vec_outer_x", N);
  auto hx = Kokkos::create_mirror_view(xd);
  for (int j = 0; j < N; ++j) hx(j) = x[j];
  Kokkos::deep_copy(xd, hx);

  Kokkos::View<double*, le::row_model_view::mem> hid("vec_outer_hi", I);
  auto hh = Kokkos::create_mirror_view(hid);
  for (int q = 0; q < I; ++q) hh(q) = hi[q];
  Kokkos::deep_copy(hid, hh);

  Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> Vd("vec_outer_V", N, std::max(effA, 1));
  if (effA > 0) {
    auto hv = Kokkos::create_mirror_view(Vd);
    for (int a = 0; a < effA; ++a)
      for (int j = 0; j < N; ++j) hv(j, a) = v_colmajor[static_cast<std::size_t>(a) * N + j];
    Kokkos::deep_copy(Vd, hv);
  }

  le::row_model_view::dview acc("vec_outer_acc", total);
  le::assemble_vector_outer_rows<D, Order>(m.view, law, xd, hid, Vd, effA, acc);
  auto hacc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), acc);
  return std::vector<double>(hacc.data(), hacc.data() + total);
}

inline std::vector<double> expand_information(const le::row_model& m, const std::vector<double>& info) {
  const int N = m.n_coordinates();
  std::vector<double> H(static_cast<std::size_t>(N) * N, 0.0);
  for (std::size_t q = 0; q < m.information_row.size(); ++q) {
    const int r = m.information_row[q];
    const int c = m.information_column[q];
    H[static_cast<std::size_t>(r) * N + c] = info[q];
    H[static_cast<std::size_t>(c) * N + r] = info[q];
  }
  return H;
}

inline double normwise_rel_error(const std::vector<double>& a, const std::vector<double>& b) {
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = a[i] - b[i];
    num += d * d;
    den += b[i] * b[i];
  }
  return std::sqrt(num) / std::max(1.0, std::sqrt(den));
}

inline void print_error(const std::string& model, const std::string& quantity, double err) {
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) {
    std::printf("%-14s %-20s rel_err = %.3e\n", model.c_str(), quantity.c_str(), err);
  }
}

}  // namespace vector_unit_test
