// Tests of the Box-Cox pointwise nodes (box_cox_of_data_node_type, box_cox_log_jacobian_node_type)
// and the response-input symmetric tensor adaptor (detail_rows::response_input_dk):
//   - box_cox_derivatives() and box_cox_of_data_node_type::value() against mpmath references
//     (tools/reference/engine_box_cox.py) inside a Kokkos kernel;
//   - box_cox_log_jacobian_node_type value and derivatives of orders 1 to 5;
//   - node and input declarations of the new and existing node kinds;
//   - detail_rows::response_input_dk<K> for K = 1..5 on gaussian1_distrib against an independent
//     full N^K array built from logpdf_dy_dk.
#include <doctest/doctest.h>

#include <laplace/distrib/gaussian1.hpp>
#include <laplace/engine/pointwise_node.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/detail/response_input.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace {

using bc_view = Kokkos::View<double**, Kokkos::LayoutRight>;
using vec_view = Kokkos::View<double*, Kokkos::LayoutRight>;

struct bc_reference {
  std::vector<double> lam;
  std::vector<double> y;
  std::vector<double> ref;  // 6 values per point (hi + lo)
  int n = 0;
};

bc_reference read_bc_reference() {
  bc_reference r;
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_box_cox_node.csv");
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);
  while (std::getline(f, line)) {
    std::stringstream ss(line);
    std::string x;
    std::vector<double> v;
    while (std::getline(ss, x, ',')) v.push_back(std::strtod(x.c_str(), nullptr));
    REQUIRE(v.size() == 2 + 2 * 6);
    r.lam.push_back(v[0]);
    r.y.push_back(v[1]);
    for (int k = 0; k < 6; ++k) r.ref.push_back(v[2 + 2 * k] + v[3 + 2 * k]);
    ++r.n;
  }
  return r;
}

template <int K>
double gaussian1_dy_dk_entry(const laplace::distrib::gaussian1_distrib& d, double y, int j, int b) {
  if (j == 0) return d.logpdf_dy_dk<0, K>(y)[b];
  if constexpr (K >= 1) {
    if (j == 1) return d.logpdf_dy_dk<1, K - 1>(y)[b];
  }
  if constexpr (K >= 2) {
    if (j == 2) return d.logpdf_dy_dk<2, K - 2>(y)[b];
  }
  if constexpr (K >= 3) {
    if (j == 3) return d.logpdf_dy_dk<3, K - 3>(y)[b];
  }
  if constexpr (K >= 4) {
    if (j == 4) return d.logpdf_dy_dk<4, K - 4>(y)[b];
  }
  if constexpr (K >= 5) {
    if (j == 5) return d.logpdf_dy_dk<5, K - 5>(y)[b];
  }
  return 0.0;
}

template <int K, class HostView>
void check_response_input_order(const laplace::distrib::gaussian1_distrib& d, double y, const HostView& got) {
  constexpr int P = laplace::distrib::gaussian1_distrib::n_params;
  constexpr int N = P + 1;
  // 0 on the host, where the adaptor and the direct entry are the same arithmetic; on CUDA the kernel contracts
  // into FMA and the reference is computed on the host: worst 1.78e-15 on the CUDA build of d3ca6b2 (2026-12-15),
  // times 1.5
  constexpr double bound_adaptor =
      std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace> ? 0.0 : 2.7e-15;
  int total = 1;
  for (int a = 0; a < K; ++a) total *= N;
  std::vector<double> full(total, 0.0);
  for (int flat = 0; flat < total; ++flat) {
    int tmp = flat;
    int j = 0, b = 0;
    for (int a = K - 1; a >= 0; --a) {
      const int idx = tmp % N;
      tmp /= N;
      if (idx == P) ++j;
      else if (idx == 1) ++b;
    }
    full[flat] = gaussian1_dy_dk_entry<K>(d, y, j, b);
  }
  int t[5] = {0, 0, 0, 0, 0};
  int pos = 0;
  for (;;) {
    int flat = 0;
    for (int a = 0; a < K; ++a) flat = flat * N + t[a];
    CHECK(std::fabs(got(pos) - full[flat]) <= bound_adaptor);
    ++pos;
    int u = K - 1;
    while (u >= 0 && t[u] == N - 1) --u;
    if (u < 0) break;
    ++t[u];
    for (int l = u + 1; l < K; ++l) t[l] = t[u];
  }
  CHECK(pos == laplace::distrib::sym_tensor<N, K>::size);
}

}  // namespace

void box_cox_derivatives_kernel(const bc_view& in, const bc_view& out) {
  Kokkos::parallel_for(
      "test_box_cox_derivatives", in.extent(0), KOKKOS_LAMBDA(const int i) {
        const double lam = in(i, 0), y = in(i, 1);
        double h[6];
        laplace::engine::box_cox_derivatives(lam, y, 5, h);
        for (int k = 0; k < 6; ++k) out(i, k) = h[k];
        laplace::engine::pointwise_node nd;
        nd.kind = laplace::engine::pointwise_node_kind::box_cox_of_data;
        const double x[1] = {lam};
        out(i, 6) = laplace::engine::box_cox_of_data_node_type::value(nd, x, y);
      });
}

void box_cox_log_jacobian_kernel(const bc_view& in, const bc_view& out) {
  Kokkos::parallel_for(
      "test_box_cox_log_jacobian", in.extent(0), KOKKOS_LAMBDA(const int i) {
        const double lam = in(i, 0), y = in(i, 1);
        laplace::engine::pointwise_node nd;
        nd.kind = laplace::engine::pointwise_node_kind::box_cox_log_jacobian;
        const double x[1] = {lam};
        double f[1];
        out(i, 0) = laplace::engine::box_cox_log_jacobian_node_type::value(nd, x, y);
        laplace::engine::box_cox_log_jacobian_node_type::d1(nd, x, y, f);
        out(i, 1) = f[0];
        laplace::engine::box_cox_log_jacobian_node_type::d2(nd, x, y, f);
        out(i, 2) = f[0];
        laplace::engine::box_cox_log_jacobian_node_type::d3(nd, x, y, f);
        out(i, 3) = f[0];
        laplace::engine::box_cox_log_jacobian_node_type::d4(nd, x, y, f);
        out(i, 4) = f[0];
        laplace::engine::box_cox_log_jacobian_node_type::d5(nd, x, y, f);
        out(i, 5) = f[0];
      });
}

void response_input_gaussian1_kernel(double mu, double sigma, double y, const vec_view& out1, const vec_view& out2,
                                     const vec_view& out3, const vec_view& out4, const vec_view& out5) {
  Kokkos::parallel_for(
      "test_response_input_gaussian1", 1, KOKKOS_LAMBDA(const int) {
        const laplace::distrib::gaussian1_distrib d{mu, sigma};
        const auto t1 = laplace::engine::detail_rows::response_input_dk<1>(d, y);
        const auto t2 = laplace::engine::detail_rows::response_input_dk<2>(d, y);
        const auto t3 = laplace::engine::detail_rows::response_input_dk<3>(d, y);
        const auto t4 = laplace::engine::detail_rows::response_input_dk<4>(d, y);
        const auto t5 = laplace::engine::detail_rows::response_input_dk<5>(d, y);
        for (int i = 0; i < t1.size; ++i) out1(i) = t1[i];
        for (int i = 0; i < t2.size; ++i) out2(i) = t2[i];
        for (int i = 0; i < t3.size; ++i) out3(i) = t3[i];
        for (int i = 0; i < t4.size; ++i) out4(i) = t4[i];
        for (int i = 0; i < t5.size; ++i) out5(i) = t5[i];
      });
}

TEST_CASE("box_cox node: derivatives against mpmath") {
  constexpr double bound_node = 6.1e-15;  // measured 4.06e-15, gcc 1 to 16 threads
  const bc_reference r = read_bc_reference();
  bc_view in("bc_in", r.n, 2), out("bc_out", r.n, 7);
  auto hin = Kokkos::create_mirror_view(in);
  for (int i = 0; i < r.n; ++i) {
    hin(i, 0) = r.lam[i];
    hin(i, 1) = r.y[i];
  }
  Kokkos::deep_copy(in, hin);
  box_cox_derivatives_kernel(in, out);
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);

  double worst[2][6] = {};
  double worst_lam[2][6] = {};
  double worst_y[2][6] = {};
  int count[2] = {0, 0};
  for (int i = 0; i < r.n; ++i) {
    const double lam = r.lam[i], y = r.y[i];
    const int br = std::fabs(lam * std::log(y)) < laplace::engine::box_cox_series_threshold ? 0 : 1;
    ++count[br];
    CHECK(h(i, 6) == h(i, 0));
    for (int k = 0; k < 6; ++k) {
      const double ref = r.ref[6 * i + k];
      const double err = std::fabs(h(i, k) - ref) / std::fmax(std::fabs(ref), 1e-300);
      if (err >= worst[br][k]) {
        worst[br][k] = err;
        worst_lam[br][k] = lam;
        worst_y[br][k] = y;
      }
      CHECK(err <= bound_node);
    }
  }
  CHECK(count[0] > 0);
  CHECK(count[1] > 0);
  for (int k = 0; k < 6; ++k) {
    MESSAGE("MEASURE box_cox k=", k, " branch=series worst ", worst[0][k], " at lambda=", worst_lam[0][k],
            " y=", worst_y[0][k]);
    MESSAGE("MEASURE box_cox k=", k, " branch=closed worst ", worst[1][k], " at lambda=", worst_lam[1][k],
            " y=", worst_y[1][k]);
  }
}

TEST_CASE("box_cox node: the log Jacobian node") {
  const double pts[3][2] = {{-0.7, 0.5}, {0.0, 1.7}, {1.3, 30.0}};
  bc_view in("lj_in", 3, 2), out("lj_out", 3, 6);
  auto hin = Kokkos::create_mirror_view(in);
  for (int i = 0; i < 3; ++i) hin(i, 0) = pts[i][0], hin(i, 1) = pts[i][1];
  Kokkos::deep_copy(in, hin);
  box_cox_log_jacobian_kernel(in, out);
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  for (int i = 0; i < 3; ++i) {
    const double lam = pts[i][0], y = pts[i][1], L = std::log(y);
    CHECK(h(i, 0) == (lam - 1.0) * L);
    CHECK(h(i, 1) == L);
    CHECK(h(i, 2) == 0.0);
    CHECK(h(i, 3) == 0.0);
    CHECK(h(i, 4) == 0.0);
    CHECK(h(i, 5) == 0.0);
  }
}

TEST_CASE("box_cox node: declarations") {
  namespace le = laplace::engine;
  le::pointwise_node bc;
  bc.kind = le::pointwise_node_kind::box_cox_of_data;
  const auto dbc = le::declare_node(bc);
  CHECK(dbc.n_inputs == 1);
  CHECK(dbc.max_order == 5);
  CHECK(dbc.locality == le::node_locality::by_row);
  CHECK(dbc.reads_data_column);
  CHECK(dbc.data_column_positive);
  CHECK_FALSE(dbc.has_inverse);
  CHECK_FALSE(dbc.has_start_from_data);
  CHECK(dbc.n_group_kinks == 0);
  CHECK(bc.n_inputs() == 1);
  CHECK(le::declare_node_input(bc, 0).linearity == le::node_linearity::nonlinear);

  le::pointwise_node lj;
  lj.kind = le::pointwise_node_kind::box_cox_log_jacobian;
  const auto dlj = le::declare_node(lj);
  CHECK(dlj.n_inputs == 1);
  CHECK(dlj.max_order == 5);
  CHECK(dlj.locality == le::node_locality::by_row);
  CHECK(dlj.reads_data_column);
  CHECK(dlj.data_column_positive);
  CHECK_FALSE(dlj.has_inverse);
  CHECK_FALSE(dlj.has_start_from_data);
  CHECK(dlj.n_group_kinks == 0);
  CHECK(lj.n_inputs() == 1);
  CHECK(le::declare_node_input(lj, 0).linearity == le::node_linearity::linear);

  le::pointwise_node old_link;
  old_link.kind = le::pointwise_node_kind::link;
  CHECK_FALSE(le::declare_node(old_link).data_column_positive);
  le::pointwise_node old_curve;
  old_curve.kind = le::pointwise_node_kind::logistic_curve;
  CHECK_FALSE(le::declare_node(old_curve).data_column_positive);
  le::pointwise_node old_smooth;
  old_smooth.kind = le::pointwise_node_kind::smooth_of_value;
  CHECK_FALSE(le::declare_node(old_smooth).data_column_positive);
}

TEST_CASE("response_input_dk: against the distrib's own derivatives") {
  constexpr int N = laplace::distrib::gaussian1_distrib::n_params + 1;
  const double mu = 0.3, sigma = 1.4, y = 0.9;
  vec_view out1("r1", laplace::distrib::sym_tensor<N, 1>::size);
  vec_view out2("r2", laplace::distrib::sym_tensor<N, 2>::size);
  vec_view out3("r3", laplace::distrib::sym_tensor<N, 3>::size);
  vec_view out4("r4", laplace::distrib::sym_tensor<N, 4>::size);
  vec_view out5("r5", laplace::distrib::sym_tensor<N, 5>::size);
  response_input_gaussian1_kernel(mu, sigma, y, out1, out2, out3, out4, out5);
  const auto h1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out1);
  const auto h2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out2);
  const auto h3 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out3);
  const auto h4 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out4);
  const auto h5 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out5);
  const laplace::distrib::gaussian1_distrib d{mu, sigma};
  check_response_input_order<1>(d, y, h1);
  check_response_input_order<2>(d, y, h2);
  check_response_input_order<3>(d, y, h3);
  check_response_input_order<4>(d, y, h4);
  check_response_input_order<5>(d, y, h5);
}
