// Tests of the Yeo-Johnson pointwise nodes (yeo_johnson_of_data_node_type,
// yeo_johnson_log_jacobian_node_type):
//   - yeo_johnson_derivatives() and yeo_johnson_of_data_node_type against mpmath references
//     (tools/reference/engine_yeo_johnson.py) inside a Kokkos kernel;
//   - each derivative order against fourth-order central differences of the order below;
//   - the value and log-Jacobian against scalar_bijector::yeo_johnson;
//   - node and input declarations of both node kinds.
#include <doctest/doctest.h>

#include <laplace/bijector/scalar.hpp>
#include <laplace/engine/pointwise_node.hpp>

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

using yj_view = Kokkos::View<double**, Kokkos::LayoutRight>;

struct yj_reference {
  std::vector<double> lam;
  std::vector<double> y;
  std::vector<double> ref;  // 6 values per point (hi + lo)
  int n = 0;
};

yj_reference read_yj_reference() {
  yj_reference r;
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_yeo_johnson_node.csv");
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

}  // namespace

void yeo_johnson_derivatives_kernel(const yj_view& in, const yj_view& out) {
  Kokkos::parallel_for(
      "test_yeo_johnson_derivatives", in.extent(0), KOKKOS_LAMBDA(const int i) {
        const double lam = in(i, 0), y = in(i, 1);
        double h[6];
        laplace::engine::yeo_johnson_derivatives(lam, y, 5, h);
        for (int k = 0; k < 6; ++k) out(i, k) = h[k];
        laplace::engine::pointwise_node nd;
        nd.kind = laplace::engine::pointwise_node_kind::yeo_johnson_of_data;
        const double x[1] = {lam};
        double f[1];
        out(i, 6) = laplace::engine::yeo_johnson_of_data_node_type::value(nd, x, y);
        laplace::engine::yeo_johnson_of_data_node_type::d1(nd, x, y, f);
        out(i, 7) = f[0];
        laplace::engine::yeo_johnson_of_data_node_type::d2(nd, x, y, f);
        out(i, 8) = f[0];
        laplace::engine::yeo_johnson_of_data_node_type::d3(nd, x, y, f);
        out(i, 9) = f[0];
        laplace::engine::yeo_johnson_of_data_node_type::d4(nd, x, y, f);
        out(i, 10) = f[0];
        laplace::engine::yeo_johnson_of_data_node_type::d5(nd, x, y, f);
        out(i, 11) = f[0];
      });
}

void yeo_johnson_log_jacobian_kernel(const yj_view& in, const yj_view& out) {
  Kokkos::parallel_for(
      "test_yeo_johnson_log_jacobian", in.extent(0), KOKKOS_LAMBDA(const int i) {
        const double lam = in(i, 0), y = in(i, 1);
        laplace::engine::pointwise_node nd;
        nd.kind = laplace::engine::pointwise_node_kind::yeo_johnson_log_jacobian;
        const double x[1] = {lam};
        double f[1];
        out(i, 0) = laplace::engine::yeo_johnson_log_jacobian_node_type::value(nd, x, y);
        laplace::engine::yeo_johnson_log_jacobian_node_type::d1(nd, x, y, f);
        out(i, 1) = f[0];
        laplace::engine::yeo_johnson_log_jacobian_node_type::d2(nd, x, y, f);
        out(i, 2) = f[0];
        laplace::engine::yeo_johnson_log_jacobian_node_type::d3(nd, x, y, f);
        out(i, 3) = f[0];
        laplace::engine::yeo_johnson_log_jacobian_node_type::d4(nd, x, y, f);
        out(i, 4) = f[0];
        laplace::engine::yeo_johnson_log_jacobian_node_type::d5(nd, x, y, f);
        out(i, 5) = f[0];
      });
}

TEST_CASE("yeo_johnson node: derivatives against mpmath") {
  constexpr double bound_node = 6.7e-15;  // measured 4.42e-15, gcc 1 and 4 threads
  const yj_reference r = read_yj_reference();
  yj_view in("yj_in", r.n, 2), out("yj_out", r.n, 12);
  auto hin = Kokkos::create_mirror_view(in);
  for (int i = 0; i < r.n; ++i) {
    hin(i, 0) = r.lam[i];
    hin(i, 1) = r.y[i];
  }
  Kokkos::deep_copy(in, hin);
  yeo_johnson_derivatives_kernel(in, out);
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);

  double worst[6] = {};
  double worst_lam[6] = {};
  double worst_y[6] = {};
  for (int i = 0; i < r.n; ++i) {
    const double lam = r.lam[i], y = r.y[i];
    for (int k = 0; k < 6; ++k) {
      CHECK(std::abs(h(i, 6 + k) - h(i, k)) <= bound_node * std::abs(h(i, k)));  // equal on the host; a card contracts the two routes apart
      const double ref = r.ref[6 * i + k];
      if (ref == 0.0) {
        CHECK(h(i, k) == 0.0);
        continue;
      }
      const double err = std::fabs(h(i, k) - ref) / std::fabs(ref);
      if (err >= worst[k]) {
        worst[k] = err;
        worst_lam[k] = lam;
        worst_y[k] = y;
      }
      CHECK(err <= bound_node);
    }
  }
  for (int k = 0; k < 6; ++k) {
    MESSAGE("MEASURE yeo_johnson k=", k, " worst ", worst[k], " at lambda=", worst_lam[k], " y=", worst_y[k]);
  }
}

TEST_CASE("yeo_johnson node: each order against differences of the one below") {
  constexpr double bound_difference = 1.1e-12;  // measured 7.28e-13
  constexpr double step = 1e-3;
  const double lambdas[4] = {0.0, 0.5, 2.0, 2.4};
  const double ys[4] = {-3.0, -0.4, 0.4, 3.0};
  const double offsets[5] = {0.0, -2.0 * step, -step, step, 2.0 * step};
  constexpr int n_pts = 4 * 4;
  constexpr int n_eval = n_pts * 5;

  yj_view in("yj_fd_in", n_eval, 2), out("yj_fd_out", n_eval, 12);
  auto hin = Kokkos::create_mirror_view(in);
  int idx = 0;
  for (int li = 0; li < 4; ++li) {
    for (int yi = 0; yi < 4; ++yi) {
      for (int oi = 0; oi < 5; ++oi) {
        hin(idx, 0) = lambdas[li] + offsets[oi];
        hin(idx, 1) = ys[yi];
        ++idx;
      }
    }
  }
  Kokkos::deep_copy(in, hin);
  yeo_johnson_derivatives_kernel(in, out);
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);

  double worst = 0.0;
  for (int p = 0; p < n_pts; ++p) {
    const int base = 5 * p;
    for (int k = 1; k <= 5; ++k) {
      const double val = h(base, k);
      const double fd =
          (-h(base + 4, k - 1) + 8.0 * h(base + 3, k - 1) - 8.0 * h(base + 2, k - 1) + h(base + 1, k - 1)) /
          (12.0 * step);
      const double err = std::fabs(val - fd) / std::fmax(std::fabs(val), 1.0);
      worst = std::fmax(worst, err);
      CHECK(err <= bound_difference);
    }
  }
  MESSAGE("MEASURE yeo_johnson differences ", worst);
}

TEST_CASE("yeo_johnson node: the map and the log-Jacobian of the bijector") {
  constexpr double bound_bijector = 1e-15;  // measured 6.44e-16
  const double lambdas[4] = {0.0, 0.5, 2.0, 2.4};
  const double ys[5] = {-3.0, -0.4, 0.0, 0.4, 3.0};
  constexpr int n_pts = 4 * 5;

  yj_view in("yj_bij_in", n_pts, 2), out_val("yj_bij_val", n_pts, 12), out_lj("yj_bij_lj", n_pts, 6);
  auto hin = Kokkos::create_mirror_view(in);
  int idx = 0;
  for (int li = 0; li < 4; ++li) {
    for (int yi = 0; yi < 5; ++yi) {
      hin(idx, 0) = lambdas[li];
      hin(idx, 1) = ys[yi];
      ++idx;
    }
  }
  Kokkos::deep_copy(in, hin);
  yeo_johnson_derivatives_kernel(in, out_val);
  yeo_johnson_log_jacobian_kernel(in, out_lj);
  auto hv = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out_val);
  auto hlj = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out_lj);

  double worst = 0.0;
  const auto check_close = [&](double got, double ref) {
    const double err = ref == 0.0 ? std::fabs(got) : std::fabs(got - ref) / std::fabs(ref);
    worst = std::fmax(worst, err);
    CHECK(err <= bound_bijector);
  };
  for (int i = 0; i < n_pts; ++i) {
    const double lam = hin(i, 0), y = hin(i, 1);
    const auto bij = laplace::bijector::scalar_bijector::yeo_johnson(lam);
    check_close(hv(i, 6), bij.forward(y));
    check_close(hlj(i, 0), bij.forward_log_jacobian(y));
    check_close(hlj(i, 1), y >= 0.0 ? std::log1p(y) : -std::log1p(-y));
    CHECK(hlj(i, 2) == 0.0);
    CHECK(hlj(i, 3) == 0.0);
    CHECK(hlj(i, 4) == 0.0);
    CHECK(hlj(i, 5) == 0.0);
  }
  MESSAGE("MEASURE yeo_johnson bijector ", worst);
}

TEST_CASE("yeo_johnson node: declarations") {
  namespace le = laplace::engine;
  le::pointwise_node yj;
  yj.kind = le::pointwise_node_kind::yeo_johnson_of_data;
  const auto dyj = le::declare_node(yj);
  CHECK(dyj.n_inputs == 1);
  CHECK(dyj.max_order == 5);
  CHECK(dyj.locality == le::node_locality::by_row);
  CHECK(dyj.reads_data_column);
  CHECK_FALSE(dyj.data_column_positive);
  CHECK_FALSE(dyj.has_inverse);
  CHECK(dyj.n_group_kinks == 0);
  CHECK(yj.n_inputs() == 1);
  CHECK(le::declare_node_input(yj, 0).linearity == le::node_linearity::nonlinear);
  CHECK(le::is_response_transform(yj.kind));

  le::pointwise_node lj;
  lj.kind = le::pointwise_node_kind::yeo_johnson_log_jacobian;
  const auto dlj = le::declare_node(lj);
  CHECK(dlj.n_inputs == 1);
  CHECK(dlj.max_order == 5);
  CHECK(dlj.locality == le::node_locality::by_row);
  CHECK(dlj.reads_data_column);
  CHECK_FALSE(dlj.data_column_positive);
  CHECK_FALSE(dlj.has_inverse);
  CHECK(dlj.n_group_kinks == 0);
  CHECK(lj.n_inputs() == 1);
  CHECK(le::declare_node_input(lj, 0).linearity == le::node_linearity::linear);
  CHECK(le::is_response_transform(lj.kind));
}
