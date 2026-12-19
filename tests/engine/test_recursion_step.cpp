// The step type of gas in recursion_step.hpp, its value and its partial derivatives of orders 1 to 5,
// against mpmath references from the definition (tools/reference/engine_recursion_step.py), inside a
// Kokkos kernel, together with its host capability and input declarations.
#include <doctest/doctest.h>

#include <laplace/engine/recursion_step.hpp>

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

using step_view = Kokkos::View<double**, Kokkos::LayoutRight>;
constexpr int n_step_values = 126;  // order 0, then 4, 10, 20, 35, and 56 derivatives

struct step_reference {
  std::vector<double> in;  // z, u, kappa, xi per point
  std::vector<double> hi;  // 126 hi values per point
  int n = 0;
};

step_reference read_step_reference() {
  step_reference r;
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursion_step.csv");
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);
  while (std::getline(f, line)) {
    std::stringstream ss(line);
    std::string x;
    std::vector<double> v;
    while (std::getline(ss, x, ',')) v.push_back(std::strtod(x.c_str(), nullptr));
    REQUIRE(v.size() == 4 + 2 * n_step_values);
    for (int k = 0; k < 4; ++k) r.in.push_back(v[k]);
    for (int k = 0; k < n_step_values; ++k) r.hi.push_back(v[4 + 2 * k]);
    ++r.n;
  }
  return r;
}

}  // namespace

// The value and the derivatives of orders 1 to 5 at each point, in the order of the reference file.
void recursion_step_outputs(const step_view& in, const step_view& out) {
  Kokkos::parallel_for(
      "test_recursion_step", in.extent(0), KOKKOS_LAMBDA(const int i) {
        const double w[4] = {in(i, 0), in(i, 1), in(i, 2), in(i, 3)};
        double f1[4], f2[10], f3[20], f4[35], f5[56];
        laplace::engine::gas_step_type::d1(w, f1);
        laplace::engine::gas_step_type::d2(w, f2);
        laplace::engine::gas_step_type::d3(w, f3);
        laplace::engine::gas_step_type::d4(w, f4);
        laplace::engine::gas_step_type::d5(w, f5);
        out(i, 0) = laplace::engine::gas_step_type::value(w);
        for (int k = 0; k < 4; ++k) out(i, 1 + k) = f1[k];
        for (int k = 0; k < 10; ++k) out(i, 5 + k) = f2[k];
        for (int k = 0; k < 20; ++k) out(i, 15 + k) = f3[k];
        for (int k = 0; k < 35; ++k) out(i, 35 + k) = f4[k];
        for (int k = 0; k < 56; ++k) out(i, 70 + k) = f5[k];
      });
}

TEST_CASE("engine: gas_step_type value and derivatives of orders 1 to 5 against mpmath") {
  const step_reference r = read_step_reference();
  step_view in("in", r.n, 4), out("out", r.n, n_step_values);
  auto hin = Kokkos::create_mirror_view(in);
  for (int i = 0; i < r.n; ++i)
    for (int k = 0; k < 4; ++k) hin(i, k) = r.in[4 * i + k];
  Kokkos::deep_copy(in, hin);
  recursion_step_outputs(in, out);
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  for (int i = 0; i < r.n; ++i) {
    const double z = r.in[4 * i + 0], u = r.in[4 * i + 1], kappa = r.in[4 * i + 2], xi = r.in[4 * i + 3];
    const double out0 = h(i, 0), hi0 = r.hi[n_step_values * i];
    const double bound = 4.0 * 0x1p-52 * (std::fabs(kappa * u) + std::fabs(xi * z));
    CHECK(std::isfinite(out0));
    CHECK(std::fabs(out0 - hi0) <= bound);
    for (int k = 1; k < n_step_values; ++k) CHECK(h(i, k) == r.hi[n_step_values * i + k]);
  }
}

TEST_CASE("engine: gas_step_type declarations") {
  using namespace laplace::engine;
  const node_declaration d = declare_step(recursion_step_kind::gas);
  CHECK(d.n_inputs == 4);
  CHECK(d.max_order == 5);
  CHECK(d.locality == node_locality::recursive);
  CHECK(declare_step_input(recursion_step_kind::gas, 0).linearity == node_linearity::linear);
  CHECK(declare_step_input(recursion_step_kind::gas, 1).linearity == node_linearity::linear);
  CHECK(declare_step_input(recursion_step_kind::gas, 2).linearity == node_linearity::nonlinear);
  CHECK(declare_step_input(recursion_step_kind::gas, 3).linearity == node_linearity::nonlinear);
  CHECK(gas_step_type::max_nonzero_order == 2);
  CHECK(gas_step_type::n_states == 1);
  CHECK(gas_step_type::lag == 1);
}

TEST_CASE("engine: gas_joint step type against gas_pq") {
  using namespace laplace::engine;
  const node_declaration d = declare_step(recursion_step_kind::gas_joint);
  CHECK(d.n_inputs == 28);
  CHECK(d.max_order == 5);
  CHECK(d.locality == node_locality::recursive);
  CHECK(declare_step_input(recursion_step_kind::gas_joint, 0).linearity == node_linearity::linear);

  unsigned long long state = 0x123456789abcdef0ULL;
  auto next_unit = [&]() {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    const double u = static_cast<double>(state >> 11) * 0x1p-53;
    return 2.0 * u - 1.0;
  };

  for (int p = 1; p <= 4; ++p) {
    for (int q = 1; q <= 4; ++q) {
      const int S = gas_pq_step_type::n_states(p, q);
      const int n_in = gas_pq_step_type::n_step_inputs(p, q);
      joint_step_layout g;
      g.n_levels = 1;
      g.n_scores = 1;
      g.n_states = S;
      g.n_terms = p + q;
      g.level_offset[0] = 0;
      g.level_states[0] = S;
      for (int i = 0; i < p; ++i) {
        g.term_target[i] = 0;
        g.term_source_kind[i] = 1;
        g.term_source[i] = 0;
        g.term_lag[i] = i + 1;
      }
      for (int j = 0; j < q; ++j) {
        const int e = p + j;
        g.term_target[e] = 0;
        g.term_source_kind[e] = 0;
        g.term_source[e] = 0;
        g.term_lag[e] = j + 1;
      }

      CHECK(gas_joint_step_type::n_states(g) == S);
      CHECK(gas_joint_step_type::n_step_inputs(g) == n_in);

      std::vector<double> w(static_cast<std::size_t>(n_in));
      for (int j = 0; j < n_in; ++j) w[static_cast<std::size_t>(j)] = next_unit();

      double phi_pq[gas_pq_step_type::max_states] = {};
      double phi_j[gas_joint_step_type::max_states] = {};
      gas_pq_step_type::value(p, q, w.data(), phi_pq);
      gas_joint_step_type::value(g, w.data(), phi_j);
      for (int s = 0; s < S; ++s) CHECK(phi_j[s] == phi_pq[s]);

      std::vector<double> f1_pq(static_cast<std::size_t>(S * n_in), 0.0);
      std::vector<double> f1_j(static_cast<std::size_t>(S * n_in), 0.0);
      gas_pq_step_type::d1(p, q, w.data(), f1_pq.data());
      gas_joint_step_type::d1(g, w.data(), f1_j.data());
      for (int idx = 0; idx < S * n_in; ++idx)
        CHECK(f1_j[static_cast<std::size_t>(idx)] == f1_pq[static_cast<std::size_t>(idx)]);

      int dk_pq[gas_pq_step_type::max_d2_entries], dj_pq[gas_pq_step_type::max_d2_entries];
      int dl_pq[gas_pq_step_type::max_d2_entries];
      double dv_pq[gas_pq_step_type::max_d2_entries];
      int dk_j[gas_joint_step_type::max_d2_entries], dj_j[gas_joint_step_type::max_d2_entries];
      int dl_j[gas_joint_step_type::max_d2_entries];
      double dv_j[gas_joint_step_type::max_d2_entries];
      const int nd2_pq = gas_pq_step_type::d2_sparse(p, q, dk_pq, dj_pq, dl_pq, dv_pq);
      const int nd2_j = gas_joint_step_type::d2_sparse(g, dk_j, dj_j, dl_j, dv_j);
      REQUIRE(nd2_j == nd2_pq);
      for (int m = 0; m < nd2_pq; ++m) {
        CHECK(dk_j[m] == dk_pq[m]);
        CHECK(dj_j[m] == dj_pq[m]);
        CHECK(dl_j[m] == dl_pq[m]);
        CHECK(dv_j[m] == dv_pq[m]);
      }
    }
  }
}

TEST_CASE("engine: gas_joint step type, hand values") {
  using namespace laplace::engine;
  joint_step_layout g;
  g.n_levels = 2;
  g.n_scores = 3;
  g.n_states = 4;
  g.n_terms = 6;
  g.level_offset[0] = 0;
  g.level_offset[1] = 2;
  g.level_states[0] = 2;
  g.level_states[1] = 2;

  const int targets[6] = {0, 0, 1, 1, 0, 1};
  const int kinds[6] = {1, 0, 1, 0, 1, 0};
  const int sources[6] = {0, 0, 1, 1, 2, 0};
  const int lags[6] = {1, 1, 1, 2, 2, 1};
  for (int e = 0; e < 6; ++e) {
    g.term_target[e] = targets[e];
    g.term_source_kind[e] = kinds[e];
    g.term_source[e] = sources[e];
    g.term_lag[e] = lags[e];
  }

  const int S = gas_joint_step_type::n_states(g);
  const int n_in = gas_joint_step_type::n_step_inputs(g);
  REQUIRE(S == 4);
  REQUIRE(n_in == 13);

  const std::vector<double> w = {0.1, -0.2, 0.3, 0.4, 0.5, -0.6, 0.7, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16};
  double phi[gas_joint_step_type::max_states] = {};
  gas_joint_step_type::value(g, w.data(), phi);

  const double expected[4] = {
      (0.12 * 0.1 + (-0.2)) + 0.11 * 0.5,
      (0.0 + 0.0) + 0.15 * 0.7,
      (0.16 * 0.1 + 0.4) + 0.13 * (-0.6),
      (0.14 * 0.3 + 0.0) + 0.0,
  };
  for (int s = 0; s < S; ++s) CHECK(std::fabs(phi[s] - expected[s]) <= 1e-15);

  constexpr double h = 1e-6;
  constexpr double fd_bound = 1e-9;

  std::vector<double> f1(static_cast<std::size_t>(S * n_in), 0.0);
  gas_joint_step_type::d1(g, w.data(), f1.data());
  for (int j = 0; j < n_in; ++j) {
    std::vector<double> wp = w, wm = w;
    wp[static_cast<std::size_t>(j)] += h;
    wm[static_cast<std::size_t>(j)] -= h;
    double pp[gas_joint_step_type::max_states] = {};
    double pm[gas_joint_step_type::max_states] = {};
    gas_joint_step_type::value(g, wp.data(), pp);
    gas_joint_step_type::value(g, wm.data(), pm);
    for (int s = 0; s < S; ++s) {
      const double fd = (pp[s] - pm[s]) / (2.0 * h);
      CHECK(std::fabs(f1[static_cast<std::size_t>(s * n_in + j)] - fd) <= fd_bound);
    }
  }

  int dk[gas_joint_step_type::max_d2_entries];
  int dj[gas_joint_step_type::max_d2_entries];
  int dl[gas_joint_step_type::max_d2_entries];
  double dv[gas_joint_step_type::max_d2_entries];
  const int nd2 = gas_joint_step_type::d2_sparse(g, dk, dj, dl, dv);
  REQUIRE(nd2 == 6);

  std::vector<double> H2(static_cast<std::size_t>(S * n_in * n_in), 0.0);
  for (int m = 0; m < nd2; ++m) {
    REQUIRE(dj[m] < dl[m]);
    H2[static_cast<std::size_t>((dk[m] * n_in + dj[m]) * n_in + dl[m])] += dv[m];
    H2[static_cast<std::size_t>((dk[m] * n_in + dl[m]) * n_in + dj[m])] += dv[m];
  }

  for (int l = 0; l < n_in; ++l) {
    std::vector<double> wp = w, wm = w;
    wp[static_cast<std::size_t>(l)] += h;
    wm[static_cast<std::size_t>(l)] -= h;
    std::vector<double> fp(static_cast<std::size_t>(S * n_in), 0.0);
    std::vector<double> fm(static_cast<std::size_t>(S * n_in), 0.0);
    gas_joint_step_type::d1(g, wp.data(), fp.data());
    gas_joint_step_type::d1(g, wm.data(), fm.data());
    for (int s = 0; s < S; ++s) {
      for (int j = 0; j < n_in; ++j) {
        const double fd =
            (fp[static_cast<std::size_t>(s * n_in + j)] - fm[static_cast<std::size_t>(s * n_in + j)]) / (2.0 * h);
        const double got = H2[static_cast<std::size_t>((s * n_in + j) * n_in + l)];
        CHECK(std::fabs(got - fd) <= fd_bound);
      }
    }
  }
}
