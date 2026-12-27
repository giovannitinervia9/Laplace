// The outer pass of order 4 with coordinates left out: the entries that stay are those of the whole pass.
// Host code: the kernels are launched by the library's functions.
#include <doctest/doctest.h>

#include <laplace/engine/outer_rows.hpp>

#include "engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

namespace le = laplace::engine;
using namespace engine_test;

le::row_model make_wide(int L, int n) {
  rng r(777u + static_cast<std::uint64_t>(L));
  const int pm = L - 3, G = std::max(1, n / 20);
  le::row_model_spec s;
  s.n_predictors = 2;
  s.distrib = GAUSS;
  s.n_global = pm + 2;
  s.n_groups = G, s.group_width = 1;
  s.group.resize(n), s.y.resize(n);
  std::vector<double> one(n, 1.0), w(n);
  std::vector<std::vector<double>> z(pm - 1, std::vector<double>(n));
  for (int i = 0; i < n; ++i) {
    for (auto& zk : z) zk[i] = r.unif() - 0.5;
    w[i] = r.unif() - 0.5;
    s.group[i] = static_cast<int>(r.next() % G);
    s.y[i] = 1.0 + 0.5 * z[0][i] + std::exp(0.2 * w[i]) * r.norm();
  }
  s.design = {le::design_column(0, one, 0)};
  for (int k = 0; k < pm - 1; ++k) s.design.push_back(le::design_column(0, z[k], 1 + k));
  s.design.push_back(le::design_column(1, one, pm));
  s.design.push_back(le::design_column(1, w, pm + 1));
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.nodes = {link_node(1)};
  s.param_value = {0, 2};
  return le::build_row_model(s, 2);
}

le::row_model_spec pad_predictors(le::row_model_spec s, int k) {
  const int R = s.n_predictors;
  s.n_predictors = R + k;
  for (auto& nd : s.nodes) {
    const int ni = nd.n_inputs();
    for (int p = 0; p < ni; ++p)
      if (nd.input[p] >= R) nd.input[p] += k;
  }
  for (auto& v : s.param_value)
    if (v >= R) v += k;
  if (!s.offset.empty()) {
    for (int j = 0; j < k; ++j) s.offset.emplace_back();
  }
  return s;
}

struct forced_scratch_route {
  bool prev;
  forced_scratch_route() : prev(le::detail_scratch::force_scratch_route) {
    le::detail_scratch::force_scratch_route = true;
  }
  ~forced_scratch_route() { le::detail_scratch::force_scratch_route = prev; }
  forced_scratch_route(const forced_scratch_route&) = delete;
  forced_scratch_route& operator=(const forced_scratch_route&) = delete;
};

std::vector<double> run_pass(const le::row_model& m, int A, const std::vector<int>& left_out,
                             le::marginal_determinant_information info) {
  const int N = m.n_coordinates(), I = m.view.information_size;
  Kokkos::View<double*, le::row_model_view::mem> x("x", N), Hi("Hi", I);
  Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> V("V", N, std::max(A, 1));
  auto hx = Kokkos::create_mirror_view(x);
  for (int j = 0; j < N; ++j) hx(j) = 0.1 * std::sin(1.0 + j);
  Kokkos::deep_copy(x, hx);
  auto hh = Kokkos::create_mirror_view(Hi);
  for (int q = 0; q < I; ++q)
    hh(q) = m.information_row[q] == m.information_column[q] ? 1e-2 : 1e-4 * std::cos(0.37 * q);
  Kokkos::deep_copy(Hi, hh);
  auto hv = Kokkos::create_mirror_view(V);
  for (int a = 0; a < A; ++a)
    for (int j = 0; j < N; ++j) hv(j, a) = std::sin(0.11 * (j + 1) * (a + 1)) / (1.0 + 0.01 * j);
  Kokkos::deep_copy(V, hv);
  Kokkos::View<const int*, le::row_model_view::mem> lo;
  if (!left_out.empty()) {
    Kokkos::View<int*, le::row_model_view::mem> ld("left_out", left_out.size());
    auto hl = Kokkos::create_mirror_view(ld);
    for (std::size_t j = 0; j < left_out.size(); ++j) hl(j) = left_out[j];
    Kokkos::deep_copy(ld, hl);
    lo = ld;
  }
  std::vector<double> out;
  le::assemble_outer_row_model<engine_distribs>(m, 4, x, Hi, V, A, out, info, 0, {}, lo);
  return out;
}

void compare(const std::string& what, const le::row_model& m, int A, const std::vector<int>& out_list, bool skipped) {
  const int N = m.n_coordinates(), I = m.view.information_size;
  const le::outer_pass_layout lo{N, A, I};
  const bool exact = std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace> &&
                     Kokkos::DefaultHostExecutionSpace().concurrency() == 1;
  std::vector<int> mask(N, 0);
  for (int c : out_list) mask[c] = 1;
  const le::marginal_determinant_information infos[2] = {le::marginal_determinant_information::observed,
                                                         le::marginal_determinant_information::expected};
  for (const auto info : infos) {
    const std::string label =
        what + (info == le::marginal_determinant_information::observed ? " (observed)" : " (expected)");
    INFO(label);
    const std::vector<double> whole = run_pass(m, A, {}, info);
    CHECK(m.view.outer_left_out.extent(0) == 0);
    const std::vector<double> part = run_pass(m, A, mask, info);
    CHECK(m.view.outer_left_out.extent(0) == 0);
    REQUIRE(part.size() == whole.size());

    auto check_same = [&](double got, double want, double scale, int& bad) {
      if (exact ? !(got == want) : !(std::abs(got - want) <= 1e-13 * scale)) ++bad;
    };

    // tau
    double tau_scale = 0.0;
    for (int j = 0; j < N; ++j) tau_scale = std::max(tau_scale, std::abs(whole[lo.tau() + j]));
    int bad_tau = 0;
    for (int j = 0; j < N; ++j) check_same(part[lo.tau() + j], whole[lo.tau() + j], tau_scale, bad_tau);
    CHECK(bad_tau == 0);

    // fourth_pair
    double q_scale = 0.0;
    for (int ab = 0; ab < lo.n_pairs(); ++ab) q_scale = std::max(q_scale, std::abs(whole[lo.fourth_pair(ab)]));
    int bad_q = 0;
    for (int ab = 0; ab < lo.n_pairs(); ++ab)
      check_same(part[lo.fourth_pair(ab)], whole[lo.fourth_pair(ab)], q_scale, bad_q);
    CHECK(bad_q == 0);

    // third_direction
    double td_scale = 0.0;
    for (int a = 0; a < A; ++a)
      for (int q = 0; q < I; ++q) td_scale = std::max(td_scale, std::abs(whole[lo.third_direction(a) + q]));
    int bad_td = 0, bad_td_zero = 0, nonzero_left = 0;
    for (int a = 0; a < A; ++a)
      for (int q = 0; q < I; ++q) {
        const int idx = lo.third_direction(a) + q;
        const bool left = mask[m.information_row[q]] != 0 || mask[m.information_column[q]] != 0;
        if (skipped && left) {
          if (part[idx] != 0.0) ++bad_td_zero;
          if (whole[idx] != 0.0) ++nonzero_left;
        } else {
          check_same(part[idx], whole[idx], td_scale, bad_td);
        }
      }
    CHECK(bad_td == 0);
    CHECK(bad_td_zero == 0);

    // third_pair
    double tp_scale = 0.0;
    for (int ab = 0; ab < lo.n_pairs(); ++ab)
      for (int j = 0; j < N; ++j) tp_scale = std::max(tp_scale, std::abs(whole[lo.third_pair(ab) + j]));
    int bad_tp = 0, bad_tp_zero = 0;
    for (int ab = 0; ab < lo.n_pairs(); ++ab)
      for (int j = 0; j < N; ++j) {
        const int idx = lo.third_pair(ab) + j;
        const bool left = mask[j] != 0;
        if (skipped && left) {
          if (part[idx] != 0.0) ++bad_tp_zero;
          if (whole[idx] != 0.0) ++nonzero_left;
        } else {
          check_same(part[idx], whole[idx], tp_scale, bad_tp);
        }
      }
    CHECK(bad_tp == 0);
    CHECK(bad_tp_zero == 0);
    if (skipped && info == le::marginal_determinant_information::observed) CHECK(nonzero_left > 0);
  }
}

}  // namespace

TEST_CASE("outer pass: coordinates left out of a wide model") {
  const le::row_model m = make_wide(40, 400);
  std::vector<int> out_list;
  for (int c = 1; c <= 30; ++c) out_list.push_back(c);
  out_list.push_back(m.view.n_global - 1);
  compare("wide partial", m, 6, out_list, true);

  std::vector<int> all(m.n_coordinates());
  for (int c = 0; c < m.n_coordinates(); ++c) all[c] = c;
  compare("wide all", m, 6, all, true);
}

TEST_CASE("outer pass: coordinates left out on the two forms of the node layer") {
  const le::row_model_spec s = gauss_spec(300, 8, 31);
  const le::row_model m = le::build_row_model(s, 2);
  compare("gauss stack", m, 3, {1, 3}, false);
  {
    const forced_scratch_route forced;
    compare("gauss scratch", m, 3, {1, 3}, true);
  }
  const le::row_model m_rt = le::build_row_model(pad_predictors(s, 3), 2);
  compare("gauss runtime", m_rt, 3, {1, 3}, true);
}

TEST_CASE("outer pass: the coordinates left out have the length of the model") {
  const le::row_model m = le::build_row_model(gauss_spec(300, 8, 31), 2);
  const std::vector<int> bad(m.n_coordinates() - 1, 0);
  CHECK_THROWS_AS(run_pass(m, 3, bad, le::marginal_determinant_information::observed), std::invalid_argument);
  CHECK(m.view.outer_left_out.extent(0) == 0);
}
