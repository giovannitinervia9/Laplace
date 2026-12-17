// Tests for the order-3 outer pass tau = grad_x tr(W H(x)) of recursive row models:
// mpmath reference (t, gamma, poisson), central finite differences of tr(W H(x)),
// equivalence to the non-recursive pass when the filter is switched off, and refusals.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/engine/outer_rows.hpp>

#include "recursion_models.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace ld = laplace::distrib;
using namespace engine_test;

using plain_score_distribs = le::distrib_list<held_student, ld::gamma1_distrib, ld::poisson_distrib>;

int score_n_params(const std::string& model) { return model == "poisson" ? 1 : 2; }

std::vector<double> perturbed_point(const std::vector<double>& truth) {
  rng r(5);
  std::vector<double> x = truth;
  for (double& v : x) v += 0.05 * r.norm();
  return x;
}

void make_w_vectors(int N, std::vector<double>& w1, std::vector<double>& w2) {
  w1.resize(static_cast<std::size_t>(N));
  w2.resize(static_cast<std::size_t>(N));
  for (int c = 0; c < N; ++c) {
    w1[static_cast<std::size_t>(c)] = static_cast<double>(c + 1) / static_cast<double>(N) * 0.3;
    w2[static_cast<std::size_t>(c)] = (c % 2 == 0 ? 1.0 : -1.0) * 0.2;
  }
}

std::vector<double> dense_outer_w(const std::vector<double>& w1, const std::vector<double>& w2) {
  const int N = static_cast<int>(w1.size());
  std::vector<double> W(static_cast<std::size_t>(N) * N, 0.0);
  for (int r = 0; r < N; ++r)
    for (int c = 0; c < N; ++c)
      W[static_cast<std::size_t>(r) * N + c] =
          w1[static_cast<std::size_t>(r)] * w1[static_cast<std::size_t>(c)] +
          w2[static_cast<std::size_t>(r)] * w2[static_cast<std::size_t>(c)];
  return W;
}

Kokkos::View<double*, le::row_model_view::mem> pack_information(const le::row_model& m,
                                                                const std::vector<double>& W_dense) {
  const int N = m.n_coordinates();
  const std::size_t n_pos = m.information_row.size();
  Kokkos::View<double*, le::row_model_view::mem> Wd("W", n_pos);
  auto h = Kokkos::create_mirror_view(Wd);
  for (std::size_t q = 0; q < n_pos; ++q) {
    const int r = m.information_row[q], c = m.information_column[q];
    h(q) = W_dense[static_cast<std::size_t>(r) * N + c];
  }
  Kokkos::deep_copy(Wd, h);
  return Wd;
}

template <class List>
std::vector<double> run_outer_tau(const le::row_model& m, const std::vector<double>& x,
                                  const std::vector<double>& W_dense) {
  const int N = m.n_coordinates();
  Kokkos::View<double*, le::row_model_view::mem> xd("x", N);
  auto hx = Kokkos::create_mirror_view(xd);
  for (int k = 0; k < N; ++k) hx(k) = x[static_cast<std::size_t>(k)];
  Kokkos::deep_copy(xd, hx);
  const auto Wd = pack_information(m, W_dense);
  Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> V("V", N, 1);
  std::vector<double> out;
  le::assemble_outer_row_model<List>(m, 3, xd, Wd, V, 0, out);
  return out;
}

template <class List>
le::row_assembly run_list(const le::row_model& m, const std::vector<double>& x, le::row_quantity q) {
  Kokkos::View<double*, le::row_model_view::mem> xd("x", x.size());
  auto h = Kokkos::create_mirror_view(xd);
  for (std::size_t k = 0; k < x.size(); ++k) h(k) = x[k];
  Kokkos::deep_copy(xd, h);
  le::row_assembly a;
  le::assemble_row_model<List>(m, xd, q, a);
  return a;
}

double trace_w_h(const le::row_model& m, const std::vector<double>& W_dense, const le::row_assembly& H) {
  const int N = m.n_coordinates();
  double tr = 0.0;
  for (std::size_t q = 0; q < m.information_row.size(); ++q) {
    const int r = m.information_row[q], c = m.information_column[q];
    const double wq = W_dense[static_cast<std::size_t>(r) * N + c];
    tr += wq * H.information[q] * (r != c ? 2.0 : 1.0);
  }
  return tr;
}

}  // namespace

TEST_CASE("engine: recursion outer tau against mpmath") {
  if (!engine_test::recursion_outer_on_host) {
    MESSAGE("skipped: the outer passes of a recursion run on the host only");
    return;
  }
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_outer.csv");
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);
  std::map<std::tuple<std::string, std::string, int>, double> ref_tau;
  std::map<std::tuple<std::string, std::string, int>, double> ref_w;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const auto c = detail::split_csv(line);
    const double v = detail::parse_hex(c[4]) + detail::parse_hex(c[5]);
    if (c[2] == "tau") ref_tau[{c[0], c[1], std::stoi(c[3])}] = v;
    else ref_w[{c[0], c[2], std::stoi(c[3])}] = v;
  }

  const std::pair<const char*, double> d_cases[] = {{"0", 0.0}, {"1", 1.0}, {"0.37", 0.37}};
  for (const char* model : {"t", "gamma", "poisson"}) {
    const std::string mname(model);
    const std::vector<double> x0 = read_score_x0(mname);
    const int N = static_cast<int>(x0.size());
    std::vector<double> w1(static_cast<std::size_t>(N)), w2(static_cast<std::size_t>(N));
    for (int c = 0; c < N; ++c) {
      w1[static_cast<std::size_t>(c)] = ref_w.at({mname, "w1", c});
      w2[static_cast<std::size_t>(c)] = ref_w.at({mname, "w2", c});
    }
    const std::vector<double> W_dense = dense_outer_w(w1, w2);

    for (const auto& dc : d_cases) {
      const std::string dstr(dc.first);
      const double dval = dc.second;
      const le::row_model m = le::build_row_model(score_reference_spec(mname, dval), score_n_params(mname), 16);
      const std::vector<double> tau = run_outer_tau<score_distribs>(m, x0, W_dense);
      REQUIRE(static_cast<int>(tau.size()) == N);

      double worst = 0.0;
      for (int c = 0; c < N; ++c) {
        const double r = ref_tau.at({mname, dstr, c});
        const double rel = std::fabs(tau[static_cast<std::size_t>(c)] - r) / std::max(1.0, std::fabs(r));
        worst = std::max(worst, rel);
        // worst measured 3.1e-15 (gamma, d = 1), gcc
        CHECK(std::fabs(tau[static_cast<std::size_t>(c)] - r) <= 2e-14 * std::max(1.0, std::fabs(r)));
      }
      MESSAGE(mname, " d=", dstr, ": max rel ", worst);
    }
  }
}

TEST_CASE("engine: recursion outer tau against differences") {
  if (!engine_test::recursion_outer_on_host) {
    MESSAGE("skipped: the outer passes of a recursion run on the host only");
    return;
  }
  constexpr double h = 1e-5;
  for (const char* model : {"t", "gamma", "poisson"}) {
    const std::string mname(model);
    for (const double d : {0.0, 1.0, 0.37}) {
      std::vector<double> truth;
      const le::row_model_spec s = score_simulated_spec(mname, 6, 40, d, 31, &truth);
      const le::row_model m = le::build_row_model(s, score_n_params(mname), 16);
      const int N = m.n_coordinates();
      const std::vector<double> x = perturbed_point(truth);

      std::vector<double> w1, w2;
      make_w_vectors(N, w1, w2);
      const std::vector<double> W_dense = dense_outer_w(w1, w2);
      const std::vector<double> tau = run_outer_tau<score_distribs>(m, x, W_dense);
      REQUIRE(static_cast<int>(tau.size()) == N);

      double worst = 0.0, scale = 0.0;
      for (int c = 0; c < N; ++c) {
        std::vector<double> xp = x, xm = x;
        xp[static_cast<std::size_t>(c)] += h;
        xm[static_cast<std::size_t>(c)] -= h;
        const auto Hp = run_list<score_distribs>(m, xp, le::row_quantity::observed_information);
        const auto Hm = run_list<score_distribs>(m, xm, le::row_quantity::observed_information);
        const double fd = (trace_w_h(m, W_dense, Hp) - trace_w_h(m, W_dense, Hm)) / (2.0 * h);
        worst = std::max(worst, std::fabs(tau[static_cast<std::size_t>(c)] - fd));
        scale = std::max(scale, std::fabs(tau[static_cast<std::size_t>(c)]));
      }
      REQUIRE(scale > 0.0);
      CHECK(worst <= 3e-8 * scale);  // worst measured 7.5e-9 (poisson, d = 0.37), the differences' error
      MESSAGE(mname, " d=", d, ": fd max rel ", worst / scale);
    }
  }
}

TEST_CASE("engine: recursion outer tau with the filter switched off") {
  if (!engine_test::recursion_outer_on_host) {
    MESSAGE("skipped: the outer passes of a recursion run on the host only");
    return;
  }
  std::vector<double> truth;
  const le::row_model_spec s_rec = score_simulated_spec("t", 6, 40, 1.0, 31, &truth);
  le::row_model_spec s_sum = s_rec;
  s_sum.reduction.kind = le::row_reduction_kind::sum;

  const le::row_model m_rec = le::build_row_model(s_rec, score_n_params("t"), 16);
  const le::row_model m_sum = le::build_row_model(s_sum, score_n_params("t"), 16);
  const int N = m_rec.n_coordinates();
  REQUIRE(N == m_sum.n_coordinates());

  std::vector<double> x = perturbed_point(truth);
  x[4] = 0.0;
  x[5] = 0.0;

  std::vector<double> w1, w2;
  make_w_vectors(N, w1, w2);
  w1[4] = 0.0;
  w1[5] = 0.0;
  w2[4] = 0.0;
  w2[5] = 0.0;
  const std::vector<double> W_dense = dense_outer_w(w1, w2);

  const std::vector<double> tau_rec = run_outer_tau<score_distribs>(m_rec, x, W_dense);
  const std::vector<double> tau_sum = run_outer_tau<plain_score_distribs>(m_sum, x, W_dense);
  REQUIRE(static_cast<int>(tau_rec.size()) == N);
  REQUIRE(static_cast<int>(tau_sum.size()) == N);

  for (int c = 0; c < 4; ++c) {
    const double t = tau_sum[static_cast<std::size_t>(c)];
    CHECK(std::fabs(tau_rec[static_cast<std::size_t>(c)] - t) <= 1e-13 * std::max(1.0, std::fabs(t)));
  }
}

TEST_CASE("engine: recursion outer refusals") {
  {
    const le::row_model m = le::build_row_model(score_reference_spec("t", 1.0), 2, 16);
    const int N = m.n_coordinates();
    Kokkos::View<double*, le::row_model_view::mem> xd("x", N);
    Kokkos::View<double*, le::row_model_view::mem> hi("hi", m.view.information_size);
    Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> v("v", N, 1);
    std::vector<double> out;
    CHECK_THROWS_AS((le::assemble_outer_row_model<score_distribs, 5>(m, 5, xd, hi, v, 1, out)), std::invalid_argument);
    CHECK_THROWS_AS((le::assemble_outer_row_model<score_distribs>(m, 3, xd, hi, v, 0, out,
                                                                  le::marginal_determinant_information::expected)),
                    std::invalid_argument);
    CHECK_THROWS_AS((le::assemble_outer_row_model<plain_score_distribs>(m, 3, xd, hi, v, 0, out)),
                    std::invalid_argument);
  }
  {
    const le::row_model m = le::build_row_model(gas_crossed_reference_spec(), 2, 16);
    const int N = m.n_coordinates();
    Kokkos::View<double*, le::row_model_view::mem> xd("x", N);
    Kokkos::View<double*, le::row_model_view::mem> hi("hi", m.view.information_size);
    Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> v("v", N, 1);
    std::vector<double> out;
    // the crossed route runs since cycle 3c (test_recursion_outer_crossed.cpp); order 5 is still refused there
    CHECK_THROWS_AS((le::assemble_outer_row_model<recursive_distribs, 5>(m, 5, xd, hi, v, 1, out)),
                    std::invalid_argument);
  }
  {
    le::row_model_spec s = score_reference_spec("t", 1.0);
    s.scratch_memory_limit = 1000;
    const le::row_model m = le::build_row_model(s, 2, 16);
    const int N = m.n_coordinates();
    Kokkos::View<double*, le::row_model_view::mem> xd("x", N);
    Kokkos::View<double*, le::row_model_view::mem> hi("hi", m.view.information_size);
    Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> v("v", N, 1);
    std::vector<double> out;
    CHECK_THROWS_AS((le::assemble_outer_row_model<score_distribs>(m, 3, xd, hi, v, 0, out)), std::invalid_argument);
  }
}
