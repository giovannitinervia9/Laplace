// Shared helpers of the order-3 outer pass tests of recursive row models (test_recursion_outer*.cpp). The bodies of
// the per-model cases are templates on the distrib list; test_recursion_outer_<distrib>.cpp instantiates them for
// one distrib, so that no unit compiles the outer passes of more than one distrib.
#pragma once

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

namespace outer_test {

namespace le = laplace::engine;
namespace ld = laplace::distrib;
using namespace engine_test;

inline int score_n_params(const std::string& model) { return model == "poisson" ? 1 : 2; }

inline std::vector<double> perturbed_point(const std::vector<double>& truth) {
  rng r(5);
  std::vector<double> x = truth;
  for (double& v : x) v += 0.05 * r.norm();
  return x;
}

inline void make_w_vectors(int N, std::vector<double>& w1, std::vector<double>& w2) {
  w1.resize(static_cast<std::size_t>(N));
  w2.resize(static_cast<std::size_t>(N));
  for (int c = 0; c < N; ++c) {
    w1[static_cast<std::size_t>(c)] = static_cast<double>(c + 1) / static_cast<double>(N) * 0.3;
    w2[static_cast<std::size_t>(c)] = (c % 2 == 0 ? 1.0 : -1.0) * 0.2;
  }
}

inline std::vector<double> dense_outer_w(const std::vector<double>& w1, const std::vector<double>& w2) {
  const int N = static_cast<int>(w1.size());
  std::vector<double> W(static_cast<std::size_t>(N) * N, 0.0);
  for (int r = 0; r < N; ++r)
    for (int c = 0; c < N; ++c)
      W[static_cast<std::size_t>(r) * N + c] =
          w1[static_cast<std::size_t>(r)] * w1[static_cast<std::size_t>(c)] +
          w2[static_cast<std::size_t>(r)] * w2[static_cast<std::size_t>(c)];
  return W;
}

inline Kokkos::View<double*, le::row_model_view::mem> pack_information(const le::row_model& m,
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

inline double trace_w_h(const le::row_model& m, const std::vector<double>& W_dense, const le::row_assembly& H) {
  const int N = m.n_coordinates();
  double tr = 0.0;
  for (std::size_t q = 0; q < m.information_row.size(); ++q) {
    const int r = m.information_row[q], c = m.information_column[q];
    const double wq = W_dense[static_cast<std::size_t>(r) * N + c];
    tr += wq * H.information[q] * (r != c ? 2.0 : 1.0);
  }
  return tr;
}

using outer_tau_references = std::map<std::tuple<std::string, std::string, int>, double>;

// One model of "engine: recursion outer tau against mpmath".
template <class List>
void mpmath_model(const outer_tau_references& ref_tau, const outer_tau_references& ref_w, const std::string& mname) {
  const std::pair<const char*, double> d_cases[] = {{"0", 0.0}, {"1", 1.0}, {"0.37", 0.37}};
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
    const std::vector<double> tau = run_outer_tau<List>(m, x0, W_dense);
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

// One model of "engine: recursion outer tau against differences".
template <class List>
void differences_model(const std::string& mname) {
  constexpr double h = 1e-5;
  for (const double d : {0.0, 1.0, 0.37}) {
    std::vector<double> truth;
    const le::row_model_spec s = score_simulated_spec(mname, 6, 40, d, 31, &truth);
    const le::row_model m = le::build_row_model(s, score_n_params(mname), 16);
    const int N = m.n_coordinates();
    const std::vector<double> x = perturbed_point(truth);

    std::vector<double> w1, w2;
    make_w_vectors(N, w1, w2);
    const std::vector<double> W_dense = dense_outer_w(w1, w2);
    const std::vector<double> tau = run_outer_tau<List>(m, x, W_dense);
    REQUIRE(static_cast<int>(tau.size()) == N);

    double worst = 0.0, scale = 0.0;
    for (int c = 0; c < N; ++c) {
      std::vector<double> xp = x, xm = x;
      xp[static_cast<std::size_t>(c)] += h;
      xm[static_cast<std::size_t>(c)] -= h;
      const auto Hp = run_list<List>(m, xp, le::row_quantity::observed_information);
      const auto Hm = run_list<List>(m, xm, le::row_quantity::observed_information);
      const double fd = (trace_w_h(m, W_dense, Hp) - trace_w_h(m, W_dense, Hm)) / (2.0 * h);
      worst = std::max(worst, std::fabs(tau[static_cast<std::size_t>(c)] - fd));
      scale = std::max(scale, std::fabs(tau[static_cast<std::size_t>(c)]));
    }
    REQUIRE(scale > 0.0);
    CHECK(worst <= 3e-8 * scale);  // worst measured 7.5e-9 (poisson, d = 0.37), the differences' error
    MESSAGE(mname, " d=", d, ": fd max rel ", worst / scale);
  }
}

// Defined in test_recursion_outer_t.cpp, _gamma.cpp and _poisson.cpp.
void mpmath_t(const outer_tau_references& ref_tau, const outer_tau_references& ref_w);
void mpmath_gamma(const outer_tau_references& ref_tau, const outer_tau_references& ref_w);
void mpmath_poisson(const outer_tau_references& ref_tau, const outer_tau_references& ref_w);
void differences_t();
void differences_gamma();
void differences_poisson();

}  // namespace outer_test
