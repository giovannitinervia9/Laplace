// Shared helpers and device evaluation kernels for the multivariate unit
// triple-direction derivative tests.
#pragma once

#include <doctest/doctest.h>

#include <laplace/distrib/multivariate_unit_triples.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace mv_unit_triples_test {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
using log_chol = lp::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;

constexpr double guard_value = 12345.0;

struct Case {
  std::string law;
  std::string form;
  int d = 0;
  int P = 0;
  int size = 0;
  std::vector<double> y;
  std::vector<double> eta;
  std::vector<int> link;
  std::vector<double> c;
  std::vector<double> U;
  std::vector<double> V;
  std::vector<double> W;
  std::vector<double> xi;
  std::vector<double> d4;
  std::vector<double> d5;
  bool all_identity = true;
};

inline std::vector<double> hex_list(const std::string& s) {
  std::vector<double> out;
  if (s.empty()) return out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ';')) out.push_back(std::strtod(tok.c_str(), nullptr));
  return out;
}

inline std::vector<int> int_list(const std::string& s) {
  std::vector<int> out;
  if (s.empty()) return out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ';')) out.push_back(std::atoi(tok.c_str()));
  return out;
}

inline std::vector<Case> read_cases(const std::string& path, const std::string& law, const std::string& form) {
  std::ifstream in(path);
  REQUIRE(in.good());
  std::string line;
  std::vector<Case> cases;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::vector<std::string> f;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) f.push_back(tok);
    REQUIRE(f.size() == 15);
    if (f[0] != law || f[1] != form) continue;
    Case cs;
    cs.law = f[0];
    cs.form = f[1];
    cs.d = std::atoi(f[2].c_str());
    cs.P = std::atoi(f[3].c_str());
    cs.size = std::atoi(f[4].c_str());
    cs.y = hex_list(f[5]);
    cs.eta = hex_list(f[6]);
    cs.link = int_list(f[7]);
    cs.c = hex_list(f[8]);
    cs.U = hex_list(f[9]);
    cs.V = hex_list(f[10]);
    cs.W = hex_list(f[11]);
    cs.xi = hex_list(f[12]);
    cs.d4 = hex_list(f[13]);
    cs.d5 = hex_list(f[14]);
    cs.all_identity = true;
    for (int code : cs.link) {
      if (code != 0) cs.all_identity = false;
    }
    cases.push_back(std::move(cs));
  }
  return cases;
}

inline void eval_link(int code, double eta, double& theta, double g[5]) {
  if (code == 0) {
    theta = eta;
    g[0] = 1.0;
    g[1] = 0.0;
    g[2] = 0.0;
    g[3] = 0.0;
    g[4] = 0.0;
  } else if (code == 1) {
    const double e = std::exp(eta);
    theta = e;
    g[0] = e;
    g[1] = e;
    g[2] = e;
    g[3] = e;
    g[4] = e;
  } else {
    theta = eta * eta * eta;
    g[0] = 3.0 * eta * eta;
    g[1] = 6.0 * eta;
    g[2] = 6.0;
    g[3] = 0.0;
    g[4] = 0.0;
  }
}

inline double normwise_ulp(const double* got, const double* ref, int count) {
  const double eps = std::ldexp(1.0, -52);
  double max_ref = 0.0;
  double max_diff = 0.0;
  for (int i = 0; i < count; ++i) {
    const double r = std::fabs(ref[i]);
    const double d = std::fabs(got[i] - ref[i]);
    if (!(d >= 0.0)) return INFINITY;
    if (r > max_ref) max_ref = r;
    if (d > max_diff) max_diff = d;
  }
  const double scale = max_ref > 0.0 ? max_ref : 1.0;
  return (max_diff / scale) / eps;
}

template <class Distrib, class Kernel = ld::mv_unit_triples<Distrib>>
void evaluate_triples(const Distrib& law, const std::vector<Case>& cases, bool force_explicit_g, int order, int A,
                      int dir_offset, std::vector<std::vector<double>>& out, bool& guard_ok) {
  const Kernel kern(law);
  const int m = int(cases.size());
  const int ny = int(cases[0].y.size());  // a censored unit has two ends per component
  const int P = kern.param_size();
  const int T = int(cases[0].c.size());
  const int out_len = (order == 4) ? A : (A * (A + 1) / 2);
  const int w_sz = kern.scratch_size(order, A);

  Kokkos::View<double**, Kokkos::LayoutRight> y_v("y", m, ny);
  Kokkos::View<double**, Kokkos::LayoutRight> par_v("par", m, P);
  Kokkos::View<double**, Kokkos::LayoutRight> g_v("g", m, 5 * P);
  Kokkos::View<int*, Kokkos::LayoutRight> has_g_v("has_g", m);
  Kokkos::View<double**, Kokkos::LayoutRight> c_v("c", m, T);
  Kokkos::View<double**, Kokkos::LayoutRight> U_v("U", m, T * P);
  Kokkos::View<double**, Kokkos::LayoutRight> V_v("V", m, T * P);
  Kokkos::View<double**, Kokkos::LayoutRight> W_v("W", m, T * P);
  Kokkos::View<double**, Kokkos::LayoutRight> xi_v("xi", m, A * P);
  Kokkos::View<double**, Kokkos::LayoutRight> work("work", m, w_sz + 4);
  Kokkos::View<double**, Kokkos::LayoutRight> out_v("out", m, out_len);

  auto hy = Kokkos::create_mirror_view(y_v);
  auto hp = Kokkos::create_mirror_view(par_v);
  auto hg = Kokkos::create_mirror_view(g_v);
  auto hhg = Kokkos::create_mirror_view(has_g_v);
  auto hc = Kokkos::create_mirror_view(c_v);
  auto hU = Kokkos::create_mirror_view(U_v);
  auto hV = Kokkos::create_mirror_view(V_v);
  auto hW = Kokkos::create_mirror_view(W_v);
  auto hxi = Kokkos::create_mirror_view(xi_v);
  auto hw = Kokkos::create_mirror_view(work);

  for (int i = 0; i < m; ++i) {
    const Case& cs = cases[i];
    for (int k = 0; k < ny; ++k) hy(i, k) = cs.y[k];
    for (int j = 0; j < P; ++j) {
      double th = 0.0;
      double gj[5];
      eval_link(cs.link[j], cs.eta[j], th, gj);
      hp(i, j) = th;
      for (int k = 0; k < 5; ++k) hg(i, k * P + j) = gj[k];
    }
    hhg(i) = (force_explicit_g || !cs.all_identity) ? 1 : 0;
    for (int t = 0; t < T; ++t) hc(i, t) = cs.c[t];
    for (int k = 0; k < T * P; ++k) {
      hU(i, k) = cs.U[k];
      hV(i, k) = cs.V[k];
      hW(i, k) = cs.W[k];
    }
    for (int a = 0; a < A; ++a) {
      for (int j = 0; j < P; ++j) {
        hxi(i, a * P + j) = cs.xi[(a + dir_offset) * P + j];
      }
    }
    for (int k = 0; k < 4; ++k) hw(i, w_sz + k) = guard_value;
  }

  Kokkos::deep_copy(y_v, hy);
  Kokkos::deep_copy(par_v, hp);
  Kokkos::deep_copy(g_v, hg);
  Kokkos::deep_copy(has_g_v, hhg);
  Kokkos::deep_copy(c_v, hc);
  Kokkos::deep_copy(U_v, hU);
  Kokkos::deep_copy(V_v, hV);
  Kokkos::deep_copy(W_v, hW);
  Kokkos::deep_copy(xi_v, hxi);
  Kokkos::deep_copy(work, hw);

  Kokkos::parallel_for(
      "mv_unit_triples_eval", m, KOKKOS_LAMBDA(int i) {
        const double* gi = has_g_v(i) ? &g_v(i, 0) : nullptr;
        auto u = kern.prepare(&y_v(i, 0), &par_v(i, 0), gi, order, A, &work(i, 0));
        kern.set_directions(u, &xi_v(i, 0));
        if (order == 4) {
          kern.d4_triples(u, T, &c_v(i, 0), &U_v(i, 0), &V_v(i, 0), &W_v(i, 0), &out_v(i, 0));
        } else {
          kern.d5_triples(u, T, &c_v(i, 0), &U_v(i, 0), &V_v(i, 0), &W_v(i, 0), &out_v(i, 0));
        }
      });
  Kokkos::fence();

  auto hout = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out_v);
  Kokkos::deep_copy(hw, work);

  guard_ok = true;
  for (int i = 0; i < m; ++i) {
    for (int k = 0; k < 4; ++k) {
      if (hw(i, w_sz + k) != guard_value) guard_ok = false;
    }
  }

  out.assign(m, std::vector<double>(out_len));
  for (int i = 0; i < m; ++i) {
    for (int k = 0; k < out_len; ++k) out[i][k] = hout(i, k);
  }
}

template <class Distrib, class Kernel = ld::mv_unit_triples<Distrib>, class MakeLaw>
void run_triples_check(const char* law_name, const char* form_name, const char* label, double bound_d4, double bound_d5,
                       MakeLaw make_law, const char* file = "/mv_unit_triples.csv") {
  const auto all =
      read_cases(std::string(LAPLACE_REFERENCE_DIR) + file, law_name, form_name);
  REQUIRE(!all.empty());

  std::map<std::tuple<int, int>, std::vector<Case>> by_key;
  for (const Case& cs : all) {
    by_key[{cs.d, cs.size}].push_back(cs);
  }

  double worst_d4 = 0.0;
  double worst_d5 = 0.0;
  double worst_table = 0.0;
  double worst_a1 = 0.0;

  for (const auto& [key, cs] : by_key) {
    const int d = std::get<0>(key);
    const int sz = std::get<1>(key);
    const Distrib law = make_law(d, sz);

    std::vector<std::vector<double>> d4_out, d5_out;
    std::vector<std::vector<double>> d4_tbl, d5_tbl;
    std::vector<std::vector<double>> d4_a1, d5_a1;
    bool g4 = false, g5 = false, g4t = false, g5t = false, g4a = false, g5a = false;

    evaluate_triples<Distrib, Kernel>(law, cs, false, 4, 2, 0, d4_out, g4);
    evaluate_triples<Distrib, Kernel>(law, cs, false, 5, 2, 0, d5_out, g5);
    evaluate_triples<Distrib, Kernel>(law, cs, true, 4, 2, 0, d4_tbl, g4t);
    evaluate_triples<Distrib, Kernel>(law, cs, true, 5, 2, 0, d5_tbl, g5t);
    evaluate_triples<Distrib, Kernel>(law, cs, false, 4, 1, 1, d4_a1, g4a);
    evaluate_triples<Distrib, Kernel>(law, cs, false, 5, 1, 1, d5_a1, g5a);

    const bool guards_ok = g4 && g5 && g4t && g5t && g4a && g5a;
    CHECK_MESSAGE(guards_ok,
                  std::string(label) << " d=" << d << " size=" << sz << " workspace guard overwritten");

    for (std::size_t i = 0; i < cs.size(); ++i) {
      worst_d4 = std::fmax(worst_d4, normwise_ulp(d4_out[i].data(), cs[i].d4.data(), 2));
      worst_d5 = std::fmax(worst_d5, normwise_ulp(d5_out[i].data(), cs[i].d5.data(), 3));

      if (cs[i].all_identity) {
        worst_table = std::fmax(worst_table, normwise_ulp(d4_tbl[i].data(), d4_out[i].data(), 2));
        worst_table = std::fmax(worst_table, normwise_ulp(d5_tbl[i].data(), d5_out[i].data(), 3));
      }

      worst_a1 = std::fmax(worst_a1, normwise_ulp(&d4_a1[i][0], &d4_out[i][1], 1));
      worst_a1 = std::fmax(worst_a1, normwise_ulp(&d5_a1[i][0], &d5_out[i][2], 1));
    }
  }

  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) {
    std::printf("%s d4 %.3g d5 %.3g table %.3g\n", label, worst_d4, worst_d5, worst_table);
  }

  CHECK_MESSAGE(worst_d4 <= bound_d4, std::string(label) << " d4: " << worst_d4 << " ulp");
  CHECK_MESSAGE(worst_d5 <= bound_d5, std::string(label) << " d5: " << worst_d5 << " ulp");
  CHECK_MESSAGE(worst_table <= 8.0, std::string(label) << " explicit identity table: " << worst_table << " ulp");
  CHECK_MESSAGE(worst_a1 <= 8.0, std::string(label) << " A=1 second direction: " << worst_a1 << " ulp");
}

}  // namespace mv_unit_triples_test
