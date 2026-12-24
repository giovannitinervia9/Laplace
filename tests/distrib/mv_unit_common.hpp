// Shared helpers and device evaluation kernels for the multivariate unit tests.
#pragma once

#include <doctest/doctest.h>

#include <laplace/distrib/multivariate_unit.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/mvgaussian2.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/distrib/mvstudent_t2.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace mv_unit_test {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
using log_chol = lp::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;

constexpr double guard_value = 12345.0;

struct Case {
  std::string law;
  std::string form;
  int d = 0;
  int A = 0;
  std::vector<double> y;
  std::vector<double> par;
  std::vector<double> M;
  std::vector<double> xi;
  double value = 0.0;
  std::vector<double> d1;
  std::vector<double> d2;  // packed p <= q by rows
  std::vector<double> c3;
  std::vector<double> C;   // per a, packed p <= q by rows
  std::vector<double> n;
};

struct Outputs {
  std::vector<double> value;
  std::vector<std::vector<double>> d1;
  std::vector<std::vector<double>> d2;  // full P x P
  std::vector<std::vector<double>> c3;
  std::vector<std::vector<double>> C;   // A * P * P
  std::vector<std::vector<double>> n;   // nAB
};

inline std::vector<double> hex_list(const std::string& s) {
  std::vector<double> out;
  if (s.empty()) return out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ';')) out.push_back(std::strtod(tok.c_str(), nullptr));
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
    REQUIRE(f.size() == 14);
    if (f[0] != law || f[1] != form) continue;
    Case c;
    c.law = f[0];
    c.form = f[1];
    c.d = std::atoi(f[2].c_str());
    c.A = std::atoi(f[3].c_str());
    c.y = hex_list(f[4]);
    c.par = hex_list(f[5]);
    c.M = hex_list(f[6]);
    c.xi = hex_list(f[7]);
    c.value = std::strtod(f[8].c_str(), nullptr);
    c.d1 = hex_list(f[9]);
    c.d2 = hex_list(f[10]);
    c.c3 = hex_list(f[11]);
    c.C = hex_list(f[12]);
    c.n = hex_list(f[13]);
    cases.push_back(std::move(c));
  }
  return cases;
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

inline std::vector<double> unpack_sym(const std::vector<double>& packed, int P) {
  std::vector<double> full(std::size_t(P) * P, 0.0);
  int k = 0;
  for (int p = 0; p < P; ++p) {
    for (int q = p; q < P; ++q, ++k) {
      full[std::size_t(p) * P + q] = packed[k];
      full[std::size_t(q) * P + p] = packed[k];
    }
  }
  return full;
}

template <class Kernel>
void evaluate_cases(const Kernel& kernel, const std::vector<Case>& cases, int d, int A, Outputs& out, bool& guard_ok) {
  const int m = int(cases.size());
  const int P = kernel.param_size();
  const int nAB = A * (A + 1) / 2;
  const int w_sz = kernel.scratch_size(4, A);

  const int ny = std::max(d, int(cases[0].y.size()));  // a censored unit has two ends per component
  Kokkos::View<double**, Kokkos::LayoutRight> y_v("y", m, ny);
  Kokkos::View<double**, Kokkos::LayoutRight> par_v("par", m, P);
  Kokkos::View<double**, Kokkos::LayoutRight> M_v("M", m, P * P);
  Kokkos::View<double**, Kokkos::LayoutRight> xi_v("xi", m, A > 0 ? A * P : 1);
  Kokkos::View<double**, Kokkos::LayoutRight> work("work", m, w_sz + 4);

  Kokkos::View<double*, Kokkos::LayoutRight> val_v("val", m);
  Kokkos::View<double**, Kokkos::LayoutRight> d1_v("d1", m, P);
  Kokkos::View<double**, Kokkos::LayoutRight> d2_v("d2", m, P * P);
  Kokkos::View<double**, Kokkos::LayoutRight> c3_v("c3", m, P);
  Kokkos::View<double**, Kokkos::LayoutRight> C_v("C", m, A > 0 ? A * P * P : 1);
  Kokkos::View<double**, Kokkos::LayoutRight> n_v("n", m, nAB > 0 ? nAB : 1);

  auto hy = Kokkos::create_mirror_view(y_v);
  auto hp = Kokkos::create_mirror_view(par_v);
  auto hM = Kokkos::create_mirror_view(M_v);
  auto hxi = Kokkos::create_mirror_view(xi_v);
  auto hw = Kokkos::create_mirror_view(work);

  for (int i = 0; i < m; ++i) {
    for (int k = 0; k < ny; ++k) hy(i, k) = cases[i].y[k];
    for (int k = 0; k < P; ++k) hp(i, k) = cases[i].par[k];
    for (int k = 0; k < P * P; ++k) hM(i, k) = cases[i].M[k];
    for (int k = 0; k < A * P; ++k) hxi(i, k) = cases[i].xi[k];
    for (int k = 0; k < 4; ++k) hw(i, w_sz + k) = guard_value;
  }
  Kokkos::deep_copy(y_v, hy);
  Kokkos::deep_copy(par_v, hp);
  Kokkos::deep_copy(M_v, hM);
  Kokkos::deep_copy(xi_v, hxi);
  Kokkos::deep_copy(work, hw);

  Kokkos::parallel_for(
      "mv_unit_eval_cases", m, KOKKOS_LAMBDA(int i) {
        auto u = kernel.prepare(&y_v(i, 0), &par_v(i, 0), 4, A, &work(i, 0));
        val_v(i) = kernel.value(u);
        kernel.d1(u, &d1_v(i, 0));
        kernel.d2(u, &d2_v(i, 0));
        kernel.set_directions(u, A > 0 ? &xi_v(i, 0) : nullptr);
        kernel.d3_contracted(u, &M_v(i, 0), &c3_v(i, 0), A > 0 ? &C_v(i, 0) : nullptr);
        kernel.d4_contracted(u, &M_v(i, 0), nAB > 0 ? &n_v(i, 0) : nullptr);
      });
  Kokkos::fence();

  auto hval = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), val_v);
  auto hd1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d1_v);
  auto hd2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d2_v);
  auto hc3 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), c3_v);
  auto hC = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), C_v);
  auto hn = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), n_v);
  Kokkos::deep_copy(hw, work);

  guard_ok = true;
  for (int i = 0; i < m; ++i) {
    for (int k = 0; k < 4; ++k) {
      if (hw(i, w_sz + k) != guard_value) guard_ok = false;
    }
  }

  out.value.resize(m);
  out.d1.assign(m, std::vector<double>(P));
  out.d2.assign(m, std::vector<double>(std::size_t(P) * P));
  out.c3.assign(m, std::vector<double>(P));
  out.C.assign(m, std::vector<double>(std::size_t(A) * P * P));
  out.n.assign(m, std::vector<double>(nAB));
  for (int i = 0; i < m; ++i) {
    out.value[i] = hval(i);
    for (int k = 0; k < P; ++k) out.d1[i][k] = hd1(i, k);
    for (int k = 0; k < P * P; ++k) out.d2[i][k] = hd2(i, k);
    for (int k = 0; k < P; ++k) out.c3[i][k] = hc3(i, k);
    for (int k = 0; k < A * P * P; ++k) out.C[i][k] = hC(i, k);
    for (int k = 0; k < nAB; ++k) out.n[i][k] = hn(i, k);
  }
}

template <class Distrib, class MakeLaw>
void run_mpmath_check(const char* ref_file, const char* law_name, const char* form_name, const char* label,
                      const double bound_kernel[6], const double bound_blocks[6], MakeLaw make_law,
                      bool group_by_sum_y = false) {
  const auto all = read_cases(std::string(LAPLACE_REFERENCE_DIR) + "/" + ref_file, law_name, form_name);
  REQUIRE(!all.empty());

  std::map<std::tuple<int, int, long long>, std::vector<Case>> by_key;
  for (const Case& c : all) {
    long long key3 = 0;
    if (group_by_sum_y) {
      double sum_y = 0.0;
      for (double v : c.y) sum_y += v;
      key3 = std::llround(sum_y);
    }
    by_key[{c.d, c.A, key3}].push_back(c);
  }

  double worst_k[6] = {};
  double worst_b[6] = {};

  for (const auto& [key, cs] : by_key) {
    const int d = std::get<0>(key);
    const int A = std::get<1>(key);
    const Distrib law = make_law(d, cs[0].y);
    const ld::mv_unit_kernel<Distrib> kern(law);
    const ld::mv_unit_block_kernel<Distrib> blk{law};
    const int P = kern.param_size();
    const int nAB = A * (A + 1) / 2;

    Outputs ok_out, ob_out;
    bool guard_k = false, guard_b = false;
    evaluate_cases(kern, cs, d, A, ok_out, guard_k);
    evaluate_cases(blk, cs, d, A, ob_out, guard_b);
    CHECK_MESSAGE(guard_k, std::string(label) << " d=" << d << " kernel workspace guard overwritten");
    CHECK_MESSAGE(guard_b, std::string(label) << " d=" << d << " block workspace guard overwritten");

    for (std::size_t i = 0; i < cs.size(); ++i) {
      const Case& c = cs[i];
      const auto d2_ref = unpack_sym(c.d2, P);
      std::vector<double> C_ref(std::size_t(A) * P * P, 0.0);
      const int np = P * (P + 1) / 2;
      for (int a = 0; a < A; ++a) {
        std::vector<double> slice(c.C.begin() + a * np, c.C.begin() + (a + 1) * np);
        const auto full = unpack_sym(slice, P);
        std::copy(full.begin(), full.end(), C_ref.begin() + std::size_t(a) * P * P);
      }

      auto accum = [&](const Outputs& o, double* w) {
        w[0] = std::fmax(w[0], normwise_ulp(&o.value[i], &c.value, 1));
        w[1] = std::fmax(w[1], normwise_ulp(o.d1[i].data(), c.d1.data(), P));
        w[2] = std::fmax(w[2], normwise_ulp(o.d2[i].data(), d2_ref.data(), P * P));
        w[3] = std::fmax(w[3], normwise_ulp(o.c3[i].data(), c.c3.data(), P));
        if (A > 0) {
          w[4] = std::fmax(w[4], normwise_ulp(o.C[i].data(), C_ref.data(), A * P * P));
          w[5] = std::fmax(w[5], normwise_ulp(o.n[i].data(), c.n.data(), nAB));
        }
      };
      accum(ok_out, worst_k);
      accum(ob_out, worst_b);
    }
  }

  const char* oname[6] = {"value", "d1", "d2", "c3", "C", "n"};
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) {
    std::printf("%-18s %-7s | %10s %10s %10s %10s %10s %10s\n", label, "route", oname[0], oname[1], oname[2], oname[3],
                oname[4], oname[5]);
    std::printf("%-18s %-7s | %10.3g %10.3g %10.3g %10.3g %10.3g %10.3g\n", label, "kernel", worst_k[0], worst_k[1],
                worst_k[2], worst_k[3], worst_k[4], worst_k[5]);
    std::printf("%-18s %-7s | %10.3g %10.3g %10.3g %10.3g %10.3g %10.3g\n", label, "blocks", worst_b[0], worst_b[1],
                worst_b[2], worst_b[3], worst_b[4], worst_b[5]);
  }

  for (int k = 0; k < 6; ++k) {
    CHECK_MESSAGE(worst_k[k] <= bound_kernel[k],
                  std::string(label) << " kernel " << std::string(oname[k]) << ": " << worst_k[k] << " ulp");
    CHECK_MESSAGE(worst_b[k] <= bound_blocks[k],
                  std::string(label) << " blocks " << std::string(oname[k]) << ": " << worst_b[k] << " ulp");
  }
}

template <class Distrib>
void run_mpmath_check(const char* law_name, const char* form_name, const char* label, const double bound_kernel[6],
                      const double bound_blocks[6]) {
  run_mpmath_check<Distrib>("mv_unit.csv", law_name, form_name, label, bound_kernel, bound_blocks,
                            [](int d, const std::vector<double>&) { return Distrib{log_chol(d)}; });
}

inline std::vector<Case> make_elliptical_cases(int d, int A, int n_units, bool has_shape, std::mt19937_64& rng) {
  const int P = d + d * (d + 1) / 2 + (has_shape ? 1 : 0);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::uniform_real_distribution<double> ud(2.0, 12.0);

  std::vector<Case> cases(n_units);
  std::vector<double> B(std::size_t(P) * P);
  std::vector<double> signs(P);
  for (int i = 0; i < n_units; ++i) {
    Case cs;
    cs.d = d;
    cs.A = A;
    cs.y.resize(d);
    cs.par.resize(P);
    for (int k = 0; k < d; ++k) {
      cs.y[k] = nd(rng);
      cs.par[k] = nd(rng);
    }
    int pos = d;
    for (int r = 0; r < d; ++r) {
      for (int j = 0; j <= r; ++j) {
        cs.par[pos++] = (r == j ? 0.2 : 0.3) * nd(rng);
      }
    }
    double nu = 1.0;
    if (has_shape) {
      nu = ud(rng);
      cs.par[pos] = nu;
    }

    const double inv_s = 1.0 / std::sqrt(double(P));
    for (double& v : B) v = nd(rng) * inv_s;
    for (int k = 0; k < P; ++k) signs[k] = 1.0;
    signs[P - 1] = -1.0;
    if (P >= 3) signs[P - 2] = -1.0;

    cs.M.assign(std::size_t(P) * P, 0.0);
    for (int r = 0; r < P; ++r) {
      const double sr = (has_shape && r == P - 1) ? nu : 1.0;
      for (int c = r; c < P; ++c) {
        const double sc = (has_shape && c == P - 1) ? nu : 1.0;
        double s = 0.0;
        for (int k = 0; k < P; ++k) s += B[std::size_t(r) * P + k] * signs[k] * B[std::size_t(c) * P + k];
        cs.M[std::size_t(r) * P + c] = cs.M[std::size_t(c) * P + r] = sr * s * sc;
      }
    }

    cs.xi.resize(std::size_t(A) * P);
    for (int a = 0; a < A; ++a) {
      for (int k = 0; k < P; ++k) {
        const double sk = (has_shape && k == P - 1) ? nu : 1.0;
        cs.xi[std::size_t(a) * P + k] = nd(rng) * sk;
      }
    }
    cases[i] = std::move(cs);
  }
  return cases;
}

template <class Distrib>
void evaluate_pair(const Distrib& law, int A, const std::vector<Case>& cases, double worst_ulp[6],
                   double& worst_order_rel, bool& guard_ok) {
  const ld::mv_unit_kernel<Distrib> kern(law);
  const ld::mv_unit_block_kernel<Distrib> blk{law};
  const int n_units = int(cases.size());
  const int d = law.dim();
  const int P = kern.param_size();
  const int nAB = A * (A + 1) / 2;

  const int wk4 = kern.scratch_size(4, A);
  const int wk1 = kern.scratch_size(1, A);
  const int wk2 = kern.scratch_size(2, A);
  const int wb4 = blk.scratch_size(4, A);

  Kokkos::View<double**, Kokkos::LayoutRight> y_v("y", n_units, d);
  Kokkos::View<double**, Kokkos::LayoutRight> par_v("par", n_units, P);
  Kokkos::View<double**, Kokkos::LayoutRight> M_v("M", n_units, P * P);
  Kokkos::View<double**, Kokkos::LayoutRight> xi_v("xi", n_units, A > 0 ? A * P : 1);

  Kokkos::View<double**, Kokkos::LayoutRight> work_k4("wk4", n_units, wk4 + 4);
  Kokkos::View<double**, Kokkos::LayoutRight> work_k1("wk1", n_units, wk1 + 4);
  Kokkos::View<double**, Kokkos::LayoutRight> work_k2("wk2", n_units, wk2 + 4);
  Kokkos::View<double**, Kokkos::LayoutRight> work_b4("wb4", n_units, wb4 + 4);

  Kokkos::View<double*, Kokkos::LayoutRight> vk("vk", n_units), vb("vb", n_units);
  Kokkos::View<double**, Kokkos::LayoutRight> g_k("gk", n_units, P), g_b("gb", n_units, P);
  Kokkos::View<double**, Kokkos::LayoutRight> g_k1("gk1", n_units, P), g_k2("gk2", n_units, P);
  Kokkos::View<double**, Kokkos::LayoutRight> H_k("Hk", n_units, P * P), H_b("Hb", n_units, P * P);
  Kokkos::View<double**, Kokkos::LayoutRight> H_k2("Hk2", n_units, P * P);
  Kokkos::View<double**, Kokkos::LayoutRight> c3_k("c3k", n_units, P), c3_b("c3b", n_units, P);
  Kokkos::View<double**, Kokkos::LayoutRight> C_k("Ck", n_units, A > 0 ? A * P * P : 1);
  Kokkos::View<double**, Kokkos::LayoutRight> C_b("Cb", n_units, A > 0 ? A * P * P : 1);
  Kokkos::View<double**, Kokkos::LayoutRight> n_k("nk", n_units, nAB > 0 ? nAB : 1);
  Kokkos::View<double**, Kokkos::LayoutRight> n_b("nb", n_units, nAB > 0 ? nAB : 1);

  auto hy = Kokkos::create_mirror_view(y_v);
  auto hp = Kokkos::create_mirror_view(par_v);
  auto hM = Kokkos::create_mirror_view(M_v);
  auto hxi = Kokkos::create_mirror_view(xi_v);
  auto hwk4 = Kokkos::create_mirror_view(work_k4);
  auto hwk1 = Kokkos::create_mirror_view(work_k1);
  auto hwk2 = Kokkos::create_mirror_view(work_k2);
  auto hwb4 = Kokkos::create_mirror_view(work_b4);

  for (int i = 0; i < n_units; ++i) {
    for (int k = 0; k < d; ++k) hy(i, k) = cases[i].y[k];
    for (int k = 0; k < P; ++k) hp(i, k) = cases[i].par[k];
    for (int k = 0; k < P * P; ++k) hM(i, k) = cases[i].M[k];
    for (int k = 0; k < A * P; ++k) hxi(i, k) = cases[i].xi[k];
    for (int k = 0; k < 4; ++k) {
      hwk4(i, wk4 + k) = guard_value;
      hwk1(i, wk1 + k) = guard_value;
      hwk2(i, wk2 + k) = guard_value;
      hwb4(i, wb4 + k) = guard_value;
    }
  }

  Kokkos::deep_copy(y_v, hy);
  Kokkos::deep_copy(par_v, hp);
  Kokkos::deep_copy(M_v, hM);
  Kokkos::deep_copy(xi_v, hxi);
  Kokkos::deep_copy(work_k4, hwk4);
  Kokkos::deep_copy(work_k1, hwk1);
  Kokkos::deep_copy(work_k2, hwk2);
  Kokkos::deep_copy(work_b4, hwb4);

  Kokkos::parallel_for(
      "mv_unit_eval_pair", n_units, KOKKOS_LAMBDA(int i) {
        const double* yi = &y_v(i, 0);
        const double* pi = &par_v(i, 0);
        const double* Mi = &M_v(i, 0);
        const double* xii = A > 0 ? &xi_v(i, 0) : nullptr;

        auto uk = kern.prepare(yi, pi, 4, A, &work_k4(i, 0));
        vk(i) = kern.value(uk);
        kern.d1(uk, &g_k(i, 0));
        kern.d2(uk, &H_k(i, 0));
        kern.set_directions(uk, xii);
        kern.d3_contracted(uk, Mi, &c3_k(i, 0), A > 0 ? &C_k(i, 0) : nullptr);
        kern.d4_contracted(uk, Mi, nAB > 0 ? &n_k(i, 0) : nullptr);

        auto ub = blk.prepare(yi, pi, 4, A, &work_b4(i, 0));
        vb(i) = blk.value(ub);
        blk.d1(ub, &g_b(i, 0));
        blk.d2(ub, &H_b(i, 0));
        blk.set_directions(ub, xii);
        blk.d3_contracted(ub, Mi, &c3_b(i, 0), A > 0 ? &C_b(i, 0) : nullptr);
        blk.d4_contracted(ub, Mi, nAB > 0 ? &n_b(i, 0) : nullptr);

        auto uk1 = kern.prepare(yi, pi, 1, A, &work_k1(i, 0));
        kern.d1(uk1, &g_k1(i, 0));

        auto uk2 = kern.prepare(yi, pi, 2, A, &work_k2(i, 0));
        kern.d1(uk2, &g_k2(i, 0));
        kern.d2(uk2, &H_k2(i, 0));
      });
  Kokkos::fence();

  auto hvk = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), vk);
  auto hvb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), vb);
  auto hgk = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), g_k);
  auto hgb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), g_b);
  auto hgk1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), g_k1);
  auto hgk2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), g_k2);
  auto hHk = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), H_k);
  auto hHb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), H_b);
  auto hHk2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), H_k2);
  auto hc3k = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), c3_k);
  auto hc3b = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), c3_b);
  auto hCk = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), C_k);
  auto hCb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), C_b);
  auto hnk = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), n_k);
  auto hnb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), n_b);

  Kokkos::deep_copy(hwk4, work_k4);
  Kokkos::deep_copy(hwk1, work_k1);
  Kokkos::deep_copy(hwk2, work_k2);
  Kokkos::deep_copy(hwb4, work_b4);

  guard_ok = true;
  for (int i = 0; i < n_units; ++i) {
    for (int k = 0; k < 4; ++k) {
      if (hwk4(i, wk4 + k) != guard_value || hwk1(i, wk1 + k) != guard_value || hwk2(i, wk2 + k) != guard_value ||
          hwb4(i, wb4 + k) != guard_value) {
        guard_ok = false;
      }
    }
  }

  const double eps = std::ldexp(1.0, -52);
  for (int i = 0; i < n_units; ++i) {
    worst_ulp[0] = std::fmax(worst_ulp[0], normwise_ulp(&hvk(i), &hvb(i), 1));
    worst_ulp[1] = std::fmax(worst_ulp[1], normwise_ulp(&hgk(i, 0), &hgb(i, 0), P));
    worst_ulp[2] = std::fmax(worst_ulp[2], normwise_ulp(&hHk(i, 0), &hHb(i, 0), P * P));
    worst_ulp[3] = std::fmax(worst_ulp[3], normwise_ulp(&hc3k(i, 0), &hc3b(i, 0), P));
    if (A > 0) {
      worst_ulp[4] = std::fmax(worst_ulp[4], normwise_ulp(&hCk(i, 0), &hCb(i, 0), A * P * P));
      worst_ulp[5] = std::fmax(worst_ulp[5], normwise_ulp(&hnk(i, 0), &hnb(i, 0), nAB));
    }
    worst_order_rel = std::fmax(worst_order_rel, normwise_ulp(&hgk1(i, 0), &hgk(i, 0), P) * eps);
    worst_order_rel = std::fmax(worst_order_rel, normwise_ulp(&hgk2(i, 0), &hgk(i, 0), P) * eps);
    worst_order_rel = std::fmax(worst_order_rel, normwise_ulp(&hHk2(i, 0), &hHk(i, 0), P * P) * eps);
  }
}

template <class Distrib, class MakeLaw, class MakeCases>
void run_random_check(const char* label, std::initializer_list<int> dims, std::uint64_t seed,
                      const double bound_random[6], MakeLaw make_law, MakeCases make_cases) {
  std::mt19937_64 rng(seed);
  double worst[6] = {};
  double worst_order = 0.0;
  for (int d : dims) {
    const Distrib law = make_law(d);
    for (int A : {0, 1, 3}) {
      const auto cases = make_cases(d, A, 4, rng);
      bool guard_ok = false;
      evaluate_pair(law, A, cases, worst, worst_order, guard_ok);
      CHECK_MESSAGE(guard_ok, std::string(label) << " d=" << d << " A=" << A << " workspace guard overwritten");
    }
  }
  const char* oname[6] = {"value", "d1", "d2", "c3", "C", "n"};
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) {
    std::printf("%-18s %-7s | %10.3g %10.3g %10.3g %10.3g %10.3g %10.3g  (ord rel %.3g)\n", label, "random",
                worst[0], worst[1], worst[2], worst[3], worst[4], worst[5], worst_order);
  }
  for (int k = 0; k < 6; ++k) {
    CHECK_MESSAGE(worst[k] <= bound_random[k],
                  std::string(label) << " random " << std::string(oname[k]) << ": " << worst[k] << " ulp");
  }
  CHECK_MESSAGE(worst_order <= 1e-14, std::string(label) << " prepare(order=1,2) vs order=4: " << worst_order);
}

template <class Distrib>
void run_random_check(const char* label, bool has_shape, std::uint64_t seed, const double bound_random[6]) {
  run_random_check<Distrib>(
      label, {1, 2, 4, 5}, seed, bound_random, [](int d) { return Distrib{log_chol(d)}; },
      [has_shape](int d, int A, int n_units, std::mt19937_64& rng) {
        return make_elliptical_cases(d, A, n_units, has_shape, rng);
      });
}

template <class Distrib>
void check_expected_info(const char* label, bool is_gaussian, bool is_prec) {
  constexpr int d = 3;
  const Distrib law{log_chol(d)};
  const int q = law.theta_size();
  const int P = d + q;
  const int w_sz = ld::mv_unit_expected_info_scratch_size(law);

  std::vector<double> par(P, 0.0);
  par[0] = 0.4;
  par[1] = -0.7;
  par[2] = 0.2;
  const double th[6] = {0.15, -0.35, 0.25, 0.4, -0.2, -0.1};
  for (int k = 0; k < 6; ++k) par[d + k] = th[k];
  if (P > d + 6) par[d + 6] = 6.5;

  Kokkos::View<double*, Kokkos::LayoutRight> par_v("par", P);
  Kokkos::View<double*, Kokkos::LayoutRight> I_v("I", P * P);
  Kokkos::View<double*, Kokkos::LayoutRight> work("work", w_sz + 4);

  auto hp = Kokkos::create_mirror_view(par_v);
  auto hw = Kokkos::create_mirror_view(work);
  for (int k = 0; k < P; ++k) hp(k) = par[k];
  for (int k = 0; k < 4; ++k) hw(w_sz + k) = guard_value;
  Kokkos::deep_copy(par_v, hp);
  Kokkos::deep_copy(work, hw);

  Kokkos::parallel_for(
      "mv_unit_expected_info", 1, KOKKOS_LAMBDA(int) {
        ld::mv_unit_expected_info(law, par_v.data(), I_v.data(), work.data());
      });
  Kokkos::fence();

  auto hI = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), I_v);
  Kokkos::deep_copy(hw, work);
  for (int k = 0; k < 4; ++k) {
    CHECK_MESSAGE(hw(w_sz + k) == guard_value, std::string(label) << " expected_info workspace guard overwritten");
  }

  for (int p = 0; p < P; ++p) {
    for (int q2 = 0; q2 < P; ++q2) {
      CHECK(std::isfinite(hI(p * P + q2)));
      CHECK(hI(p * P + q2) == hI(q2 * P + p));
    }
  }

  if (is_gaussian) {
    double L[d][d] = {};
    for (int i = 0; i < d; ++i) {
      for (int j = 0; j < i; ++j) L[i][j] = th[i * (i + 1) / 2 + j];
      L[i][i] = std::exp(th[i * (i + 1) / 2 + i]);
    }
    double W[d][d] = {};
    if (is_prec) {
      for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
          double s = 0.0;
          for (int k = 0; k < d; ++k) s += L[i][k] * L[j][k];
          W[i][j] = s;
        }
      }
    } else {
      double G[d][d] = {};
      for (int i = 0; i < d; ++i) {
        G[i][i] = 1.0 / L[i][i];
        for (int j = 0; j < i; ++j) {
          double s = 0.0;
          for (int k = j; k < i; ++k) s += L[i][k] * G[k][j];
          G[i][j] = -G[i][i] * s;
        }
      }
      for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
          double s = 0.0;
          for (int k = 0; k < d; ++k) s += G[k][i] * G[k][j];
          W[i][j] = s;
        }
      }
    }
    double max_w = 0.0, max_err = 0.0;
    for (int i = 0; i < d; ++i) {
      for (int j = 0; j < d; ++j) {
        max_w = std::fmax(max_w, std::fabs(W[i][j]));
        max_err = std::fmax(max_err, std::fabs(hI(i * P + j) - W[i][j]));
      }
    }
    CHECK_MESSAGE(max_err <= 1e-13 * max_w, std::string(label) << " (mu, mu) info error: " << max_err / max_w);
  }
}

template <class Distrib>
double expected_info_error(const Distrib& law, const std::vector<double>& par, const std::vector<double>& y_star,
                           bool& guard_ok) {
  const ld::mv_unit_kernel<Distrib> kern(law);
  const int d = law.dim();
  const int P = kern.param_size();
  const int w_info_sz = ld::mv_unit_expected_info_scratch_size(law);
  const int w_kern_sz = kern.scratch_size(2, 0);

  Kokkos::View<double*, Kokkos::LayoutRight> par_v("par", P);
  Kokkos::View<double*, Kokkos::LayoutRight> y_v("y_star", d);
  Kokkos::View<double*, Kokkos::LayoutRight> I_v("I", P * P);
  Kokkos::View<double*, Kokkos::LayoutRight> H_v("H", P * P);
  Kokkos::View<double*, Kokkos::LayoutRight> work_info("work_info", w_info_sz + 4);
  Kokkos::View<double*, Kokkos::LayoutRight> work_kern("work_kern", w_kern_sz + 4);

  auto hp = Kokkos::create_mirror_view(par_v);
  auto hy = Kokkos::create_mirror_view(y_v);
  auto hwi = Kokkos::create_mirror_view(work_info);
  auto hwk = Kokkos::create_mirror_view(work_kern);
  for (int k = 0; k < P; ++k) hp(k) = par[k];
  for (int k = 0; k < d; ++k) hy(k) = y_star[k];
  for (int k = 0; k < 4; ++k) {
    hwi(w_info_sz + k) = guard_value;
    hwk(w_kern_sz + k) = guard_value;
  }
  Kokkos::deep_copy(par_v, hp);
  Kokkos::deep_copy(y_v, hy);
  Kokkos::deep_copy(work_info, hwi);
  Kokkos::deep_copy(work_kern, hwk);

  Kokkos::parallel_for(
      "mv_unit_expected_info_error", 1, KOKKOS_LAMBDA(int) {
        ld::mv_unit_expected_info(law, par_v.data(), I_v.data(), work_info.data());
        auto u = kern.prepare(y_v.data(), par_v.data(), 2, 0, work_kern.data());
        kern.d2(u, H_v.data());
      });
  Kokkos::fence();

  auto hI = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), I_v);
  auto hH = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), H_v);
  Kokkos::deep_copy(hwi, work_info);
  Kokkos::deep_copy(hwk, work_kern);

  guard_ok = true;
  for (int k = 0; k < 4; ++k) {
    if (hwi(w_info_sz + k) != guard_value || hwk(w_kern_sz + k) != guard_value) guard_ok = false;
  }

  std::vector<double> neg_H(std::size_t(P) * P);
  for (int k = 0; k < P * P; ++k) neg_H[k] = -hH(k);
  return normwise_ulp(hI.data(), neg_H.data(), P * P);
}

}  // namespace mv_unit_test
