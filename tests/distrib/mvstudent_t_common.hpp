// Shared by test_mvstudent_t.cpp and its structure units test_mvstudent_t_s<k>.cpp: the device evaluation of a
// case, compiled once per structure.
#pragma once

#include <doctest/doctest.h>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/distrib/mvstudent_t2.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/compound_symmetry.hpp>
#include <laplace/pdmat/diagonal.hpp>
#include <laplace/pdmat/factor_analytic.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/pdmat/unstructured.hpp>
#include <laplace/pdmat/weighted_sum.hpp>
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace mvstudent_t_test {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
using log_chol = lp::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;
using scaled_ar1 = lp::unit_diagonal_scaled_pdmat<lp::ar1_pdmat>;
using ws_t = lp::weighted_sum_psdmat;

constexpr int max_d = 4, max_q = 12, max_out = 84;  // C(4 + 6 - 1, 6)

// block A (-2: the (mu, mu) information, -1: the information in the rest at ab)
template <class D, int A, int K>
KOKKOS_INLINE_FUNCTION bool block_ak(const D& g, const typename D::state_type& st, const double* y, const double* mu,
                                     const int* idx, const int* ab, double* out, double* w) {
  if constexpr (A == -2) return g.template expected_info_dk<K>(st, 0, 0, ab, nullptr, idx, out, w);
  else if constexpr (A == -1) return g.template expected_info_dk<K>(st, ld::theta_slot, ld::theta_slot, ab, nullptr, idx, out, w);
  else return g.template logpdf_dk<K, A>(st, y, mu, idx, out, w);
}
template <class D, int A>
KOKKOS_INLINE_FUNCTION bool block_a(const D& g, const typename D::state_type& st, int K, const double* y,
                                    const double* mu, const int* idx, const int* ab, double* out, double* w) {
  switch (K) {
    case 0: return block_ak<D, A, 0>(g, st, y, mu, idx, ab, out, w);
    case 1: if constexpr (A <= 5) return block_ak<D, A, 1>(g, st, y, mu, idx, ab, out, w); break;
    case 2: if constexpr (A <= 4) return block_ak<D, A, 2>(g, st, y, mu, idx, ab, out, w); break;
    case 3: if constexpr (A <= 3) return block_ak<D, A, 3>(g, st, y, mu, idx, ab, out, w); break;
    case 4: if constexpr (A <= 2) return block_ak<D, A, 4>(g, st, y, mu, idx, ab, out, w); break;
    case 5: if constexpr (A >= 0 && A <= 1) return block_ak<D, A, 5>(g, st, y, mu, idx, ab, out, w); break;
    case 6: if constexpr (A == 0) return block_ak<D, A, 6>(g, st, y, mu, idx, ab, out, w); break;
  }
  return false;
}
template <class D>
KOKKOS_INLINE_FUNCTION void eval_d(const D& g, int A, int K, const double* th, const double* y, const double* mu,
                                   const int* idx, const int* ab, double* out, double* w, bool table) {
  for (int k = 0; k < max_out; ++k) out[k] = 0.0;
  auto st = g.theta_state(th, w);
  double* ws = w + g.state_size();
  if (table) {
    // the theta table of order 3 after the scratch
    const int sc = g.scratch_size() > g.info_scratch_size() ? g.scratch_size() : g.info_scratch_size();
    double* tab = ws + sc;
    for (int e = 0; e < g.theta_table_entries(3); ++e) g.fill_theta_table_entry(st, 3, e, tab, ws);
    st = g.with_theta_table(st, 3, tab);
  }
  switch (A) {
    case -2: block_a<D, -2>(g, st, K, y, mu, idx, ab, out, ws); break;
    case -1: block_a<D, -1>(g, st, K, y, mu, idx, ab, out, ws); break;
    case 0: block_a<D, 0>(g, st, K, y, mu, idx, ab, out, ws); break;
    case 1: block_a<D, 1>(g, st, K, y, mu, idx, ab, out, ws); break;
    case 2: block_a<D, 2>(g, st, K, y, mu, idx, ab, out, ws); break;
    case 3: block_a<D, 3>(g, st, K, y, mu, idx, ab, out, ws); break;
    case 4: block_a<D, 4>(g, st, K, y, mu, idx, ab, out, ws); break;
    case 5: block_a<D, 5>(g, st, K, y, mu, idx, ab, out, ws); break;
    default: block_a<D, 6>(g, st, K, y, mu, idx, ab, out, ws); break;
  }
}
template <class S>
KOKKOS_INLINE_FUNCTION void eval_s(const S& s, int param, int A, int K, const double* th, const double* y,
                                   const double* mu, const int* idx, const int* ab, double* out, double* w, bool table) {
  if (param == 1) eval_d(ld::mvstudent_t1_distrib<S>(s), A, K, th, y, mu, idx, ab, out, w, table);
  else eval_d(ld::mvstudent_t2_distrib<S>(s), A, K, th, y, mu, idx, ab, out, w, table);
}
template <int SI = -1>
KOKKOS_INLINE_FUNCTION void eval_any(int structure, int d, int param, int A, int K, const double* th, const double* y,
                                     const double* mu, const int* idx, const int* ab, double* out, double* w,
                                     bool table = false) {
  switch (structure) {
    case 0: if constexpr (SI < 0 || SI == 0) eval_s(lp::diagonal_pdmat(d), param, A, K, th, y, mu, idx, ab, out, w, table); break;
    case 1: if constexpr (SI < 0 || SI == 1) eval_s(lp::ar1_pdmat(d), param, A, K, th, y, mu, idx, ab, out, w, table); break;
    case 2: if constexpr (SI < 0 || SI == 2) eval_s(lp::compound_symmetry_pdmat(d), param, A, K, th, y, mu, idx, ab, out, w, table); break;
    case 3: if constexpr (SI < 0 || SI == 3) eval_s(log_chol(d), param, A, K, th, y, mu, idx, ab, out, w, table); break;
    case 4: if constexpr (SI < 0 || SI == 4) eval_s(scaled_ar1(lp::ar1_pdmat(d)), param, A, K, th, y, mu, idx, ab, out, w, table); break;
    default: if constexpr (SI < 0 || SI == 5) eval_s(lp::factor_analytic_pdmat(d, 1), param, A, K, th, y, mu, idx, ab, out, w, table); break;
  }
}

struct DeviceCases {
  Kokkos::View<int* [7]> meta;
  Kokkos::View<double* [max_q]> theta;
  Kokkos::View<double* [max_d]> y, mu;
  Kokkos::View<int* [6]> idx;
  int work = 0;
};

// the cases of structure SI only (SI = 5: every structure from 5 on); one unit per structure,
// test_mvstudent_t_s<SI>.cpp, so that each device entry stays small
template <int SI>
void evaluate_structure(const DeviceCases& dc, Kokkos::View<double* [max_out]> val, double theta_sign, bool swap, bool table) {
  const int n = int(dc.meta.extent(0));
  Kokkos::View<double**, Kokkos::LayoutRight> work("work", n, dc.work);
  auto meta = dc.meta;
  auto theta = dc.theta;
  auto ys = dc.y;
  auto mus = dc.mu;
  auto idxs = dc.idx;
  Kokkos::parallel_for(
      "mvstudent_t_cases", n, KOKKOS_LAMBDA(int g) {
        if (SI == 5 ? meta(g, 1) < 5 : meta(g, 1) != SI) return;  // the rows of the other structures
        const int param = swap ? 3 - meta(g, 0) : meta(g, 0), s = meta(g, 1), d = meta(g, 2), A = meta(g, 3),
                  K = meta(g, 4);
        const int ab[2] = {meta(g, 5), meta(g, 6)};
        const int q = s == 0 ? d : s == 1 || s == 2 ? 1 : s == 3 ? d * (d + 1) / 2 : s == 4 ? d + 1 : 2 * d;
        double th[max_q], y[max_d], mu[max_d], a[max_out];
        int idx[6];
        for (int k = 0; k < max_q; ++k) th[k] = k < q ? theta_sign * theta(g, k) : theta(g, k);
        for (int k = 0; k < max_d; ++k) y[k] = ys(g, k), mu[k] = mus(g, k);
        for (int k = 0; k < 6; ++k) idx[k] = idxs(g, k);
        eval_any<SI>(s, d, param, A, K, th, y, mu, idx, ab, a, &work(g, 0), table && K <= 3);
        for (int k = 0; k < max_out; ++k) val(g, k) = a[k];
      });
}

extern template void evaluate_structure<0>(const DeviceCases& dc, Kokkos::View<double* [max_out]> val, double theta_sign, bool swap, bool table);
extern template void evaluate_structure<1>(const DeviceCases& dc, Kokkos::View<double* [max_out]> val, double theta_sign, bool swap, bool table);
extern template void evaluate_structure<2>(const DeviceCases& dc, Kokkos::View<double* [max_out]> val, double theta_sign, bool swap, bool table);
extern template void evaluate_structure<3>(const DeviceCases& dc, Kokkos::View<double* [max_out]> val, double theta_sign, bool swap, bool table);
extern template void evaluate_structure<4>(const DeviceCases& dc, Kokkos::View<double* [max_out]> val, double theta_sign, bool swap, bool table);
extern template void evaluate_structure<5>(const DeviceCases& dc, Kokkos::View<double* [max_out]> val, double theta_sign, bool swap, bool table);

}  // namespace mvstudent_t_test
