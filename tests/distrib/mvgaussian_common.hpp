// Shared by test_mvgaussian.cpp and its structure units test_mvgaussian_s<k>.cpp: the device evaluation of a
// case, compiled once per structure.
#pragma once

#include <doctest/doctest.h>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/mvgaussian2.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/compound_symmetry.hpp>
#include <laplace/pdmat/diagonal.hpp>
#include <laplace/pdmat/factor_analytic.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/pdmat/unstructured.hpp>
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace mvgaussian_test {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
using log_chol = lp::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;
using matrix_log = lp::unstructured_pdmat<laplace::bijector::matrix_log_bijector>;
using scaled_ar1 = lp::unit_diagonal_scaled_pdmat<lp::ar1_pdmat>;

constexpr int max_d = 6, max_q = 16, max_out = 21;  // packed_size(6)

// the block (A, K) of D at (theta, y, mu) into out (zeroed when false); A = -1
// is the expected information in theta at the pair ab
template <class D, int A, int K>
KOKKOS_INLINE_FUNCTION bool block_ak(const D& g, const typename D::state_type& st, const double* y, const double* mu,
                                     const int* idx, const int* ab, double* out, double* w) {
  if constexpr (A < 0) return g.template expected_info_dk<K>(st, ld::theta_slot, ld::theta_slot, ab, nullptr, idx, out, w);
  else return g.template logpdf_dk<K, A>(st, y, mu, idx, out, w);
}
template <class D, int A>
KOKKOS_INLINE_FUNCTION bool block_a(const D& g, const typename D::state_type& st, int K, const double* y,
                                    const double* mu, const int* idx, const int* ab, double* out, double* w) {
  switch (K) {
    case 0: return block_ak<D, A, 0>(g, st, y, mu, idx, ab, out, w);
    case 1: return block_ak<D, A, 1>(g, st, y, mu, idx, ab, out, w);
    case 2: return block_ak<D, A, 2>(g, st, y, mu, idx, ab, out, w);
    case 3: return block_ak<D, A, 3>(g, st, y, mu, idx, ab, out, w);
    case 4: return block_ak<D, A, 4>(g, st, y, mu, idx, ab, out, w);
    case 5:
      if constexpr (A >= 0 && A <= 1) return block_ak<D, A, 5>(g, st, y, mu, idx, ab, out, w);
      break;
    case 6:
      if constexpr (A == 0) return block_ak<D, A, 6>(g, st, y, mu, idx, ab, out, w);
      break;
  }
  return false;
}
template <class D>
KOKKOS_INLINE_FUNCTION void eval_d(const D& g, int A, int K, const double* th, const double* y, const double* mu,
                                   const int* idx, const int* ab, double* out, double* w, bool table) {
  for (int k = 0; k < max_out; ++k) out[k] = 0.0;
  auto st = g.theta_state(th, w);
  double* ws = w + g.state_size();
  if (table && K >= 1) {
    // the theta table of order K after the scratch, filled entry by entry
    const int sc = g.scratch_size() > g.info_scratch_size() ? g.scratch_size() : g.info_scratch_size();
    double* tab = ws + sc;
    for (int e = 0; e < g.theta_table_entries(K); ++e) g.fill_theta_table_entry(st, K, e, tab, ws);
    st = g.with_theta_table(st, K, tab);
  }
  switch (A) {
    case -1: block_a<D, -1>(g, st, K, y, mu, idx, ab, out, ws); break;
    case 0: block_a<D, 0>(g, st, K, y, mu, idx, ab, out, ws); break;
    case 1: block_a<D, 1>(g, st, K, y, mu, idx, ab, out, ws); break;
    default: block_a<D, 2>(g, st, K, y, mu, idx, ab, out, ws); break;
  }
}
template <class S>
KOKKOS_INLINE_FUNCTION void eval_s(const S& s, int param, int A, int K, const double* th, const double* y,
                                   const double* mu, const int* idx, const int* ab, double* out, double* w,
                                   bool table) {
  if (param == 1) eval_d(ld::mvgaussian1_distrib<S>(s), A, K, th, y, mu, idx, ab, out, w, table);
  else eval_d(ld::mvgaussian2_distrib<S>(s), A, K, th, y, mu, idx, ab, out, w, table);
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
    case 5: if constexpr (SI < 0 || SI == 5) eval_s(lp::factor_analytic_pdmat(d, 1), param, A, K, th, y, mu, idx, ab, out, w, table); break;
    case 6: if constexpr (SI < 0 || SI == 6) eval_s(matrix_log(d), param, A, K, th, y, mu, idx, ab, out, w, table); break;
  }
}

struct DeviceCases {
  Kokkos::View<int* [7]> meta;
  Kokkos::View<double* [max_q]> theta;
  Kokkos::View<double* [max_d]> y, mu;
  Kokkos::View<int* [6]> idx;
  int work = 0;
};

// the cases of structure SI only (SI = the structure); one unit per structure,
// test_mvgaussian_s<SI>.cpp, so that each device entry stays small
template <int SI>
void evaluate_structure(const DeviceCases& dc, Kokkos::View<double* [max_out]> val, Kokkos::View<double* [max_out]> fd, double sign, bool swap, bool table) {
  const int n = int(dc.meta.extent(0));
  Kokkos::View<double**, Kokkos::LayoutRight> work("work", n, dc.work);
  auto meta = dc.meta;
  auto theta = dc.theta;
  auto ys = dc.y;
  auto mus = dc.mu;
  auto idxs = dc.idx;
  Kokkos::parallel_for(
      "mvgaussian_cases", n, KOKKOS_LAMBDA(int g) {
        if (meta(g, 1) != SI) return;  // the rows of the other structures
        const int param = swap ? 3 - meta(g, 0) : meta(g, 0), s = meta(g, 1), d = meta(g, 2), A = meta(g, 3),
                  K = meta(g, 4);
        const int ab[2] = {meta(g, 5), meta(g, 6)};
        double th[max_q], y[max_d], mu[max_d], a[max_out], b[max_out];
        int idx[6];
        for (int k = 0; k < max_q; ++k) th[k] = sign * theta(g, k);
        for (int k = 0; k < max_d; ++k) y[k] = ys(g, k), mu[k] = mus(g, k);
        for (int k = 0; k < 6; ++k) idx[k] = idxs(g, k);
        double* w = &work(g, 0);
        eval_any<SI>(s, d, param, A, K, th, y, mu, idx, ab, a, w, table && K <= 3);
        for (int k = 0; k < max_out; ++k) val(g, k) = a[k];
        if (K == 0 || table) return;
        const int j = idx[K - 1];
        const double x = th[j], h = 1e-5 * (x < 1.0 && x > -1.0 ? 1.0 : (x < 0 ? -x : x));
        th[j] = x + h;
        eval_any<SI>(s, d, param, A, K - 1, th, y, mu, idx, ab, a, w);
        th[j] = x - h;
        eval_any<SI>(s, d, param, A, K - 1, th, y, mu, idx, ab, b, w);
        for (int k = 0; k < max_out; ++k) fd(g, k) = (a[k] - b[k]) / (2.0 * h);
      });
}

extern template void evaluate_structure<0>(const DeviceCases& dc, Kokkos::View<double* [max_out]> val, Kokkos::View<double* [max_out]> fd, double sign, bool swap, bool table);
extern template void evaluate_structure<1>(const DeviceCases& dc, Kokkos::View<double* [max_out]> val, Kokkos::View<double* [max_out]> fd, double sign, bool swap, bool table);
extern template void evaluate_structure<2>(const DeviceCases& dc, Kokkos::View<double* [max_out]> val, Kokkos::View<double* [max_out]> fd, double sign, bool swap, bool table);
extern template void evaluate_structure<3>(const DeviceCases& dc, Kokkos::View<double* [max_out]> val, Kokkos::View<double* [max_out]> fd, double sign, bool swap, bool table);
extern template void evaluate_structure<4>(const DeviceCases& dc, Kokkos::View<double* [max_out]> val, Kokkos::View<double* [max_out]> fd, double sign, bool swap, bool table);
extern template void evaluate_structure<5>(const DeviceCases& dc, Kokkos::View<double* [max_out]> val, Kokkos::View<double* [max_out]> fd, double sign, bool swap, bool table);
extern template void evaluate_structure<6>(const DeviceCases& dc, Kokkos::View<double* [max_out]> val, Kokkos::View<double* [max_out]> fd, double sign, bool swap, bool table);

}  // namespace mvgaussian_test
