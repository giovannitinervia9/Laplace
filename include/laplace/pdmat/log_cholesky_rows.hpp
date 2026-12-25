// The log-Cholesky vector lambda of a free correlation matrix and its derivatives, one table for
// each row of the Cholesky factor. Row a of the factor of partial_corr depends on its own a
// parameters u_a0, ..., u_a(a-1) only:
//   lambda_ac = tanh(u_ac) prod_{l<c} sech(u_al)  (c < a),
//   lambda_aa = log L_aa = -sum_l log cosh(u_al),
// so the derivatives that mix two rows, which are zero, are not stored. An off-diagonal
// derivative is the product of the derivatives of its factors; one of lambda_aa is zero unless
// all its indices are equal, and then it is -tanh^(K-1)(u_al).
#pragma once

#include <laplace/bijector/partial_corr.hpp>
#include <laplace/pdmat/log_cholesky_map.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <climits>

namespace laplace::pdmat {

/// \ingroup pdmat
/// \brief Smallest dimension at which the unit kernels keep one table for each row of the Cholesky
/// factor of `S`; `INT_MAX` where the rows share parameters.
template <class S>
inline constexpr int log_cholesky_rows_from = INT_MAX;
// Measured on gcc, one thread: from 4 components on the rows are as fast as the whole table or faster.
template <>
inline constexpr int log_cholesky_rows_from<unstructured_corr_pdmat> = 4;

namespace detail_log_cholesky_rows {

// Doubles of the table of row a: orders 1 to order, a + 1 entries for each sorted tuple.
LAPLACE_HD int table_size(int a, int order) {
  int s = 0;
  for (int K = 1; K <= order; ++K) s += tuple_count(a, K);
  return (a + 1) * s;
}

// Derivatives of order K of row a, entry [rank * (a + 1) + c]. t and s hold the derivatives of
// order k = 0..4 of tanh and sech at u_al, entry [5 l + k].
template <int K>
LAPLACE_HD void fill_order(int a, const double* t, const double* s, double* out) {
  int idx[K] = {};
  const int n = tuple_count(a, K);
  for (int rank = 0; rank < n; ++rank, out += a + 1) {
    double left = 1.0;  // product of the factors of the columns before c
    int seen = 0;       // indices of the tuple up to c
    for (int c = 0; c < a; ++c) {
      int k = 0;
      while (seen + k < K && idx[seen + k] == c) ++k;
      seen += k;
      out[c] = seen == K ? left * t[5 * c + k] : 0.0;
      left *= s[5 * c + k];
    }
    out[a] = idx[0] == idx[K - 1] ? -t[5 * idx[0] + K - 1] : 0.0;
    int j = K - 1;
    while (j > 0 && idx[j] == a - 1) --j;
    const int next = idx[j] + 1;
    for (; j < K; ++j) idx[j] = next;
  }
}

// lambda (packed) in table, then the tables of the rows 0 to d - 1. w: 10 d doubles.
LAPLACE_HD void fill(int d, const double* u, int order, double* table, double* w) {
  double* const t = w;
  double* const s = w + 5 * d;
  double* rows = table + packed_size(d);
  for (int a = 0; a < d; ++a) {
    double left = 1.0;
    double log_diagonal = 0.0;
    for (int l = 0; l < a; ++l) {
      const double x = u[a * (a - 1) / 2 + l];
      for (int k = 0; k <= order; ++k) {
        t[5 * l + k] = bijector::detail_coupled::tanh_d(k, x);
        s[5 * l + k] = bijector::detail_coupled::sech_d(k, x);
      }
      table[packed_index(a, l)] = left * t[5 * l];
      left *= s[5 * l];
      log_diagonal -= bijector::detail_scalar::log_cosh(x);
    }
    table[packed_index(a, a)] = log_diagonal;
    double* out = rows;
    if (order >= 1) fill_order<1>(a, t, s, out);
    if (order >= 2) fill_order<2>(a, t, s, out += (a + 1) * tuple_count(a, 1));
    if (order >= 3) fill_order<3>(a, t, s, out += (a + 1) * tuple_count(a, 2));
    if (order >= 4) fill_order<4>(a, t, s, out += (a + 1) * tuple_count(a, 3));
    rows += table_size(a, order);
  }
}

}  // namespace detail_log_cholesky_rows

}  // namespace laplace::pdmat
