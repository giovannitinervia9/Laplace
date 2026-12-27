// log_cholesky_map<S>: maps the q parameters eta of a positive definite matrix
// structure S (dimension d) to the m = d(d+1)/2 log-Cholesky coordinates lambda
// of its lower-triangular Cholesky factor L (M(eta) = L L', L_ii > 0):
//
//   lambda[packed_index(i, j)] = L_ij       (i > j),
//   lambda[packed_index(i, i)] = log L_ii   (i = j),
//
// together with all partial derivatives of lambda up to order 4 along sorted
// tuples of parameter indices in lexicographic order.
//
// Step A fills the raw derivatives of L:
//   - when S::closed_factor is true, directly from S::cholesky and S::cholesky_dk<K>;
//   - otherwise, from S::matrix and S::matrix_dk<K> by differentiating L L' = M:
//       B = M_K - sum_{0 < A < 2^K - 1} L_A L_{A^c}',
//       X = Y B Y'  (Y = L^-1),
//       Phi = lower triangle of X with half its diagonal,
//       L_K = L Phi.
//
// Step B converts the diagonal entries in place from highest order down to 0.
// With a_T = (d^T L_ii) / L_ii for each subtuple T:
//   order 1: a_1
//   order 2: a_12 - a_1 a_2
//   order 3: a_123 - (a_12 a_3 + a_13 a_2 + a_23 a_1) + 2 a_1 a_2 a_3
//   order 4: a_1234 - (a_123 a_4 + a_124 a_3 + a_134 a_2 + a_234 a_1)
//            - (a_12 a_34 + a_13 a_24 + a_14 a_23)
//            + 2 (a_12 a_3 a_4 + a_13 a_2 a_4 + a_14 a_2 a_3
//                 + a_23 a_1 a_4 + a_24 a_1 a_3 + a_34 a_1 a_2)
//            - 6 a_1 a_2 a_3 a_4
//   order 0: log L_ii.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/pdmat/core.hpp>

#include <Kokkos_Core.hpp>

namespace laplace::pdmat {

/**
 * \ingroup pdmat
 * \brief Number of non-decreasing \f$K\f$-tuples with entries in \f$\{0, \dots, n - 1\}\f$.
 *
 * Returns \f$\binom{n + K - 1}{K}\f$ for \f$K \ge 0\f$ (\f$1\f$ for \f$K = 0\f$, \f$0\f$ for \f$n = 0\f$ and \f$K > 0\f$).
 *
 * \param n Alphabet size (\f$n \ge 0\f$).
 * \param K Tuple length (\f$K \ge 0\f$).
 * \return Number of sorted \f$K\f$-tuples.
 */
LAPLACE_HD constexpr int tuple_count(int n, int K) {
  if (K < 0) return 0;
  if (K == 0) return 1;
  if (n <= 0) return 0;
  long long r = 1;
  for (int i = 1; i <= K; ++i) r = r * (n + i - 1) / i;
  return static_cast<int>(r);
}

/**
 * \ingroup pdmat
 * \brief Lexicographic rank of a sorted \f$K\f$-tuple \f$0 \le t_0 \le \dots \le t_{K-1} < n\f$.
 *
 * \param n Alphabet size (\f$n \ge 0\f$).
 * \param K Tuple length (\f$K \ge 0\f$).
 * \param t Pointer to \f$K\f$ non-decreasing indices in \f$[0, n)\f$.
 * \return 0-based position in lexicographic order.
 */
LAPLACE_HD int sorted_tuple_rank(int n, int K, const int* t) {
  int pos = 0;
  int prev = 0;
  for (int r = 0; r < K; ++r) {
    for (int v = prev; v < t[r]; ++v) pos += tuple_count(n - v, K - 1 - r);
    prev = t[r];
  }
  return pos;
}

namespace detail_log_cholesky_map {

LAPLACE_HD void packed_cholesky_in_place(int d, double* a) {
  for (int i = 0; i < d; ++i) {
    for (int j = 0; j <= i; ++j) {
      double s = a[packed_index(i, j)];
      for (int k = 0; k < j; ++k) s -= a[packed_index(i, k)] * a[packed_index(j, k)];
      a[packed_index(i, j)] = (i == j) ? Kokkos::sqrt(s) : s / a[packed_index(j, j)];
    }
  }
}

template <int K, pdmat_structure S>
LAPLACE_HD void fill_entry(const S& structure, const double* eta, const int (&idx)[K], const int* off_k,
                           const double* table, const double* Y, double* out, double* w) {
  const int d = structure.dim;
  const int m = packed_size(d);
  if constexpr (S::closed_factor) {
    (void)off_k;
    (void)table;
    (void)Y;
    if (!structure.template cholesky_dk<K>(eta, idx, out, w)) detail_pdmat::fill_zero(out, m);
  } else {
    const int q = structure.n_params();
    const int dd = d * d;
    double* B = w + dd;
    double* T = B + m;
    double* X = T + dd;
    double* ws = X + dd;
    if (!structure.template matrix_dk<K>(eta, idx, B, ws)) detail_pdmat::fill_zero(B, m);

    constexpr int full_mask = (1 << K) - 1;
    for (int mask = 1; mask < full_mask; ++mask) {
      int subA[K];
      int subC[K];
      int kA = 0;
      int kC = 0;
      for (int r = 0; r < K; ++r) {
        if (mask & (1 << r)) {
          subA[kA++] = idx[r];
        } else {
          subC[kC++] = idx[r];
        }
      }
      const double* LA = table + off_k[kA] + sorted_tuple_rank(q, kA, subA) * m;
      const double* LC = table + off_k[kC] + sorted_tuple_rank(q, kC, subC) * m;
      for (int i = 0; i < d; ++i) {
        for (int j = 0; j <= i; ++j) {
          double s = 0.0;
          for (int k = 0; k <= j; ++k) s += LA[packed_index(i, k)] * LC[packed_index(j, k)];
          B[packed_index(i, j)] -= s;
        }
      }
    }

    // T = Y B (full d x d), with Y lower triangular and B packed symmetric.
    for (int i = 0; i < d; ++i) {
      for (int j = 0; j < d; ++j) {
        double s = 0.0;
        for (int k = 0; k <= i; ++k) {
          const double bkj = (k >= j) ? B[packed_index(k, j)] : B[packed_index(j, k)];
          s += Y[i * d + k] * bkj;
        }
        T[i * d + j] = s;
      }
    }

    // Phi = lower triangle of X = T Y' with half its diagonal, stored in X.
    for (int i = 0; i < d; ++i) {
      for (int j = 0; j <= i; ++j) {
        double s = 0.0;
        for (int k = 0; k <= j; ++k) s += T[i * d + k] * Y[j * d + k];
        X[i * d + j] = (i == j) ? 0.5 * s : s;
      }
    }

    // L_K = L Phi (lower-triangular product), written packed to out.
    const double* L0 = table;
    for (int i = 0; i < d; ++i) {
      for (int j = 0; j <= i; ++j) {
        double s = 0.0;
        for (int k = j; k <= i; ++k) s += L0[packed_index(i, k)] * X[k * d + j];
        out[packed_index(i, j)] = s;
      }
    }
  }
}

template <int K, pdmat_structure S>
LAPLACE_HD void fill_order(const S& structure, const double* eta, const int* off_k, double* table, const double* Y,
                           double* w) {
  const int m = packed_size(structure.dim);
  const int q = structure.n_params();
  double* dst = table + off_k[K];
  int rank = 0;
  if constexpr (K == 1) {
    for (int i0 = 0; i0 < q; ++i0, ++rank) {
      const int idx[1] = {i0};
      fill_entry<1>(structure, eta, idx, off_k, table, Y, dst + rank * m, w);
    }
  } else if constexpr (K == 2) {
    for (int i0 = 0; i0 < q; ++i0) {
      for (int i1 = i0; i1 < q; ++i1, ++rank) {
        const int idx[2] = {i0, i1};
        fill_entry<2>(structure, eta, idx, off_k, table, Y, dst + rank * m, w);
      }
    }
  } else if constexpr (K == 3) {
    for (int i0 = 0; i0 < q; ++i0) {
      for (int i1 = i0; i1 < q; ++i1) {
        for (int i2 = i1; i2 < q; ++i2, ++rank) {
          const int idx[3] = {i0, i1, i2};
          fill_entry<3>(structure, eta, idx, off_k, table, Y, dst + rank * m, w);
        }
      }
    }
  } else if constexpr (K == 4) {
    for (int i0 = 0; i0 < q; ++i0) {
      for (int i1 = i0; i1 < q; ++i1) {
        for (int i2 = i1; i2 < q; ++i2) {
          for (int i3 = i2; i3 < q; ++i3, ++rank) {
            const int idx[4] = {i0, i1, i2, i3};
            fill_entry<4>(structure, eta, idx, off_k, table, Y, dst + rank * m, w);
          }
        }
      }
    }
  }
}

LAPLACE_HD void log_diag_4(int d, int q, const int* off_k, double* table) {
  const int m = packed_size(d);
  int rank = 0;
  for (int i0 = 0; i0 < q; ++i0) {
    for (int i1 = i0; i1 < q; ++i1) {
      const int t01[2] = {i0, i1};
      const int r01 = sorted_tuple_rank(q, 2, t01);
      for (int i2 = i1; i2 < q; ++i2) {
        const int t02[2] = {i0, i2};
        const int t12[2] = {i1, i2};
        const int t012[3] = {i0, i1, i2};
        const int r02 = sorted_tuple_rank(q, 2, t02);
        const int r12 = sorted_tuple_rank(q, 2, t12);
        const int r012 = sorted_tuple_rank(q, 3, t012);
        for (int i3 = i2; i3 < q; ++i3, ++rank) {
          const int t03[2] = {i0, i3};
          const int t13[2] = {i1, i3};
          const int t23[2] = {i2, i3};
          const int t013[3] = {i0, i1, i3};
          const int t023[3] = {i0, i2, i3};
          const int t123[3] = {i1, i2, i3};
          const int r03 = sorted_tuple_rank(q, 2, t03);
          const int r13 = sorted_tuple_rank(q, 2, t13);
          const int r23 = sorted_tuple_rank(q, 2, t23);
          const int r013 = sorted_tuple_rank(q, 3, t013);
          const int r023 = sorted_tuple_rank(q, 3, t023);
          const int r123 = sorted_tuple_rank(q, 3, t123);
          for (int i = 0; i < d; ++i) {
            const int diag = packed_index(i, i);
            const double invL = 1.0 / table[diag];
            const double a1 = table[off_k[1] + i0 * m + diag] * invL;
            const double a2 = table[off_k[1] + i1 * m + diag] * invL;
            const double a3 = table[off_k[1] + i2 * m + diag] * invL;
            const double a4 = table[off_k[1] + i3 * m + diag] * invL;
            const double a12 = table[off_k[2] + r01 * m + diag] * invL;
            const double a13 = table[off_k[2] + r02 * m + diag] * invL;
            const double a14 = table[off_k[2] + r03 * m + diag] * invL;
            const double a23 = table[off_k[2] + r12 * m + diag] * invL;
            const double a24 = table[off_k[2] + r13 * m + diag] * invL;
            const double a34 = table[off_k[2] + r23 * m + diag] * invL;
            const double a123 = table[off_k[3] + r012 * m + diag] * invL;
            const double a124 = table[off_k[3] + r013 * m + diag] * invL;
            const double a134 = table[off_k[3] + r023 * m + diag] * invL;
            const double a234 = table[off_k[3] + r123 * m + diag] * invL;
            const double a1234 = table[off_k[4] + rank * m + diag] * invL;
            table[off_k[4] + rank * m + diag] =
                a1234 - (a123 * a4 + a124 * a3 + a134 * a2 + a234 * a1) - (a12 * a34 + a13 * a24 + a14 * a23) +
                2.0 * (a12 * a3 * a4 + a13 * a2 * a4 + a14 * a2 * a3 + a23 * a1 * a4 + a24 * a1 * a3 + a34 * a1 * a2) -
                6.0 * a1 * a2 * a3 * a4;
          }
        }
      }
    }
  }
}

LAPLACE_HD void log_diag_3(int d, int q, const int* off_k, double* table) {
  const int m = packed_size(d);
  int rank = 0;
  for (int i0 = 0; i0 < q; ++i0) {
    for (int i1 = i0; i1 < q; ++i1) {
      const int t01[2] = {i0, i1};
      const int r01 = sorted_tuple_rank(q, 2, t01);
      for (int i2 = i1; i2 < q; ++i2, ++rank) {
        const int t02[2] = {i0, i2};
        const int t12[2] = {i1, i2};
        const int r02 = sorted_tuple_rank(q, 2, t02);
        const int r12 = sorted_tuple_rank(q, 2, t12);
        for (int i = 0; i < d; ++i) {
          const int diag = packed_index(i, i);
          const double invL = 1.0 / table[diag];
          const double a1 = table[off_k[1] + i0 * m + diag] * invL;
          const double a2 = table[off_k[1] + i1 * m + diag] * invL;
          const double a3 = table[off_k[1] + i2 * m + diag] * invL;
          const double a12 = table[off_k[2] + r01 * m + diag] * invL;
          const double a13 = table[off_k[2] + r02 * m + diag] * invL;
          const double a23 = table[off_k[2] + r12 * m + diag] * invL;
          const double a123 = table[off_k[3] + rank * m + diag] * invL;
          table[off_k[3] + rank * m + diag] = a123 - (a12 * a3 + a13 * a2 + a23 * a1) + 2.0 * a1 * a2 * a3;
        }
      }
    }
  }
}

LAPLACE_HD void log_diag_2(int d, int q, const int* off_k, double* table) {
  const int m = packed_size(d);
  int rank = 0;
  for (int i0 = 0; i0 < q; ++i0) {
    for (int i1 = i0; i1 < q; ++i1, ++rank) {
      for (int i = 0; i < d; ++i) {
        const int diag = packed_index(i, i);
        const double invL = 1.0 / table[diag];
        const double a1 = table[off_k[1] + i0 * m + diag] * invL;
        const double a2 = table[off_k[1] + i1 * m + diag] * invL;
        const double a12 = table[off_k[2] + rank * m + diag] * invL;
        table[off_k[2] + rank * m + diag] = a12 - a1 * a2;
      }
    }
  }
}

LAPLACE_HD void log_diag_1(int d, int q, const int* off_k, double* table) {
  const int m = packed_size(d);
  for (int i0 = 0; i0 < q; ++i0) {
    for (int i = 0; i < d; ++i) {
      const int diag = packed_index(i, i);
      table[off_k[1] + i0 * m + diag] /= table[diag];
    }
  }
}

LAPLACE_HD void log_diag_0(int d, double* table) {
  for (int i = 0; i < d; ++i) {
    const int diag = packed_index(i, i);
    table[diag] = math::log(table[diag]);
  }
}

}  // namespace detail_log_cholesky_map

/**
 * \ingroup pdmat
 * \brief Map from a positive definite matrix structure's parameters to log-Cholesky coordinates and their derivatives up to order 4.
 *
 * Given a structure \c S of dimension \f$d\f$ with \f$q\f$ parameters \f$\eta\f$ producing \f$M(\eta) = L L^\top\f$
 * (\f$L\f$ lower triangular with positive diagonal), evaluates the \f$m = d(d+1)/2\f$ log-Cholesky coordinates
 * \f$\lambda_{\mathrm{packed\_index}(i,j)} = L_{ij}\f$ (\f$i > j\f$), \f$\lambda_{\mathrm{packed\_index}(i,i)} = \log L_{ii}\f$,
 * and their partial derivatives up to order 4.
 *
 * \tparam S Structured matrix type satisfying \ref pdmat_structure.
 */
template <pdmat_structure S>
struct log_cholesky_map {
  /// \brief Underlying positive definite matrix structure.
  S structure{};

  /// \brief Default constructor.
  log_cholesky_map() = default;
  /// \brief Construct from a matrix structure instance.
  LAPLACE_HD explicit log_cholesky_map(const S& s) : structure(s) {}

  /// \brief Number of log-Cholesky coordinates \f$m = d(d+1)/2\f$.
  LAPLACE_HD int rows() const { return packed_size(structure.dim); }

  /// \brief Number of structure parameters \f$q\f$.
  LAPLACE_HD int cols() const { return structure.n_params(); }

  /// \brief Starting offset in the derivative table for derivatives of order \p K.
  LAPLACE_HD int offset(int K) const {
    const int m = rows();
    const int q = cols();
    int s = 0;
    for (int k = 0; k < K; ++k) s += tuple_count(q, k);
    return m * s;
  }

  /// \brief Total number of doubles in the table covering orders \f$0 \dots \text{order}\f$.
  LAPLACE_HD int table_size(int order) const { return offset(order + 1); }

  /// \brief Number of caller scratch doubles required by `fill()`.
  LAPLACE_HD int scratch_size(int order) const {
    (void)order;
    const int d = structure.dim;
    return structure.scratch_size() + (S::closed_factor ? 0 : packed_size(d) + 3 * d * d);
  }

  /**
   * \brief Fill the table of \f$\lambda(\eta)\f$ and its derivatives up to \p order (0 to 4).
   *
   * Entry `table[offset(K) + rank * rows() + row]` holds the order-\f$K\f$ derivative of
   * \f$\lambda_{\text{row}}\f$ along the sorted \f$K\f$-tuple of lexicographic rank `rank`.
   *
   * \param eta Structure parameter array of length `cols()`.
   * \param order Highest derivative order to fill (\f$0 \le \text{order} \le 4\f$).
   * \param table Output buffer of at least `table_size(order)` doubles.
   * \param w Caller scratch buffer of at least `scratch_size(order)` doubles.
   */
  LAPLACE_HD void fill(const double* eta, int order, double* table, double* w) const {
    const int d = structure.dim;
    const int q = cols();
    const int off_k[5] = {offset(0), offset(1), offset(2), offset(3), offset(4)};

    // Step A: raw derivatives of the Cholesky factor L.
    double* Y = nullptr;
    if constexpr (S::closed_factor) {
      structure.cholesky(eta, table, w);
    } else {
      const int dd = d * d;
      const int m = packed_size(d);
      double* ws = w + m + 3 * dd;
      if constexpr (supplies_factor_value<S>) {
        structure.cholesky_factor(eta, table, ws);
      } else {
        structure.matrix(eta, table, ws);
        detail_log_cholesky_map::packed_cholesky_in_place(d, table);
      }
      if (order >= 1) {
        Y = w;
        detail_pdmat::lower_inverse(d, table, Y);
      }
    }

    if (order >= 1) detail_log_cholesky_map::fill_order<1>(structure, eta, off_k, table, Y, w);
    if (order >= 2) detail_log_cholesky_map::fill_order<2>(structure, eta, off_k, table, Y, w);
    if (order >= 3) detail_log_cholesky_map::fill_order<3>(structure, eta, off_k, table, Y, w);
    if (order >= 4) detail_log_cholesky_map::fill_order<4>(structure, eta, off_k, table, Y, w);

    // Step B: replace diagonal derivatives with derivatives of log L_ii, top down.
    if (order >= 4) detail_log_cholesky_map::log_diag_4(d, q, off_k, table);
    if (order >= 3) detail_log_cholesky_map::log_diag_3(d, q, off_k, table);
    if (order >= 2) detail_log_cholesky_map::log_diag_2(d, q, off_k, table);
    if (order >= 1) detail_log_cholesky_map::log_diag_1(d, q, off_k, table);
    detail_log_cholesky_map::log_diag_0(d, table);
  }
};

}  // namespace laplace::pdmat
