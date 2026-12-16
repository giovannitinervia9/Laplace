// Matrix power F(A) = A^(-d) and its partial derivatives to order 6 for a
// symmetric positive definite p x p matrix A and any real exponent d
// (laplace::math).
//
// A is stored as its packed lower triangle a of length n = p(p + 1)/2, with
// a[i(i + 1)/2 + j] = A_ij for j <= i. Every output is a packed lower
// triangle. For partial derivatives along a sorted tuple idx of K packed
// coordinates (1 <= K <= 6), moving packed coordinate k = (i, j) moves A_ij
// and, when i != j, A_ji as well (the symmetric unit direction).
//
// Values (order 0) are computed via cyclic Jacobi eigendecomposition
// A = V diag(lambda) V^T and F(A) = V diag(lambda_i^(-d)) V^T.
//
// Derivatives use the truncated Taylor arithmetic in
// math/detail/matrix_taylor.hpp: A(e) = A + sum_v e_v E_v, X(e) = log A(e) by
// K Newton steps, and F(e) = exp(-d X(e)) by scaling and squaring; the
// derivative is the top coefficient of F(e) times g.factorials().
//
// A matrix with any non-finite entry or an eigenvalue <= 0 returns false and
// writes quiet NaN to every output entry, with no exception thrown. When
// d == 0, the functions return true and write the packed identity (value) or
// all zeros (derivatives) without running an eigendecomposition.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/math/detail/matrix_taylor.hpp>

#include <Kokkos_Core.hpp>

namespace laplace::math {

/**
 * \ingroup matrix_power
 * \brief Required caller scratch buffer size in doubles for \c matrix_power and \c matrix_power_dk.
 *
 * Sufficient for any derivative order \f$K \le 6\f$.
 *
 * \param p Matrix dimension (\f$p \ge 1\f$).
 * \return Number of doubles required by scratch buffer \c w.
 */
LAPLACE_HD int matrix_power_scratch(int p) {
  const int pp = p * p, N = detail_matrix_taylor::max_masks * pp;
  return 8 * N + 4 * pp + p;
}

namespace detail_matrix_taylor {

// Inverse of packed(i, j): recovers (i, j) with i >= j from packed index k.
LAPLACE_HD void unpack_packed(int k, int& i, int& j) {
  i = 0;
  while ((i + 1) * (i + 2) / 2 <= k) ++i;
  j = k - i * (i + 1) / 2;
}

// F(e) = A(e)^(-d) over g, written at F[0, g.size p^2); A is a whole element.
// Returns false (F all NaN) when block 0 of A has a non-finite entry or an
// eigenvalue <= 0. When d == 0: F = identity in block 0, zero elsewhere,
// returns true, nothing else computed.
// w: 6 g.size p^2 + 4 p^2 + p doubles: X = w, Y = w + N, then
// log_newton_element's and mat_exp's scratch at w + 2 N.
LAPLACE_HD bool power_element(int p, double d, const taylor_index& g, int K, const double* A, double* F,
                              double* w) {
  const int pp = p * p, N = g.size * pp;
  if (d == 0.0) {
    for (int i = 0; i < N; ++i) F[i] = 0.0;
    for (int i = 0; i < p; ++i) F[i * p + i] = 1.0;
    return true;
  }
  double* X = w;
  double* Y = w + N;
  bool ok = true;
  for (int i = 0; i < pp; ++i)
    if (!Kokkos::isfinite(A[i])) ok = false;
  if (ok) ok = log_newton_element(p, g, K, A, X, w + 2 * N);
  if (!ok) {
    const double qnan = Kokkos::Experimental::quiet_NaN_v<double>;
    for (int i = 0; i < N; ++i) F[i] = qnan;
    return false;
  }
  for (int i = 0; i < N; ++i) Y[i] = -d * X[i];
  mat_exp(p, g, K, Y, F, w + 2 * N);
  return true;
}

}  // namespace detail_matrix_taylor

/**
 * \ingroup matrix_power
 * \brief Evaluates the matrix power \f$F(A) = A^{-d}\f$ for a symmetric positive definite matrix \f$A\f$.
 *
 * Computes \f$A^{-d} = V \operatorname{diag}(\lambda_i^{-d}) V^\top\f$ via cyclic Jacobi
 * eigendecomposition. When \f$d = 0\f$, writes the packed identity without decomposing \f$A\f$.
 *
 * \param p Matrix dimension (\f$p \ge 1\f$).
 * \param d Real exponent \f$d\f$ (evaluates \f$A^{-d}\f$).
 * \param a Input packed lower triangle of \f$A\f$, length \f$p(p + 1)/2\f$.
 * \param out Output packed lower triangle of \f$A^{-d}\f$, length \f$p(p + 1)/2\f$.
 * \param w Caller scratch buffer of at least \c matrix_power_scratch(p) doubles.
 * \return \c true on success, or \c false (with \c out filled with quiet NaN) if \f$A\f$ has a
 *         non-finite entry or an eigenvalue \f$\le 0\f$.
 * \see matrix_power_dk(), matrix_power_scratch()
 */
LAPLACE_HD bool matrix_power(int p, double d, const double* a, double* out, double* w) {
  namespace dt = detail_matrix_taylor;
  const int n = p * (p + 1) / 2;
  if (d == 0.0) {
    for (int i = 0; i < p; ++i)
      for (int j = 0; j <= i; ++j) out[dt::packed(i, j)] = i == j ? 1.0 : 0.0;
    return true;
  }
  const int pp = p * p;
  double* M = w;
  double* V = w + pp;
  double* lam = w + 2 * pp;
  const double qnan = Kokkos::Experimental::quiet_NaN_v<double>;
  bool finite = true;
  for (int i = 0; i < p; ++i)
    for (int j = 0; j <= i; ++j) {
      const double v = a[dt::packed(i, j)];
      if (!Kokkos::isfinite(v)) finite = false;
      M[i * p + j] = M[j * p + i] = v;
    }
  if (!finite) {
    for (int k = 0; k < n; ++k) out[k] = qnan;
    return false;
  }
  dt::jacobi(p, M, V, lam);
  for (int i = 0; i < p; ++i)
    if (!Kokkos::isfinite(lam[i]) || !(lam[i] > 0.0)) {
      for (int k = 0; k < n; ++k) out[k] = qnan;
      return false;
    }
  dt::spectral(p, V, lam, [d](double x) { return Kokkos::pow(x, -d); }, out, true);
  return true;
}

/**
 * \ingroup matrix_power
 * \brief Evaluates the order-\f$K\f$ partial derivative of \f$F(A) = A^{-d}\f$ along packed coordinate tuple \c idx.
 *
 * Moves each packed coordinate \f$k = (i, j)\f$ along the symmetric unit direction (\f$A_{ij}\f$
 * and, when \f$i \ne j\f$, \f$A_{ji}\f$) in truncated Taylor arithmetic: computes
 * \f$X(\epsilon) = \log A(\epsilon)\f$ by \f$K\f$ Newton steps and then
 * \f$F(\epsilon) = \exp(-d X(\epsilon))\f$. When \f$d = 0\f$, writes zeros without decomposing \f$A\f$.
 *
 * \tparam K Derivative order (\f$1 \le K \le 6\f$).
 * \param p Matrix dimension (\f$p \ge 1\f$).
 * \param d Real exponent \f$d\f$ (evaluates derivatives of \f$A^{-d}\f$).
 * \param a Input packed lower triangle of \f$A\f$, length \f$p(p + 1)/2\f$.
 * \param idx Sorted tuple of \f$K\f$ packed coordinate indices in \f$[0, p(p + 1)/2)\f$.
 * \param out Output packed lower triangle of the derivative, length \f$p(p + 1)/2\f$.
 * \param w Caller scratch buffer of at least \c matrix_power_scratch(p) doubles.
 * \return \c true on success, or \c false (with \c out filled with quiet NaN) if \f$A\f$ has a
 *         non-finite entry or an eigenvalue \f$\le 0\f$.
 * \see matrix_power(), matrix_power_scratch()
 */
template <int K>
LAPLACE_HD bool matrix_power_dk(int p, double d, const double* a, const int (&idx)[K], double* out, double* w) {
  static_assert(K >= 1 && K <= 6);
  namespace dt = detail_matrix_taylor;
  dt::taylor_index g;
  g.from_tuple(idx);
  const int pp = p * p, N = g.size * pp;
  double* A = w;
  double* F = w + N;
  for (int i = 0; i < N; ++i) A[i] = 0.0;
  for (int i = 0; i < p; ++i)
    for (int j = 0; j <= i; ++j) A[i * p + j] = A[j * p + i] = a[dt::packed(i, j)];
  for (int v = 0; v < g.nv; ++v) {
    int i, j;
    dt::unpack_packed(g.coord[v], i, j);
    double* blk = A + g.radix[v] * pp;
    blk[i * p + j] += 1.0;
    if (i != j) blk[j * p + i] += 1.0;
  }
  const bool ok = dt::power_element(p, d, g, K, A, F, w + 2 * N);
  const double* top = F + (g.size - 1) * pp;
  const double fct = g.factorials();
  for (int i = 0; i < p; ++i)
    for (int j = 0; j <= i; ++j) out[dt::packed(i, j)] = top[i * p + j] * fct;
  return ok;
}

}  // namespace laplace::math
