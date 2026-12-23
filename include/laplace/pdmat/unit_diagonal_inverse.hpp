// unit_diagonal_inverse_pdmat<C>: M = D C D with D = diag(d_0, ..., d_(p-1)),
// d_i = sqrt(v_i), v_i = (C^-1)_ii, and C a structure with unit diagonal
// (interface in core.hpp). Then M^-1 = D^-1 C^-1 D^-1 has unit diagonal: M is
// a precision matrix whose inverse is a correlation matrix, and M preserves the
// exact zeros of C.
//
// For order K >= 1 along a sorted tuple idx of K positions, v_i[S] is filled
// for every subset mask S from C.inverse (S empty) and C.inverse_dk<|S|> of
// the sorted sub-tuple, and d_i[S] is obtained by sqrt_solve. Then:
//   matrix:   M_ij[F] = leibniz(leibniz(d_i, d_j), C_ij)[F], diagonal v_i[F];
//   inverse:  M^-1_ij[F] from div_solve(C^-1_ij, leibniz(d_i, d_j)), diagonal
//             exact 1 at order 0 and exact 0 at every order >= 1;
//   cholesky: L_ij[F] = leibniz(d_i, L_C,ij)[F] (when C::closed_factor);
//   log_det:  log det C + sum_i log v_i, derivatives via log_subtuple.
#pragma once

#include <laplace/bijector/coupled.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/core.hpp>
#include <laplace/pdmat/detail/from_matrix.hpp>

namespace laplace::pdmat {

namespace detail_unit_diagonal_inverse {

enum class part { matrix, inverse, cholesky };

template <int B, class C>
LAPLACE_HD bool part_dk(const C& c, part q, const double* t, const int* sub, double* m, double* w) {
  int idx[B];
  for (int k = 0; k < B; ++k) idx[k] = sub[k];
  switch (q) {
    case part::matrix: return c.template matrix_dk<B>(t, idx, m, w);
    case part::inverse: return c.template inverse_dk<B>(t, idx, m, w);
    default:
      if constexpr (C::closed_factor) {
        return c.template cholesky_dk<B>(t, idx, m, w);
      } else {
        return false;
      }
  }
}

template <class C>
LAPLACE_HD bool part_runtime(const C& c, part q, int b, const double* t, const int* sub, double* m, double* w) {
  switch (b) {
    case 0:
      switch (q) {
        case part::matrix: c.matrix(t, m, w); return true;
        case part::inverse: c.inverse(t, m, w); return true;
        default:
          if constexpr (C::closed_factor) {
            c.cholesky(t, m, w);
            return true;
          } else {
            return false;
          }
      }
    case 1: return part_dk<1>(c, q, t, sub, m, w);
    case 2: return part_dk<2>(c, q, t, sub, m, w);
    case 3: return part_dk<3>(c, q, t, sub, m, w);
    case 4: return part_dk<4>(c, q, t, sub, m, w);
    case 5: return part_dk<5>(c, q, t, sub, m, w);
    default: return part_dk<6>(c, q, t, sub, m, w);
  }
}

}  // namespace detail_unit_diagonal_inverse

/**
 * \ingroup pdmat
 * \brief Structured positive definite matrix whose inverse has unit diagonal: \f$M = D C D\f$.
 *
 * Wraps an underlying unit-diagonal structure \f$C\f$ and forms \f$M = D C D\f$ where
 * \f$D = \operatorname{diag}(d_0, \dots, d_{p-1})\f$ with \f$d_i = \sqrt{v_i}\f$ and
 * \f$v_i = (C^{-1})_{ii}\f$. The inverse \f$M^{-1} = D^{-1} C^{-1} D^{-1}\f$ has unit diagonal,
 * making \f$M\f$ a precision matrix whose covariance is a correlation matrix while preserving
 * all zeros of \f$C\f$.
 *
 * \tparam C An underlying structure satisfying \ref pdmat_structure with \c unit_diagonal == \c true.
 *
 * \see pdmat, pdmat_orders, pdmat_structure
 */
template <pdmat_structure C>
  requires(C::unit_diagonal)
struct unit_diagonal_inverse_pdmat : pdmat_orders<unit_diagonal_inverse_pdmat<C>> {
  /// \brief Underlying structure with unit diagonal \f$C\f$.
  C unit_structure{};
  /// \brief Matrix dimension \f$p\f$, identical to that of \f$C\f$.
  int dim = 1;

  /// \brief Compile-time descriptor: \c false, diagonal entries of \f$M\f$ are \f$(C^{-1})_{ii}\f$.
  static constexpr bool unit_diagonal = false;
  /// \brief Compile-time descriptor: \c true, diagonal entries of \f$M^{-1}\f$ are identically 1.
  static constexpr bool unit_diagonal_inverse = true;
  /// \brief Compile-time descriptor: whether \f$C\f$ provides a closed-form inverse (\c C::closed_inverse).
  static constexpr bool closed_inverse = C::closed_inverse;
  /// \brief Compile-time descriptor: whether \f$C\f$ provides a closed-form Cholesky factor (\c C::closed_factor).
  static constexpr bool closed_factor = C::closed_factor;
  /// \brief Compile-time descriptor: \c false, this wrapper does not provide a density or log-Jacobian.
  static constexpr bool has_density = false;

  /**
   * \ingroup pdmat
   * \brief Default constructor initializing dimension to 1.
   */
  unit_diagonal_inverse_pdmat() = default;

  /**
   * \ingroup pdmat
   * \brief Constructs the wrapper from an underlying unit-diagonal structure \p c.
   * \param c Underlying structure with unit diagonal.
   */
  LAPLACE_HD explicit unit_diagonal_inverse_pdmat(const C& c) : unit_structure(c), dim(c.dim) {}

  /**
   * \ingroup pdmat
   * \brief Number of parameters \f$q\f$, identical to that of \f$C\f$.
   * \return Parameter count of \c unit_structure.
   */
  LAPLACE_HD int n_params() const { return unit_structure.n_params(); }

  /**
   * \ingroup pdmat
   * \brief Doubles of caller scratch buffer \c w required by any function of this structure.
   * \return Number of scratch doubles required.
   */
  LAPLACE_HD int scratch_size() const {
    const int np = packed_size(dim);
    return (np + 2 * dim + 2) * bijector::detail_coupled::max_masks + np + unit_structure.scratch_size();
  }

  /**
   * \ingroup pdmat
   * \brief Computes starting parameters \f$\theta\f$ from a target packed matrix \f$\hat{M}\f$.
   *
   * Host-only function. Forms the correlation matrix of \f$\hat{M}\f$ (which cancels the
   * diagonal scaling \f$D\f$) and passes it to \c unit_structure.params_from_matrix().
   *
   * \param m_hat Target symmetric \f$p \times p\f$ matrix in packed lower-triangular storage.
   * \param theta Output array of \c n_params() doubles inside the domain.
   * \see matrix(), pdmat
   */
  void params_from_matrix(const double* m_hat, double* theta) const {
    const auto r = detail_pdmat::correlation_of(dim, m_hat);
    unit_structure.params_from_matrix(r.data(), theta);
  }

  /**
   * \ingroup pdmat
   * \brief Evaluates the packed positive definite matrix \f$M(\theta) = D C D\f$.
   *
   * \param theta Array of \c n_params() parameters.
   * \param m Output buffer of at least \f$p(p + 1)/2\f$ doubles for packed lower triangle.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \see inverse(), cholesky(), log_det(), matrix_dk()
   */
  LAPLACE_HD void matrix(const double* theta, double* m, double* w) const {
    const int np = packed_size(dim);
    double* cinv = w;
    double* d = cinv + np;
    double* ws = d + dim;
    unit_structure.inverse(theta, cinv, ws);
    unit_structure.matrix(theta, m, ws);
    for (int i = 0; i < dim; ++i) d[i] = Kokkos::sqrt(cinv[packed_index(i, i)]);
    for (int i = 0; i < dim; ++i) {
      for (int j = 0; j < i; ++j) m[packed_index(i, j)] = d[i] * m[packed_index(i, j)] * d[j];
      m[packed_index(i, i)] = cinv[packed_index(i, i)];
    }
  }

  /**
   * \ingroup pdmat
   * \brief Evaluates the log-determinant \f$\log \det M(\theta) = \log \det C + \sum_i \log v_i\f$.
   *
   * \param theta Array of \c n_params() parameters.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return Log-determinant of \f$M(\theta)\f$.
   * \see matrix(), log_det_dk()
   */
  LAPLACE_HD double log_det(const double* theta, double* w) const {
    const int np = packed_size(dim);
    double* cinv = w;
    double* ws = cinv + np;
    unit_structure.inverse(theta, cinv, ws);
    double s = unit_structure.log_det(theta, ws);
    for (int i = 0; i < dim; ++i) s += detail_pdmat::m::log(cinv[packed_index(i, i)]);
    return s;
  }

  /**
   * \ingroup pdmat
   * \brief Evaluates the packed unit-diagonal inverse \f$M^{-1}(\theta) = D^{-1} C^{-1} D^{-1}\f$.
   *
   * \param theta Array of \c n_params() parameters.
   * \param m Output buffer of at least \f$p(p + 1)/2\f$ doubles for packed lower triangle.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \see matrix(), cholesky(), log_det(), inverse_dk()
   */
  LAPLACE_HD void inverse(const double* theta, double* m, double* w) const {
    double* d = w;
    double* ws = d + dim;
    unit_structure.inverse(theta, m, ws);
    for (int i = 0; i < dim; ++i) d[i] = Kokkos::sqrt(m[packed_index(i, i)]);
    for (int i = 0; i < dim; ++i) {
      for (int j = 0; j < i; ++j) m[packed_index(i, j)] = m[packed_index(i, j)] / (d[i] * d[j]);
      m[packed_index(i, i)] = 1.0;
    }
  }

  /**
   * \ingroup pdmat
   * \brief Evaluates the packed lower Cholesky factor \f$L(\theta) = D L_C\f$ (\c closed_factor only).
   *
   * \param theta Array of \c n_params() parameters.
   * \param l Output buffer of at least \f$p(p + 1)/2\f$ doubles for packed lower triangle.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \see matrix(), inverse(), log_det(), cholesky_dk()
   */
  LAPLACE_HD void cholesky(const double* theta, double* l, double* w) const
    requires(C::closed_factor)
  {
    const int np = packed_size(dim);
    double* cinv = w;
    double* ws = cinv + np;
    unit_structure.inverse(theta, cinv, ws);
    unit_structure.cholesky(theta, l, ws);
    for (int i = 0; i < dim; ++i) {
      const double di = Kokkos::sqrt(cinv[packed_index(i, i)]);
      for (int j = 0; j <= i; ++j) l[packed_index(i, j)] *= di;
    }
  }

  /**
   * \ingroup pdmat
   * \brief Partial derivative of \f$M(\theta)\f$ of order \f$K\f$.
   *
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param theta Array of \c n_params() parameters.
   * \param idx Sorted tuple of \f$K\f$ parameter indices.
   * \param m Output buffer of at least \f$p(p + 1)/2\f$ doubles for packed lower triangle.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return Always \c true.
   * \see matrix(), pdmat_orders::matrix_d1()
   */
  template <int K>
  LAPLACE_HD bool matrix_dk(const double* theta, const int (&idx)[K], double* m, double* w) const {
    namespace dc = bijector::detail_coupled;
    namespace du = detail_unit_diagonal_inverse;
    constexpr int NM = 1 << K, F = NM - 1, M = dc::max_masks;
    const int np = packed_size(dim);
    double* v = w;
    double* d = v + dim * M;
    double* A = d + dim * M;
    double* q = A + np * M;
    double* buf = q + 2 * M;
    double* ws = buf + np;
    fill_vd<K>(theta, idx, v, d, nullptr, buf, ws);
    fill_part<K>(du::part::matrix, theta, idx, A, buf, ws);
    for (int i = 0; i < dim; ++i) {
      for (int j = 0; j < i; ++j) {
        for (int S = 0; S < NM; ++S) q[S] = dc::leibniz(d + i * M, d + j * M, S);
        m[packed_index(i, j)] = dc::leibniz(q, A + packed_index(i, j) * M, F);
      }
      m[packed_index(i, i)] = v[i * M + F];
    }
    return true;
  }

  /**
   * \ingroup pdmat
   * \brief Partial derivative of \f$M^{-1}(\theta)\f$ of order \f$K\f$.
   *
   * Diagonal entries are identically \f$0.0\f$ for every \f$K \ge 1\f$.
   *
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param theta Array of \c n_params() parameters.
   * \param idx Sorted tuple of \f$K\f$ parameter indices.
   * \param m Output buffer of at least \f$p(p + 1)/2\f$ doubles for packed lower triangle.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return Always \c true.
   * \see inverse(), pdmat_orders::inverse_d1()
   */
  template <int K>
  LAPLACE_HD bool inverse_dk(const double* theta, const int (&idx)[K], double* m, double* w) const {
    namespace dc = bijector::detail_coupled;
    constexpr int NM = 1 << K, F = NM - 1, M = dc::max_masks;
    const int np = packed_size(dim);
    double* v = w;
    double* d = v + dim * M;
    double* A = d + dim * M;
    double* q = A + np * M;
    double* y = q + M;
    double* buf = y + M;
    double* ws = buf + np;
    fill_vd<K>(theta, idx, v, d, A, buf, ws);
    for (int i = 0; i < dim; ++i) {
      for (int j = 0; j < i; ++j) {
        for (int S = 0; S < NM; ++S) q[S] = dc::leibniz(d + i * M, d + j * M, S);
        const double* cij = A + packed_index(i, j) * M;
        for (int S = 0; S < NM; ++S) dc::div_solve(cij, q, y, S);
        m[packed_index(i, j)] = y[F];
      }
      m[packed_index(i, i)] = 0.0;
    }
    return true;
  }

  /**
   * \ingroup pdmat
   * \brief Partial derivative of the Cholesky factor \f$L(\theta)\f$ of order \f$K\f$ (\c closed_factor only).
   *
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param theta Array of \c n_params() parameters.
   * \param idx Sorted tuple of \f$K\f$ parameter indices.
   * \param l Output buffer of at least \f$p(p + 1)/2\f$ doubles for packed lower triangle.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return Always \c true.
   * \see cholesky(), pdmat_orders::cholesky_d1()
   */
  template <int K>
  LAPLACE_HD bool cholesky_dk(const double* theta, const int (&idx)[K], double* l, double* w) const
    requires(C::closed_factor)
  {
    namespace dc = bijector::detail_coupled;
    namespace du = detail_unit_diagonal_inverse;
    constexpr int F = (1 << K) - 1, M = dc::max_masks;
    const int np = packed_size(dim);
    double* v = w;
    double* d = v + dim * M;
    double* A = d + dim * M;
    double* buf = A + np * M + 2 * M;
    double* ws = buf + np;
    fill_vd<K>(theta, idx, v, d, nullptr, buf, ws);
    fill_part<K>(du::part::cholesky, theta, idx, A, buf, ws);
    for (int i = 0; i < dim; ++i)
      for (int j = 0; j <= i; ++j)
        l[packed_index(i, j)] = dc::leibniz(d + i * M, A + packed_index(i, j) * M, F);
    return true;
  }

  /**
   * \ingroup pdmat
   * \brief Partial derivative of \f$\log \det M(\theta)\f$ of order \f$K\f$.
   *
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param theta Array of \c n_params() parameters.
   * \param idx Sorted tuple of \f$K\f$ parameter indices.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return Value of the derivative.
   * \see log_det(), pdmat_orders::log_det_d1()
   */
  template <int K>
  LAPLACE_HD double log_det_dk(const double* theta, const int (&idx)[K], double* w) const {
    namespace dc = bijector::detail_coupled;
    constexpr int F = (1 << K) - 1, M = dc::max_masks;
    const int np = packed_size(dim);
    double* v = w;
    double* d = v + dim * M;
    double* q = d + dim * M + np * M;
    double* buf = q + 2 * M;
    double* ws = buf + np;
    fill_vd<K>(theta, idx, v, d, nullptr, buf, ws);
    double s = unit_structure.template log_det_dk<K>(theta, idx, ws);
    for (int i = 0; i < dim; ++i) {
      dc::log_subtuple<K>(v + i * M, q);
      s += q[F];
    }
    return s;
  }

 private:
  template <int K>
  LAPLACE_HD void fill_vd(const double* theta, const int (&idx)[K], double* v, double* d, double* cinv_all, double* buf,
                          double* ws) const {
    namespace dc = bijector::detail_coupled;
    namespace du = detail_unit_diagonal_inverse;
    constexpr int NM = 1 << K, M = dc::max_masks;
    const int np = packed_size(dim);
    for (int S = 0; S < NM; ++S) {
      int sub[K], k = 0;
      for (int q = 0; q < K; ++q)
        if (S & (1 << q)) sub[k++] = idx[q];
      const bool nz = du::part_runtime(unit_structure, du::part::inverse, k, theta, sub, buf, ws);
      for (int i = 0; i < dim; ++i) v[i * M + S] = nz ? buf[packed_index(i, i)] : 0.0;
      if (cinv_all != nullptr) {
        for (int e = 0; e < np; ++e) cinv_all[e * M + S] = nz ? buf[e] : 0.0;
      }
    }
    for (int i = 0; i < dim; ++i)
      for (int S = 0; S < NM; ++S) dc::sqrt_solve(v + i * M, d + i * M, S);
  }

  template <int K>
  LAPLACE_HD void fill_part(detail_unit_diagonal_inverse::part q, const double* theta, const int (&idx)[K], double* A,
                            double* buf, double* ws) const {
    namespace dc = bijector::detail_coupled;
    namespace du = detail_unit_diagonal_inverse;
    constexpr int NM = 1 << K, M = dc::max_masks;
    const int np = packed_size(dim);
    for (int S = 0; S < NM; ++S) {
      int sub[K], k = 0;
      for (int r = 0; r < K; ++r)
        if (S & (1 << r)) sub[k++] = idx[r];
      const bool nz = du::part_runtime(unit_structure, q, k, theta, sub, buf, ws);
      for (int e = 0; e < np; ++e) A[e * M + S] = nz ? buf[e] : 0.0;
    }
  }
};

static_assert(pdmat_structure<unit_diagonal_inverse_pdmat<ar1_pdmat>>);

}  // namespace laplace::pdmat
