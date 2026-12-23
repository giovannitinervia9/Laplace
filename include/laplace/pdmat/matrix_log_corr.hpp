// matrix_log_corr_pdmat: correlation matrix structure over
// matrix_log_corr_bijector (Archakov and Hansen, 2021, Econometrica 89;
// interface in core.hpp).
//
// theta is the strict lower triangle u of X = log M (q = p(p-1)/2).
//   matrix        M = exp(X), with exact unit diagonal
//   log_det       tr(X); derivatives are tr(top(X(e))) * factorials
//   inverse       M^-1 = exp(-X)
//   log_jacobian  b.inverse_log_jacobian(_dk)
//
// The parameterization commutes with any permutation of the variables.
#pragma once

#include <laplace/bijector/matrix_log_corr.hpp>
#include <laplace/pdmat/core.hpp>
#include <laplace/pdmat/detail/from_matrix.hpp>

#include <vector>

namespace laplace::pdmat {

/**
 * \ingroup pdmat
 * \brief Structured correlation matrix parameterized by the matrix logarithm correlation bijector.
 *
 * Maps \f$q = p(p-1)/2\f$ unconstrained parameters \f$\theta\f$ (the strict lower triangle of
 * \f$X = \log M\f$) to a \f$p \times p\f$ correlation matrix \f$M(\theta) = \exp X\f$ via
 * \ref laplace::bijector::matrix_log_corr_bijector "matrix_log_corr_bijector".
 *
 * Supplies exact closed-form \c inverse() (\f$\exp(-X)\f$), \c log_det() (\f$\operatorname{tr} X\f$),
 * and \c log_jacobian() in strict lower-triangular reference coordinates.
 *
 * \see pdmat, pdmat_orders, pdmat_structure, bijector::matrix_log_corr_bijector
 */
struct matrix_log_corr_pdmat : pdmat_orders<matrix_log_corr_pdmat> {
  /// \brief Matrix dimension \f$p\f$.
  int dim = 1;
  /// \brief Underlying coupled bijector.
  bijector::matrix_log_corr_bijector b{1};

  /// \brief Compile-time descriptor: \c true, diagonal entries are identically 1.
  static constexpr bool unit_diagonal = true;
  /// \brief Compile-time descriptor: \c true, exact closed-form inverse \f$\exp(-X)\f$ is implemented.
  static constexpr bool closed_inverse = true;
  /// \brief Compile-time descriptor: \c false, no closed-form Cholesky factor is supplied.
  static constexpr bool closed_factor = false;
  /// \brief Compile-time descriptor: \c true, the map is a bijection onto correlation matrices and supplies \c log_jacobian().
  static constexpr bool has_density = true;

  /**
   * \ingroup pdmat
   * \brief Default constructor initializing dimension to 1.
   */
  matrix_log_corr_pdmat() = default;

  /**
   * \ingroup pdmat
   * \brief Constructs a matrix-logarithm correlation structure of dimension \f$p\f$.
   * \param p Matrix dimension (\f$p \ge 1\f$).
   */
  LAPLACE_HD explicit matrix_log_corr_pdmat(int p) : dim(p), b(p) {}

  /**
   * \ingroup pdmat
   * \brief Number of unconstrained parameters \f$q = p(p-1)/2\f$.
   * \return Parameter count.
   */
  LAPLACE_HD int n_params() const { return b.free_size(); }

  /**
   * \ingroup pdmat
   * \brief Doubles of caller scratch buffer \c w required by any function of this structure.
   * \return Number of scratch doubles required.
   */
  LAPLACE_HD int scratch_size() const {
    return bijector::detail_coupled::max_masks * dim * dim + b.scratch_size();
  }

  /**
   * \ingroup pdmat
   * \brief Computes starting parameters \f$\theta\f$ from a target packed matrix \f$\hat{M}\f$.
   *
   * Host-only function. Forms the correlation matrix of \f$\hat{M}\f$, floors eigenvalues
   * (re-normalizing to unit diagonal if modified), and applies \c b.forward().
   *
   * \param m_hat Target symmetric \f$p \times p\f$ matrix in packed lower-triangular storage.
   * \param theta Output array of \c n_params() doubles inside the domain.
   * \see matrix(), pdmat
   */
  void params_from_matrix(const double* m_hat, double* theta) const {
    namespace dp = detail_pdmat;
    std::vector<double> v = dp::correlation_of(dim, m_hat);
    if (dp::floor_eigenvalues(dim, v.data())) v = dp::correlation_of(dim, v.data());
    std::vector<double> w(b.scratch_size());
    b.forward(v.data(), theta, w.data());
  }

  /**
   * \ingroup pdmat
   * \brief Evaluates the packed correlation matrix \f$M(\theta) = \exp X\f$.
   *
   * \param theta Array of \c n_params() unconstrained parameters.
   * \param m Output buffer of at least \f$p(p + 1)/2\f$ doubles for packed lower triangle.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \see inverse(), log_det(), matrix_dk()
   */
  LAPLACE_HD void matrix(const double* theta, double* m, double* w) const { b.inverse(theta, m, w); }

  /**
   * \ingroup pdmat
   * \brief Evaluates the log-determinant \f$\log \det M(\theta) = \operatorname{tr} X\f$.
   *
   * \param theta Array of \c n_params() unconstrained parameters.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return Log-determinant of \f$M(\theta)\f$.
   * \see matrix(), log_det_dk()
   */
  LAPLACE_HD double log_det(const double* theta, double* w) const {
    const int pp = dim * dim;
    double* X = w;
    b.log_matrix(theta, X, w + pp);
    double tr = 0.0;
    for (int i = 0; i < dim; ++i) tr += X[i * dim + i];
    return tr;
  }

  /**
   * \ingroup pdmat
   * \brief Evaluates the packed inverse matrix \f$M^{-1}(\theta) = \exp(-X)\f$.
   *
   * \param theta Array of \c n_params() unconstrained parameters.
   * \param m Output buffer of at least \f$p(p + 1)/2\f$ doubles for packed lower triangle.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \see matrix(), log_det(), inverse_dk()
   */
  LAPLACE_HD void inverse(const double* theta, double* m, double* w) const {
    if (dim == 1) {
      m[0] = 1.0;
      return;
    }
    namespace mt = laplace::math::detail_matrix_taylor;
    const int pp = dim * dim;
    double* X = w;
    b.log_matrix(theta, X, w + pp);
    for (int i = 0; i < pp; ++i) X[i] = -X[i];
    double* V = w + pp;
    double* lam = V + pp;
    mt::jacobi(dim, X, V, lam);
    mt::spectral(dim, V, lam, [](double z) { return laplace::math::exp(z); }, m, true);
  }

  /**
   * \ingroup pdmat
   * \brief Evaluates the log-Jacobian \f$\log|\det J|\f$ in strict lower-triangular reference coordinates.
   *
   * \param theta Array of \c n_params() unconstrained parameters.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return Log-Jacobian determinant.
   * \see log_jacobian_dk()
   */
  LAPLACE_HD double log_jacobian(const double* theta, double* w) const { return b.inverse_log_jacobian(theta, w); }

  /**
   * \ingroup pdmat
   * \brief Partial derivative of \f$M(\theta)\f$ of order \f$K\f$.
   *
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param theta Array of \c n_params() unconstrained parameters.
   * \param idx Sorted tuple of \f$K\f$ parameter indices.
   * \param m Output buffer of at least \f$p(p + 1)/2\f$ doubles for packed lower triangle.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return \c true if \f$p \ge 2\f$; \c false for \f$p = 1\f$.
   * \see matrix(), pdmat_orders::matrix_d1()
   */
  template <int K>
  LAPLACE_HD bool matrix_dk(const double* theta, const int (&idx)[K], double* m, double* w) const {
    return b.template inverse_dk<K>(theta, idx, m, w);
  }

  /**
   * \ingroup pdmat
   * \brief Partial derivative of \f$\log \det M(\theta)\f$ of order \f$K\f$.
   *
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param theta Array of \c n_params() unconstrained parameters.
   * \param idx Sorted tuple of \f$K\f$ parameter indices.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return Value of the derivative.
   * \see log_det(), pdmat_orders::log_det_d1()
   */
  template <int K>
  LAPLACE_HD double log_det_dk(const double* theta, const int (&idx)[K], double* w) const {
    if (dim == 1) return 0.0;
    bijector::matrix_log_corr_bijector::taylor_index g;
    const int pp = dim * dim;
    double* X = w;
    b.template log_element<K>(theta, idx, g, X, w + bijector::detail_coupled::max_masks * pp);
    const double* top = X + (g.size - 1) * pp;
    double tr = 0.0;
    for (int i = 0; i < dim; ++i) tr += top[i * dim + i];
    return tr * g.factorials();
  }

  /**
   * \ingroup pdmat
   * \brief Partial derivative of \f$M^{-1}(\theta) = \exp(-X)\f$ of order \f$K\f$.
   *
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param theta Array of \c n_params() unconstrained parameters.
   * \param idx Sorted tuple of \f$K\f$ parameter indices.
   * \param m Output buffer of at least \f$p(p + 1)/2\f$ doubles for packed lower triangle.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return \c true if \f$p \ge 2\f$; \c false for \f$p = 1\f$.
   * \see inverse(), pdmat_orders::inverse_d1()
   */
  template <int K>
  LAPLACE_HD bool inverse_dk(const double* theta, const int (&idx)[K], double* m, double* w) const {
    if (dim == 1) return false;
    namespace mt = laplace::math::detail_matrix_taylor;
    bijector::matrix_log_corr_bijector::taylor_index g;
    const int pp = dim * dim;
    double* X = w;
    b.template log_element<K>(theta, idx, g, X, w + bijector::detail_coupled::max_masks * pp);
    const int N = g.size * pp;
    for (int i = 0; i < N; ++i) X[i] = -X[i];
    double* E = w + N;
    double* we = E + N;
    mt::mat_exp(dim, g, K, X, E, we);
    const double* G = E + (g.size - 1) * pp;
    const double f = g.factorials();
    for (int i = 0; i < dim; ++i)
      for (int j = 0; j <= i; ++j) m[packed_index(i, j)] = G[i * dim + j] * f;
    return true;
  }

  /**
   * \ingroup pdmat
   * \brief Partial derivative of the log-Jacobian of order \f$K\f$.
   *
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param theta Array of \c n_params() unconstrained parameters.
   * \param idx Sorted tuple of \f$K\f$ parameter indices.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return Value of the derivative.
   * \see log_jacobian(), pdmat_orders::log_jacobian_d1()
   */
  template <int K>
  LAPLACE_HD double log_jacobian_dk(const double* theta, const int (&idx)[K], double* w) const {
    return b.template inverse_log_jacobian_dk<K>(theta, idx, w);
  }
};

static_assert(pdmat_structure<matrix_log_corr_pdmat>);

}  // namespace laplace::pdmat
