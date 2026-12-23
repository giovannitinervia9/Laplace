// The matrix logarithm correlation bijector between the p x p correlation
// matrices R and R^(p(p-1)/2) (Archakov and Hansen, 2021, Econometrica 89;
// interface in coupled.hpp).
//
//   forward   u = strict lower triangle by rows of log R
//   inverse   X has off-diagonal u and diagonal x solved so that diag(exp X) = 1;
//             R = exp X
//   log |det dR_strict / du| = log det J_full(X) - log det J,
//             where J_full is the Jacobian of exp in packed coordinates and J is
//             the p x p Jacobian of diag(exp X) with respect to the diagonal x.
//
// The map commutes with any permutation of the variables. Storage matches
// partial_corr_bijector: v is the packed lower triangle of R with its unit
// diagonal (m = p(p+1)/2), and the reference coordinates are the strict lower
// triangle (n = p(p-1)/2).
//
// The diagonal x minimizes the strictly convex function
//   f(x) = tr(exp X(x)) - sum_i x_i,
// with gradient g_i = (exp X)_ii - 1 and symmetric positive definite Hessian
//   J_ij = sum_(a,b) V_ia V_ja V_ib V_jb dd_exp(lam_a, lam_b),
// solved by damped Newton with Cholesky factorization.
//
// Derivatives use the truncated Taylor arithmetic of math/detail/matrix_taylor.hpp:
// starting from X(e) = X_0 + sum_v e_v E_v, K Newton steps with the constant
// Hessian J(X_0) make diag(exp X(e)) = 1 exact through order K.
#pragma once

#include <laplace/bijector/coupled.hpp>
#include <laplace/bijector/matrix_log.hpp>
#include <laplace/math/detail/matrix_taylor.hpp>

namespace laplace::bijector {

namespace detail_matrix_log_corr {

namespace m = laplace::math;
namespace mt = laplace::math::detail_matrix_taylor;
namespace dml = detail_matrix_log;

// Full symmetric p x p matrix from strict lower triangle u and diagonal x.
LAPLACE_HD void build_sym(int p, const double* u, const double* x, double* A) {
  for (int i = 0; i < p; ++i) {
    A[i * p + i] = x[i];
    for (int j = 0; j < i; ++j) {
      const double v = u[detail_coupled::strict(i, j)];
      A[i * p + j] = v;
      A[j * p + i] = v;
    }
  }
}

// In-place lower Cholesky factorization of a p x p SPD matrix A (row-major).
// Returns false if a non-positive pivot is encountered.
LAPLACE_HD bool cholesky_factor(int p, double* A) {
  for (int j = 0; j < p; ++j) {
    double s = A[j * p + j];
    for (int k = 0; k < j; ++k) s -= A[j * p + k] * A[j * p + k];
    if (!(s > 0.0) || !Kokkos::isfinite(s)) return false;
    const double ljj = Kokkos::sqrt(s);
    A[j * p + j] = ljj;
    for (int i = j + 1; i < p; ++i) {
      double t = A[i * p + j];
      for (int k = 0; k < j; ++k) t -= A[i * p + k] * A[j * p + k];
      A[i * p + j] = t / ljj;
    }
  }
  return true;
}

// Solves (L L^T) sol = rhs for a p x p lower Cholesky factor L (row-major).
LAPLACE_HD void cholesky_solve(int p, const double* L, const double* rhs, double* sol) {
  for (int i = 0; i < p; ++i) {
    double s = rhs[i];
    for (int k = 0; k < i; ++k) s -= L[i * p + k] * sol[k];
    sol[i] = s / L[i * p + i];
  }
  for (int i = p - 1; i >= 0; --i) {
    double s = sol[i];
    for (int k = i + 1; k < p; ++k) s -= L[k * p + i] * sol[k];
    sol[i] = s / L[i * p + i];
  }
}

// Forms the p x p SPD Hessian J_ij = sum_(a,b) V_ia V_ja V_ib V_jb dd_exp(lam_a, lam_b).
// dd is scratch of p*p doubles.
LAPLACE_HD void form_diag_hessian(int p, const double* V, const double* lam, double* J, double* dd) {
  for (int a = 0; a < p; ++a) {
    dd[a * p + a] = m::exp(lam[a]);
    for (int b = a + 1; b < p; ++b) {
      const double d = mt::dd_exp(lam[a], lam[b]);
      dd[a * p + b] = d;
      dd[b * p + a] = d;
    }
  }
  for (int i = 0; i < p; ++i) {
    for (int j = 0; j <= i; ++j) {
      double s = 0.0;
      for (int a = 0; a < p; ++a) {
        const double wia = V[i * p + a] * V[j * p + a];
        double inner = 0.0;
        for (int b = 0; b < p; ++b) inner += (V[i * p + b] * V[j * p + b]) * dd[a * p + b];
        s += wia * inner;
      }
      J[i * p + j] = s;
      J[j * p + i] = s;
    }
  }
}

// Solves diag(exp X(x)) = 1 for the diagonal x of X with off-diagonal u.
// On success returns true and leaves x, V, lam, and the Cholesky factor LJ of J(X)
// populated. On failure fills x with quiet NaN and returns false.
// Scratch w: 4 * p * p + 6 * p doubles.
LAPLACE_HD bool solve_diagonal(int p, const double* u, double* x, double* V, double* lam, double* LJ, double* w) {
  const int pp = p * p;
  constexpr double eps = 2.22044604925031308085e-16;
  double* A = w;
  double* Vt = A + pp;
  double* dd = Vt + pp;
  double* x_try = dd + pp;
  double* g = x_try + p;
  double* s = g + p;
  double* lamt = s + p;
  double* exp_lam = lamt + p;

  // Start: x_i = -l_max of X with zero diagonal, then one step x_i -= log((exp X)_ii).
  for (int i = 0; i < p; ++i) x[i] = 0.0;
  build_sym(p, u, x, A);
  mt::jacobi(p, A, V, lam);
  double l_max = lam[0];
  for (int i = 1; i < p; ++i)
    if (lam[i] > l_max) l_max = lam[i];
  for (int i = 0; i < p; ++i) {
    double ex_ii = 0.0;
    for (int k = 0; k < p; ++k) {
      const double v = V[i * p + k];
      ex_ii += v * v * m::exp(lam[k] - l_max);
    }
    x[i] = -l_max - m::log(ex_ii);
  }

  double prev_g_max = 1.0e308;
  bool converged = false;
  for (int it = 0; it <= 100; ++it) {
    build_sym(p, u, x, A);
    mt::jacobi(p, A, V, lam);
    double f = 0.0;
    for (int k = 0; k < p; ++k) {
      exp_lam[k] = m::exp(lam[k]);
      f += exp_lam[k] - x[k];
    }
    double lam_abs = 0.0;  // the rounding error of exp(X) grows with the size of X
    for (int k = 0; k < p; ++k) lam_abs = Kokkos::fmax(lam_abs, Kokkos::fabs(lam[k]));
    double g_max = 0.0;
    for (int i = 0; i < p; ++i) {
      double ex_ii = 0.0;
      for (int k = 0; k < p; ++k) {
        const double v = V[i * p + k];
        ex_ii += v * v * exp_lam[k];
      }
      g[i] = ex_ii - 1.0;
      const double ag = Kokkos::fabs(g[i]);
      if (ag > g_max) g_max = ag;
    }
    if (!Kokkos::isfinite(g_max) || !Kokkos::isfinite(f)) break;
    if (g_max <= 8.0 * eps || (g_max <= 1e-13 + 8.0 * eps * lam_abs && g_max >= prev_g_max)) {
      converged = true;
      break;
    }
    if (it == 100) break;
    prev_g_max = g_max;

    form_diag_hessian(p, V, lam, LJ, dd);
    if (!cholesky_factor(p, LJ)) break;
    for (int i = 0; i < p; ++i) lamt[i] = -g[i];
    cholesky_solve(p, LJ, lamt, s);
    double gs = 0.0;
    for (int i = 0; i < p; ++i) gs += g[i] * s[i];

    double step = 1.0;
    for (int ls = 0; ls <= 40; ++ls) {
      for (int i = 0; i < p; ++i) x_try[i] = x[i] + step * s[i];
      build_sym(p, u, x_try, A);
      mt::jacobi(p, A, Vt, lamt);
      double f_try = 0.0;
      for (int k = 0; k < p; ++k) f_try += m::exp(lamt[k]) - x_try[k];
      if (f_try <= f + 1e-4 * step * gs + 8.0 * eps * Kokkos::fabs(f)) break;
      if (ls == 40) break;
      step *= 0.5;
    }
    for (int i = 0; i < p; ++i) x[i] += step * s[i];
  }

  if (!converged) {
    const double qnan = m::detail::quiet_nan();
    for (int i = 0; i < p; ++i) x[i] = qnan;
    return false;
  }
  form_diag_hessian(p, V, lam, LJ, dd);
  if (!cholesky_factor(p, LJ)) {
    const double qnan = m::detail::quiet_nan();
    for (int i = 0; i < p; ++i) x[i] = qnan;
    return false;
  }
  return true;
}

// Order-0 log det J_full(X) - log det J from the eigendecomposition (V, lam) of X.
// Scratch w: 2 * p * p doubles.
LAPLACE_HD double log_jac_order0(int p, const double* V, const double* lam, double* w) {
  const int pp = p * p;
  double* LJ = w;
  double* dd = LJ + pp;
  double log_full = 0.0;
  for (int i = 0; i < p; ++i) {
    log_full += lam[i];
    for (int j = i + 1; j < p; ++j) log_full += mt::log_dd_exp(lam[i], lam[j]);
  }
  form_diag_hessian(p, V, lam, LJ, dd);
  if (!cholesky_factor(p, LJ)) return m::detail::quiet_nan();
  double log_diag = 0.0;
  for (int i = 0; i < p; ++i) log_diag += 2.0 * m::log(LJ[i * p + i]);
  return log_full - log_diag;
}

// Top Taylor coefficient of log det of the p x p Jacobian of diag(exp X(e))
// with respect to the diagonal, computed in the original basis with one extra
// dual symbol d (d^2 = 0) and LU with partial pivoting on the constant parts.
// Scratch w: p * p * D + 5 * h.size * p * p + 7 * D doubles.
LAPLACE_HD double log_det_diag_jacobian(int p, const mt::taylor_index& g, int K, const double* X, double* w) {
  const int D = g.size, pp = p * p;
  mt::taylor_index h = g;
  h.add(-1, 1);
  const int dr = h.radix[h.nv - 1];
  double* J = w;
  double* Xh = J + pp * D;
  double* Eh = Xh + h.size * pp;
  double* we = Eh + h.size * pp;
  double* acc = we + 3 * h.size * pp;
  double* inv = acc + D;
  double* t = inv + D;
  double* t2 = t + D;
  double* ws = t2 + D;

  for (int j = 0; j < p; ++j) {
    for (int i = 0; i < h.size * pp; ++i) Xh[i] = 0.0;
    for (int T = 0; T < D; ++T)
      for (int i = 0; i < pp; ++i) Xh[T * pp + i] = X[T * pp + i];
    Xh[dr * pp + j * p + j] = 1.0;
    mt::mat_exp(p, h, K + 1, Xh, Eh, we);
    for (int T = 0; T < D; ++T) {
      const double* E = Eh + (T + dr) * pp;
      for (int i = 0; i < p; ++i) J[(i * p + j) * D + T] = E[i * p + i];
    }
  }

  for (int T = 0; T < D; ++T) acc[T] = 0.0;
  for (int c = 0; c < p; ++c) {
    int piv = c;
    for (int r = c + 1; r < p; ++r)
      if (Kokkos::fabs(J[(r * p + c) * D]) > Kokkos::fabs(J[(piv * p + c) * D])) piv = r;
    if (piv != c)
      for (int k = 0; k < p; ++k)
        for (int T = 0; T < D; ++T) {
          const double tmp = J[(c * p + k) * D + T];
          J[(c * p + k) * D + T] = J[(piv * p + k) * D + T];
          J[(piv * p + k) * D + T] = tmp;
        }
    dml::sc_log_add(g, K, J + (c * p + c) * D, acc, ws);
    dml::sc_inv(g, J + (c * p + c) * D, inv);
    for (int r = c + 1; r < p; ++r) {
      dml::sc_mul(g, J + (r * p + c) * D, inv, t);
      for (int k = c + 1; k < p; ++k) {
        dml::sc_mul(g, t, J + (c * p + k) * D, t2);
        for (int T = 0; T < D; ++T) J[(r * p + k) * D + T] -= t2[T];
      }
    }
  }
  return acc[D - 1];
}

// Derivative of log |det dR_strict / du| along g from the Taylor element X(e).
LAPLACE_HD double log_jac_element(int p, const mt::taylor_index& g, int K, const double* X, double* w) {
  const double full = dml::log_det_jacobian(p, g, K, X, w);
  const double diag = log_det_diag_jacobian(p, g, K, X, w);
  return (full - diag) * g.factorials();
}

}  // namespace detail_matrix_log_corr

/**
 * \ingroup bijector_coupled
 * \brief Matrix logarithm correlation bijector between \f$p \times p\f$ correlation matrices and \f$\mathbb{R}^{p(p-1)/2}\f$.
 *
 * Maps a correlation matrix \f$R\f$ (\f$R_{ii} = 1\f$) to the strict lower triangle \f$u\f$ of
 * \f$\log R\f$ (Archakov and Hansen, 2021, Econometrica 89), and back by solving for the unique
 * diagonal \f$x\f$ such that \f$\operatorname{diag}(\exp X) = 1\f$ and setting \f$R = \exp X\f$.
 * The parameterization commutes with any permutation of the variables.
 *
 * Storage matches \ref partial_corr_bijector : \f$v\f$ is the packed lower triangle of \f$R\f$
 * including its unit diagonal (\f$p(p+1)/2\f$ doubles), and the reference coordinates are the
 * strict lower triangle (\f$p(p-1)/2\f$ doubles).
 *
 * \see coupled_bijector_orders, bijector_coupled, matrix_log_bijector, partial_corr_bijector
 */
struct matrix_log_corr_bijector : coupled_bijector_orders<matrix_log_corr_bijector> {
  /// \brief Truncated Taylor multi-index used by \ref log_element().
  using taylor_index = laplace::math::detail_matrix_taylor::taylor_index;

  /**
   * \ingroup bijector_coupled
   * \brief Matrix dimension \f$p \ge 1\f$.
   */
  int dim = 1;

  /**
   * \ingroup bijector_coupled
   * \brief Default constructor initializing dimension to 1.
   */
  LAPLACE_HD matrix_log_corr_bijector() = default;

  /**
   * \ingroup bijector_coupled
   * \brief Constructs a matrix logarithm correlation bijector for \f$p \times p\f$ matrices.
   * \param p Matrix dimension (\f$p \ge 1\f$).
   */
  LAPLACE_HD explicit matrix_log_corr_bijector(int p) : dim(p) {}

  /**
   * \ingroup bijector_coupled
   * \brief Number of free unconstrained coordinates, \f$n = p(p-1)/2\f$.
   * \return Length of free vector \f$u\f$.
   */
  LAPLACE_HD int free_size() const { return dim * (dim - 1) / 2; }

  /**
   * \ingroup bijector_coupled
   * \brief Number of stored constrained coordinates, \f$m = p(p+1)/2\f$.
   * \return Number of packed elements in \f$R\f$ (including the unit diagonal).
   */
  LAPLACE_HD int value_size() const { return dim * (dim + 1) / 2; }

  /**
   * \ingroup bijector_coupled
   * \brief Required capacity of caller scratch buffer in doubles.
   * \return Number of doubles required by scratch buffer \c w.
   */
  LAPLACE_HD int scratch_size() const {
    const int pp = dim * dim;
    return 6 * detail_coupled::max_masks * pp + 9 * pp + 9 * dim + detail_matrix_log::log_det_scratch(dim);
  }

  /**
   * \ingroup bijector_coupled
   * \brief Evaluates the full symmetric matrix \f$X = \log R\f$ (row-major \f$p \times p\f$) for free vector \p u.
   *
   * \param u Input free vector \f$u\f$ of \c free_size() doubles.
   * \param X Output full \f$p \times p\f$ matrix \f$X\f$ (row-major).
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \see log_element(), inverse()
   */
  LAPLACE_HD void log_matrix(const double* u, double* X, double* w) const {
    if (dim == 1) {
      X[0] = 0.0;
      return;
    }
    namespace d = detail_matrix_log_corr;
    const int pp = dim * dim;
    double* x = w;
    double* V = x + dim;
    double* lam = V + pp;
    double* LJ = lam + dim;
    double* ws = LJ + pp;
    if (!d::solve_diagonal(dim, u, x, V, lam, LJ, ws)) {
      const double qnan = d::m::detail::quiet_nan();
      for (int i = 0; i < pp; ++i) X[i] = qnan;
      return;
    }
    d::build_sym(dim, u, x, X);
  }

  /**
   * \ingroup bijector_coupled
   * \brief Evaluates the truncated Taylor element \f$X(\epsilon)\f$ of \f$\log R(u)\f$ along tuple \p idx.
   *
   * Writes \c g.size blocks of \f$p \times p\f$ row-major matrices into \p X, with \p g populated
   * by \c g.from_tuple(idx).
   *
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param u Input free vector \f$u\f$ of \c free_size() doubles.
   * \param idx Sorted tuple of \f$K\f$ free coordinate indices.
   * \param g Output Taylor index descriptor for \p idx.
   * \param X Output buffer of at least \c g.size * p * p doubles.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \see log_matrix(), inverse_dk()
   */
  template <int K>
  LAPLACE_HD void log_element(const double* u, const int (&idx)[K], taylor_index& g, double* X, double* w) const {
    namespace d = detail_matrix_log_corr;
    g.from_tuple(idx);
    const int pp = dim * dim, N = g.size * pp;
    if (dim == 1) {
      for (int i = 0; i < N; ++i) X[i] = 0.0;
      return;
    }
    double* LJ = w;
    double* x = LJ + pp;
    double* V = x + dim;
    double* lam = V + pp;
    double* ws = lam + dim;
    if (!d::solve_diagonal(dim, u, x, V, lam, LJ, ws)) {
      const double qnan = d::m::detail::quiet_nan();
      for (int i = 0; i < N; ++i) X[i] = qnan;
      return;
    }
    for (int i = 0; i < N; ++i) X[i] = 0.0;
    d::build_sym(dim, u, x, X);
    for (int v = 0; v < g.nv; ++v) {
      int a, b;
      detail_coupled::unstrict(g.coord[v], a, b);
      double* dir = X + g.radix[v] * pp;
      dir[a * dim + b] += 1.0;
      dir[b * dim + a] += 1.0;
    }
    double* rhs = LJ + pp;
    double* sol = rhs + dim;
    double* E = sol + dim;
    double* we = E + N;
    for (int step = 0; step < K; ++step) {
      d::mt::mat_exp(dim, g, K, X, E, we);
      for (int T = 1; T < g.size; ++T) {
        for (int i = 0; i < dim; ++i) rhs[i] = -E[T * pp + i * dim + i];
        d::cholesky_solve(dim, LJ, rhs, sol);
        for (int i = 0; i < dim; ++i) X[T * pp + i * dim + i] += sol[i];
      }
    }
  }

  /**
   * \ingroup bijector_coupled
   * \brief Evaluates the inverse map \f$R = h(u) = \exp X(u)\f$ with exact unit diagonal.
   *
   * \param u Input free vector \f$u\f$ of \c free_size() doubles.
   * \param v Output packed lower triangle of \f$R\f$ of \c value_size() doubles.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \see forward(), inverse_log_jacobian(), inverse_dk()
   */
  LAPLACE_HD void inverse(const double* u, double* v, double* w) const {
    if (dim == 1) {
      v[0] = 1.0;
      return;
    }
    namespace d = detail_matrix_log_corr;
    const int pp = dim * dim;
    double* x = w;
    double* V = x + dim;
    double* lam = V + pp;
    double* LJ = lam + dim;
    double* ws = LJ + pp;
    if (!d::solve_diagonal(dim, u, x, V, lam, LJ, ws)) {
      const double qnan = d::m::detail::quiet_nan();
      for (int i = 0; i < value_size(); ++i) v[i] = qnan;
      return;
    }
    d::mt::spectral(dim, V, lam, [](double z) { return d::m::exp(z); }, v, true);
    for (int i = 0; i < dim; ++i) v[detail_coupled::packed(i, i)] = 1.0;
  }

  /**
   * \ingroup bijector_coupled
   * \brief Evaluates the forward map \f$u = g(v)\f$, the strict lower triangle of \f$\log R\f$.
   *
   * \param v Input packed lower triangle of \f$R\f$ of \c value_size() doubles.
   * \param u Output free vector \f$u\f$ of \c free_size() doubles.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \see inverse(), forward_log_jacobian(), forward_dk()
   */
  LAPLACE_HD void forward(const double* v, double* u, double* w) const {
    if (dim == 1) return;
    namespace d = detail_matrix_log_corr;
    const int pp = dim * dim;
    double* A = w;
    double* V = A + pp;
    double* lam = V + pp;
    double* full = lam + dim;
    detail_matrix_log::unpack_matrix(dim, v, A);
    d::mt::jacobi(dim, A, V, lam);
    d::mt::spectral(dim, V, lam, [](double z) { return d::m::log(z); }, full, true);
    for (int i = 1; i < dim; ++i)
      for (int j = 0; j < i; ++j) u[detail_coupled::strict(i, j)] = full[detail_coupled::packed(i, j)];
  }

  /**
   * \ingroup bijector_coupled
   * \brief Evaluates the inverse log-Jacobian \f$\log|\det \partial R_{\text{strict}} / \partial u|\f$.
   *
   * \param u Input free vector \f$u\f$ of \c free_size() doubles.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return Value of inverse log-Jacobian.
   * \see inverse(), forward_log_jacobian(), inverse_log_jacobian_dk()
   */
  LAPLACE_HD double inverse_log_jacobian(const double* u, double* w) const {
    if (dim == 1) return 0.0;
    namespace d = detail_matrix_log_corr;
    const int pp = dim * dim;
    double* x = w;
    double* V = x + dim;
    double* lam = V + pp;
    double* LJ = lam + dim;
    double* ws = LJ + pp;
    if (!d::solve_diagonal(dim, u, x, V, lam, LJ, ws)) return d::m::detail::quiet_nan();
    double log_full = 0.0;
    for (int i = 0; i < dim; ++i) {
      log_full += lam[i];
      for (int j = i + 1; j < dim; ++j) log_full += d::mt::log_dd_exp(lam[i], lam[j]);
    }
    double log_diag = 0.0;
    for (int i = 0; i < dim; ++i) log_diag += 2.0 * d::m::log(LJ[i * dim + i]);
    return log_full - log_diag;
  }

  /**
   * \ingroup bijector_coupled
   * \brief Evaluates the forward log-Jacobian \f$\log|\det \partial u / \partial R_{\text{strict}}|\f$.
   *
   * \param v Input packed lower triangle of \f$R\f$ of \c value_size() doubles.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return Value of forward log-Jacobian.
   * \see forward(), inverse_log_jacobian(), forward_log_jacobian_dk()
   */
  LAPLACE_HD double forward_log_jacobian(const double* v, double* w) const {
    if (dim == 1) return 0.0;
    namespace d = detail_matrix_log_corr;
    const int pp = dim * dim;
    double* A = w;
    double* V = A + pp;
    double* lam = V + pp;
    double* ws = lam + dim;
    detail_matrix_log::unpack_matrix(dim, v, A);
    d::mt::jacobi(dim, A, V, lam);
    for (int i = 0; i < dim; ++i) lam[i] = d::m::log(lam[i]);
    return -d::log_jac_order0(dim, V, lam, ws);
  }

  /**
   * \ingroup bijector_coupled
   * \brief Partial derivative of the inverse map \f$R = h(u)\f$ of order \f$K\f$.
   *
   * Diagonal entries of the derivative are identically \f$0.0\f$.
   *
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param u Input free vector \f$u\f$ of \c free_size() doubles.
   * \param idx Sorted tuple of \f$K\f$ free coordinate indices.
   * \param out Output buffer of at least \c value_size() doubles.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return \c true if \f$p \ge 2\f$; \c false for \f$p = 1\f$.
   * \see inverse(), inverse_d1()
   */
  template <int K>
  LAPLACE_HD bool inverse_dk(const double* u, const int (&idx)[K], double* out, double* w) const {
    if (dim == 1) return false;
    namespace d = detail_matrix_log_corr;
    taylor_index g;
    const int pp = dim * dim;
    double* X = w;
    log_element<K>(u, idx, g, X, w + detail_coupled::max_masks * pp);
    const int N = g.size * pp;
    double* E = w + N;
    double* we = E + N;
    d::mt::mat_exp(dim, g, K, X, E, we);
    const double* G = E + (g.size - 1) * pp;
    const double f = g.factorials();
    for (int i = 0; i < dim; ++i) {
      for (int j = 0; j < i; ++j) out[detail_coupled::packed(i, j)] = G[i * dim + j] * f;
      out[detail_coupled::packed(i, i)] = 0.0;
    }
    return true;
  }

  /**
   * \ingroup bijector_coupled
   * \brief Partial derivative of the forward map \f$u = g(v)\f$ of order \f$K\f$.
   *
   * Delegates to \ref matrix_log_bijector::forward_dk() at the packed positions corresponding
   * to the strict reference indices, then extracts the strict lower triangle.
   *
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param v Input packed lower triangle of \f$R\f$ of \c value_size() doubles.
   * \param idx Sorted tuple of \f$K\f$ strict reference coordinate indices.
   * \param out Output buffer of at least \c free_size() doubles.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return \c true if \f$p \ge 2\f$; \c false for \f$p = 1\f$.
   * \see forward(), forward_d1()
   */
  template <int K>
  LAPLACE_HD bool forward_dk(const double* v, const int (&idx)[K], double* out, double* w) const {
    if (dim == 1) return false;
    int pidx[K];
    for (int k = 0; k < K; ++k) {
      int a, b;
      detail_coupled::unstrict(idx[k], a, b);
      pidx[k] = detail_coupled::packed(a, b);
    }
    const int np = value_size();
    double* full = w;
    matrix_log_bijector{dim}.template forward_dk<K>(v, pidx, full, w + np);
    for (int i = 1; i < dim; ++i)
      for (int j = 0; j < i; ++j) out[detail_coupled::strict(i, j)] = full[detail_coupled::packed(i, j)];
    return true;
  }

  /**
   * \ingroup bijector_coupled
   * \brief Partial derivative of the inverse log-Jacobian of order \f$K\f$.
   *
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param u Input free vector \f$u\f$ of \c free_size() doubles.
   * \param idx Sorted tuple of \f$K\f$ free coordinate indices.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return Value of the partial derivative.
   * \see inverse_log_jacobian(), inverse_log_jacobian_d1()
   */
  template <int K>
  LAPLACE_HD double inverse_log_jacobian_dk(const double* u, const int (&idx)[K], double* w) const {
    if (dim == 1) return 0.0;
    namespace d = detail_matrix_log_corr;
    taylor_index g;
    const int pp = dim * dim;
    double* X = w;
    log_element<K>(u, idx, g, X, w + detail_coupled::max_masks * pp);
    return d::log_jac_element(dim, g, K, X, w + g.size * pp);
  }

  /**
   * \ingroup bijector_coupled
   * \brief Partial derivative of the forward log-Jacobian of order \f$K\f$.
   *
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param v Input packed lower triangle of \f$R\f$ of \c value_size() doubles.
   * \param idx Sorted tuple of \f$K\f$ strict reference coordinate indices.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return Value of the partial derivative.
   * \see forward_log_jacobian(), forward_log_jacobian_d1()
   */
  template <int K>
  LAPLACE_HD double forward_log_jacobian_dk(const double* v, const int (&idx)[K], double* w) const {
    if (dim == 1) return 0.0;
    namespace d = detail_matrix_log_corr;
    taylor_index g;
    g.from_tuple(idx);
    const int pp = dim * dim, N = g.size * pp;
    double* X = w;
    double* Sg = X + N;
    for (int i = 0; i < N; ++i) Sg[i] = 0.0;
    detail_matrix_log::unpack_matrix(dim, v, Sg);
    for (int q = 0; q < g.nv; ++q) {
      int a, b;
      detail_coupled::unstrict(g.coord[q], a, b);
      double* dir = Sg + g.radix[q] * pp;
      dir[a * dim + b] += 1.0;
      dir[b * dim + a] += 1.0;
    }
    d::mt::log_newton_element(dim, g, K, Sg, X, Sg + N);
    return -d::log_jac_element(dim, g, K, X, w + N);
  }
};

}  // namespace laplace::bijector
