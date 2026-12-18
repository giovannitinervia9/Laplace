// The partial-autocorrelation bijector between the stationary autoregression
// coefficients xi in R^q and the unconstrained vector y in R^q through the
// partial autocorrelations r_a = tanh y_a (a = 0..q-1; interface in
// coupled.hpp).
//
//   inverse   r_a = tanh y_a, c_{0,0} = r_0,
//             c_{a,a} = r_a, c_{a,j} = c_{a-1,j} - r_a c_{a-1,a-1-j} (j < a),
//             xi_j = c_{q-1,j}  (Durbin-Levinson recursion)
//   forward   c_{q-1,j} = xi_j, for a = q-1 down to 1:
//             r_a = c_{a,a}, d_a = (1 - r_a)(1 + r_a),
//             c_{a-1,j} = (c_{a,j} + r_a c_{a,a-1-j}) / d_a (j < a),
//             r_0 = c_{0,0}, y_a = atanh r_a  (step-down recursion)
//   log |det J_h(y)| = sum_a ( -(a + 2) log cosh y_a - [a odd] y_a )
//   log |det J_g(xi)| = sum_a ( -((a + 2)/2) log d_a + [a odd] y_a )
//
// Every y in R^q maps to a stationary xi (all roots of 1 - sum_j xi_j z^(j+1)
// lie outside the unit circle), and every stationary xi has a unique y in R^q.
// The coefficients satisfy the unit-root identity
//   1 - sum_j xi_j = prod_a (1 - r_a).
//
// Derivatives:
//   inverse: Durbin-Levinson over the 2^K sub-masks of the tuple, written in
//   symmetric and antisymmetric pairs (c_{a-1,j} +/- c_{a-1,a-1-j})(1 -/+ r_a)
//   (and c_{a-1,j}(1 - r_a) for the middle entry when a is odd) with
//   Leibniz's rule on products, direct tanh^(k) derivatives for r_a, and
//   1 -/+ r_a at S = 0 computed from exp(-2 |y_a|) without cancellation when
//   |y_a| is large.
//   inverse log-Jacobian: separable, -(a + 2) tanh y_a - [a odd] at K = 1
//   and -(a + 2) tanh^(K-1)(y_a) for K >= 2 on a pure tuple of index a,
//   0 on mixed tuples.
//   forward: the step-down over the 2^K sub-masks, written in symmetric and
//   antisymmetric pairs (c_{a,j} +/- c_{a,a-1-j}) / (1 -/+ r_a) (and
//   c_{a,j} / (1 - r_a) for the middle entry when a is odd) via div_solve,
//   avoiding the (1 - r_a)(1 + r_a) cancellation when |r_a| is near 1;
//   y_a and log d_a from log(1 - r_a) and log(1 + r_a) for |r_a| >= 1/2
//   and from d_a = 1 - r_a^2 with pivot_solve / log_subtuple for |r_a| < 1/2.
#pragma once

#include <laplace/bijector/coupled.hpp>

namespace laplace::bijector {

/**
 * \ingroup bijector_coupled
 * \brief The partial-autocorrelation bijector between stationary AR(\f$q\f$) coefficients and \f$\mathbb{R}^q\f$.
 *
 * Maps a vector \f$\xi \in \mathbb{R}^q\f$ of stationary autoregression coefficients (roots of
 * \f$1 - \sum_{j=0}^{q-1} \xi_j z^{j+1}\f$ outside the unit circle) to an unconstrained vector
 * \f$y \in \mathbb{R}^q\f$ via partial autocorrelations \f$r_a = \tanh(y_a) \in (-1, 1)\f$
 * and the Durbin-Levinson / step-down recursions.
 *
 * The reference coordinates of \f$\xi\f$ are \f$\xi\f$ itself; all indices are 0-based.
 *
 * \see coupled_bijector_orders, bijector_coupled
 */
struct pacf_ar_bijector : coupled_bijector_orders<pacf_ar_bijector> {
  /**
   * \ingroup bijector_coupled
   * \brief Autoregression order \f$q \ge 1\f$.
   */
  int dim = 1;  // q

  /**
   * \ingroup bijector_coupled
   * \brief Default constructor, initializing with order \f$q = 1\f$.
   */
  LAPLACE_HD pacf_ar_bijector() = default;

  /**
   * \ingroup bijector_coupled
   * \brief Constructs a partial-autocorrelation bijector of order \f$q\f$.
   *
   * \param q Autoregression order (\f$q \ge 1\f$).
   */
  LAPLACE_HD explicit pacf_ar_bijector(int q) : dim(q) {}

  /**
   * \ingroup bijector_coupled
   * \brief Number of free unconstrained coordinates, \f$n = q\f$.
   *
   * \return Length of free vector \f$y\f$.
   */
  LAPLACE_HD int free_size() const { return dim; }

  /**
   * \ingroup bijector_coupled
   * \brief Number of stored constrained coordinates, \f$m = q\f$.
   *
   * \return Length of stationary coefficient vector \f$\xi\f$.
   */
  LAPLACE_HD int value_size() const { return dim; }

  /**
   * \ingroup bijector_coupled
   * \brief Required capacity of caller scratch buffer in doubles.
   *
   * \return Number of doubles required by scratch buffer \c w.
   */
  LAPLACE_HD int scratch_size() const { return (3 * dim + 6) * detail_coupled::max_masks; }

  /**
   * \ingroup bijector_coupled
   * \brief Evaluates the inverse map \f$\xi = h(y)\f$ via the Durbin-Levinson recursion.
   *
   * Computes \f$r_a = \tanh(y_a)\f$ and
   * \f[
   * c_{0,0} = r_0, \quad c_{a,a} = r_a, \quad c_{a,j} = c_{a-1,j} - r_a c_{a-1,a-1-j} \quad (j < a), \quad \xi_j = c_{q-1,j}.
   * \f]
   * Each stage \f$a \ge 1\f$ is evaluated in symmetric and antisymmetric pairs
   * \f$(c_{a-1,j} \pm c_{a-1,a-1-j})(1 \mp r_a)\f$ (and \f$c_{a-1,j}(1 - r_a)\f$ for the middle
   * entry when \f$a\f$ is odd), with \f$1 \mp r_a\f$ formed from \f$\exp(-2\lvert y_a\rvert)\f$
   * without cancellation when \f$\lvert r_a\rvert\f$ is close to 1.
   *
   * \param u Input free vector \f$y\f$ of \c free_size() doubles.
   * \param v Output stationary coefficient vector \f$\xi\f$ of \c value_size() doubles.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   *
   * Measured accuracy: within 15.71 ulpN on gcc (k = 5); CUDA not measured.
   * \see forward(), inverse_log_jacobian(), inverse_dk()
   */
  LAPLACE_HD void inverse(const double* u, double* v, double* w) const {
    const double* row = inverse_subtuple<0>(u, nullptr, w);
    constexpr int M = detail_coupled::max_masks;
    for (int j = 0; j < dim; ++j) v[j] = row[j * M];
  }

  /**
   * \ingroup bijector_coupled
   * \brief Evaluates the inverse log-Jacobian \f$\log\lvert\det J_h(y)\rvert\f$.
   *
   * Computes
   * \f[
   * \log\lvert\det J_h(y)\rvert = \sum_{a=0}^{q-1} \left( -(a + 2)\log\cosh y_a - [a\text{ odd}]\,y_a \right).
   * \f]
   *
   * \param u Input free vector \f$y\f$ of \c free_size() doubles.
   * \param w Caller scratch buffer (unused).
   * \return Value of the inverse log-Jacobian.
   *
   * Measured accuracy: within 14.69 ulpN on gcc (k = 6); CUDA not measured.
   * \see inverse(), forward_log_jacobian(), inverse_log_jacobian_dk()
   */
  LAPLACE_HD double inverse_log_jacobian(const double* u, [[maybe_unused]] double* w) const {
    double s = 0.0;
    for (int a = 0; a < dim; ++a) {
      s -= (a + 2) * detail_scalar::log_cosh(u[a]);
      if (a & 1) s -= u[a];
    }
    return s;
  }

  /**
   * \ingroup bijector_coupled
   * \brief Evaluates the forward map \f$y = g(\xi)\f$ via the step-down recursion.
   *
   * Starting from \f$c_{q-1,j} = \xi_j\f$, steps down for \f$a = q - 1, \dots, 1\f$ with
   * \f[
   * r_a = c_{a,a}, \quad d_a = (1 - r_a)(1 + r_a), \quad c_{a-1,j} = \frac{c_{a,j} + r_a c_{a,a-1-j}}{d_a} \quad (j < a),
   * \f]
   * sets \f$r_0 = c_{0,0}\f$, and returns \f$y_a = \operatorname{atanh}(r_a)\f$. If any \f$\lvert r_a\rvert \ge 1\f$
   * or is NaN, \f$\xi\f$ is not stationary and every entry of \c u is set to NaN.
   *
   * \param v Input coefficient vector \f$\xi\f$ of \c value_size() doubles.
   * \param u Output free vector \f$y\f$ of \c free_size() doubles.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   *
   * Measured accuracy: within 32590 ulpN on gcc (k = 5); CUDA not measured.
   * \see inverse(), forward_log_jacobian(), forward_dk()
   */
  LAPLACE_HD void forward(const double* v, double* u, double* w) const {
    const bool ok = forward_subtuple<0, false>(v, nullptr, w, [&](int a, const double*, const double* Y, double) {
      u[a] = Y[0];
    });
    if (!ok)
      for (int a = 0; a < dim; ++a) u[a] = detail_scalar::nan();
  }

  /**
   * \ingroup bijector_coupled
   * \brief Evaluates the forward log-Jacobian \f$\log\lvert\det J_g(\xi)\rvert\f$.
   *
   * Computes
   * \f[
   * \log\lvert\det J_g(\xi)\rvert = \sum_{a=0}^{q-1} \left( -\frac{a + 2}{2}\log d_a + [a\text{ odd}]\,y_a \right),
   * \quad d_a = (1 - r_a)(1 + r_a).
   * \f]
   * Returns NaN if \f$\xi\f$ is not stationary.
   *
   * \param v Input coefficient vector \f$\xi\f$ of \c value_size() doubles.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return Value of the forward log-Jacobian, or NaN if \f$\xi\f$ is not stationary.
   *
   * Measured accuracy: within 37729 ulpN on gcc (k = 5); CUDA not measured.
   * \see forward(), inverse_log_jacobian(), forward_log_jacobian_dk()
   */
  LAPLACE_HD double forward_log_jacobian(const double* v, double* w) const {
    double s = 0.0;
    const bool ok = forward_subtuple<0, false>(v, nullptr, w, [&](int a, const double* R, const double* Y, double) {
      const double ld = Kokkos::log1p(-R[0]) + Kokkos::log1p(R[0]);
      s += -0.5 * (a + 2) * ld + ((a & 1) ? Y[0] : 0.0);
    });
    return ok ? s : detail_scalar::nan();
  }

  /**
   * \ingroup bijector_coupled
   * \brief Evaluates inverse partial derivatives of order \f$K\f$ along free coordinate tuple \c idx.
   *
   * Differentiates the Durbin-Levinson recursion over the \f$2^K\f$ sub-masks of \c idx in
   * symmetric and antisymmetric pairs \f$(c_{a-1,j} \pm c_{a-1,a-1-j})(1 \mp r_a)\f$ (and
   * \f$c_{a-1,j}(1 - r_a)\f$ for the middle entry when \f$a\f$ is odd), with \f$1 \mp r_a\f$
   * at mask 0 formed from \f$\exp(-2\lvert y_a\rvert)\f$ to avoid cancellation when
   * \f$\lvert r_a\rvert\f$ is close to 1.
   *
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param u Input free vector \f$y\f$ of \c free_size() doubles.
   * \param idx Sorted tuple of \f$K\f$ free coordinate indices.
   * \param out Output buffer of at least \c value_size() doubles.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return \c true.
   *
   * \see inverse(), inverse_log_jacobian_dk(), inverse_d1()
   */
  template <int K>
  LAPLACE_HD bool inverse_dk(const double* u, const int (&idx)[K], double* out, double* w) const {
    constexpr int full = (1 << K) - 1, M = detail_coupled::max_masks;
    const double* row = inverse_subtuple<K>(u, idx, w);
    for (int j = 0; j < dim; ++j) out[j] = row[j * M + full];
    return true;
  }

  /**
   * \ingroup bijector_coupled
   * \brief Evaluates inverse log-Jacobian partial derivatives of order \f$K\f$ along free coordinate tuple \c idx.
   *
   * The inverse log-Jacobian is separable: on a pure tuple of index \f$a\f$ it returns
   * \f$-(a + 2)\tanh y_a - [a\text{ odd}]\f$ for \f$K = 1\f$ and \f$-(a + 2)\tanh^{(K-1)}(y_a)\f$
   * for \f$K \ge 2\f$; on any mixed tuple it returns \f$0.0\f$.
   *
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param u Input free vector \f$y\f$ of \c free_size() doubles.
   * \param idx Sorted tuple of \f$K\f$ free coordinate indices.
   * \param w Caller scratch buffer (unused).
   * \return Value of the partial derivative.
   *
   * \see inverse_log_jacobian(), inverse_dk(), inverse_log_jacobian_d1()
   */
  template <int K>
  LAPLACE_HD double inverse_log_jacobian_dk(const double* u, const int (&idx)[K], [[maybe_unused]] double* w) const {
    if (idx[0] != idx[K - 1]) return 0.0;
    const int a = idx[0];
    if constexpr (K == 1) return -(a + 2) * detail_coupled::tanh_d(0, u[a]) - ((a & 1) ? 1.0 : 0.0);
    else return -(a + 2) * detail_coupled::tanh_d(K - 1, u[a]);
  }

  /**
   * \ingroup bijector_coupled
   * \brief Evaluates forward partial derivatives of order \f$K\f$ along coordinate tuple \c idx.
   *
   * Differentiates the step-down recursion over the \f$2^K\f$ sub-masks of \c idx.
   * Writes NaN to every entry of \c out if \f$\xi\f$ is not stationary.
   *
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param v Input coefficient vector \f$\xi\f$ of \c value_size() doubles.
   * \param idx Sorted tuple of \f$K\f$ coordinate indices.
   * \param out Output buffer of at least \c free_size() doubles.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return \c true.
   *
   * \see forward(), forward_log_jacobian_dk(), forward_d1()
   */
  template <int K>
  LAPLACE_HD bool forward_dk(const double* v, const int (&idx)[K], double* out, double* w) const {
    constexpr int full = (1 << K) - 1;
    const bool ok = forward_subtuple<K, false>(v, idx, w, [&](int a, const double*, const double* Y, double) {
      out[a] = Y[full];
    });
    if (!ok)
      for (int a = 0; a < dim; ++a) out[a] = detail_scalar::nan();
    return true;
  }

  /**
   * \ingroup bijector_coupled
   * \brief Evaluates forward log-Jacobian partial derivatives of order \f$K\f$ along coordinate tuple \c idx.
   *
   * Computes
   * \f[
   * \frac{\partial^K \log\lvert\det J_g(\xi)\rvert}{\partial \xi_{i_1}\cdots\partial \xi_{i_K}}
   * = \sum_{a=0}^{q-1} \left( -\frac{a + 2}{2} (\log d_a)[S_{\mathrm{full}}] + [a\text{ odd}]\,y_a[S_{\mathrm{full}}] \right).
   * \f]
   * Returns NaN if \f$\xi\f$ is not stationary.
   *
   * \tparam K Derivative order (\f$1 \le K \le 6\f$).
   * \param v Input coefficient vector \f$\xi\f$ of \c value_size() doubles.
   * \param idx Sorted tuple of \f$K\f$ coordinate indices.
   * \param w Caller scratch buffer of at least \c scratch_size() doubles.
   * \return Value of the partial derivative, or NaN if \f$\xi\f$ is not stationary.
   *
   * \see forward_log_jacobian(), forward_dk(), forward_log_jacobian_d1()
   */
  template <int K>
  LAPLACE_HD double forward_log_jacobian_dk(const double* v, const int (&idx)[K], double* w) const {
    constexpr int full = (1 << K) - 1;
    double s = 0.0;
    const bool ok = forward_subtuple<K, true>(v, idx, w, [&](int a, const double*, const double* Y, double L_full) {
      s += -0.5 * (a + 2) * L_full + ((a & 1) ? Y[full] : 0.0);
    });
    return ok ? s : detail_scalar::nan();
  }

 private:
  // Durbin-Levinson over the 2^K sub-masks of idx; returns a pointer to the row
  // holding stage q - 1 (with stride max_masks between coefficients).
  // Pairs (j, m) with m = a - 1 - j are decomposed into (c_{a-1,j} + c_{a-1,m})(1 - r_a)
  // and (c_{a-1,j} - c_{a-1,m})(1 + r_a), and the middle entry (j = m) into c_{a-1,j}(1 - r_a),
  // with 1 -/+ r_a at S = 0 computed from exp(-2 |y_a|) to avoid cancellation when |r_a| is close to 1.
  template <int K>
  LAPLACE_HD const double* inverse_subtuple(const double* y, const int* idx, double* w) const {
    constexpr int NM = 1 << K, M = detail_coupled::max_masks;
    for (int a = 0; a < dim; ++a) {
      double* ra = w + a * M;
      ra[0] = detail_coupled::tanh_d(0, y[a]);
      if constexpr (K > 0) {
        double d[K + 1];
        d[0] = ra[0];
        bool used = false;
        for (int p = 0; p < K; ++p) used = used || idx[p] == a;
        for (int n = 1; n <= K; ++n) d[n] = used ? detail_coupled::tanh_d(n, y[a]) : 0.0;
        for (int S = 1; S < NM; ++S) {
          int nb = 0;
          bool all_a = true;
          for (int p = 0; p < K; ++p)
            if (S & (1 << p)) {
              if (idx[p] != a) {
                all_a = false;
                break;
              }
              ++nb;
            }
          ra[S] = all_a ? d[nb] : 0.0;
        }
      }
    }
    double* cur = w + dim * M;
    double* nxt = w + 2 * dim * M;
    double* sa = w + 3 * dim * M;
    double* ta = sa + M;
    double* P = ta + M;
    double* D = P + M;
    for (int S = 0; S < NM; ++S) cur[S] = w[S];
    for (int a = 1; a < dim; ++a) {
      const double* ra = w + a * M;
      const double e = laplace::math::exp(-2.0 * Kokkos::fabs(y[a]));
      const double small_f = 2.0 * e / (1.0 + e);
      const double large_f = 2.0 / (1.0 + e);
      sa[0] = (y[a] >= 0.0) ? small_f : large_f;
      ta[0] = (y[a] >= 0.0) ? large_f : small_f;
      for (int S = 1; S < NM; ++S) {
        sa[S] = -ra[S];
        ta[S] = ra[S];
      }
      int c = 0;
      while (c < K && idx[c] <= a) ++c;
      const int low = (1 << c) - 1;
      for (int j = 0; 2 * j + 1 < a; ++j) {
        const int m = a - 1 - j;
        const double* cj = cur + j * M;
        const double* cm = cur + m * M;
        double* nj = nxt + j * M;
        double* nm = nxt + m * M;
        for (int S = 0; S < NM; ++S) {
          if (S & ~low) continue;
          P[S] = cj[S] + cm[S];
          D[S] = cj[S] - cm[S];
        }
        for (int S = 0; S < NM; ++S) {
          if (S & ~low) {
            nj[S] = 0.0;
            nm[S] = 0.0;
          } else {
            const double ps = detail_coupled::leibniz(P, sa, S);
            const double dt = detail_coupled::leibniz(D, ta, S);
            nj[S] = 0.5 * (ps + dt);
            nm[S] = 0.5 * (ps - dt);
          }
        }
      }
      if (a & 1) {
        const int j = a / 2;
        const double* cj = cur + j * M;
        double* nj = nxt + j * M;
        for (int S = 0; S < NM; ++S)
          nj[S] = (S & ~low) ? 0.0 : detail_coupled::leibniz(cj, sa, S);
      }
      double* na = nxt + a * M;
      for (int S = 0; S < NM; ++S) na[S] = (S & ~low) ? 0.0 : ra[S];
      double* tmp = cur;
      cur = nxt;
      nxt = tmp;
    }
    return cur;
  }

  // Step-down recursion over the 2^K sub-masks of idx, calling f(a, R, Y, L_full)
  // for a = q - 1 down to 0. Returns false if |r_a| >= 1 or NaN at any stage.
  // Pairs (j, m) with m = a - 1 - j are decomposed into (c_{a,j} + c_{a,m}) / (1 - r_a)
  // and (c_{a,j} - c_{a,m}) / (1 + r_a), and the middle entry (j = m) into c_{a,j} / (1 - r_a),
  // avoiding unnecessary cancellation when |r_a| is close to 1.
  template <int K, bool NeedLog, class F>
  LAPLACE_HD bool forward_subtuple(const double* v, const int* idx, double* w, F&& f) const {
    constexpr int NM = 1 << K, M = detail_coupled::max_masks;
    double* cur = w;
    double* nxt = w + dim * M;
    double* R = w + 2 * dim * M;
    double* Dm = R + M;
    double* Dp = Dm + M;
    double* A = Dp + M;
    double* B = A + M;
    double* Y = B + M;
    for (int j = 0; j < dim; ++j) {
      double* cj = cur + j * M;
      cj[0] = v[j];
      for (int S = 1; S < NM; ++S)
        cj[S] = ((S & (S - 1)) == 0 && idx[detail_coupled::lowest_bit(S)] == j) ? 1.0 : 0.0;
    }
    for (int a = dim - 1; a >= 0; --a) {
      const double* caa = cur + a * M;
      for (int S = 0; S < NM; ++S) R[S] = caa[S];
      if (!(Kokkos::fabs(R[0]) < 1.0)) return false;
      Dm[0] = 1.0 - R[0];
      Dp[0] = 1.0 + R[0];
      for (int S = 1; S < NM; ++S) {
        Dm[S] = -R[S];
        Dp[S] = R[S];
      }
      if (a > 0) {
        for (int j = 0; 2 * j + 1 < a; ++j) {
          const int m = a - 1 - j;
          const double* caj = cur + j * M;
          const double* cam = cur + m * M;
          double* cnj = nxt + j * M;
          double* cnm = nxt + m * M;
          for (int S = 0; S < NM; ++S) {
            A[S] = caj[S] + cam[S];
            B[S] = caj[S] - cam[S];
          }
          for (int S = 0; S < NM; ++S) {
            detail_coupled::div_solve(A, Dm, A, S);
            detail_coupled::div_solve(B, Dp, B, S);
          }
          for (int S = 0; S < NM; ++S) {
            cnj[S] = 0.5 * (A[S] + B[S]);
            cnm[S] = 0.5 * (A[S] - B[S]);
          }
        }
        if (a & 1) {
          const int j = a / 2;
          const double* caj = cur + j * M;
          double* cnj = nxt + j * M;
          for (int S = 0; S < NM; ++S) detail_coupled::div_solve(caj, Dm, cnj, S);
        }
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
      }
      Y[0] = detail_scalar::atanh_fwd<0>(R[0]);
      double L_full = 0.0;
      if constexpr (K > 0) {
        constexpr int full = NM - 1;
        if (Kokkos::fabs(R[0]) >= 0.5) {
          detail_coupled::log_subtuple<K>(Dm, A);
          detail_coupled::log_subtuple<K>(Dp, B);
          for (int S = 1; S < NM; ++S) Y[S] = 0.5 * (B[S] - A[S]);
          L_full = A[full] + B[full];
        } else {
          A[0] = Dm[0] * Dp[0];
          for (int S = 1; S < NM; ++S) A[S] = -detail_coupled::leibniz(R, R, S);
          for (int S = 1; S < NM; ++S) detail_coupled::pivot_solve(R, A, Y, S);
          if constexpr (NeedLog) {
            detail_coupled::log_subtuple<K>(A, B);
            L_full = B[full];
          }
        }
      }
      f(a, R, Y, L_full);
    }
    return true;
  }
};

}  // namespace laplace::bijector
