// Log probability and shift derivatives of a narrow multivariate normal box.
//
// For X ~ N(0, S) in k <= 3 coordinates and F(shift) = Pr(lo + shift < X <= hi + shift),
// computes log F and the derivatives of log F at shift = 0 of orders 1..N by a
// product rule of 16 Gauss-Legendre points over the coordinates with two finite limits and
// exact one-dimensional truncated moments for at most one open coordinate.
// Each node contracts Q = S^-1 directly into u = Q (X - mean) before forming
// central moments, so no digits are lost when Q is large.
//
// Applies when 1 <= k <= 3, S is positive definite, lo < hi with no free
// coordinate, at most one open coordinate (and at least one bounded), and every
// bounded coordinate has width (hi_i - lo_i) sqrt(Q_ii) <= mvn_narrow_max_width.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/math/mvnormal.hpp>
#include <laplace/math/quadrature.hpp>

namespace laplace::math {

/// \ingroup mvnormal
/// \brief Largest dimension handled by the narrow-box rule.
inline constexpr int mvn_narrow_max_dim = 3;
/// \ingroup mvnormal
/// \brief Largest width of an interval, in conditional standard deviations, that the narrow-box rule takes.
inline constexpr double mvn_narrow_max_width = 3.0;

namespace detail_mvn_narrow {

inline constexpr int points = 16;

// Smallest width of the bounded coordinates, in conditional standard deviations, or 0 when the rule does not apply;
// inverts S into Q (k x k, row-major).
LAPLACE_HD double check_and_invert(int k, const double* lo, const double* hi, const double* S, double* Q, double& ld_S) {
  using namespace detail_mvnormal;
  if (k < 1 || k > mvn_narrow_max_dim) return 0.0;
  int n_open = 0;
  for (int i = 0; i < k; ++i) {
    if (lo[i] != lo[i] || hi[i] != hi[i] || !(lo[i] < hi[i])) return 0.0;
    const bool lo_inf = lo[i] == -inf(), hi_inf = hi[i] == inf();
    if (lo_inf && hi_inf) return 0.0;
    if (lo_inf || hi_inf) ++n_open;
  }
  if (n_open > 1 || n_open == k) return 0.0;
  double L[9];
  for (int i = 0; i < k; ++i)
    for (int j = 0; j < k; ++j) L[i * k + j] = S[pk(i, j)];
  if (!chol(k, L, ld_S)) return 0.0;
  chol_inverse(k, L, Q);
  double smallest = mvn_narrow_max_width;
  for (int i = 0; i < k; ++i) {
    if (lo[i] == -inf() || hi[i] == inf()) continue;
    const double w = (hi[i] - lo[i]) * Kokkos::sqrt(Q[i * k + i]);
    if (!(w > 0.0 && w <= mvn_narrow_max_width)) return 0.0;
    if (w < smallest) smallest = w;
  }
  return smallest;
}

// Per-call constants and node evaluation shared by both passes.
struct narrow_state {
  int k = 0, q = 0, o = -1, N = 0;
  int idx[3] = {0, 0, 0};
  double h[3] = {0.0, 0.0, 0.0};
  double c[3] = {0.0, 0.0, 0.0};
  double g[3] = {0.0, 0.0, 0.0};
  double W[9] = {};
  double beta[3] = {0.0, 0.0, 0.0};
  double s = 0.0, nu0 = 0.0, lo_o = 0.0, hi_o = 0.0;
  bool lo_o_fin = false;

  // Evaluate one product-rule node p[0..q-1]: returns the unshifted log weight,
  // sets v to the product of Gauss-Legendre weights, y[0..k-1] to the node
  // offsets, and (when o >= 0 and N >= 1) mu[0..N] to the conditional central
  // moments of (X_o - nu) / s.
  LAPLACE_HD double node(const int* p, double* y, double* mu, double& v) const {
    using namespace detail_mvnormal;
    double yi[3];
    v = 1.0;
    for (int a = 0; a < q; ++a) {
      yi[a] = h[a] * quad::detail::legendre16(p[a]);
      y[idx[a]] = yi[a];
      v *= quad::detail::legendre16(points + p[a]);
    }
    double lin = 0.0, qterm = 0.0;
    for (int a = 0; a < q; ++a) {
      lin += g[a] * yi[a];
      double wy = 0.0;
      for (int b = 0; b < q; ++b) wy += W[a * q + b] * yi[b];
      qterm += yi[a] * wy;
    }
    double lw = -lin - 0.5 * qterm;
    if (o >= 0) {
      double nu = nu0;
      for (int a = 0; a < q; ++a) nu += beta[a] * yi[a];
      const double l0 = lo_o_fin ? (lo_o - nu) / s : -inf();
      const double h0 = lo_o_fin ? inf() : (hi_o - nu) / s;
      lw += log_interval(l0, h0);
      if (N >= 1) {
        double tc, tc_lo, tc_hi, td;
        trunc1_moments(l0, h0, N, tc, tc_lo, tc_hi, td, mu);
        y[o] = s * ((lo_o_fin ? tc_lo : tc_hi) + td);
      }
    }
    return lw;
  }
};

}  // namespace detail_mvn_narrow

/**
 * \ingroup mvnormal
 * \brief Smallest width of the intervals of a narrow box, or 0 when the narrow-box rule does not apply.
 *
 * For \f$X \sim N(0, S)\f$ in \f$k \le 3\f$ coordinates (\f$S\f$ packed lower-triangular
 * by rows), checks that \f$S\f$ is positive definite, \f$lo_i < hi_i\f$, no coordinate
 * is free, at most one coordinate is open (and at least one has two finite limits),
 * and every bounded coordinate has width \f$(hi_i - lo_i) \sqrt{Q_{ii}} \le\f$
 * `mvn_narrow_max_width` with \f$Q = S^{-1}\f$.
 *
 * \return The smallest of these widths, or 0 when a condition fails.
 */
LAPLACE_HD double mvn_narrow_rect_width(int k, const double* lo, const double* hi, const double* S) {
  double Q[9], ld_S = 0.0;
  return detail_mvn_narrow::check_and_invert(k, lo, hi, S, Q, ld_S);
}

/**
 * \ingroup mvnormal
 * \brief Doubles of workspace needed by `log_mvn_narrow_rect_log_derivs`.
 */
LAPLACE_HD int mvn_narrow_rect_scratch(int k, int N) { return detail_mvnormal::tuples_upto(k, N) * (N + 3); }

/**
 * \ingroup mvnormal
 * \brief Log probability and shift derivatives of \f$\log \Pr(lo + \delta < X \le hi + \delta)\f$ for a narrow box.
 *
 * Writes \f$\partial^\alpha \log F\f$ at \f$\delta = 0\f$ for every sorted tuple
 * \f$\alpha\f$ of length \f$n = 1..N\f$ (\f$0 \le N \le\f$ `mvn_trunc_max_order`) over
 * the \f$k\f$ coordinates, in the same lexicographic layout as `log_mvn_rect_log_derivs`
 * (`out[0] = 0`). `w` holds `mvn_narrow_rect_scratch(k, N)` doubles.
 *
 * \return \f$\log F\f$; NaN (with every `out` entry NaN) when `mvn_narrow_rect_width` is 0 or \f$N\f$ is out of range.
 */
LAPLACE_HD double log_mvn_narrow_rect_log_derivs(int k, int N, const double* lo, const double* hi, const double* S,
                                                 double* out, double* w) {
  using namespace detail_mvnormal;
  const int nf = (k >= 1 && N >= 0) ? tuples_upto(k, N) : 0;
  double Q[9], ld_S = 0.0;
  if (N < 0 || N > mvn_trunc_max_order || !(detail_mvn_narrow::check_and_invert(k, lo, hi, S, Q, ld_S) > 0.0)) {
    for (int r = 0; r < nf; ++r) out[r] = nan();
    return nan();
  }

  detail_mvn_narrow::narrow_state st;
  st.k = k;
  st.N = N;
  for (int i = 0; i < k; ++i) {
    if (lo[i] == -inf() || hi[i] == inf()) {
      st.o = i;
      st.lo_o = lo[i];
      st.hi_o = hi[i];
      st.lo_o_fin = lo[i] > -inf();
    } else {
      const int a = st.q++;
      st.idx[a] = i;
      st.h[a] = 0.5 * (hi[i] - lo[i]);
      st.c[a] = lo[i] + st.h[a];
    }
  }

  double ld = ld_S;
  if (st.o < 0) {
    for (int r = 0; r < k * k; ++r) st.W[r] = Q[r];
  } else {
    double L_I[9];
    for (int a = 0; a < st.q; ++a)
      for (int b = 0; b < st.q; ++b) L_I[a * st.q + b] = S[pk(st.idx[a], st.idx[b])];
    if (!chol(st.q, L_I, ld)) {
      for (int r = 0; r < nf; ++r) out[r] = nan();
      return nan();
    }
    chol_inverse(st.q, L_I, st.W);
    st.s = 1.0 / Kokkos::sqrt(Q[st.o * k + st.o]);
    st.nu0 = 0.0;
    for (int a = 0; a < st.q; ++a) {
      double bt = 0.0;
      for (int b = 0; b < st.q; ++b) bt += S[pk(st.o, st.idx[b])] * st.W[b * st.q + a];
      st.beta[a] = bt;
      st.nu0 += bt * st.c[a];
    }
  }
  for (int a = 0; a < st.q; ++a) {
    double ga = 0.0;
    for (int b = 0; b < st.q; ++b) ga += st.W[a * st.q + b] * st.c[b];
    st.g[a] = ga;
  }

  // Pass one: F0, lmax, and (when N >= 1) ybar.
  double lmax = -inf(), F0 = 0.0;
  double ybar[3] = {0.0, 0.0, 0.0};
  double y[3] = {0.0, 0.0, 0.0}, mu[mvn_trunc_max_order + 1];
  int p[3] = {0, 0, 0};
  for (;;) {
    double v = 0.0;
    const double lw = st.node(p, y, mu, v);
    if (lw > -inf()) {
      if (lw > lmax) {
        if (F0 > 0.0) {
          const double r = math::exp(lmax - lw);
          F0 *= r;
          if (N >= 1)
            for (int i = 0; i < k; ++i) ybar[i] *= r;
        }
        lmax = lw;
      }
      const double wt = v * math::exp(lw - lmax);
      F0 += wt;
      if (N >= 1)
        for (int i = 0; i < k; ++i) ybar[i] += wt * y[i];
    }
    int a = st.q - 1;
    while (a >= 0 && ++p[a] == detail_mvn_narrow::points) {
      p[a] = 0;
      --a;
    }
    if (a < 0) break;
  }

  if (!(F0 > 0.0)) {
    for (int r = 0; r < nf; ++r) out[r] = nan();
    return -inf();
  }

  double sum_log_h = 0.0, gc = 0.0;
  for (int a = 0; a < st.q; ++a) {
    sum_log_h += math::log(st.h[a]);
    gc += st.g[a] * st.c[a];
  }
  const double lF = lmax + math::log(F0) + sum_log_h - 0.5 * ld - st.q * half_log_2pi - 0.5 * gc;
  out[0] = 0.0;
  if (N == 0) return lF;

  for (int i = 0; i < k; ++i) ybar[i] /= F0;

  // Pass two (N >= 2): central moments of u = Q (X - mean) contracted at every node.
  if (N >= 2) {
    double* M = w;
    int* last = reinterpret_cast<int*>(M + nf);
    double* P = M + 2 * nf;
    M[0] = 1.0;
    for (int r = 1; r < nf; ++r) M[r] = 0.0;

    last[0] = 0;
    {
      int dst = 1;
      for (int n = 1; n <= N; ++n) {
        const int p0 = tuples_upto(k, n - 2), p1 = tuples_upto(k, n - 1);
        for (int idx_p = p0; idx_p < p1; ++idx_p)
          for (int j = last[idx_p]; j < k; ++j) last[dst++] = j;
      }
    }

    double b_vec[3] = {0.0, 0.0, 0.0};
    if (st.o >= 0)
      for (int i = 0; i < k; ++i) b_vec[i] = Q[i * k + st.o] * st.s;

    for (int a = 0; a < st.q; ++a) p[a] = 0;
    const int stride = N + 1;
    for (;;) {
      double v = 0.0;
      const double lw = st.node(p, y, mu, v);
      if (lw > -inf()) {
        const double wt = v * math::exp(lw - lmax) / F0;
        double d[3], a_vec[3];
        for (int i = 0; i < k; ++i) d[i] = y[i] - ybar[i];
        for (int i = 0; i < k; ++i) {
          double av = 0.0;
          for (int j = 0; j < k; ++j) av += Q[i * k + j] * d[j];
          a_vec[i] = av;
        }
        if (st.o < 0) {
          P[0] = 1.0;
          for (int n = 1; n <= N; ++n) {
            const int p0 = tuples_upto(k, n - 2), p1 = tuples_upto(k, n - 1);
            int dst = p1;
            for (int idx_p = p0; idx_p < p1; ++idx_p) {
              const double pp = P[idx_p];
              for (int j = last[idx_p]; j < k; ++j) {
                const double val = pp * a_vec[j];
                P[dst] = val;
                if (n >= 2) M[dst] += wt * val;
                ++dst;
              }
            }
          }
        } else {
          P[0] = 1.0;
          for (int n = 1; n <= N; ++n) {
            const int p0 = tuples_upto(k, n - 2), p1 = tuples_upto(k, n - 1);
            int dst = p1;
            for (int idx_p = p0; idx_p < p1; ++idx_p) {
              const double* sp = P + idx_p * stride;
              for (int j = last[idx_p]; j < k; ++j) {
                double* dp = P + dst * stride;
                const double aj = a_vec[j], bj = b_vec[j];
                dp[0] = sp[0] * aj;
                for (int r = 1; r < n; ++r) dp[r] = sp[r] * aj + sp[r - 1] * bj;
                dp[n] = sp[n - 1] * bj;
                if (n >= 2) {
                  double sum = dp[0];
                  for (int r = 2; r <= n; ++r) sum += dp[r] * mu[r];
                  M[dst] += wt * sum;
                }
                ++dst;
              }
            }
          }
        }
      }
      int a = st.q - 1;
      while (a >= 0 && ++p[a] == detail_mvn_narrow::points) {
        p[a] = 0;
        --a;
      }
      if (a < 0) break;
    }

    log_and_normalized(k, N, false, out, M);
    for (int n = 3; n <= N; n += 2) {
      const int b0 = tuples_upto(k, n - 1), b1 = tuples_upto(k, n);
      for (int r = b0; r < b1; ++r) out[r] = -out[r];
    }
    int pos = tuples_upto(k, 1);
    for (int i = 0; i < k; ++i)
      for (int j = i; j < k; ++j) out[pos++] -= Q[i * k + j];
  }

  // Order one: -Q (a + ybar), where a_i = c_i for i in I and a_o = e_o.
  double a0[3];
  for (int a = 0; a < st.q; ++a) a0[st.idx[a]] = st.c[a];
  if (st.o >= 0) a0[st.o] = st.lo_o_fin ? st.lo_o : st.hi_o;
  for (int i = 0; i < k; ++i) {
    double val = 0.0;
    for (int j = 0; j < k; ++j) val += Q[i * k + j] * (a0[j] + ybar[j]);
    out[1 + i] = -val;
  }
  return lF;
}

}  // namespace laplace::math
