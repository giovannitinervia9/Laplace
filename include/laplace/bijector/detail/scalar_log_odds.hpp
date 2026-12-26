// Log-odds maps of scalar_bijector (laplace::bijector::detail_scalar). Internal:
// the public interface is the member functions of scalar_bijector (scalar.hpp).
//
// For a link whose inverse F maps the real line onto (0, 1) (probit, cauchit,
// cloglog, loglog) with S = 1 - F and density f = F', the map <link>_log_odds
// maps the log-odds v of a probability p = expit(v) = 1/(1 + exp(-v)) to the
// linear predictor u for which F(u) = p:
//
//   inverse:  h(u) = psi(u) = log F(u) - log S(u),
//   forward:  g(v) = u with psi(u) = v,
//   inverse log-Jacobian:  log psi'(u) = log f(u) - log F(u) - log S(u),
//   forward log-Jacobian:  log g'(v) = log(du/dv).
//
// Both domains are the real line and all four maps are strictly increasing.
//
// Cancellation and overflow, and how each is avoided:
//   - psi(u) = log F(u) - log S(u) keeps accuracy in both tails where F or S
//     underflows; near u = 0 (|u| < 1), probit and cauchit use
//     log1p(e) - log1p(-e) with e = erf(u / sqrt 2) or 2 atan(u) / pi so the
//     two logarithms do not cancel.
//   - For cloglog, H(u) = log((1 - exp(-w)) / w) with w = exp(u) avoids the
//     small-w cancellation of log(1 - exp(-w)) - u via its Bernoulli series for
//     w <= 1 (summed from k = 36 down to k = 1) and the recursion q' = q(1 - w - q)
//     for w > 1. The inverse log-Jacobian is -H(u).
//   - For probit, log psi'(u) = -(log Phi(u) + log M(u)) for u >= 0 (mirrored
//     for u < 0) evaluates the ratio S/f through log_mills without forming
//     separately cancelling terms; the forward map starts from Phi_inv_logp on
//     the smaller tail and refines with one Newton step on psi when |v| < 1,
//     with u' = big * exp(log_mills(|u|)).
//   - For cauchit, the forward map uses D = q - p and s = pi p' u in place of
//     1 + u^2, which overflows for |v| > 355: u' = t + s u with t = pi p',
//     s' = s(D + s) + t^2, and J' = D + 2 s.
#pragma once

#include <laplace/bijector/detail/scalar_helpers.hpp>

namespace laplace::bijector::detail_scalar {

// ---------------------------------------------------------------- small helpers

// C(n, k) for 0 <= k <= n <= 6, exact in integer arithmetic
LAPLACE_HD_FORCEINLINE double log_odds_binomial(int n, int k) {
  int c = 1;
  for (int i = 1; i <= k; ++i) c = c * (n - k + i) / i;
  return static_cast<double>(c);
}

// Derivatives of x -> f(-x) from those of f at -x: negate odd orders
template <int K>
LAPLACE_HD_FORCEINLINE void mirror(double* L) {
  for (int j = 1; j <= K; j += 2) L[j] = -L[j];
}

// ---------------------------------------------------------------- log tails

// L = derivatives 0..K of log F(u), U = derivatives 0..K of log(1 - F(u)),
// for F(u) = 1 / (1 + exp(-u))
template <int K>
LAPLACE_HD void logit_log_tails(double u, double* L, double* U) {
  const double au = Kokkos::fabs(u);
  const double e = m::exp(-au);
  const double l1 = Kokkos::log1p(e);
  const double inv_d = 1.0 / (1.0 + e);
  const double big = inv_d, small = e * inv_d;
  const double p = u >= 0.0 ? big : small;
  const double q = u >= 0.0 ? small : big;
  L[0] = u >= 0.0 ? -l1 : u - l1;
  U[0] = u >= 0.0 ? -u - l1 : -l1;
  if constexpr (K >= 1) {
    L[1] = q;
    U[1] = -p;
  }
  if constexpr (K >= 2) {
    const double P1 = small * big;
    L[2] = U[2] = -P1;
    if constexpr (K >= 3) {
      const double D = u == 0.0 ? 0.0 : Kokkos::copysign(Kokkos::expm1(-au) * inv_d, -u);
      L[3] = U[3] = -(P1 * D);
      if constexpr (K >= 4) L[4] = U[4] = -(P1 * (1.0 - 6.0 * P1));
      if constexpr (K >= 5) L[5] = U[5] = -(P1 * D * (1.0 - 12.0 * P1));
      if constexpr (K >= 6) L[6] = U[6] = -(P1 * (1.0 - 30.0 * P1 + 120.0 * P1 * P1));
    }
  }
}

template <int K>
LAPLACE_HD void probit_log_phi_fill(double x, double* out) {
  out[0] = m::log_Phi(x);
  if constexpr (K >= 1) out[1] = m::log_Phi_d1(x);
  if constexpr (K >= 2) out[2] = m::log_Phi_d2(x);
  if constexpr (K >= 3) out[3] = m::log_Phi_d3(x);
  if constexpr (K >= 4) out[4] = m::log_Phi_d4(x);
  if constexpr (K >= 5) out[5] = m::log_Phi_d5(x);
  if constexpr (K >= 6) out[6] = m::log_Phi_d6(x);
}

template <int K>
LAPLACE_HD void probit_log_tails(double u, double* L, double* U) {
  probit_log_phi_fill<K>(u, L);
  probit_log_phi_fill<K>(-u, U);
  mirror<K>(U);
}

// Derivatives 0..K of log(theta(x) / pi), theta(x) = atan2(1, x)
template <int K>
LAPLACE_HD void cauchit_log_upper_tail(double x, double* L) {
  const double theta = Kokkos::atan2(1.0, x);
  double T[K + 1];
  T[0] = theta;
  if constexpr (K >= 1) T[1] = -r2_dm<0>(x);
  if constexpr (K >= 2) T[2] = -r2_dm<1>(x);
  if constexpr (K >= 3) T[3] = -r2_dm<2>(x);
  if constexpr (K >= 4) T[4] = -r2_dm<3>(x);
  if constexpr (K >= 5) T[5] = -r2_dm<4>(x);
  if constexpr (K >= 6) T[6] = -r2_dm<5>(x);
  L[0] = m::log(theta / pi);
  for (int n = 0; n < K; ++n) {
    double s = T[n + 1];
    for (int i = 1; i <= n; ++i) s -= log_odds_binomial(n, i) * T[i] * L[n - i + 1];
    L[n + 1] = s / theta;
  }
}

template <int K>
LAPLACE_HD void cauchit_log_tails(double u, double* L, double* U) {
  cauchit_log_upper_tail<K>(u, U);
  cauchit_log_upper_tail<K>(-u, L);
  mirror<K>(L);
}

// Nonzero even coefficients c_(2n) = B_(2n) / (2n (2n)!), n = 1..18 (k = 2, 4, ..., 36),
// of H(u) = log((1 - exp(-w)) / w) = -w/2 + sum_(n>=1) c_(2n) w^(2n), w = exp(u),
// where B_(2n) are the Bernoulli numbers.
LAPLACE_HD_FORCEINLINE double cloglog_h_even(int n) {
  constexpr double c[18] = {
      0.041666666666666664,     -0.00034722222222222224,  5.5114638447971785e-06,
      -1.033399470899471e-07,   2.08767569878681e-09,     -4.403491782239578e-11,
      9.55895466477477e-13,     -2.1185501852016142e-14,  4.770034475709914e-16,
      -1.087434349279031e-17,   2.5040921947091955e-19,   -5.814360285755218e-21,
      1.3595027075497952e-22,   -3.1976847953705525e-24,  7.559841507792277e-26,
      -1.7952470840225633e-27,  4.279919045926073e-29,    -1.0238874835181417e-30};
  return c[n - 1];
}

// Derivatives 0..K in u of H(u) = log((1 - exp(-w)) / w), w = exp(u)
template <int K>
LAPLACE_HD void cloglog_log_lower_ratio(double u, double* H) {
  const double w = m::exp(u);
  if (w <= 1.0) {
    for (int j = 0; j <= K; ++j) H[j] = 0.0;
    const double w2 = w * w;
    for (int n = 18; n >= 1; --n) {
      const double k = static_cast<double>(2 * n);
      double term = cloglog_h_even(n);
      for (int j = 0; j <= K; ++j) {
        H[j] = H[j] * w2 + term;
        term *= k;
      }
    }
    for (int j = 0; j <= K; ++j) H[j] = H[j] * w2 - 0.5 * w;
    return;
  }
  if (w > 700.0) {
    H[0] = -u;
    if constexpr (K >= 1) H[1] = -1.0;
    for (int j = 2; j <= K; ++j) H[j] = 0.0;
    return;
  }
  H[0] = Kokkos::log1p(-m::exp(-w)) - u;
  if constexpr (K >= 1) {
    double q[K];
    q[0] = w / Kokkos::expm1(w);
    for (int n = 0; n + 1 < K; ++n) {
      double s = 0.0;
      for (int i = 0; i <= n; ++i) {
        const int r = n - i;
        const double pr = (r == 0 ? 1.0 : 0.0) - w - q[r];
        s += log_odds_binomial(n, i) * q[i] * pr;
      }
      q[n + 1] = s;
    }
    H[1] = q[0] - 1.0;
    for (int j = 2; j <= K; ++j) H[j] = q[j - 1];
  }
}

template <int K>
LAPLACE_HD void cloglog_log_tails(double u, double* L, double* U) {
  const double w = m::exp(u);
  for (int j = 0; j <= K; ++j) U[j] = -w;
  cloglog_log_lower_ratio<K>(u, L);
  if (w <= 1.0) L[0] += u;
  else L[0] = Kokkos::log1p(-m::exp(-w));
  if constexpr (K >= 1) {
    // (log F)' = w / (exp(w) - 1), small in the upper tail: 1 + H' would lose its digits there
    if (w <= 1.0) L[1] += 1.0;
    else L[1] = w > 700.0 ? 0.0 : w / Kokkos::expm1(w);
  }
}

template <int K>
LAPLACE_HD void loglog_log_tails(double u, double* L, double* U) {
  cloglog_log_tails<K>(-u, U, L);
  mirror<K>(L);
  mirror<K>(U);
}

// ---------------------------------------------------------------- inverse map and log-Jacobian

template <int K>
LAPLACE_HD void probit_psi(double u, double* P) {
  double L[K + 1], U[K + 1];
  probit_log_tails<K>(u, L, U);
  for (int j = 0; j <= K; ++j) P[j] = L[j] - U[j];
  if (Kokkos::fabs(u) < 1.0) {
    const double e = Kokkos::erf(u * dn::sqrt_half);
    P[0] = Kokkos::log1p(e) - Kokkos::log1p(-e);
  }
}

template <int K>
LAPLACE_HD void cauchit_psi(double u, double* P) {
  double L[K + 1], U[K + 1];
  cauchit_log_tails<K>(u, L, U);
  for (int j = 0; j <= K; ++j) P[j] = L[j] - U[j];
  if (Kokkos::fabs(u) < 1.0) {
    const double e = (2.0 / pi) * Kokkos::atan(u);
    P[0] = Kokkos::log1p(e) - Kokkos::log1p(-e);
  }
}

template <int K>
LAPLACE_HD void cloglog_psi(double u, double* P) {
  double L[K + 1], U[K + 1];
  cloglog_log_tails<K>(u, L, U);
  for (int j = 0; j <= K; ++j) P[j] = L[j] - U[j];
}

template <int K>
LAPLACE_HD void loglog_psi(double u, double* P) {
  cloglog_psi<K>(-u, P);
  mirror<K>(P);
  for (int j = 0; j <= K; ++j) P[j] = -P[j];
}

template <int K>
LAPLACE_HD void probit_log_psi_slope(double u, double* J) {
  const bool neg = u < 0.0;
  const double x = neg ? -u : u;
  J[0] = -(m::log_Phi(x) + m::log_mills(x));
  if constexpr (K >= 1) J[1] = -(m::log_Phi_d1(x) + m::log_mills_d1(x));
  if constexpr (K >= 2) J[2] = -(m::log_Phi_d2(x) + m::log_mills_d2(x));
  if constexpr (K >= 3) J[3] = -(m::log_Phi_d3(x) + m::log_mills_d3(x));
  if constexpr (K >= 4) J[4] = -(m::log_Phi_d4(x) + m::log_mills_d4(x));
  if constexpr (K >= 5) J[5] = -(m::log_Phi_d5(x) + m::log_mills_d5(x));
  if constexpr (K >= 6) J[6] = -(m::log_Phi_d6(x) + m::log_mills_d6(x));
  if (neg) mirror<K>(J);
}

template <int K>
LAPLACE_HD void cauchit_log_psi_slope(double u, double* J) {
  double L[K + 1], U[K + 1];
  cauchit_log_tails<K>(u, L, U);
  J[0] = -log_pi - log1p_sq(u) - L[0] - U[0];
  if constexpr (K >= 1) J[1] = -2.0 * sr_dm<0>(u) - L[1] - U[1];
  if constexpr (K >= 2) J[2] = -2.0 * sr_dm<1>(u) - L[2] - U[2];
  if constexpr (K >= 3) J[3] = -2.0 * sr_dm<2>(u) - L[3] - U[3];
  if constexpr (K >= 4) J[4] = -2.0 * sr_dm<3>(u) - L[4] - U[4];
  if constexpr (K >= 5) J[5] = -2.0 * sr_dm<4>(u) - L[5] - U[5];
  if constexpr (K >= 6) J[6] = -2.0 * sr_dm<5>(u) - L[6] - U[6];
}

template <int K>
LAPLACE_HD void cloglog_log_psi_slope(double u, double* J) {
  cloglog_log_lower_ratio<K>(u, J);
  for (int j = 0; j <= K; ++j) J[j] = -J[j];
}

template <int K>
LAPLACE_HD void loglog_log_psi_slope(double u, double* J) {
  cloglog_log_psi_slope<K>(-u, J);
  mirror<K>(J);
}

// ---------------------------------------------------------------- forward map and log-Jacobian

struct logistic_scalars {
  double e, big, small, p, q;
};

// Fill P[0..K+1] = derivatives of p = expit(v) and D[0..K] = derivatives of q - p
template <int K>
LAPLACE_HD logistic_scalars logistic_parts(double v, double* P, double* D) {
  const double av = Kokkos::fabs(v);
  const double e = m::exp(-av);
  const double inv_d = 1.0 / (1.0 + e);
  const double big = inv_d, small = e * inv_d;
  const double p = v >= 0.0 ? big : small;
  const double q = v >= 0.0 ? small : big;
  P[0] = p;
  P[1] = small * big;
  D[0] = v == 0.0 ? 0.0 : Kokkos::copysign(Kokkos::expm1(-av) * inv_d, -v);
  for (int n = 1; n <= K; ++n) {
    D[n] = -2.0 * P[n];
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += log_odds_binomial(n - 1, i) * P[i + 1] * D[n - 1 - i];
    P[n + 1] = s;
  }
  return {e, big, small, p, q};
}

// Next derivative u[n+1] from u[1..n] and J[1..n], where J = log(u')
LAPLACE_HD_FORCEINLINE double log_odds_next_u(int n, const double* u, const double* J) {
  double s = 0.0;
  for (int i = 0; i < n; ++i) s += log_odds_binomial(n - 1, i) * u[i + 1] * J[n - i];
  return s;
}

template <int K>
LAPLACE_HD void cloglog_log_odds_forward(double v, double* u, double* J) {
  double P[K + 2], D[K + 1];
  const auto lp = logistic_parts<K>(v, P, D);
  const double l1 = Kokkos::log1p(lp.e);
  if (v < 0.0) {
    const double r = lp.e == 0.0 ? 1.0 : l1 / lp.e;
    const double lr = m::log(r);
    u[0] = v + lr;
    if constexpr (K >= 1) u[1] = lp.big / r;
    J[0] = -l1 - lr;
  } else {
    const double E = v == 0.0 ? l1 : v + l1;
    u[0] = m::log(E);
    if constexpr (K >= 1) u[1] = lp.p / E;
    J[0] = -l1 - u[0];
  }
  for (int n = 1; n <= K; ++n) {
    J[n] = (n == 1 ? lp.q : -P[n - 1]) - u[n];
    if (n < K) u[n + 1] = log_odds_next_u(n, u, J);
  }
}

template <int K>
LAPLACE_HD void loglog_log_odds_forward(double v, double* u, double* J) {
  cloglog_log_odds_forward<K>(-v, u, J);
  mirror<K>(u);
  mirror<K>(J);
  for (int j = 0; j <= K; ++j) u[j] = -u[j];
}

template <int K>
LAPLACE_HD void probit_log_odds_forward(double v, double* u, double* J) {
  double P[K + 2], D[K + 1];
  const auto lp = logistic_parts<K>(v, P, D);
  const double av = Kokkos::fabs(v);
  const double l1 = Kokkos::log1p(lp.e);
  double u0 = v == 0.0 ? 0.0 : m::Phi_inv_logp(-av - l1);
  if (v > 0.0) u0 = -u0;
  if (v != 0.0 && av < 1.0) {
    double ps[2];
    probit_psi<1>(u0, ps);
    u0 -= (ps[0] - v) / ps[1];
  }
  u[0] = u0;
  const double m0 = m::log_mills(Kokkos::fabs(u0));
  if constexpr (K >= 1) u[1] = lp.big * m::exp(m0);
  J[0] = -l1 + m0;
  for (int n = 1; n <= K; ++n) {
    double s = D[n - 1];
    for (int i = 0; i < n; ++i) s += log_odds_binomial(n - 1, i) * u[i] * u[n - i];
    J[n] = s;
    if (n < K) u[n + 1] = log_odds_next_u(n, u, J);
  }
}

template <int K>
LAPLACE_HD void cauchit_log_odds_forward(double v, double* u, double* J) {
  double P[K + 2], D[K + 1];
  const auto lp = logistic_parts<K>(v, P, D);
  const double av = Kokkos::fabs(v);
  const double l1 = Kokkos::log1p(lp.e);
  double u0;
  if (v == 0.0) {
    u0 = 0.0;
  } else if (Kokkos::isinf(v)) {
    u0 = v;
  } else {
    const double ps = pi * lp.small;
    const double au0 = ps < 0.8 ? 1.0 / Kokkos::tan(ps) : Kokkos::tan(0.5 * pi * Kokkos::fabs(D[0]));
    u0 = v >= 0.0 ? au0 : -au0;
  }
  u[0] = u0;
  J[0] = log_pi - (av + 2.0 * l1) + log1p_sq(u0);
  if constexpr (K >= 1) {
    double t[K], s[K];
    for (int n = 0; n < K; ++n) t[n] = pi * P[n + 1];
    s[0] = t[0] * u0;
    for (int n = 1; n < K; ++n) {
      double sum = 0.0;
      for (int i = 0; i < n; ++i) {
        sum += log_odds_binomial(n - 1, i) * (s[i] * (D[n - 1 - i] + s[n - 1 - i]) + t[i] * t[n - 1 - i]);
      }
      s[n] = sum;
    }
    u[1] = t[0] + s[0] * u0;
    for (int n = 1; n <= K; ++n) {
      J[n] = D[n - 1] + 2.0 * s[n - 1];
      if (n < K) u[n + 1] = log_odds_next_u(n, u, J);
    }
  }
}

// ---------------------------------------------------------------- entry points for scalar.hpp

template <int K>
LAPLACE_HD double probit_log_odds_fwd(double v) {
  if constexpr (K == 0) {
    if (Kokkos::isinf(v)) return v;
  }
  double u[K + 1], J[K + 1];
  probit_log_odds_forward<K>(v, u, J);
  return u[K];
}
template <int K>
LAPLACE_HD double probit_log_odds_inv(double u) {
  if constexpr (K == 0) {
    if (Kokkos::isinf(u)) return u;
  }
  double P[K + 1];
  probit_psi<K>(u, P);
  return P[K];
}
template <int K>
LAPLACE_HD double probit_log_odds_fwd_lj(double v) {
  double u[K + 1], J[K + 1];
  probit_log_odds_forward<K>(v, u, J);
  return J[K];
}
template <int K>
LAPLACE_HD double probit_log_odds_inv_lj(double u) {
  double J[K + 1];
  probit_log_psi_slope<K>(u, J);
  return J[K];
}

template <int K>
LAPLACE_HD double cauchit_log_odds_fwd(double v) {
  if constexpr (K == 0) {
    if (Kokkos::isinf(v)) return v;
  }
  double u[K + 1], J[K + 1];
  cauchit_log_odds_forward<K>(v, u, J);
  return u[K];
}
template <int K>
LAPLACE_HD double cauchit_log_odds_inv(double u) {
  if constexpr (K == 0) {
    if (Kokkos::isinf(u)) return u;
  }
  double P[K + 1];
  cauchit_psi<K>(u, P);
  return P[K];
}
template <int K>
LAPLACE_HD double cauchit_log_odds_fwd_lj(double v) {
  double u[K + 1], J[K + 1];
  cauchit_log_odds_forward<K>(v, u, J);
  return J[K];
}
template <int K>
LAPLACE_HD double cauchit_log_odds_inv_lj(double u) {
  double J[K + 1];
  cauchit_log_psi_slope<K>(u, J);
  return J[K];
}

template <int K>
LAPLACE_HD double cloglog_log_odds_fwd(double v) {
  if constexpr (K == 0) {
    if (Kokkos::isinf(v)) return v;
  }
  double u[K + 1], J[K + 1];
  cloglog_log_odds_forward<K>(v, u, J);
  return u[K];
}
template <int K>
LAPLACE_HD double cloglog_log_odds_inv(double u) {
  if constexpr (K == 0) {
    if (Kokkos::isinf(u)) return u;
  }
  double P[K + 1];
  cloglog_psi<K>(u, P);
  return P[K];
}
template <int K>
LAPLACE_HD double cloglog_log_odds_fwd_lj(double v) {
  double u[K + 1], J[K + 1];
  cloglog_log_odds_forward<K>(v, u, J);
  return J[K];
}
template <int K>
LAPLACE_HD double cloglog_log_odds_inv_lj(double u) {
  double J[K + 1];
  cloglog_log_psi_slope<K>(u, J);
  return J[K];
}

template <int K>
LAPLACE_HD double loglog_log_odds_fwd(double v) {
  if constexpr (K == 0) {
    if (Kokkos::isinf(v)) return v;
  }
  double u[K + 1], J[K + 1];
  loglog_log_odds_forward<K>(v, u, J);
  return u[K];
}
template <int K>
LAPLACE_HD double loglog_log_odds_inv(double u) {
  if constexpr (K == 0) {
    if (Kokkos::isinf(u)) return u;
  }
  double P[K + 1];
  loglog_psi<K>(u, P);
  return P[K];
}
template <int K>
LAPLACE_HD double loglog_log_odds_fwd_lj(double v) {
  double u[K + 1], J[K + 1];
  loglog_log_odds_forward<K>(v, u, J);
  return J[K];
}
template <int K>
LAPLACE_HD double loglog_log_odds_inv_lj(double u) {
  double J[K + 1];
  loglog_log_psi_slope<K>(u, J);
  return J[K];
}

}  // namespace laplace::bijector::detail_scalar
