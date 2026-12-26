// The derivatives in the parameters of log F and log(1 - F) of a discrete law that is a Poisson
// mixture, by one quadrature over the mixing law (laplace::distrib).
//
//   distrib_poisson_mixing_law                 the declared property: none, gamma, inverse_gaussian
//   log_cdf_dk_by_poisson_mixture<K>(d, y)     d^K log F(y), K = 1..6
//   log_ccdf_dk_by_poisson_mixture<K>(d, y)    d^K log(1 - F(y))
//
// Y | lambda ~ Poisson(lambda), lambda ~ g(.; mu, omega). With P(a, x) the regularized lower
// incomplete gamma function, the upper tail at the count k is
//
//   S(k) = P(Y > k) = int_0^inf P(k + 1, lambda) g(lambda) dlambda,
//
// and the weight P(k + 1, .) is free of the parameters, so every parameter derivative falls on g. A law
// declares its mixing law (static constexpr distrib_poisson_mixing_law poisson_mixing_law) and gives the
// mixing law's shape omega and the ratio omega / mu as functions of its own parameters, with their
// partials to order K, each in closed form (poisson_mixing_shape_dk<K>), since a ratio formed here
// would leave rounding where the law's partials vanish exactly (negbin1: 1 / theta has none in mu);
// the mixing law's mean is the law's first parameter mu:
//
//   gamma             shape a = omega, rate b = omega / mu
//   inverse_gaussian  mean mu, shape nu = mu^2 f(rho), rho = omega / mu, f(rho) = sqrt(1 + rho^2) - 1
//
// The density is written g = omega g_reg, so that S = omega S_reg with S_reg regular where omega
// vanishes (the heavy-tailed end). log g_reg(lambda) - log g_reg(lambda_0), lambda_0 = k + 1, is
// e_1 phi_1 + e_2 phi_2 + e_3 phi_3 with phi_1 = log(lambda / lambda_0), phi_2 = lambda - lambda_0,
// phi_3 = 1 / lambda - 1 / lambda_0, whose coefficients e_i and the centre log g_reg(lambda_0) carry
// all the dependence on (mu, omega); their partials are formed once per call, the gamma's centre in the
// deviance form -a D(lambda_0 / mu) - (1/2) log(2 pi a) - delta(a) - log lambda_0 at a >= 1 (D the
// unit deviance, delta Stirling's error), which has no cancellation of order a log a. At each node the
// Bell polynomial of the linear form gives d_U g_reg / g_reg; the moments are accumulated in ratio space.
//
// The integral is taken in t = log lambda by Gauss-Legendre panels of 16 nodes (the legendre16 table,
// no table of its own): over the window [lambda_a, lambda_b] in which the weight rises from e^cut S to
// 1 - e^cut, in panels of width min(1, 4.5 / sqrt(k + 1)), then over [lambda_b, lambda_e] with weight
// 1, the mixing law's own tail, in panels of its peak width, lambda_e where lambda^p e^(-r lambda) has
// fallen e^cut below its largest value beyond lambda_b (p = a - 1 + K and r = b for the gamma,
// p = K - 3/2 and r = f(rho) / 2 for the inverse Gaussian). cut = -40 - 6 K. A piece of more than
// 4096 panels, an infinite end among them, gives NaN in every component.
//
// S is always the side integrated. log F follows from F = 1 - omega S_reg, the derivatives of
// omega S_reg formed by Leibniz's rule in ratio space. The route is accurate when k >= mu and the mixing
// law is wider than the Poisson weight; for k < mu, F is formed as a difference and the route loses
// digits. The laws that declare a mixing law take this route from their log_cdf_dK and log_ccdf_dK
// members when the walk the generic sum would take on the upper tail exceeds a cut and k >= mu, and
// log_cdf_dk_by_sum() otherwise (detail_poisson_mixture::log_side_dk_by_rule). The values log F and
// log(1 - F) come from the same quadrature through detail_poisson_mixture::log_side_by_rule.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/generic_cdf.hpp>
#include <laplace/distrib/generic_info.hpp>
#include <laplace/distrib/invgauss.hpp>
#include <laplace/math/chain_pair.hpp>
#include <laplace/math/faa_di_bruno.hpp>
#include <laplace/math/incomplete_gamma.hpp>
#include <laplace/math/incomplete_inverse.hpp>
#include <laplace/math/polygamma.hpp>
#include <laplace/math/quadrature.hpp>
#include <laplace/math/stirling.hpp>

#include <Kokkos_Core.hpp>

namespace laplace::distrib {

/**
 * \ingroup distrib_generic
 * \brief The law of the Poisson rate of a discrete law that is a Poisson mixture, declared by the law.
 *
 * A law declares it as `static constexpr distrib_poisson_mixing_law poisson_mixing_law` together with
 * the member `poisson_mixing_shape_dk<K>(shape, ratio)`, which fills the mixing law's shape \f$\omega\f$
 * and \f$\omega/\mu\f$ with their partials in the law's two parameters. The mixing law's mean is the law's first parameter.
 */
enum class distrib_poisson_mixing_law : int {
  none,             ///< not a Poisson mixture
  gamma,            ///< gamma of shape \f$\omega\f$ and rate \f$\omega/\mu\f$
  inverse_gaussian  ///< inverse Gaussian of mean \f$\mu\f$ and shape \f$\mu^2(\sqrt{1 + (\omega/\mu)^2} - 1)\f$
};

namespace detail_poisson_mixture {

using math::detail_chain_pair::pair_index;

LAPLACE_HD_FORCEINLINE constexpr int pair_count(int K) { return ((K + 1) * (K + 2)) / 2; }

// panel widths in t = log lambda and the relative cut at order 0 (minus 6 per order)
inline constexpr double panel_max = 1.0;
inline constexpr double window_width = 4.5;
inline constexpr double log_cut_base = -40.0;
// a piece with more panels than this is not integrated: NaN
inline constexpr double max_panels = 4096.0;

// the walk the generic sum would take on the upper tail, (38.1 + ln(1/(1 - q))) / (1 - q),
// q = 1 / (1 + rate) the limit ratio of consecutive masses
LAPLACE_HD_FORCEINLINE double predicted_walk(double rate) {
  const double omq = rate / (1.0 + rate);
  return (38.1 + math::log(1.0 / omq)) / omq;
}

// f(rho) = sqrt(1 + rho^2) - 1 without cancellation
LAPLACE_HD_FORCEINLINE double ig_f(double rho) { return rho * rho / (1.0 + Kokkos::sqrt(1.0 + rho * rho)); }

// the rate of the mixing law's exponential tail, from the shape's value alone
template <distrib_poisson_mixing_law L>
LAPLACE_HD_FORCEINLINE double mixing_rate(double ratio) {
  if constexpr (L == distrib_poisson_mixing_law::gamma) return ratio;
  else return 0.5 * ig_f(ratio);
}

// d^n (f o g) for n = 1..6, f and g their derivatives (one function per order in math/faa_di_bruno.hpp)
LAPLACE_HD_FORCEINLINE double chain_n(int n, const double* f, const double* g) {
  switch (n) {
    case 1: return math::chain_rule_d1(f, g);
    case 2: return math::chain_rule_d2(f, g);
    case 3: return math::chain_rule_d3(f, g);
    case 4: return math::chain_rule_d4(f, g);
    case 5: return math::chain_rule_d5(f, g);
    default: return math::chain_rule_d6(f, g);
  }
}

// out[pair] = d (f o u) for every order 1..K, f[0..K] the outer derivatives, u a pair array
template <int K>
LAPLACE_HD void compose_scalar_all(const double* f, const double* u, double* out) {
  double o[K + 1];
  if constexpr (K >= 1) { math::chain_rule_pair_scalar_dk<1>(f, u, o); for (int j = 0; j <= 1; ++j) out[pair_index(1 - j, j)] = o[j]; }
  if constexpr (K >= 2) { math::chain_rule_pair_scalar_dk<2>(f, u, o); for (int j = 0; j <= 2; ++j) out[pair_index(2 - j, j)] = o[j]; }
  if constexpr (K >= 3) { math::chain_rule_pair_scalar_dk<3>(f, u, o); for (int j = 0; j <= 3; ++j) out[pair_index(3 - j, j)] = o[j]; }
  if constexpr (K >= 4) { math::chain_rule_pair_scalar_dk<4>(f, u, o); for (int j = 0; j <= 4; ++j) out[pair_index(4 - j, j)] = o[j]; }
  if constexpr (K >= 5) { math::chain_rule_pair_scalar_dk<5>(f, u, o); for (int j = 0; j <= 5; ++j) out[pair_index(5 - j, j)] = o[j]; }
  if constexpr (K >= 6) { math::chain_rule_pair_scalar_dk<6>(f, u, o); for (int j = 0; j <= 6; ++j) out[pair_index(6 - j, j)] = o[j]; }
}

// out[pair] = d G(u0, u1) for every order 1..K
template <int K>
LAPLACE_HD void compose_pair_all(const double* G, const double* u0, const double* u1, double* out) {
  double o[K + 1];
  if constexpr (K >= 1) { math::chain_rule_pair_dk<1>(G, u0, u1, o); for (int j = 0; j <= 1; ++j) out[pair_index(1 - j, j)] = o[j]; }
  if constexpr (K >= 2) { math::chain_rule_pair_dk<2>(G, u0, u1, o); for (int j = 0; j <= 2; ++j) out[pair_index(2 - j, j)] = o[j]; }
  if constexpr (K >= 3) { math::chain_rule_pair_dk<3>(G, u0, u1, o); for (int j = 0; j <= 3; ++j) out[pair_index(3 - j, j)] = o[j]; }
  if constexpr (K >= 4) { math::chain_rule_pair_dk<4>(G, u0, u1, o); for (int j = 0; j <= 4; ++j) out[pair_index(4 - j, j)] = o[j]; }
  if constexpr (K >= 5) { math::chain_rule_pair_dk<5>(G, u0, u1, o); for (int j = 0; j <= 5; ++j) out[pair_index(5 - j, j)] = o[j]; }
  if constexpr (K >= 6) { math::chain_rule_pair_dk<6>(G, u0, u1, o); for (int j = 0; j <= 6; ++j) out[pair_index(6 - j, j)] = o[j]; }
}

// log of a positive pair array: log u and its partials
template <int K>
LAPLACE_HD void log_of(const double* u, double* out) {
  double fo[K + 1];
  fo[0] = math::log(u[0]);
  double f = 1.0, p = 1.0 / u[0];  // (-1)^(n-1) (n-1)! / u^n
  for (int n = 1; n <= K; ++n) {
    fo[n] = ((n % 2) ? 1.0 : -1.0) * f * p;
    f *= n;
    p /= u[0];
  }
  for (int i = 0; i < pair_count(K); ++i) out[i] = 0.0;
  out[0] = fo[0];
  compose_scalar_all<K>(fo, u, out);
}

// x * y of two pair arrays (Leibniz in both variables)
template <int K>
LAPLACE_HD void pair_product(const double* x, const double* y, double* out) {
  for (int i = 0; i <= K; ++i)
    for (int j = 0; i + j <= K; ++j) {
      double s = 0.0, bi = 1.0;
      for (int i2 = 0; i2 <= i; ++i2) {
        double bj = 1.0;
        for (int j2 = 0; j2 <= j; ++j2) {
          s += bi * bj * x[pair_index(i2, j2)] * y[pair_index(i - i2, j - j2)];
          bj = bj * (j - j2) / (j2 + 1.0);
        }
        bi = bi * (i - i2) / (i2 + 1.0);
      }
      out[pair_index(i, j)] = s;
    }
}

// the point z beyond which lambda^p e^(-r lambda) has fallen e^-cut below its largest value on [x, inf)
LAPLACE_HD_FORCEINLINE double tail_end_power(double x, double cut, double p, double r) {
  const double xr = (p > 0.0 && p / r > x) ? p / r : x;
  double z = xr + cut / r;
  if (p > 0.0)
    for (int it = 0; it < 8; ++it) {  // Newton on h(z) = p log(z / xr) - r (z - xr) + cut, decreasing beyond xr
      const double h = p * math::log(z / xr) - r * (z - xr) + cut;
      z -= h / (p / z - r);
    }
  return z;
}

// The pieces of a mixing law at lambda_0, in the pair layout of math/chain_pair.hpp up to order K
// (index 0 the value): the coefficients e[3], omega and log omega, the centre log g_reg(lambda_0).
template <int K>
struct mixing_pieces {
  static constexpr int NP = pair_count(K);
  double e[3][NP], omega[NP], log_omega[NP], centre[NP];
  double rate;        // the exponential rate of the mixing tail
  double tail_power;  // p of tail_end_power at order K
  double peak_width;  // the scale of the mixing density's peak in t, for the tail's panels
  double log_ccdf_at; // log of the mixing law's upper tail at lambda_0
};

// gamma of shape a = omega (A), rate b = omega / mu (B); g = a g_reg, g_reg = b^a lambda^(a-1) e^(-b lambda) / Gamma(a + 1)
template <int K>
LAPLACE_HD void gamma_pieces(double mu, const double* A, const double* B, double lam0, mixing_pieces<K>& g) {
  constexpr int NP = pair_count(K);
  const double a = A[0], b = B[0], l0 = math::log(lam0);
  double LG[NP];
  log_of<K>(A, g.log_omega);
  double fo[K + 1];
  fo[0] = Kokkos::lgamma(1.0 + a);
  for (int n = 1; n <= K; ++n) fo[n] = math::own::polygamma(n - 1, 1.0 + a);
  for (int i = 0; i < NP; ++i) LG[i] = 0.0;
  LG[0] = fo[0];
  compose_scalar_all<K>(fo, A, LG);
  for (int i = 0; i < NP; ++i) {
    g.omega[i] = A[i];
    g.e[0][i] = A[i];
    g.e[1][i] = -B[i];
    g.e[2][i] = 0.0;
  }
  g.e[0][0] = a - 1.0;
  if (a >= 1.0) {
    // -a D(lambda_0 / mu) - log lambda_0 + C(a), C(a) = -(1/2) log(2 pi a) - delta(a)
    double cv[K + 1];
    cv[0] = -0.5 * math::log(2.0 * 3.141592653589793 * a) - math::stirling_error(a);
    double f = 1.0, p = 1.0 / a;  // (-1)^(n-1) (n-1)! / a^n
    for (int n = 1; n <= K; ++n) {
      double dn = 0.0;
      switch (n) {
        case 1: dn = math::stirling_error_d1(a); break;
        case 2: dn = math::stirling_error_d2(a); break;
        case 3: dn = math::stirling_error_d3(a); break;
        case 4: dn = math::stirling_error_d4(a); break;
        case 5: dn = math::stirling_error_d5(a); break;
        default: dn = math::stirling_error_d6(a); break;
      }
      cv[n] = -0.5 * ((n % 2) ? 1.0 : -1.0) * f * p - dn;
      f *= n;
      p /= a;
    }
    double C[NP], Dv[K + 1];
    for (int i = 0; i < NP; ++i) C[i] = 0.0;
    C[0] = cv[0];
    compose_scalar_all<K>(cv, A, C);
    // D(lambda_0 / mu) in mu: D^(i) = -(-1)^i (i-1)! (mu - i lambda_0) / mu^(i+1), i >= 1
    Dv[0] = detail_gamma1::deviance_unit(lam0, mu);
    double fi = 1.0, pi = 1.0 / (mu * mu);
    for (int i = 1; i <= K; ++i) {
      Dv[i] = -((i % 2) ? -1.0 : 1.0) * fi * (mu - i * lam0) * pi;
      fi *= i;
      pi /= mu;
    }
    for (int n = 0; n <= K; ++n)
      for (int j = 0; j <= n; ++j) {
        const int i = n - j;
        double s = 0.0, bc = 1.0;
        for (int i2 = 0; i2 <= i; ++i2) {  // sum_i2 C(i, i2) d^(i2, j) a  D^(i - i2)
          s += bc * A[pair_index(i2, j)] * Dv[i - i2];
          bc = bc * (i - i2) / (i2 + 1.0);
        }
        g.centre[pair_index(i, j)] = C[pair_index(i, j)] - s;
      }
    g.centre[0] -= l0;
  } else {
    // a log b - lgamma(a + 1) + (a - 1) log lambda_0 - b lambda_0
    double LB[NP], AlogB[NP];
    log_of<K>(B, LB);
    pair_product<K>(A, LB, AlogB);
    for (int i = 0; i < NP; ++i) g.centre[i] = AlogB[i] - LG[i] + A[i] * l0 - B[i] * lam0;
    g.centre[0] = AlogB[0] - LG[0] + (a - 1.0) * l0 - b * lam0;
  }
  g.rate = b;
  g.tail_power = a - 1.0 + K;
  g.peak_width = a > 1.0 ? 1.0 / Kokkos::sqrt(a) : 1.0;
  g.log_ccdf_at = math::log_gamma_q(a, b * lam0);
}

// inverse Gaussian of mean mu and shape nu = mu^2 f(rho), rho = omega / mu; omega is the factor g = omega g_reg:
// log g_reg = -(1/2) m(rho) - (1/2) log(2 pi lambda^3) - f(rho) (lambda - mu)^2 / (2 lambda), m = log(1 + sqrt(1 + rho^2)),
// centred: -(3/2) phi_1 - c1 phi_2 - c2 phi_3, c1 = f(rho) / 2, c2 = mu^2 f(rho) / 2.
template <int K>
LAPLACE_HD void inverse_gaussian_pieces(double mu, const double* A, const double* R, double lam0, mixing_pieces<K>& g) {
  constexpr int NP = pair_count(K);
  const double rho = R[0], u = 1.0 + rho * rho, sq = Kokkos::sqrt(u);
  // derivatives in rho of sqrt(1 + rho^2), by Faa di Bruno over sqrt(u), u = 1 + rho^2
  double fo[K + 2], gi[K + 2], sd[K + 1];
  fo[0] = sq;
  for (int n = 1; n <= K; ++n) fo[n] = fo[n - 1] * (1.5 - n) / u;
  gi[0] = u;
  gi[1] = 2.0 * rho;
  gi[2] = 2.0;
  for (int n = 3; n <= K + 1; ++n) gi[n] = 0.0;
  sd[0] = sq;
  for (int n = 1; n <= K; ++n) sd[n] = chain_n(n, fo, gi);
  // f = sqrt(1 + rho^2) - 1, m = log(1 + sqrt(1 + rho^2))
  double fr[K + 1], mr[K + 1], lo[K + 2], vi[K + 2];
  fr[0] = ig_f(rho);
  for (int n = 1; n <= K; ++n) fr[n] = sd[n];
  const double v = 1.0 + sq;
  lo[0] = math::log(v);
  double fct = 1.0, vp = v;
  for (int n = 1; n <= K; ++n) {
    lo[n] = ((n % 2) ? 1.0 : -1.0) * fct / vp;
    fct *= n;
    vp *= v;
  }
  vi[0] = v;
  for (int n = 1; n <= K; ++n) vi[n] = sd[n];
  vi[K + 1] = 0.0;
  mr[0] = lo[0];
  for (int n = 1; n <= K; ++n) mr[n] = chain_n(n, lo, vi);
  // the inner maps: rho = omega / mu (R) and mu itself
  double U0[NP];
  for (int i = 0; i < NP; ++i) U0[i] = 0.0;
  U0[0] = mu;
  U0[pair_index(1, 0)] = 1.0;
  double C1[NP], C2[NP], Mm[NP], Cb[NP], G[NP], fh[K + 1], h[K + 1];
  for (int i = 0; i < NP; ++i) C1[i] = C2[i] = Mm[i] = Cb[i] = 0.0;
  for (int n = 0; n <= K; ++n) fh[n] = 0.5 * fr[n];
  C1[0] = fh[0];
  compose_scalar_all<K>(fh, R, C1);
  Mm[0] = mr[0];
  compose_scalar_all<K>(mr, R, Mm);
  // c2 = u0^2 f(u1) / 2: G[i, j] = (u0^2)^(i) f^(j) / 2
  for (int i = 0; i < NP; ++i) G[i] = 0.0;
  const double sqd[3] = {mu * mu, 2.0 * mu, 2.0};
  for (int i = 0; i <= 2 && i <= K; ++i)
    for (int j = 0; i + j <= K; ++j) G[pair_index(i, j)] = sqd[i] * fh[j];
  C2[0] = G[0];
  compose_pair_all<K>(G, U0, R, C2);
  // f(rho) (-(lam0 - mu)^2 / (2 lam0)): G[i, j] = h^(i)(mu) f^(j)
  for (int i = 0; i <= K; ++i) h[i] = 0.0;
  h[0] = -(lam0 - mu) * (lam0 - mu) / (2.0 * lam0);
  if (K >= 1) h[1] = (lam0 - mu) / lam0;
  if (K >= 2) h[2] = -1.0 / lam0;
  for (int i = 0; i < NP; ++i) G[i] = 0.0;
  for (int i = 0; i <= 2 && i <= K; ++i)
    for (int j = 0; i + j <= K; ++j) G[pair_index(i, j)] = h[i] * fr[j];
  Cb[0] = G[0];
  compose_pair_all<K>(G, U0, R, Cb);
  for (int i = 0; i < NP; ++i) {
    g.e[0][i] = 0.0;
    g.e[1][i] = -C1[i];
    g.e[2][i] = -C2[i];
    g.centre[i] = -0.5 * Mm[i] + Cb[i];
    g.omega[i] = A[i];
  }
  g.e[0][0] = -1.5;
  g.centre[0] = -0.5 * Mm[0] - 0.5 * math::log(2.0 * 3.141592653589793 * lam0 * lam0 * lam0) + Cb[0];
  log_of<K>(A, g.log_omega);
  const double nu = mu * mu * fr[0];
  g.rate = C1[0];
  g.tail_power = K - 1.5;
  g.peak_width = 1.0;
  g.log_ccdf_at = detail_invgauss::log_ccdf_value(lam0, mu, 1.0 / nu);
}

// the multi-index of a mask over the K slots of component j (K - j slots in mu, then j in the second)
LAPLACE_HD_FORCEINLINE int mask_pair(int K, int j, int mask) {
  int i = 0, jj = 0;
  for (int b = 0; b < K; ++b)
    if (mask >> b & 1) ++(b < K - j ? i : jj);
  return pair_index(i, jj);
}

// The quadrature: A[m] = int w(lambda) g_reg(lambda) / g_reg(lambda_0) B_m dt / lambda_0 over every
// multi-index m of order 0..K (pair layout), over [ta, te], the weight P(k + 1, lambda) up to tb and 1
// beyond. Returns false (every A[m] NaN) when a piece would take more than max_panels panels.
template <int K>
LAPLACE_HD bool mixture_moments(const mixing_pieces<K>& g, double k, double ta, double tb, double te, double* A) {
  constexpr int P = 2;
  constexpr int M = detail_generic::mi_count<P, K>();
  constexpr int NV = detail_generic::log_density_partials<P, K>::offset(K + 1);
  static_assert(M == pair_count(K), "the pair layout is the mi layout for two parameters");
  const detail_generic::bell_table<P, K> tb_;
  for (int m = 0; m < M; ++m) A[m] = 0.0;
  const double a1 = k + 1.0, lam0 = k + 1.0, t0 = math::log(lam0);
  const double ht = panel_max * g.peak_width;
  const double hw = Kokkos::fmin(panel_max, window_width / Kokkos::sqrt(a1));
  for (int piece = 0; piece < 2; ++piece) {
    const double lo = piece == 0 ? ta : tb, hi = piece == 0 ? tb : te;
    // the guard also catches an infinite or NaN end: the cast of inf to int differs between host and device
    const double npd = Kokkos::ceil((hi - lo) / (piece == 0 ? hw : ht));
    if (!(npd <= max_panels)) {
      for (int m = 0; m < M; ++m) A[m] = math::detail::quiet_nan();
      return false;
    }
    if (!(hi > lo)) continue;
    const int np = static_cast<int>(npd);
    const double w = (hi - lo) / np;
    for (int p = 0; p < np; ++p) {
      const double c = lo + (p + 0.5) * w, hl = 0.5 * w;
      for (int i = 0; i < 16; ++i) {
        const double t = c + hl * math::quad::detail::legendre16(i);
        const double wq = hl * math::quad::detail::legendre16(16 + i);
        const double l = t - t0, lam = math::exp(t);
        const double x = lam0 * Kokkos::expm1(l), z = Kokkos::expm1(-l) / lam0;
        const double pw = piece == 0 ? math::gamma_p(a1, lam) : 1.0;
        const double L0 = g.e[0][0] * l + g.e[1][0] * x + g.e[2][0] * z;
        const double base = wq * pw * math::exp(L0 + l);
        if (!(base > 0.0)) continue;
        detail_generic::log_density_partials<P, K> L;
        for (int j = 0; j < NV; ++j) L.v[j] = g.e[0][j + 1] * l + g.e[1][j + 1] * x + g.e[2][j + 1] * z;
        double B[M];
        detail_generic::bell_all<P, K>(tb_, L, B);
        for (int m = 0; m < M; ++m) A[m] += base * B[m];
      }
    }
  }
  return true;
}

// The upper tail S(k) = omega S_reg of the count k >= 0: fills the pieces g and the moments W to order K and
// returns log S_reg; NaN when a piece of the quadrature would take more than max_panels panels.
template <int K, class D>
LAPLACE_HD double mixture_log_upper_tail(const D& d, double k, mixing_pieces<K>& g, double* W) {
  constexpr int M = pair_count(K);
  const double a1 = k + 1.0, lam0 = k + 1.0, mu = d.mu;
  double A[M], B[M];
  d.template poisson_mixing_shape_dk<K>(A, B);
  if constexpr (D::poisson_mixing_law == distrib_poisson_mixing_law::gamma) gamma_pieces<K>(mu, A, B, lam0, g);
  else inverse_gaussian_pieces<K>(mu, A, B, lam0, g);
  // the window: P(k + 1, lambda_a) <= e^cut S, S >= P(k + 1, lambda_0) G(lambda_0) >= 0.4 G(lambda_0);
  // the higher moments weigh the tails more, so the cut deepens by 6 per order
  const double log_s_low = math::log(0.4) + g.log_ccdf_at;
  const double cut = log_cut_base - 6.0 * K;
  const double lam_a = math::gamma_p_inv_logp(a1, cut + log_s_low);
  const double lam_b = math::gamma_q_inv_logq(a1, cut);
  const double lam_e = tail_end_power(lam_b, -cut, g.tail_power, g.rate);
  if (!mixture_moments<K>(g, k, math::log(lam_a), math::log(lam_b), math::log(lam_e), W)) {
    return math::detail::quiet_nan();
  }
  // log S_reg = log g_reg(lambda_0) + log lambda_0 + log W[0]
  return g.centre[0] + math::log(lam0) + math::log(W[0]);
}

// d^K log(1 - F(k)) (upper) or d^K log F(k) at the count k >= 0, by the quadrature over the mixing law
template <int K, class D>
LAPLACE_HD sym_tensor<2, K> mixture_log_side_dk(const D& d, double k, bool upper) {
  constexpr int M = pair_count(K);
  constexpr int full = (1 << K) - 1;
  sym_tensor<2, K> out;
  mixing_pieces<K> g;
  double W[M];
  const double log_sreg = mixture_log_upper_tail<K>(d, k, g, W);
  if (log_sreg != log_sreg) {
    for (int j = 0; j <= K; ++j) out[j] = math::detail::quiet_nan();
    return out;
  }
  const double log_s = g.log_omega[0] + log_sreg;
  const double log_f = Kokkos::log1p(-math::exp(log_s));
  for (int j = 0; j <= K; ++j) {
    double r[1 << K], u[1 << K];
    r[0] = 1.0;
    for (int mask = 1; mask <= full; ++mask) r[mask] = W[mask_pair(K, j, mask)] / W[0];
    detail_generic::log_tail_dk_from_ratios<K>(r, u);  // d log W
    for (int mask = 1; mask <= full; ++mask) u[mask] += g.centre[mask_pair(K, j, mask)];
    if (upper) {
      out[j] = u[full] + g.log_omega[mask_pair(K, j, full)];
      continue;
    }
    // F = 1 - omega S_reg: d_T (omega S_reg) / S_reg by Leibniz in ratio space
    double R[1 << K], rh[1 << K], rf[1 << K];
    detail_generic::ratios_from_log_tail_dk<K>(u, R);
    for (int mask = 0; mask <= full; ++mask) {
      double acc = 0.0;
      for (int sub = mask;; sub = (sub - 1) & mask) {
        acc += g.omega[sub == 0 ? 0 : mask_pair(K, j, sub)] * R[mask ^ sub];
        if (sub == 0) break;
      }
      rh[mask] = acc;
    }
    const double fac = -math::exp(log_sreg - log_f);
    rf[0] = 1.0;
    for (int mask = 1; mask <= full; ++mask) rf[mask] = fac * rh[mask];
    detail_generic::log_tail_dk_from_ratios<K>(rf, u);
    out[j] = u[full];
  }
  return out;
}

// log(1 - F(k)) (upper) or log F(k) at the count k >= 0, by the same quadrature. The pieces have no order 0: those
// of order 1 are used.
template <class D>
LAPLACE_HD double mixture_log_side(const D& d, double k, bool upper) {
  mixing_pieces<1> g;
  double W[pair_count(1)];
  const double log_sreg = mixture_log_upper_tail<1>(d, k, g, W);
  const double log_s = g.log_omega[0] + log_sreg;
  return upper ? log_s : Kokkos::log1p(-math::exp(log_s));
}

// both sides at y, the ends of the support as log_cdf_dk_by_sum() treats them
template <int K, class D>
LAPLACE_HD sym_tensor<2, K> log_side_dk_by_mixture(const D& d, double y, bool upper) {
  static_assert(D::kind == distrib_kind::discrete && D::n_params == 2, "a Poisson mixture of two parameters");
  static_assert(D::poisson_mixing_law != distrib_poisson_mixing_law::none, "the law declares no mixing law");
  sym_tensor<2, K> t;
  const bool empty = upper ? y >= d.support_upper() : y < d.support_lower();
  if (empty || y != y) {  // the side asked for has probability 0
    for (int i = 0; i < sym_tensor<2, K>::size; ++i) t[i] = math::detail::quiet_nan();
    return t;
  }
  if (upper ? y < d.support_lower() : y >= d.support_upper()) return t;  // probability 1, every derivative 0
  return mixture_log_side_dk<K>(d, Kokkos::floor(y), upper);
}

// Whether the walk that the generic sum would take on the upper tail is longer than the cut declared by the law.
template <class D>
LAPLACE_HD bool long_upper_walk(const D& d) {
  double w0[1], r0[1];
  d.template poisson_mixing_shape_dk<0>(w0, r0);
  return predicted_walk(mixing_rate<D::poisson_mixing_law>(r0[0])) > D::poisson_mixing_walk_cut;
}

// The hand-over: the quadrature over the mixing law when k >= mu and the generic sum's predicted walk exceeds the cut declared by the law, the
// generic sum otherwise. The laws' log_cdf_dK and log_ccdf_dK members call this.
template <int K, class D>
LAPLACE_HD sym_tensor<2, K> log_side_dk_by_rule(const D& d, double y, bool upper) {
  const double k = Kokkos::floor(y);
  if (k >= d.mu && k < d.support_upper() && long_upper_walk(d)) return mixture_log_side_dk<K>(d, k, upper);
  return detail_generic::log_cdf_side_dk_by_sum<K>(d, y, upper);
}

// The hand-over for the values: the rule of log_side_dk_by_rule, and below the mean, where the sum is taken on the
// lower side, the quadrature for an upper tail smaller than 1/2, which 1 - F would leave with few digits.
template <class D>
LAPLACE_HD double log_side_by_rule(const D& d, double y, bool upper) {
  const double k = Kokkos::floor(y);
  if (!(k >= 0.0 && k < d.support_upper()) || !long_upper_walk(d)) return detail_generic::log_cdf_side_by_sum(d, y, upper);
  if (k >= d.mu) return mixture_log_side(d, k, upper);
  const double lf = detail_generic::log_cdf_side_by_sum(d, y, false);
  if (!upper) return lf;
  return lf > -0.6931471805599453 ? mixture_log_side(d, k, true) : Kokkos::log1p(-math::exp(lf));
}

}  // namespace detail_poisson_mixture

/**
 * \ingroup distrib_generic
 * \brief Parameter derivatives of order \f$K\f$ of \f$\log F(y)\f$ for a Poisson mixture, by one
 * quadrature over the mixing law.
 *
 * \tparam K Derivative order (\f$1 \le K \le 6\f$).
 * \tparam D Discrete law of two parameters declaring `poisson_mixing_law`.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \return Packed symmetric tensor \c sym_tensor<2, K> of derivatives; quiet NaN in every component
 * when a piece of the quadrature would take more than 4096 panels.
 * \see log_ccdf_dk_by_poisson_mixture(), log_cdf_dk_by_sum(), distrib_poisson_mixing_law
 */
template <int K, class D>
LAPLACE_HD sym_tensor<2, K> log_cdf_dk_by_poisson_mixture(const D& d, double y) {
  return detail_poisson_mixture::log_side_dk_by_mixture<K>(d, y, false);
}

/**
 * \ingroup distrib_generic
 * \brief Parameter derivatives of order \f$K\f$ of \f$\log(1 - F(y))\f$ for a Poisson mixture, by one
 * quadrature over the mixing law.
 *
 * \tparam K Derivative order (\f$1 \le K \le 6\f$).
 * \tparam D Discrete law of two parameters declaring `poisson_mixing_law`.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \return Packed symmetric tensor \c sym_tensor<2, K> of derivatives; quiet NaN in every component
 * when a piece of the quadrature would take more than 4096 panels.
 * \see log_cdf_dk_by_poisson_mixture(), log_ccdf_dk_by_sum(), distrib_poisson_mixing_law
 */
template <int K, class D>
LAPLACE_HD sym_tensor<2, K> log_ccdf_dk_by_poisson_mixture(const D& d, double y) {
  return detail_poisson_mixture::log_side_dk_by_mixture<K>(d, y, true);
}

}  // namespace laplace::distrib
