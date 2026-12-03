// The expected information of the negative binomial in a shape r > 0 and a mean m > 0, and its
// partial derivatives to order 4 (laplace::distrib::detail_negbin). Both families of the library
// are this mass (negbin_core.hpp): negbin2 at (r, m) = (theta, mu), negbin1 at (mu / theta, mu).
//
// With x = m / r, the information has two closed blocks and one series,
//
//   I_mm = r / (m (m + r)),   I_mr = 0,
//   I_rr = psi_1(r) - E psi_1(Y + r) - m / (r (r + m)) = sum_(k >= 0) P(Y > k) / (r + k)^2 - m / (r (r + m)).
//
// The two terms of I_rr are of the size of m / r^2 while I_rr is of the size of m^2 / (2 r^4) near
// the Poisson limit (x -> 0), so any form that adds them loses a factor of 2 r^2 / m; the generic
// sum over the support loses it, and is also slow where the spread is large. I_rr is taken here
// from one of two forms, each free of that cancellation on its own side of x = shape_info_cut:
//
//   x <= 1/2, the series in x (exact; Newton's forward series of psi_1(Y + r) in Y, with the
//   factorial moments E C(Y, j) = (r)_j x^j / j! of the negative binomial and
//   Delta^j psi_1(r) = (-1)^j B(r, j) (psi(r + j) - psi(r)); the j = 1 term cancels the closed one
//   exactly):
//
//     I_rr = sum_(j >= 2) (-x)^j A_j / (j r),   A_j = sum_(i=1)^(j-1) i / (r + i),
//
//   whose terms alternate with a ratio near x, so that at most about 55 are needed at x = 1/2;
//
//   x > 1/2, the integral
//
//     I_rr = int_0^inf e^(-rt) B(t) dt,   B = (t - u)/u (1 - P) - (P - e^(-mt)),
//     u = 1 - e^(-t),  z = x u,  P = (1 + z)^(-r),  P - e^(-mt) = e^(-mt) expm1(D),
//     D = m (t - u) + r (z - log1p(z)),
//
//   from psi_1(z) = int t e^(-zt) / (1 - e^(-t)) dt, the probability generating function
//   E s^Y = (1 + x (1 - s))^(-r) at s = e^(-t), and m / (r (r + m)) = int e^(-rt) (1 - e^(-mt)) dt.
//   D is a sum of two terms of one sign; t - u and z - log1p(z) are taken by their series where
//   small. At x << 1 the two parts of B still cancel by about 1/x, which is why the series takes
//   that side.
//
// The derivatives. On the series side every term is differentiated in closed form:
//
//   d^(p+q) I_rr / dm^p dr^q = (-1)^q / (m^p r^(q+1)) sum_(j >= max(2, p)) (-x)^j (j-1)!/(j-p)!
//                              * sum_(s=0)^q C(q, s) (j+1)_(q-s) s! A_(j,s),
//   A_(j,s) = sum_(i=1)^(j-1) i/(r+i) (r/(r+i))^s,   (j)_n = j (j+1) ... (j+n-1), (j-1)!/(j-p)! = 1/j at p = 0,
//
// with A_(j,s) running sums of terms of one sign. On the integral side the integrand is
// differentiated under the sign. With Q = e^(-rt) P = e^(-(r+m)t) e^D, beta_(p,q) the complete Bell
// polynomials of the partials of D (beta_(0,0) = 1) and
// S'_(p,q) = sum_((p',q') != (0,0), p' <= p, q' <= q) C(p,p') C(q,q') (-t)^(p+q-p'-q') beta_(p',q'),
//
//   d^(p+q) f / dm^p dr^q = (-t)^(p+q) e^(-rt) B - (t/u) e^(-rt) P S'_(0,q)                       (p = 0),
//                          = -(-t)^(p+q) e^(-(r+m)t) expm1(D + log(t/u)) - (t/u) e^(-rt) P S'_(p,q)  (p >= 1),
//
// where the leading term of S, (-t)^(p+q), has been taken out and joined to the other terms of
// f = (t-u)/u e^(-rt) - (t/u) Q + e^(-(r+m)t) by expm1. That joined form is used at every t in the
// pure r direction (p = 0), where the rest S' holds only terms of the size of g(z)/t against the
// leading one, and for p >= 1 wherever |D + log(t/u)| < 1/2; elsewhere (t away from 0, where D_m
// approaches t and S' would cancel against the leading term) f is differentiated as written, through
// the Bell polynomials of phi = D - (r+m) t, whose first partials phi_m = -u/(1+z) and
// phi_r = -t - g(z) are single-signed. The partials of D = m (t - u) + r psi1(m u / r) are single
// rational terms, u^p r^(1-p-q) R_pq(z) (shape_info_rpsi1_partial): composing them by the product
// rule instead loses a factor of z (measured: 2e4 eps at mu / theta = 1e6).
//
// The forms are derived and checked against SymPy in tools/reference/distrib_negbin_info_forms.py,
// and the references, from the definition, are written by tools/reference/distrib_negbin_info.py.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/negbin_core.hpp>
#include <laplace/math/chain_pair.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/math/quadrature.hpp>

#include <Kokkos_Core.hpp>

namespace laplace::distrib {

namespace detail_negbin {

// the cut between the series in x = m / r and the integral (x <= cut: the series)
inline constexpr double shape_info_cut = 0.5;

// e^d - 1 - d without cancellation, d^2 sum_(n >= 0) d^n / (n + 2)! below |d| = 1/2
LAPLACE_HD_FORCEINLINE double info_expm1mx(double d) {
  if (Kokkos::fabs(d) <= 0.5) {
    double s = 0.0, p = 0.5 * d * d;
    for (int n = 2; n < 30; ++n) {
      s += p;
      p *= d / (n + 1);
      if (Kokkos::fabs(p) < 0x1p-60 * Kokkos::fabs(s)) break;
    }
    return s;
  }
  return Kokkos::expm1(d) - d;
}

// (j)_n, the rising factorial
LAPLACE_HD_FORCEINLINE double rising_of(double j, int n) {
  double f = 1.0;
  for (int i = 0; i < n; ++i) f *= j + i;
  return f;
}

// d^K I_rr / dm^(K-q) dr^q, q = 0..K, by the series in x = m / r (x <= shape_info_cut)
template <int K>
LAPLACE_HD void shape_info_series_dk(double r, double m, double* out) {
  const double x = m / r;
  double A[K + 1] = {};  // A_(j,s), s = 0..K, at the current j
  double sum[K + 1] = {};
  double xp = 1.0;  // (-x)^j
  int quiet = 0;
  for (int j = 1; j < 4000; ++j) {
    xp *= -x;
    if (j >= 2) {
      const double i = j - 1;  // the term i = j - 1 enters A_(j, s)
      const double w = r / (r + i);
      double ws = 1.0;
      for (int s = 0; s <= K; ++s, ws *= w) A[s] += i / (r + i) * ws;
      double largest = 0.0, total = 0.0;
      for (int q = 0; q <= K; ++q) {
        const int p = K - q;
        if (j < p) continue;
        double fall = 1.0 / j;  // (j-1)! / (j-p)!
        for (int k = 1; k < p; ++k) fall *= (j - k);
        if (p >= 1) fall *= j;
        double c = 0.0;
        for (int s = 0; s <= q; ++s)
          c += binom(q, s) * rising_of(j + 1.0, q - s) * factorial_of(s) * A[s];
        const double t = xp * fall * c;
        sum[q] += t;
        largest = Kokkos::fmax(largest, Kokkos::fabs(t));
        total = Kokkos::fmax(total, Kokkos::fabs(sum[q]));
      }
      // stop after three successive terms below 2^-60 of the sums, past the order
      quiet = (j > K + 2 && largest <= 0x1p-60 * total) ? quiet + 1 : 0;
      if (quiet >= 3) break;
    }
  }
  for (int q = 0; q <= K; ++q) {
    const int p = K - q;
    double scale = ((q % 2) ? -1.0 : 1.0) / r;
    for (int k = 0; k < p; ++k) scale /= m;
    for (int k = 0; k < q; ++k) scale /= r;
    out[q] = scale * sum[q];
  }
}

// g(z) = log1p(z) - z / (1 + z) = sum_(n >= 2) (-1)^n (n - 1) z^n / n, by its series below 1/8
LAPLACE_HD_FORCEINLINE double info_gfun(double z) {
  if (Kokkos::fabs(z) >= 0.125) return Kokkos::log1p(z) - z / (1.0 + z);
  double p = z * z, s = 0.0;
  for (int n = 2; n <= 60; ++n, p *= -z) {
    const double t = p * (n - 1) / n;
    s += t;
    if (Kokkos::fabs(t) <= 0x1p-56 * Kokkos::fabs(s)) break;
  }
  return s;
}

// R_pq(z) with d^(p+q) [r psi1(m u / r)] / dm^p dr^q = u^p r^(1-p-q) R_pq(z), z = m u / r, for
// 1 <= p + q <= 4 (SymPy, tools/reference/distrib_negbin_info_forms.py): single rational terms whose
// numerators vanish only where the partial does. gz = g(z) = log1p(z) - z / (1 + z) is R_01 up to sign.
LAPLACE_HD_FORCEINLINE double shape_info_rpsi1_partial(int p, int q, double z, double gz) {
  const double w = 1.0 / (1.0 + z), w2 = w * w, w3 = w2 * w, w4 = w3 * w;
  switch (p * 10 + q) {
    case 10: return z * w;
    case 1: return -gz;
    case 20: return w2;
    case 11: return -z * w2;
    case 2: return z * z * w2;
    case 30: return -2.0 * w3;
    case 21: return (z - 1.0) * w3;
    case 12: return 2.0 * z * w3;
    case 3: return -z * z * (z + 3.0) * w3;
    case 40: return 6.0 * w4;
    case 31: return -2.0 * (z - 2.0) * w4;
    case 22: return -2.0 * (2.0 * z - 1.0) * w4;
    case 13: return -6.0 * z * w4;
    default: return 2.0 * z * z * (z * z + 4.0 * z + 6.0) * w4;  // (0, 4)
  }
}

// the integrands of d^K I_rr / dm^(K-q) dr^q at t, q = 0..K, written to out[0..K]: everything but
// the last combination is shared by the components of the order
template <int K>
LAPLACE_HD void shape_info_integrands(double r, double m, double t, double* out) {
  if (!(t > 0.0)) {
    for (int q = 0; q <= K; ++q) out[q] = 0.0;
    return;
  }
  const double x = m / r;
  const double u = -Kokkos::expm1(-t), tu = info_expm1mx(-t);  // u = 1 - e^-t, t - u
  const double z = x * u;
  const double lp = -r * Kokkos::log1p(z);  // log P
  const double D = m * tu + r * psi1(z);
  const double ert = math::exp(-r * t);
  const double P = math::exp(lp);
  const double emt = math::exp(-m * t);
  const double E = D + Kokkos::log1p(tu / u);  // D + log(t/u)
  const bool near = Kokkos::fabs(E) < 0.5;
  double mt = 1.0;  // (-t)^K
  for (int k = 0; k < K; ++k) mt *= -t;
  // B = (t-u)/u (1 - P) - (P - e^-mt), with P - e^-mt by expm1 where the two are close
  const double PmE = Kokkos::fabs(D) < 0.5 ? emt * Kokkos::expm1(D) : P - emt;
  const double leadB = mt * ert * (tu / u * (-Kokkos::expm1(lp)) - PmE);
  if constexpr (K == 0) {
    out[0] = leadB;
  } else {
    // e^(-(r+m)t) - (t/u) e^(-rt) P = -e^(-(r+m)t) expm1(D + log(t/u)), near t = 0
    const double leadE = -mt * ert * emt * Kokkos::expm1(E);
    // the partials of D = m (t - u) + r psi1(z), z = m u / r: those of r psi1(z) are
    // u^p r^(1-p-q) R_pq(z) with R_pq rational (shape_info_rpsi1_partial), single terms
    double Dp[pair_count(K)];
    const double gz = info_gfun(z);
    for (int a = 0; a <= K; ++a)
      for (int b = 0; a + b <= K; ++b) {
        double s = 1.0;
        for (int k = 0; k < a; ++k) s *= u;
        for (int k = 1; k < a + b; ++k) s /= r;
        Dp[pair_index(a, b)] = (a + b == 0) ? 0.0 : s * shape_info_rpsi1_partial(a, b, z, gz);
      }
    double ones[K + 1], beta[pair_count(K)];
    for (int k = 0; k <= K; ++k) ones[k] = 1.0;
    // the joined form: the leading (-t)^K of the Bell polynomial of phi = D - (r + m) t is joined to
    // the other terms of f (by B in the pure r direction, at every t; by expm1 near t = 0 otherwise),
    // and only the rest, S', is added. In the pure r direction D_r^(k) = (-r log1p z)_r^(k), so S'
    // holds only terms of the size of g(z) / t against the leading one, at every t.
    Dp[pair_index(1, 0)] += tu;
    pair_compose<K>(ones, Dp, beta);
    for (int q = 0; q <= K; ++q) {
      const int p = K - q;
      if (p > 0 && !near) continue;
      double Sp = 0.0;
      for (int a = 0; a <= p; ++a)
        for (int b = 0; b <= q; ++b) {
          if (a + b == 0) continue;
          double tk = 1.0;
          for (int k = 0; k < K - a - b; ++k) tk *= -t;
          Sp += binom(p, a) * binom(q, b) * tk * beta[pair_index(a, b)];
        }
      out[q] = (p == 0 ? leadB : leadE) - t / u * ert * P * Sp;
    }
    if (!near) {
      // away from t = 0, where D is not small: f = (t-u)/u e^(-rt) - (t/u) e^(-rt) P + e^(-(r+m)t) with
      // e^(-rt) P = e^phi differentiated through the Bell polynomials of phi, whose first partials
      // phi_m = -u/(1 + z) and phi_r = -t - g(z) are single-signed (D_m - t written out)
      Dp[pair_index(1, 0)] = -u / (1.0 + z);
      Dp[pair_index(0, 1)] = -t - gz;
      pair_compose<K>(ones, Dp, beta);
      for (int q = 0; q < K; ++q) out[q] = -t / u * ert * P * beta[pair_index(K - q, q)] + mt * ert * emt;
    }
  }
}

// the integrand of d^K I_rr / dm^(K-q) dr^q at t, for one q
template <int K>
LAPLACE_HD double shape_info_integrand(double r, double m, double t, int q) {
  double out[K + 1];
  shape_info_integrands<K>(r, m, t, out);
  return out[q];
}

// d^K I_rr / dm^(K-q) dr^q, q = 0..K, by the integral (x > shape_info_cut); NaN where the
// quadrature does not converge
// the stopping test of the double-exponential rule: successive levels within 1e-12 of the integral
// of |f| (the default 1e-9 stopped one level early at mu / theta = 1e6: 64 eps against 1.4)
inline constexpr double shape_info_quad_stop = 1e-12;

template <int K>
LAPLACE_HD void shape_info_integral_dk(double r, double m, double* out) {
  math::quad::de_quad_options o;
  o.stop = shape_info_quad_stop;
  for (int q = 0; q <= K; ++q) {
    const auto f = [=](double t) { return shape_info_integrand<K>(r, m, t, q); };
    const auto res = math::quad::exp_sinh_quad(f, 0.0, 1.0 / r, o);
    out[q] = res.converged ? res.value : math::detail::quiet_nan();
  }
}

// d^K I_mm / dm^(K-q) dr^q, q = 0..K, with I_mm = r / (m (m + r)) = 1/m - 1/(m + r): with a derivative
// in r only -1/(m + r) is left, a single term; the pure derivatives in m are
// (-1)^K K! m^-(K+1) (1 - rho^(K+1)), rho = m / (m + r), with 1 - rho^n = sum_(k<n) (r/(m+r)) rho^k
// built by terms of one sign, so that m^-(K+1) - (m + r)^-(K+1) is never formed
template <int K>
LAPLACE_HD void shape_info_mm_dk(double r, double m, double* out) {
  const double L = m + r, rho = m / L;
  double fk = factorial_of(K), Lk = L, mk = m;
  for (int k = 0; k < K; ++k) Lk *= L, mk *= m;
  const double sgn = (K % 2) ? -1.0 : 1.0;
  for (int q = 1; q <= K; ++q) out[q] = -sgn * fk / Lk;
  double E = 0.0, rp = 1.0;
  for (int k = 0; k <= K; ++k, rp *= rho) E += (r / L) * rp;
  out[0] = sgn * fk * E / mk;
}

// d^K I_rr / dm^(K-q) dr^q, q = 0..K, by the side of shape_info_cut that x = m / r is on
template <int K>
LAPLACE_HD void shape_info_dk(double r, double m, double* out) {
  if (m <= shape_info_cut * r) shape_info_series_dk<K>(r, m, out);
  else shape_info_integral_dk<K>(r, m, out);
}

// negbin1, (r, m) = (mu / theta, mu), x = theta. Its block is one function of I_rr through the
// Jacobian: with G = I_theta_theta = (mu^2 / theta^4) I_rr, I_mu_theta = -(theta / mu) G and
// I_mu_mu = 1 / (mu (1 + theta)) + (theta / mu)^2 G. On the series side the three are series in
// theta regular at theta = 0 (no 1 / theta anywhere, which the composition with r = mu / theta
// would bring):
//
//   S = sum_(j >= 2) s_j / j sum_(i=1)^(j-1) i theta^(j + o) mu^beta / (mu + i theta),
//
// G: s_j = (-1)^j, o = -2, beta = 1; I_mu_theta: s_j = -(-1)^j, o = -1, beta = 0; the series
// part of I_mu_mu: s_j = (-1)^j, o = 0, beta = -1. With c = mu + i theta, v = i theta, w = v / c and
// alpha = j + o, every partial of one summand is a homogeneous polynomial in (mu, v) of degree
// n = p + q over c^(n + 1):
//
//   d^n [theta^alpha mu^beta / c] / dmu^p dtheta^q = mu^(beta - p) theta^(alpha - q) / c
//       * sum_(d=0)^n k_d w^d (1 - w)^(n - d),
//   k_d = sum_(l <= p, k <= q) C(p,l) C(q,k) (beta)_l (alpha)_k (-1)^(n-l-k) (n-l-k)! C(l+k, d-q+k),
//
// with (a)_l the falling factorial. The k_d are integers formed exactly, so that the terms of
// Leibniz's rule, which alternate and cancel heavily (by a factor of (mu + theta) / mu at small
// mu), never meet in floating point; the sums over i are running sums of w^d (1 - w)^(n-d) i / c,
// terms of one sign, updated by one term per j.
template <int K>
LAPLACE_HD void nb1_series_dk(double mu, double th, double* out_mm, double* out_mt, double* out_tt) {
  double V[K + 1] = {};  // sum_(i<j) i w^d (1 - w)^(K-d) / c
  double sum[3][K + 1] = {};
  constexpr int o[3] = {0, -1, -2}, beta[3] = {-1, 0, 1};
  double thj = 1.0;  // theta^j
  int quiet = 0;
  for (int j = 1; j < 4000; ++j) {
    thj *= th;
    if (j < 2) continue;
    {
      const double i = j - 1, c = mu + i * th, w = i * th / c, w1 = mu / c;
      for (int d = 0; d <= K; ++d) {
        double t = i / c;
        for (int k = 0; k < d; ++k) t *= w;
        for (int k = 0; k < K - d; ++k) t *= w1;
        V[d] += t;
      }
    }
    const double sj = (j % 2) ? -1.0 : 1.0;
    double largest = 0.0, total = 0.0;
    for (int blk = 0; blk < 3; ++blk) {
      const double alpha = j + o[blk], b = beta[blk];
      const double sg = blk == 1 ? -sj : sj;
      for (int q = 0; q <= K; ++q) {
        const int p = K - q;
        double acc = 0.0;
        for (int d = 0; d <= K; ++d) {
          double kd = 0.0;
          for (int l = 0; l <= p; ++l) {
            double bl = 1.0;  // (beta)_l
            for (int e = 0; e < l; ++e) bl *= b - e;
            if (bl == 0.0) break;
            for (int k = 0; k <= q; ++k) {
              const int s = d - q + k;
              if (s < 0 || s > l + k) continue;
              double ak = 1.0;  // (alpha)_k
              for (int e = 0; e < k; ++e) ak *= alpha - e;
              if (ak == 0.0) break;
              const int m = K - l - k;
              kd += binom(p, l) * binom(q, k) * bl * ak * ((m % 2) ? -1.0 : 1.0) * factorial_of(m) * binom(l + k, s);
            }
          }
          acc += kd * V[d];
        }
        // mu^(beta - p) theta^(alpha - q) = theta^j * theta^(o - q) * mu^(beta - p)
        double pre = thj;
        for (int e = 0; e < q - o[blk]; ++e) pre /= th;
        for (int e = 0; e < o[blk] - q; ++e) pre *= th;
        for (int e = 0; e < p - beta[blk]; ++e) pre /= mu;
        for (int e = 0; e < beta[blk] - p; ++e) pre *= mu;
        const double t = sg / j * pre * acc;
        sum[blk][q] += t;
        largest = Kokkos::fmax(largest, Kokkos::fabs(t));
        total = Kokkos::fmax(total, Kokkos::fabs(sum[blk][q]));
      }
    }
    quiet = (j > K + 2 && largest <= 0x1p-60 * total) ? quiet + 1 : 0;
    if (quiet >= 3) break;
  }
  // I_mu_mu adds 1 / (mu (1 + theta)), whose partials are (-1)^(p+q) p! q! mu^-(p+1) (1+theta)^-(q+1)
  for (int q = 0; q <= K; ++q) {
    const int p = K - q;
    double c = ((K % 2) ? -1.0 : 1.0) * factorial_of(p) * factorial_of(q) / mu;
    for (int e = 0; e < p; ++e) c /= mu;
    for (int e = 0; e <= q; ++e) c /= 1.0 + th;
    out_mm[q] = c + sum[0][q];
    out_mt[q] = sum[1][q];
    out_tt[q] = sum[2][q];
  }
}

// negbin1 on the integral side (theta > shape_info_cut): the partials of I_rr in (m, r) from the
// integral, of every order up to K, composed through m = mu, r = mu / theta. The three blocks are
// r^e m^-2 I_rr (e = 4 for G; e = 3 with a minus sign for I_mu_theta; e = 2 plus the closed term
// for I_mu_mu), whose partials in (m, r) come by Leibniz's rule. That step loses: its terms reach
// 3.6e4 to 4.5e5 times the result at theta = 0.55 with mu from 40 to 2242 (measured), which sets
// the error of orders 3 and 4 on this side.
template <int K>
LAPLACE_HD void nb1_integral_dk(double mu, double th, double* out_mm, double* out_mt, double* out_tt) {
  const double r = mu / th, m = mu;
  double H[pair_count(K)];  // d^(a+b) I_rr / dm^a dr^b at pair_index(a, b)
  {
    double o0[1];
    shape_info_integral_dk<0>(r, m, o0);
    H[0] = o0[0];
  }
  if constexpr (K >= 1) {
    double o1[2];
    shape_info_integral_dk<1>(r, m, o1);
    for (int q = 0; q <= 1; ++q) H[pair_index(1 - q, q)] = o1[q];
  }
  if constexpr (K >= 2) {
    double o2[3];
    shape_info_integral_dk<2>(r, m, o2);
    for (int q = 0; q <= 2; ++q) H[pair_index(2 - q, q)] = o2[q];
  }
  if constexpr (K >= 3) {
    double o3[4];
    shape_info_integral_dk<3>(r, m, o3);
    for (int q = 0; q <= 3; ++q) H[pair_index(3 - q, q)] = o3[q];
  }
  if constexpr (K >= 4) {
    double o4[5];
    shape_info_integral_dk<4>(r, m, o4);
    for (int q = 0; q <= 4; ++q) H[pair_index(4 - q, q)] = o4[q];
  }
  // the inner maps: u0 = m = mu, u1 = r = mu / theta
  double u0[pair_count(K)] = {}, u1[pair_count(K)] = {};
  if constexpr (K >= 1) {
    u0[pair_index(1, 0)] = 1.0;
    for (int q = 0; q <= K; ++q) {
      double g = ((q % 2) ? -1.0 : 1.0) * factorial_of(q) / th;  // (-1)^q q! / theta^(q+1)
      for (int e = 0; e < q; ++e) g /= th;
      if (q >= 1) u1[pair_index(0, q)] = mu * g;
      if (q + 1 <= K) u1[pair_index(1, q)] = g;
    }
  }
  constexpr int ex[3] = {2, 3, 4};
  double* outs[3] = {out_mm, out_mt, out_tt};
  for (int blk = 0; blk < 3; ++blk) {
    const double e = ex[blk];
    double F[pair_count(K)];
    for (int n = 0; n <= K; ++n)
      for (int jb = 0; jb <= n; ++jb) {
        const int ia = n - jb;  // d^ia / dm^ia d^jb / dr^jb of m^-2 r^e H
        double s = 0.0;
        for (int a = 0; a <= ia; ++a)
          for (int b = 0; b <= jb; ++b) {
            double pm = Kokkos::pow(m, -2.0 - a), pr = Kokkos::pow(r, e - b);
            for (int k = 0; k < a; ++k) pm *= -2.0 - k;
            for (int k = 0; k < b; ++k) pr *= e - k;
            s += binom(ia, a) * binom(jb, b) * pm * pr * H[pair_index(ia - a, jb - b)];
          }
        F[pair_index(ia, jb)] = s;
      }
    double res[K + 1];
    if constexpr (K == 0) res[0] = F[0];
    else math::chain_rule_pair_dk<K>(F, u0, u1, res);
    const double sg = blk == 1 ? -1.0 : 1.0;
    for (int q = 0; q <= K; ++q) outs[blk][q] = sg * res[q];
  }
  for (int q = 0; q <= K; ++q) {
    const int p = K - q;
    double c = ((K % 2) ? -1.0 : 1.0) * factorial_of(p) * factorial_of(q) / mu;
    for (int e = 0; e < p; ++e) c /= mu;
    for (int e = 0; e <= q; ++e) c /= 1.0 + th;
    out_mm[q] += c;
  }
}

// negbin1's three blocks of order K by the side of shape_info_cut that theta is on
template <int K>
LAPLACE_HD void nb1_info_dk(double mu, double th, double* out_mm, double* out_mt, double* out_tt) {
  if (th <= shape_info_cut) nb1_series_dk<K>(mu, th, out_mm, out_mt, out_tt);
  else nb1_integral_dk<K>(mu, th, out_mm, out_mt, out_tt);
}

}  // namespace detail_negbin

}  // namespace laplace::distrib
