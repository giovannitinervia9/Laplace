// Partials of orders 0..N (N <= 5) of the cell log-probability
// h(c, w) = log(F(c) - F(c - w)), w > 0, in (c, w), for the five ordinal links
// (logit, probit, cauchit, cloglog, loglog).
#pragma once

#include <laplace/bijector/scalar.hpp>
#include <laplace/core/config.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/math/quadrature.hpp>

#include <Kokkos_Core.hpp>

namespace laplace::distrib::detail_ordinal {

constexpr int cell_doubles = 21;

LAPLACE_HD_FORCEINLINE constexpr int cell_index(int m, int j) { return m * (m + 1) / 2 + j; }

namespace detail_cell {

constexpr double pi = 3.14159265358979323846;
constexpr double sqrt_half = 0.70710678118654752440;
constexpr double inv_sqrt_2pi = 0.39894228040143267794;
constexpr double half_log_2pi = 0.91893853320467274178;

LAPLACE_HD_FORCEINLINE double sign_pow(int k) { return (k & 1) ? -1.0 : 1.0; }

LAPLACE_HD_FORCEINLINE double cell_binomial(int n, int k) {
  int c = 1;
  for (int i = 1; i <= k; ++i) c = c * (n - k + i) / i;
  return static_cast<double>(c);
}

LAPLACE_HD_FORCEINLINE double cell_factorial(int n) {
  int f = 1;
  for (int i = 2; i <= n; ++i) f *= i;
  return static_cast<double>(f);
}

// Derivatives 0..N of M(w) = log(1 - exp(-w)), w > 0.
template <int N>
LAPLACE_HD void rders(double w, double* M) {
  M[0] = (w < 0.7) ? math::log(-Kokkos::expm1(-w)) : Kokkos::log1p(-math::exp(-w));
  if constexpr (N >= 1) {
    const double r = (w > 700.0) ? 0.0 : (1.0 / Kokkos::expm1(w));
    const double q = 1.0 + r;
    const double rq = r * q;
    M[1] = r;
    if constexpr (N >= 2) M[2] = -rq;
    if constexpr (N >= 3) M[3] = rq * (2.0 * r + 1.0);
    if constexpr (N >= 4) M[4] = -rq * (1.0 + 6.0 * rq);
    if constexpr (N >= 5) M[5] = rq * (2.0 * r + 1.0) * (1.0 + 12.0 * rq);
  }
}

// Partial Bell polynomials B[nn][k] of the inner derivatives l[1..N].
template <int N>
LAPLACE_HD void bell_comp(const double* l, double B[6][6]) {
  for (int nn = 0; nn <= N; ++nn) {
    for (int k = 0; k <= N; ++k) B[nn][k] = 0.0;
  }
  B[0][0] = 1.0;
  for (int nn = 1; nn <= N; ++nn) {
    for (int k = 1; k <= nn; ++k) {
      double s = 0.0;
      for (int i = 1; i <= nn - k + 1; ++i) {
        s += cell_binomial(nn - 1, i - 1) * l[i] * B[nn - i][k - 1];
      }
      B[nn][k] = s;
    }
  }
}

// Partials of orders 1..N of log g from R[i][j] = g_{i,j} / g, R[0][0] = 1.
template <int N>
LAPLACE_HD void logratio(const double R[6][6], double T[6][6]) {
  T[0][0] = 0.0;
  for (int m = 1; m <= N; ++m) {
    for (int j = 0; j <= m; ++j) {
      const int i = m - j;
      double s = R[i][j];
      if (i > 0) {
        for (int p = 0; p < i; ++p) {
          for (int q = 0; q <= j; ++q) {
            if (p == i - 1 && q == j) continue;
            s -= cell_binomial(i - 1, p) * cell_binomial(j, q) * T[p + 1][q] * R[i - 1 - p][j - q];
          }
        }
      } else {
        for (int q = 0; q < j - 1; ++q) {
          s -= cell_binomial(j - 1, q) * T[0][q + 1] * R[0][j - 1 - q];
        }
      }
      T[i][j] = s;
    }
  }
}

struct cplx {
  double re;
  double im;
};

LAPLACE_HD_FORCEINLINE cplx cplx_add(cplx a, cplx b) { return {a.re + b.re, a.im + b.im}; }
LAPLACE_HD_FORCEINLINE cplx cplx_mul(cplx a, cplx b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }

// 1 / (x - i) = (x + i) / (1 + x^2), scaled to avoid overflow at large |x|.
LAPLACE_HD_FORCEINLINE cplx inv_x_minus_i(double x) {
  const double ax = Kokkos::fabs(x);
  if (ax <= 1.0) {
    const double d = 1.0 / (x * x + 1.0);
    return {x * d, d};
  }
  const double inv = 1.0 / x;
  const double d = inv / (1.0 + inv * inv);
  return {d, inv * d};
}

// Probabilists' Hermite polynomial He_n(z).
LAPLACE_HD double hermite_He(int n, double z) {
  if (n == 0) return 1.0;
  double a = 1.0;
  double b = z;
  for (int k = 1; k < n; ++k) {
    const double next = z * b - static_cast<double>(k) * a;
    a = b;
    b = next;
  }
  return b;
}

template <int N>
LAPLACE_HD void cell_logit(double c, double w, double* h) {
  const double a = c - w;
  double Lc[N + 1], Uc[N + 1], La[N + 1], Ua[N + 1], M[N + 1];
  bijector::detail_scalar::logit_log_tails<N>(c, Lc, Uc);
  bijector::detail_scalar::logit_log_tails<N>(a, La, Ua);
  rders<N>(w, M);
  for (int m = 0; m <= N; ++m) {
    for (int j = 0; j <= m; ++j) {
      const int i = m - j;
      h[cell_index(m, j)] = sign_pow(j) * Ua[m] + (j == 0 ? Lc[m] : 0.0) + (i == 0 ? M[m] : 0.0);
    }
  }
}

template <int N>
LAPLACE_HD void cell_cloglog(double c, double w, double* h) {
  const double a = c - w;
  double M[N + 1], G[N + 1], U_unused[N + 1];
  rders<N>(w, M);
  const double s = c + M[0];
  bijector::detail_scalar::cloglog_log_tails<N>(s, G, U_unused);
  const double ea = math::exp(a);
  double B[6][6];
  bell_comp<N>(M, B);
  for (int m = 0; m <= N; ++m) {
    for (int j = 0; j <= m; ++j) {
      const int i = m - j;
      double acc = 0.0;
      for (int r = 0; r <= j; ++r) acc += G[i + r] * B[j][r];
      h[cell_index(m, j)] = -sign_pow(j) * ea + acc;
    }
  }
}

template <int N>
LAPLACE_HD void cell_loglog(double c, double w, double* h) {
  double M[N + 1], lam[N + 1], G[N + 1], U_unused[N + 1];
  rders<N>(w, M);
  lam[0] = M[0] + w;
  if constexpr (N >= 1) lam[1] = M[1] + 1.0;
  for (int k = 2; k <= N; ++k) lam[k] = M[k];
  const double s = -c + lam[0];
  bijector::detail_scalar::cloglog_log_tails<N>(s, G, U_unused);
  const double ec = math::exp(-c);
  double B[6][6];
  bell_comp<N>(lam, B);
  for (int m = 0; m <= N; ++m) {
    for (int j = 0; j <= m; ++j) {
      const int i = m - j;
      double acc = 0.0;
      for (int r = 0; r <= j; ++r) acc += G[i + r] * B[j][r];
      h[cell_index(m, j)] = sign_pow(i) * (acc - (j == 0 ? ec : 0.0));
    }
  }
}

template <int N>
LAPLACE_HD void cell_cauchit(double c, double w, double* h) {
  const double a = c - w;
  const double D = Kokkos::atan2(w, 1.0 + c * a);
  if constexpr (N == 0) {
    h[0] = math::log(D / pi);
    return;
  } else {
    const cplx P = inv_x_minus_i(c);
    const cplx Q = inv_x_minus_i(a);
    const cplx PQ = cplx_mul(P, Q);
    cplx Pp[N + 1], Qp[N + 1];
    Pp[0] = {1.0, 0.0};
    Qp[0] = {1.0, 0.0};
    for (int k = 1; k <= N; ++k) {
      Pp[k] = cplx_mul(Pp[k - 1], P);
      Qp[k] = cplx_mul(Qp[k - 1], Q);
    }
    double R[6][6] = {};
    R[0][0] = 1.0;
    for (int m = 1; m <= N; ++m) {
      const double fac = cell_factorial(m - 1);
      const double sg_m = sign_pow(m - 1);
      const double gm = sg_m * fac * Qp[m].im;
      for (int j = 0; j <= m; ++j) {
        const int i = m - j;
        if (j > 0) {
          R[i][j] = sign_pow(j - 1) * gm / D;
        } else {
          cplx S = {0.0, 0.0};
          for (int k = 0; k < m; ++k) S = cplx_add(S, cplx_mul(Pp[k], Qp[m - 1 - k]));
          const cplx PQS = cplx_mul(PQ, S);
          R[i][0] = sg_m * fac * (-w * PQS.im) / D;
        }
      }
    }
    double T[6][6];
    logratio<N>(R, T);
    T[0][0] = math::log(D / pi);
    for (int m = 0; m <= N; ++m) {
      for (int j = 0; j <= m; ++j) h[cell_index(m, j)] = T[m - j][j];
    }
  }
}

template <int N>
LAPLACE_HD void cell_probit_r(double c, double w, double O[6][6]) {
  const double a = c - w;  // a + c >= 0
  double T[6][6];
  if (a > 0.0 || w < 1.0) {
    double top = w;
    if (a * w + 0.5 * w * w > 45.0) top = 90.0 / (a + Kokkos::sqrt(a * a + 90.0));
    const double half = 0.5 * top;
    double M[N + 1];
    for (int n = 0; n <= N; ++n) M[n] = 0.0;
    for (int q = 0; q < 32; ++q) {
      const double x = math::quad::detail::legendre32(q);
      const double wt = math::quad::detail::legendre32(32 + q);
      const double s = (x + 1.0) * half;
      const double e = math::exp(-a * s - 0.5 * s * s) * (wt * half);
      double sp = 1.0;
      for (int n = 0; n <= N; ++n) {
        M[n] += e * sp;
        sp *= s;
      }
    }
    const double J = M[0];
    if constexpr (N >= 1) {
      const double ew = math::exp(-a * w - 0.5 * w * w);
      double R[6][6] = {};
      R[0][0] = 1.0;
      for (int m = 1; m <= N; ++m) {
        for (int j = 0; j <= m; ++j) {
          const int i = m - j;
          if (j == 0) {
            R[i][0] = sign_pow(i) * M[i] / J;
          } else {
            double s_ = 0.0;
            const int kmax = i < (j - 1) ? i : (j - 1);
            const double sg_i = sign_pow(i);
            const double fac_i = cell_factorial(i);
            for (int k = 0; k <= kmax; ++k) {
              double wp = 1.0;
              for (int t = 0; t < i - k; ++t) wp *= w;
              s_ += cell_binomial(j - 1, k) * sg_i * (fac_i / cell_factorial(i - k)) * wp * sign_pow(j - 1 - k) *
                    hermite_He(j - 1 - k, a + w);
            }
            R[i][j] = s_ * ew / J;
          }
        }
      }
      logratio<N>(R, T);
    }
    T[0][0] = -0.5 * a * a - half_log_2pi + math::log(J);
    if constexpr (N >= 1) T[1][0] += -a;
    if constexpr (N >= 2) T[2][0] += -1.0;
  } else {
    const double D = -0.5 * (math::erfc(c * sqrt_half) + math::erfc(-a * sqrt_half));
    const double g = 1.0 + D;
    if constexpr (N >= 1) {
      const double phic = inv_sqrt_2pi * math::exp(-0.5 * c * c);
      const double phia = inv_sqrt_2pi * math::exp(-0.5 * a * a);
      double R[6][6] = {};
      R[0][0] = 1.0;
      for (int m = 1; m <= N; ++m) {
        const double sg_m = sign_pow(m - 1);
        const double fc = sg_m * hermite_He(m - 1, c) * phic;
        const double fa = sg_m * hermite_He(m - 1, a) * phia;
        for (int j = 0; j <= m; ++j) {
          const int i = m - j;
          R[i][j] = (fc - (j == 0 ? fa : 0.0)) / g;
        }
      }
      logratio<N>(R, T);
    }
    T[0][0] = Kokkos::log1p(D);
  }
  for (int m = 0; m <= N; ++m) {
    for (int j = 0; j <= m; ++j) {
      const int i = m - j;
      double acc = 0.0;
      for (int q = 0; q <= j; ++q) acc += cell_binomial(j, q) * sign_pow(q) * T[i + q][j - q];
      O[i][j] = acc;
    }
  }
}

template <int N>
LAPLACE_HD void cell_probit(double c, double w, double* h) {
  const double a = c - w;
  double T0[6][6];
  if (a + c < 0.0) {
    cell_probit_r<N>(-a, w, T0);
    for (int m = 0; m <= N; ++m) {
      for (int j = 0; j <= m; ++j) {
        const int i = m - j;
        double acc = 0.0;
        for (int q = 0; q <= j; ++q) acc += cell_binomial(j, q) * T0[i + q][j - q];
        h[cell_index(m, j)] = sign_pow(i) * acc;
      }
    }
  } else {
    cell_probit_r<N>(c, w, T0);
    for (int m = 0; m <= N; ++m) {
      for (int j = 0; j <= m; ++j) h[cell_index(m, j)] = T0[m - j][j];
    }
  }
}

}  // namespace detail_cell

// Partials of orders 0..N of h(c, w) = log(F(c) - F(c - w)), w > 0, stored at
// h[cell_index(m, j)] for m = 0..N and j = 0..m (order i = m - j in c, j in w).
template <int N>
LAPLACE_HD void cell_partials(bijector::scalar_bijector_map link, double c, double w, double* h) {
  static_assert(N >= 0 && N <= 5, "cell_partials supports orders 0..5");
  using bmap = bijector::scalar_bijector_map;
  switch (link) {
    case bmap::logit:
      detail_cell::cell_logit<N>(c, w, h);
      return;
    case bmap::probit:
      detail_cell::cell_probit<N>(c, w, h);
      return;
    case bmap::cauchit:
      detail_cell::cell_cauchit<N>(c, w, h);
      return;
    case bmap::cloglog:
      detail_cell::cell_cloglog<N>(c, w, h);
      return;
    case bmap::loglog:
      detail_cell::cell_loglog<N>(c, w, h);
      return;
    default: {
      const int n = (N + 1) * (N + 2) / 2;
      const double qnan = math::detail::quiet_nan();
      for (int k = 0; k < n; ++k) h[k] = qnan;
      return;
    }
  }
}

}  // namespace laplace::distrib::detail_ordinal
