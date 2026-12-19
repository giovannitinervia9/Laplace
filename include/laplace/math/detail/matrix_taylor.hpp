// Truncated Taylor arithmetic over a tuple's monomials for p x p matrix maps,
// moved from matrix_log.hpp and shared by matrix_log_bijector and
// laplace::math::matrix_power. This is a matrix-only detail, not a general jet
// type: it serves matrix functions whose derivatives are taken along a tuple of
// coordinates, and nothing else.
//
// Values and order 0 use a cyclic Jacobi eigendecomposition, A = V diag(lam) V^T,
// with the divided difference of exp evaluated as
// f[x, y] = e^max(x, y) exprel(-|x - y|) (laplace::math::exprel).
//
// Derivatives use the truncated Taylor arithmetic of the tuple. Its distinct
// coordinates v (multiplicities m_v) get symbols e_v with e_v^(m_v + 1) = 0;
// an element is one p x p matrix per monomial prod e_v^(t_v), t_v <= m_v,
// indexed in mixed radix, and a product sums A[U] B[T - U] over U <= T
// componentwise (prod_v (m_v + 1)(m_v + 2)/2 matrix products). The derivative
// along the tuple is the top coefficient times prod_v m_v!.
//
// Matrix exponential: exp(X(e)) by scaling and squaring with a Taylor
// polynomial of degree 12 + K after scaling the constant part to norm <= 1/4.
//
// Matrix logarithm: X(e) = log(A(e)) by K Newton steps
//   X += L^-1 [A(e) - exp X],
// where L^-1 is the inverse derivative of exp at X_0 = log A_0, which in the
// eigenbasis divides entry (i, j) by f[s_i, s_j]; each step makes one more
// order exact.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/math/exprel.hpp>

#include <Kokkos_Core.hpp>

namespace laplace::math::detail_matrix_taylor {

namespace m = laplace::math;

constexpr int max_order = 6;
constexpr int max_vars = max_order + 1;
constexpr int max_masks = 1 << max_order;
constexpr int max_terms = 2 * max_masks;

LAPLACE_HD_FORCEINLINE int packed(int i, int j) { return i * (i + 1) / 2 + j; }

// the monomials of the truncated arithmetic, in mixed radix
struct taylor_index {
  int nv = 0, size = 1;
  int mult[max_vars], radix[max_vars], coord[max_vars];
  template <int K>
  LAPLACE_HD void from_tuple(const int (&idx)[K]) {
    nv = 0;
    for (int q = 0; q < K; ++q)
      if (q == 0 || idx[q] != idx[q - 1]) coord[nv] = idx[q], mult[nv++] = 1;
      else ++mult[nv - 1];
    finish();
  }
  LAPLACE_HD void add(int c, int mlt) {
    coord[nv] = c, mult[nv++] = mlt;
    finish();
  }
  LAPLACE_HD void finish() {
    size = 1;
    for (int v = 0; v < nv; ++v) radix[v] = size, size *= mult[v] + 1;
  }
  LAPLACE_HD int digit(int T, int v) const { return (T / radix[v]) % (mult[v] + 1); }
  // f(U) for every U <= T componentwise (T - U is then the complementary monomial)
  template <class F>
  LAPLACE_HD void below(int T, F&& f) const {
    int u[max_vars] = {}, U = 0;
    for (;;) {
      f(U);
      int v = 0;
      for (; v < nv; ++v) {
        if (u[v] < digit(T, v)) {
          ++u[v], U += radix[v];
          break;
        }
        U -= u[v] * radix[v], u[v] = 0;
      }
      if (v == nv) return;
    }
  }
  LAPLACE_HD double factorials() const {
    double f = 1.0;
    for (int v = 0; v < nv; ++v)
      for (int k = 2; k <= mult[v]; ++k) f *= k;
    return f;
  }
};

// cyclic Jacobi: A (p x p, destroyed) = V diag(lam) V^T
LAPLACE_HD void jacobi(int p, double* A, double* V, double* lam) {
  for (int i = 0; i < p * p; ++i) V[i] = 0.0;
  for (int i = 0; i < p; ++i) V[i * p + i] = 1.0;
  for (int sweep = 0; sweep < 64; ++sweep) {
    double off = 0.0, dia = 0.0;
    for (int i = 0; i < p; ++i) {
      dia += A[i * p + i] * A[i * p + i];
      for (int j = i + 1; j < p; ++j) off += A[i * p + j] * A[i * p + j];
    }
    if (!(off > 1e-34 * dia) || off < 1e-300) break;
    for (int i = 0; i < p; ++i)
      for (int j = i + 1; j < p; ++j) {
        const double aij = A[i * p + j];
        if (aij == 0.0) continue;
        const double th = (A[j * p + j] - A[i * p + i]) / (2.0 * aij);
        const double t = (th >= 0.0 ? 1.0 : -1.0) / (Kokkos::fabs(th) + Kokkos::sqrt(th * th + 1.0));
        const double c = 1.0 / Kokkos::sqrt(t * t + 1.0), s = t * c;
        for (int k = 0; k < p; ++k) {
          const double aki = A[k * p + i], akj = A[k * p + j];
          A[k * p + i] = c * aki - s * akj, A[k * p + j] = s * aki + c * akj;
        }
        for (int k = 0; k < p; ++k) {
          const double aik = A[i * p + k], ajk = A[j * p + k];
          A[i * p + k] = c * aik - s * ajk, A[j * p + k] = s * aik + c * ajk;
        }
        for (int k = 0; k < p; ++k) {
          const double vki = V[k * p + i], vkj = V[k * p + j];
          V[k * p + i] = c * vki - s * vkj, V[k * p + j] = s * vki + c * vkj;
        }
      }
  }
  for (int i = 0; i < p; ++i) lam[i] = A[i * p + i];
}

// f[x, y] of exp and its logarithm
LAPLACE_HD double dd_exp(double x, double y) {
  const double hi = x > y ? x : y, d = Kokkos::fabs(x - y);
  return m::exp(hi) * m::exprel(-d);
}
LAPLACE_HD double log_dd_exp(double x, double y) {
  const double hi = x > y ? x : y, d = Kokkos::fabs(x - y);
  return hi + m::log(m::exprel(-d));
}

// out = V diag(g(lam)) V^T, packed or full
template <class G>
LAPLACE_HD void spectral(int p, const double* V, const double* lam, G&& g, double* out, bool pack) {
  for (int i = 0; i < p; ++i)
    for (int j = 0; j <= i; ++j) {
      double s = 0.0;
      for (int k = 0; k < p; ++k) s += V[i * p + k] * g(lam[k]) * V[j * p + k];
      if (pack) out[packed(i, j)] = s;
      else out[i * p + j] = out[j * p + i] = s;
    }
}

// C = A B over the arithmetic; elements are g.size blocks of p x p
LAPLACE_HD void mat_mul(int p, const taylor_index& g, const double* A, const double* B, double* C) {
  const int pp = p * p;
  for (int T = 0; T < g.size; ++T) {
    double* c = C + T * pp;
    for (int i = 0; i < pp; ++i) c[i] = 0.0;
    g.below(T, [&](int U) {
      const double* a = A + U * pp;
      const double* b = B + (T - U) * pp;
      for (int i = 0; i < p; ++i)
        for (int k = 0; k < p; ++k) {
          const double aik = a[i * p + k];
          if (aik == 0.0) continue;
          for (int j = 0; j < p; ++j) c[i * p + j] += aik * b[k * p + j];
        }
    });
  }
}

// E = exp(X); w: 3 g.size p^2 doubles. Taylor degree 12 + K after scaling the
// constant part to norm <= 1/4 (the coefficient of order K is then exact to
// about 0.25^13/13!)
LAPLACE_HD void mat_exp(int p, const taylor_index& g, int K, const double* X, double* E, double* w) {
  const int pp = p * p, N = g.size * pp;
  double* Y = w;
  double* P = w + N;
  double* T = w + 2 * N;
  double nrm = 0.0;
  for (int i = 0; i < p; ++i) {
    double r = 0.0;
    for (int j = 0; j < p; ++j) r += Kokkos::fabs(X[i * p + j]);
    nrm = r > nrm ? r : nrm;
  }
  int s = 0;
  while (nrm > 0.25) nrm *= 0.5, ++s;
  const double sc = Kokkos::ldexp(1.0, -s);
  for (int i = 0; i < N; ++i) Y[i] = X[i] * sc, P[i] = 0.0;
  for (int i = 0; i < p; ++i) P[i * p + i] = 1.0;
  for (int k = 12 + K; k >= 1; --k) {  // P = I + Y P / k
    mat_mul(p, g, Y, P, T);
    for (int i = 0; i < N; ++i) P[i] = T[i] / k;
    for (int i = 0; i < p; ++i) P[i * p + i] += 1.0;
  }
  for (int k = 0; k < s; ++k) {
    mat_mul(p, g, P, P, T);
    for (int i = 0; i < N; ++i) P[i] = T[i];
  }
  for (int i = 0; i < N; ++i) E[i] = P[i];
}

// X(e) = log A(e) over g by K Newton steps, written at X[0, g.size p^2); A is a whole element
// (g.size blocks of p x p, block 0 the matrix itself). Returns true when every eigenvalue of
// block 0 is finite and > 0; returns false immediately if not (avoids non-finite scaling in mat_exp).
// w: 4 g.size p^2 + 4 p^2 + p doubles.
LAPLACE_HD bool log_newton_element(int p, const taylor_index& g, int K, const double* A, double* X, double* w) {
  const int pp = p * p, N = g.size * pp;
  double* E = w;
  double* we = w + N;  // 3 N
  double* V = w + 4 * N;
  double* lam = V + pp;
  double* f = lam + p;  // p p: 1/f[s_i, s_j]
  double* R = f + pp;
  double* T = R + pp;
  for (int i = 0; i < pp; ++i) R[i] = A[i];
  jacobi(p, R, V, lam);
  bool ok = true;
  for (int i = 0; i < p; ++i)
    if (!Kokkos::isfinite(lam[i]) || !(lam[i] > 0.0)) ok = false;
  // a zero eigenvalue would give log 0 = -inf, and mat_exp's scaling loop would never end
  if (!ok) {
    for (int i = 0; i < N; ++i) X[i] = Kokkos::Experimental::quiet_NaN_v<double>;
    return false;
  }
  for (int i = 0; i < p; ++i) lam[i] = m::log(lam[i]);
  for (int i = 0; i < p; ++i)
    for (int j = 0; j < p; ++j) f[i * p + j] = 1.0 / dd_exp(lam[i], lam[j]);
  for (int i = 0; i < N; ++i) X[i] = 0.0;
  spectral(p, V, lam, [](double x) { return x; }, X, false);
  for (int it = 0; it < K; ++it) {
    mat_exp(p, g, K, X, E, we);
    for (int Tm = 1; Tm < g.size; ++Tm) {
      // X[Tm] += V ((V^T (A[Tm] - E[Tm]) V) .* f) V^T
      const double* sg = A + Tm * pp;
      const double* e = E + Tm * pp;
      for (int i = 0; i < p; ++i)
        for (int j = 0; j < p; ++j) {
          double s = 0.0;
          for (int k = 0; k < p; ++k) s += (sg[i * p + k] - e[i * p + k]) * V[k * p + j];
          T[i * p + j] = s;
        }
      for (int i = 0; i < p; ++i)
        for (int j = 0; j < p; ++j) {
          double s = 0.0;
          for (int k = 0; k < p; ++k) s += V[k * p + i] * T[k * p + j];
          R[i * p + j] = s * f[i * p + j];
        }
      for (int i = 0; i < p; ++i)
        for (int j = 0; j < p; ++j) {
          double s = 0.0;
          for (int k = 0; k < p; ++k) s += R[i * p + k] * V[j * p + k];
          T[i * p + j] = s;
        }
      double* x = X + Tm * pp;
      for (int i = 0; i < p; ++i)
        for (int j = 0; j < p; ++j) {
          double s = 0.0;
          for (int k = 0; k < p; ++k) s += V[i * p + k] * T[k * p + j];
          x[i * p + j] += s;
        }
    }
  }
  return ok;
}

}  // namespace laplace::math::detail_matrix_taylor
