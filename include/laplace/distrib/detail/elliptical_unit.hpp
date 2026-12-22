// Unit derivatives (value, gradient, Hessian, and contracted third and fourth
// order derivatives) of elliptical laws parameterized by location mu, an
// unstructured log-Cholesky matrix parameter theta (covariance Sigma = L L' or
// precision Q = L L'), and optional shape parameters.
//
// Log-density form:
//   l(y; par) = sigma * sum_j s_j + h(delta, shape),
// where sigma = -1 (covariance, z = L^-1 (y - mu)) or +1 (precision,
// z = L' (y - mu)), s_j = log L_jj, delta = z' z.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/multivariate_core.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/pdmat/unstructured.hpp>

namespace laplace::distrib::detail_mv_unit {

using log_chol = pdmat::unstructured_pdmat<bijector::log_cholesky_bijector>;

// Radial part of the multivariate Gaussian log-density:
//   h(delta) = -(delta + d log(2 pi)) / 2,  h^(1,0) = -1/2,  higher orders 0.
struct gaussian_radial {
  static constexpr int n_shape = 0;
  static constexpr bool linear = true;
  double val = 0.0;

  LAPLACE_HD void init(int d, double delta, const double* shape, int order) {
    (void)shape;
    (void)order;
    val = -0.5 * (delta + d * detail_mv::log_two_pi);
  }

  LAPLACE_HD double h(int m, int c) const {
    if (m == 0 && c == 0) return val;
    if (m == 1 && c == 0) return -0.5;
    return 0.0;
  }
};

// Dot product of two length-d vectors.
LAPLACE_HD double dot(int d, const double* a, const double* b) {
  double s = 0.0;
  for (int i = 0; i < d; ++i) s += a[i] * b[i];
  return s;
}

// out = A * x for d x d lower-triangular A stored row-major.
LAPLACE_HD void mul_lower(int d, const double* A, const double* x, double* out) {
  for (int i = 0; i < d; ++i) {
    double s = 0.0;
    const double* row = A + i * d;
    for (int j = 0; j <= i; ++j) s += row[j] * x[j];
    out[i] = s;
  }
}

// out = A' * x for d x d lower-triangular A stored row-major.
LAPLACE_HD void mul_lower_T(int d, const double* A, const double* x, double* out) {
  for (int j = 0; j < d; ++j) {
    double s = 0.0;
    for (int i = j; i < d; ++i) s += A[i * d + j] * x[i];
    out[j] = s;
  }
}

// In-place product w = G * w for d x d lower-triangular G, walking from the
// last row up so no temporary vector is needed.
LAPLACE_HD void lower_mul_inplace(int d, const double* G, double* w) {
  for (int i = d - 1; i >= 0; --i) {
    double s = 0.0;
    const double* row = G + i * d;
    for (int j = 0; j <= i; ++j) s += row[j] * w[j];
    w[i] = s;
  }
}

// out -= A * x for d x d lower-triangular A stored row-major.
LAPLACE_HD void sub_lower_mul(int d, double* out, const double* A, const double* x) {
  for (int i = 0; i < d; ++i) {
    double s = 0.0;
    const double* row = A + i * d;
    for (int j = 0; j <= i; ++j) s += row[j] * x[j];
    out[i] -= s;
  }
}

// out -= A' * x for d x d lower-triangular A stored row-major.
LAPLACE_HD void sub_lower_T_mul(int d, double* out, const double* A, const double* x) {
  for (int j = 0; j < d; ++j) {
    double s = 0.0;
    for (int i = j; i < d; ++i) s += A[i * d + j] * x[i];
    out[j] -= s;
  }
}

// Row and column (r >= j) of packed lower-triangular coordinate p >= d.
LAPLACE_HD void theta_coord(int p, int d, int& r, int& j) {
  const int idx = p - d;
  int row = 0;
  while ((row + 1) * (row + 2) / 2 <= idx) ++row;
  r = row;
  j = idx - row * (row + 1) / 2;
}

// Upper-triangular pair index for 0 <= p <= q < n, row-major.
LAPLACE_HD int packed_pair(int p, int q, int n) { return p * (2 * n - p - 1) / 2 + q; }

// Faa di Bruno sum over set partitions of r <= 4 directions (bit masks in b),
// with c shape derivatives already applied to the radial part R.
template <class Radial>
LAPLACE_HD double faa_part(const Radial& R, int r, const int* b, const double* delta, int c) {
  if (r == 0) return R.h(0, c);
  if (r == 1) return R.h(1, c) * delta[b[0]];
  if (r == 2) {
    return R.h(1, c) * delta[b[0] | b[1]] + R.h(2, c) * delta[b[0]] * delta[b[1]];
  }
  if (r == 3) {
    const int b0 = b[0], b1 = b[1], b2 = b[2];
    return R.h(1, c) * delta[b0 | b1 | b2] +
           R.h(2, c) * (delta[b0] * delta[b1 | b2] + delta[b1] * delta[b0 | b2] + delta[b2] * delta[b0 | b1]) +
           R.h(3, c) * delta[b0] * delta[b1] * delta[b2];
  }
  const int b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3];
  return R.h(1, c) * delta[b0 | b1 | b2 | b3] +
         R.h(2, c) * (delta[b0] * delta[b1 | b2 | b3] + delta[b1] * delta[b0 | b2 | b3] +
                      delta[b2] * delta[b0 | b1 | b3] + delta[b3] * delta[b0 | b1 | b2] +
                      delta[b0 | b1] * delta[b2 | b3] + delta[b0 | b2] * delta[b1 | b3] +
                      delta[b0 | b3] * delta[b1 | b2]) +
         R.h(3, c) * (delta[b0 | b1] * delta[b2] * delta[b3] + delta[b0 | b2] * delta[b1] * delta[b3] +
                      delta[b0 | b3] * delta[b1] * delta[b2] + delta[b1 | b2] * delta[b0] * delta[b3] +
                      delta[b1 | b3] * delta[b0] * delta[b2] + delta[b2 | b3] * delta[b0] * delta[b1]) +
         R.h(4, c) * delta[b0] * delta[b1] * delta[b2] * delta[b3];
}

// K-th directional derivative (1 <= K <= 4) of h^(0, c0)(delta, shape) along K
// directions whose subset delta-derivatives live in delta[mask] and whose shape
// components live in dnu[0..K).
template <int K, class Radial>
LAPLACE_HD double compose(const Radial& R, const double* delta, const double* dnu, int c0 = 0) {
  static_assert(K >= 1 && K <= 4, "compose supports orders 1 to 4");
  if constexpr (Radial::linear) {
    (void)dnu;
    return c0 == 0 ? R.h(1, 0) * delta[(1 << K) - 1] : 0.0;
  } else if constexpr (Radial::n_shape == 0) {
    (void)dnu;
    int b[4];
    for (int i = 0; i < K; ++i) b[i] = 1 << i;
    return faa_part(R, K, b, delta, c0);
  } else {
    double total = 0.0;
    const int full = (1 << K) - 1;
    for (int U = 0; U <= full; ++U) {
      double w = 1.0;
      int c = c0;
      bool skip = false;
      for (int i = 0; i < K; ++i) {
        if (U & (1 << i)) {
          if (dnu[i] == 0.0) {
            skip = true;
            break;
          }
          w *= dnu[i];
          ++c;
        }
      }
      if (skip) continue;
      int b[4];
      int r = 0;
      for (int i = 0; i < K; ++i) {
        if (!(U & (1 << i))) b[r++] = 1 << i;
      }
      total += w * faa_part(R, r, b, delta, c);
    }
    return total;
  }
}

template <bool Precision, class Radial>
struct elliptical_unit {
  int d = 1;

  struct unit_type {
    const double* y = nullptr;
    const double* par = nullptr;
    const double* xi = nullptr;
    int A = 0;
    int order = 0;
    double sum_s = 0.0;
    Radial radial{};

    double* L = nullptr;
    double* G = nullptr;
    double* exp_s = nullptr;
    double* r = nullptr;
    double* z0 = nullptr;
    double* g = nullptr;

    double* z1 = nullptr;
    double* d_p = nullptr;

    double* z2 = nullptr;
    double* d_pq = nullptr;

    double* ds_a = nullptr;
    double* Lv_a = nullptr;
    double* gL_a = nullptr;
    double* z_a = nullptr;
    double* delta_a = nullptr;
    double* dnu_a = nullptr;
    double* z_pa = nullptr;
    double* d_pa = nullptr;
    double* z_ab = nullptr;
    double* d_ab = nullptr;

    double* ds_v = nullptr;
    double* Lv_v = nullptr;
    double* gL_v = nullptr;
    double* z_v = nullptr;
    double* z_pv = nullptr;
    double* kq = nullptr;
    double* a_q = nullptr;
    double* e_t = nullptr;

    double* z_va = nullptr;
    double* z_pva = nullptr;
    double* d_va = nullptr;
    double* d_pva = nullptr;
    double* z_vab = nullptr;
    double* z_pab = nullptr;
  };

  LAPLACE_HD elliptical_unit() = default;
  LAPLACE_HD explicit elliptical_unit(int dim) : d(dim) {}

  LAPLACE_HD int param_size() const { return d + d * (d + 1) / 2 + Radial::n_shape; }

  LAPLACE_HD int scratch_size(int order, int A) const { return carve(order, A, nullptr, nullptr); }

  LAPLACE_HD unit_type prepare(const double* y, const double* par, int order, int A, double* w) const {
    unit_type u{};
    u.y = y;
    u.par = par;
    u.xi = nullptr;
    u.A = A;
    u.order = order;
    carve(order, A, w, &u);

    const double* mu = par;
    const double* theta = par + d;
    const int Pb = d + d * (d + 1) / 2;

    double sum_s = 0.0;
    for (int i = 0; i < d; ++i) {
      double* Li = u.L + i * d;
      for (int j = 0; j < i; ++j) Li[j] = theta[i * (i + 1) / 2 + j];
      const double si = theta[i * (i + 1) / 2 + i];
      sum_s += si;
      const double e = math::exp(si);
      Li[i] = e;
      u.exp_s[i] = e;
      for (int j = i + 1; j < d; ++j) Li[j] = 0.0;
      if constexpr (!Precision) {
        double* Gi = u.G + i * d;
        const double gii = 1.0 / e;
        Gi[i] = gii;
        for (int j = 0; j < i; ++j) {
          double s = 0.0;
          for (int k = j; k < i; ++k) s += Li[k] * u.G[k * d + j];
          Gi[j] = -gii * s;
        }
        for (int j = i + 1; j < d; ++j) Gi[j] = 0.0;
      }
    }
    u.sum_s = sum_s;

    for (int i = 0; i < d; ++i) u.r[i] = y[i] - mu[i];
    if constexpr (!Precision) {
      mul_lower(d, u.G, u.r, u.z0);
      mul_lower_T(d, u.G, u.z0, u.g);
    } else {
      mul_lower_T(d, u.L, u.r, u.z0);
    }

    const double delta = dot(d, u.z0, u.z0);
    const double* shape = Radial::n_shape > 0 ? par + Pb : nullptr;
    u.radial.init(d, delta, shape, order);

    if (order >= 1) {
      build_z1(u);
      for (int p = 0; p < Pb; ++p) u.d_p[p] = 2.0 * dot(d, u.z0, u.z1 + p * d);
    }
    if (order >= 2) {
      build_z2(u);
      int idx2 = 0;
      for (int p = 0; p < Pb; ++p) {
        const double* zp = u.z1 + p * d;
        for (int q = p; q < Pb; ++q, ++idx2) {
          u.d_pq[idx2] = 2.0 * (dot(d, u.z0, u.z2 + idx2 * d) + dot(d, zp, u.z1 + q * d));
        }
      }
    }
    return u;
  }

  LAPLACE_HD double value(const unit_type& u) const {
    constexpr double sigma = Precision ? 1.0 : -1.0;
    return sigma * u.sum_s + u.radial.h(0, 0);
  }

  LAPLACE_HD void d1(const unit_type& u, double* g) const {
    constexpr double sigma = Precision ? 1.0 : -1.0;
    const int Pb = d + d * (d + 1) / 2;
    const double dnu0[1] = {0.0};
    for (int p = 0; p < Pb; ++p) {
      const double d1_sub[2] = {0.0, u.d_p[p]};
      g[p] = compose<1>(u.radial, d1_sub, dnu0, 0);
    }
    for (int i = 0; i < d; ++i) {
      g[d + i * (i + 1) / 2 + i] += sigma;
    }
    if constexpr (Radial::n_shape > 0) {
      g[Pb] = u.radial.h(0, 1);
    }
  }

  LAPLACE_HD void d2(const unit_type& u, double* H) const {
    const int Pb = d + d * (d + 1) / 2;
    const int P = Pb + Radial::n_shape;
    const double dnu0[2] = {0.0, 0.0};
    int idx2 = 0;
    for (int p = 0; p < Pb; ++p) {
      for (int q = p; q < Pb; ++q, ++idx2) {
        const double d2_sub[4] = {0.0, u.d_p[p], u.d_p[q], u.d_pq[idx2]};
        const double val = compose<2>(u.radial, d2_sub, dnu0, 0);
        H[p * P + q] = H[q * P + p] = val;
      }
    }
    if constexpr (Radial::n_shape > 0) {
      for (int p = 0; p < Pb; ++p) {
        const double d1_sub[2] = {0.0, u.d_p[p]};
        const double val = compose<1>(u.radial, d1_sub, dnu0, 1);
        H[p * P + Pb] = H[Pb * P + p] = val;
      }
      H[Pb * P + Pb] = u.radial.h(0, 2);
    }
  }

  LAPLACE_HD void set_directions(unit_type& u, const double* xi) const {
    u.xi = xi;
    if (u.A <= 0 || u.order < 3) return;

    const int Pb = d + d * (d + 1) / 2;
    const int P = Pb + Radial::n_shape;

    for (int a = 0; a < u.A; ++a) {
      const double* xia = xi + a * P;
      double* ds = u.ds_a + a * d;
      double* Lv = u.Lv_a + a * d * d;
      double* gL = Precision ? nullptr : u.gL_a + a * d;
      unpack_dir(u, xia, ds, Lv, gL);
      if constexpr (Radial::n_shape > 0) {
        u.dnu_a[a] = xia[Pb];
      } else {
        u.dnu_a[a] = 0.0;
      }
      double* za = u.z_a + a * d;
      z_dir1(u, xia, Lv, za);
      u.delta_a[a] = 2.0 * dot(d, u.z0, za);

      for (int p = 0; p < Pb; ++p) {
        const double* zp = u.z1 + p * d;
        double* zpa = u.z_pa + (a * Pb + p) * d;
        z_dir_unit(u, xia, ds, Lv, p, zp, za, zpa);
        u.d_pa[a * Pb + p] = 2.0 * (dot(d, u.z0, zpa) + dot(d, zp, za));
      }
    }

    int ab = 0;
    for (int a = 0; a < u.A; ++a) {
      const double* xia = xi + a * P;
      const double* dsa = u.ds_a + a * d;
      const double* Lva = u.Lv_a + a * d * d;
      const double* za = u.z_a + a * d;
      for (int b = a; b < u.A; ++b, ++ab) {
        const double* xib = xi + b * P;
        const double* dsb = u.ds_a + b * d;
        const double* Lvb = u.Lv_a + b * d * d;
        const double* zb = u.z_a + b * d;
        double* zab = u.z_ab + ab * d;
        z_dir2(u, xia, dsa, Lva, xib, dsb, Lvb, za, zb, zab);
        u.d_ab[ab] = 2.0 * (dot(d, u.z0, zab) + dot(d, za, zb));
      }
    }
  }

  // c3[t] = sum_pq M_pq l_pqt, from the tables z_p and z_pq;
  // C[a*P*P + p*P + q] = D^3 l[e_p, e_q, xi_a] (full symmetric).
  LAPLACE_HD void d3_contracted(const unit_type& u, const double* M, double* c3, double* C) const {
    const int Pb = d + d * (d + 1) / 2;
    const int P = Pb + Radial::n_shape;

    // C_a[p, q] = compose<3>(p, q, a), plus shape entries.
    for (int a = 0; a < u.A; ++a) {
      double* Ca = C + a * P * P;
      const double* xia = u.xi + a * P;
      const double* dsa = u.ds_a + a * d;
      const double* gLa = Precision ? nullptr : u.gL_a + a * d;
      const double* za = u.z_a + a * d;
      const double da_val = u.delta_a[a];
      const double dnu_a = u.dnu_a[a];

      int idx2 = 0;
      for (int p = 0; p < Pb; ++p) {
        const double* zp = u.z1 + p * d;
        const double* zpa = u.z_pa + (a * Pb + p) * d;
        const double dpa_val = u.d_pa[a * Pb + p];
        for (int q = p; q < Pb; ++q, ++idx2) {
          const double* zq = u.z1 + q * d;
          const double* zpq = u.z2 + idx2 * d;
          const double* zqa = u.z_pa + (a * Pb + q) * d;
          const double z0_zpqa = z0_dot_z_dir3_unit2(u, xia, dsa, gLa, p, q, zp, zq, zpq, za, zpa, zqa);
          const double d_pqa =
              2.0 * (z0_zpqa + dot(d, zp, zqa) + dot(d, zq, zpa) + dot(d, za, zpq));
          const double d3_sub[8] = {0.0, u.d_p[p], u.d_p[q], u.d_pq[idx2], da_val, dpa_val, u.d_pa[a * Pb + q], d_pqa};
          const double dnu3[3] = {0.0, 0.0, dnu_a};
          const double val = compose<3>(u.radial, d3_sub, dnu3, 0);
          Ca[p * P + q] = Ca[q * P + p] = val;
        }
      }
      if constexpr (Radial::n_shape > 0) {
        for (int p = 0; p < Pb; ++p) {
          const double d2_sub[4] = {0.0, u.d_p[p], da_val, u.d_pa[a * Pb + p]};
          const double dnu2[2] = {0.0, dnu_a};
          const double val = compose<2>(u.radial, d2_sub, dnu2, 1);
          Ca[p * P + Pb] = Ca[Pb * P + p] = val;
        }
        const double d1_sub[2] = {0.0, da_val};
        const double dnu1[1] = {dnu_a};
        Ca[Pb * P + Pb] = compose<1>(u.radial, d1_sub, dnu1, 2);
      }
    }

    c3_from_tables(u, M, c3);
  }

  // n[ab] = sum_p D^4 l[e_p, v, xi_a, xi_b] with v = M e_p, a <= b.
  LAPLACE_HD void d4_contracted(const unit_type& u, const double* M, double* n) const {
    const int nAB = u.A * (u.A + 1) / 2;
    for (int ab = 0; ab < nAB; ++ab) n[ab] = 0.0;
    if (u.A <= 0) return;

    const int Pb = d + d * (d + 1) / 2;
    const int P = Pb + Radial::n_shape;

    for (int p = 0; p < Pb; ++p) {
      const double* v = M + p * P;
      unpack_dir(u, v, u.ds_v, u.Lv_v, u.gL_v);
      double dnu_v = 0.0;
      if constexpr (Radial::n_shape > 0) {
        dnu_v = v[Pb];
      }
      z_dir1(u, v, u.Lv_v, u.z_v);
      const double d_v = 2.0 * dot(d, u.z0, u.z_v);

      const double* zp = u.z1 + p * d;
      z_dir_unit(u, v, u.ds_v, u.Lv_v, p, zp, u.z_v, u.z_pv);
      const double d_pv = 2.0 * (dot(d, u.z0, u.z_pv) + dot(d, zp, u.z_v));

      for (int a = 0; a < u.A; ++a) {
        const double* xia = u.xi + a * P;
        const double* dsa = u.ds_a + a * d;
        const double* Lva = u.Lv_a + a * d * d;
        const double* za = u.z_a + a * d;
        const double* zpa = u.z_pa + (a * Pb + p) * d;
        double* zva = u.z_va + a * d;
        double* zpva = u.z_pva + a * d;
        z_dir2(u, v, u.ds_v, u.Lv_v, xia, dsa, Lva, u.z_v, za, zva);
        z_dir_unit3(u, p, v, u.ds_v, u.Lv_v, xia, dsa, Lva, zp, u.z_v, za, u.z_pv, zpa, zva, zpva);
        if constexpr (!Radial::linear) {
          u.d_va[a] = 2.0 * (dot(d, u.z0, zva) + dot(d, u.z_v, za));
          u.d_pva[a] = 2.0 * (dot(d, u.z0, zpva) + dot(d, zp, zva) + dot(d, u.z_v, zpa) + dot(d, za, u.z_pv));
        }
      }

      int ab = 0;
      for (int a = 0; a < u.A; ++a) {
        const double* xia = u.xi + a * P;
        const double* dsa = u.ds_a + a * d;
        const double* Lva = u.Lv_a + a * d * d;
        const double* gLa = Precision ? nullptr : u.gL_a + a * d;
        const double* za = u.z_a + a * d;
        const double* zpa = u.z_pa + (a * Pb + p) * d;
        const double* zva = u.z_va + a * d;
        const double* zpva = u.z_pva + a * d;
        for (int b = a; b < u.A; ++b, ++ab) {
          const double* xib = u.xi + b * P;
          const double* dsb = u.ds_a + b * d;
          const double* Lvb = u.Lv_a + b * d * d;
          const double* gLb = Precision ? nullptr : u.gL_a + b * d;
          const double* zb = u.z_a + b * d;
          const double* zpb = u.z_pa + (b * Pb + p) * d;
          const double* zvb = u.z_va + b * d;
          const double* zpvb = u.z_pva + b * d;
          const double* zab = u.z_ab + ab * d;

          z_dir3(u, v, u.ds_v, u.Lv_v, xia, dsa, Lva, xib, dsb, Lvb, u.z_v, za, zb, zva, zvb, zab, u.z_vab);
          z_dir_unit3(u, p, xia, dsa, Lva, xib, dsb, Lvb, zp, za, zb, zpa, zpb, zab, u.z_pab);
          const double z0_zpvab = z0_dot_z_unit4(u, p, v, u.ds_v, u.gL_v, xia, dsa, gLa, xib, dsb, gLb, zp, u.z_v, za,
                                                 zb, u.z_pv, zpa, zpb, zva, zvb, zab, zpva, zpvb, u.z_pab, u.z_vab);
          const double d_pvab = 2.0 * (z0_zpvab + dot(d, zp, u.z_vab) + dot(d, u.z_v, u.z_pab) + dot(d, za, zpvb) +
                                       dot(d, zb, zpva) + dot(d, u.z_pv, zab) + dot(d, zpa, zvb) + dot(d, zpb, zva));
          if constexpr (Radial::linear) {
            n[ab] += u.radial.h(1, 0) * d_pvab;
          } else {
            const double d_vab =
                2.0 * (dot(d, u.z0, u.z_vab) + dot(d, u.z_v, zab) + dot(d, za, zvb) + dot(d, zb, zva));
            const double d_pab =
                2.0 * (dot(d, u.z0, u.z_pab) + dot(d, zp, zab) + dot(d, za, zpb) + dot(d, zb, zpa));
            const double d4[16] = {
                0.0,
                u.d_p[p],
                d_v,
                d_pv,
                u.delta_a[a],
                u.d_pa[a * Pb + p],
                u.d_va[a],
                u.d_pva[a],
                u.delta_a[b],
                u.d_pa[b * Pb + p],
                u.d_va[b],
                u.d_pva[b],
                u.d_ab[ab],
                d_pab,
                d_vab,
                d_pvab,
            };
            const double dnu4[4] = {0.0, dnu_v, u.dnu_a[a], u.dnu_a[b]};
            n[ab] += compose<4>(u.radial, d4, dnu4, 0);
          }
        }
      }
    }

    if constexpr (Radial::n_shape > 0) {
      const double* v = M + Pb * P;
      unpack_dir(u, v, u.ds_v, u.Lv_v, u.gL_v);
      const double dnu_v = v[Pb];
      z_dir1(u, v, u.Lv_v, u.z_v);
      const double d_v = 2.0 * dot(d, u.z0, u.z_v);

      for (int a = 0; a < u.A; ++a) {
        const double* xia = u.xi + a * P;
        const double* dsa = u.ds_a + a * d;
        const double* Lva = u.Lv_a + a * d * d;
        const double* za = u.z_a + a * d;
        double* zva = u.z_va + a * d;
        z_dir2(u, v, u.ds_v, u.Lv_v, xia, dsa, Lva, u.z_v, za, zva);
        u.d_va[a] = 2.0 * (dot(d, u.z0, zva) + dot(d, u.z_v, za));
      }

      int ab = 0;
      for (int a = 0; a < u.A; ++a) {
        const double* xia = u.xi + a * P;
        const double* dsa = u.ds_a + a * d;
        const double* Lva = u.Lv_a + a * d * d;
        const double* za = u.z_a + a * d;
        const double* zva = u.z_va + a * d;
        for (int b = a; b < u.A; ++b, ++ab) {
          const double* xib = u.xi + b * P;
          const double* dsb = u.ds_a + b * d;
          const double* Lvb = u.Lv_a + b * d * d;
          const double* zb = u.z_a + b * d;
          const double* zvb = u.z_va + b * d;
          const double* zab = u.z_ab + ab * d;

          z_dir3(u, v, u.ds_v, u.Lv_v, xia, dsa, Lva, xib, dsb, Lvb, u.z_v, za, zb, zva, zvb, zab, u.z_vab);
          const double d_vab =
              2.0 * (dot(d, u.z0, u.z_vab) + dot(d, u.z_v, zab) + dot(d, za, zvb) + dot(d, zb, zva));
          const double d3[8] = {0.0, d_v, u.delta_a[a], u.d_va[a], u.delta_a[b], u.d_va[b], u.d_ab[ab], d_vab};
          const double dnu3[3] = {dnu_v, u.dnu_a[a], u.dnu_a[b]};
          n[ab] += compose<3>(u.radial, d3, dnu3, 1);
        }
      }
    }
  }

 private:
  // Helper to carve n doubles from w (or just advance off when w == nullptr).
  LAPLACE_HD static double* carve_slice(double* w, int& off, int n) {
    double* ptr = w ? w + off : nullptr;
    off += n;
    return ptr;
  }

  // Single workspace layout function shared by scratch_size and prepare.
  LAPLACE_HD int carve(int order, int A, double* w, unit_type* u) const {
    const int Pb = d + d * (d + 1) / 2;
    const int NP2 = Pb * (Pb + 1) / 2;
    const int nAB = A * (A + 1) / 2;
    int off = 0;

    double* L = carve_slice(w, off, d * d);
    double* G = nullptr;
    if constexpr (!Precision) {
      G = carve_slice(w, off, d * d);
    }
    double* exp_s = carve_slice(w, off, d);
    double* r = carve_slice(w, off, d);
    double* z0 = carve_slice(w, off, d);
    double* g = nullptr;
    if constexpr (!Precision) {
      g = carve_slice(w, off, d);
    }

    double* z1 = nullptr;
    double* d_p = nullptr;
    if (order >= 1) {
      z1 = carve_slice(w, off, Pb * d);
      d_p = carve_slice(w, off, Pb);
    }

    double* z2 = nullptr;
    double* d_pq = nullptr;
    if (order >= 2) {
      z2 = carve_slice(w, off, NP2 * d);
      d_pq = carve_slice(w, off, NP2);
    }

    double* ds_a = nullptr;
    double* Lv_a = nullptr;
    double* gL_a = nullptr;
    double* z_a = nullptr;
    double* delta_a = nullptr;
    double* dnu_a = nullptr;
    double* z_pa = nullptr;
    double* d_pa = nullptr;
    double* z_ab = nullptr;
    double* d_ab = nullptr;
    double* ds_v = nullptr;
    double* Lv_v = nullptr;
    double* gL_v = nullptr;
    double* z_v = nullptr;
    double* z_pv = nullptr;
    double* kq = nullptr;
    double* a_q = nullptr;
    double* e_t = nullptr;
    if (order >= 3) {
      if (A > 0) {
        ds_a = carve_slice(w, off, A * d);
        Lv_a = carve_slice(w, off, A * d * d);
        if constexpr (!Precision) {
          gL_a = carve_slice(w, off, A * d);
        }
        z_a = carve_slice(w, off, A * d);
        delta_a = carve_slice(w, off, A);
        dnu_a = carve_slice(w, off, A);
        z_pa = carve_slice(w, off, A * Pb * d);
        d_pa = carve_slice(w, off, A * Pb);
        z_ab = carve_slice(w, off, nAB * d);
        d_ab = carve_slice(w, off, nAB);
      }
      ds_v = carve_slice(w, off, d);
      Lv_v = carve_slice(w, off, d * d);
      if constexpr (!Precision) {
        gL_v = carve_slice(w, off, d);
      }
      z_v = carve_slice(w, off, d);
      z_pv = carve_slice(w, off, d);
      kq = carve_slice(w, off, Pb * d);
      if constexpr (!Radial::linear) {
        a_q = carve_slice(w, off, Pb);
        e_t = carve_slice(w, off, Pb);
      }
    }

    double* z_va = nullptr;
    double* z_pva = nullptr;
    double* d_va = nullptr;
    double* d_pva = nullptr;
    double* z_vab = nullptr;
    double* z_pab = nullptr;
    if (order >= 4 && A > 0) {
      z_va = carve_slice(w, off, A * d);
      z_pva = carve_slice(w, off, A * d);
      d_va = carve_slice(w, off, A);
      d_pva = carve_slice(w, off, A);
      z_vab = carve_slice(w, off, d);
      z_pab = carve_slice(w, off, d);
    }

    if (u) {
      u->L = L;
      u->G = G;
      u->exp_s = exp_s;
      u->r = r;
      u->z0 = z0;
      u->g = g;
      u->z1 = z1;
      u->d_p = d_p;
      u->z2 = z2;
      u->d_pq = d_pq;
      u->ds_a = ds_a;
      u->Lv_a = Lv_a;
      u->gL_a = gL_a;
      u->z_a = z_a;
      u->delta_a = delta_a;
      u->dnu_a = dnu_a;
      u->z_pa = z_pa;
      u->d_pa = d_pa;
      u->z_ab = z_ab;
      u->d_ab = d_ab;
      u->ds_v = ds_v;
      u->Lv_v = Lv_v;
      u->gL_v = gL_v;
      u->z_v = z_v;
      u->z_pv = z_pv;
      u->kq = kq;
      u->a_q = a_q;
      u->e_t = e_t;
      u->z_va = z_va;
      u->z_pva = z_pva;
      u->d_va = d_va;
      u->d_pva = d_pva;
      u->z_vab = z_vab;
      u->z_pab = z_pab;
    }
    return off;
  }

  // Contracted third derivative c3[t] = sum_{p,q} M_{pq} l_{pqt} from the
  // precomputed tables z_p, z_pq, d_p and d_pq, with no triangular solves.
  // For base coordinates p, q, t < Pb:
  //   l_pqt = h(1,0) dd_pqt + h(2,0) (dl_p dd_qt + dl_q dd_pt + dl_t dd_pq)
  //         + h(3,0) dl_p dl_q dl_t,
  // plus the shape cross terms when Radial::n_shape > 0. Every sum over M is
  // taken once.
  LAPLACE_HD void c3_from_tables(const unit_type& u, const double* M, double* c3) const {
    const int Pb = d + d * (d + 1) / 2;
    const int P = Pb + Radial::n_shape;

    // Pass 1: for each row q < Pb of M, form w = sum_p M[q,p] z_p, a_q, k_q,
    // and (covariance form) wd_i = w[i] when q is the diagonal coordinate i.
    double* w = u.z_v;
    for (int q = 0; q < Pb; ++q) {
      const double* Mq = M + q * P;
      for (int m = 0; m < d; ++m) w[m] = 0.0;
      double aq = 0.0;
      for (int p = 0; p < Pb; ++p) {
        const double mp = Mq[p];
        const double* zp = u.z1 + p * d;
        for (int m = 0; m < d; ++m) w[m] += mp * zp[m];
        if constexpr (!Radial::linear) {
          aq += mp * u.d_p[p];
        }
      }
      if constexpr (!Radial::linear) {
        u.a_q[q] = aq;
      } else {
        (void)aq;
      }

      double* kq = u.kq + q * d;
      if constexpr (!Precision) {
        for (int j = 0; j < d; ++j) {
          double hqj = 0.0;
          for (int i = j; i < d; ++i) {
            const int p_ij = d + i * (i + 1) / 2 + j;
            const double s_ij = (i == j) ? u.exp_s[i] : 1.0;
            hqj += Mq[p_ij] * s_ij * u.g[i];
          }
          kq[j] = 2.0 * (w[j] - hqj);
        }
        if (q >= d) {
          int rq = 0, jq = 0;
          theta_coord(q, d, rq, jq);
          if (rq == jq) u.gL_v[rq] = w[rq];
        }
      } else {
        for (int j = 0; j < d; ++j) kq[j] = 2.0 * w[j];
      }
    }

    // Pass 2: accumulate Y = sum_{p,q} M[p,q] z_pq and T = sum_{p,q} M[p,q] dd_pq.
    double* Y = u.z_pv;
    for (int m = 0; m < d; ++m) Y[m] = 0.0;
    double T = 0.0;
    int idx2 = 0;
    for (int p = 0; p < Pb; ++p) {
      const double* Mp = M + p * P;
      for (int q = p; q < Pb; ++q, ++idx2) {
        const double c = (p == q) ? Mp[q] : 2.0 * Mp[q];
        const double* zpq = u.z2 + idx2 * d;
        for (int m = 0; m < d; ++m) Y[m] += c * zpq[m];
        if constexpr (!Radial::linear) {
          T += c * u.d_pq[idx2];
        }
      }
    }

    // Scalars S, bd, weights f_q (overwriting a_q), and shifted vector yb.
    double S = 0.0;
    double bd = 0.0;
    if constexpr (!Radial::linear) {
      const double two_h20 = 2.0 * u.radial.h(2, 0);
      double two_h11 = 0.0;
      if constexpr (Radial::n_shape > 0) {
        two_h11 = 2.0 * u.radial.h(1, 1);
      }
      for (int q = 0; q < Pb; ++q) {
        const double aq = u.a_q[q];
        S += aq * u.d_p[q];
        double fq = two_h20 * aq;
        if constexpr (Radial::n_shape > 0) {
          const double bq = M[q * P + Pb];
          bd += bq * u.d_p[q];
          fq += two_h11 * bq;
        }
        u.a_q[q] = fq;
      }
      if constexpr (Radial::n_shape == 0) {
        (void)two_h11;
      }
    }

    const double* yb = Y;
    if constexpr (!Precision) {
      double* yb_buf = u.z_v;
      for (int i = 0; i < d; ++i) {
        const int dgi = d + i * (i + 1) / 2 + i;
        const double mi = M[dgi * P + dgi];
        yb_buf[i] = Y[i] - u.g[i] * u.exp_s[i] * mi;
      }
      yb = yb_buf;
    }

    // Pass 3: accumulate D_t (in c3) and E_t (in e_t) over pairs q <= t.
    for (int t = 0; t < Pb; ++t) c3[t] = 0.0;
    if constexpr (!Radial::linear) {
      for (int t = 0; t < Pb; ++t) u.e_t[t] = 0.0;
    }
    idx2 = 0;
    for (int q = 0; q < Pb; ++q) {
      const double* kq = u.kq + q * d;
      double fq = 0.0;
      if constexpr (!Radial::linear) {
        fq = u.a_q[q];
      }
      for (int t = q; t < Pb; ++t, ++idx2) {
        const double* zqt = u.z2 + idx2 * d;
        c3[t] += dot(d, kq, zqt);
        if constexpr (!Radial::linear) {
          const double dd_qt = u.d_pq[idx2];
          u.e_t[t] += fq * dd_qt;
          if (q != t) {
            c3[q] += dot(d, u.kq + t * d, zqt);
            u.e_t[q] += u.a_q[t] * dd_qt;
          }
        } else {
          if (q != t) {
            c3[q] += dot(d, u.kq + t * d, zqt);
          }
        }
      }
      if constexpr (Radial::linear) {
        (void)fq;
      }
    }

    // Pass 4: finish D_t with the remaining diagonal and Y terms, and assemble c3.
    const double two_h10 = 2.0 * u.radial.h(1, 0);
    double dl_coeff = 0.0;
    if constexpr (!Radial::linear) {
      dl_coeff = u.radial.h(2, 0) * T + u.radial.h(3, 0) * S;
      if constexpr (Radial::n_shape > 0) {
        const double m_ss = M[Pb * P + Pb];
        dl_coeff += 2.0 * u.radial.h(2, 1) * bd + m_ss * u.radial.h(1, 2);
      }
    } else {
      (void)T;
      (void)S;
      (void)bd;
      (void)dl_coeff;
    }

    for (int t = 0; t < Pb; ++t) {
      double Dt = c3[t] + dot(d, u.z1 + t * d, yb);
      if constexpr (!Precision) {
        if (t >= d) {
          int i = 0, j = 0;
          theta_coord(t, d, i, j);
          const bool diag = (i == j);
          const double st = diag ? u.exp_s[i] : 1.0;
          Dt -= st * u.g[i] * Y[j];
          if (diag) {
            const double mi = M[t * P + t];
            Dt -= u.exp_s[i] * u.g[i] * (2.0 * u.gL_v[i] + mi * u.z0[i]);
          }
        }
      } else {
        if (t < d) {
          const int dgt = d + t * (t + 1) / 2 + t;
          const double mt = M[dgt * P + dgt];
          Dt -= mt * u.exp_s[t] * u.z0[t];
        } else {
          int i = 0, j = 0;
          theta_coord(t, d, i, j);
          if (i == j) {
            const double mi = M[t * P + t];
            Dt += u.exp_s[i] * u.z0[i] * (mi * u.r[i] - 2.0 * M[t * P + i]);
          }
        }
      }
      if constexpr (Radial::linear) {
        c3[t] = two_h10 * Dt;
      } else {
        c3[t] = two_h10 * Dt + u.e_t[t] + u.d_p[t] * dl_coeff;
      }
    }

    if constexpr (Radial::n_shape > 0) {
      if constexpr (Radial::linear) {
        c3[Pb] = 0.0;
      } else {
        const double m_ss = M[Pb * P + Pb];
        c3[Pb] = u.radial.h(1, 1) * T + u.radial.h(2, 1) * S + 2.0 * u.radial.h(1, 2) * bd + m_ss * u.radial.h(0, 3);
      }
    }
  }

  // Unpack a direction v of length P into ds (diagonal derivatives), Lv (the
  // directional derivative of L), and gL = Lv' * g (covariance form only).
  LAPLACE_HD void unpack_dir(const unit_type& u, const double* v, double* ds, double* Lv, double* gL) const {
    for (int i = 0; i < d; ++i) {
      double* Lvi = Lv + i * d;
      for (int j = 0; j < i; ++j) Lvi[j] = v[d + i * (i + 1) / 2 + j];
      const double dsi = v[d + i * (i + 1) / 2 + i];
      ds[i] = dsi;
      Lvi[i] = u.exp_s[i] * dsi;
      for (int j = i + 1; j < d; ++j) Lvi[j] = 0.0;
    }
    if constexpr (!Precision) {
      mul_lower_T(d, Lv, u.g, gL);
    }
  }

  // First coordinate derivatives z_p for p = 0..Pb-1.
  // Covariance: p < d: -G[:, p]; p >= d (r, j): -c * z0[j] * G[:, r].
  // Precision:  p < d: -L[p, :]; p >= d (r, j): c * r[r] * e_j.
  LAPLACE_HD void build_z1(const unit_type& u) const {
    if constexpr (!Precision) {
      for (int p = 0; p < d; ++p) {
        double* zp = u.z1 + p * d;
        for (int m = 0; m < p; ++m) zp[m] = 0.0;
        for (int m = p; m < d; ++m) zp[m] = -u.G[m * d + p];
      }
      for (int i = 0; i < d; ++i) {
        for (int j = 0; j <= i; ++j) {
          const int p = d + i * (i + 1) / 2 + j;
          const double sc = (i == j) ? u.exp_s[i] : 1.0;
          const double c = -sc * u.z0[j];
          double* zp = u.z1 + p * d;
          for (int m = 0; m < i; ++m) zp[m] = 0.0;
          for (int m = i; m < d; ++m) zp[m] = c * u.G[m * d + i];
        }
      }
    } else {
      for (int p = 0; p < d; ++p) {
        double* zp = u.z1 + p * d;
        const double* Lp = u.L + p * d;
        for (int m = 0; m <= p; ++m) zp[m] = -Lp[m];
        for (int m = p + 1; m < d; ++m) zp[m] = 0.0;
      }
      for (int i = 0; i < d; ++i) {
        for (int j = 0; j <= i; ++j) {
          const int p = d + i * (i + 1) / 2 + j;
          const double sc = (i == j) ? u.exp_s[i] : 1.0;
          double* zp = u.z1 + p * d;
          for (int m = 0; m < d; ++m) zp[m] = 0.0;
          zp[j] = sc * u.r[i];
        }
      }
    }
  }

  // Second coordinate derivatives z_pq for 0 <= p <= q < Pb.
  LAPLACE_HD void build_z2(const unit_type& u) const {
    const int Pb = d + d * (d + 1) / 2;
    if constexpr (!Precision) {
      int idx2 = 0;
      for (int p = 0; p < Pb; ++p) {
        const double* zp = u.z1 + p * d;
        int rp = 0, jp = 0;
        double sp = 0.0;
        bool diag_p = false;
        if (p >= d) {
          theta_coord(p, d, rp, jp);
          diag_p = (rp == jp);
          sp = diag_p ? u.exp_s[rp] : 1.0;
        }
        for (int q = p; q < Pb; ++q, ++idx2) {
          double* zpq = u.z2 + idx2 * d;
          for (int m = 0; m < d; ++m) zpq[m] = 0.0;
          const double* zq = u.z1 + q * d;
          if (p >= d) {
            double cp = -sp * zq[jp];
            if (p == q && diag_p) cp -= sp * u.z0[jp];
            for (int m = rp; m < d; ++m) zpq[m] += cp * u.G[m * d + rp];
          }
          if (q >= d) {
            int rq = 0, jq = 0;
            theta_coord(q, d, rq, jq);
            const double sq = (rq == jq) ? u.exp_s[rq] : 1.0;
            const double cq = -sq * zp[jq];
            for (int m = rq; m < d; ++m) zpq[m] += cq * u.G[m * d + rq];
          }
        }
      }
    } else {
      int idx2 = 0;
      for (int p = 0; p < Pb; ++p) {
        int rp = 0, jp = 0;
        double sp = 0.0;
        bool diag_p = false;
        if (p >= d) {
          theta_coord(p, d, rp, jp);
          diag_p = (rp == jp);
          sp = diag_p ? u.exp_s[rp] : 1.0;
        }
        for (int q = p; q < Pb; ++q, ++idx2) {
          double* zpq = u.z2 + idx2 * d;
          for (int m = 0; m < d; ++m) zpq[m] = 0.0;
          if (p < d && q >= d) {
            int rq = 0, jq = 0;
            theta_coord(q, d, rq, jq);
            if (rq == p) {
              const double sq = (rq == jq) ? u.exp_s[rq] : 1.0;
              zpq[jq] = -sq;
            }
          } else if (p >= d && p == q && diag_p) {
            zpq[jp] = sp * u.r[rp];
          }
        }
      }
    }
  }

  // First directional derivative z_v along direction (dmu, Lv).
  // Covariance: G (-dmu - Lv z0).
  // Precision:  Lv' r - L' dmu.
  LAPLACE_HD void z_dir1(const unit_type& u, const double* dmu, const double* Lv, double* out) const {
    if constexpr (!Precision) {
      for (int i = 0; i < d; ++i) out[i] = -dmu[i];
      sub_lower_mul(d, out, Lv, u.z0);
      lower_mul_inplace(d, u.G, out);
    } else {
      mul_lower_T(d, Lv, u.r, out);
      sub_lower_T_mul(d, out, u.L, dmu);
    }
  }

  // Mixed second derivative z_{p, v} along unit coordinate p < Pb and direction v.
  // Covariance: G ( -Lv z_p - [p >= d] c z_v[j] e_r - [diag] c ds[j] z0[j] e_j ).
  // Precision:  p < d: -Lv[p, :]; p >= d: (-c dmu[r] + [diag] c ds[j] r[j]) e_j.
  LAPLACE_HD void z_dir_unit(const unit_type& u, const double* dmu, const double* ds, const double* Lv, int p,
                             const double* zp, const double* zv, double* out) const {
    if constexpr (!Precision) {
      for (int i = 0; i < d; ++i) out[i] = 0.0;
      sub_lower_mul(d, out, Lv, zp);
      if (p >= d) {
        int rp = 0, jp = 0;
        theta_coord(p, d, rp, jp);
        const bool diag = (rp == jp);
        const double sc = diag ? u.exp_s[rp] : 1.0;
        out[rp] -= sc * zv[jp];
        if (diag) out[rp] -= sc * ds[jp] * u.z0[jp];
      }
      lower_mul_inplace(d, u.G, out);
    } else {
      if (p < d) {
        const double* Lvp = Lv + p * d;
        for (int j = 0; j <= p; ++j) out[j] = -Lvp[j];
        for (int j = p + 1; j < d; ++j) out[j] = 0.0;
      } else {
        for (int j = 0; j < d; ++j) out[j] = 0.0;
        int rp = 0, jp = 0;
        theta_coord(p, d, rp, jp);
        const bool diag = (rp == jp);
        const double sc = diag ? u.exp_s[rp] : 1.0;
        double val = -sc * dmu[rp];
        if (diag) val += sc * ds[jp] * u.r[jp];
        out[jp] = val;
      }
    }
  }

  // Second directional derivative z_{1, 2} along two general directions.
  // Covariance: G ( -Lv1 z2 - Lv2 z1 - exp_s * ds1 * ds2 * z0 ).
  // Precision:  exp_s * ds1 * ds2 * r - Lv1' dmu2 - Lv2' dmu1.
  LAPLACE_HD void z_dir2(const unit_type& u, const double* dmu1, const double* ds1, const double* Lv1,
                         const double* dmu2, const double* ds2, const double* Lv2, const double* z1, const double* z2,
                         double* out) const {
    if constexpr (!Precision) {
      for (int i = 0; i < d; ++i) out[i] = -u.exp_s[i] * ds1[i] * ds2[i] * u.z0[i];
      sub_lower_mul(d, out, Lv1, z2);
      sub_lower_mul(d, out, Lv2, z1);
      lower_mul_inplace(d, u.G, out);
    } else {
      for (int i = 0; i < d; ++i) out[i] = u.exp_s[i] * ds1[i] * ds2[i] * u.r[i];
      sub_lower_T_mul(d, out, Lv1, dmu2);
      sub_lower_T_mul(d, out, Lv2, dmu1);
    }
  }

  // Third directional derivative z_{1, 2, 3} along three general directions.
  // Covariance: G ( -Lv1 z23 - Lv2 z13 - Lv3 z12
  //                 - exp_s (s1 s2 z3 + s1 s3 z2 + s2 s3 z1 + s1 s2 s3 z0) ).
  // Precision:  exp_s (s1 s2 s3 r - s1 s2 dmu3 - s1 s3 dmu2 - s2 s3 dmu1).
  LAPLACE_HD void z_dir3(const unit_type& u, const double* dmu1, const double* ds1, const double* Lv1,
                         const double* dmu2, const double* ds2, const double* Lv2, const double* dmu3,
                         const double* ds3, const double* Lv3, const double* z1, const double* z2, const double* z3,
                         const double* z12, const double* z13, const double* z23, double* out) const {
    if constexpr (!Precision) {
      for (int i = 0; i < d; ++i) {
        const double s1 = ds1[i], s2 = ds2[i], s3 = ds3[i];
        out[i] = -u.exp_s[i] * (s1 * s2 * z3[i] + s1 * s3 * z2[i] + s2 * s3 * z1[i] + s1 * s2 * s3 * u.z0[i]);
      }
      sub_lower_mul(d, out, Lv1, z23);
      sub_lower_mul(d, out, Lv2, z13);
      sub_lower_mul(d, out, Lv3, z12);
      lower_mul_inplace(d, u.G, out);
    } else {
      (void)Lv1;
      (void)Lv2;
      (void)Lv3;
      (void)z1;
      (void)z2;
      (void)z3;
      (void)z12;
      (void)z13;
      (void)z23;
      for (int i = 0; i < d; ++i) {
        const double s1 = ds1[i], s2 = ds2[i], s3 = ds3[i];
        out[i] = u.exp_s[i] * (s1 * s2 * s3 * u.r[i] - s1 * s2 * dmu3[i] - s1 * s3 * dmu2[i] - s2 * s3 * dmu1[i]);
      }
    }
  }

  // Third directional derivative z_{p, v, a} along unit coordinate p < Pb and
  // two general directions v, a.
  // Covariance: w_i = -(L_v z_pa)_i - (L_a z_pv)_i - e_i dv_i da_i z_p[i];
  //   if p >= d: w_r -= c z_va[j];
  //   if p is diagonal: w_j -= c (dv_j z_a[j] + da_j z_v[j] + dv_j da_j z0[j]);
  //   result G w.
  // Precision: zero vector, except:
  //   p < d: component p = -e_p dv_p da_p;
  //   p diagonal: component j = c (dv_j da_j r_j - da_j dmu_v[j] - dv_j dmu_a[j]).
  LAPLACE_HD void z_dir_unit3(const unit_type& u, int p, const double* dmu_v, const double* dv, const double* Lv,
                              const double* dmu_a, const double* da, const double* La, const double* zp,
                              const double* zv, const double* za, const double* zpv, const double* zpa,
                              const double* zva, double* out) const {
    if constexpr (!Precision) {
      (void)dmu_v;
      (void)dmu_a;
      for (int i = 0; i < d; ++i) out[i] = -u.exp_s[i] * dv[i] * da[i] * zp[i];
      sub_lower_mul(d, out, Lv, zpa);
      sub_lower_mul(d, out, La, zpv);
      if (p >= d) {
        int rp = 0, jp = 0;
        theta_coord(p, d, rp, jp);
        const bool diag = (rp == jp);
        const double c = diag ? u.exp_s[rp] : 1.0;
        out[rp] -= c * zva[jp];
        if (diag) {
          out[jp] -= c * (dv[jp] * za[jp] + da[jp] * zv[jp] + dv[jp] * da[jp] * u.z0[jp]);
        }
      }
      lower_mul_inplace(d, u.G, out);
    } else {
      (void)Lv;
      (void)La;
      (void)zp;
      (void)zv;
      (void)za;
      (void)zpv;
      (void)zpa;
      (void)zva;
      for (int i = 0; i < d; ++i) out[i] = 0.0;
      if (p < d) {
        out[p] = -u.exp_s[p] * dv[p] * da[p];
      } else {
        int rp = 0, jp = 0;
        theta_coord(p, d, rp, jp);
        if (rp == jp) {
          const double c = u.exp_s[jp];
          out[jp] = c * (dv[jp] * da[jp] * u.r[jp] - da[jp] * dmu_v[jp] - dv[jp] * dmu_a[jp]);
        }
      }
    }
  }

  // Inner product z0 . z_{p, q, a} for unit coordinates p, q < Pb (in either
  // order) and a general direction a.
  LAPLACE_HD double z0_dot_z_dir3_unit2(const unit_type& u, const double* dmu_a, const double* ds_a,
                                        const double* gL_a, int p, int q, const double* zp, const double* zq,
                                        const double* zpq, const double* za, const double* zpa,
                                        const double* zqa) const {
    if constexpr (!Precision) {
      (void)dmu_a;
      double neg_val = dot(d, gL_a, zpq);
      if (p >= d) {
        int rp = 0, jp = 0;
        theta_coord(p, d, rp, jp);
        const bool diag_p = (rp == jp);
        const double gsp = u.g[rp] * (diag_p ? u.exp_s[rp] : 1.0);
        neg_val += gsp * zqa[jp];
        if (diag_p) {
          neg_val += gsp * ds_a[jp] * zq[jp];
          if (p == q) neg_val += gsp * (za[jp] + ds_a[jp] * u.z0[jp]);
        }
      }
      if (q >= d) {
        int rq = 0, jq = 0;
        theta_coord(q, d, rq, jq);
        const bool diag_q = (rq == jq);
        const double gsq = u.g[rq] * (diag_q ? u.exp_s[rq] : 1.0);
        neg_val += gsq * zpa[jq];
        if (diag_q) neg_val += gsq * ds_a[jq] * zp[jq];
      }
      return -neg_val;
    } else {
      (void)gL_a;
      (void)zp;
      (void)zq;
      (void)zpq;
      (void)za;
      (void)zpa;
      (void)zqa;
      if (p < d) {
        if (q >= d) {
          int rq = 0, jq = 0;
          theta_coord(q, d, rq, jq);
          if (rq == jq && rq == p) return -u.z0[p] * u.exp_s[p] * ds_a[p];
        }
        return 0.0;
      }
      if (q < d) {
        int rp = 0, jp = 0;
        theta_coord(p, d, rp, jp);
        if (rp == jp && rp == q) return -u.z0[q] * u.exp_s[q] * ds_a[q];
        return 0.0;
      }
      if (p == q) {
        int rp = 0, jp = 0;
        theta_coord(p, d, rp, jp);
        if (rp == jp) return u.z0[jp] * u.exp_s[jp] * (ds_a[jp] * u.r[jp] - dmu_a[jp]);
      }
      return 0.0;
    }
  }

  // Inner product z0 . z_{p, v, a, b} for unit coordinate p < Pb and three
  // general directions v, a, b.
  // Covariance: neg = gL_v.z_pab + gL_a.z_pvb + gL_b.z_pva
  //   + sum_i g_i e_i (dv da z_pb + dv db z_pa + da db z_pv + dv da db z_p)_i;
  //   if p >= d: neg += g_r c z_vab[j];
  //   if diagonal: neg += g_j c (dv z_ab + da z_vb + db z_va
  //     + dv da z_b + dv db z_a + da db z_v + dv da db z0)_j;
  //   result -neg.
  // Precision:
  //   p < d: -z0[p] e_p dv_p da_p db_p;
  //   p diagonal: z0[j] c (dv da db r - da db dmu_v - dv db dmu_a - dv da dmu_b)_j;
  //   otherwise 0.
  LAPLACE_HD double z0_dot_z_unit4(const unit_type& u, int p, const double* dmu_v, const double* dv,
                                   const double* gL_v, const double* dmu_a, const double* da, const double* gL_a,
                                   const double* dmu_b, const double* db, const double* gL_b, const double* zp,
                                   const double* zv, const double* za, const double* zb, const double* zpv,
                                   const double* zpa, const double* zpb, const double* zva, const double* zvb,
                                   const double* zab, const double* zpva, const double* zpvb, const double* zpab,
                                   const double* zvab) const {
    if constexpr (!Precision) {
      (void)dmu_v;
      (void)dmu_a;
      (void)dmu_b;
      double neg = dot(d, gL_v, zpab) + dot(d, gL_a, zpvb) + dot(d, gL_b, zpva);
      for (int i = 0; i < d; ++i) {
        const double svi = dv[i], sai = da[i], sbi = db[i];
        neg += u.g[i] * u.exp_s[i] *
               (svi * sai * zpb[i] + svi * sbi * zpa[i] + sai * sbi * zpv[i] + svi * sai * sbi * zp[i]);
      }
      if (p >= d) {
        int rp = 0, jp = 0;
        theta_coord(p, d, rp, jp);
        const bool diag = (rp == jp);
        const double gsp = u.g[rp] * (diag ? u.exp_s[rp] : 1.0);
        neg += gsp * zvab[jp];
        if (diag) {
          const double sv = dv[jp], sa = da[jp], sb = db[jp];
          neg += gsp * (sv * zab[jp] + sa * zvb[jp] + sb * zva[jp] + sv * sa * zb[jp] + sv * sb * za[jp] +
                        sa * sb * zv[jp] + sv * sa * sb * u.z0[jp]);
        }
      }
      return -neg;
    } else {
      (void)gL_v;
      (void)gL_a;
      (void)gL_b;
      (void)zp;
      (void)zv;
      (void)za;
      (void)zb;
      (void)zpv;
      (void)zpa;
      (void)zpb;
      (void)zva;
      (void)zvb;
      (void)zab;
      (void)zpva;
      (void)zpvb;
      (void)zpab;
      (void)zvab;
      if (p < d) {
        return -u.z0[p] * u.exp_s[p] * dv[p] * da[p] * db[p];
      }
      int rp = 0, jp = 0;
      theta_coord(p, d, rp, jp);
      if (rp == jp) {
        const double sv = dv[jp], sa = da[jp], sb = db[jp];
        const double c = u.exp_s[jp];
        return u.z0[jp] * c * (sv * sa * sb * u.r[jp] - sa * sb * dmu_v[jp] - sv * sb * dmu_a[jp] -
                               sv * sa * dmu_b[jp]);
      }
      return 0.0;
    }
  }
};

}  // namespace laplace::distrib::detail_mv_unit
