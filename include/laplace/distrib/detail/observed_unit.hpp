// Directional derivatives, orders 1 to 5, of the log-density of the observed
// components of an elliptical law with location mu, log-Cholesky matrix
// (covariance Sigma = L L' or precision Q = L L') and optional shape.
//
// Let B be the rows of L that matter, one per index of `perm`: the observed
// components (covariance), or the missing and then the observed ones
// (precision). F is the lower Cholesky factor of B B', so F F' is the
// covariance of the observed components, or F_oo F_oo' their precision.
// For a set S of directions, a subscript S is the mixed derivative along S:
//   K_S = F^-1 B_S,  Phi_S = F^-1 F_S,
//   Phi_S = low( sum_{A in S} K_A K_{S-A}' - sum_{0 < A < S} Phi_A Phi_{S-A}' ),
// low() the lower triangle with half the diagonal. With z = F^-1 r (covariance)
// or F_oo' r (precision), r = y - mu on the observed components:
//   covariance  z_S = -F^-1 mu_S - sum_{0 < A} Phi_A z_{S-A},
//   precision   z_S = -F_oo' mu_S + sum_{0 < A} Phi_A,oo' w_{S-A},  w_C = (F_oo' r)_C with F_oo fixed,
// and (log F_jj)_S follows from the diagonals of the Phi_A by set partitions.
// The derivative along the full set needs only z0' X z0 and the trace of X, X
// the matrix under low(), so it costs no triangular recursion.
//
// The rows of B may also hold the censored components of a unit, after the
// observed ones (covariance) or between the missing and the observed ones
// (precision); detail/censored_unit.hpp reads their rows of K and Phi.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/multivariate_unit_triples.hpp>
#include <laplace/math/elementary.hpp>

#include <new>

namespace laplace::distrib::detail_mv_unit {

template <bool Precision, class Radial>
struct observed_elliptical {
  int d = 1;

  struct unit_type {
    const double* g = nullptr;  // 5 P link derivatives, or nullptr
    int order = 0;
    int o = 0;   // observed components
    int n = 0;   // rows of B: observed and censored (covariance) or d (precision)
    int m0 = 0;  // first observed row: 0 (covariance) or d - o (precision)
    int m1 = 0;  // end of the observed rows: o (covariance) or d (precision)
    bool linear = true;       // locations and entries off the diagonal linear in the directions
    bool diag_linear = true;  // log-diagonals linear
    int* perm = nullptr;      // component of each row
    Radial* radial = nullptr;
    double log_det = 0.0;     // sum of log F_jj over the observed rows
    double* F = nullptr;      // n x n
    double* Fi = nullptr;     // F^-1
    double* K0 = nullptr;     // n x d, orthonormal rows
    double* z0 = nullptr;     // n, zero on the missing rows
    double* a0 = nullptr;     // K0' z0 (d)
    double* g0 = nullptr;     // F^-T z0 (n)
    double* gm = nullptr;     // weight of mu_S in z0 . z_S: g0 (covariance) or F_oo z0 (precision)
    double* W0 = nullptr;     // F^-T K0 over the observed rows (n x d)
    double* e = nullptr;      // 5 d: L_ii times the sum of the partial Bell polynomials of its link
  };

  LAPLACE_HD observed_elliptical() = default;
  LAPLACE_HD explicit observed_elliptical(int dim) : d(dim) {}

  LAPLACE_HD int param_size() const { return d + d * (d + 1) / 2 + Radial::n_shape; }

  LAPLACE_HD static constexpr int radial_doubles() {
    return static_cast<int>((sizeof(Radial) + sizeof(double) - 1) / sizeof(double));
  }

  LAPLACE_HD int unit_size(int order) const {
    (void)order;
    return (d + 1) / 2 + radial_doubles() + 4 * d * d + 4 * d + 5 * d;
  }

  LAPLACE_HD int dir_size() const { return 0; }

  // K (d d), Phi (d d), z, w, log F, a = K' z0, b = Phi' z0, c = Phi_oo z0, p (d each), delta
  LAPLACE_HD int vec_size() const { return 2 * d * d + 7 * d + 1; }
  LAPLACE_HD int vec_size(int order) const { return (void)order, vec_size(); }

  // Whether the log-density depends on parameter p.
  LAPLACE_HD bool active(const unit_type& u, int p) const {
    if (u.n == u.m0) return false;
    int i = p;
    if (p >= d) {
      if (Precision || p == d + d * (d + 1) / 2) return true;
      int j = 0;
      theta_coord(p, d, i, j);
    }
    for (int k = u.m0; k < u.n; ++k)
      if (u.perm[k] == i) return true;
    return false;
  }

  LAPLACE_HD unit_type prepare(const double* y, const double* par, const double* g, int order, double* w) const {
    return prepare(y, par, g, order, w, nullptr);
  }

  // state: per component 0 observed, 1 censored, 2 missing; nullptr reads a NaN of y as missing.
  LAPLACE_HD unit_type prepare(const double* y, const double* par, const double* g, int order, double* w,
                               const int* state) const {
    static_assert(alignof(Radial) <= alignof(double), "the radial part lives in a buffer of doubles");
    const int Pb = d + d * (d + 1) / 2;
    const int P = Pb + Radial::n_shape;
    unit_type u{};
    u.g = g;
    u.order = order;

    double* p = w;
    auto take = [&p](int k) {
      double* const q = p;
      p += k;
      return q;
    };
    u.perm = reinterpret_cast<int*>(take((d + 1) / 2));
    u.radial = new (static_cast<void*>(take(radial_doubles()))) Radial{};
    u.F = take(d * d);
    u.Fi = take(d * d);
    u.K0 = take(d * d);
    u.W0 = take(d * d);
    u.z0 = take(d);
    u.a0 = take(d);
    u.g0 = take(d);
    u.gm = take(d);
    u.e = take(5 * d);

    int n = 0;
    auto append = [&](int which) {
      for (int i = 0; i < d; ++i)
        if ((state != nullptr ? state[i] : (y[i] == y[i] ? 0 : 2)) == which) u.perm[n++] = i;
    };
    if constexpr (Precision) {
      append(2);
      append(1);
      u.m0 = n;
    }
    append(0);
    u.m1 = n;
    u.o = n - u.m0;
    if constexpr (!Precision) append(1);
    u.n = n;
    const int m1 = u.m1;

    const double* const mu = par;
    const double* const theta = par + d;
    for (int i = 0; i < d; ++i) {
      const int diag = d + i * (i + 1) / 2 + i;
      const double lii = math::exp(par[diag]);
      if (g == nullptr) {
        for (int k = 0; k < 5; ++k) u.e[k * d + i] = lii;
        continue;
      }
      double gj[5];
      for (int k = 0; k < 5; ++k) gj[k] = g[k * P + diag];
      for (int k = 1; k <= 5; ++k) {
        double b[6]{};
        link_bell(gj, k, b);
        double s = 0.0;
        for (int m = 1; m <= k; ++m) s += b[m];
        u.e[(k - 1) * d + i] = lii * s;
      }
      for (int k = 1; k < 5; ++k) {
        if (g[k * P + diag] != 0.0) u.diag_linear = false;
        if (g[k * P + i] != 0.0) u.linear = false;
        for (int j = 0; j < i; ++j)
          if (g[k * P + d + i * (i + 1) / 2 + j] != 0.0) u.linear = false;
      }
    }

    // B = F K0 by Gram-Schmidt on the rows, taken twice, and F^-1
    for (int k = 0; k < n; ++k) {
      double* const v = u.K0 + k * d;
      double* const Fk = u.F + k * n;
      const int i = u.perm[k];
      for (int j = 0; j < d; ++j) v[j] = j < i ? theta[i * (i + 1) / 2 + j] : 0.0;
      v[i] = math::exp(theta[i * (i + 1) / 2 + i]);
      for (int l = 0; l < n; ++l) Fk[l] = 0.0;
      for (int pass = 0; pass < 2; ++pass)
        for (int l = 0; l < k; ++l) {
          const double* const q = u.K0 + l * d;
          const double s = dot(d, v, q);
          Fk[l] += s;
          for (int j = 0; j < d; ++j) v[j] -= s * q[j];
        }
      const double f = Kokkos::sqrt(dot(d, v, v));
      Fk[k] = f;
      for (int j = 0; j < d; ++j) v[j] /= f;
      if (k >= u.m0 && k < m1) u.log_det += math::log(f);
      double* const Gk = u.Fi + k * n;
      for (int j = 0; j < n; ++j) Gk[j] = 0.0;
      Gk[k] = 1.0 / f;
      for (int j = 0; j < k; ++j) {
        double s = 0.0;
        for (int l = j; l < k; ++l) s += Fk[l] * u.Fi[l * n + j];
        Gk[j] = -s / f;
      }
    }

    for (int k = 0; k < n; ++k) {
      double s = 0.0;
      if constexpr (!Precision) {
        if (k < m1)
          for (int l = 0; l <= k; ++l) s += u.Fi[k * n + l] * (y[u.perm[l]] - mu[u.perm[l]]);
      } else if (k >= u.m0) {
        for (int l = k; l < n; ++l) s += u.F[l * n + k] * (y[u.perm[l]] - mu[u.perm[l]]);
      }
      u.z0[k] = s;
    }
    for (int j = 0; j < d; ++j) {
      double s = 0.0;
      for (int k = u.m0; k < m1; ++k) s += u.K0[k * d + j] * u.z0[k];
      u.a0[j] = s;
    }
    for (int k = 0; k < n; ++k) {
      double s = 0.0;
      double* const Wk = u.W0 + k * d;
      for (int j = 0; j < d; ++j) Wk[j] = 0.0;
      for (int l = k < u.m0 ? u.m0 : k; l < m1; ++l) {
        const double f = u.Fi[l * n + k];
        s += f * u.z0[l];
        for (int j = 0; j < d; ++j) Wk[j] += f * u.K0[l * d + j];
      }
      u.g0[k] = s;
      if constexpr (Precision) {
        s = 0.0;
        for (int l = u.m0; l <= k; ++l) s += u.F[k * n + l] * u.z0[l];
      }
      u.gm[k] = s;
    }

    double delta = 0.0;
    for (int k = u.m0; k < m1; ++k) delta += u.z0[k] * u.z0[k];
    u.radial->init(u.o, delta, Radial::n_shape > 0 ? par + Pb : nullptr, order);
    if constexpr (Radial::n_shape > 0) {
      if (g != nullptr) {
        double gnu[5];
        for (int k = 0; k < 5; ++k) gnu[k] = g[k * P + Pb];
        for (int m = 0; m <= order; ++m) {
          double row[6]{};
          for (int c = 1; c <= order - m; ++c) {
            double b[6]{};
            link_bell(gnu, c, b);
            for (int k = 1; k <= c; ++k) row[c] += u.radial->H[7 * m + k] * b[k];
          }
          for (int c = 1; c <= order - m; ++c) u.radial->H[7 * m + c] = row[c];
        }
      }
    }
    return u;
  }

  LAPLACE_HD double value(const unit_type& u) const {
    return (Precision ? u.log_det : -u.log_det) + u.radial->h(0, 0);
  }

  // The derivatives along a single direction, S = {0}.
  LAPLACE_HD void single(const unit_type& u, const double* x, double* dir, double* vec) const {
    (void)dir;
    const double* xs[5] = {x, nullptr, nullptr, nullptr, nullptr};
    const double* v[2] = {nullptr, nullptr};
    node(u, 1, xs, v, vec);
  }

  LAPLACE_HD void subset(const unit_type& u, int S, const double* const* x, const double* const* dir,
                         const double* const* v, double* vec) const {
    (void)dir;
    node(u, S, x, v, vec);
  }

  // D^n l along S = {0, ..., n - 1}, 1 <= n <= 5, from the vectors of its proper subsets.
  LAPLACE_HD double derivative(const unit_type& u, int S, const double* const* x, const double* const* dir,
                               const double* const* v, double* tmp) const {
    (void)dir;
    (void)tmp;
    const int c = popcount5(S);
    const int n = u.n, m0 = u.m0, m1 = u.m1;
    double quad = 0.0;    // z0' X z0 / 2
    double half_tr = 0.0;  // trace of X over the observed rows, halved
    double zz = 0.0;      // z0 . z_S without its term in Phi_S
    double lin = 0.0;     // sum of (log F_jj)_S without its term in Phi_S
    double prod = 0.0;    // sum over the pairs {A, S - A} of z_A . z_{S-A}

    const int P = param_size();
    for (int k = 0; k < m1; ++k) {
      const int i = u.perm[k];
      const int row = d + i * (i + 1) / 2;
      const double* const Wk = u.W0 + k * d;
      double t = u.e[(c - 1) * d + i];
      for (int q = 0; q < c; ++q) t *= x[q][row + i];
      quad += u.g0[k] * t * u.a0[i];
      half_tr += Wk[i] * t;
      if (c == 1 || !u.linear) {
        for (int j = 0; j < i; ++j) {
          const double s = theta_S(u.g, P, S, c, x, row + j);
          quad += u.g0[k] * s * u.a0[j];
          half_tr += Wk[j] * s;
        }
        if (k >= m0) zz -= u.gm[k] * theta_S(u.g, P, S, c, x, i);
      }
    }
    for (int A = (S - 1) & S; A > 0; A = (A - 1) & S) {
      const double* const vA = v[A];
      const double* const vC = v[S ^ A];
      if constexpr (!Precision) {
        const double* const bA = vA + off_b();
        for (int k = 0; k < m1; ++k) zz -= bA[k] * vC[off_z() + k];
      } else {
        const double* const cA = vA + off_c();
        for (int k = m0; k < m1; ++k) zz += cA[k] * vC[off_w() + k];
      }
      if (!(A & 1)) continue;  // each pair once
      const double* const aA = vA + off_a();
      const double* const aC = vC + off_a();
      for (int j = 0; j < d; ++j) quad += aA[j] * aC[j];
      const double* const bA = vA + off_b();
      const double* const bC = vC + off_b();
      for (int j = 0; j < m1; ++j) quad -= bA[j] * bC[j];
      for (int k = m0; k < m1; ++k) {
        half_tr += dot(d, vA + k * d, vC + k * d) - dot(k + 1, vA + off_phi() + k * n, vC + off_phi() + k * n);
        lin -= vA[off_l() + k] * vC[off_phi() + k * n + k];
        prod += vA[off_z() + k] * vC[off_z() + k];
      }
    }
    const double log_f = half_tr + lin;
    const double delta_S = 2.0 * (zz + (Precision ? quad : -quad) + prod);
    const double sigma_log = Precision ? log_f : -log_f;

    if constexpr (Radial::linear) {
      return sigma_log + u.radial->h(1, 0) * delta_S;
    } else {
      double dtab[32];
      dtab[0] = 0.0;
      for (int Q = 1; Q < S; ++Q) dtab[Q] = v[Q][vec_size() - 1];
      dtab[S] = delta_S;
      double dnu[5]{};
      if constexpr (Radial::n_shape > 0) {
        for (int q = 0; q < c; ++q) dnu[q] = x[q][P - 1];
      }
      double r = 0.0;
      if (c == 1) r = compose<1>(*u.radial, dtab, dnu);
      else if (c == 2) r = compose<2>(*u.radial, dtab, dnu);
      else if (c == 3) r = compose<3>(*u.radial, dtab, dnu);
      else if (c == 4) r = compose<4>(*u.radial, dtab, dnu);
      else r = compose_order<5>(*u.radial, dtab, dnu);
      return sigma_log + r;
    }
  }

  // Derivatives of the coordinates (mu_o, log-Cholesky of F_oo) of the law of the observed components, along the
  // single direction whose vector is vec: J, of length o + o (o + 1) / 2.
  LAPLACE_HD void inner_direction(const unit_type& u, const double* x, const double* vec, double* J) const {
    const int n = u.n, m0 = u.m0, o = u.o;
    const double* const Phi = vec + off_phi();
    for (int k = 0; k < o; ++k) {
      J[k] = x[u.perm[m0 + k]];
      double* const Jk = J + o + k * (k + 1) / 2;
      for (int j = 0; j < k; ++j) {
        double s = 0.0;
        for (int l = j; l <= k; ++l) s += u.F[(m0 + k) * n + m0 + l] * Phi[(m0 + l) * n + m0 + j];
        Jk[j] = s;
      }
      Jk[k] = Phi[(m0 + k) * n + m0 + k];
    }
  }

  LAPLACE_HD int off_phi() const { return d * d; }
  LAPLACE_HD int off_z() const { return 2 * d * d; }
  LAPLACE_HD int off_w() const { return 2 * d * d + d; }
  LAPLACE_HD int off_l() const { return 2 * d * d + 2 * d; }
  LAPLACE_HD int off_a() const { return 2 * d * d + 3 * d; }
  LAPLACE_HD int off_b() const { return 2 * d * d + 4 * d; }
  LAPLACE_HD int off_c() const { return 2 * d * d + 5 * d; }
  LAPLACE_HD int off_p() const { return 2 * d * d + 6 * d; }

  // The vectors of the set S from those of its proper subsets.
  LAPLACE_HD void node(const unit_type& u, int S, const double* const* x, const double* const* v,
                       double* vec) const {
    const int c = popcount5(S);
    const int lb = S & -S;
    const int n = u.n, m0 = u.m0, m1 = u.m1;
    const int P = param_size();
    double* const K = vec;
    double* const Phi = vec + off_phi();
    double* const z = vec + off_z();
    double* const w = vec + off_w();
    double* const l = vec + off_l();
    double* const a = vec + off_a();
    double* const b = vec + off_b();
    double* const cz = vec + off_c();
    double* const p = vec + off_p();
    const bool entries = c == 1 || !u.linear;

    for (int i = 0; i < d; ++i) p[i] = c == 1 ? x[first_bit(S)][d + i * (i + 1) / 2 + i] : v[lb][off_p() + i] * v[S ^ lb][off_p() + i];

    // K = F^-1 B_S
    for (int q = 0; q < n * d; ++q) K[q] = 0.0;
    for (int k = 0; k < n; ++k) {
      const int i = u.perm[k];
      const int row = d + i * (i + 1) / 2;
      const double t = u.e[(c - 1) * d + i] * p[i];
      if (t != 0.0)
        for (int r = k; r < n; ++r) K[r * d + i] += u.Fi[r * n + k] * t;
      if (!entries) continue;
      for (int j = 0; j < i; ++j) {
        const double s = theta_S(u.g, P, S, c, x, row + j);
        if (s != 0.0)
          for (int r = k; r < n; ++r) K[r * d + j] += u.Fi[r * n + k] * s;
      }
    }

    // Phi = low(X)
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j <= i; ++j) {
        double s = dot(d, K + i * d, u.K0 + j * d) + dot(d, u.K0 + i * d, K + j * d);
        for (int A = (S - 1) & S; A > 0; A = (A - 1) & S) {
          const double* const vA = v[A];
          const double* const vC = v[S ^ A];
          s += dot(d, vA + i * d, vC + j * d) - dot(j + 1, vA + off_phi() + i * n, vC + off_phi() + j * n);
        }
        Phi[i * n + j] = i == j ? 0.5 * s : s;
      }
      for (int j = i + 1; j < n; ++j) Phi[i * n + j] = 0.0;
    }

    // z_S
    for (int k = 0; k < n; ++k) z[k] = w[k] = 0.0;
    if constexpr (!Precision) {
      if (entries)
        for (int k = 0; k < m1; ++k) {
          const double t = theta_S(u.g, P, S, c, x, u.perm[k]);
          for (int r = k; r < m1; ++r) z[r] -= u.Fi[r * n + k] * t;
        }
      for (int A = S; A > 0; A = (A - 1) & S) {
        const double* const PA = A == S ? Phi : v[A] + off_phi();
        const double* const zC = A == S ? u.z0 : v[S ^ A] + off_z();
        for (int i = 0; i < m1; ++i) z[i] -= dot(i + 1, PA + i * n, zC);
      }
    } else {
      if (entries)
        for (int k = m0; k < n; ++k) {
          const double t = theta_S(u.g, P, S, c, x, u.perm[k]);
          for (int j = m0; j <= k; ++j) w[j] -= u.F[k * n + j] * t;
        }
      for (int j = m0; j < n; ++j) z[j] = w[j];
      for (int A = S; A > 0; A = (A - 1) & S) {
        const double* const PA = A == S ? Phi : v[A] + off_phi();
        const double* const wC = A == S ? u.z0 : v[S ^ A] + off_w();
        for (int k = m0; k < n; ++k)
          for (int j = m0; j <= k; ++j) z[j] += PA[k * n + j] * wC[k];
      }
    }

    // log F_jj, and delta
    double ds = 0.0;
    for (int k = m0; k < m1; ++k) ds += u.z0[k] * z[k];
    for (int k = 0; k < n; ++k) l[k] = Phi[k * n + k];
    for (int A = (S - 1) & S; A > 0; A = (A - 1) & S) {
      if (!(A & lb)) continue;
      const double* const vA = v[A];
      const double* const vC = v[S ^ A];
      for (int k = 0; k < n; ++k) l[k] -= vA[off_l() + k] * vC[off_phi() + k * n + k];
      for (int k = m0; k < m1; ++k) ds += vA[off_z() + k] * vC[off_z() + k];
    }
    vec[vec_size() - 1] = 2.0 * ds;

    for (int j = 0; j < d; ++j) a[j] = 0.0;
    for (int j = 0; j < n; ++j) b[j] = cz[j] = 0.0;
    for (int k = m0; k < m1; ++k) {
      const double zk = u.z0[k];
      for (int j = 0; j < d; ++j) a[j] += zk * K[k * d + j];
      for (int j = 0; j <= k; ++j) b[j] += zk * Phi[k * n + j];
      cz[k] = dot(k - m0 + 1, Phi + k * n + m0, u.z0 + m0);
    }
  }

  LAPLACE_HD static int first_bit(int S) {
    int i = 0;
    while (!(S & (1 << i))) ++i;
    return i;
  }
};

// The interface of mv_unit_kernel for the law a rule evaluates: value, gradient, Hessian and the contractions of
// orders 3 and 4, in the d + d (d + 1) / 2 (+ 1) parameters of the complete law.
template <class Rule>
struct rule_unit_kernel {
  Rule rule;

  struct unit_type {
    typename Rule::unit_type base;
    const double* xi = nullptr;
    int A = 0;
    double* ident = nullptr;  // P x P
    double* e = nullptr;      // P: the vectors of the unit directions
    double* x = nullptr;      // A: of the directions
    double* ex = nullptr;     // A x P: of the pairs (unit direction, direction)
    double* xx = nullptr;     // of the pairs of directions
    double* work = nullptr;
  };

  LAPLACE_HD explicit rule_unit_kernel(int dim) : rule(dim) {}

  LAPLACE_HD int param_size() const { return rule.param_size(); }

  LAPLACE_HD int scratch_size(int order, int A) const { return carve(order, A, nullptr, nullptr); }

  LAPLACE_HD unit_type prepare(const double* y, const double* par, int order, int A, double* w) const {
    unit_type u{};
    u.A = A;
    carve(order, A, w, &u);
    u.base = rule.prepare(y, par, nullptr, order, w);
    const int P = param_size();
    const int vs = rule.vec_size(u.base.order);
    if (order >= 1)
      for (int p = 0; p < P; ++p)
        for (int q = 0; q < P; ++q) u.ident[p * P + q] = p == q ? 1.0 : 0.0;
    if (order >= 2)
      for (int p = 0; p < P; ++p)
        if (rule.active(u.base, p)) rule.single(u.base, u.ident + p * P, nullptr, u.e + p * vs);
    return u;
  }

  LAPLACE_HD double value(const unit_type& u) const { return rule.value(u.base); }

  LAPLACE_HD void d1(const unit_type& u, double* g) const {
    const int P = param_size();
    const double* v[2] = {};
    for (int p = 0; p < P; ++p) {
      const double* x[5] = {u.ident + p * P};
      g[p] = rule.active(u.base, p) ? rule.derivative(u.base, 1, x, nullptr, v, nullptr) : 0.0;
    }
  }

  LAPLACE_HD void d2(const unit_type& u, double* H) const {
    const int P = param_size();
    const int vs = rule.vec_size(u.base.order);
    for (int p = 0; p < P; ++p)
      for (int q = p; q < P; ++q) {
        double h = 0.0;
        if (rule.active(u.base, p) && rule.active(u.base, q)) {
          const double* x[5] = {u.ident + p * P, u.ident + q * P};
          const double* v[4] = {nullptr, u.e + p * vs, u.e + q * vs, nullptr};
          h = rule.derivative(u.base, 3, x, nullptr, v, nullptr);
        }
        H[p * P + q] = H[q * P + p] = h;
      }
  }

  LAPLACE_HD void set_directions(unit_type& u, const double* xi) const {
    u.xi = xi;
    if (u.A <= 0 || u.base.order < 3) return;
    const int P = param_size();
    const int vs = rule.vec_size(u.base.order);
    for (int a = 0; a < u.A; ++a) {
      const double* const xa = xi + a * P;
      rule.single(u.base, xa, nullptr, u.x + a * vs);
      for (int p = 0; p < P; ++p)
        if (rule.active(u.base, p)) pair(u, u.ident + p * P, xa, u.e + p * vs, u.x + a * vs, u.ex + (a * P + p) * vs);
    }
    if (u.base.order < 4) return;
    for (int a = 0, ab = 0; a < u.A; ++a)
      for (int b = a; b < u.A; ++b, ++ab)
        pair(u, xi + a * P, xi + b * P, u.x + a * vs, u.x + b * vs, u.xx + ab * vs);
  }

  LAPLACE_HD void d3_contracted(const unit_type& u, const double* M, double* c3, double* C) const {
    const int P = param_size();
    const int vs = rule.vec_size(u.base.order);
    double* const mv = u.work;            // the rows of M as directions
    double* const emv = mv + P * vs;      // the pairs (p, row p)
    double* const pq = emv + P * vs;
    double* const tm = pq + vs;
    for (int t = 0; t < P; ++t) c3[t] = 0.0;
    for (int q = 0; q < u.A * P * P; ++q) C[q] = 0.0;
    for (int p = 0; p < P; ++p) {
      if (!rule.active(u.base, p)) continue;
      rule.single(u.base, M + p * P, nullptr, mv + p * vs);
      pair(u, u.ident + p * P, M + p * P, u.e + p * vs, mv + p * vs, emv + p * vs);
    }
    // sum_p D^3 l[e_p, M e_p, e_t], with the pair (p, t) at hand
    auto term = [&](int p, int t) {
      const double* x[5] = {u.ident + p * P, u.ident + t * P, M + p * P};
      pair(u, x[1], x[2], u.e + t * vs, mv + p * vs, tm);
      const double* v[8] = {nullptr, u.e + p * vs, u.e + t * vs, pq, mv + p * vs, emv + p * vs, tm, nullptr};
      c3[t] += rule.derivative(u.base, 7, x, nullptr, v, nullptr);
    };
    for (int p = 0; p < P; ++p) {
      if (!rule.active(u.base, p)) continue;
      for (int q = p; q < P; ++q) {
        if (!rule.active(u.base, q)) continue;
        pair(u, u.ident + p * P, u.ident + q * P, u.e + p * vs, u.e + q * vs, pq);
        for (int a = 0; a < u.A; ++a) {
          const double* x[5] = {u.ident + p * P, u.ident + q * P, u.xi + a * P};
          const double* v[8] = {nullptr,       u.e + p * vs,             u.e + q * vs, pq,
                                u.x + a * vs,  u.ex + (a * P + p) * vs,  u.ex + (a * P + q) * vs, nullptr};
          C[(a * P + p) * P + q] = C[(a * P + q) * P + p] = rule.derivative(u.base, 7, x, nullptr, v, nullptr);
        }
        term(p, q);
        if (q != p) term(q, p);  // the pair's vector is symmetric in p and q
      }
    }
  }

  LAPLACE_HD void d4_contracted(const unit_type& u, const double* M, double* n) const {
    const int P = param_size();
    const int vs = rule.vec_size(u.base.order);
    const int A = u.A;
    for (int ab = 0; ab < A * (A + 1) / 2; ++ab) n[ab] = 0.0;
    if (A <= 0) return;
    double* const m = u.work;           // the row M e_p
    double* const pm = m + vs;          // (p, m)
    double* const ma = pm + vs;         // (m, a)
    double* const pma = ma + A * vs;    // (p, m, a)
    double* const pab = pma + A * vs;   // (p, a, b)
    double* const mab = pab + vs;       // (m, a, b)
    for (int p = 0; p < P; ++p) {
      if (!rule.active(u.base, p)) continue;
      const double* x[5] = {u.ident + p * P, M + p * P};
      const double* v[16] = {};
      v[1] = u.e + p * vs;
      v[2] = m;
      v[3] = pm;
      rule.single(u.base, x[1], nullptr, m);
      pair(u, x[0], x[1], v[1], v[2], pm);
      for (int a = 0; a < A; ++a) {
        x[2] = u.xi + a * P;
        v[4] = u.x + a * vs;
        v[5] = u.ex + (a * P + p) * vs;
        v[6] = ma + a * vs;
        pair(u, x[1], x[2], v[2], v[4], ma + a * vs);
        rule.subset(u.base, 7, x, nullptr, v, pma + a * vs);
      }
      for (int a = 0, ab = 0; a < A; ++a) {
        x[2] = u.xi + a * P;
        v[4] = u.x + a * vs;
        v[5] = u.ex + (a * P + p) * vs;
        v[6] = ma + a * vs;
        v[7] = pma + a * vs;
        for (int b = a; b < A; ++b, ++ab) {
          x[3] = u.xi + b * P;
          v[8] = u.x + b * vs;
          v[9] = u.ex + (b * P + p) * vs;
          v[10] = ma + b * vs;
          v[11] = pma + b * vs;
          v[12] = u.xx + ab * vs;
          v[13] = pab;
          v[14] = mab;
          rule.subset(u.base, 13, x, nullptr, v, pab);
          rule.subset(u.base, 14, x, nullptr, v, mab);
          n[ab] += rule.derivative(u.base, 15, x, nullptr, v, nullptr);
        }
      }
    }
  }

 private:
  LAPLACE_HD void pair(const unit_type& u, const double* x0, const double* x1, const double* v0, const double* v1,
                       double* out) const {
    const double* x[5] = {x0, x1};
    const double* v[4] = {nullptr, v0, v1, nullptr};
    rule.subset(u.base, 3, x, nullptr, v, out);
  }

  LAPLACE_HD int carve(int order, int A, double* w, unit_type* u) const {
    const int P = param_size();
    const int vs = rule.vec_size(order);
    int off = rule.unit_size(order);
    auto take = [&](int n) {
      double* const q = w ? w + off : nullptr;
      off += n;
      return q;
    };
    double* const ident = take(order >= 1 ? P * P : 0);
    double* const e = take(order >= 2 ? P * vs : 0);
    double* const x = take(order >= 3 ? A * vs : 0);
    double* const ex = take(order >= 3 ? A * P * vs : 0);
    double* const xx = take(order >= 4 ? A * (A + 1) / 2 * vs : 0);
    const int w3 = (2 * P + 2) * vs, w4 = (4 + 2 * A) * vs;
    double* const work = take(order < 3 ? 0 : (order >= 4 && w4 > w3 ? w4 : w3));
    if (u) {
      u->ident = ident;
      u->e = e;
      u->x = x;
      u->ex = ex;
      u->xx = xx;
      u->work = work;
    }
    return off;
  }
};

template <bool Precision, class Radial>
using observed_unit_kernel = rule_unit_kernel<observed_elliptical<Precision, Radial>>;

}  // namespace laplace::distrib::detail_mv_unit
