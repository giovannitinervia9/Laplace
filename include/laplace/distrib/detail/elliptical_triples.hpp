// Triple-direction fourth and fifth derivative rule for elliptical laws
// parameterized by location mu, an unstructured log-Cholesky matrix parameter
// (covariance Sigma = L L' or precision Q = L L'), and optional shape parameter,
// with scalar parameter links theta_j = g_j(eta_j).
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/detail/elliptical_unit.hpp>
#include <laplace/distrib/detail/student_t_unit.hpp>
#include <laplace/distrib/detail/power_exponential_unit.hpp>
#include <laplace/math/elementary.hpp>

namespace laplace::distrib::detail_mv_unit {

template <bool Precision, class Radial>
struct elliptical_triples {
  int d = 1;

  struct unit_type {
    const double* g = nullptr;
    int order = 0;
    bool linear = true;
    bool diag_linear = true;
    Radial radial{};

    double* L = nullptr;
    double* G = nullptr;
    double* r = nullptr;
    double* z0 = nullptr;
    double* g0 = nullptr;
    double* e = nullptr;
  };

  LAPLACE_HD elliptical_triples() = default;
  LAPLACE_HD explicit elliptical_triples(int dim) : d(dim) {}

  LAPLACE_HD int param_size() const { return d + d * (d + 1) / 2 + Radial::n_shape; }

  LAPLACE_HD int unit_size(int order) const {
    (void)order;
    return d * d + (Precision ? 0 : d * d) + d + d + (Precision ? 0 : d) + 5 * d;
  }

  LAPLACE_HD int dir_size() const { return 2 * d + d * d; }

  LAPLACE_HD int vec_size() const { return 2 * d + 1; }

  LAPLACE_HD unit_type prepare(const double* y, const double* par, const double* g, int order, double* w) const {
    const int Pb = d + d * (d + 1) / 2;
    const int P = Pb + Radial::n_shape;

    unit_type u{};
    u.g = g;
    u.order = order;
    u.linear = true;
    u.diag_linear = true;

    double* p = w;
    u.L = p;
    p += d * d;
    if constexpr (!Precision) {
      u.G = p;
      p += d * d;
    }
    u.r = p;
    p += d;
    u.z0 = p;
    p += d;
    if constexpr (!Precision) {
      u.g0 = p;
      p += d;
    }
    u.e = p;

    const double* mu = par;
    const double* theta = par + d;

    for (int i = 0; i < d; ++i) {
      double* Li = u.L + i * d;
      for (int j = 0; j < i; ++j) Li[j] = theta[i * (i + 1) / 2 + j];
      const double si = theta[i * (i + 1) / 2 + i];
      const double lii = math::exp(si);
      Li[i] = lii;
      for (int j = i + 1; j < d; ++j) Li[j] = 0.0;

      if constexpr (!Precision) {
        double* Gi = u.G + i * d;
        const double gii = 1.0 / lii;
        Gi[i] = gii;
        for (int j = 0; j < i; ++j) {
          double s = 0.0;
          for (int k = j; k < i; ++k) s += Li[k] * u.G[k * d + j];
          Gi[j] = -gii * s;
        }
        for (int j = i + 1; j < d; ++j) Gi[j] = 0.0;
      }

      if (g == nullptr) {
        for (int k = 0; k < 5; ++k) u.e[k * d + i] = lii;
      } else {
        const int diag_idx = d + i * (i + 1) / 2 + i;
        double gj[5];
        for (int k = 0; k < 5; ++k) gj[k] = g[k * P + diag_idx];
        for (int k = 1; k <= 5; ++k) {
          double b[6]{};
          link_bell(gj, k, b);
          double bk = 0.0;
          for (int m = 1; m <= k; ++m) bk += b[m];
          u.e[(k - 1) * d + i] = lii * bk;
        }
      }
    }

    if (g != nullptr) {
      for (int i = 0; i < d; ++i) {
        for (int k = 1; k < 5; ++k) {
          if (g[k * P + i] != 0.0) u.linear = false;
        }
      }
      for (int i = 0; i < d; ++i) {
        for (int j = 0; j <= i; ++j) {
          const int idx = d + i * (i + 1) / 2 + j;
          for (int k = 1; k < 5; ++k) {
            if (g[k * P + idx] != 0.0) {
              if (j < i) {
                u.linear = false;
              } else {
                u.diag_linear = false;
              }
            }
          }
        }
      }
    }

    for (int i = 0; i < d; ++i) u.r[i] = y[i] - mu[i];
    if constexpr (!Precision) {
      mul_lower(d, u.G, u.r, u.z0);
      mul_lower_T(d, u.G, u.z0, u.g0);
    } else {
      mul_lower_T(d, u.L, u.r, u.z0);
    }

    const double delta = dot(d, u.z0, u.z0);
    const double* shape = Radial::n_shape > 0 ? par + Pb : nullptr;
    u.radial.init(d, delta, shape, order);

    if constexpr (Radial::n_shape > 0) {
      if (g != nullptr) {
        double gnu[5];
        for (int k = 0; k < 5; ++k) gnu[k] = g[k * P + Pb];
        for (int m = 0; m <= order; ++m) {
          double row[6]{};
          for (int c = 1; c <= order - m; ++c) {
            double b[6]{};
            link_bell(gnu, c, b);
            double s = 0.0;
            for (int k = 1; k <= c; ++k) s += u.radial.H[7 * m + k] * b[k];
            row[c] = s;
          }
          for (int c = 1; c <= order - m; ++c) u.radial.H[7 * m + c] = row[c];
        }
      }
    }

    return u;
  }

  LAPLACE_HD void single(const unit_type& u, const double* x, double* dir, double* vec) const {
    double* m1 = dir;
    double* gL = dir + d;
    double* L1 = dir + 2 * d;

    for (int i = 0; i < d; ++i) {
      m1[i] = (u.g ? u.g[i] : 1.0) * x[i];
    }
    for (int i = 0; i < d; ++i) {
      double* L1i = L1 + i * d;
      for (int j = 0; j < i; ++j) {
        const int idx = d + i * (i + 1) / 2 + j;
        L1i[j] = (u.g ? u.g[idx] : 1.0) * x[idx];
      }
      const int diag_idx = d + i * (i + 1) / 2 + i;
      L1i[i] = u.e[i] * x[diag_idx];
      for (int j = i + 1; j < d; ++j) L1i[j] = 0.0;
    }
    if constexpr (!Precision) {
      mul_lower_T(d, L1, u.g0, gL);
    } else {
      (void)gL;
    }

    double* z = vec;
    double* p = vec + d;
    for (int i = 0; i < d; ++i) p[i] = x[d + i * (i + 1) / 2 + i];

    if constexpr (!Precision) {
      mul_lower(d, L1, u.z0, z);
      for (int i = 0; i < d; ++i) z[i] = -m1[i] - z[i];
      lower_mul_inplace(d, u.G, z);
    } else {
      mul_lower_T(d, L1, u.r, z);
      sub_lower_T_mul(d, z, u.L, m1);
    }

    if constexpr (!Radial::linear) {
      vec[2 * d] = 2.0 * dot(d, u.z0, z);
    } else {
      vec[2 * d] = 0.0;
    }
  }

  LAPLACE_HD void subset(const unit_type& u, int S, const double* const* x, const double* const* dir,
                         const double* const* v, double* vec) const {
    const int lb = S & -S;
    const int n = popcount5(S);
    double* z_S = vec;
    double* p_S = vec + d;

    const double* p_lb = v[lb] + d;
    const double* p_rest = v[S ^ lb] + d;
    for (int i = 0; i < d; ++i) p_S[i] = p_lb[i] * p_rest[i];

    if constexpr (!Precision) {
      for (int i = 0; i < d; ++i) z_S[i] = 0.0;
      for (int i = 0; i < 5; ++i) {
        if (S & (1 << i)) {
          sub_lower_mul(d, z_S, dir[i] + 2 * d, v[S ^ (1 << i)]);
        }
      }
      for (int Q = S; Q > 0; Q = (Q - 1) & S) {
        if ((Q & (Q - 1)) == 0) continue;
        const int qn = popcount5(Q);
        const double* eq = u.e + (qn - 1) * d;
        const double* pq = (Q == S) ? p_S : (v[Q] + d);
        const double* z_rem = (Q == S) ? u.z0 : v[S ^ Q];
        for (int k = 0; k < d; ++k) z_S[k] -= eq[k] * pq[k] * z_rem[k];
      }
      if (!u.linear) {
        add_nonlinear_cov_w(u, S, n, x, v, z_S);
      }
      lower_mul_inplace(d, u.G, z_S);
    } else {
      form_precision_z(u, S, n, x, dir, v, p_S, z_S);
    }

    if constexpr (!Radial::linear) {
      const int rem = S ^ lb;
      double acc = 0.0;
      for (int sub = rem;; sub = (sub - 1) & rem) {
        const int Q = sub | lb;
        const int comp = S ^ Q;
        const double* zQ = (Q == S) ? z_S : v[Q];
        const double* zC = (comp == 0) ? u.z0 : v[comp];
        acc += dot(d, zQ, zC);
        if (sub == 0) break;
      }
      vec[2 * d] = 2.0 * acc;
    } else {
      vec[2 * d] = 0.0;
    }
  }

  LAPLACE_HD double derivative(const unit_type& u, int S, const double* const* x, const double* const* dir,
                               const double* const* v, double* tmp) const {
    const int n = (S == 15) ? 4 : 5;
    const int Pb = d + d * (d + 1) / 2;
    const int P = Pb + Radial::n_shape;
    constexpr double sigma = Precision ? 1.0 : -1.0;

    double* p_S = tmp + d;
    const double* p_1 = v[1] + d;
    const double* p_rest = v[S ^ 1] + d;
    for (int i = 0; i < d; ++i) p_S[i] = p_1[i] * p_rest[i];

    double q = 0.0;
    if constexpr (!Precision) {
      double neg_q = 0.0;
      for (int i = 0; i < n; ++i) {
        neg_q += dot(d, dir[i] + d, v[S ^ (1 << i)]);
      }
      for (int Q = S; Q > 0; Q = (Q - 1) & S) {
        if ((Q & (Q - 1)) == 0) continue;
        const int qn = popcount5(Q);
        const double* eq = u.e + (qn - 1) * d;
        const double* pq = (Q == S) ? p_S : (v[Q] + d);
        const double* z_rem = (Q == S) ? u.z0 : v[S ^ Q];
        for (int k = 0; k < d; ++k) neg_q += u.g0[k] * eq[k] * pq[k] * z_rem[k];
      }
      q = -neg_q;
      if (!u.linear) {
        q += nonlinear_cov_q(u, S, n, x, v);
      }
    } else {
      form_precision_z(u, S, n, x, dir, v, p_S, tmp);
      q = dot(d, u.z0, tmp);
    }

    double sum_d = q;
    for (int Q = 1; Q < S; Q += 2) {
      sum_d += dot(d, v[Q], v[S ^ Q]);
    }
    const double delta_S = 2.0 * sum_d;

    double val = 0.0;
    if constexpr (Radial::linear) {
      val = u.radial.h(1, 0) * delta_S;
    } else {
      double dtab[32];
      dtab[0] = 0.0;
      for (int Q = 1; Q < S; ++Q) dtab[Q] = v[Q][2 * d];
      dtab[S] = delta_S;
      double dnu[5]{};
      if constexpr (Radial::n_shape > 0) {
        for (int i = 0; i < n; ++i) dnu[i] = x[i][Pb];
      }
      if (S == 15) {
        val = compose_order<4>(u.radial, dtab, dnu);
      } else {
        val = compose_order<5>(u.radial, dtab, dnu);
      }
    }

    if (u.g != nullptr && !u.diag_linear) {
      double diag_sum = 0.0;
      for (int i = 0; i < d; ++i) {
        const int diag_idx = d + i * (i + 1) / 2 + i;
        diag_sum += u.g[(n - 1) * P + diag_idx] * p_S[i];
      }
      val += sigma * diag_sum;
    }
    return val;
  }

 private:
  // Non-linear link contributions to w in covariance form:
  //   w_i -= (mu_i)_S + sum_{Q subset S, |Q| >= 2} sum_{j < i} (L_ij)_Q z_{S-Q}[j].
  LAPLACE_HD void add_nonlinear_cov_w(const unit_type& u, int S, int n, const double* const* x,
                                      const double* const* v, double* w) const {
    const int P = param_size();
    for (int i = 0; i < d; ++i) {
      w[i] -= theta_S(u.g, P, S, n, x, i);
    }
    for (int Q = S; Q > 0; Q = (Q - 1) & S) {
      if ((Q & (Q - 1)) == 0) continue;
      const int qn = popcount5(Q);
      const double* z_rem = (Q == S) ? u.z0 : v[S ^ Q];
      for (int i = 1; i < d; ++i) {
        double acc = 0.0;
        for (int j = 0; j < i; ++j) {
          const int idx = d + i * (i + 1) / 2 + j;
          acc += theta_S(u.g, P, Q, qn, x, idx) * z_rem[j];
        }
        w[i] -= acc;
      }
    }
  }

  // Non-linear link contribution to q = g0' w in covariance form.
  LAPLACE_HD double nonlinear_cov_q(const unit_type& u, int S, int n, const double* const* x,
                                    const double* const* v) const {
    const int P = param_size();
    double acc = 0.0;
    for (int i = 0; i < d; ++i) {
      acc += u.g0[i] * theta_S(u.g, P, S, n, x, i);
    }
    for (int Q = S; Q > 0; Q = (Q - 1) & S) {
      if ((Q & (Q - 1)) == 0) continue;
      const int qn = popcount5(Q);
      const double* z_rem = (Q == S) ? u.z0 : v[S ^ Q];
      for (int i = 1; i < d; ++i) {
        const double g0i = u.g0[i];
        double row = 0.0;
        for (int j = 0; j < i; ++j) {
          const int idx = d + i * (i + 1) / 2 + j;
          row += theta_S(u.g, P, Q, qn, x, idx) * z_rem[j];
        }
        acc += g0i * row;
      }
    }
    return -acc;
  }

  // Precision form z_S for |S| = n >= 2.
  LAPLACE_HD void form_precision_z(const unit_type& u, int S, int n, const double* const* x,
                                   const double* const* dir, const double* const* v, const double* p_S,
                                   double* z_S) const {
    const double* en = u.e + (n - 1) * d;
    for (int k = 0; k < d; ++k) z_S[k] = en[k] * p_S[k] * u.r[k];

    if (n == 2) {
      int idx[2];
      int c = 0;
      for (int i = 0; i < 5; ++i) {
        if (S & (1 << i)) idx[c++] = i;
      }
      sub_lower_T_mul(d, z_S, dir[idx[1]] + 2 * d, dir[idx[0]]);
      sub_lower_T_mul(d, z_S, dir[idx[0]] + 2 * d, dir[idx[1]]);
    } else {
      const double* en1 = u.e + (n - 2) * d;
      for (int i = 0; i < 5; ++i) {
        if (S & (1 << i)) {
          const double* m1_i = dir[i];
          const double* p_rem = v[S ^ (1 << i)] + d;
          for (int k = 0; k < d; ++k) z_S[k] -= en1[k] * p_rem[k] * m1_i[k];
        }
      }
    }

    if (!u.linear) {
      add_nonlinear_prec_z(u, S, n, x, dir, v, z_S);
    }
  }

  // Non-linear link contributions to z_S in precision form:
  //   + (L_S,off)' r
  //   - sum_{i in S} (L_{S-i,off})' m1_i             (for n >= 3)
  //   - sum_{Q subset S, |Q| >= 2} (L_{S-Q})' mu_Q.
  LAPLACE_HD void add_nonlinear_prec_z(const unit_type& u, int S, int n, const double* const* x,
                                       const double* const* dir, const double* const* v, double* z_S) const {
    const int P = param_size();

    // + (off-diagonal part of L_S)' r.
    for (int i = 1; i < d; ++i) {
      const double ri = u.r[i];
      for (int j = 0; j < i; ++j) {
        const int idx = d + i * (i + 1) / 2 + j;
        z_S[j] += theta_S(u.g, P, S, n, x, idx) * ri;
      }
    }

    // For n >= 3, - sum_{i in S} (off-diagonal part of L_{S-i})' m1_i.
    if (n >= 3) {
      for (int a = 0; a < 5; ++a) {
        if (!(S & (1 << a))) continue;
        const int rem = S ^ (1 << a);
        const double* m1_a = dir[a];
        for (int i = 1; i < d; ++i) {
          const double m1i = m1_a[i];
          for (int j = 0; j < i; ++j) {
            const int idx = d + i * (i + 1) / 2 + j;
            z_S[j] -= theta_S(u.g, P, rem, n - 1, x, idx) * m1i;
          }
        }
      }
    }

    // - sum_{Q subset S, |Q| >= 2} (L_{S-Q})' mu_Q.
    for (int Q = S; Q > 0; Q = (Q - 1) & S) {
      if ((Q & (Q - 1)) == 0) continue;
      const int qn = popcount5(Q);
      const int R = S ^ Q;
      if (R == 0) {
        for (int i = 0; i < d; ++i) {
          const double mui = theta_S(u.g, P, Q, qn, x, i);
          if (mui == 0.0) continue;
          const double* Li = u.L + i * d;
          for (int j = 0; j <= i; ++j) z_S[j] -= Li[j] * mui;
        }
      } else if ((R & (R - 1)) == 0) {
        int ri = 0;
        while (!(R & (1 << ri))) ++ri;
        const double* L1 = dir[ri] + 2 * d;
        for (int i = 0; i < d; ++i) {
          const double mui = theta_S(u.g, P, Q, qn, x, i);
          if (mui == 0.0) continue;
          const double* L1i = L1 + i * d;
          for (int j = 0; j <= i; ++j) z_S[j] -= L1i[j] * mui;
        }
      } else {
        const int rn = popcount5(R);
        const double* er = u.e + (rn - 1) * d;
        const double* pr = v[R] + d;
        for (int i = 0; i < d; ++i) {
          const double mui = theta_S(u.g, P, Q, qn, x, i);
          if (mui == 0.0) continue;
          z_S[i] -= er[i] * pr[i] * mui;
          for (int j = 0; j < i; ++j) {
            const int idx = d + i * (i + 1) / 2 + j;
            z_S[j] -= theta_S(u.g, P, R, rn, x, idx) * mui;
          }
        }
      }
    }
  }
};

}  // namespace laplace::distrib::detail_mv_unit

namespace laplace::distrib {

template <>
struct mv_unit_triples_rule<mvgaussian1_distrib<detail_mv_unit::log_chol>>
    : detail_mv_unit::elliptical_triples<false, detail_mv_unit::gaussian_radial> {
  static constexpr bool available = true;
  LAPLACE_HD explicit mv_unit_triples_rule(const mvgaussian1_distrib<detail_mv_unit::log_chol>& law)
      : detail_mv_unit::elliptical_triples<false, detail_mv_unit::gaussian_radial>(law.dim()) {}
};

template <>
struct mv_unit_triples_rule<mvgaussian2_distrib<detail_mv_unit::log_chol>>
    : detail_mv_unit::elliptical_triples<true, detail_mv_unit::gaussian_radial> {
  static constexpr bool available = true;
  LAPLACE_HD explicit mv_unit_triples_rule(const mvgaussian2_distrib<detail_mv_unit::log_chol>& law)
      : detail_mv_unit::elliptical_triples<true, detail_mv_unit::gaussian_radial>(law.dim()) {}
};

template <>
struct mv_unit_triples_rule<mvstudent_t1_distrib<detail_mv_unit::log_chol>>
    : detail_mv_unit::elliptical_triples<false, detail_mv_unit::student_radial> {
  static constexpr bool available = true;
  LAPLACE_HD explicit mv_unit_triples_rule(const mvstudent_t1_distrib<detail_mv_unit::log_chol>& law)
      : detail_mv_unit::elliptical_triples<false, detail_mv_unit::student_radial>(law.dim()) {}
};

template <>
struct mv_unit_triples_rule<mvstudent_t2_distrib<detail_mv_unit::log_chol>>
    : detail_mv_unit::elliptical_triples<true, detail_mv_unit::student_radial> {
  static constexpr bool available = true;
  LAPLACE_HD explicit mv_unit_triples_rule(const mvstudent_t2_distrib<detail_mv_unit::log_chol>& law)
      : detail_mv_unit::elliptical_triples<true, detail_mv_unit::student_radial>(law.dim()) {}
};

template <>
struct mv_unit_triples_rule<mvpowerexp1_distrib<detail_mv_unit::log_chol>>
    : detail_mv_unit::elliptical_triples<false, detail_mv_unit::power_exponential_radial> {
  static constexpr bool available = true;
  LAPLACE_HD explicit mv_unit_triples_rule(const mvpowerexp1_distrib<detail_mv_unit::log_chol>& law)
      : detail_mv_unit::elliptical_triples<false, detail_mv_unit::power_exponential_radial>(law.dim()) {}
};

template <>
struct mv_unit_triples_rule<mvpowerexp2_distrib<detail_mv_unit::log_chol>>
    : detail_mv_unit::elliptical_triples<true, detail_mv_unit::power_exponential_radial> {
  static constexpr bool available = true;
  LAPLACE_HD explicit mv_unit_triples_rule(const mvpowerexp2_distrib<detail_mv_unit::log_chol>& law)
      : detail_mv_unit::elliptical_triples<true, detail_mv_unit::power_exponential_radial>(law.dim()) {}
};

}  // namespace laplace::distrib
