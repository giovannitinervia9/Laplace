// Triple-direction fourth and fifth derivative rule for the multinomial and
// Dirichlet distributions on the simplex, with scalar parameter links
// theta_j = g_j(eta_j).
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/detail/simplex_unit.hpp>
#include <laplace/math/special.hpp>

namespace laplace::distrib::detail_mv_unit {

template <class Law>
struct simplex_triples {
  static constexpr bool has_precision = (Law::kind == distrib_kind::continuous);

  Law law{};

  struct unit_type {
    const double* y = nullptr;
    const double* par = nullptr;
    const double* g = nullptr;
    int order = 0;
    bool linear = true;
    double phi = 0.0;
    double B0 = 0.0;
    double trials = 0.0;  // N of the unit, multinomial only

    double* mu = nullptr;
    double* lr = nullptr;
    double* rp = nullptr;
    double* ra = nullptr;
  };

  LAPLACE_HD simplex_triples() = default;
  LAPLACE_HD explicit simplex_triples(const Law& l) : law(l) {}

  LAPLACE_HD int param_size() const { return has_precision ? law.dim() : law.dim() - 1; }

  LAPLACE_HD int unit_size(int order) const {
    const int c = law.dim();
    int off = c + detail_simplex::point_size(c);
    if constexpr (has_precision) {
      off += c + order + c * order;
    }
    return off;
  }

  LAPLACE_HD int dir_size() const { return law.dim(); }

  LAPLACE_HD int vec_size() const { return 3 * law.dim() + 3; }

  LAPLACE_HD unit_type prepare(const double* y, const double* par, const double* g, int order, double* w) const {
    const int c = law.dim();
    const int m = c - 1;
    const int P = param_size();

    unit_type u{};
    u.y = y;
    u.par = par;
    u.g = g;
    u.order = order;
    u.linear = true;
    if constexpr (!has_precision) {
      u.trials = law.trials(y);
    }

    double* p = w;
    u.mu = p;
    p += c;
    double* pt = p;
    p += detail_simplex::point_size(c);
    if constexpr (has_precision) {
      u.lr = p;
      p += c;
      u.rp = p;
      p += order;
      u.ra = p;
    }

    if (g != nullptr) {
      for (int j = 0; j < m; ++j) {
        for (int k = 1; k < 5; ++k) {
          if (g[k * P + j] != 0.0) u.linear = false;
        }
      }
    }

    detail_simplex::fill_point(par, c, pt);
    for (int j = 0; j < c; ++j) u.mu[j] = pt[2 * j] + pt[2 * j + 1];

    if constexpr (has_precision) {
      u.phi = par[m];
      for (int k = 0; k < order; ++k) u.rp[k] = math::polygamma_monomial_remainder(k, u.phi);
      double b0 = 0.0;
      for (int j = 0; j < c; ++j) {
        u.lr[j] = detail_simplex::log_ratio(pt, j, y[j]);
        b0 += u.mu[j] * u.lr[j];
        const double al_j = u.phi * u.mu[j];
        double* rj = u.ra + j * order;
        for (int k = 0; k < order; ++k) rj[k] = math::polygamma_monomial_remainder(k, al_j);
      }
      u.B0 = b0;
    }

    return u;
  }

  LAPLACE_HD void single(const unit_type& u, const double* x, double* dir, double* vec) const {
    const int c = law.dim();
    const int m = c - 1;

    for (int j = 0; j < m; ++j) dir[j] = (u.g ? u.g[j] : 1.0) * x[j];
    dir[m] = 0.0;

    double* lambda = vec;
    double* rho = vec + c;
    center_simplex_dir(c, u.mu, dir, lambda);
    double K = 0.0;
    for (int j = 0; j < c; ++j) {
      rho[j] = lambda[j];
      K += u.mu[j] * dir[j];
    }
    vec[3 * c + 1] = K;

    if constexpr (has_precision) {
      const double phi_1 = (u.g ? u.g[m] : 1.0) * x[m];
      vec[3 * c] = phi_1;
      double* alpha = vec + 2 * c;
      double B = 0.0;
      for (int j = 0; j < c; ++j) {
        const double muj = u.mu[j];
        B += muj * rho[j] * u.lr[j];
        alpha[j] = muj * (u.phi * rho[j] + phi_1);
      }
      vec[3 * c + 2] = B;
    } else {
      vec[3 * c] = 0.0;
      vec[3 * c + 2] = 0.0;
    }
  }

  LAPLACE_HD void subset(const unit_type& u, int S, const double* const* x, const double* const* dir,
                         const double* const* v, double* vec) const {
    (void)dir;
    const int c = law.dim();
    const int m = c - 1;
    const int P = param_size();
    const int n = popcount5(S);
    const int lb = S & -S;
    const int rem = S ^ lb;

    double* lambda = vec;
    double* rho = vec + c;

    // rest(j) = sum_{Q proper subset of S, lb in Q} lambda_Q(j) * rho_{S - Q}(j),
    // accumulated directly into rho[j].
    for (int j = 0; j < c; ++j) rho[j] = 0.0;
    for (int sub = (rem - 1) & rem;; sub = (sub - 1) & rem) {
      const int Q = sub | lb;
      const int comp = S ^ Q;
      const double* lam_Q = v[Q];
      const double* rho_C = v[comp] + c;
      for (int j = 0; j < c; ++j) rho[j] += lam_Q[j] * rho_C[j];
      if (sub == 0) break;
    }

    // Store eta_S(j) temporarily in lambda[j] (zero when linear or for reference category).
    if (!u.linear) {
      for (int j = 0; j < m; ++j) lambda[j] = theta_S(u.g, P, S, n, x, j);
      lambda[m] = 0.0;
    } else {
      for (int j = 0; j < c; ++j) lambda[j] = 0.0;
    }

    double K_S = 0.0;
    for (int j = 0; j < c; ++j) K_S += u.mu[j] * (lambda[j] + rho[j]);
    vec[3 * c + 1] = K_S;

    for (int j = 0; j < c; ++j) {
      lambda[j] -= K_S;
      rho[j] += lambda[j];
    }

    if constexpr (has_precision) {
      const double phi_S = theta_S(u.g, P, S, n, x, m);
      vec[3 * c] = phi_S;

      double* alpha = vec + 2 * c;
      double B_S = 0.0;
      for (int j = 0; j < c; ++j) {
        double inner = lambda[j];  // Q = empty: rho_empty = 1, lambda_{S} = lambda[j]
        for (int Q = (S - 1) & S; Q > 0; Q = (Q - 1) & S) {
          inner += v[Q][c + j] * v[S ^ Q][j];
        }
        const double muj = u.mu[j];
        B_S += muj * (rho[j] * u.lr[j] - inner);

        // alpha_S(j) = mu_j * sum_{Q subset of S} phi_Q * rho_{S - Q}(j).
        double a_sum = u.phi * rho[j] + phi_S;  // Q = empty and Q = S
        for (int Q = (S - 1) & S; Q > 0; Q = (Q - 1) & S) {
          a_sum += v[Q][3 * c] * v[S ^ Q][c + j];
        }
        alpha[j] = muj * a_sum;
      }
      vec[3 * c + 2] = B_S;
    } else {
      vec[3 * c] = 0.0;
      vec[3 * c + 2] = 0.0;
    }
  }

  LAPLACE_HD double derivative(const unit_type& u, int S, const double* const* x, const double* const* dir,
                               const double* const* v, double* tmp) const {
    const int c = law.dim();
    const int m = c - 1;
    const int P = param_size();
    const int n = (S == 15) ? 4 : 5;

    subset(u, S, x, dir, v, tmp);

    if constexpr (!has_precision) {
      double val = -u.trials * tmp[3 * c + 1];
      if (!u.linear) {
        for (int j = 0; j < m; ++j) val += u.y[j] * theta_S(u.g, P, S, n, x, j);
      }
      return val;
    } else {
      const int b4[4] = {1, 2, 4, 8};

      // Sum over set partitions of S of rp[|pi|-1] * prod phi_block.
      double ptab[32];
      ptab[0] = 0.0;
      for (int Q = 1; Q < S; ++Q) ptab[Q] = v[Q][3 * c];
      ptab[S] = tmp[3 * c];
      const rem_adaptor rp_adapt{u.rp};
      double val = (S == 15) ? faa_part(rp_adapt, 4, b4, ptab, 0) : partition_sum5(rp_adapt, ptab, 0);

      // Subtract sum_j sum_{pi} ra[j][|pi|-1] * prod alpha_block(j).
      for (int j = 0; j < c; ++j) {
        double atab[32];
        atab[0] = 0.0;
        for (int Q = 1; Q < S; ++Q) atab[Q] = v[Q][2 * c + j];
        atab[S] = tmp[2 * c + j];
        const rem_adaptor ra_adapt{u.ra + j * u.order};
        val -= (S == 15) ? faa_part(ra_adapt, 4, b4, atab, 0) : partition_sum5(ra_adapt, atab, 0);
      }

      // Add sum_{Q subset of S} phi_Q * B_{S - Q} (phi_empty = phi, B_empty = B0).
      for (int Q = 0; Q <= S; ++Q) {
        const double phi_Q = (Q == 0) ? u.phi : (Q == S ? tmp[3 * c] : v[Q][3 * c]);
        const double B_C = (Q == S) ? u.B0 : (Q == 0 ? tmp[3 * c + 2] : v[S ^ Q][3 * c + 2]);
        val += phi_Q * B_C;
      }
      return val;
    }
  }

 private:
  struct rem_adaptor {
    const double* r;
    LAPLACE_HD double h(int blocks, int) const { return r[blocks - 1]; }
  };
};

}  // namespace laplace::distrib::detail_mv_unit

namespace laplace::distrib {

template <>
struct mv_unit_triples_rule<multinomial_distrib> : detail_mv_unit::simplex_triples<multinomial_distrib> {
  static constexpr bool available = true;
  LAPLACE_HD explicit mv_unit_triples_rule(const multinomial_distrib& law)
      : detail_mv_unit::simplex_triples<multinomial_distrib>(law) {}
};

template <>
struct mv_unit_triples_rule<dirichlet_distrib> : detail_mv_unit::simplex_triples<dirichlet_distrib> {
  static constexpr bool available = true;
  LAPLACE_HD explicit mv_unit_triples_rule(const dirichlet_distrib& law)
      : detail_mv_unit::simplex_triples<dirichlet_distrib>(law) {}
};

}  // namespace laplace::distrib
