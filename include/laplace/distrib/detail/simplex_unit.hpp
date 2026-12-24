// Unit-level derivatives (value, gradient, Hessian, and contracted third and
// fourth order derivatives) of the multinomial and Dirichlet distributions on
// the simplex, parameterized by additive log-ratio coordinates eta (last
// category as reference) and, for the Dirichlet, precision phi > 0.
//
// With mu = softmax(eta, 0) of length c, a direction u of length P (P = c - 1
// for the multinomial, P = c for the Dirichlet) is represented by its centered
// category coordinates
//   ut_j = sum_k mu_k (u_j - u_k),  j = 0..c-1,  u_{c-1} = 0,
// and its precision component dphi_u (0 for the multinomial).
//
// Categorical cumulants along centered directions:
//   k(u, v) = E[ut vt],
//   k(u, v, w) = E[ut vt wt],
//   k(u, v, w, z) = E[ut vt wt zt] - k(u,v)k(w,z) - k(u,w)k(v,z) - k(u,z)k(v,w),
// where E[f] = sum_j mu_j f_j.
//
// Multinomial (N = law.trials(y): law.size, or the sum of the unit's counts):
//   D^1 l[u] = sum_j y_j ut_j,  D^K l[T] = -N k(T)  (K = 2, 3, 4).
//
// Dirichlet (al_j = phi mu_j, lr_j = log(y_j / mu_j), r_m = psi_m - monomial):
//   D^K l[T] = r_{K-1}(phi) prod_{i in T} dphi_i
//            + phi B(T) + sum_{i in T} dphi_i B(T \ {i})
//            - sum_j sum_{pi in Pi(T)} r_{|pi|-1}(al_j) prod_{S in pi} a_S(j).
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/detail/simplex_common.hpp>
#include <laplace/distrib/dirichlet.hpp>
#include <laplace/distrib/multinomial.hpp>
#include <laplace/distrib/multivariate_core.hpp>
#include <laplace/math/special.hpp>

namespace laplace::distrib::detail_mv_unit {

// Centered direction ut_j = sum_k mu_k (u_j - u_k) for j = 0..c-1, where u_raw
// holds the c - 1 eta components and the reference category has u_{c-1} = 0.
// Formed as a sum of differences rather than u_j - E[u] so cancellation is
// avoided when one category carries nearly all the mass.
LAPLACE_HD void center_simplex_dir(int c, const double* mu, const double* u_raw, double* t) {
  const int m = c - 1;
  for (int j = 0; j < c; ++j) {
    const double uj = j < m ? u_raw[j] : 0.0;
    double s = 0.0;
    for (int k = 0; k < c; ++k) {
      const double uk = k < m ? u_raw[k] : 0.0;
      s += mu[k] * (uj - uk);
    }
    t[j] = s;
  }
}

template <class Law>
struct simplex_unit {
  static constexpr bool has_precision = (Law::kind == distrib_kind::continuous);

  Law law{};

  // Prepared direction: centered category coordinates t[0..c) and precision
  // component dphi (always 0 for the multinomial).
  struct direction {
    const double* t;
    double dphi;
  };

  // Per-unit prepared state referencing caller-owned inputs and workspace.
  struct unit_type {
    const double* y = nullptr;
    const double* par = nullptr;
    const double* xi = nullptr;
    int A = 0;
    int order = 0;
    double phi = 0.0;
    double B0 = 0.0;
    double trials = 0.0;  // N of the unit, multinomial only
    typename Law::state_type st{};

    double* mu = nullptr;
    double* lr = nullptr;
    double* r_phi = nullptr;
    double* r_al = nullptr;
    double* e_t = nullptr;
    double* xi_t = nullptr;
    double* v_t = nullptr;
    double* d1_ws = nullptr;
    double* pt = nullptr;
  };

  LAPLACE_HD simplex_unit() = default;
  LAPLACE_HD explicit simplex_unit(const Law& l) : law(l) {}

  LAPLACE_HD int param_size() const { return has_precision ? law.dim() : law.dim() - 1; }

  LAPLACE_HD int scratch_size(int order, int A) const { return carve(order, A, nullptr, nullptr); }

  LAPLACE_HD unit_type prepare(const double* y, const double* par, int order, int A, double* w) const {
    const int c = law.dim();
    const int m = c - 1;
    const int ord = order < 0 ? 0 : (order > 4 ? 4 : order);

    unit_type u{};
    u.y = y;
    u.par = par;
    u.xi = nullptr;
    u.A = A;
    u.order = ord;
    u.st = law.theta_state(par + m, nullptr);
    if constexpr (!has_precision) {
      u.trials = law.trials(y);
    }
    if (ord == 0) return u;

    carve(ord, A, w, &u);

    // the multinomial gradient is the law's own, which needs none of the tables below
    if (!has_precision && ord == 1) return u;

    double* pt = has_precision ? u.pt : (u.d1_ws + c);
    detail_simplex::fill_point(par, c, pt);
    for (int j = 0; j < c; ++j) u.mu[j] = pt[2 * j] + pt[2 * j + 1];

    if constexpr (has_precision) {
      u.phi = par[m];
      for (int k = 0; k < ord; ++k) u.r_phi[k] = math::polygamma_monomial_remainder(k, u.phi);
      double b0 = 0.0;
      for (int j = 0; j < c; ++j) {
        const double al_j = u.phi * u.mu[j];
        u.lr[j] = detail_simplex::log_ratio(pt, j, y[j]);
        b0 += u.mu[j] * u.lr[j];
        double* rj = u.r_al + j * ord;
        for (int k = 0; k < ord; ++k) rj[k] = math::polygamma_monomial_remainder(k, al_j);
      }
      u.B0 = b0;
    }

    // Basis directions e_p: for p < c - 1, u_j = delta_{jp}, so
    // ut_p = sum_{k != p} mu_k and ut_j = -mu_p for j != p.
    for (int p = 0; p < m; ++p) {
      double* ep = u.e_t + p * c;
      double om = 0.0;
      for (int k = 0; k < c; ++k) {
        if (k != p) om += u.mu[k];
      }
      const double neg_mp = -u.mu[p];
      for (int j = 0; j < c; ++j) ep[j] = (j == p) ? om : neg_mp;
    }
    if constexpr (has_precision) {
      double* e_phi = u.e_t + m * c;
      for (int j = 0; j < c; ++j) e_phi[j] = 0.0;
    }

    return u;
  }

  LAPLACE_HD double value(const unit_type& u) const {
    if constexpr (has_precision) {
      return law.logpdf(u.st, u.y, u.par);
    } else {
      return law.logpmf(u.st, u.y, u.par);
    }
  }

  LAPLACE_HD void d1(const unit_type& u, double* g) const {
    if constexpr (has_precision) {
      const int P = param_size();
      for (int p = 0; p < P; ++p) g[p] = D1(u, basis_dir(u, p));
    } else {
      law.template logpmf_dk<0, 1>(u.st, u.y, u.par, nullptr, g, u.d1_ws);
    }
  }

  LAPLACE_HD void d2(const unit_type& u, double* H) const {
    const int P = param_size();
    for (int p = 0; p < P; ++p) {
      const direction ep = basis_dir(u, p);
      for (int q = p; q < P; ++q) {
        const double val = D2(u, ep, basis_dir(u, q));
        H[p * P + q] = H[q * P + p] = val;
      }
    }
  }

  LAPLACE_HD void set_directions(unit_type& u, const double* xi) const {
    u.xi = xi;
    if (u.A <= 0 || u.order < 3) return;
    const int c = law.dim();
    const int P = param_size();
    for (int a = 0; a < u.A; ++a) {
      center_simplex_dir(c, u.mu, xi + a * P, u.xi_t + a * c);
    }
  }

  // c3[t] = sum_p D^3 l[e_p, M e_p, e_t];
  // C[a*P*P + p*P + q] = D^3 l[e_p, e_q, xi_a] (p <= q computed, then mirrored).
  LAPLACE_HD void d3_contracted(const unit_type& u, const double* M, double* c3, double* C) const {
    const int c = law.dim();
    const int P = param_size();
    for (int t = 0; t < P; ++t) c3[t] = 0.0;

    for (int p = 0; p < P; ++p) {
      const direction ep = basis_dir(u, p);
      const double* v_raw = M + p * P;
      center_simplex_dir(c, u.mu, v_raw, u.v_t);
      const direction v{u.v_t, has_precision ? v_raw[c - 1] : 0.0};
      for (int t = 0; t < P; ++t) {
        c3[t] += D3(u, ep, v, basis_dir(u, t));
      }
    }

    for (int a = 0; a < u.A; ++a) {
      double* Ca = C + a * P * P;
      const direction xa = xi_dir(u, a);
      for (int p = 0; p < P; ++p) {
        const direction ep = basis_dir(u, p);
        for (int q = p; q < P; ++q) {
          const double val = D3(u, ep, basis_dir(u, q), xa);
          Ca[p * P + q] = Ca[q * P + p] = val;
        }
      }
    }
  }

  // n[ab] = sum_p D^4 l[e_p, M e_p, xi_a, xi_b] for a <= b.
  LAPLACE_HD void d4_contracted(const unit_type& u, const double* M, double* n) const {
    const int nAB = u.A * (u.A + 1) / 2;
    for (int ab = 0; ab < nAB; ++ab) n[ab] = 0.0;
    if (u.A <= 0) return;

    const int c = law.dim();
    const int P = param_size();
    for (int p = 0; p < P; ++p) {
      const direction ep = basis_dir(u, p);
      const double* v_raw = M + p * P;
      center_simplex_dir(c, u.mu, v_raw, u.v_t);
      const direction v{u.v_t, has_precision ? v_raw[c - 1] : 0.0};
      int ab = 0;
      for (int a = 0; a < u.A; ++a) {
        const direction xa = xi_dir(u, a);
        for (int b = a; b < u.A; ++b, ++ab) {
          n[ab] += D4(u, ep, v, xa, xi_dir(u, b));
        }
      }
    }
  }

 private:
  LAPLACE_HD static double* carve_slice(double* w, int& off, int n) {
    double* ptr = w ? w + off : nullptr;
    off += n;
    return ptr;
  }

  // Single workspace layout function shared by scratch_size and prepare.
  LAPLACE_HD int carve(int order, int A, double* w, unit_type* u) const {
    const int c = law.dim();
    const int P = param_size();
    const int ord = order < 0 ? 0 : (order > 4 ? 4 : order);
    int off = 0;

    double* mu = nullptr;
    double* lr = nullptr;
    double* r_phi = nullptr;
    double* r_al = nullptr;
    double* e_t = nullptr;
    double* xi_t = nullptr;
    double* v_t = nullptr;
    double* d1_ws = nullptr;
    double* pt = nullptr;

    if (ord >= 1) {
      mu = carve_slice(w, off, c);
      e_t = carve_slice(w, off, P * c);
      if constexpr (has_precision) {
        lr = carve_slice(w, off, c);
        r_phi = carve_slice(w, off, ord);
        r_al = carve_slice(w, off, c * ord);
        pt = carve_slice(w, off, detail_simplex::point_size(c));
      } else {
        d1_ws = carve_slice(w, off, 5 * c);
      }
    }
    if (ord >= 3) {
      if (A > 0) xi_t = carve_slice(w, off, A * c);
      v_t = carve_slice(w, off, c);
    }

    if (u) {
      u->mu = mu;
      u->lr = lr;
      u->r_phi = r_phi;
      u->r_al = r_al;
      u->e_t = e_t;
      u->xi_t = xi_t;
      u->v_t = v_t;
      u->d1_ws = d1_ws;
      u->pt = pt;
    }
    return off > 0 ? off : 1;
  }

  LAPLACE_HD direction basis_dir(const unit_type& u, int p) const {
    const int c = law.dim();
    return direction{u.e_t + p * c, (has_precision && p == c - 1) ? 1.0 : 0.0};
  }

  LAPLACE_HD direction xi_dir(const unit_type& u, int a) const {
    const int c = law.dim();
    const int P = param_size();
    return direction{u.xi_t + a * c, has_precision ? u.xi[a * P + (c - 1)] : 0.0};
  }

  // First directional derivative D^1 l[a].
  // Multinomial: sum_j y_j at_j.
  // Dirichlet: r_0(phi) dphi_a + phi B(a) + dphi_a B(empty) - sum_j r_0(al_j) a_a(j).
  LAPLACE_HD double D1(const unit_type& u, direction a) const {
    const int c = law.dim();
    if constexpr (!has_precision) {
      double s = 0.0;
      for (int j = 0; j < c; ++j) s += u.y[j] * a.t[j];
      return s;
    } else {
      double B_a = 0.0;
      double part = 0.0;
      for (int j = 0; j < c; ++j) {
        const double muj = u.mu[j];
        const double at = a.t[j];
        B_a += muj * at * u.lr[j];
        const double a_a = muj * (u.phi * at + a.dphi);
        part += u.r_al[j * u.order] * a_a;
      }
      return u.r_phi[0] * a.dphi + u.phi * B_a + a.dphi * u.B0 - part;
    }
  }

  // Second directional derivative D^2 l[a, b].
  // Multinomial: -N k(a, b).
  // Dirichlet (2 partitions: {ab}, {a}|{b}):
  //   r_1(phi) dphi_a dphi_b + phi B(a,b) + dphi_a B(b) + dphi_b B(a)
  //   - sum_j [r_0(al_j) a_ab + r_1(al_j) a_a a_b].
  LAPLACE_HD double D2(const unit_type& u, direction a, direction b) const {
    const int c = law.dim();
    double k_ab = 0.0;
    for (int j = 0; j < c; ++j) k_ab += u.mu[j] * a.t[j] * b.t[j];

    if constexpr (!has_precision) {
      return -u.trials * k_ab;
    } else {
      double s_ab = 0.0;
      double B_a = 0.0;
      double B_b = 0.0;
      double part = 0.0;
      for (int j = 0; j < c; ++j) {
        const double muj = u.mu[j];
        const double lrj = u.lr[j];
        const double at = a.t[j];
        const double bt = b.t[j];
        const double b_ab = at * bt - k_ab;
        s_ab += muj * b_ab * lrj;
        B_a += muj * at * lrj;
        B_b += muj * bt * lrj;

        const double a_a = muj * (u.phi * at + a.dphi);
        const double a_b = muj * (u.phi * bt + b.dphi);
        const double a_ab = muj * (u.phi * b_ab + a.dphi * bt + b.dphi * at);
        const double* r = u.r_al + j * u.order;
        part += r[0] * a_ab + r[1] * a_a * a_b;
      }
      const double B_ab = s_ab - k_ab;
      return u.r_phi[1] * a.dphi * b.dphi + u.phi * B_ab + a.dphi * B_b + b.dphi * B_a - part;
    }
  }

  // Third directional derivative D^3 l[a, b, d].
  // Multinomial: -N k(a, b, d).
  // Dirichlet (5 partitions: 1 + 3 + 1):
  //   r_2(phi) dphi_a dphi_b dphi_d
  //   + phi B(a,b,d) + dphi_a B(b,d) + dphi_b B(a,d) + dphi_d B(a,b)
  //   - sum_j [r_0(al_j) a_abd + r_1(al_j) (a_a a_bd + a_b a_ad + a_d a_ab)
  //            + r_2(al_j) a_a a_b a_d].
  LAPLACE_HD double D3(const unit_type& u, direction a, direction b, direction d) const {
    const int c = law.dim();
    if constexpr (!has_precision) {
      double k_abd = 0.0;
      for (int j = 0; j < c; ++j) k_abd += u.mu[j] * a.t[j] * b.t[j] * d.t[j];
      return -u.trials * k_abd;
    } else {
      double k_ab = 0.0, k_ad = 0.0, k_bd = 0.0, k_abd = 0.0;
      for (int j = 0; j < c; ++j) {
        const double muj = u.mu[j];
        const double at = a.t[j], bt = b.t[j], dt = d.t[j];
        const double m_at = muj * at;
        k_ab += m_at * bt;
        k_ad += m_at * dt;
        k_bd += muj * bt * dt;
        k_abd += m_at * bt * dt;
      }

      const double phi = u.phi;
      const double adp = a.dphi, bdp = b.dphi, ddp = d.dphi;
      double s_abd = 0.0, s_bd = 0.0, s_ad = 0.0, s_ab = 0.0;
      double part = 0.0;
      for (int j = 0; j < c; ++j) {
        const double muj = u.mu[j];
        const double lrj = u.lr[j];
        const double at = a.t[j], bt = b.t[j], dt = d.t[j];

        const double b_ab = at * bt - k_ab;
        const double b_ad = at * dt - k_ad;
        const double b_bd = bt * dt - k_bd;
        const double b_abd = at * bt * dt - at * k_bd - bt * k_ad - dt * k_ab - k_abd;

        const double mlr = muj * lrj;
        s_abd += mlr * b_abd;
        s_bd += mlr * b_bd;
        s_ad += mlr * b_ad;
        s_ab += mlr * b_ab;

        const double a_a = muj * (phi * at + adp);
        const double a_b = muj * (phi * bt + bdp);
        const double a_d = muj * (phi * dt + ddp);
        const double a_ab = muj * (phi * b_ab + adp * bt + bdp * at);
        const double a_ad = muj * (phi * b_ad + adp * dt + ddp * at);
        const double a_bd = muj * (phi * b_bd + bdp * dt + ddp * bt);
        const double a_abd = muj * (phi * b_abd + adp * b_bd + bdp * b_ad + ddp * b_ab);

        const double* r = u.r_al + j * u.order;
        part += r[0] * a_abd + r[1] * (a_a * a_bd + a_b * a_ad + a_d * a_ab) + r[2] * a_a * a_b * a_d;
      }

      const double B_abd = s_abd - 2.0 * k_abd;
      const double B_bd = s_bd - k_bd;
      const double B_ad = s_ad - k_ad;
      const double B_ab = s_ab - k_ab;
      return u.r_phi[2] * adp * bdp * ddp + phi * B_abd + adp * B_bd + bdp * B_ad + ddp * B_ab - part;
    }
  }

  // Fourth directional derivative D^4 l[a, b, d, e].
  // Multinomial: -N k(a, b, d, e).
  // Dirichlet (15 partitions: 1 + 7 + 6 + 1):
  //   r_3(phi) dphi_a dphi_b dphi_d dphi_e
  //   + phi B(a,b,d,e) + dphi_a B(b,d,e) + dphi_b B(a,d,e) + dphi_d B(a,b,e) + dphi_e B(a,b,d)
  //   - sum_j [r_0(al_j) p1 + r_1(al_j) p2 + r_2(al_j) p3 + r_3(al_j) p4].
  LAPLACE_HD double D4(const unit_type& u, direction a, direction b, direction d, direction e) const {
    const int c = law.dim();
    double k_ab = 0.0, k_ad = 0.0, k_ae = 0.0, k_bd = 0.0, k_be = 0.0, k_de = 0.0;
    double k_abd = 0.0, k_abe = 0.0, k_ade = 0.0, k_bde = 0.0;
    double e_abde = 0.0;

    for (int j = 0; j < c; ++j) {
      const double muj = u.mu[j];
      const double at = a.t[j], bt = b.t[j], dt = d.t[j], et = e.t[j];
      const double m_at = muj * at;
      const double m_bt = muj * bt;
      k_ab += m_at * bt;
      k_ad += m_at * dt;
      k_ae += m_at * et;
      k_bd += m_bt * dt;
      k_be += m_bt * et;
      k_de += muj * dt * et;
      if constexpr (has_precision) {
        const double m_ab = m_at * bt;
        k_abd += m_ab * dt;
        k_abe += m_ab * et;
        k_ade += m_at * dt * et;
        k_bde += m_bt * dt * et;
      }
      e_abde += m_at * bt * dt * et;
    }

    const double pair_sum = k_ab * k_de + k_ad * k_be + k_ae * k_bd;
    const double k_abde = e_abde - pair_sum;

    if constexpr (!has_precision) {
      return -u.trials * k_abde;
    } else {
      const double phi = u.phi;
      const double adp = a.dphi, bdp = b.dphi, ddp = d.dphi, edp = e.dphi;
      double s_abde = 0.0, s_bde = 0.0, s_ade = 0.0, s_abe = 0.0, s_abd = 0.0;
      double part = 0.0;

      for (int j = 0; j < c; ++j) {
        const double muj = u.mu[j];
        const double lrj = u.lr[j];
        const double at = a.t[j], bt = b.t[j], dt = d.t[j], et = e.t[j];

        const double b_ab = at * bt - k_ab;
        const double b_ad = at * dt - k_ad;
        const double b_ae = at * et - k_ae;
        const double b_bd = bt * dt - k_bd;
        const double b_be = bt * et - k_be;
        const double b_de = dt * et - k_de;

        const double b_abd = at * bt * dt - at * k_bd - bt * k_ad - dt * k_ab - k_abd;
        const double b_abe = at * bt * et - at * k_be - bt * k_ae - et * k_ab - k_abe;
        const double b_ade = at * dt * et - at * k_de - dt * k_ae - et * k_ad - k_ade;
        const double b_bde = bt * dt * et - bt * k_de - dt * k_be - et * k_bd - k_bde;

        const double b_abde = at * bt * dt * et
                              - at * bt * k_de - at * dt * k_be - at * et * k_bd
                              - bt * dt * k_ae - bt * et * k_ad - dt * et * k_ab
                              + pair_sum
                              - at * k_bde - bt * k_ade - dt * k_abe - et * k_abd
                              - k_abde;

        const double mlr = muj * lrj;
        s_abde += mlr * b_abde;
        s_bde += mlr * b_bde;
        s_ade += mlr * b_ade;
        s_abe += mlr * b_abe;
        s_abd += mlr * b_abd;

        const double a_a = muj * (phi * at + adp);
        const double a_b = muj * (phi * bt + bdp);
        const double a_d = muj * (phi * dt + ddp);
        const double a_e = muj * (phi * et + edp);

        const double a_ab = muj * (phi * b_ab + adp * bt + bdp * at);
        const double a_ad = muj * (phi * b_ad + adp * dt + ddp * at);
        const double a_ae = muj * (phi * b_ae + adp * et + edp * at);
        const double a_bd = muj * (phi * b_bd + bdp * dt + ddp * bt);
        const double a_be = muj * (phi * b_be + bdp * et + edp * bt);
        const double a_de = muj * (phi * b_de + ddp * et + edp * dt);

        const double a_abd = muj * (phi * b_abd + adp * b_bd + bdp * b_ad + ddp * b_ab);
        const double a_abe = muj * (phi * b_abe + adp * b_be + bdp * b_ae + edp * b_ab);
        const double a_ade = muj * (phi * b_ade + adp * b_de + ddp * b_ae + edp * b_ad);
        const double a_bde = muj * (phi * b_bde + bdp * b_de + ddp * b_be + edp * b_bd);

        const double a_abde = muj * (phi * b_abde + adp * b_bde + bdp * b_ade + ddp * b_abe + edp * b_abd);

        const double p1 = a_abde;
        const double p2 = a_a * a_bde + a_b * a_ade + a_d * a_abe + a_e * a_abd
                          + a_ab * a_de + a_ad * a_be + a_ae * a_bd;
        const double p3 = a_ab * a_d * a_e + a_ad * a_b * a_e + a_ae * a_b * a_d
                          + a_bd * a_a * a_e + a_be * a_a * a_d + a_de * a_a * a_b;
        const double p4 = a_a * a_b * a_d * a_e;

        const double* r = u.r_al + j * u.order;
        part += r[0] * p1 + r[1] * p2 + r[2] * p3 + r[3] * p4;
      }

      const double B_abde = s_abde - 3.0 * k_abde;
      const double B_bde = s_bde - 2.0 * k_bde;
      const double B_ade = s_ade - 2.0 * k_ade;
      const double B_abe = s_abe - 2.0 * k_abe;
      const double B_abd = s_abd - 2.0 * k_abd;
      return u.r_phi[3] * adp * bdp * ddp * edp + phi * B_abde
             + adp * B_bde + bdp * B_ade + ddp * B_abe + edp * B_abd - part;
    }
  }
};

}  // namespace laplace::distrib::detail_mv_unit

namespace laplace::distrib {

template <>
struct mv_unit_kernel<multinomial_distrib> : detail_mv_unit::simplex_unit<multinomial_distrib> {
  LAPLACE_HD explicit mv_unit_kernel(const multinomial_distrib& law)
      : detail_mv_unit::simplex_unit<multinomial_distrib>(law) {}
};

template <>
struct mv_unit_kernel<dirichlet_distrib> : detail_mv_unit::simplex_unit<dirichlet_distrib> {
  LAPLACE_HD explicit mv_unit_kernel(const dirichlet_distrib& law)
      : detail_mv_unit::simplex_unit<dirichlet_distrib>(law) {}
};

}  // namespace laplace::distrib
