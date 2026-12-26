// Unit-level derivatives (mv_unit_kernel) and triple-direction fourth and fifth
// derivatives (mv_unit_triples_rule) for ordinal_distrib.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/multivariate_unit.hpp>
#include <laplace/distrib/multivariate_unit_triples.hpp>
#include <laplace/distrib/ordinal.hpp>

namespace laplace::distrib::detail_mv_unit {

struct ordinal_unit {
  ordinal_distrib law{};

  struct unit_type {
    const double* y = nullptr;
    const double* par = nullptr;
    const double* xi = nullptr;
    int A = 0;
    int order = 0;
    bool inside = true;
    double* core_w = nullptr;
    double* e0 = nullptr;
    double* e1 = nullptr;
    double* e2 = nullptr;
  };

  LAPLACE_HD ordinal_unit() = default;
  LAPLACE_HD explicit ordinal_unit(const ordinal_distrib& l) : law(l) {}

  LAPLACE_HD int param_size() const { return law.categories - 1; }

  LAPLACE_HD int scratch_size(int order, int) const {
    const int ord = order < 0 ? 0 : (order > 4 ? 4 : order);
    if (ord == 0) return 1;
    int off = law.core().prepared_size();
    if (law.comparison == ordinal_comparison::adjacent) off += 3 * param_size();
    return off > 0 ? off : 1;
  }

  LAPLACE_HD unit_type prepare(const double* y, const double* par, int order, int A, double* w) const {
    const int ord = order < 0 ? 0 : (order > 4 ? 4 : order);
    unit_type u{};
    u.y = y;
    u.par = par;
    u.xi = nullptr;
    u.A = A;
    u.order = ord;
    u.inside = true;
    if (ord == 0) return u;

    const auto core = law.core();
    u.core_w = w;
    if (law.comparison == ordinal_comparison::adjacent) {
      const int P = param_size();
      u.e0 = w + core.prepared_size();
      u.e1 = u.e0 + P;
      u.e2 = u.e1 + P;
      for (int p = 0; p < P; ++p) u.e0[p] = u.e1[p] = u.e2[p] = 0.0;
    }
    u.inside = core.prepare(y, par, ord, u.core_w);
    return u;
  }

  LAPLACE_HD double value(const unit_type& u) const {
    if (u.order >= 1 && !u.inside) return -distrib_infinity;
    return law.logpmf(ordinal_state{}, u.y, u.par);
  }

  LAPLACE_HD void set_directions(unit_type& u, const double* xi) const { u.xi = xi; }

  LAPLACE_HD void d1(const unit_type& u, double* g) const {
    const int P = param_size();
    for (int p = 0; p < P; ++p) g[p] = 0.0;
    if (!u.inside) return;

    const auto core = law.core();
    if (law.comparison != ordinal_comparison::adjacent) {
      const int nt = core.terms_count();
      for (int t = 0; t < nt; ++t) {
        int hi = 0, lo = -1;
        core.term_coords(t, hi, lo);
        const double* h = u.core_w + t * detail_ordinal::cell_doubles;
        const int nc = lo >= 0 ? 2 : 1;
        const int coords[2] = {hi, lo};
        const double u_dc[2] = {1.0, 0.0};
        const double u_dw[2] = {lo >= 0 ? 1.0 : 0.0, -1.0};
        for (int a = 0; a < nc; ++a) {
          const double dc[1] = {u_dc[a]};
          const double dw[1] = {u_dw[a]};
          g[coords[a]] += detail_ordinal::ordinal_core::contract(h, 1, dc, dw);
        }
      }
      return;
    }

    for (int p = 0; p < P; ++p) {
      u.e0[p] = 1.0;
      const double* dirs[1] = {u.e0};
      g[p] = core.derivative(u.y, u.core_w, 1, dirs);
      u.e0[p] = 0.0;
    }
  }

  LAPLACE_HD void d2(const unit_type& u, double* H) const {
    const int P = param_size();
    for (int i = 0; i < P * P; ++i) H[i] = 0.0;
    if (!u.inside) return;

    const auto core = law.core();
    if (law.comparison != ordinal_comparison::adjacent) {
      const int nt = core.terms_count();
      for (int t = 0; t < nt; ++t) {
        int hi = 0, lo = -1;
        core.term_coords(t, hi, lo);
        const double* h = u.core_w + t * detail_ordinal::cell_doubles;
        const int nc = lo >= 0 ? 2 : 1;
        const int coords[2] = {hi, lo};
        const double u_dc[2] = {1.0, 0.0};
        const double u_dw[2] = {lo >= 0 ? 1.0 : 0.0, -1.0};
        for (int a = 0; a < nc; ++a) {
          for (int b = a; b < nc; ++b) {
            const double dc[2] = {u_dc[a], u_dc[b]};
            const double dw[2] = {u_dw[a], u_dw[b]};
            const double val = detail_ordinal::ordinal_core::contract(h, 2, dc, dw);
            const int ca = coords[a];
            const int cb = coords[b];
            H[ca * P + cb] += val;
            if (a != b) H[cb * P + ca] += val;
          }
        }
      }
      return;
    }

    for (int p = 0; p < P; ++p) {
      u.e0[p] = 1.0;
      for (int q = p; q < P; ++q) {
        u.e1[q] = 1.0;
        const double* dirs[2] = {u.e0, u.e1};
        const double val = core.derivative(u.y, u.core_w, 2, dirs);
        H[p * P + q] = H[q * P + p] = val;
        u.e1[q] = 0.0;
      }
      u.e0[p] = 0.0;
    }
  }

  LAPLACE_HD void d3_contracted(const unit_type& u, const double* M, double* c3, double* C) const {
    const int P = param_size();
    for (int t = 0; t < P; ++t) c3[t] = 0.0;
    if (u.A > 0) {
      const int nC = u.A * P * P;
      for (int i = 0; i < nC; ++i) C[i] = 0.0;
    }
    if (!u.inside) return;

    const auto core = law.core();
    if (law.comparison != ordinal_comparison::adjacent) {
      const int nt = core.terms_count();
      for (int t = 0; t < nt; ++t) {
        int hi = 0, lo = -1;
        core.term_coords(t, hi, lo);
        const double* h = u.core_w + t * detail_ordinal::cell_doubles;
        const int nc = lo >= 0 ? 2 : 1;
        const int coords[2] = {hi, lo};
        const double u_dc[2] = {1.0, 0.0};
        const double u_dw[2] = {lo >= 0 ? 1.0 : 0.0, -1.0};

        for (int ip = 0; ip < nc; ++ip) {
          const int p = coords[ip];
          const double* Mp = M + p * P;
          const double m_dc = Mp[hi];
          const double m_dw = lo >= 0 ? (Mp[hi] - Mp[lo]) : 0.0;
          for (int ir = 0; ir < nc; ++ir) {
            const double dc[3] = {u_dc[ip], m_dc, u_dc[ir]};
            const double dw[3] = {u_dw[ip], m_dw, u_dw[ir]};
            c3[coords[ir]] += detail_ordinal::ordinal_core::contract(h, 3, dc, dw);
          }
        }

        for (int a = 0; a < u.A; ++a) {
          const double* xa = u.xi + a * P;
          const double x_dc = xa[hi];
          const double x_dw = lo >= 0 ? (xa[hi] - xa[lo]) : 0.0;
          double* Ca = C + a * P * P;
          for (int ip = 0; ip < nc; ++ip) {
            for (int iq = ip; iq < nc; ++iq) {
              const double dc[3] = {u_dc[ip], u_dc[iq], x_dc};
              const double dw[3] = {u_dw[ip], u_dw[iq], x_dw};
              const double val = detail_ordinal::ordinal_core::contract(h, 3, dc, dw);
              const int p = coords[ip];
              const int q = coords[iq];
              Ca[p * P + q] += val;
              if (ip != iq) Ca[q * P + p] += val;
            }
          }
        }
      }
      return;
    }

    for (int p = 0; p < P; ++p) {
      u.e0[p] = 1.0;
      const double* Mp = M + p * P;
      for (int r = 0; r < P; ++r) {
        u.e2[r] = 1.0;
        const double* dirs[3] = {u.e0, Mp, u.e2};
        c3[r] += core.derivative(u.y, u.core_w, 3, dirs);
        u.e2[r] = 0.0;
      }
      u.e0[p] = 0.0;
    }

    for (int a = 0; a < u.A; ++a) {
      double* Ca = C + a * P * P;
      const double* xa = u.xi + a * P;
      for (int p = 0; p < P; ++p) {
        u.e0[p] = 1.0;
        for (int q = p; q < P; ++q) {
          u.e1[q] = 1.0;
          const double* dirs[3] = {u.e0, u.e1, xa};
          const double val = core.derivative(u.y, u.core_w, 3, dirs);
          Ca[p * P + q] = Ca[q * P + p] = val;
          u.e1[q] = 0.0;
        }
        u.e0[p] = 0.0;
      }
    }
  }

  LAPLACE_HD void d4_contracted(const unit_type& u, const double* M, double* n) const {
    const int nAB = u.A * (u.A + 1) / 2;
    for (int ab = 0; ab < nAB; ++ab) n[ab] = 0.0;
    if (!u.inside || u.A <= 0) return;

    const int P = param_size();
    const auto core = law.core();
    if (law.comparison != ordinal_comparison::adjacent) {
      const int nt = core.terms_count();
      for (int t = 0; t < nt; ++t) {
        int hi = 0, lo = -1;
        core.term_coords(t, hi, lo);
        const double* h = u.core_w + t * detail_ordinal::cell_doubles;
        const int nc = lo >= 0 ? 2 : 1;
        const int coords[2] = {hi, lo};
        const double u_dc[2] = {1.0, 0.0};
        const double u_dw[2] = {lo >= 0 ? 1.0 : 0.0, -1.0};

        for (int ip = 0; ip < nc; ++ip) {
          const int p = coords[ip];
          const double* Mp = M + p * P;
          const double m_dc = Mp[hi];
          const double m_dw = lo >= 0 ? (Mp[hi] - Mp[lo]) : 0.0;
          int ab = 0;
          for (int a = 0; a < u.A; ++a) {
            const double* xa = u.xi + a * P;
            const double xa_dc = xa[hi];
            const double xa_dw = lo >= 0 ? (xa[hi] - xa[lo]) : 0.0;
            for (int b = a; b < u.A; ++b, ++ab) {
              const double* xb = u.xi + b * P;
              const double xb_dc = xb[hi];
              const double xb_dw = lo >= 0 ? (xb[hi] - xb[lo]) : 0.0;
              const double dc[4] = {u_dc[ip], m_dc, xa_dc, xb_dc};
              const double dw[4] = {u_dw[ip], m_dw, xa_dw, xb_dw};
              n[ab] += detail_ordinal::ordinal_core::contract(h, 4, dc, dw);
            }
          }
        }
      }
      return;
    }

    for (int p = 0; p < P; ++p) {
      u.e0[p] = 1.0;
      const double* Mp = M + p * P;
      int ab = 0;
      for (int a = 0; a < u.A; ++a) {
        const double* xa = u.xi + a * P;
        for (int b = a; b < u.A; ++b, ++ab) {
          const double* xb = u.xi + b * P;
          const double* dirs[4] = {u.e0, Mp, xa, xb};
          n[ab] += core.derivative(u.y, u.core_w, 4, dirs);
        }
      }
      u.e0[p] = 0.0;
    }
  }
};

struct ordinal_triples {
  ordinal_distrib law{};

  struct unit_type {
    const double* y = nullptr;
    const double* g = nullptr;
    int order = 0;
    bool linear = true;
    bool inside = false;
    double* core_w = nullptr;
  };

  LAPLACE_HD ordinal_triples() = default;
  LAPLACE_HD explicit ordinal_triples(const ordinal_distrib& l) : law(l) {}

  LAPLACE_HD int param_size() const { return law.categories - 1; }
  LAPLACE_HD int unit_size(int) const { return law.core().prepared_size(); }
  LAPLACE_HD int dir_size() const { return 1; }
  LAPLACE_HD int vec_size() const { return law.categories - 1; }

  LAPLACE_HD unit_type prepare(const double* y, const double* par, const double* g, int order, double* w) const {
    const int P = param_size();
    unit_type u{};
    u.y = y;
    u.g = g;
    u.order = order;
    u.linear = true;
    u.core_w = w;
    if (g != nullptr) {
      for (int j = 0; j < P; ++j) {
        for (int k = 1; k < 5; ++k) {
          if (g[k * P + j] != 0.0) u.linear = false;
        }
      }
    }
    u.inside = law.core().prepare(y, par, order, w);
    return u;
  }

  LAPLACE_HD void single(const unit_type& u, const double* x, double* dir, double* vec) const {
    (void)dir;
    const int P = param_size();
    for (int j = 0; j < P; ++j) vec[j] = (u.g ? u.g[j] : 1.0) * x[j];
  }

  LAPLACE_HD void subset(const unit_type& u, int S, const double* const* x, const double* const* dir,
                         const double* const* v, double* vec) const {
    (void)dir;
    (void)v;
    const int P = param_size();
    if (u.linear) {
      for (int j = 0; j < P; ++j) vec[j] = 0.0;
      return;
    }
    const int n = popcount5(S);
    for (int j = 0; j < P; ++j) vec[j] = theta_S(u.g, P, S, n, x, j);
  }

  LAPLACE_HD double derivative(const unit_type& u, int S, const double* const* x, const double* const* dir,
                               const double* const* v, double* tmp) const {
    if (!u.inside) return 0.0;
    const int n = (S == 15) ? 4 : 5;
    const auto core = law.core();
    if (u.linear) {
      const double* dirs[5] = {v[1], v[2], v[4], v[8], n == 5 ? v[16] : nullptr};
      return core.derivative(u.y, u.core_w, n, dirs);
    }

    const int P = param_size();
    subset(u, S, x, dir, v, tmp);

    double total = 0.0;
    const int max0 = 0;
    for (int a1 = 0; a1 <= max0 + 1; ++a1) {
      const int max1 = a1 > max0 ? a1 : max0;
      for (int a2 = 0; a2 <= max1 + 1; ++a2) {
        const int max2 = a2 > max1 ? a2 : max1;
        for (int a3 = 0; a3 <= max2 + 1; ++a3) {
          const int max3 = a3 > max2 ? a3 : max2;
          const int a4_lim = (n == 5) ? (max3 + 1) : 0;
          for (int a4 = 0; a4 <= a4_lim; ++a4) {
            const int m = (n == 5 ? (a4 > max3 ? a4 : max3) : max3) + 1;
            int mask[5] = {0, 0, 0, 0, 0};
            mask[0] |= 1;
            mask[a1] |= 2;
            mask[a2] |= 4;
            mask[a3] |= 8;
            if (n == 5) mask[a4] |= 16;

            const double* dirs[5] = {};
            bool skip = false;
            for (int b = 0; b < m; ++b) {
              const int mb = mask[b];
              const double* vb = (mb == S) ? tmp : v[mb];
              if ((mb & (mb - 1)) != 0) {
                bool nonzero = false;
                for (int j = 0; j < P; ++j) {
                  if (vb[j] != 0.0) {
                    nonzero = true;
                    break;
                  }
                }
                if (!nonzero) {
                  skip = true;
                  break;
                }
              }
              dirs[b] = vb;
            }
            if (!skip) total += core.derivative(u.y, u.core_w, m, dirs);
          }
        }
      }
    }
    return total;
  }
};

}  // namespace laplace::distrib::detail_mv_unit

namespace laplace::distrib {

template <>
struct mv_unit_kernel<ordinal_distrib> : detail_mv_unit::ordinal_unit {
  LAPLACE_HD explicit mv_unit_kernel(const ordinal_distrib& law) : detail_mv_unit::ordinal_unit(law) {}
};

template <>
struct mv_unit_triples_rule<ordinal_distrib> : detail_mv_unit::ordinal_triples {
  static constexpr bool available = true;
  LAPLACE_HD explicit mv_unit_triples_rule(const ordinal_distrib& law) : detail_mv_unit::ordinal_triples(law) {}
};

}  // namespace laplace::distrib
