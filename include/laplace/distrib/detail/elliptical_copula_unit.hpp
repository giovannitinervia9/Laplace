// Unit-level derivative kernel for elliptical_copula_distrib<E, D...>.
//
// Map and block structure:
//   The copula log-density is the Gaussian unit kernel `inner` evaluated at y = 0
//   with N = d + m inner parameters s = (mu, lambda), where mu_k = -z_k(y_k; theta_k)
//   for k = 0..d-1 and lambda = log_cholesky_map<S>(eta) (m = d(d+1)/2), plus the
//   marginal terms sum_k (log f_k(y_k; theta_k) + z_k^2 / 2 + log(2 pi) / 2).
//
//   The P outer parameters (theta_0, ..., theta_{d-1}, eta) partition into d + 1 blocks:
//     - block b = k < d: inner row r_b = k (n_b = 1), outer columns o_b .. o_b + p_b - 1;
//       derivative tables G_k^(K) = -z_k^(K) (lexicographic sym_tensor order).
//     - block b = d: inner rows r_d = d .. d + m - 1 (n_d = m), outer columns o_d .. o_d + q - 1;
//       derivative tables G_d^(K) from log_cholesky_map<S>. For a free correlation from
//       pdmat::log_cholesky_rows_from<S> components on, d blocks in its place, one for each row of
//       the Cholesky factor (lambda_table.hpp).
//   Every inner parameter depends on the outer parameters of its own block only.
//
// Weighted tables W_b^(K) (K = 1..order):
//   - for b >= d: W_d^(K) = sum_{row} l1[d + row] G_d^(K)[row], l1 = inner gradient;
//   - for b = k < d, with e = z_k - l1[k] and f = log f_k:
//       W_k^(1)_a    = f_a + e z_a
//       W_k^(2)_ab   = f_ab + e z_ab + z_a z_b
//       W_k^(3)_abc  = f_abc + e z_abc + z_ab z_c + z_ac z_b + z_bc z_a
//       W_k^(4)_abcd = f_abcd + e z_abcd + z_abc z_d + z_abd z_c + z_acd z_b + z_bcd z_a
//                      + z_ab z_cd + z_ac z_bd + z_ad z_bc.
//
// Derivatives:
//   value = inner.value + sum_k (f_k + z_k^2 / 2 + log(2 pi) / 2);
//   orders 1 to 4 by the chain rule by blocks of block_chain_unit.hpp.
//
// Missing components (a NaN of y): `inner` is then the kernel of the observed components, at a
// response that is 0 where y is observed and NaN elsewhere. It does not depend on the mu_k of a
// missing component; G_k, W_k and the marginal term of that component are 0.
//
// Components known on one side only (censored or binary): a component known as an event
// X_k <= z_k(c) or X_k > z_k(c) enters the inner mv_censored_distrib Gaussian kernel with location
// mu_k = -z_k(c) and inner record (lower, upper):
//   observed:      (0, 0)
//   X_k <= z_k(c): (-inf, 0)
//   X_k > z_k(c):  (0, +inf)
//   missing:       (NaN, NaN).
// Its tables are G_k^(K) = -z_k^(K)(c), K = 1..4, and W_k^(K) = l1[k] G_k^(K) (fill_W of
// block_chain_unit); it has no marginal term log f_k + z_k^2 / 2 + log(2 pi) / 2.
//
// Interval components (counts or continuous intervals with two finite ends inside the support):
// a < Y_k <= b enters with z_a = Phi^-1(F_k(a)), z_b = Phi^-1(F_k(b)), delta = z_b - z_a,
// inner record (0, 1), location mu_k = -z_a and log-width e_k = log(delta). When any component of
// a unit is an interval, every margin block takes two inner rows (mu_k, e_k) and the inner kernel
// switches to the scaled censored Gaussian rule.
//
// Continuous laws with points of mass: away from the points a component is observed; at a point c, or between two ends
// [a, b], it is the event a <= Y_k <= b, so that the score of the lower end is z_a = Phi^-1(F_k(a^-)).
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/generic_normal_score.hpp>
#include <laplace/distrib/detail/censored_unit.hpp>
#include <laplace/distrib/detail/lambda_table.hpp>
#include <laplace/distrib/multivariate_unit.hpp>
#include <laplace/distrib/multivariate_unit_missing.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/pdmat/log_cholesky_map.hpp>

#include <type_traits>

namespace laplace::distrib {

namespace detail_copula_unit {

// Marginal weighted tables W_k^(K), one function per order. Inputs g1..g4 hold -z_k^(1..4).
LAPLACE_HD void fill_margin_W1(int pk, double e, const double* g1, const double* f1, double* w1) {
  for (int a = 0; a < pk; ++a) w1[a] = f1[a] - e * g1[a];
}

LAPLACE_HD void fill_margin_W2(int pk, double e, const double* g1, const double* g2, const double* f2, double* w2) {
  int rank = 0;
  for (int a = 0; a < pk; ++a) {
    for (int b = a; b < pk; ++b, ++rank) {
      w2[rank] = f2[rank] - e * g2[rank] + g1[a] * g1[b];
    }
  }
}

LAPLACE_HD void fill_margin_W3(int pk, double e, const double* g1, const double* g2, const double* g3,
                               const double* f3, double* w3) {
  int rank = 0;
  for (int a = 0; a < pk; ++a) {
    for (int b = a; b < pk; ++b) {
      const int tab[2] = {a, b};
      const int rab = pdmat::sorted_tuple_rank(pk, 2, tab);
      for (int c = b; c < pk; ++c, ++rank) {
        const int tac[2] = {a, c};
        const int tbc[2] = {b, c};
        const int rac = pdmat::sorted_tuple_rank(pk, 2, tac);
        const int rbc = pdmat::sorted_tuple_rank(pk, 2, tbc);
        w3[rank] = f3[rank] - e * g3[rank] + g2[rab] * g1[c] + g2[rac] * g1[b] + g2[rbc] * g1[a];
      }
    }
  }
}

LAPLACE_HD void fill_margin_W4(int pk, double e, const double* g1, const double* g2, const double* g3,
                               const double* g4, const double* f4, double* w4) {
  int rank = 0;
  for (int a = 0; a < pk; ++a) {
    for (int b = a; b < pk; ++b) {
      const int tab[2] = {a, b};
      const int rab = pdmat::sorted_tuple_rank(pk, 2, tab);
      for (int c = b; c < pk; ++c) {
        const int tac[2] = {a, c};
        const int tbc[2] = {b, c};
        const int tabc[3] = {a, b, c};
        const int rac = pdmat::sorted_tuple_rank(pk, 2, tac);
        const int rbc = pdmat::sorted_tuple_rank(pk, 2, tbc);
        const int rabc = pdmat::sorted_tuple_rank(pk, 3, tabc);
        for (int d_ = c; d_ < pk; ++d_, ++rank) {
          const int tad[2] = {a, d_};
          const int tbd[2] = {b, d_};
          const int tcd[2] = {c, d_};
          const int tabd[3] = {a, b, d_};
          const int tacd[3] = {a, c, d_};
          const int tbcd[3] = {b, c, d_};
          const int rad = pdmat::sorted_tuple_rank(pk, 2, tad);
          const int rbd = pdmat::sorted_tuple_rank(pk, 2, tbd);
          const int rcd = pdmat::sorted_tuple_rank(pk, 2, tcd);
          const int rabd = pdmat::sorted_tuple_rank(pk, 3, tabd);
          const int racd = pdmat::sorted_tuple_rank(pk, 3, tacd);
          const int rbcd = pdmat::sorted_tuple_rank(pk, 3, tbcd);
          w4[rank] = f4[rank] - e * g4[rank] + g3[rabc] * g1[d_] + g3[rabd] * g1[c] + g3[racd] * g1[b] +
                     g3[rbcd] * g1[a] + g2[rab] * g2[rcd] + g2[rac] * g2[rbd] + g2[rad] * g2[rbc];
        }
      }
    }
  }
}

// Derivatives of e = log(z_b - z_a), written into row 1 of the 2-row block table G_k^(K).
// Inputs gaK and gbK hold -z_a^(K) and -z_b^(K), so delta^(K) = gaK - gbK.
LAPLACE_HD void fill_log_width1(int pk, double inv_delta, const double* ga1, const double* gb1, double* e1) {
  for (int a = 0; a < pk; ++a) e1[2 * a + 1] = (ga1[a] - gb1[a]) * inv_delta;
}

LAPLACE_HD void fill_log_width2(int pk, double inv_delta, const double* ga2, const double* gb2, const double* e1,
                                double* e2) {
  int rank = 0;
  for (int a = 0; a < pk; ++a) {
    const double ea = e1[2 * a + 1];
    for (int b = a; b < pk; ++b, ++rank) {
      const double eb = e1[2 * b + 1];
      e2[2 * rank + 1] = (ga2[rank] - gb2[rank]) * inv_delta - ea * eb;
    }
  }
}

LAPLACE_HD void fill_log_width3(int pk, double inv_delta, const double* ga3, const double* gb3, const double* e1,
                                const double* e2, double* e3) {
  int rank = 0;
  for (int a = 0; a < pk; ++a) {
    const double ea = e1[2 * a + 1];
    for (int b = a; b < pk; ++b) {
      const double eb = e1[2 * b + 1];
      const int tab[2] = {a, b};
      const double eab = e2[2 * pdmat::sorted_tuple_rank(pk, 2, tab) + 1];
      for (int c = b; c < pk; ++c, ++rank) {
        const double ec = e1[2 * c + 1];
        const int tac[2] = {a, c};
        const int tbc[2] = {b, c};
        const double eac = e2[2 * pdmat::sorted_tuple_rank(pk, 2, tac) + 1];
        const double ebc = e2[2 * pdmat::sorted_tuple_rank(pk, 2, tbc) + 1];
        e3[2 * rank + 1] = (ga3[rank] - gb3[rank]) * inv_delta - eab * ec - eac * eb - ebc * ea - ea * eb * ec;
      }
    }
  }
}

LAPLACE_HD void fill_log_width4(int pk, double inv_delta, const double* ga4, const double* gb4, const double* e1,
                                const double* e2, const double* e3, double* e4) {
  int rank = 0;
  for (int a = 0; a < pk; ++a) {
    const double ea = e1[2 * a + 1];
    for (int b = a; b < pk; ++b) {
      const double eb = e1[2 * b + 1];
      const int tab[2] = {a, b};
      const double eab = e2[2 * pdmat::sorted_tuple_rank(pk, 2, tab) + 1];
      for (int c = b; c < pk; ++c) {
        const double ec = e1[2 * c + 1];
        const int tac[2] = {a, c};
        const int tbc[2] = {b, c};
        const int tabc[3] = {a, b, c};
        const double eac = e2[2 * pdmat::sorted_tuple_rank(pk, 2, tac) + 1];
        const double ebc = e2[2 * pdmat::sorted_tuple_rank(pk, 2, tbc) + 1];
        const double eabc = e3[2 * pdmat::sorted_tuple_rank(pk, 3, tabc) + 1];
        for (int d_ = c; d_ < pk; ++d_, ++rank) {
          const double ed = e1[2 * d_ + 1];
          const int tad[2] = {a, d_};
          const int tbd[2] = {b, d_};
          const int tcd[2] = {c, d_};
          const int tabd[3] = {a, b, d_};
          const int tacd[3] = {a, c, d_};
          const int tbcd[3] = {b, c, d_};
          const double ead = e2[2 * pdmat::sorted_tuple_rank(pk, 2, tad) + 1];
          const double ebd = e2[2 * pdmat::sorted_tuple_rank(pk, 2, tbd) + 1];
          const double ecd = e2[2 * pdmat::sorted_tuple_rank(pk, 2, tcd) + 1];
          const double eabd = e3[2 * pdmat::sorted_tuple_rank(pk, 3, tabd) + 1];
          const double eacd = e3[2 * pdmat::sorted_tuple_rank(pk, 3, tacd) + 1];
          const double ebcd = e3[2 * pdmat::sorted_tuple_rank(pk, 3, tbcd) + 1];
          e4[2 * rank + 1] = (ga4[rank] - gb4[rank]) * inv_delta -
                             (eabc * ed + eabd * ec + eacd * eb + ebcd * ea) -
                             (eab * ecd + eac * ebd + ead * ebc) -
                             (eab * ec * ed + eac * eb * ed + ead * eb * ec + ebc * ea * ed + ebd * ea * ec +
                              ecd * ea * eb) -
                             ea * eb * ec * ed;
        }
      }
    }
  }
}

// Adapter over rule_unit_kernel<censored_gaussian<Precision, true>> with parameters ordered as
// (mu_0, e_0, ..., mu_{d-1}, e_{d-1}, lambda).
template <bool Precision>
struct interleaved_scaled_kernel {
  using base_kernel = detail_mv_unit::rule_unit_kernel<detail_mv_unit::censored_gaussian<Precision, true>>;
  base_kernel base;
  int d;

  struct unit_type {
    typename base_kernel::unit_type inner{};
    int A = 0;
    double* par_nat = nullptr;
    double* xi_nat = nullptr;
    double* M_nat = nullptr;
    double* tmp = nullptr;
  };

  LAPLACE_HD explicit interleaved_scaled_kernel(int dim) : base(dim), d(dim) {}

  LAPLACE_HD int param_size() const { return base.param_size(); }

  LAPLACE_HD int scratch_size(int order, int A) const {
    const int P = param_size();
    int off = base.scratch_size(order, A);
    off += P;
    if (order >= 3 && A > 0) off += A * P;
    if (order >= 3) off += P * P;
    const int t1 = order == 0 ? 0 : order == 1 ? P : P * P;
    const int t3 = order >= 3 ? P + A * P * P : 0;
    off += t3 > t1 ? t3 : t1;
    return off;
  }

  LAPLACE_HD unit_type prepare(const double* y, const double* par, int order, int A, double* w) const {
    using detail_block_chain::carve_slice;
    unit_type u{};
    u.A = A;
    const int P = param_size();
    int off = base.scratch_size(order, A);
    u.par_nat = carve_slice(w, off, P);
    if (order >= 3 && A > 0) u.xi_nat = carve_slice(w, off, A * P);
    if (order >= 3) u.M_nat = carve_slice(w, off, P * P);
    const int t1 = order == 0 ? 0 : order == 1 ? P : P * P;
    const int t3 = order >= 3 ? P + A * P * P : 0;
    u.tmp = carve_slice(w, off, t3 > t1 ? t3 : t1);
    for (int p = 0; p < P; ++p) u.par_nat[nat(p)] = par[p];
    u.inner = base.prepare(y, u.par_nat, order, A, w);
    return u;
  }

  LAPLACE_HD double value(const unit_type& u) const { return base.value(u.inner); }

  LAPLACE_HD void d1(const unit_type& u, double* g) const {
    const int P = param_size();
    base.d1(u.inner, u.tmp);
    for (int p = 0; p < P; ++p) g[p] = u.tmp[nat(p)];
  }

  LAPLACE_HD void d2(const unit_type& u, double* H) const {
    const int P = param_size();
    base.d2(u.inner, u.tmp);
    for (int p = 0; p < P; ++p) {
      const int np = nat(p);
      for (int q = 0; q < P; ++q) H[p * P + q] = u.tmp[np * P + nat(q)];
    }
  }

  LAPLACE_HD void set_directions(unit_type& u, const double* xi) const {
    const int P = param_size();
    if (u.A > 0 && u.xi_nat != nullptr) {
      for (int a = 0; a < u.A; ++a)
        for (int p = 0; p < P; ++p) u.xi_nat[a * P + nat(p)] = xi[a * P + p];
      base.set_directions(u.inner, u.xi_nat);
    } else {
      base.set_directions(u.inner, nullptr);
    }
  }

  LAPLACE_HD void d3_contracted(const unit_type& u, const double* M, double* c3, double* C) const {
    const int P = param_size();
    for (int p = 0; p < P; ++p) {
      const int np = nat(p);
      for (int q = 0; q < P; ++q) u.M_nat[np * P + nat(q)] = M[p * P + q];
    }
    double* const c3_nat = u.tmp;
    double* const C_nat = (u.A > 0 && C != nullptr) ? (u.tmp + P) : nullptr;
    base.d3_contracted(u.inner, u.M_nat, c3_nat, C_nat);
    for (int p = 0; p < P; ++p) c3[p] = c3_nat[nat(p)];
    if (C_nat != nullptr) {
      for (int a = 0; a < u.A; ++a)
        for (int p = 0; p < P; ++p) {
          const int np = nat(p);
          for (int q = 0; q < P; ++q) C[(a * P + p) * P + q] = C_nat[(a * P + np) * P + nat(q)];
        }
    }
  }

  LAPLACE_HD void d4_contracted(const unit_type& u, const double* M, double* n) const {
    const int P = param_size();
    for (int p = 0; p < P; ++p) {
      const int np = nat(p);
      for (int q = 0; q < P; ++q) u.M_nat[np * P + nat(q)] = M[p * P + q];
    }
    base.d4_contracted(u.inner, u.M_nat, n);
  }

 private:
  LAPLACE_HD int nat(int p) const {
    if (p < 2 * d) return (p & 1) == 0 ? (p / 2) : (d + d * (d + 1) / 2 + p / 2);
    return p - d;
  }
};

// Inner kernel for a Gaussian copula with censored or discrete components: dispatches between the
// plain censored kernel and the scaled one when a unit has an interval component.
template <class InnerLaw>
struct copula_inner_kernel {
  using plain_type = mv_unit_incomplete_kernel<InnerLaw>;
  static constexpr bool precision = detail_mv_unit::is_precision_form<typename InnerLaw::uncensored_type>;
  using scaled_type = interleaved_scaled_kernel<precision>;

  plain_type plain;
  scaled_type scaled_kern;
  bool scaled = false;

  struct unit_type {
    typename plain_type::unit_type plain{};
    typename scaled_type::unit_type scaled_unit{};
  };

  LAPLACE_HD copula_inner_kernel(const InnerLaw& law, bool may_miss, bool is_scaled = false)
      : plain(law, may_miss), scaled_kern(law.dim()), scaled(is_scaled) {}

  LAPLACE_HD int param_size() const { return scaled ? scaled_kern.param_size() : plain.param_size(); }

  LAPLACE_HD int scratch_size(int order, int A) const {
    return scaled ? scaled_kern.scratch_size(order, A) : plain.scratch_size(order, A);
  }

  LAPLACE_HD unit_type prepare(const double* y, const double* par, int order, int A, double* w) const {
    unit_type u{};
    if (scaled) u.scaled_unit = scaled_kern.prepare(y, par, order, A, w);
    else u.plain = plain.prepare(y, par, order, A, w);
    return u;
  }

  LAPLACE_HD double value(const unit_type& u) const {
    return scaled ? scaled_kern.value(u.scaled_unit) : plain.value(u.plain);
  }

  LAPLACE_HD void d1(const unit_type& u, double* g) const {
    if (scaled) scaled_kern.d1(u.scaled_unit, g);
    else plain.d1(u.plain, g);
  }

  LAPLACE_HD void d2(const unit_type& u, double* H) const {
    if (scaled) scaled_kern.d2(u.scaled_unit, H);
    else plain.d2(u.plain, H);
  }

  LAPLACE_HD void set_directions(unit_type& u, const double* xi) const {
    if (scaled) scaled_kern.set_directions(u.scaled_unit, xi);
    else plain.set_directions(u.plain, xi);
  }

  LAPLACE_HD void d3_contracted(const unit_type& u, const double* M, double* c3, double* C) const {
    if (scaled) scaled_kern.d3_contracted(u.scaled_unit, M, c3, C);
    else plain.d3_contracted(u.plain, M, c3, C);
  }

  LAPLACE_HD void d4_contracted(const unit_type& u, const double* M, double* n) const {
    if (scaled) scaled_kern.d4_contracted(u.scaled_unit, M, n);
    else plain.d4_contracted(u.plain, M, n);
  }
};

template <class Law>
struct gaussian_unit_types {
  using part = detail_copula::elliptical_part<typename Law::elliptical_type>;
  using structure_type = typename Law::structure_type;
  using inner_law_type = typename part::inner_law;
  static constexpr bool ends = distrib_is_censored<Law>();      // the record holds 2 d numbers
  static constexpr bool intervals = ends || Law::has_events;  // some component may be known by an interval or on one side
  using inner_unit_law = std::conditional_t<intervals, mv_censored_distrib<inner_law_type>, inner_law_type>;
  using inner_kernel_type = std::conditional_t<intervals, copula_inner_kernel<inner_unit_law>,
                                               mv_unit_incomplete_kernel<inner_unit_law>>;
  using blocks_type = detail_mv_unit::lambda_blocks<structure_type>;
  using chain_type =
      detail_block_chain::block_chain_unit<inner_kernel_type, Law::max_dim + blocks_type::capacity(Law::max_dim)>;
};

template <class Law>
struct gaussian_unit_kernel : gaussian_unit_types<Law>::chain_type {
  using types = gaussian_unit_types<Law>;
  using distrib_type = Law;
  using structure_type = typename types::structure_type;
  using inner_law_type = typename types::inner_law_type;
  using inner_unit_law = typename types::inner_unit_law;
  using inner_kernel_type = typename types::inner_kernel_type;
  static constexpr bool ends = types::ends;
  static constexpr bool intervals = types::intervals;
  static constexpr int max_dim = distrib_type::max_dim;
  using blocks_type = typename types::blocks_type;
  using chain_type = typename types::chain_type;

  /// Whether `prepare()` can keep the table of the matrix between units.
  static constexpr bool keeps_table = true;

  /// Underlying elliptical copula distribution.
  distrib_type law;
  /// Whether a response may hold a NaN, which is then a missing component.
  bool missing;

  /// Per-unit prepared state referencing caller-owned inputs and workspace.
  struct unit_type : chain_type::unit_type {
    const double* y = nullptr;
    const double* par = nullptr;
    int d = 0;
    int m = 0;
    bool refused = false;  // a record that the law does not admit
    bool scaled = false;   // whether the unit has an interval component

    double* z = nullptr;
    double* fk = nullptr;
    /// Response of the inner kernel: `d` numbers, or `2 d` ends.
    double* zeros = nullptr;
    double* s = nullptr;
    double* G_d = nullptr;
    /// Parameters at which `G_d` was filled.
    double* key = nullptr;
    double* map_w = nullptr;
    double* inner_w = nullptr;
    double* G1[max_dim] = {};
    double* Gb = nullptr;
  };

  /**
   * \brief Construct the kernel from a copula distribution instance.
   * \param l Copula distribution.
   * \param may_miss Whether a response may hold a NaN: the unit is then the log-density of its observed components.
   * With `false` a NaN gives the value \f$-\infty\f$.
   */
  LAPLACE_HD explicit gaussian_unit_kernel(const distrib_type& l, bool may_miss = false) : law(l), missing(may_miss) {}

  /// Total number of scalar parameters \f$P = \sum_k p_k + q\f$.
  LAPLACE_HD int param_size() const { return law.param_size(0); }

  /// Number of workspace `double`s required by `prepare()`.
  LAPLACE_HD int scratch_size(int order, int A) const {
    unit_type u{};
    int sz = carve(order, A, nullptr, u);
    if constexpr (intervals) {
      unit_type us{};
      us.scaled = true;
      const int sz_s = carve(order, A, nullptr, us);
      if (sz_s > sz) sz = sz_s;
    }
    return sz;
  }

  /**
   * \brief Prepare per-unit state in caller workspace `w`.
   * \param y Observation vector of length `law.dim()`, or `2 * law.dim()` ends for a censored copula.
   * \param par Parameter vector \f$(\theta_0, \dots, \theta_{d-1}, \eta)\f$ of length `param_size()`.
   * \param order Highest derivative order to be evaluated (\f$0 \le \text{order} \le 4\f$).
   * \param A Number of directions \f$A \ge 0\f$.
   * \param w Caller workspace of at least `scratch_size(order, A)` doubles.
   * \param reuse Whether `w` still holds the workspace of an earlier call with the same `order` and `A`, or has 0 as
   * its first number: the derivatives of the matrix are then computed again only when \f$\eta\f$ changed.
   * \return Prepared `unit_type` valid while `y`, `par`, and `w` remain alive.
   */
  LAPLACE_HD_NOINLINE unit_type prepare(const double* y, const double* par, int order, int A, double* w,
                               bool reuse = false) const {
    unit_type u{};
    u.y = y;
    u.par = par;

    detail_copula::component_reading readings[max_dim];
    if constexpr (intervals) {
      const int d_law = law.dim();
      int off = 0;
      for (int k = 0; k < d_law; ++k) {
        const double yk = y[k];
        double upper = yk;
        if constexpr (ends) upper = y[d_law + k];
        law.prototypes.visit(law.margin[k], [&](const auto& proto) {
          using Dk = std::remove_cvref_t<decltype(proto)>;
          if (!ends && yk != yk) {
            readings[k] = {missing ? detail_copula::component_event::missing
                                   : detail_copula::component_event::impossible,
                           0.0, 0.0};
          } else {
            const Dk dk = detail_copula::make_law(proto, par + off);
            readings[k] = detail_copula::read_component(dk, yk, upper);
          }
          off += Dk::n_params;
        });
        if (readings[k].event == detail_copula::component_event::two_ends) u.scaled = true;
      }
    }

    carve(order, A, w, u);

    const int d = u.d;
    const int m = u.m;
    const blocks_type map{law.structure};
    detail_mv_unit::fill_lambda_table(map, par + u.o[d], order, u.key, u.G_d, u.map_w, reuse);
    for (int i = 0; i < m; ++i) u.s[u.r[d] + i] = u.G_d[i];

    int one_sided = 0;
    for (int k = 0; k < d; ++k) {
      const double* thk = par + u.o[k];
      const double yk = y[k];
      const int rk = u.r[k];
      set_response(u, k, 0.0, 0.0);
      u.fk[k] = u.z[k] = u.s[rk] = 0.0;
      if (u.scaled) u.s[rk + 1] = 0.0;
      bool is_interval = false;
      double delta_k = 0.0;
      law.prototypes.visit(law.margin[k], [&](const auto& proto) {
        using Dk = std::remove_cvref_t<decltype(proto)>;
        const Dk dk = detail_copula::make_law(proto, thk);
        using detail_copula::component_event;
        component_event event = component_event::observed;
        double end = yk;
        double upper_end = 0.0;
        if constexpr (intervals) {
          event = readings[k].event;
          end = readings[k].end;
          upper_end = readings[k].upper_end;
        } else if (yk != yk) {
          event = missing ? component_event::missing : component_event::impossible;
        }
        if (event == component_event::two_ends) {
          const double za = lower_score(dk, end);
          const double zb = distrib_normal_score(dk, upper_end);
          if (za == -distrib_infinity && zb == distrib_infinity) {
            event = component_event::missing;
          } else if (za == -distrib_infinity) {
            event = component_event::left;
            end = upper_end;
          } else if (zb == distrib_infinity) {
            event = component_event::right;
          } else {
            const double delta = zb - za;
            if (!(delta > 0.0)) {
              u.valid = false;
              u.fk[k] = -distrib_infinity;
            } else {
              set_response(u, k, 0.0, 1.0);
              u.z[k] = za;
              u.s[rk] = -za;
              u.s[rk + 1] = math::log(delta);
              fill_lower_score(dk, end, za, order, u.G1[k]);
              fill_score(dk, upper_end, zb, order, u.Gb);
              delta_k = delta;
              is_interval = true;
              ++one_sided;
            }
          }
        }
        if (event == component_event::observed) {
          if constexpr (Dk::kind == distrib_kind::continuous) {
            const double fk = dk.logpdf(yk);
            const double zk = distrib_normal_score(dk, yk);
            const bool ok = (fk > -distrib_infinity) && (fk < distrib_infinity) && (zk > -distrib_infinity) &&
                            (zk < distrib_infinity);
            if (!ok) {
              u.valid = false;
              u.fk[k] = -distrib_infinity;
              return;
            }
            u.fk[k] = fk;
            u.z[k] = zk;
            u.s[rk] = -zk;
            fill_score(dk, yk, zk, order, u.G1[k]);
          }
        } else if (event == component_event::left || event == component_event::right) {
          const double zk = event == component_event::right ? lower_score(dk, end) : distrib_normal_score(dk, end);
          if ((event == component_event::left && zk == distrib_infinity) ||
              (event == component_event::right && zk == -distrib_infinity)) {
            set_response(u, k, math::detail::quiet_nan(), math::detail::quiet_nan());
            for (int i = 0; i < chain_type::table_size(1, u.p[k], order); ++i) u.G1[k][i] = 0.0;
          } else if (!(zk > -distrib_infinity && zk < distrib_infinity)) {
            u.valid = false;
            u.fk[k] = -distrib_infinity;
          } else {
            if (event == component_event::left) {
              set_response(u, k, -distrib_infinity, 0.0);
            } else {
              set_response(u, k, 0.0, distrib_infinity);
            }
            u.z[k] = zk;
            u.s[rk] = -zk;
            if (event == component_event::right) {
              fill_lower_score(dk, end, zk, order, u.G1[k]);
            } else {
              fill_score(dk, end, zk, order, u.G1[k]);
            }
            ++one_sided;
          }
        } else if (event == component_event::missing) {
          set_response(u, k, math::detail::quiet_nan(), math::detail::quiet_nan());
          for (int i = 0; i < chain_type::table_size(1, u.p[k], order); ++i) u.G1[k][i] = 0.0;
        } else if (event == component_event::impossible) {
          u.valid = false;
          u.fk[k] = -distrib_infinity;
        } else if (event != component_event::two_ends) {
          u.valid = false;
          u.refused = true;
        }
      });
      if (u.scaled && order >= 1 && u.valid) {
        const int n1 = chain_type::table_size(1, u.p[k], order);
        for (int i = 0; i < n1; ++i) {
          u.G[k][2 * i] = u.G1[k][i];
          u.G[k][2 * i + 1] = 0.0;
        }
        if (is_interval) {
          const int pk = u.p[k];
          const double inv_delta = 1.0 / delta_k;
          double* const e1 = u.G[k];
          detail_copula_unit::fill_log_width1(pk, inv_delta, u.G1[k], u.Gb, e1);
          if (order >= 2) {
            const int o2 = detail_block_chain::block_order_offset(pk, 2);
            double* const e2 = u.G[k] + 2 * o2;
            detail_copula_unit::fill_log_width2(pk, inv_delta, u.G1[k] + o2, u.Gb + o2, e1, e2);
            if (order >= 3) {
              const int o3 = detail_block_chain::block_order_offset(pk, 3);
              double* const e3 = u.G[k] + 2 * o3;
              detail_copula_unit::fill_log_width3(pk, inv_delta, u.G1[k] + o3, u.Gb + o3, e1, e2, e3);
              if (order >= 4) {
                const int o4 = detail_block_chain::block_order_offset(pk, 4);
                double* const e4 = u.G[k] + 2 * o4;
                detail_copula_unit::fill_log_width4(pk, inv_delta, u.G1[k] + o4, u.Gb + o4, e1, e2, e3, e4);
              }
            }
          }
        }
      }
    }
    if constexpr (intervals) {
      if (one_sided > detail_mv_unit::max_censored) {
        u.valid = false;
        u.refused = true;
      }
    }

    const inner_kernel_type inner = inner_kernel(d, u.scaled);
    if (u.valid || !intervals) u.inner = inner.prepare(u.zeros, u.s, order, A, u.inner_w);

    if (order >= 1 && u.valid) {
      inner.d1(u.inner, u.l1);

      for (int k = 0; k < d; ++k) {
        const double yk = y[k];
        const double* thk = par + u.o[k];
        if (u.zeros[k] != u.zeros[k]) {
          double* Wk = this->W_ptr(u, k, 1);
          for (int i = 0; i < chain_type::table_size(1, u.p[k], order); ++i) Wk[i] = 0.0;
          continue;
        }
        if (!observed(u, k)) {
          this->fill_W(u, k);
          continue;
        }
        const double ek = u.z[k] - u.l1[u.r[k]];
        law.prototypes.visit(law.margin[k], [&](const auto& proto) {
          using Dk = std::remove_cvref_t<decltype(proto)>;
          if constexpr (Dk::kind == distrib_kind::continuous) {
            constexpr int Pk = Dk::n_params;
            const Dk dk = detail_copula::make_law(proto, thk);
            const double* g1 = u.G1[k];
            const sym_tensor<Pk, 1> f1 = detail_normal_score::eval_logpdf_dy_dk<0, 1>(dk, yk);
            detail_copula_unit::fill_margin_W1(Pk, ek, g1, f1.v, this->W_ptr(u, k, 1));
            if (order >= 2) {
              const double* g2 = u.G1[k] + detail_block_chain::block_order_offset(Pk, 2);
              const sym_tensor<Pk, 2> f2 = detail_normal_score::eval_logpdf_dy_dk<0, 2>(dk, yk);
              detail_copula_unit::fill_margin_W2(Pk, ek, g1, g2, f2.v, this->W_ptr(u, k, 2));
            }
            if (order >= 3) {
              const double* g2 = u.G1[k] + detail_block_chain::block_order_offset(Pk, 2);
              const double* g3 = u.G1[k] + detail_block_chain::block_order_offset(Pk, 3);
              const sym_tensor<Pk, 3> f3 = detail_normal_score::eval_logpdf_dy_dk<0, 3>(dk, yk);
              detail_copula_unit::fill_margin_W3(Pk, ek, g1, g2, g3, f3.v, this->W_ptr(u, k, 3));
            }
            if (order >= 4) {
              const double* g2 = u.G1[k] + detail_block_chain::block_order_offset(Pk, 2);
              const double* g3 = u.G1[k] + detail_block_chain::block_order_offset(Pk, 3);
              const double* g4 = u.G1[k] + detail_block_chain::block_order_offset(Pk, 4);
              const sym_tensor<Pk, 4> f4 = detail_normal_score::eval_logpdf_dy_dk<0, 4>(dk, yk);
              detail_copula_unit::fill_margin_W4(Pk, ek, g1, g2, g3, g4, f4.v, this->W_ptr(u, k, 4));
            }
          }
        });
      }

      for (int b = d; b < u.B; ++b) this->fill_W(u, b);
    }

    if (order >= 2 && u.valid) {
      inner.d2(u.inner, u.l2);
    }

    return u;
  }

  /// Evaluate the copula log-density \f$\ell(y; \mathrm{par})\f$.
  LAPLACE_HD double value(const unit_type& u) const {
    if (!u.valid) return u.refused ? math::detail::quiet_nan() : -distrib_infinity;
    const inner_kernel_type inner = inner_kernel(u.d, u.scaled);
    double s = inner.value(u.inner);
    for (int k = 0; k < u.d; ++k) {
      if (!observed(u, k)) continue;
      s += u.fk[k] + 0.5 * u.z[k] * u.z[k] + detail_normal_score::half_log_2pi;
    }
    return s;
  }

  /// Attach the \f$A\f$ outer contraction directions \f$\xi_0, \dots, \xi_{A-1}\f$ (\f$A \times P\f$, row-major).
  LAPLACE_HD_NOINLINE void set_directions(unit_type& u, const double* xi) const {
    chain_type::set_directions(inner_kernel(u.d, u.scaled), u, xi);
  }

  /// Evaluate contracted third derivatives `c3` (length \f$P\f$) and `C` (\f$A \times P \times P\f$).
  LAPLACE_HD_NOINLINE void d3_contracted(const unit_type& u, const double* M, double* c3, double* C) const {
    chain_type::d3_contracted(inner_kernel(u.d, u.scaled), u, M, c3, C);
  }

  /**
   * \brief Evaluate contracted fourth derivatives \f$n_{ab}\f$ for \f$0 \le a \le b < A\f$.
   *
   * Precondition: must be called after `d3_contracted()` with the same matrix `M`, whose
   * intermediate products are reused from `u`.
   */
  LAPLACE_HD_NOINLINE void d4_contracted(const unit_type& u, const double* M, double* n) const {
    chain_type::d4_contracted(inner_kernel(u.d, u.scaled), u, M, n);
  }

 private:
  LAPLACE_HD inner_kernel_type inner_kernel(int d, bool scaled = false) const {
    if constexpr (intervals) {
      return inner_kernel_type(inner_unit_law(inner_law_type{detail_mv_unit::log_chol{d}}), missing, scaled);
    } else {
      (void)scaled;
      return inner_kernel_type(inner_unit_law(inner_law_type{detail_mv_unit::log_chol{d}}), missing);
    }
  }

  LAPLACE_HD void set_response(unit_type& u, int k, double lower, double upper) const {
    u.zeros[k] = lower;
    if constexpr (intervals) {
      u.zeros[u.d + k] = upper;
    } else {
      (void)upper;
    }
  }

  LAPLACE_HD bool observed(const unit_type& u, int k) const {
    if constexpr (intervals) {
      return u.zeros[k] == 0.0 && u.zeros[u.d + k] == 0.0;
    } else {
      return u.zeros[k] == 0.0;
    }
  }

  // The score of the lower end of an event and its derivatives: F(end^-) for a law with points of mass.
  template <class Dk>
  LAPLACE_HD static double lower_score(const Dk& dk, double end) {
    if constexpr (detail_copula::has_points<Dk>) {
      return distrib_normal_score(detail_copula::left_limit_law<Dk>{dk}, end);
    } else {
      return distrib_normal_score(dk, end);
    }
  }
  template <class Dk>
  LAPLACE_HD static void fill_lower_score(const Dk& dk, double end, double zk, int order, double* gk) {
    if constexpr (detail_copula::has_points<Dk>) {
      fill_score(detail_copula::left_limit_law<Dk>{dk}, end, zk, order, gk);
    } else {
      fill_score(dk, end, zk, order, gk);
    }
  }

  template <class Dk>
  LAPLACE_HD static void fill_score(const Dk& dk, double c, double zk, int order, double* gk) {
    if (order >= 1) {
      constexpr int Pk = Dk::n_params;
      const sym_tensor<Pk, 1> z1 = distrib_normal_score_d1(dk, c, zk);
      for (int i = 0; i < sym_tensor_size(Pk, 1); ++i) gk[i] = -z1[i];
      if (order >= 2) {
        const sym_tensor<Pk, 2> z2 = distrib_normal_score_d2(dk, c, zk, z1);
        double* g2 = gk + detail_block_chain::block_order_offset(Pk, 2);
        for (int i = 0; i < sym_tensor_size(Pk, 2); ++i) g2[i] = -z2[i];
        if (order >= 3) {
          const sym_tensor<Pk, 3> z3 = distrib_normal_score_d3(dk, c, zk, z1, z2);
          double* g3 = gk + detail_block_chain::block_order_offset(Pk, 3);
          for (int i = 0; i < sym_tensor_size(Pk, 3); ++i) g3[i] = -z3[i];
          if (order >= 4) {
            const sym_tensor<Pk, 4> z4 = distrib_normal_score_d4(dk, c, zk, z1, z2, z3);
            double* g4 = gk + detail_block_chain::block_order_offset(Pk, 4);
            for (int i = 0; i < sym_tensor_size(Pk, 4); ++i) g4[i] = -z4[i];
          }
        }
      }
    }
  }

  LAPLACE_HD int carve(int order, int A, double* w, unit_type& u) const {
    using detail_block_chain::carve_slice;
    const int d = law.dim();
    const int m = pdmat::packed_size(d);
    const blocks_type map{law.structure};
    const inner_kernel_type inner = inner_kernel(d, u.scaled);
    const int q = law.structure.n_params();
    const int n_row = u.scaled ? 2 : 1;
    for (int k = 0; k < d; ++k) chain_type::add_block(u, n_row, law.margin_param_count(k), order);
    map.template add<chain_type>(u, order);
    u.d = d;
    u.m = m;

    int off = 0;
    u.key = carve_slice(w, off, detail_mv_unit::lambda_key_size(q));
    u.z = carve_slice(w, off, d);
    u.fk = carve_slice(w, off, d);
    u.zeros = carve_slice(w, off, intervals ? 2 * d : d);
    u.s = carve_slice(w, off, intervals ? 2 * d + m : u.N);
    u.G_d = carve_slice(w, off, map.table_size(order));
    u.map_w = carve_slice(w, off, map.scratch_size(order));
    u.inner_w = carve_slice(w, off, inner.scratch_size(order, A));
    if (u.scaled) {
      int max_p = 0;
      for (int k = 0; k < d; ++k) {
        if (u.p[k] > max_p) max_p = u.p[k];
        u.G1[k] = carve_slice(w, off, chain_type::table_size(1, u.p[k], order));
        u.G[k] = carve_slice(w, off, chain_type::table_size(2, u.p[k], order));
      }
      u.Gb = carve_slice(w, off, chain_type::table_size(1, max_p, order));
    } else {
      for (int k = 0; k < d; ++k) {
        u.G[k] = carve_slice(w, off, chain_type::table_size(1, u.p[k], order));
        u.G1[k] = u.G[k];
      }
    }
    if (w != nullptr) map.attach(u, d, u.G_d, order);
    chain_type::carve(u, order, A, w, off);
    return off;
  }
};

}  // namespace detail_copula_unit

/**
 * \ingroup distrib_elliptical_copula
 * \brief Specialized unit-derivative kernel for `elliptical_copula_distrib<E, D...>`.
 *
 * Composes the unstructured log-Cholesky Gaussian unit kernel with the marginal
 * normal-score transformations and `pdmat::log_cholesky_map<S>`.
 *
 * \tparam E Elliptical Gaussian coupling (`mvgaussian1_distrib<S>` or `mvgaussian2_distrib<S>`).
 * \tparam D Univariate margin distribution types.
 */
template <class E, class... D>
struct mv_unit_kernel<elliptical_copula_distrib<E, D...>>
    : detail_copula_unit::gaussian_unit_kernel<elliptical_copula_distrib<E, D...>> {
  using distrib_type = elliptical_copula_distrib<E, D...>;
  LAPLACE_HD explicit mv_unit_kernel(const distrib_type& l, bool may_miss = false)
      : detail_copula_unit::gaussian_unit_kernel<distrib_type>(l, may_miss) {}
};

template <class E, class... D>
struct mv_unit_kernel<mv_censored_distrib<elliptical_copula_distrib<E, D...>>>
    : detail_copula_unit::gaussian_unit_kernel<mv_censored_distrib<elliptical_copula_distrib<E, D...>>> {
  using distrib_type = mv_censored_distrib<elliptical_copula_distrib<E, D...>>;
  LAPLACE_HD explicit mv_unit_kernel(const distrib_type& l, bool may_miss = false)
      : detail_copula_unit::gaussian_unit_kernel<distrib_type>(l, may_miss) {}
};

// The kernel of a copula, Gaussian or Student t, reads its missing components itself.
template <class E, class... D>
struct mv_unit_missing_rule<elliptical_copula_distrib<E, D...>> {
  static constexpr bool available = true;
};
template <class E, class... D>
struct mv_unit_incomplete_kernel<elliptical_copula_distrib<E, D...>> : mv_unit_kernel<elliptical_copula_distrib<E, D...>> {
  static constexpr bool admits = true;
  LAPLACE_HD mv_unit_incomplete_kernel(const elliptical_copula_distrib<E, D...>& law, bool may_miss)
      : mv_unit_kernel<elliptical_copula_distrib<E, D...>>(law, may_miss) {}
};
template <class E, class... D>
struct mv_unit_incomplete_kernel<mv_censored_distrib<elliptical_copula_distrib<E, D...>>>
    : mv_unit_kernel<mv_censored_distrib<elliptical_copula_distrib<E, D...>>> {
  static constexpr bool admits = true;
  LAPLACE_HD mv_unit_incomplete_kernel(const mv_censored_distrib<elliptical_copula_distrib<E, D...>>& law,
                                       bool may_miss)
      : mv_unit_kernel<mv_censored_distrib<elliptical_copula_distrib<E, D...>>>(law, may_miss) {}
};

}  // namespace laplace::distrib
