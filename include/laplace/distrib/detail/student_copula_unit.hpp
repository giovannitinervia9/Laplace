// Unit-level derivative kernel for the Student t copula: elliptical_copula_distrib<E, D...> with
// E = mvstudent_t1_distrib<S> (correlation matrix) or mvstudent_t2_distrib<S> (its inverse).
//
// Log-density. With the scores z_k = T_nu^-1(F_k(y_k; theta_k)), k = 0..d-1,
//   l = log t_d(z; R(eta), nu) + sum_k [log f_k(y_k; theta_k) - g(z_k, nu)],   g = log t_nu,
// where t_d and t_nu are the d-dimensional and the univariate standard Student t densities.
//
// The shared nu. The parameters are (theta_0, ..., theta_{d-1}, eta, nu), P numbers. nu enters every
// score, so the chain rule by blocks of block_chain_unit.hpp works on the longer vector
//   (theta_0, nu_0, ..., theta_{d-1}, nu_{d-1}, eta, nu_d)
// of P + d numbers, one copy of nu per component and one for t_d. With the 0/1 matrix E that copies
// the P parameters into it, gradient, Hessian and contracted orders are E'g, E'HE, E'c3, E'CE and n,
// at the matrix EME' and the directions Ex.
//
// Blocks: component k (inner parameter -z_k, outer (theta_k, nu_k)); the matrix (inner lambda =
// log_cholesky_map(eta); one block for each row of the Cholesky factor where lambda_blocks splits it,
// lambda_table.hpp); nu_d (inner nu, the identity). The tables W of component k are
// l1[k] G_k plus the derivatives of log f_k - g(z_k, nu_k): with v_a = (z_a, delta_a), delta_a = 1
// when a is nu_k and 0 otherwise, v_ab = (z_ab, 0), v_abc = (z_abc, 0) and g^(K)[...] the derivative
// of order K of g in (z, nu) contracted with K vectors,
//   (1) f_a    - g'[v_a]
//   (2) f_ab   - g'[v_ab] - g''[v_a, v_b]
//   (3) f_abc  - g'[v_abc] - g''[v_ab, v_c] (3 terms) - g'''[v_a, v_b, v_c]
//   (4) f_abcd - g'[v_abcd] - g''[v_abc, v_d] (4) - g''[v_ab, v_cd] (3) - g'''[v_ab, v_c, v_d] (6)
//              - g''''[v_a, v_b, v_c, v_d],
// f with a nu index being 0.
//
// Extreme observations. For small nu a score exceeds the double range (|z| = e^1400 at log F = -700
// with nu = 1/2) while l is moderate. Component k is therefore carried as z_k / m_k and log m_k,
// m_k = max(1, |z_k|), and the inner density is evaluated at z / m, where m = 1 when every m_k is
// at most 1e16 and m = max_k m_k otherwise; log m enters its radial part (scaled_student_radial).
// The multivariate and the univariate terms, each of size nu log m, are formed from the logarithms.
//
// Missing components (a NaN of y) as in elliptical_copula_unit.hpp: the inner kernel is that of the
// observed ones, whose scores alone enter m, and G_k, W_k and the univariate term are 0.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/detail/block_chain_unit.hpp>
#include <laplace/distrib/detail/elliptical_unit.hpp>
#include <laplace/distrib/detail/lambda_table.hpp>
#include <laplace/distrib/detail/student_t_unit.hpp>
#include <laplace/distrib/generic_normal_score.hpp>
#include <laplace/distrib/generic_student_score.hpp>
#include <laplace/distrib/multivariate_unit.hpp>
#include <laplace/distrib/multivariate_unit_missing.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/pdmat/log_cholesky_map.hpp>

#include <type_traits>

namespace laplace::distrib {

namespace detail_student_copula {

namespace ss = laplace::distrib::detail_student_score;

constexpr double log_far = 36.841361487904730944;  // log 1e16: beyond it nu / m^2 is dropped or scaled

// The radial part h(delta, nu) of the d-dimensional Student t density as a function of delta / m^2:
// H[7 i + c] = m^(2i) d^(i+c) h / d delta^i d nu^c. shape = (nu, log m), m = 1 or m > 1e16.
struct scaled_student_radial : detail_mv_unit::student_radial {
  LAPLACE_HD void init(int d, double delta, const double* shape, int order) {
    const double nu = shape[0], log_m = shape[1];
    if (log_m == 0.0) {
      detail_mv_unit::student_radial::init(d, delta, shape, order);
      return;
    }
    for (int i = 0; i < 49; ++i) H[i] = 0.0;
    double cnu[7]{};
    detail_mvstudent_t::nu_constant_dk(nu, d, order, cnu);
    const double im2 = math::exp(-2.0 * log_m), nd = delta + nu * im2;  // (nu + delta m^2) / m^2
    // h(0, c) = c_d - (nu + d) / 2 Q, Q = log(1 + delta m^2 / nu)
    double Q = 2.0 * log_m + math::log(nd) - math::log(nu), a = -1.0, b = -1.0;
    H[0] = cnu[0] - 0.5 * (nu + d) * Q;
    for (int c = 1; c <= order; ++c) {
      a *= -im2 / nd * (c > 1 ? c - 1 : 1);  // (-1)^(c-1) (c-1)! (nu + delta m^2)^-c
      b *= -1.0 / nu * (c > 1 ? c - 1 : 1);
      const double Qc = a - b;
      H[c] = cnu[c] - 0.5 * (nu + d) * Qc - 0.5 * c * Q;
      Q = Qc;
    }
    double pre = 0.5;  // -(-1)^(i-1) (i-1)! / 2 nd^-i
    for (int i = 1; i <= order; ++i) {
      pre *= -1.0 / nd * (i > 1 ? i - 1 : 1);
      H[7 * i] = pre * (nu + d);
      double f = pre / nd;  // (-1)^(c-1) (i+c-2)! / (i-1)! nd^-c m^(-2(c-1))
      for (int c = 1; i + c <= order; ++c) {
        if (c > 1) f *= -(i + c - 2) * im2 / nd;
        H[7 * i + c] = f * (c * delta + im2 * ((1.0 - i) * nu - (i + c - 1.0) * d));
      }
    }
  }
};

// The inner kernel, whose parameters are followed by log m: of a complete unit, or of the observed components.
template <bool Precision>
struct complete_unit : detail_mv_unit::elliptical_unit<Precision, scaled_student_radial> {
  template <class Law>
  LAPLACE_HD explicit complete_unit(const Law& law)
      : detail_mv_unit::elliptical_unit<Precision, scaled_student_radial>(law.dim()) {}
};
template <bool Precision>
using inner_law = std::conditional_t<Precision, mvstudent_t2_distrib<detail_mv_unit::log_chol>,
                                     mvstudent_t1_distrib<detail_mv_unit::log_chol>>;
template <bool Precision>
using inner_unit = mv_unit_incomplete_kernel<inner_law<Precision>, complete_unit<Precision>,
                                             detail_mv_unit::observed_unit_kernel<Precision, scaled_student_radial>>;

// g = log t_nu at a score
LAPLACE_HD double log_t(const ss::score_point& p, double nu) {
  if (p.log_m <= log_far) return student_t1_distrib{0.0, 1.0, nu}.logpdf(p.t);
  double C[1];
  ss::far_constant<0>(nu, C);
  return C[0] + math::log(nu) - (nu + 1.0) * p.log_m;
}

// m^(K-j) d^K g / dt^(K-j) dnu^j, j = 0..K, at t = s z <= 0 (g is even in z)
template <int K>
LAPLACE_HD math::own::mixed_partials<K> log_t_partials(const ss::score_point& p, double nu) {
  math::own::mixed_partials<K> r;
  if (p.log_m > log_far) {  // g = C(nu) + log nu - (nu + 1) log(-t)
    double C[K + 1];
    ss::far_constant<K>(nu, C);
    double f = 1.0, dl = 1.0 / nu;  // (K-1)!, d^K log nu
    for (int i = 2; i < K; ++i) f *= i;
    for (int i = 1; i < K; ++i) dl *= -i / nu;
    for (int j = 0; j <= K; ++j) r.c[j] = 0.0;
    r.c[0] = (nu + 1.0) * f;
    if constexpr (K >= 2) r.c[1] = f / (K - 1);
    r.c[K] = C[K] + dl - (K == 1 ? p.log_m : 0.0);
    return r;
  }
  const sym_tensor<3, K> l = student_t1_distrib{0.0, 1.0, nu}.template logpdf_dk<K>(p.t);
  double mi = 1.0;  // (-m)^(K-j): a derivative in the location is minus one in t
  for (int j = K; j >= 0; --j) {
    r.c[j] = mi * l[detail_student_t1::pos3(K - j, 0, j)];
    mi *= -p.m;
  }
  return r;
}

// The derivatives of log f - g(z, nu) in (theta, nu), one function per order. u1..u4 are the
// derivatives of z divided by m.
template <int Pk>
LAPLACE_HD void component_d1(const ss::score_point& p, double nu, const sym_tensor<Pk, 1>& f1,
                             const sym_tensor<Pk + 1, 1>& u1, double* w) {
  constexpr int Q = Pk + 1;
  const auto g1 = log_t_partials<1>(p, nu);
  ss::direction v[Q];
  ss::first_directions(p.s, u1, v);
  for (int a = 0; a < Q; ++a) w[a] = (a < Pk ? f1[a] : 0.0) - contract(g1, v[a]);
}

template <int Pk>
LAPLACE_HD void component_d2(const ss::score_point& p, double nu, const sym_tensor<Pk, 2>& f2,
                             const sym_tensor<Pk + 1, 1>& u1, const sym_tensor<Pk + 1, 2>& u2, double* w) {
  constexpr int Q = Pk + 1;
  const auto g1 = log_t_partials<1>(p, nu);
  const auto g2 = log_t_partials<2>(p, nu);
  ss::direction v[Q], vv[Q][Q];
  ss::first_directions(p.s, u1, v);
  ss::second_directions(p.s, u2, vv);
  int idx = 0, il = 0;  // il: the components without nu, in the order of f2
  for (int a = 0; a < Q; ++a)
    for (int b = a; b < Q; ++b, ++idx) {
      const double f = b < Pk ? f2[il++] : 0.0;
      w[idx] = f - contract(g1, vv[a][b]) - contract(g2, v[a], v[b]);
    }
}

template <int Pk>
LAPLACE_HD void component_d3(const ss::score_point& p, double nu, const sym_tensor<Pk, 3>& f3,
                             const sym_tensor<Pk + 1, 1>& u1, const sym_tensor<Pk + 1, 2>& u2,
                             const sym_tensor<Pk + 1, 3>& u3, double* w) {
  constexpr int Q = Pk + 1;
  const auto g1 = log_t_partials<1>(p, nu);
  const auto g2 = log_t_partials<2>(p, nu);
  const auto g3 = log_t_partials<3>(p, nu);
  ss::direction v[Q], vv[Q][Q];
  ss::first_directions(p.s, u1, v);
  ss::second_directions(p.s, u2, vv);
  int idx = 0, il = 0;
  for (int a = 0; a < Q; ++a)
    for (int b = a; b < Q; ++b)
      for (int c = b; c < Q; ++c, ++idx) {
        const double f = c < Pk ? f3[il++] : 0.0;
        w[idx] = f - contract(g1, ss::direction{p.s * u3[idx], 0.0}) - contract(g2, vv[a][b], v[c]) -
                 contract(g2, vv[a][c], v[b]) - contract(g2, vv[b][c], v[a]) - contract(g3, v[a], v[b], v[c]);
      }
}

template <int Pk>
LAPLACE_HD void component_d4(const ss::score_point& p, double nu, const sym_tensor<Pk, 4>& f4,
                             const sym_tensor<Pk + 1, 1>& u1, const sym_tensor<Pk + 1, 2>& u2,
                             const sym_tensor<Pk + 1, 3>& u3, const sym_tensor<Pk + 1, 4>& u4, double* w) {
  constexpr int Q = Pk + 1;
  const auto g1 = log_t_partials<1>(p, nu);
  const auto g2 = log_t_partials<2>(p, nu);
  const auto g3 = log_t_partials<3>(p, nu);
  const auto g4 = log_t_partials<4>(p, nu);
  ss::direction v[Q], vv[Q][Q];
  ss::first_directions(p.s, u1, v);
  ss::second_directions(p.s, u2, vv);
  const auto vvv = [&](int a, int b, int c) { return ss::third_direction(p.s, u3, a, b, c); };
  int idx = 0, il = 0;
  for (int a = 0; a < Q; ++a)
    for (int b = a; b < Q; ++b)
      for (int c = b; c < Q; ++c)
        for (int e = c; e < Q; ++e, ++idx) {
          const double f = e < Pk ? f4[il++] : 0.0;
          const double r2 = contract(g2, vvv(a, b, c), v[e]) + contract(g2, vvv(a, b, e), v[c]) +
                            contract(g2, vvv(a, c, e), v[b]) + contract(g2, vvv(b, c, e), v[a]) +
                            contract(g2, vv[a][b], vv[c][e]) + contract(g2, vv[a][c], vv[b][e]) +
                            contract(g2, vv[a][e], vv[b][c]);
          const double r3 = contract(g3, vv[a][b], v[c], v[e]) + contract(g3, vv[a][c], v[b], v[e]) +
                            contract(g3, vv[a][e], v[b], v[c]) + contract(g3, vv[b][c], v[a], v[e]) +
                            contract(g3, vv[b][e], v[a], v[c]) + contract(g3, vv[c][e], v[a], v[b]);
          w[idx] = f - contract(g1, ss::direction{p.s * u4[idx], 0.0}) - r2 - r3 -
                   contract(g4, v[a], v[b], v[c], v[e]);
        }
}

}  // namespace detail_student_copula

/**
 * \ingroup distrib_elliptical_copula
 * \brief Specialized unit-derivative kernel for the Student t copula.
 *
 * Composes the unstructured log-Cholesky Student t unit kernel with the Student scores of the
 * components, \f$z_k = T_\nu^{-1}(F_k(y_k; \theta_k))\f$, and `pdmat::log_cholesky_map<S>`. The
 * parameters are \f$(\theta_0, \dots, \theta_{d-1}, \eta, \nu)\f$. Values and derivatives are formed
 * from \f$\log |z_k|\f$ where a score is large, so they stay finite where the score exceeds the
 * double range. A unit with an observation at or beyond the end of the support of its law, or whose
 * \f$\log F_k\f$ or \f$\log f_k\f$ is not finite, has value \f$-\infty\f$ and NaN derivatives.
 *
 * \tparam E `mvstudent_t1_distrib<S>` or `mvstudent_t2_distrib<S>`.
 * \tparam D Univariate continuous margin distribution types.
 */
template <class E, class... D>
  requires detail_copula::student_part<E>
struct mv_unit_kernel<elliptical_copula_distrib<E, D...>>
    : detail_block_chain::block_chain_unit<
          detail_student_copula::inner_unit<detail_copula::elliptical_part<E>::precision>,
          elliptical_copula_distrib<E, D...>::max_dim + 1 +
              detail_mv_unit::lambda_blocks<typename detail_copula::elliptical_part<E>::structure_type>::capacity(
                  elliptical_copula_distrib<E, D...>::max_dim)> {
  using distrib_type = elliptical_copula_distrib<E, D...>;
  using structure_type = typename detail_copula::elliptical_part<E>::structure_type;
  using inner_kernel_type = detail_student_copula::inner_unit<detail_copula::elliptical_part<E>::precision>;
  static constexpr int max_dim = distrib_type::max_dim;
  using blocks_type = detail_mv_unit::lambda_blocks<structure_type>;
  using chain_type =
      detail_block_chain::block_chain_unit<inner_kernel_type, max_dim + 1 + blocks_type::capacity(max_dim)>;
  using score_point = detail_student_score::score_point;

  /// Whether `prepare()` can keep the table of the matrix between units.
  static constexpr bool keeps_table = true;

  /// Underlying copula distribution.
  distrib_type law;
  /// Whether a response may hold a NaN, which is then a missing component.
  bool missing;

  /// Per-unit prepared state referencing caller-owned inputs and workspace.
  struct unit_type : chain_type::unit_type {
    const double* y = nullptr;
    int d = 0;
    double nu = 0.0;

    double* fk = nullptr;
    double* gk = nullptr;
    /// Scores of the components, with their scales.
    score_point score[max_dim] = {};
    /// Scale of each score over the common one, \f$m_k / m\f$.
    double* ratio = nullptr;
    double* zeros = nullptr;
    double* s = nullptr;
    double* G_d = nullptr;
    /// Parameters at which `G_d` was filled.
    double* key = nullptr;
    double* map_w = nullptr;
    double* inner_w = nullptr;

    // the outputs and inputs of the chain rule on the longer parameter vector
    double* long_1 = nullptr;
    double* long_2 = nullptr;
    double* long_M = nullptr;
    double* long_xi = nullptr;
    double* long_C = nullptr;
  };

  /**
   * \brief Construct the kernel from a copula distribution instance.
   * \param l Copula distribution.
   * \param may_miss Whether a response may hold a NaN: the unit is then the log-density of its observed components.
   * With `false` a NaN gives the value \f$-\infty\f$.
   */
  LAPLACE_HD explicit mv_unit_kernel(const distrib_type& l, bool may_miss = false) : law(l), missing(may_miss) {}

  /// Total number of scalar parameters \f$P = \sum_k p_k + q + 1\f$.
  LAPLACE_HD int param_size() const { return law.param_size(0); }

  /// Number of workspace `double`s required by `prepare()`.
  LAPLACE_HD int scratch_size(int order, int A) const {
    unit_type u{};
    return carve(order, A, nullptr, u);
  }

  /**
   * \brief Prepare per-unit state in caller workspace `w`.
   * \param y Observation vector of length `law.dim()`.
   * \param par Parameter vector \f$(\theta_0, \dots, \theta_{d-1}, \eta, \nu)\f$ of length `param_size()`.
   * \param order Highest derivative order to be evaluated (\f$0 \le \text{order} \le 4\f$).
   * \param A Number of directions \f$A \ge 0\f$.
   * \param w Caller workspace of at least `scratch_size(order, A)` doubles.
   * \param reuse Whether `w` still holds the workspace of an earlier call with the same `order` and `A`, or has 0 as
   * its first number: the derivatives of the matrix are then computed again only when \f$\eta\f$ changed.
   * \return Prepared `unit_type` valid while `y`, `par`, and `w` remain alive.
   */
  LAPLACE_HD unit_type prepare(const double* y, const double* par, int order, int A, double* w,
                               bool reuse = false) const {
    unit_type u{};
    carve(order, A, w, u);
    u.y = y;
    const int d = u.d;
    const double nu = u.nu = par[param_size() - 1];
    const blocks_type map{law.structure};
    detail_mv_unit::fill_lambda_table(map, par + (u.o[d] - d), order, u.key, u.G_d, u.map_w, reuse);

    double log_m = 0.0;  // of the common scale
    u.valid = nu > 0.0 && nu < distrib_infinity;
    for (int k = 0; k < d && u.valid; ++k) {
      const double yk = y[k];
      if (is_missing(u, k)) continue;
      law.prototypes.visit(law.margin[k], [&](const auto& proto) {
        const auto dk = detail_copula::make_law(proto, par + (u.o[k] - k));
        const double fk = dk.logpdf(yk);
        if (!(yk > dk.support_lower()) || !(yk < dk.support_upper()) || !(fk > -distrib_infinity) ||
            !(fk < distrib_infinity)) {
          u.valid = false;
          return;
        }
        u.fk[k] = fk;
        u.score[k] = detail_student_score::solve(dk, yk, nu);
      });
      if (u.valid) u.valid = u.score[k].log_m < distrib_infinity;
      if (u.valid && u.score[k].log_m > log_m) log_m = u.score[k].log_m;
    }
    if (!u.valid) return u;
    if (log_m <= detail_student_copula::log_far) log_m = 0.0;

    for (int k = 0; k < d; ++k) {
      if (is_missing(u, k)) {
        u.zeros[k] = y[k];
        u.fk[k] = u.gk[k] = u.ratio[k] = u.s[k] = 0.0;
        if (order < 1) continue;
        double* Wk = this->W_ptr(u, k, 1);
        for (int i = 0; i < chain_type::table_size(1, u.p[k], order); ++i) u.G[k][i] = Wk[i] = 0.0;
        continue;
      }
      const score_point& p = u.score[k];
      u.zeros[k] = 0.0;
      u.gk[k] = detail_student_copula::log_t(p, nu);
      u.ratio[k] = log_m == 0.0 ? p.m : math::exp(p.log_m - log_m);
      // -z_k / m; t / m_k = -1 when m_k > 1
      u.s[k] = log_m == 0.0 ? -p.s * p.t : (p.log_m > 0.0 ? p.s * u.ratio[k] : -p.s * p.t * u.ratio[k]);
      if (order >= 1) fill_component(u, k, y[k], par + (u.o[k] - k), order);
    }
    for (int i = 0; i < pdmat::packed_size(d); ++i) u.s[d + i] = u.G_d[i];
    u.s[u.N - 1] = nu;
    u.s[u.N] = log_m;
    for (int i = 0; i < order; ++i) u.G[u.B - 1][i] = i == 0 ? 1.0 : 0.0;

    const inner_kernel_type inner = inner_kernel(d);
    u.inner = inner.prepare(u.zeros, u.s, order, A, u.inner_w);
    if (order >= 1) {
      inner.d1(u.inner, u.l1);
      for (int k = 0; k < d; ++k) {
        const int n_tab = chain_type::table_size(1, u.p[k], order);
        double* Wk = this->W_ptr(u, k, 1);
        for (int i = 0; i < n_tab; ++i) Wk[i] += u.l1[k] * u.G[k][i];
      }
      for (int b = d; b < u.B; ++b) this->fill_W(u, b);
    }
    if (order >= 2) inner.d2(u.inner, u.l2);
    return u;
  }

  /// Evaluate the copula log-density \f$\ell(y; \mathrm{par})\f$.
  LAPLACE_HD double value(const unit_type& u) const {
    if (!u.valid) return -distrib_infinity;
    double s = inner_kernel(u.d).value(u.inner);
    for (int k = 0; k < u.d; ++k) s += u.fk[k] - u.gk[k];
    return s;
  }

  /// \f$\partial \ell / \partial y_k - \partial \log f_k / \partial y_k\f$, from a unit prepared at order 1 or more.
  LAPLACE_HD double score_slope(const unit_type& u, int k) const {
    const score_point& p = u.score[k];
    const double dg = p.s * detail_student_copula::log_t_partials<1>(p, u.nu).c[0];  // m_k dg/dz_k
    return -(dg + u.l1[k] * u.ratio[k]) * math::exp(u.fk[k] - u.gk[k] - p.log_m);
  }

  /// Evaluate the first derivative vector of length \f$P\f$.
  LAPLACE_HD void d1(const unit_type& u, double* g) const {
    if (!u.valid) {
      detail_block_chain::fill_nan(g, param_size());
      return;
    }
    chain_type::d1(u, u.long_1);
    fold(u, u.long_1, g);
  }

  /// Evaluate the full symmetric Hessian (\f$P \times P\f$, row-major).
  LAPLACE_HD void d2(const unit_type& u, double* H) const {
    if (!u.valid) {
      detail_block_chain::fill_nan(H, param_size() * param_size());
      return;
    }
    chain_type::d2(u, u.long_2);
    fold_matrix(u, u.long_2, H);
  }

  /// Attach the \f$A\f$ outer contraction directions \f$\xi_0, \dots, \xi_{A-1}\f$ (\f$A \times P\f$, row-major).
  LAPLACE_HD void set_directions(unit_type& u, const double* xi) const {
    if (u.A <= 0 || u.order < 3 || !u.valid) return;
    const int P = param_size();
    for (int a = 0; a < u.A; ++a)
      for (int b = 0; b < u.B; ++b)
        for (int p = 0; p < u.p[b]; ++p) u.long_xi[a * u.P + u.o[b] + p] = xi[a * P + position(u, b, p)];
    chain_type::set_directions(inner_kernel(u.d), u, u.long_xi);
  }

  /// Evaluate contracted third derivatives `c3` (length \f$P\f$) and `C` (\f$A \times P \times P\f$).
  LAPLACE_HD void d3_contracted(const unit_type& u, const double* M, double* c3, double* C) const {
    const int P = param_size();
    if (!u.valid) {
      detail_block_chain::fill_nan(c3, P);
      if (u.A > 0 && C != nullptr) detail_block_chain::fill_nan(C, u.A * P * P);
      return;
    }
    for (int b = 0; b < u.B; ++b)
      for (int p = 0; p < u.p[b]; ++p)
        for (int c = 0; c < u.B; ++c)
          for (int q = 0; q < u.p[c]; ++q)
            u.long_M[(u.o[b] + p) * u.P + u.o[c] + q] = M[position(u, b, p) * P + position(u, c, q)];
    chain_type::d3_contracted(inner_kernel(u.d), u, u.long_M, u.long_1, u.long_C);
    fold(u, u.long_1, c3);
    for (int a = 0; a < u.A; ++a) fold_matrix(u, u.long_C + a * u.P * u.P, C + a * P * P);
  }

  /**
   * \brief Evaluate contracted fourth derivatives \f$n_{ab}\f$ for \f$0 \le a \le b < A\f$.
   *
   * Precondition: must be called after `d3_contracted()` with the same matrix `M`, whose
   * intermediate products are reused from `u`.
   */
  LAPLACE_HD void d4_contracted(const unit_type& u, const double* M, double* n) const {
    (void)M;
    chain_type::d4_contracted(inner_kernel(u.d), u, u.long_M, n);
  }

 private:
  LAPLACE_HD inner_kernel_type inner_kernel(int d) const {
    return inner_kernel_type(detail_student_copula::inner_law<distrib_type::precision>{detail_mv_unit::log_chol{d}},
                             missing);
  }

  LAPLACE_HD bool is_missing(const unit_type& u, int k) const { return missing && u.y[k] != u.y[k]; }

  // the parameter that entry p of block b of the longer vector copies
  LAPLACE_HD int position(const unit_type& u, int b, int p) const {
    if (b < u.d && p < u.p[b] - 1) return u.o[b] - b + p;
    if (b >= u.d && b < u.B - 1) return u.o[b] - u.d + p;
    return u.P - u.d - 1;  // nu
  }

  LAPLACE_HD void fold(const unit_type& u, const double* from, double* to) const {
    for (int i = 0; i < u.P - u.d; ++i) to[i] = 0.0;
    for (int b = 0; b < u.B; ++b)
      for (int p = 0; p < u.p[b]; ++p) to[position(u, b, p)] += from[u.o[b] + p];
  }

  LAPLACE_HD void fold_matrix(const unit_type& u, const double* from, double* to) const {
    const int P = u.P - u.d;
    for (int i = 0; i < P * P; ++i) to[i] = 0.0;
    for (int b = 0; b < u.B; ++b)
      for (int p = 0; p < u.p[b]; ++p) {
        const double* row = from + (u.o[b] + p) * u.P;
        double* out = to + position(u, b, p) * P;
        for (int c = 0; c < u.B; ++c)
          for (int q = 0; q < u.p[c]; ++q) out[position(u, c, q)] += row[u.o[c] + q];
      }
  }

  // G_k and, in W_k, the derivatives of log f_k - g(z_k, nu)
  LAPLACE_HD void fill_component(const unit_type& u, int k, double y, const double* theta, int order) const {
    using namespace detail_student_copula;
    law.prototypes.visit(law.margin[k], [&](const auto& proto) {
      using Dk = std::remove_cvref_t<decltype(proto)>;
      constexpr int Pk = Dk::n_params, Q = Pk + 1;
      const Dk dk = detail_copula::make_law(proto, theta);
      const score_point& p = u.score[k];
      const double r = -u.ratio[k];
      const auto store = [&](const double* a, int K, int n) {
        double* g = u.G[k] + detail_block_chain::block_order_offset(Q, K);
        for (int i = 0; i < n; ++i) g[i] = r * a[i];
      };
      const auto u1 = ss::scaled_d1(dk, y, u.nu, p);
      store(u1.v, 1, sym_tensor_size(Q, 1));
      component_d1<Pk>(p, u.nu, detail_normal_score::eval_logpdf_dy_dk<0, 1>(dk, y), u1, this->W_ptr(u, k, 1));
      if (order < 2) return;
      const auto u2 = ss::scaled_d2(dk, y, u.nu, p, u1);
      store(u2.v, 2, sym_tensor_size(Q, 2));
      component_d2<Pk>(p, u.nu, detail_normal_score::eval_logpdf_dy_dk<0, 2>(dk, y), u1, u2, this->W_ptr(u, k, 2));
      if (order < 3) return;
      const auto u3 = ss::scaled_d3(dk, y, u.nu, p, u1, u2);
      store(u3.v, 3, sym_tensor_size(Q, 3));
      component_d3<Pk>(p, u.nu, detail_normal_score::eval_logpdf_dy_dk<0, 3>(dk, y), u1, u2, u3,
                       this->W_ptr(u, k, 3));
      if (order < 4) return;
      const auto u4 = ss::scaled_d4(dk, y, u.nu, p, u1, u2, u3);
      store(u4.v, 4, sym_tensor_size(Q, 4));
      component_d4<Pk>(p, u.nu, detail_normal_score::eval_logpdf_dy_dk<0, 4>(dk, y), u1, u2, u3, u4,
                       this->W_ptr(u, k, 4));
    });
  }

  LAPLACE_HD int carve(int order, int A, double* w, unit_type& u) const {
    using detail_block_chain::carve_slice;
    const int d = law.dim();
    const int q = law.structure.n_params();
    const blocks_type map{law.structure};
    for (int k = 0; k < d; ++k) chain_type::add_block(u, 1, law.margin_param_count(k) + 1, order);
    map.template add<chain_type>(u, order);
    chain_type::add_block(u, 1, 1, order);
    u.d = d;

    int off = 0;
    u.key = carve_slice(w, off, detail_mv_unit::lambda_key_size(q));
    u.fk = carve_slice(w, off, d);
    u.gk = carve_slice(w, off, d);
    u.ratio = carve_slice(w, off, d);
    u.zeros = carve_slice(w, off, d);
    u.s = carve_slice(w, off, u.N + 1);
    u.G_d = carve_slice(w, off, map.table_size(order));
    u.map_w = carve_slice(w, off, map.scratch_size(order));
    u.inner_w = carve_slice(w, off, inner_kernel(d).scratch_size(order, A));
    for (int k = 0; k < d; ++k) u.G[k] = carve_slice(w, off, chain_type::table_size(1, u.p[k], order));
    if (w != nullptr) map.attach(u, d, u.G_d, order);
    u.G[u.B - 1] = carve_slice(w, off, chain_type::table_size(1, 1, order));
    if (order >= 1) u.long_1 = carve_slice(w, off, u.P);
    if (order >= 2) u.long_2 = carve_slice(w, off, u.P * u.P);
    if (order >= 3) {
      u.long_M = carve_slice(w, off, u.P * u.P);
      u.long_xi = carve_slice(w, off, A * u.P);
      u.long_C = carve_slice(w, off, A * u.P * u.P);
    }
    chain_type::carve(u, order, A, w, off);
    return off;
  }
};

}  // namespace laplace::distrib
