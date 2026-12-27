// Student score z(y; theta, nu) = T_nu^-1(F(y; theta)) of a continuous distribution and its
// derivatives of orders 1 to 4 in (theta, nu), nu > 0 the degrees of freedom of the standard
// Student t distribution function T_nu (laplace::distrib).
//
// Let l = log F(y; theta) and s = +1 when z <= 0, and l = log(1 - F(y; theta)) and s = -1 when
// z > 0. With t = s z <= 0 the score solves A(t, nu) = l, A(t, nu) = log T_nu(t). The index of a
// derivative runs over the P parameters theta and, last, nu. Write delta_a = 1 when a is nu and 0
// otherwise, v_a = (t_a, delta_a), v_ab = (t_ab, 0), v_abc = (t_abc, 0), and A^(K)[v, ...] for the
// derivative of order K of A in (t, nu) contracted with K vectors. Then, with A_1 = dA/dt and
// every derivative of l that has a nu index equal to 0,
//   t_a    = (l_a - A_nu delta_a) / A_1
//   t_ab   = (l_ab - A''[v_a, v_b]) / A_1
//   t_abc  = (l_abc - A''[v_ab, v_c] (3 terms) - A'''[v_a, v_b, v_c]) / A_1
//   t_abcd = (l_abcd - A''[v_abc, v_d] (4) - A''[v_ab, v_cd] (3) - A'''[v_ab, v_c, v_d] (6)
//             - A''''[v_a, v_b, v_c, v_d]) / A_1,
// and z_a = s t_a, z_ab = s t_ab, ...
//
// Scaling. In the power tail |t| exceeds 1e76 at log F = -700 with nu = 4, and the fourth
// derivative of A in t falls below the double range. The formulas are therefore evaluated in
// t / m with m = max(1, |t|): they read m^i d^(i+j) A / dt^i dnu^j and t_a / m, both moderate.
//
// Far tail. For t -> -inf, log T_nu(t) = C(nu) - nu log(-t) + O(nu^2 / t^2),
//   C(nu) = c(nu) + (nu - 1)/2 log nu,   c(nu) = log t_nu(0).
// Beyond max(1, nu) far_value the score is -exp((C(nu) - l) / nu), and beyond far_partials the
// derivatives of A are those of this expression; the term left out is below one rounding. These two
// expressions need only log(-t), so the point and the scaled derivatives z_a / m stay finite where the
// score itself exceeds the double range (functions scaled_d1() to scaled_d4()).
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/generic_cdf.hpp>
#include <laplace/distrib/generic_normal_score.hpp>
#include <laplace/distrib/generic_quantile.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/math/student.hpp>

namespace laplace::distrib {

namespace detail_student_score {

constexpr double log_half = -0.69314718055994530942;
constexpr double log_far_value = 23.0;  // e^23 = 9.7e9
constexpr double far_partials = 1e50;

// C(nu) and its derivatives of order 1 to K
template <int K>
LAPLACE_HD void far_constant(double nu, double* C) {
  math::own::detail_st::cpoly(nu, K, C);  // c^(j) / j!
  const double r = 1.0 / nu, ln = math::log(nu);
  C[0] += 0.5 * (nu - 1.0) * ln;
  if constexpr (K >= 1) C[1] += 0.5 * (ln + 1.0 - r);
  if constexpr (K >= 2) C[2] = 2.0 * C[2] + 0.5 * r * (1.0 + r);
  if constexpr (K >= 3) C[3] = 6.0 * C[3] - r * r * (0.5 + r);
  if constexpr (K >= 4) C[4] = 24.0 * C[4] + r * r * r * (1.0 + 3.0 * r);
}

// t <= 0 with log T_nu(t) = l, l <= -log 2; log_m = log max(1, |t|), finite also where t is not
LAPLACE_HD double lower_quantile(double l, double nu, double& log_m) {
  if (!(nu > 0.0) || !(nu < distrib_infinity)) return log_m = math::detail::quiet_nan();
  double C[1];
  far_constant<0>(nu, C);
  const double w = (C[0] - l) / nu;
  if (w > log_far_value + math::log(Kokkos::fmax(1.0, nu))) {
    log_m = w;
    return -math::exp(w);
  }
  const double t = distrib_quantile_from_log(student_t1_distrib{0.0, 1.0, nu}, l);
  log_m = t < -1.0 ? math::log(-t) : 0.0;
  return t;
}

// m^(K - j) d^K A / dt^(K - j) dnu^j, j = 0..K, at t <= 0, with m = max(1, |t|) and log_m = log m
template <int K>
LAPLACE_HD math::own::mixed_partials<K> scaled_partials(double t, double nu, double m, double log_m) {
  math::own::mixed_partials<K> r;
  if (m > far_partials) {
    double C[K + 1];
    far_constant<K>(nu, C);
    double f = 1.0;  // (K - 1)!
    for (int i = 2; i < K; ++i) f *= i;
    for (int j = 0; j <= K; ++j) r.c[j] = 0.0;
    r.c[0] = nu * f;
    if constexpr (K >= 2) r.c[1] = f / (K - 1);
    r.c[K] = K == 1 ? C[1] - log_m : C[K];
    return r;
  }
  if constexpr (K == 1) r = math::log_student_cdf_d1(t, nu);
  if constexpr (K == 2) r = math::log_student_cdf_d2(t, nu);
  if constexpr (K == 3) r = math::log_student_cdf_d3(t, nu);
  if constexpr (K == 4) r = math::log_student_cdf_d4(t, nu);
  double mi = 1.0;
  for (int j = K - 1; j >= 0; --j) r.c[j] *= (mi *= m);
  return r;
}

// a direction in (t / m, nu)
struct direction {
  double t, nu;
};

// A^(K)[v_1, ..., v_K]: the product of the polynomials (v.t + v.nu e) gives the weight of c[j] as
// its coefficient of e^j
template <class... V>
LAPLACE_HD double contract(const math::own::mixed_partials<static_cast<int>(sizeof...(V))>& A, const V&... v) {
  constexpr int K = sizeof...(V);
  const direction u[K] = {v...};
  double w[K + 1] = {1.0};
  for (int k = 0; k < K; ++k) {
    w[k + 1] = w[k] * u[k].nu;
    for (int j = k; j > 0; --j) w[j] = w[j] * u[k].t + w[j - 1] * u[k].nu;
    w[0] *= u[k].t;
  }
  double r = 0.0;
  for (int j = 0; j <= K; ++j) r += w[j] * A.c[j];
  return r;
}

// The score as t = s z <= 0 on the smaller tail, with its scale m = max(1, |t|). Where |t| exceeds
// the double range t and m are infinite and log_m is not.
struct score_point {
  bool lower;
  double s, t, m, log_m;
};

LAPLACE_HD score_point point_at(double z) {
  score_point p{z <= 0.0, z <= 0.0 ? 1.0 : -1.0, -Kokkos::fabs(z), Kokkos::fmax(1.0, Kokkos::fabs(z)), 0.0};
  if (p.m > 1.0) p.log_m = math::log(p.m);
  return p;
}

// y inside the support of d
template <class D>
LAPLACE_HD score_point solve(const D& d, double y, double nu) {
  score_point p{true, 1.0, 0.0, 1.0, 0.0};
  double l = detail_normal_score::score_log_tail(d, y, false);
  if (!(l <= log_half)) {
    p.lower = false;
    p.s = -1.0;
    l = detail_normal_score::score_log_tail(d, y, true);
  }
  p.t = lower_quantile(l, nu, p.log_m);
  p.m = Kokkos::fmax(1.0, -p.t);
  return p;
}

template <int K, class D>
LAPLACE_HD sym_tensor<D::n_params, K> log_tail_dk(const D& d, double y, bool lower) {
  return detail_normal_score::score_log_tail_dk<K>(d, y, !lower);
}

// the directions v_a and v_ab from the scaled derivatives u_a = z_a / m and u_ab = z_ab / m
template <int Q>
LAPLACE_HD void first_directions(double s, const sym_tensor<Q, 1>& u1, direction (&v)[Q]) {
  for (int a = 0; a < Q; ++a) v[a] = {s * u1[a], a == Q - 1 ? 1.0 : 0.0};
}
template <int Q>
LAPLACE_HD void second_directions(double s, const sym_tensor<Q, 2>& u2, direction (&v)[Q][Q]) {
  int k = 0;
  for (int a = 0; a < Q; ++a)
    for (int b = a; b < Q; ++b, ++k) v[a][b] = v[b][a] = {s * u2[k], 0.0};
}
template <int Q>
LAPLACE_HD direction third_direction(double s, const sym_tensor<Q, 3>& u3, int a, int b, int c) {  // a <= b <= c
  const int i[3] = {a, b, c};
  return {s * u3[sym_tensor_position<Q, 3>(i)], 0.0};
}

// z_a / m
template <class D>
LAPLACE_HD sym_tensor<D::n_params + 1, 1> scaled_d1(const D& d, double y, double nu, const score_point& p) {
  constexpr int P = D::n_params;
  const auto A1 = scaled_partials<1>(p.t, nu, p.m, p.log_m);
  const sym_tensor<P, 1> l1 = log_tail_dk<1>(d, y, p.lower);
  const double f = p.s / A1.c[0];
  sym_tensor<P + 1, 1> out;
  for (int a = 0; a < P; ++a) out[a] = f * l1[a];
  out[P] = -f * A1.c[1];
  return out;
}

// z_ab / m
template <class D>
LAPLACE_HD sym_tensor<D::n_params + 1, 2> scaled_d2(const D& d, double y, double nu, const score_point& p,
                                                    const sym_tensor<D::n_params + 1, 1>& u1) {
  constexpr int P = D::n_params, Q = P + 1;
  const auto A1 = scaled_partials<1>(p.t, nu, p.m, p.log_m);
  const auto A2 = scaled_partials<2>(p.t, nu, p.m, p.log_m);
  const sym_tensor<P, 2> l2 = log_tail_dk<2>(d, y, p.lower);
  direction v[Q];
  first_directions(p.s, u1, v);
  const double f = p.s / A1.c[0];
  sym_tensor<Q, 2> out;
  int idx = 0, il = 0;  // il: the components without nu, in the order of l2
  for (int a = 0; a < Q; ++a)
    for (int b = a; b < Q; ++b, ++idx) {
      const double l = b < P ? l2[il++] : 0.0;
      out[idx] = f * (l - contract(A2, v[a], v[b]));
    }
  return out;
}

// z_abc / m
template <class D>
LAPLACE_HD sym_tensor<D::n_params + 1, 3> scaled_d3(const D& d, double y, double nu, const score_point& p,
                                                    const sym_tensor<D::n_params + 1, 1>& u1,
                                                    const sym_tensor<D::n_params + 1, 2>& u2) {
  constexpr int P = D::n_params, Q = P + 1;
  const auto A1 = scaled_partials<1>(p.t, nu, p.m, p.log_m);
  const auto A2 = scaled_partials<2>(p.t, nu, p.m, p.log_m);
  const auto A3 = scaled_partials<3>(p.t, nu, p.m, p.log_m);
  const sym_tensor<P, 3> l3 = log_tail_dk<3>(d, y, p.lower);
  direction v[Q], vv[Q][Q];
  first_directions(p.s, u1, v);
  second_directions(p.s, u2, vv);
  const double f = p.s / A1.c[0];
  sym_tensor<Q, 3> out;
  int idx = 0, il = 0;
  for (int a = 0; a < Q; ++a)
    for (int b = a; b < Q; ++b)
      for (int c = b; c < Q; ++c, ++idx) {
        const double l = c < P ? l3[il++] : 0.0;
        out[idx] = f * (l - contract(A2, vv[a][b], v[c]) - contract(A2, vv[a][c], v[b]) -
                        contract(A2, vv[b][c], v[a]) - contract(A3, v[a], v[b], v[c]));
      }
  return out;
}

// z_abcd / m
template <class D>
LAPLACE_HD sym_tensor<D::n_params + 1, 4> scaled_d4(const D& d, double y, double nu, const score_point& p,
                                                    const sym_tensor<D::n_params + 1, 1>& u1,
                                                    const sym_tensor<D::n_params + 1, 2>& u2,
                                                    const sym_tensor<D::n_params + 1, 3>& u3) {
  constexpr int P = D::n_params, Q = P + 1;
  const auto A1 = scaled_partials<1>(p.t, nu, p.m, p.log_m);
  const auto A2 = scaled_partials<2>(p.t, nu, p.m, p.log_m);
  const auto A3 = scaled_partials<3>(p.t, nu, p.m, p.log_m);
  const auto A4 = scaled_partials<4>(p.t, nu, p.m, p.log_m);
  const sym_tensor<P, 4> l4 = log_tail_dk<4>(d, y, p.lower);
  direction v[Q], vv[Q][Q];
  first_directions(p.s, u1, v);
  second_directions(p.s, u2, vv);
  const auto vvv = [&](int a, int b, int c) { return third_direction(p.s, u3, a, b, c); };
  const double f = p.s / A1.c[0];
  sym_tensor<Q, 4> out;
  int idx = 0, il = 0;
  for (int a = 0; a < Q; ++a)
    for (int b = a; b < Q; ++b)
      for (int c = b; c < Q; ++c)
        for (int e = c; e < Q; ++e, ++idx) {
          const double l = e < P ? l4[il++] : 0.0;
          const double r2 = contract(A2, vvv(a, b, c), v[e]) + contract(A2, vvv(a, b, e), v[c]) +
                            contract(A2, vvv(a, c, e), v[b]) + contract(A2, vvv(b, c, e), v[a]) +
                            contract(A2, vv[a][b], vv[c][e]) + contract(A2, vv[a][c], vv[b][e]) +
                            contract(A2, vv[a][e], vv[b][c]);
          const double r3 = contract(A3, vv[a][b], v[c], v[e]) + contract(A3, vv[a][c], v[b], v[e]) +
                            contract(A3, vv[a][e], v[b], v[c]) + contract(A3, vv[b][c], v[a], v[e]) +
                            contract(A3, vv[b][e], v[a], v[c]) + contract(A3, vv[c][e], v[a], v[b]);
          out[idx] = f * (l - r2 - r3 - contract(A4, v[a], v[b], v[c], v[e]));
        }
  return out;
}

template <int Q, int K>
LAPLACE_HD sym_tensor<Q, K> times(const sym_tensor<Q, K>& a, double f) {
  sym_tensor<Q, K> r;
  for (int i = 0; i < sym_tensor_size(Q, K); ++i) r[i] = a[i] * f;
  return r;
}

}  // namespace detail_student_score

/**
 * \ingroup distrib_student_score
 * \brief Student score \f$z = T_\nu^{-1}(F(y; \theta))\f$ of a continuous distribution.
 *
 * Solves \f$\log T_\nu(z) = \log F(y; \theta)\f$ when \f$\log F(y; \theta) \le -\log 2\f$ and
 * \f$\log T_\nu(-z) = \log(1 - F(y; \theta))\f$ otherwise, so the quantile is always computed on the
 * smaller tail.
 *
 * \tparam D Continuous distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \param nu Degrees of freedom \f$\nu > 0\f$, finite.
 * \return The score \f$z\f$: \f$-\infty\f$ at and below `d.support_lower()`, \f$+\infty\f$ at and above
 *         `d.support_upper()`, infinite also where \f$|z|\f$ exceeds the double range, quiet NaN for a NaN
 *         \p y or a \p nu outside \f$(0, \infty)\f$.
 */
template <class D>
LAPLACE_HD double distrib_student_score(const D& d, double y, double nu) {
  static_assert(D::kind == distrib_kind::continuous, "distrib_student_score requires a continuous distribution");
  if (y != y) return y;
  if (!(nu > 0.0) || !(nu < distrib_infinity)) return math::detail::quiet_nan();
  if (y <= d.support_lower()) return -distrib_infinity;
  if (y >= d.support_upper()) return distrib_infinity;
  const detail_student_score::score_point p = detail_student_score::solve(d, y, nu);
  return p.s * p.t;
}

/**
 * \ingroup distrib_student_score
 * \brief First derivatives of the Student score in \f$(\theta, \nu)\f$.
 *
 * \tparam D Continuous distribution type.
 * \param d Distribution object.
 * \param y Evaluation point, inside the support of \p d.
 * \param nu Degrees of freedom \f$\nu > 0\f$.
 * \param z Student score \f$z = T_\nu^{-1}(F(y; \theta))\f$, finite.
 * \return Packed symmetric tensor of order 1 over the \f$P\f$ parameters of \p d followed by \f$\nu\f$.
 */
template <class D>
LAPLACE_HD sym_tensor<D::n_params + 1, 1> distrib_student_score_d1(const D& d, double y, double nu, double z) {
  static_assert(D::kind == distrib_kind::continuous, "distrib_student_score_d1 requires a continuous distribution");
  const detail_student_score::score_point p = detail_student_score::point_at(z);
  return detail_student_score::times(detail_student_score::scaled_d1(d, y, nu, p), p.m);
}

/**
 * \ingroup distrib_student_score
 * \brief Second derivatives of the Student score in \f$(\theta, \nu)\f$.
 *
 * \tparam D Continuous distribution type.
 * \param d Distribution object.
 * \param y Evaluation point, inside the support of \p d.
 * \param nu Degrees of freedom \f$\nu > 0\f$.
 * \param z Student score, finite.
 * \param z1 First derivatives of the score.
 * \return Packed symmetric tensor of order 2 over the \f$P\f$ parameters of \p d followed by \f$\nu\f$.
 */
template <class D>
LAPLACE_HD sym_tensor<D::n_params + 1, 2> distrib_student_score_d2(const D& d, double y, double nu, double z,
                                                                   const sym_tensor<D::n_params + 1, 1>& z1) {
  static_assert(D::kind == distrib_kind::continuous, "distrib_student_score_d2 requires a continuous distribution");
  const detail_student_score::score_point p = detail_student_score::point_at(z);
  const double r = 1.0 / p.m;
  using detail_student_score::times;
  return times(detail_student_score::scaled_d2(d, y, nu, p, times(z1, r)), p.m);
}

/**
 * \ingroup distrib_student_score
 * \brief Third derivatives of the Student score in \f$(\theta, \nu)\f$.
 *
 * \tparam D Continuous distribution type.
 * \param d Distribution object.
 * \param y Evaluation point, inside the support of \p d.
 * \param nu Degrees of freedom \f$\nu > 0\f$.
 * \param z Student score, finite.
 * \param z1 First derivatives of the score.
 * \param z2 Second derivatives of the score.
 * \return Packed symmetric tensor of order 3 over the \f$P\f$ parameters of \p d followed by \f$\nu\f$.
 */
template <class D>
LAPLACE_HD sym_tensor<D::n_params + 1, 3> distrib_student_score_d3(const D& d, double y, double nu, double z,
                                                                   const sym_tensor<D::n_params + 1, 1>& z1,
                                                                   const sym_tensor<D::n_params + 1, 2>& z2) {
  static_assert(D::kind == distrib_kind::continuous, "distrib_student_score_d3 requires a continuous distribution");
  const detail_student_score::score_point p = detail_student_score::point_at(z);
  const double r = 1.0 / p.m;
  using detail_student_score::times;
  return times(detail_student_score::scaled_d3(d, y, nu, p, times(z1, r), times(z2, r)), p.m);
}

/**
 * \ingroup distrib_student_score
 * \brief Fourth derivatives of the Student score in \f$(\theta, \nu)\f$.
 *
 * \tparam D Continuous distribution type.
 * \param d Distribution object.
 * \param y Evaluation point, inside the support of \p d.
 * \param nu Degrees of freedom \f$\nu > 0\f$.
 * \param z Student score, finite.
 * \param z1 First derivatives of the score.
 * \param z2 Second derivatives of the score.
 * \param z3 Third derivatives of the score.
 * \return Packed symmetric tensor of order 4 over the \f$P\f$ parameters of \p d followed by \f$\nu\f$.
 */
template <class D>
LAPLACE_HD sym_tensor<D::n_params + 1, 4> distrib_student_score_d4(const D& d, double y, double nu, double z,
                                                                   const sym_tensor<D::n_params + 1, 1>& z1,
                                                                   const sym_tensor<D::n_params + 1, 2>& z2,
                                                                   const sym_tensor<D::n_params + 1, 3>& z3) {
  static_assert(D::kind == distrib_kind::continuous, "distrib_student_score_d4 requires a continuous distribution");
  const detail_student_score::score_point p = detail_student_score::point_at(z);
  const double r = 1.0 / p.m;
  using detail_student_score::times;
  return times(detail_student_score::scaled_d4(d, y, nu, p, times(z1, r), times(z2, r), times(z3, r)), p.m);
}

}  // namespace laplace::distrib
