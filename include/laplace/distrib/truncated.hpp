// A distribution restricted to a fixed window and renormalized there
// (laplace::distrib). The plan is note/piano_wrapper.md section 4, and the
// composition rule its section 5ter.
//
// With fixed bounds lower <= upper, held as values and independent of the
// parameters theta,
//
//   l(y; theta) = log f(y; theta) - log Z(theta),   Z = F(upper) - F(lower-),
//
// on the window and minus infinity outside it. F(lower-) is the parent's
// cumulative function just below the lower bound, so the bound itself belongs
// to the window: a point mass the parent puts there is kept. The wrapper adds no
// parameter, and since the bounds do not move with theta the normalization is
// differentiated under the integral sign and no parameter moves the support.
//
// Z is taken from whichever tail of the parent holds the smaller numbers, so
// that neither cumulative value is the complement of a small one:
//
//   lower tail:  Z = F(upper) - F(lower-)
//   upper tail:  Z = S(lower-) - S(upper),        S = 1 - F,
//
// the first when F(upper) <= S(lower-). Either is the difference A - B of two
// numbers on the log scale, log Z = log A + log(1 - e^(log B - log A)), and its
// derivatives to order six come from the parent's own derivatives of log F or
// log S through the Bell relation of generic_cdf.hpp read in the ratios
// d_T G / G:
//
//   d_T (A - B) / (A - B) = (A / Z) d_T A / A - (B / Z) d_T B / B.
//
// The ratios are formed after the derivatives of log A (in a sum, of the larger
// term) are taken out: the raw ratios d_T A / A grow like z^|T| in a tail while
// the derivatives of log Z stay moderate, so forming them directly cancels
// digits at every order.
//
// When the two numbers are close, the difference loses about eps A / Z of
// relative precision (eps over the width of a narrow window), and the mass is
// summed instead: where B > 15 A / 16 for a continuous parent, by a 16-node
// Gauss-Legendre rule on each piece of the interval between the parent's kinks
// plus the atoms inside it; where B > A / 4 for a discrete parent, by its masses
// at the integers, when there are at most 64. The derivatives follow from the same sum through the ratios.
// The same applies to the masses on [lower, y] and (y, upper] in the cumulative
// functions of the truncated law, and the quantile, whose target F(lower-) + pZ
// cancels in the same windows, is then repaired by one Newton step on the summed
// mass (a discrete parent's by summing its integers).
//
// The left limit reads the mass at the point from the object and never from its
// kind (note/piano_wrapper.md section 3.7): for a continuous parent it is the
// parent's declared atom at lower, if any, through distrib_atom_point and
// distrib_atom_log_mass; for a discrete parent, whose support is the integers,
// F(lower-) is F(lower - 1) itself, which is the same number without the
// subtraction F(lower) - p(lower).
#pragma once

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/removed_points_info.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/generic_cdf.hpp>
#include <laplace/distrib/generic_expectation.hpp>
#include <laplace/distrib/generic_quantile.hpp>
#include <laplace/distrib/generic_rng.hpp>
#include <laplace/distrib/generic_start.hpp>
#include <laplace/math/elementary.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace laplace::distrib {

template <class D>
struct truncated_distrib;

template <class D>
struct unit_truncated_distrib;

namespace detail_truncated {

template <class D>
struct is_truncated : std::false_type {};
template <class E>
struct is_truncated<truncated_distrib<E>> : std::true_type {};

template <class D>
struct is_unit_truncated : std::false_type {};
template <class E>
struct is_unit_truncated<unit_truncated_distrib<E>> : std::true_type {};

// Convention for per-unit truncation windows: (entry, exit], so entry itself is outside the window.
inline constexpr bool entry_is_outside = true;

// Whether any parameter of D is circular.
template <class D>
constexpr bool any_circular() {
  for (int i = 0; i < D::n_params; ++i)
    if (D::params[i].circular) return true;
  return false;
}

// Appends M data-field descriptors after D's own data fields.
template <class D, std::size_t M>
constexpr std::array<distrib_data_info, distrib_n_data<D>() + M> append_fields(
    const std::array<distrib_data_info, M>& extra) {
  constexpr int Q = distrib_n_data<D>();
  std::array<distrib_data_info, Q + M> out{};
  if constexpr (Q > 0) {
    for (int i = 0; i < Q; ++i) out[i] = D::data_fields[i];
  }
  for (std::size_t i = 0; i < M; ++i) out[Q + i] = extra[i];
  return out;
}

// The cells of a law that carry a parameter of their own, as points: the atoms
// it declares, or, for an atom mixture over a discrete parent, which declares
// none because its points are support points, the points it weighs.
template <class D>
constexpr int cell_points() {
  if constexpr (requires { D::n_atom_points; }) return D::n_atom_points;
  else return distrib_n_atoms<D>();
}

// A quantity on the log scale with its derivatives in theta, every order one to
// K laid out one after the other. A zero quantity has zero derivatives, which
// is what lets a wrapper over this one multiply them by its zero weight.
template <int Q, int K>
struct log_term {
  double lv = 0.0;
  detail_atom_mixture::flat_tensors<Q, K> t;
  LAPLACE_HD void zero() {
    for (int i = 0; i < t.total; ++i) t.v[i] = 0.0;
  }
  // a value that did not converge: the value and every derivative NaN
  LAPLACE_HD void not_converged() {
    lv = math::detail::quiet_nan();
    for (int i = 0; i < t.total; ++i) t.v[i] = lv;
  }
};

// What the log value and its derivatives to order N read that does not depend on y: log Z with its
// derivatives (z.lv is log Z)
template <int Q, int N>
struct y_free_values {
  log_term<Q, N> z;
};

// log F(y) (upper = false) or log S(y) of the parent, an infinite end read as
// its limit (the log of the total mass for a parent that loses mass)
template <class D>
LAPLACE_HD double tail_value(const D& p, double y, bool upper) {
  if (y == distrib_infinity) return upper ? -distrib_infinity : distrib_log_total_mass(p);
  if (y == -distrib_infinity) return upper ? distrib_log_total_mass(p) : -distrib_infinity;
  return upper ? distrib_log_ccdf(p, y) : distrib_log_cdf(p, y);
}

template <int T, int K, class D>
LAPLACE_HD void fill_tail_order(detail_atom_mixture::flat_tensors<D::n_params, K>& out, const D& p, double y,
                                bool upper) {
  const auto tt = upper ? distrib_log_ccdf_dk<T>(p, y) : distrib_log_cdf_dk<T>(p, y);
  for (int i = 0; i < tt.size; ++i) out.set(T, i, tt[i]);
  if constexpr (T < K) fill_tail_order<T + 1, K>(out, p, y, upper);
}

// the same with its derivatives; where the value is zero or one they are zero, and where it is NaN
// (a tail that did not converge) they are NaN
template <int K, class D>
LAPLACE_HD log_term<D::n_params, K> tail_term(const D& p, double y, bool upper) {
  log_term<D::n_params, K> r;
  r.lv = tail_value(p, y, upper);
  if (r.lv != r.lv) r.not_converged();
  else if (r.lv > -distrib_infinity && r.lv < 0.0) fill_tail_order<1, K>(r.t, p, y, upper);
  else r.zero();
  return r;
}

// the parent's own log density or log mass at y, with its derivatives
template <int K, class D>
LAPLACE_HD log_term<D::n_params, K> value_term(const D& p, double y) {
  log_term<D::n_params, K> r;
  r.lv = detail_generic::log_density(p, y);
  r.t.fill_value(p, y);
  return r;
}

// log(X - Y) (subtract) or log(X + Y) from log X and log Y; minus infinity where
// the difference is not positive, NaN where either is NaN
LAPLACE_HD double log_combine_value(double lx, double ly, bool subtract) {
  if (lx != lx || ly != ly) return math::detail::quiet_nan();
  if (!(ly > -distrib_infinity)) return lx;
  if (subtract) {
    if (!(ly < lx)) return -distrib_infinity;
    return lx + detail_generic::log1mexp(ly - lx);
  }
  if (!(lx > -distrib_infinity)) return ly;
  const double hi = lx > ly ? lx : ly, lo = lx > ly ? ly : lx;
  return hi + Kokkos::log1p(math::exp(lo - hi));
}

// The components of orders one to T of log(1 +- e^d), from the derivatives of d held in t, written over
// them: with w = +-e^d / (1 +- e^d), the ratios are w B_T(d) for T not empty and one for the empty multiset,
// and the derivatives of the logarithm follow from the Bell relation solved for them. A component of order T
// reads itself and the orders below, so the highest order is written first.
template <int Q, int K, int T>
LAPLACE_HD void shifted_log_orders(detail_atom_mixture::flat_tensors<Q, K>& t, double w) {
  constexpr int full = (1 << T) - 1;
  int c[T];
  for (int j = 0; j < T; ++j) c[j] = 0;
  for (int comp = 0; comp < sym_tensor_size(Q, T); ++comp) {
    double u[1 << T], r[1 << T];
    for (int mask = 0; mask <= full; ++mask) {
      int idx[T];
      int nn = 0;
      for (int j = 0; j < T; ++j)
        if (mask >> j & 1) idx[nn++] = c[j];
      u[mask] = mask == 0 ? 0.0 : t.at(nn, idx);
    }
    detail_generic::ratios_from_log_tail_dk<T>(u, r);
    for (int mask = 1; mask <= full; ++mask) r[mask] *= w;
    detail_generic::log_tail_dk_from_ratios<T>(r, u);
    t.set(T, comp, u[full]);
    int j = T - 1;
    while (j >= 0 && c[j] == Q - 1) --j;
    if (j < 0) break;
    const int v = c[j] + 1;
    for (int m = j; m < T; ++m) c[m] = v;
  }
  if constexpr (T > 1) shifted_log_orders<Q, K, T - 1>(t, w);
}

// log(X - Y) or log(X + Y) with every derivative to order K
template <int Q, int K>
LAPLACE_HD log_term<Q, K> log_combine(const log_term<Q, K>& x, const log_term<Q, K>& y, bool subtract) {
  if (x.lv != x.lv || y.lv != y.lv) {  // either did not converge
    log_term<Q, K> g;
    g.not_converged();
    return g;
  }
  if (!(y.lv > -distrib_infinity)) return x;
  if (!subtract && !(x.lv > -distrib_infinity)) return y;
  log_term<Q, K> g;
  g.lv = log_combine_value(x.lv, y.lv, subtract);
  if (!(g.lv > -distrib_infinity)) {
    g.zero();
    return g;
  }
  // the derivatives of the larger term are taken out before the ratios are formed: those of the raw ratios
  // grow like z^T in a tail, z the standardized distance, and would cancel at every order
  const bool from_x = !(y.lv > x.lv);
  const log_term<Q, K>& c = from_x ? x : y;
  const log_term<Q, K>& o = from_x ? y : x;
  for (int i = 0; i < g.t.total; ++i) g.t.v[i] = o.t.v[i] - c.t.v[i];
  shifted_log_orders<Q, K, K>(g.t, (subtract ? -1.0 : 1.0) * math::exp(o.lv - g.lv));
  for (int i = 0; i < g.t.total; ++i) g.t.v[i] += c.t.v[i];
  return g;
}

// log(15 / 16): above it, log B - log A means that A - B has lost four bits or
// more, and the mass is summed instead. The cut of a continuous parent stays
// this close to one because the 16 nodes must resolve the density: with a cut
// of 1/4 a gamma of shape 0.1 near zero is off by 1.7e14 eps.
inline constexpr double cancel_log = -0.06453852113757118;
// log(1 / 4), the same cut for a discrete parent, whose sum over the integers is exact on a window of any width
inline constexpr double cancel_log_discrete = -1.3862943611198906;
template <class D>
LAPLACE_HD constexpr double cancel_cut() {
  return D::kind == distrib_kind::discrete ? cancel_log_discrete : cancel_log;
}
// at most this many integers are summed in place of the difference
inline constexpr int max_summed_points = 64;

// The refusal of a window that kills a cell names the model that is meant,
// which always exists (note/piano_wrapper.md section 5ter).
inline std::string killed_cell_message(double c, double lower, double upper, bool lower_open) {
  return std::string("truncated: the window ") + (lower_open ? "(" : "[") + std::to_string(lower) + ", " + std::to_string(upper) +
         "] leaves out the atom at " + std::to_string(c) +
         ", so the coordinate that weighs it would have an identically zero score; the same model is the atom "
         "mixture over the atoms inside the window, truncated to it (or the parent alone, truncated, when no atom "
         "is left)";
}

}  // namespace detail_truncated

/**
 * \ingroup distrib_truncated
 * \brief A parent distribution restricted to the window \f$[\mathrm{lower}, \mathrm{upper}]\f$ and renormalized.
 *
 * Build it with truncated(), which checks the window and collapses a truncation of a truncation; the
 * aggregate itself checks nothing, so that it can be built inside a kernel.
 * \tparam D Parent distribution type.
 */
template <class D>
struct truncated_distrib : detail_atom_mixture::observation_regularity<D, D::kind> {
  static_assert(!detail_truncated::is_truncated<D>::value,
                "a truncation of a truncation is the truncation at the intersection of the two windows: build it "
                "with truncated(), which collapses the two");
  static_assert(!distrib_is_censored<D>(),
                "truncated_distrib cannot wrap a censored distribution: truncate the law first, then censor it");
  static_assert(!detail_truncated::is_unit_truncated<D>::value,
                "truncated_distrib cannot wrap a unit_truncated_distrib: the window is the intersection, given in "
                "the two columns");

  /// The wrapped distribution.
  D parent;
  /// Lower bound of the window; belongs to it unless `lower_open` is true; fixed, and independent of the parameters.
  double lower;
  /// Upper bound of the window, which belongs to it; fixed, and independent of the parameters.
  double upper;
  /// Whether the point `lower` itself is outside the window (matters only where `lower` carries mass).
  bool lower_open = false;

  /// Distribution kind, the parent's.
  static constexpr distrib_kind kind = D::kind;
  /// Number of natural parameters, the parent's: truncation adds none.
  static constexpr int n_params = D::n_params;
  /// Descriptors of the parameters, the parent's.
  static constexpr const distrib_param_info* params = D::params;
  /// Number of atoms, the parent's, every one of which lies inside the window.
  static constexpr int n_atoms = distrib_n_atoms<D>();
  /// Number of per-unit data fields, the parent's (distrib_n_data()).
  static constexpr int n_data = distrib_n_data<D>();
  /// Descriptors of the data fields, the parent's (null when it has none).
  static constexpr const distrib_data_info* data_fields = distrib_data_fields<D>();

  /**
   * \brief The law of one observation unit: this truncation, its window unchanged, over the parent's law of the unit.
   * \param theta The unit's parameters (the parent's).
   * \param fields The unit's data fields (the parent's).
   * \return A copy of this law whose parent is distrib_at_unit(parent, theta, fields).
   */
  LAPLACE_HD truncated_distrib at_unit(const double* theta, const double* fields) const {
    truncated_distrib t = *this;
    t.parent = distrib_at_unit(parent, theta, fields);
    return t;
  }
  /// \brief The parameters, the inverse of at_unit() in \f$\theta\f$ (host). \return The parent's, distrib_param_values(parent).
  std::array<double, n_params> param_values() const { return distrib_param_values(parent); }

  /// \brief First point of the window that the law can take. \return \c lower, rounded up for a discrete parent (or strictly above when `lower_open`).
  LAPLACE_HD double lower_end() const {
    if constexpr (D::kind == distrib_kind::discrete)
      return lower_open ? Kokkos::floor(lower) + 1.0 : Kokkos::ceil(lower);
    else return lower;
  }
  /// \brief Last point of the window that the law can take. \return \c upper, rounded down for a discrete parent.
  LAPLACE_HD double upper_end() const {
    if constexpr (D::kind == distrib_kind::discrete) return Kokkos::floor(upper);
    else return upper;
  }
  /// \brief Whether \p y lies inside the window. \param y Observation point. \return True when inside.
  LAPLACE_HD bool inside(double y) const {
    return y >= lower_end() && y <= upper_end() && !(lower_open && y == lower);
  }

  /**
   * \brief Evaluates \f$\log F(\mathrm{lower}-)\f$ or \f$\log(1 - F(\mathrm{lower}-))\f$ of the parent.
   *
   * The left limit leaves out the mass at the bound itself when the lower bound is closed: for a continuous
   * parent it is the mass of an atom the parent declares there, read through distrib_atom_log_mass(); for a
   * discrete one it is the cumulative function at the integer below.
   * \param upper_tail \c true for \f$\log(1 - F)\f$, \c false for \f$\log F\f$.
   * \return The value.
   */
  LAPLACE_HD double left_limit_value(bool upper_tail) const { return limit_value(lower, !lower_open, upper_tail); }

  /// \brief Whether \f$Z\f$ is taken from the lower tail. \return \f$F(\mathrm{upper}) \le 1 - F(\mathrm{lower}-)\f$.
  LAPLACE_HD bool from_lower_tail() const {
    return detail_truncated::tail_value(parent, upper_end(), false) <= left_limit_value(true);
  }

  /**
   * \brief Evaluates \f$\log Z\f$, the parent's mass on the window.
   * \return The value, from the tail of the parent that holds the smaller numbers, or summed over the
   * window when the two cumulative values cancel.
   */
  LAPLACE_HD double log_norm() const { return mass_value(lower, upper_end(), !lower_open, from_lower_tail()); }

  /**
   * \brief Evaluates the log-density, or the log mass where the law has one.
   * \param y Observation point.
   * \return \f$\log f(y) - \log Z\f$ on the window, \f$-\infty\f$ outside it.
   */
  LAPLACE_HD double log_value(double y) const {
    if (!inside(y)) return -distrib_infinity;
    return log_value_given_norm(y, log_norm());
  }

  /**
   * \brief Evaluates \f$\log Z\f$ with its derivatives to order \f$N\f$, the part of the log-density
   * and of its derivatives that does not depend on \f$y\f$.
   *
   * A caller that evaluates the law at many points computes it once and passes it to
   * log_value(double, const T&) and log_value_dk(double, const T&).
   * \tparam N Highest derivative order, \f$1 \le N \le 6\f$.
   * \return The terms; their value is \f$\log Z\f$.
   */
  template <int N>
  LAPLACE_HD detail_truncated::y_free_values<n_params, N> y_free_terms() const {
    return {log_norm_term<N>()};
  }

  /**
   * \brief Evaluates the log-density given the terms that do not depend on \f$y\f$.
   * \tparam N Order of the terms.
   * \param y Observation point.
   * \param f The terms, from y_free_terms().
   * \return \f$\log f(y) - \log Z\f$ on the window, \f$-\infty\f$ outside it.
   */
  template <int N>
  LAPLACE_HD double log_value(double y, const detail_truncated::y_free_values<n_params, N>& f) const {
    return log_value_given_norm(y, f.z.lv);
  }

  /**
   * \brief Evaluates the derivatives of order \f$K\f$ of the log-density in the parameters.
   *
   * The parent's own tensor less that of \f$\log Z\f$; zero outside the window.
   * \tparam K Derivative order, \f$1 \le K \le 6\f$.
   * \param y Observation point.
   * \return The packed symmetric tensor of order \f$K\f$.
   */
  template <int K>
  LAPLACE_HD sym_tensor<n_params, K> log_value_dk(double y) const {
    static_assert(K >= 1 && K <= 6, "orders one to six");
    if (!inside(y)) return sym_tensor<n_params, K>{};
    return log_value_dk<K>(y, y_free_terms<K>());
  }

  /**
   * \brief Evaluates the derivatives of order \f$K\f$ of the log-density given the terms that do not
   * depend on \f$y\f$.
   * \tparam K Derivative order, \f$1 \le K \le N\f$.
   * \tparam N Order of the terms.
   * \param y Observation point.
   * \param f The terms, from y_free_terms().
   * \return The packed symmetric tensor of order \f$K\f$.
   */
  template <int K, int N>
  LAPLACE_HD sym_tensor<n_params, K> log_value_dk(double y, const detail_truncated::y_free_values<n_params, N>& f) const {
    static_assert(K >= 1 && K <= N && N <= 6, "orders one to N, N at most six");
    sym_tensor<n_params, K> t;
    if (!inside(y)) return t;
    t = detail_generic::log_density_dk<K>(parent, y);
    for (int i = 0; i < t.size; ++i) t[i] -= f.z.t.v[f.z.t.offset(K) + i];
    return t;
  }

  /// \brief Evaluates the log-density. \param y Observation point. \return The value.
  LAPLACE_HD double logpdf(double y) const requires(D::kind == distrib_kind::continuous) { return log_value(y); }
  /// \brief Evaluates the log-mass. \param y Observation point. \return The value.
  LAPLACE_HD double logpmf(double y) const requires(D::kind == distrib_kind::discrete) { return log_value(y); }
  /// \brief Derivatives of order \f$K\f$ of the log-density. \tparam K Order. \param y Point. \return The tensor.
  template <int K>
  LAPLACE_HD sym_tensor<n_params, K> logpdf_dk(double y) const requires(D::kind == distrib_kind::continuous) {
    return log_value_dk<K>(y);
  }
  /// \brief Derivatives of order \f$K\f$ of the log-mass. \tparam K Order. \param y Point. \return The tensor.
  template <int K>
  LAPLACE_HD sym_tensor<n_params, K> logpmf_dk(double y) const requires(D::kind == distrib_kind::discrete) {
    return log_value_dk<K>(y);
  }

  /// \brief Evaluates the first derivatives of the log-density. \param y Observation point. \return Order-1 tensor.
  LAPLACE_HD sym_tensor<n_params, 1> logpdf_d1(double y) const requires(D::kind == distrib_kind::continuous) { return log_value_dk<1>(y); }
  /// \brief Derivatives of order 1 of the log-mass. \param y Observation point. \return Order-1 tensor.
  LAPLACE_HD sym_tensor<n_params, 1> logpmf_d1(double y) const requires(D::kind == distrib_kind::discrete) { return log_value_dk<1>(y); }
  /// \brief Evaluates the second derivatives of the log-density. \param y Observation point. \return Order-2 tensor.
  LAPLACE_HD sym_tensor<n_params, 2> logpdf_d2(double y) const requires(D::kind == distrib_kind::continuous) { return log_value_dk<2>(y); }
  /// \brief Derivatives of order 2 of the log-mass. \param y Observation point. \return Order-2 tensor.
  LAPLACE_HD sym_tensor<n_params, 2> logpmf_d2(double y) const requires(D::kind == distrib_kind::discrete) { return log_value_dk<2>(y); }
  /// \brief Evaluates the third derivatives of the log-density. \param y Observation point. \return Order-3 tensor.
  LAPLACE_HD sym_tensor<n_params, 3> logpdf_d3(double y) const requires(D::kind == distrib_kind::continuous) { return log_value_dk<3>(y); }
  /// \brief Derivatives of order 3 of the log-mass. \param y Observation point. \return Order-3 tensor.
  LAPLACE_HD sym_tensor<n_params, 3> logpmf_d3(double y) const requires(D::kind == distrib_kind::discrete) { return log_value_dk<3>(y); }
  /// \brief Evaluates the fourth derivatives of the log-density. \param y Observation point. \return Order-4 tensor.
  LAPLACE_HD sym_tensor<n_params, 4> logpdf_d4(double y) const requires(D::kind == distrib_kind::continuous) { return log_value_dk<4>(y); }
  /// \brief Derivatives of order 4 of the log-mass. \param y Observation point. \return Order-4 tensor.
  LAPLACE_HD sym_tensor<n_params, 4> logpmf_d4(double y) const requires(D::kind == distrib_kind::discrete) { return log_value_dk<4>(y); }
  /// \brief Evaluates the fifth derivatives of the log-density. \param y Observation point. \return Order-5 tensor.
  LAPLACE_HD sym_tensor<n_params, 5> logpdf_d5(double y) const requires(D::kind == distrib_kind::continuous) { return log_value_dk<5>(y); }
  /// \brief Derivatives of order 5 of the log-mass. \param y Observation point. \return Order-5 tensor.
  LAPLACE_HD sym_tensor<n_params, 5> logpmf_d5(double y) const requires(D::kind == distrib_kind::discrete) { return log_value_dk<5>(y); }
  /// \brief Evaluates the sixth derivatives of the log-density. \param y Observation point. \return Order-6 tensor.
  LAPLACE_HD sym_tensor<n_params, 6> logpdf_d6(double y) const requires(D::kind == distrib_kind::continuous) { return log_value_dk<6>(y); }
  /// \brief Derivatives of order 6 of the log-mass. \param y Observation point. \return Order-6 tensor.
  LAPLACE_HD sym_tensor<n_params, 6> logpmf_d6(double y) const requires(D::kind == distrib_kind::discrete) { return log_value_dk<6>(y); }

  /**
   * \brief Evaluates \f$J\f$ derivatives in \f$y\f$ and the tensor of order \f$K\f$ in the parameters.
   *
   * \f$\log Z\f$ does not depend on \f$y\f$, so for \f$J \ge 1\f$ the result is the parent's own. A
   * parent without this member makes the call an error.
   * \tparam J Derivative order in \f$y\f$.
   * \tparam K Derivative order in the parameters, \f$J + K \le 6\f$.
   * \param y Observation point inside the window.
   * \return The packed symmetric tensor of order \f$K\f$.
   */
  template <int J, int K>
  // ponytail: constrained on the kind alone; nvcc evaluates a nested requires-expression on the parent's
  // member template as false where gcc accepts it, and no route probes for this member
  LAPLACE_HD sym_tensor<n_params, K> logpdf_dy_dk(double y) const requires(D::kind == distrib_kind::continuous) {
    if constexpr (J >= 1) {
      return parent.template logpdf_dy_dk<J, K>(y);
    } else if constexpr (K == 0) {
      sym_tensor<n_params, 0> t;
      t[0] = log_value(y);
      return t;
    } else {
      return log_value_dk<K>(y);
    }
  }

  /**
   * \brief Evaluates \f$\log F(y)\f$ or \f$\log(1 - F(y))\f$ of the truncated law.
   *
   * Inside the window each side is a difference of two of the parent's cumulative values over \f$Z\f$,
   * taken on the tail that \f$Z\f$ is taken on.
   * \param y Observation point.
   * \param upper_tail \c true for \f$\log(1 - F)\f$, \c false for \f$\log F\f$.
   * \return The value.
   */
  LAPLACE_HD double log_cdf_tail(double y, bool upper_tail) const {
    if (y < lower_end()) return upper_tail ? 0.0 : -distrib_infinity;
    if (!(y < upper_end())) return upper_tail ? -distrib_infinity : 0.0;
    const bool lt = from_lower_tail();
    const double m = upper_tail ? mass_value(y, upper_end(), false, lt) : mass_value(lower, y, !lower_open, lt);
    return m - log_norm();
  }

  /// \brief Evaluates \f$\log F(y)\f$. \param y Observation point. \return The value.
  LAPLACE_HD double log_cdf(double y) const { return log_cdf_tail(y, false); }
  /// \brief Evaluates \f$\log(1 - F(y))\f$. \param y Observation point. \return The value.
  LAPLACE_HD double log_ccdf(double y) const { return log_cdf_tail(y, true); }
  /// \brief Evaluates \f$F(y)\f$. \param y Observation point. \return The value.
  LAPLACE_HD double cdf(double y) const { return math::exp(log_cdf(y)); }
  /// \brief Evaluates \f$1 - F(y)\f$. \param y Observation point. \return The value.
  LAPLACE_HD double ccdf(double y) const { return math::exp(log_ccdf(y)); }

  /**
   * \brief Evaluates the derivatives of order \f$K\f$ of \f$\log F\f$ or of \f$\log(1 - F)\f$.
   *
   * The same differences as log_cdf_tail(), with their derivatives from the parent's through the ratios,
   * less those of \f$\log Z\f$. Outside the window, where the value is zero or one, they are zero.
   * \tparam K Derivative order, \f$1 \le K \le 6\f$.
   * \param y Observation point.
   * \param upper_tail \c true for \f$\log(1 - F)\f$, \c false for \f$\log F\f$.
   * \return The packed symmetric tensor of order \f$K\f$.
   */
  template <int K>
  LAPLACE_HD sym_tensor<n_params, K> log_cdf_tail_dk(double y, bool upper_tail) const {
    static_assert(K >= 1 && K <= 6, "orders one to six");
    sym_tensor<n_params, K> t;
    if (y < lower_end() || !(y < upper_end())) return t;
    const bool lt = from_lower_tail();
    const auto g = upper_tail ? mass_term<K>(y, upper_end(), false, lt) : mass_term<K>(lower, y, !lower_open, lt);
    if (g.lv != g.lv) {  // a tail of the parent that did not converge
      for (int i = 0; i < t.size; ++i) t[i] = g.lv;
      return t;
    }
    if (!(g.lv > -distrib_infinity)) return t;
    const auto z = log_norm_term<K>();
    for (int i = 0; i < t.size; ++i) t[i] = g.t.v[g.t.offset(K) + i] - z.t.v[z.t.offset(K) + i];
    return t;
  }

  /// \brief First derivatives of \f$\log F\f$. \param y Observation point. \return Order-1 tensor.
  LAPLACE_HD sym_tensor<n_params, 1> log_cdf_d1(double y) const { return log_cdf_tail_dk<1>(y, false); }
  /// \brief Second derivatives of \f$\log F\f$. \param y Observation point. \return Order-2 tensor.
  LAPLACE_HD sym_tensor<n_params, 2> log_cdf_d2(double y) const { return log_cdf_tail_dk<2>(y, false); }
  /// \brief Third derivatives of \f$\log F\f$. \param y Observation point. \return Order-3 tensor.
  LAPLACE_HD sym_tensor<n_params, 3> log_cdf_d3(double y) const { return log_cdf_tail_dk<3>(y, false); }
  /// \brief Fourth derivatives of \f$\log F\f$. \param y Observation point. \return Order-4 tensor.
  LAPLACE_HD sym_tensor<n_params, 4> log_cdf_d4(double y) const { return log_cdf_tail_dk<4>(y, false); }
  /// \brief Fifth derivatives of \f$\log F\f$. \param y Observation point. \return Order-5 tensor.
  LAPLACE_HD sym_tensor<n_params, 5> log_cdf_d5(double y) const { return log_cdf_tail_dk<5>(y, false); }
  /// \brief Sixth derivatives of \f$\log F\f$. \param y Observation point. \return Order-6 tensor.
  LAPLACE_HD sym_tensor<n_params, 6> log_cdf_d6(double y) const { return log_cdf_tail_dk<6>(y, false); }
  /// \brief First derivatives of \f$\log(1 - F)\f$. \param y Observation point. \return Order-1 tensor.
  LAPLACE_HD sym_tensor<n_params, 1> log_ccdf_d1(double y) const { return log_cdf_tail_dk<1>(y, true); }
  /// \brief Second derivatives of \f$\log(1 - F)\f$. \param y Observation point. \return Order-2 tensor.
  LAPLACE_HD sym_tensor<n_params, 2> log_ccdf_d2(double y) const { return log_cdf_tail_dk<2>(y, true); }
  /// \brief Third derivatives of \f$\log(1 - F)\f$. \param y Observation point. \return Order-3 tensor.
  LAPLACE_HD sym_tensor<n_params, 3> log_ccdf_d3(double y) const { return log_cdf_tail_dk<3>(y, true); }
  /// \brief Fourth derivatives of \f$\log(1 - F)\f$. \param y Observation point. \return Order-4 tensor.
  LAPLACE_HD sym_tensor<n_params, 4> log_ccdf_d4(double y) const { return log_cdf_tail_dk<4>(y, true); }
  /// \brief Fifth derivatives of \f$\log(1 - F)\f$. \param y Observation point. \return Order-5 tensor.
  LAPLACE_HD sym_tensor<n_params, 5> log_ccdf_d5(double y) const { return log_cdf_tail_dk<5>(y, true); }
  /// \brief Sixth derivatives of \f$\log(1 - F)\f$. \param y Observation point. \return Order-6 tensor.
  LAPLACE_HD sym_tensor<n_params, 6> log_ccdf_d6(double y) const { return log_cdf_tail_dk<6>(y, true); }

  /**
   * \brief Evaluates the quantile \f$F^{-1}(p)\f$.
   *
   * On the lower tail it is the parent's quantile at \f$F(\mathrm{lower}-) + pZ\f$; on the upper tail the
   * parent's upper quantile at \f$\log(1 - F(\mathrm{upper}) + (1 - p)Z)\f$, read from the log scale; the
   * result is kept inside the window. Where \f$Z\f$ is summed, those targets cancel: a continuous parent's
   * result then takes one Newton step on the summed mass below it (above it for \f$p > 1/2\f$), and a
   * discrete parent's is the first integer whose summed mass from the lower bound reaches \f$pZ\f$.
   * \param p Probability in \f$[0, 1]\f$.
   * \return The quantile.
   */
  LAPLACE_HD double quantile(double p) const {
    if (!(p > 0.0)) return p == 0.0 ? support_lower() : math::detail::quiet_nan();
    if (!(p < 1.0)) return p == 1.0 ? support_upper() : math::detail::quiet_nan();
    const double lz = log_norm();
    if (lz != lz) return lz;  // a tail of the parent that did not converge
    const bool narrow = window_summed();
    if constexpr (D::kind == distrib_kind::discrete) {
      // the window holds at most max_summed_points integers: the first whose summed mass from lower reaches p Z
      if (narrow) {
        const double t = math::log(p) + lz, hi = upper_end();
        double c = -distrib_infinity, k = first_point(lower, !lower_open);
        for (; k < hi; k += 1.0) {
          c = detail_truncated::log_combine_value(c, detail_generic::log_density(parent, k), false);
          if (c >= t) break;
        }
        return k;
      }
    }
    double y;
    if (from_lower_tail()) {
      const double t = detail_truncated::log_combine_value(left_limit_value(false), math::log(p) + lz, false);
      y = distrib_quantile(parent, math::exp(t));
    } else {
      const double t = detail_truncated::log_combine_value(detail_truncated::tail_value(parent, upper_end(), true),
                                                           Kokkos::log1p(-p) + lz, false);
      y = distrib_quantile_from_log_upper(parent, t);
    }
    const double lo = support_lower(), hi = support_upper();
    y = y < lo ? lo : (y > hi ? hi : y);
    if constexpr (D::kind == distrib_kind::continuous) {
      // In a narrow window the target F(lower-) + pZ above is a difference that cancels, and y misses by
      // about eps F(lower) / f(y): one Newton step on the summed mass below y (above it for p > 1/2), whose
      // error is relative, takes y to a few ulps.
      // ponytail: an atom within that step of y is not looked for; the step is eps F / f long
      if (narrow && atom_at(y) < 0) {
        const double r = p <= 0.5 ? (y > lower ? math::exp(summed_value(lower, y, !lower_open) - lz) : 0.0) - p
                                  : (1.0 - p) - (y < upper ? math::exp(summed_value(y, upper, false) - lz) : 0.0);
        y -= r / math::exp(log_value(y));
        y = y < lo ? lo : (y > hi ? hi : y);
      }
    }
    return y;
  }

  /**
   * \brief Random variate from a generator of uniform numbers.
   *
   * Where the window holds every positive count and not 0, and the parent has a generator for its law given that it is
   * positive (`positive_rng()`), that generator is used; any other window inverts quantile() at one number of \p gen
   * (rng_by_inversion()).
   * \tparam Gen Generator type providing `std::uint64_t urand64()`.
   * \param gen Generator instance.
   * \return A random draw from the truncated law.
   */
  template <class Gen>
  LAPLACE_HD double rng(Gen& gen) const requires detail_generic::draws_positive<D, Gen> {
    return lower_end() == 1.0 && upper_end() >= parent.support_upper() ? parent.positive_rng(gen) : rng_by_inversion(*this, gen);
  }
  /**
   * \brief Random variate of observation \p index under \p seed.
   * \param seed Global random seed.
   * \param index Observation index, which defines its own stream (counter_uniform_source).
   * \return A random draw, the same on every thread and backend.
   * \see rng(Gen&) const
   */
  LAPLACE_HD double rng(std::uint64_t seed, std::uint64_t index) const requires detail_generic::draws_positive<D, counter_uniform_source> {
    counter_uniform_source src{seed, index};
    return rng(src);
  }

  /**
   * \brief Position of atom \f$i\f$, the parent's.
   * \param i Atom index.
   * \return The parent's atom position.
   */
  LAPLACE_HD double atom_point(int i) const requires(distrib_n_atoms<D>() > 0) { return distrib_atom_point(parent, i); }
  /**
   * \brief Log mass the law puts on atom \f$i\f$.
   * \param i Atom index.
   * \return The parent's log mass there less \f$\log Z\f$.
   */
  LAPLACE_HD double atom_log_mass(int i) const requires(distrib_n_atoms<D>() > 0) {
    if (!inside(distrib_atom_point(parent, i))) return -distrib_infinity;
    return distrib_atom_log_mass(parent, i) - log_norm();
  }

  /**
   * \brief Returns a starting value: the parent's own, from the whole sample, with the same window.
   * \param y The sample, every point inside the window.
   * \return A distribution of the same shape with its parameters set.
   */
  truncated_distrib start_value(const std::vector<double>& y) const {
    truncated_distrib out = *this;
    out.parent = distrib_start_value(parent, y);
    return out;
  }
  /**
   * \brief Returns a starting value from the sample and the units' data fields, for a parent that declares `start_value(y, data)`.
   *
   * Starts the parent from \p y and \p data and keeps the same truncation window.
   * \param y The sample, every point inside the window.
   * \param data The units' data fields, in `data_fields` order.
   * \return A distribution of the same shape with its parameters set.
   */
  truncated_distrib start_value(const std::vector<double>& y, const std::vector<double>& data) const
    requires detail_start::has_start_from_data<D>
  {
    truncated_distrib out = *this;
    out.parent = distrib_start_value(parent, y, data);
    return out;
  }

  /// \brief Lower end of the support. \return The greater of the parent's lower end and the window's.
  LAPLACE_HD double support_lower() const {
    const double a = parent.support_lower(), b = lower_end();
    return a > b ? a : b;
  }
  /// \brief Upper end of the support. \return The lesser of the parent's upper end and the window's.
  LAPLACE_HD double support_upper() const {
    const double a = parent.support_upper(), b = upper_end();
    return a < b ? a : b;
  }
  /// \brief Rough location, for placing a quadrature. \return The parent's, moved into the window.
  LAPLACE_HD double center() const {
    const double c = parent.center(), lo = support_lower(), hi = support_upper();
    return c < lo ? lo : (c > hi ? hi : c);
  }
  /// \brief Rough spread, for placing a quadrature. \return The parent's, or the window's width when smaller.
  LAPLACE_HD double scale() const {
    const double s = parent.scale(), w = support_upper() - support_lower();
    return w < s ? w : s;
  }
  /// \brief Non-smooth points of \f$\log f\f$ in \f$y\f$. \return The parent's.
  LAPLACE_HD distrib_kinks y_kinks() const requires(D::kind == distrib_kind::continuous) { return parent.y_kinks(); }
  /**
   * \brief Non-smooth points of a parameter placed by the observation.
   * \param j Parameter index.
   * \param y Observation point.
   * \return The parent's.
   */
  LAPLACE_HD distrib_kinks param_kinks(int j, double y) const { return parent.param_kinks(j, y); }

  /**
   * \brief Evaluates \f$\log Z\f$ with its derivatives to order \f$K\f$.
   * \tparam K Highest derivative order.
   * \return The value and the derivatives of every order one to \f$K\f$.
   */
  template <int K>
  LAPLACE_HD detail_truncated::log_term<n_params, K> log_norm_term() const {
    return mass_term<K>(lower, upper_end(), !lower_open, from_lower_tail());
  }

  /**
   * \brief Evaluates the expected information (\f$K = 0\f$), or its parameter derivatives of order \f$K\f$
   * (\f$1 \le K \le 4\f$), of a discrete law whose parent declares \c expected_info_support_free.
   *
   * When `upper_end()` is \f$+\infty\f$ (`distrib_infinity`), at most \f$64\f$ support points \f$E\f$ lie
   * below `lower_end()`, and \f$0 < A \le 10\f$ for \f$A = \operatorname{tr} I / (R \operatorname{tr} I_T)\f$
   * (where \f$I\f$ is the parent's information, \f$R = 1 - \sum_{e \in E} p_e\f$,
   * \f$h = \sum_{e \in E} p_e \nabla_\theta \log p_e\f$, and
   * \f$S_E = \sum_{e \in E} p_e (\nabla_\theta \log p_e)(\nabla_\theta \log p_e)^\top\f$), evaluates
   * \f$I_T = [I - S_E - h h^\top / R] / R\f$ and its order-\f$K\f$ derivatives in closed form via complete
   * Bell polynomials, taking \f$R\f$ from the point when at most one point is removed and from
   * log_norm_term() otherwise (\ref distrib_truncated "truncated distribution"); otherwise falls back at run
   * time to expected_info_by_integral(). The errors stay within the bounds of `tests/distrib/test_removed_points_info.cpp`
   * against `mpmath` (\f$38.6\f$ to \f$1740\,\varepsilon\f$ closed, \f$22.8\f$ to \f$81.9\,\varepsilon\f$ generic
   * across orders \f$0\f$ to \f$4\f$ on `gcc` and CUDA).
   * \tparam K Derivative order, \f$0 \le K \le 4\f$.
   * \return The information (\f$K = 0\f$) or its derivative tensors (\f$1 \le K \le 4\f$).
   * \see distrib_truncated, expected_info(), expected_info_by_integral()
   */
  template <int K>
  LAPLACE_HD expected_info_result<n_params, K> expected_info_dk() const
    requires(detail_removed_info::support_free_parent<D>)
  {
    const double a = parent.support_lower(), b = lower_end();
    if (upper_end() == distrib_infinity && b - a <= detail_removed_info::max_points) {
      double pts[detail_removed_info::max_points];
      const int n = b > a ? static_cast<int>(b - a) : 0;
      for (int i = 0; i < n; ++i) pts[i] = a + i;
      expected_info_result<n_params, K> out;
      bool ok;
      if (n <= 1) {
        // one removed point: R = -expm1(l) and log R from the point, more accurate there than log Z
        // (docs/numerics.md)
        ok = detail_removed_info::removed_info<K>(parent, pts, n, math::detail::quiet_nan(), nullptr, out);
      } else if constexpr (K == 0) {
        ok = detail_removed_info::removed_info<0>(parent, pts, n, math::exp(log_norm()), nullptr, out);
      } else {
        const auto z = log_norm_term<K>();
        ok = detail_removed_info::removed_info<K>(parent, pts, n, math::exp(z.lv), z.t.v, out);
      }
      if (ok) return out;
    }
    return expected_info_by_integral<K, generic_info_form<truncated_distrib>()>(*this);
  }
  /// \brief The expected information. \return The packed symmetric matrix of order 2, from expected_info_dk().
  LAPLACE_HD sym_tensor<n_params, 2> expected_info() const requires(detail_removed_info::support_free_parent<D>) {
    return expected_info_dk<0>();
  }
  /// \brief First derivatives of the expected information. \return Order-1 derivatives, from expected_info_dk().
  LAPLACE_HD expected_info_tensor<n_params, 1> expected_info_d1() const requires(detail_removed_info::support_free_parent<D>) {
    return expected_info_dk<1>();
  }
  /// \brief Second derivatives of the expected information. \return Order-2 derivatives, from expected_info_dk().
  LAPLACE_HD expected_info_tensor<n_params, 2> expected_info_d2() const requires(detail_removed_info::support_free_parent<D>) {
    return expected_info_dk<2>();
  }
  /// \brief Third derivatives of the expected information. \return Order-3 derivatives, from expected_info_dk().
  LAPLACE_HD expected_info_tensor<n_params, 3> expected_info_d3() const requires(detail_removed_info::support_free_parent<D>) {
    return expected_info_dk<3>();
  }
  /// \brief Fourth derivatives of the expected information. \return Order-4 derivatives, from expected_info_dk().
  LAPLACE_HD expected_info_tensor<n_params, 4> expected_info_d4() const requires(detail_removed_info::support_free_parent<D>) {
    return expected_info_dk<4>();
  }

 private:
  // the log-density given log Z
  LAPLACE_HD double log_value_given_norm(double y, double lz) const {
    if (!inside(y)) return -distrib_infinity;
    if (!(lz > -distrib_infinity)) return math::detail::quiet_nan();
    return detail_generic::log_density(parent, y) - lz;
  }

  // the index of the parent's atom sitting at x, or -1
  LAPLACE_HD int atom_at(double x) const {
    for (int i = 0; i < distrib_n_atoms<D>(); ++i)
      if (distrib_atom_point(parent, i) == x) return i;
    return -1;
  }

  // log F or log(1 - F) of the parent at x, or at x- when closed, so that x
  // belongs to the mass above it; for a discrete parent F(x-) is F at the
  // integer below
  LAPLACE_HD double limit_value(double x, bool closed, bool upper_tail) const {
    if (!closed) return detail_truncated::tail_value(parent, x, upper_tail);
    if constexpr (D::kind == distrib_kind::discrete) {
      return detail_truncated::tail_value(parent, Kokkos::ceil(x) - 1.0, upper_tail);
    } else {
      const double t = detail_truncated::tail_value(parent, x, upper_tail);
      const int i = atom_at(x);
      if (i < 0) return t;
      return detail_truncated::log_combine_value(t, distrib_atom_log_mass(parent, i), !upper_tail);
    }
  }

  // limit_value with its derivatives: the atom's mass derivatives are the
  // parent's log value derivatives at its point (core.hpp)
  template <int K>
  LAPLACE_HD detail_truncated::log_term<n_params, K> limit_term(double x, bool closed, bool upper_tail) const {
    if (!closed) return detail_truncated::tail_term<K>(parent, x, upper_tail);
    if constexpr (D::kind == distrib_kind::discrete) {
      return detail_truncated::tail_term<K>(parent, Kokkos::ceil(x) - 1.0, upper_tail);
    } else {
      const auto t = detail_truncated::tail_term<K>(parent, x, upper_tail);
      if (atom_at(x) < 0) return t;
      return detail_truncated::log_combine(t, detail_truncated::value_term<K>(parent, x), !upper_tail);
    }
  }

  // whether the mass on [a, b] ((a, b] when not closed) can be summed: both ends
  // finite and, for a discrete parent, at most max_summed_points integers
  LAPLACE_HD bool summable(double a, double b, bool closed) const {
    if (!(a > -distrib_infinity && b < distrib_infinity)) return false;
    if constexpr (D::kind == distrib_kind::discrete)
      return Kokkos::floor(b) - first_point(a, closed) < detail_truncated::max_summed_points;
    else return true;
  }

  // the first integer of [a, b] or (a, b]
  LAPLACE_HD static double first_point(double a, bool closed) {
    return closed ? Kokkos::ceil(a) : Kokkos::floor(a) + 1.0;
  }

  // the cuts of [a, b] at the parent's kinks inside it: cut[0] = a < ... < cut[n] = b
  // ponytail: assumes the parent lists its kinks in increasing order, as every distrib does
  LAPLACE_HD int pieces(double a, double b, double* cut) const {
    int n = 0;
    cut[0] = a;
    if constexpr (requires { parent.y_kinks(); }) {
      const distrib_kinks k = parent.y_kinks();
      for (int j = 0; j < k.count; ++j)
        if (k.point[j] > cut[n] && k.point[j] < b) cut[++n] = k.point[j];
    }
    cut[++n] = b;
    return n;
  }

  // log of the parent's mass on [a, b] or (a, b], summed: Gauss-Legendre on each
  // piece plus the atoms inside, or the masses at the integers; an online
  // log-sum-exp keeps far tails from underflowing.
  // ponytail: 16 nodes per piece are exact to eps when B > 15 A / 16, where the
  // interval is short against the scale on which the density changes; a parent
  // with a spike inside such an interval would need an adaptive rule
  LAPLACE_HD double summed_value(double a, double b, bool closed) const {
    double m = -distrib_infinity, s = 0.0;
    const auto add = [&m, &s](double l) {
      if (!(l > -distrib_infinity)) return;
      if (l > m) {
        s = s * math::exp(m - l) + 1.0;
        m = l;
      } else {
        s += math::exp(l - m);
      }
    };
    if constexpr (D::kind == distrib_kind::discrete) {
      for (double k = first_point(a, closed); k <= b; k += 1.0) add(detail_generic::log_density(parent, k));
    } else {
      double cut[4];
      const int n = pieces(a, b, cut);
      for (int p = 0; p < n; ++p) {
        const double c = 0.5 * (cut[p] + cut[p + 1]), hl = 0.5 * (cut[p + 1] - cut[p]);
        for (int i = 0; i < 16; ++i)
          add(detail_generic::log_density(parent, c + hl * math::quad::detail::legendre16(i)) +
              math::log(hl * math::quad::detail::legendre16(16 + i)));
      }
      for (int i = 0; i < distrib_n_atoms<D>(); ++i) {
        const double c = distrib_atom_point(parent, i);
        if ((closed ? c >= a : c > a) && c <= b) add(distrib_atom_log_mass(parent, i));
      }
    }
    return m + math::log(s);
  }

  // summed_value with its derivatives, each term folded in through the ratios
  template <int K>
  LAPLACE_HD detail_truncated::log_term<n_params, K> summed_term(double a, double b, bool closed) const {
    using detail_truncated::log_combine;
    using detail_truncated::value_term;
    detail_truncated::log_term<n_params, K> g;
    g.lv = -distrib_infinity;
    g.zero();
    if constexpr (D::kind == distrib_kind::discrete) {
      for (double k = first_point(a, closed); k <= b; k += 1.0) g = log_combine(g, value_term<K>(parent, k), false);
    } else {
      double cut[4];
      const int n = pieces(a, b, cut);
      for (int p = 0; p < n; ++p) {
        const double c = 0.5 * (cut[p] + cut[p + 1]), hl = 0.5 * (cut[p + 1] - cut[p]);
        for (int i = 0; i < 16; ++i) {
          auto t = value_term<K>(parent, c + hl * math::quad::detail::legendre16(i));
          t.lv += math::log(hl * math::quad::detail::legendre16(16 + i));
          g = log_combine(g, t, false);
        }
      }
      for (int i = 0; i < distrib_n_atoms<D>(); ++i) {
        const double c = distrib_atom_point(parent, i);
        if ((closed ? c >= a : c > a) && c <= b) g = log_combine(g, value_term<K>(parent, c), false);
      }
    }
    return g;
  }

  // whether log_norm() sums the mass of the window rather than taking a difference
  LAPLACE_HD bool window_summed() const {
    const double b = upper_end();
    const bool lt = from_lower_tail();
    const double la = lt ? detail_truncated::tail_value(parent, b, false) : limit_value(lower, !lower_open, true);
    const double lb = lt ? limit_value(lower, !lower_open, false) : detail_truncated::tail_value(parent, b, true);
    return lb - la > detail_truncated::cancel_cut<D>() && summable(lower, b, !lower_open);
  }

  // log of the parent's mass on [a, b] (closed) or (a, b], as the difference
  // A - B on the tail chosen for the window, or summed where the two cancel
  LAPLACE_HD double mass_value(double a, double b, bool closed, bool lower_tail) const {
    const double la = lower_tail ? detail_truncated::tail_value(parent, b, false) : limit_value(a, closed, true);
    const double lb = lower_tail ? limit_value(a, closed, false) : detail_truncated::tail_value(parent, b, true);
    if (lb - la > detail_truncated::cancel_cut<D>() && summable(a, b, closed)) return summed_value(a, b, closed);
    return detail_truncated::log_combine_value(la, lb, true);
  }

  // mass_value with its derivatives to order K
  template <int K>
  LAPLACE_HD detail_truncated::log_term<n_params, K> mass_term(double a, double b, bool closed,
                                                              bool lower_tail) const {
    using detail_truncated::tail_term;
    const auto x = lower_tail ? tail_term<K>(parent, b, false) : limit_term<K>(a, closed, true);
    const auto y = lower_tail ? limit_term<K>(a, closed, false) : tail_term<K>(parent, b, true);
    if (y.lv - x.lv > detail_truncated::cancel_cut<D>() && summable(a, b, closed)) return summed_term<K>(a, b, closed);
    return detail_truncated::log_combine(x, y, true);
  }
};

/**
 * \ingroup distrib_truncated
 * \brief Builds the truncation of a distribution to \f$[\mathrm{lower}, \mathrm{upper}]\f$, checking the window.
 *
 * The window is first cut to the parent's support. A truncation of a truncation is built as one truncation at
 * the intersection of the two windows. A window that leaves out a cell the parent weighs with a parameter of
 * its own (an atom) is refused, since that parameter would have an identically zero score, with a message that
 * names the equivalent model; so is a window that holds no mass of the parent, or a single point, or whose
 * mass did not converge (a cumulative value of the parent that is NaN).
 * \tparam D Parent distribution type.
 * \param parent The wrapped distribution.
 * \param lower Lower bound, which belongs to the window unless \p lower_open is true.
 * \param upper Upper bound, which belongs to the window.
 * \param lower_open Whether the point \p lower is left out of the window (`truncated_distrib::lower_open`). The
 *        intersection with a parent's window keeps an open lower end where that end is the larger one or equal.
 * \return The wrapper, a \c truncated_distrib over the innermost parent.
 * \exception std::invalid_argument When the window is refused.
 */
template <class D>
auto truncated(const D& parent, double lower, double upper, bool lower_open = false) {
  static_assert(!distrib_is_censored<D>(),
                "truncated: cannot wrap a censored distribution; truncate the law first, then censor it");
  static_assert(!detail_truncated::is_unit_truncated<D>::value,
                "truncated: cannot wrap a unit_truncated_distrib; the window is the intersection, given in the two columns");
  if constexpr (detail_truncated::is_truncated<D>::value) {
    // the larger lower end decides; of two equal ones, an open one leaves the point out of the intersection
    const bool open = (lower_open && lower >= parent.lower) || (parent.lower_open && parent.lower >= lower);
    return truncated(parent.parent, std::fmax(lower, parent.lower), std::fmin(upper, parent.upper), open);
  } else {
    lower_open = lower_open && lower >= parent.support_lower();
    lower = std::fmax(lower, parent.support_lower());
    upper = std::fmin(upper, parent.support_upper());
    const truncated_distrib<D> t{.parent = parent, .lower = lower, .upper = upper, .lower_open = lower_open};
    const std::string left = lower_open ? "(" : "[";
    if (!(t.lower_end() < t.upper_end()))
      throw std::invalid_argument("truncated: the window " + left + std::to_string(lower) + ", " + std::to_string(upper) +
                                  "] within the support holds a single point or none, where no parameter is "
                                  "identified");
    for (int i = 0; i < detail_truncated::cell_points<D>(); ++i) {
      const double c = distrib_atom_point(parent, i);
      if (!t.inside(c)) throw std::invalid_argument(detail_truncated::killed_cell_message(c, lower, upper, lower_open));
    }
    const double lz = t.log_norm();
    if (lz != lz)
      throw std::invalid_argument("truncated: the parent's mass on the window " + left + std::to_string(lower) + ", " +
                                  std::to_string(upper) + "] did not converge (a cumulative value of the parent is NaN)");
    if (!(lz > -distrib_infinity))
      throw std::invalid_argument("truncated: the window " + left + std::to_string(lower) + ", " + std::to_string(upper) +
                                  "] holds no mass of the parent");
    return t;
  }
}

}  // namespace laplace::distrib
