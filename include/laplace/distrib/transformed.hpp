// A distribution carried through a fixed monotone map (laplace::distrib): the
// law of Y = g(X), with X following a parent distribution and g a scalar
// bijector (bijector/scalar.hpp).
//
// With D = [d1, d2] the closed domain of g and [a, b] the parent's support
// clipped to D, values of X outside D and atoms whose image under g is not
// finite are lost: the law keeps total mass M = P(X in D, g(X) finite) <= 1
// and the density is not divided by M. F(y) = P(X in D, g(X) <= y) and
// S(y) = P(X in D, g(X) > y), so F + S = M; a quantile above M and a draw
// whose X lies outside D are NaN. Truncating the parent to the domain of g
// before the transformation gives the law with total mass 1.
//
// With h = g^-1 the inverse map,
//
//   l(y; theta) = log f_X(h(y); theta) + log |h'(y)|.
//
// The map's own parameters (affine's location and scale, power's, Box-Cox's and
// Yeo-Johnson's exponent, softplus' sharpness, bounded's ends) are fixed values
// held in the bijector: they are not coordinates of theta, and n_params and the
// descriptors are the parent's. Only bijections are carried; a many-to-one map
// such as |x| is outside this wrapper.
//
// Since the Jacobian term carries no theta, everything in theta is the
// parent's, read at x = h(y):
//
//   d^K l / dtheta^K (y) = d^K l_X / dtheta^K (h(y)),    K = 1..6.
//
// The expected information and its derivatives are the parent's, over all
// values of X, those outside the domain of g included. When no mass is lost
// they are those of Y: for any function a of the observation,
// E_Y[a(h(Y))] = E_X[a(X)], because h(g(X)) = X, and the derivatives in theta
// of l_Y at y are those of l_X at h(y). A parent's atom keeps its mass under a
// bijection, so this covers a law with atoms too.
//
// Only the direction in y needs the chain rule. With x = h(y) and h^(m) the
// derivatives of the inverse map, Faa di Bruno's formula gives, for J >= 1,
//
//   d^J_y d^K_theta l(y) = sum over k = 1..J of d^k_x d^K_theta l_X(x) B_(J,k)(h'(y), ..., h^(J-k+1)(y))
//                          + [K = 0] d^J_y log |h'(y)|,
//
// with B_(J,k) the partial Bell polynomials of math/faa_di_bruno.hpp.
//
// When no mass is lost, the cumulative functions pass through with no
// difference formed: for an increasing map F_Y(y) = F_X(h(y)) and
// 1 - F_Y(y) = 1 - F_X(h(y)), while for a decreasing map the two sides swap,
// F_Y(y) = P(X >= h(y)) and 1 - F_Y(y) = P(X < h(y)), differing from the
// parent's tails only by the mass of an atom the parent may carry at h(y).
// When mass is lost, F(y) and S(y) are evaluated on the clipped interval [a, b]
// with lost atoms excluded, and the quantile is found by root finding (returning
// NaN above M). The direction is read once, by the builder, from the sign of g'
// at the parent's center (or at an interior point of (a, b) when the parent's
// center lies outside it), never from the map's name.
//
// The builder transformed() refuses a parent whose support has no open interval
// in common with the domain of g, a map whose derivative at the test point is
// neither positive nor negative, and a union of kinks in y longer than the
// eight points distrib_kinks holds; it also stores the images of the parent's
// atoms (NaN when not finite), which the device compares against instead of
// recomputing g(c), whose last bit may differ there. The aggregate itself
// checks nothing, so that it can be built inside a kernel; over a parent with
// atoms whoever builds it fills atom_image.
#pragma once

#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/generic_cdf.hpp>
#include <laplace/distrib/generic_expectation.hpp>
#include <laplace/distrib/generic_info.hpp>
#include <laplace/distrib/generic_quantile.hpp>
#include <laplace/distrib/generic_start.hpp>
#include <laplace/distrib/truncated.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/math/faa_di_bruno.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace laplace::distrib {

namespace detail_transformed {

// the parent under a type of its own, so that truncated_distrib may take a parent that is itself a truncation
template <class D>
struct window_parent : D {};
template <class D>
using windowed = std::conditional_t<detail_truncated::is_truncated<D>::value ||
                                        detail_truncated::is_unit_truncated<D>::value,
                                    window_parent<D>, D>;
// an interval of X between a and b; an open end leaves out the atom sitting on it
struct x_interval {
  double a, b;
  bool open_a, open_b, empty;
};

// an interior point of (a, b) and a width around it, used when the parent's center c is not strictly inside (a, b)
LAPLACE_HD void interior_point_and_width(double c, double s, double a, double b, double& pt, double& width) {
  const bool below = c <= a;
  const double dist = below ? a - c : c - b;
  const double t = Kokkos::fmin(s * s / (s + dist), 0.5 * (b - a));
  pt = below ? a + t : b - t;
  width = t;
}

// h^(k)(y) and d^k log |h'(y)| / dy^k, k = 1..6, through the bijector's one
// function per order
LAPLACE_HD double inverse_dk(const bijector::scalar_bijector& b, int k, double y) {
  switch (k) {
    case 1: return b.inverse_d1(y);
    case 2: return b.inverse_d2(y);
    case 3: return b.inverse_d3(y);
    case 4: return b.inverse_d4(y);
    case 5: return b.inverse_d5(y);
    default: return b.inverse_d6(y);
  }
}
LAPLACE_HD double inverse_log_jacobian_dk(const bijector::scalar_bijector& b, int k, double y) {
  switch (k) {
    case 1: return b.inverse_log_jacobian_d1(y);
    case 2: return b.inverse_log_jacobian_d2(y);
    case 3: return b.inverse_log_jacobian_d3(y);
    case 4: return b.inverse_log_jacobian_d4(y);
    case 5: return b.inverse_log_jacobian_d5(y);
    default: return b.inverse_log_jacobian_d6(y);
  }
}

// t += sum over k = k0..J of d^k_x d^K_theta l_X(x) B_(J,k)(hd)
template <int J, int K, int k, class D>
LAPLACE_HD void add_faa_di_bruno(sym_tensor<D::n_params, K>& t, const D& p, double x, const double* hd) {
  const double b = math::bell_partial(J, k, hd);
  const auto o = p.template logpdf_dy_dk<k, K>(x);
  for (int i = 0; i < t.size; ++i) t[i] += o[i] * b;
  if constexpr (k < J) add_faa_di_bruno<J, K, k + 1>(t, p, x, hd);
}

}  // namespace detail_transformed

/**
 * \ingroup distrib_transformed
 * \brief The law of \f$Y = g(X)\f$, with \f$X\f$ following a parent distribution and \f$g\f$ a fixed scalar bijector.
 *
 * Values of \f$X\f$ outside the closed domain \f$D\f$ of \f$g\f$ and atoms whose image is not finite are lost:
 * the law keeps total mass \f$M = P(X \in D, g(X)\text{ finite}) \le 1\f$ and its density is not divided by \f$M\f$.
 * A quantile above \f$M\f$ and a draw whose \f$X\f$ lies outside \f$D\f$ are NaN. Truncating the parent to the
 * domain of \f$g\f$ before the transformation gives the law with total mass 1.
 *
 * Build it with transformed(), which checks that the parent's support and the domain of \f$g\f$ share an open
 * interval, reads the direction of the map, and fills the images of the parent's atoms; the aggregate itself
 * checks nothing, so that one built on the host can be copied into a kernel.
 * \tparam D Parent distribution type, continuous.
 */
template <class D>
struct transformed_distrib {
  static_assert(D::kind == distrib_kind::continuous,
                "transformed_distrib carries a continuous parent: the image of a discrete law under a map is not "
                "supported on the integers, which is what the discrete routes sum over");
  static_assert(!distrib_is_censored<D>(),
                "transformed_distrib cannot wrap a censored distribution: transform the law first, then wrap it in "
                "censored_distrib");

  /// The wrapped distribution.
  D parent;
  /// The map \f$g\f$; its parameters are fixed values, independent of \f$\theta\f$.
  bijector::scalar_bijector map;
  /// Whether \f$g\f$ decreases, read by transformed() from the sign of \f$g'\f$.
  bool decreasing = false;
  /// The images \f$g(c_i)\f$ of the parent's atoms, computed once by transformed() on the host, so that an
  /// observation equal to an atom's image matches it bit for bit on every device (the platform's \f$g\f$ may
  /// differ in the last bit between host and device). An aggregate built without transformed() over a parent
  /// with atoms must fill them itself, with \f$g(c_i)\f$ computed where the observations were; left at zero,
  /// at_atom() and preimage() match only an observation equal to zero. Over a parent without atoms the field
  /// is unused.
  double atom_image[distrib_n_atoms<D>() > 0 ? distrib_n_atoms<D>() : 1] = {};

  /// Distribution kind, the parent's.
  static constexpr distrib_kind kind = D::kind;
  /// Number of natural parameters, the parent's: the map adds none.
  static constexpr int n_params = D::n_params;
  /// Descriptors of the parameters, the parent's.
  static constexpr const distrib_param_info* params = D::params;
  /// Number of atoms, the parent's, each carried to its image.
  static constexpr int n_atoms = distrib_n_atoms<D>();
  /// Differentiability order of \f$\log f\f$ in \f$y\f$ away from the kinks, the parent's; the order at a kink
  /// of the map (Yeo-Johnson's, 2) is reported by y_kinks().
  static constexpr int y_regularity = D::y_regularity;
  /// Number of per-unit data fields, the parent's (distrib_n_data()).
  static constexpr int n_data = distrib_n_data<D>();
  /// Whether the unit's data fields hold points of the response's scale, as the parent's (distrib_has_response_bounds()).
  static constexpr bool has_response_bounds = distrib_has_response_bounds<D>();
  /// Descriptors of the data fields, the parent's (null when it has none).
  static constexpr const distrib_data_info* data_fields = distrib_data_fields<D>();

  /**
   * \brief The law of one observation unit: this map, unchanged, over the parent's law of the unit.
   * \param theta The unit's parameters (the parent's).
   * \param fields The unit's data fields (the parent's).
   * \return A copy of this law whose parent is distrib_at_unit(parent, theta, fields).
   */
  LAPLACE_HD transformed_distrib at_unit(const double* theta, const double* fields) const {
    transformed_distrib t = *this;
    t.parent = distrib_at_unit(parent, theta, fields);
    return t;
  }
  /// \brief The parameters, the inverse of at_unit() in \f$\theta\f$ (host). \return The parent's, distrib_param_values(parent).
  std::array<double, n_params> param_values() const { return distrib_param_values(parent); }

  /**
   * \brief The point of the parent's scale that \f$y\f$ comes from.
   * \param y Observation point.
   * \return The parent's atom when \f$y\f$ is the image of one, so that no rounding of \f$h(g(c))\f$ moves it off
   *         the atom; \f$h(y)\f$ otherwise.
   */
  LAPLACE_HD double preimage(double y) const {
    for (int i = 0; i < n_atoms; ++i)
      if (y == atom_image[i]) return distrib_atom_point(parent, i);
    return map.inverse(y);
  }
  /// \brief Whether \f$y\f$ is the image of one of the parent's atoms. \param y Observation point. \return The answer.
  LAPLACE_HD bool at_atom(double y) const {
    for (int i = 0; i < n_atoms; ++i)
      if (y == atom_image[i]) return true;
    return false;
  }
  /// \brief Whether \f$y\f$ lies in the closed support. \param y Observation point. \return The answer.
  LAPLACE_HD bool inside(double y) const { return y >= support_lower() && y <= support_upper(); }
  /// \brief Whether the law may keep a total mass below 1 (parent support extending past the map's domain, or an atom whose image is not finite). \return The answer.
  LAPLACE_HD bool loses_mass() const {
    if (!(parent.support_lower() >= map.forward_domain_lower() &&
          parent.support_upper() <= map.forward_domain_upper()))
      return true;
    for (int i = 0; i < n_atoms; ++i)
      if (atom_image[i] != atom_image[i]) return true;
    return false;
  }

  /**
   * \brief Evaluates the log-density, or the log mass at the image of an atom.
   * \param y Observation point.
   * \return \f$\log f_X(h(y)) + \log|h'(y)|\f$; the parent's log mass at an atom's image; \f$-\infty\f$ outside
   *         the support or at the preimage of a lost atom.
   */
  LAPLACE_HD double logpdf(double y) const {
    if (!inside(y)) return -distrib_infinity;
    if (at_atom(y)) return parent.logpdf(preimage(y));
    const double x = map.inverse(y);
    if constexpr (n_atoms > 0) {
      if (at_lost_atom(x)) return -distrib_infinity;
    }
    return parent.logpdf(x) + map.inverse_log_jacobian(y);
  }

  /**
   * \brief Evaluates the derivatives of order \f$K\f$ of the log-density in the parameters.
   *
   * The parent's own, at \f$h(y)\f$: the Jacobian term carries no parameter. Zero outside the support or at the
   * preimage of a lost atom.
   * \tparam K Derivative order, \f$1 \le K \le 6\f$.
   * \param y Observation point.
   * \return The packed symmetric tensor of order \f$K\f$.
   */
  template <int K>
  LAPLACE_HD sym_tensor<n_params, K> logpdf_dk(double y) const {
    static_assert(K >= 1 && K <= 6, "orders one to six");
    if (!inside(y)) return sym_tensor<n_params, K>{};
    const double x = preimage(y);
    if constexpr (n_atoms > 0) {
      if (!at_atom(y) && at_lost_atom(x)) return sym_tensor<n_params, K>{};
    }
    return detail_generic::log_density_dk<K>(parent, x);
  }

  /// \brief First derivatives of the log-density. \param y Observation point. \return Order-1 tensor.
  LAPLACE_HD sym_tensor<n_params, 1> logpdf_d1(double y) const { return logpdf_dk<1>(y); }
  /// \brief Second derivatives of the log-density. \param y Observation point. \return Order-2 tensor.
  LAPLACE_HD sym_tensor<n_params, 2> logpdf_d2(double y) const { return logpdf_dk<2>(y); }
  /// \brief Third derivatives of the log-density. \param y Observation point. \return Order-3 tensor.
  LAPLACE_HD sym_tensor<n_params, 3> logpdf_d3(double y) const { return logpdf_dk<3>(y); }
  /// \brief Fourth derivatives of the log-density. \param y Observation point. \return Order-4 tensor.
  LAPLACE_HD sym_tensor<n_params, 4> logpdf_d4(double y) const { return logpdf_dk<4>(y); }
  /// \brief Fifth derivatives of the log-density. \param y Observation point. \return Order-5 tensor.
  LAPLACE_HD sym_tensor<n_params, 5> logpdf_d5(double y) const { return logpdf_dk<5>(y); }
  /// \brief Sixth derivatives of the log-density. \param y Observation point. \return Order-6 tensor.
  LAPLACE_HD sym_tensor<n_params, 6> logpdf_d6(double y) const { return logpdf_dk<6>(y); }

  /**
   * \brief Evaluates \f$J\f$ derivatives in \f$y\f$ and the tensor of order \f$K\f$ in the parameters.
   *
   * For \f$J \ge 1\f$ Faa di Bruno's formula over the parent's \f$\partial_x^k \partial_\theta^K l_X\f$ at
   * \f$x = h(y)\f$ and the derivatives of \f$h\f$, plus the derivative of \f$\log|h'|\f$ when \f$K = 0\f$. It
   * has no meaning at the image of an atom. A parent without this member makes the call an error.
   * \tparam J Derivative order in \f$y\f$.
   * \tparam K Derivative order in the parameters, \f$J + K \le 6\f$.
   * \param y Observation point inside the support.
   * \return The packed symmetric tensor of order \f$K\f$.
   */
  template <int J, int K>
  LAPLACE_HD sym_tensor<n_params, K> logpdf_dy_dk(double y) const {
    static_assert(J >= 0 && K >= 0 && J + K <= 6, "total order at most six");
    sym_tensor<n_params, K> t;
    if constexpr (J == 0) {
      if constexpr (K == 0) t[0] = logpdf(y);
      else t = logpdf_dk<K>(y);
    } else {
      double hd[J + 1];
      hd[0] = 0.0;
      for (int m = 1; m <= J; ++m) hd[m] = detail_transformed::inverse_dk(map, m, y);
      detail_transformed::add_faa_di_bruno<J, K, 1>(t, parent, map.inverse(y), hd);
      if constexpr (K == 0) t[0] += detail_transformed::inverse_log_jacobian_dk(map, J, y);
    }
    return t;
  }

  /**
   * \brief Evaluates the parent's own tail at \f$h(y)\f$, over all values of \f$X\f$, those outside the domain of \f$g\f$ included.
   *
   * On the same side for an increasing map and on the other side for a decreasing one, where the mass of an atom
   * at \f$h(y)\f$ moves to the side that holds it. The normal and Student scores read it, so that the score of
   * \f$Y\f$ is the score of \f$X\f$ (its opposite for a decreasing \f$g\f$).
   * \param y Observation point.
   * \param upper_tail \c true for the upper tail, \c false for the lower tail.
   * \return The value.
   */
  LAPLACE_HD double score_log_tail(double y, bool upper_tail) const {
    if (y < support_lower()) return upper_tail ? 0.0 : -distrib_infinity;
    if (!(y < support_upper())) return upper_tail ? -distrib_infinity : 0.0;
    const double x = preimage(y);
    if (!decreasing) return detail_truncated::tail_value(parent, x, upper_tail);
    // P(X >= x) = S(x) + p(x) for log F, P(X < x) = F(x) - p(x) for log(1 - F)
    const double t = detail_truncated::tail_value(parent, x, !upper_tail);
    if (!at_atom(y)) return t;
    return detail_truncated::log_combine_value(t, parent.logpdf(x), upper_tail);
  }

  /**
   * \brief Evaluates the derivatives of order \f$K\f$ of score_log_tail().
   *
   * The parent's own tail derivatives at \f$h(y)\f$, over all values of \f$X\f$, those outside the domain of
   * \f$g\f$ included; the normal and Student scores read it, so that the score of \f$Y\f$ is the score of \f$X\f$
   * (its opposite for a decreasing \f$g\f$). Zero outside the support.
   * \tparam K Derivative order, \f$1 \le K \le 6\f$.
   * \param y Observation point.
   * \param upper_tail \c true for the upper tail, \c false for the lower tail.
   * \return The packed symmetric tensor of order \f$K\f$.
   */
  template <int K>
  LAPLACE_HD sym_tensor<n_params, K> score_log_tail_dk(double y, bool upper_tail) const {
    static_assert(K >= 1 && K <= 6, "orders one to six");
    sym_tensor<n_params, K> t;
    if (y < support_lower() || !(y < support_upper())) return t;
    const double x = preimage(y);
    const bool side = decreasing ? !upper_tail : upper_tail;
    if (!decreasing || !at_atom(y)) return side ? distrib_log_ccdf_dk<K>(parent, x) : distrib_log_cdf_dk<K>(parent, x);
    const auto g = detail_truncated::log_combine(detail_truncated::tail_term<K>(parent, x, side),
                                                 detail_truncated::value_term<K>(parent, x), upper_tail);
    if (g.lv != g.lv) {  // a tail of the parent that did not converge
      for (int i = 0; i < t.size; ++i) t[i] = g.lv;
      return t;
    }
    if (!(g.lv > -distrib_infinity)) return t;
    for (int i = 0; i < t.size; ++i) t[i] = g.t.v[g.t.offset(K) + i];
    return t;
  }

  /**
   * \brief Evaluates \f$\log F(y)\f$ or \f$\log S(y)\f$, where \f$F(y) = P(X \in D, g(X) \le y)\f$ and \f$S(y) = P(X \in D, g(X) > y)\f$.
   *
   * When no mass is lost, equals score_log_tail(); otherwise evaluates the parent's mass on the clipped side with
   * lost atoms excluded.
   * \param y Observation point.
   * \param upper_tail \c true for \f$\log S\f$, \c false for \f$\log F\f$.
   * \return The value.
   */
  LAPLACE_HD double log_cdf_tail(double y, bool upper_tail) const {
    return loses_mass() ? kept_log_tail(y, upper_tail) : score_log_tail(y, upper_tail);
  }

  /// \brief Evaluates \f$\log F(y)\f$. \param y Observation point. \return The value.
  LAPLACE_HD double log_cdf(double y) const { return log_cdf_tail(y, false); }
  /// \brief Evaluates \f$\log S(y)\f$. \param y Observation point. \return The value.
  LAPLACE_HD double log_ccdf(double y) const { return log_cdf_tail(y, true); }
  /// \brief Evaluates \f$F(y)\f$. \param y Observation point. \return The value.
  LAPLACE_HD double cdf(double y) const { return math::exp(log_cdf(y)); }
  /// \brief Evaluates \f$S(y)\f$. \param y Observation point. \return The value.
  LAPLACE_HD double ccdf(double y) const { return math::exp(log_ccdf(y)); }

  /**
   * \brief Evaluates the derivatives of order \f$K\f$ of \f$\log F\f$ or of \f$\log S\f$.
   *
   * When no mass is lost, equals score_log_tail_dk(); otherwise evaluates the derivatives on the clipped side
   * with lost atoms excluded. Outside the support, those of \f$\log M\f$ on the side that holds the whole mass and
   * zero on the other.
   * \tparam K Derivative order, \f$1 \le K \le 6\f$.
   * \param y Observation point.
   * \param upper_tail \c true for \f$\log S\f$, \c false for \f$\log F\f$.
   * \return The packed symmetric tensor of order \f$K\f$.
   */
  template <int K>
  LAPLACE_HD sym_tensor<n_params, K> log_cdf_tail_dk(double y, bool upper_tail) const {
    static_assert(K >= 1 && K <= 6, "orders one to six");
    return loses_mass() ? kept_log_tail_dk<K>(y, upper_tail) : score_log_tail_dk<K>(y, upper_tail);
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
   * When no mass is lost, \f$g\f$ of the parent's quantile at \f$p\f$ for an increasing map, or \f$g\f$ of the
   * parent's upper quantile at \f$\log p\f$ for a decreasing map, so that a small \f$p\f$ is not lost in
   * \f$1 - p\f$; where \f$p\f$ falls in an atom's jump that quantile is the atom point. When mass is lost, solved by quantile_by_root(),
   * which returns quiet NaN for \f$p\f$ above the total mass \f$M\f$.
   * \param p Probability in \f$[0, 1]\f$.
   * \return The quantile, or quiet NaN above the total mass \f$M\f$.
   */
  LAPLACE_HD double quantile(double p) const {
    if (!(p > 0.0)) return p == 0.0 ? support_lower() : math::detail::quiet_nan();
    if (loses_mass()) return quantile_by_root(*this, p);
    if (!(p < 1.0)) return p == 1.0 ? support_upper() : math::detail::quiet_nan();
    if (!decreasing) return map.forward(distrib_quantile(parent, p));
    return map.forward(distrib_quantile_from_log_upper(parent, math::log(p)));
  }

  /**
   * \brief The expected information of \f$X\f$, over all its values, those outside the domain of \f$g\f$ included.
   * \return The parent's member, or the generic route over the parent.
   */
  LAPLACE_HD sym_tensor<n_params, 2> expected_info() const { return distrib_expected_info<0>(parent); }
  /// \brief Derivatives of order 1 of the expected information of \f$X\f$, over all its values, those outside the domain of \f$g\f$ included. \return The tensor.
  LAPLACE_HD expected_info_tensor<n_params, 1> expected_info_d1() const { return distrib_expected_info<1>(parent); }
  /// \brief Derivatives of order 2 of the expected information of \f$X\f$, over all its values, those outside the domain of \f$g\f$ included. \return The tensor.
  LAPLACE_HD expected_info_tensor<n_params, 2> expected_info_d2() const { return distrib_expected_info<2>(parent); }
  /// \brief Derivatives of order 3 of the expected information of \f$X\f$, over all its values, those outside the domain of \f$g\f$ included. \return The tensor.
  LAPLACE_HD expected_info_tensor<n_params, 3> expected_info_d3() const { return distrib_expected_info<3>(parent); }
  /// \brief Derivatives of order 4 of the expected information of \f$X\f$, over all its values, those outside the domain of \f$g\f$ included. \return The tensor.
  LAPLACE_HD expected_info_tensor<n_params, 4> expected_info_d4() const { return distrib_expected_info<4>(parent); }

  /**
   * \brief Position of atom \f$i\f$, the image of the parent's.
   * \param i Atom index.
   * \return \f$g\f$ of the parent's atom position, or NaN when the image is not finite.
   */
  LAPLACE_HD double atom_point(int i) const requires(distrib_n_atoms<D>() > 0) {
    return atom_image[i];
  }
  /**
   * \brief Log mass on atom \f$i\f$, the parent's, or \f$-\infty\f$ when the atom's image is not finite.
   * \param i Atom index.
   * \return The parent's log mass, or \f$-\infty\f$ when lost.
   */
  LAPLACE_HD double atom_log_mass(int i) const requires(distrib_n_atoms<D>() > 0) {
    if (atom_image[i] != atom_image[i]) return -distrib_infinity;
    return distrib_atom_log_mass(parent, i);
  }

  /**
   * \brief Returns a starting value: the parent's own, from the sample carried back through \f$h\f$.
   *
   * Each observation is mapped back before anything is summarized, so the parent reads the sample on its own
   * scale; no moment of \f$Y\f$ has to be pushed through \f$h\f$, which would not give the moment of \f$X\f$.
   * \param y The sample, every point inside the support.
   * \return A distribution of the same shape with the parent's parameters set.
   */
  transformed_distrib start_value(const std::vector<double>& y) const {
    std::vector<double> x(y.size());
    for (std::size_t i = 0; i < y.size(); ++i) x[i] = preimage(y[i]);
    transformed_distrib out = *this;
    out.parent = distrib_start_value(parent, x);
    return out;
  }

  /**
   * \brief The image under \f$g\f$ of an end of the parent's support.
   *
   * An end of the map's domain goes to the matching end of its image, read from the bijector's bounds rather
   * than by evaluating \f$g\f$ there, where a map may have no value (an infinite end); any other point is
   * \f$g(x)\f$.
   * \param x An end of the parent's support.
   * \return Its image.
   */
  LAPLACE_HD double end_image(double x) const {
    if (x == map.forward_domain_lower()) return decreasing ? map.inverse_domain_upper() : map.inverse_domain_lower();
    if (x == map.forward_domain_upper()) return decreasing ? map.inverse_domain_lower() : map.inverse_domain_upper();
    return map.forward(x);
  }
  /// \brief Lower end of the support. \return The image of the kept lower end, or of the kept upper end when \f$g\f$ decreases.
  LAPLACE_HD double support_lower() const {
    return end_image(decreasing ? kept_upper() : kept_lower());
  }
  /// \brief Upper end of the support. \return The image of the kept upper end, or of the kept lower end when \f$g\f$ decreases.
  LAPLACE_HD double support_upper() const {
    return end_image(decreasing ? kept_lower() : kept_upper());
  }
  /// \brief Rough location, for placing a quadrature. \return \f$g\f$ of the parent's center, or of an interior point of the kept interval when the law loses mass and the parent's center lies outside it.
  LAPLACE_HD double center() const {
    double pt, width;
    eval_center_scale(pt, width);
    return map.forward(pt);
  }
  /// \brief Rough spread, for placing a quadrature. \return The parent's scale (or the width at the interior point), pushed to first order: times \f$|g'|\f$ at that point.
  LAPLACE_HD double scale() const {
    double pt, width;
    eval_center_scale(pt, width);
    return width * Kokkos::fabs(map.forward_d1(pt));
  }

  /**
   * \brief Writes every non-smooth point of \f$\log f\f$ in \f$y\f$: the images of the parent's, then the map's own.
   * \param point Output buffer of sixteen doubles, sorted on return, no point repeated.
   * \param order The least order of continuity among them.
   * \return The number of points.
   */
  LAPLACE_HD int all_y_kinks(double* point, int& order) const {
    int n = 0;
    order = infinitely_smooth;
    auto add = [&](double v, int o) {
      for (int i = 0; i < n; ++i)
        if (point[i] == v) {
          order = o < order ? o : order;
          return;
        }
      point[n++] = v;
      order = o < order ? o : order;
    };
    const distrib_kinks pk = parent.y_kinks();
    for (int i = 0; i < pk.count; ++i) {
      const double img = map.forward(pk.point[i]);
      if (img == img) add(img, pk.continuous_order);
    }
    const bijector::bijector_kinks mk = map.inverse_kinks();
    for (int i = 0; i < mk.count; ++i) add(mk.point[i], mk.continuous_order);
    for (int i = 1; i < n; ++i)
      for (int j = i; j > 0 && point[j] < point[j - 1]; --j) {
        const double s = point[j];
        point[j] = point[j - 1];
        point[j - 1] = s;
      }
    return n;
  }

  /// \brief Non-smooth points of \f$\log f\f$ in \f$y\f$. \return At most eight, checked by transformed().
  LAPLACE_HD distrib_kinks y_kinks() const {
    double p[16];  // the parent's eight at most, plus the map's four
    int order;
    const int n = all_y_kinks(p, order);
    distrib_kinks k;
    k.count = n < 8 ? n : 8;
    for (int i = 0; i < k.count; ++i) k.point[i] = p[i];
    k.continuous_order = n > 0 ? order : 0;
    return k;
  }
  /**
   * \brief Non-smooth points of a parameter placed by the observation.
   * \param j Parameter index.
   * \param y Observation point.
   * \return The parent's, at \f$h(y)\f$.
   */
  LAPLACE_HD distrib_kinks param_kinks(int j, double y) const { return parent.param_kinks(j, preimage(y)); }

 private:
  LAPLACE_HD double kept_lower() const { return Kokkos::fmax(parent.support_lower(), map.forward_domain_lower()); }
  LAPLACE_HD double kept_upper() const { return Kokkos::fmin(parent.support_upper(), map.forward_domain_upper()); }

  LAPLACE_HD bool at_lost_atom(double x) const {
    for (int i = 0; i < n_atoms; ++i)
      if (atom_image[i] != atom_image[i] && x == distrib_atom_point(parent, i)) return true;
    return false;
  }

  LAPLACE_HD void eval_center_scale(double& pt, double& width) const {
    const double c = parent.center(), s = parent.scale();
    const double a = kept_lower(), b = kept_upper();
    if (loses_mass() && !(c > a && c < b)) {
      detail_transformed::interior_point_and_width(c, s, a, b, pt, width);
    } else {
      pt = c;
      width = s;
    }
  }

  LAPLACE_HD detail_transformed::x_interval side(double y, bool upper) const {
    const double a = kept_lower(), b = kept_upper();
    if (y < support_lower()) return {a, b, false, false, !upper};
    if (!(y < support_upper())) return {a, b, false, false, upper};
    double x = preimage(y);
    x = x < a ? a : (x > b ? b : x);
    if (upper != decreasing) return {x, b, !decreasing, false, false};
    return {a, x, false, decreasing, false};
  }

  LAPLACE_HD truncated_distrib<detail_transformed::windowed<D>> kept_window(
      const detail_transformed::x_interval& s) const {
    bool lo_open = s.open_a;
    if constexpr (n_atoms > 0) {
      for (int i = 0; i < n_atoms; ++i)
        if (atom_image[i] != atom_image[i] && distrib_atom_point(parent, i) == s.a) lo_open = true;
    }
    return truncated_distrib<detail_transformed::windowed<D>>{
        .parent = detail_transformed::windowed<D>{parent},
        .lower = s.a,
        .upper = s.b,
        .lower_open = lo_open};
  }

  LAPLACE_HD bool subtract_atom(int i, const detail_transformed::x_interval& s) const {
    const double c = distrib_atom_point(parent, i);
    const bool lost = atom_image[i] != atom_image[i];
    return c > s.a && ((lost && c < s.b) || (c == s.b && (lost || s.open_b)));
  }

  LAPLACE_HD double kept_log_tail(double y, bool upper) const {
    const detail_transformed::x_interval s = side(y, upper);
    if (s.empty || !(s.a <= s.b)) return -distrib_infinity;
    const auto w = kept_window(s);
    double m = w.log_norm();
    if (m != m) return m;
    if constexpr (n_atoms > 0) {
      for (int i = 0; i < n_atoms; ++i) {
        if (subtract_atom(i, s)) m = detail_truncated::log_combine_value(m, distrib_atom_log_mass(parent, i), true);
      }
    }
    return m;
  }

  template <int K>
  LAPLACE_HD sym_tensor<n_params, K> kept_log_tail_dk(double y, bool upper) const {
    sym_tensor<n_params, K> t;
    const detail_transformed::x_interval s = side(y, upper);
    if (s.empty || !(s.a <= s.b)) return t;
    const auto w = kept_window(s);
    auto g = w.template log_norm_term<K>();
    if (g.lv == g.lv) {
      if constexpr (n_atoms > 0) {
        for (int i = 0; i < n_atoms; ++i) {
          if (subtract_atom(i, s)) {
            g = detail_truncated::log_combine(g, detail_truncated::value_term<K>(parent, distrib_atom_point(parent, i)),
                                              true);
          }
        }
      }
    }
    if (g.lv != g.lv) {
      for (int i = 0; i < t.size; ++i) t[i] = g.lv;
      return t;
    }
    if (!(g.lv > -distrib_infinity)) return t;
    for (int i = 0; i < t.size; ++i) t[i] = g.t.v[g.t.offset(K) + i];
    return t;
  }
};

/**
 * \ingroup distrib_transformed
 * \brief Builds the law of \f$g(X)\f$, checking that the parent's support and the domain of \f$g\f$ share an open interval.
 *
 * Values of \f$X\f$ outside the closed domain \f$D\f$ of \f$g\f$ and atoms whose image is not finite are lost:
 * the law keeps total mass \f$M = P(X \in D, g(X)\text{ finite}) \le 1\f$ and its density is not divided by \f$M\f$.
 * A quantile above \f$M\f$ and a draw whose \f$X\f$ lies outside \f$D\f$ are NaN. Truncating the parent to the
 * domain of \f$g\f$ before the transformation gives the law with total mass 1.
 *
 * Refuses a parent whose support and the closed domain of \f$g\f$ have no open interval in common, a map that is
 * not strictly monotone at the test point, and more than eight non-smooth points in \f$y\f$ (those of the parent
 * carried through \f$g\f$ together with the map's own), which is all that distrib_kinks holds.
 * \tparam D Parent distribution type, continuous.
 * \param parent The wrapped distribution.
 * \param map The map \f$g\f$, with its parameters fixed.
 * \return The wrapper.
 * \exception std::invalid_argument When the law is refused.
 */
template <class D>
transformed_distrib<D> transformed(const D& parent, const bijector::scalar_bijector& map) {
  const double lo = parent.support_lower(), hi = parent.support_upper();
  const double dlo = map.forward_domain_lower(), dhi = map.forward_domain_upper();
  const double a = std::fmax(lo, dlo), b = std::fmin(hi, dhi);
  if (!(a < b))
    throw std::invalid_argument("transformed: the parent's support [" + std::to_string(lo) + ", " +
                                std::to_string(hi) + "] and the domain [" + std::to_string(dlo) + ", " +
                                std::to_string(dhi) + "] of the map have no interval in common");
  transformed_distrib<D> t{.parent = parent, .map = map, .decreasing = false};
  for (int i = 0; i < distrib_n_atoms<D>(); ++i) {
    const double img = map.forward(distrib_atom_point(parent, i));
    t.atom_image[i] = std::isfinite(img) ? img : math::detail::quiet_nan();
  }
  double pt = parent.center(), width = parent.scale();
  if (t.loses_mass() && !(pt > a && pt < b)) detail_transformed::interior_point_and_width(pt, width, a, b, pt, width);
  const double slope = map.forward_d1(pt);
  if (!(slope > 0.0 || slope < 0.0))
    throw std::invalid_argument("transformed: the map's derivative at " + std::to_string(pt) + " is " +
                                std::to_string(slope) + ", so its direction cannot be read there");
  t.decreasing = slope < 0.0;
  double p[16];
  int order;
  const int n = t.all_y_kinks(p, order);
  if (n > 8)
    throw std::invalid_argument("transformed: the parent's non-smooth points in y carried through the map, together "
                                "with the map's own, are " + std::to_string(n) +
                                ", and a distribution declares at most eight");
  return t;
}

}  // namespace laplace::distrib
