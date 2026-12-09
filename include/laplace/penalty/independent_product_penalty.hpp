// The penalty reading of univariate laws (through univariate_as_multivariate)
// and of their independent products (note/penalties.md sections 5a and 9, step
// 2): the specializations of distrib_penalty_traits that let distrib_penalty
// take them. Lasso is laplace1 or laplace2, the elastic net enet, the Student penalty
// student_t1 or student_t2, the pseudo-Huber penalty pseudohuber, the ridge
// gaussian1 or gaussian2; repeated over the coefficients by
// independent_product_distrib.
//
// The descriptors of univariate_as_multivariate<D> follow from D: the
// regularity in beta is D::y_regularity, a kink (y_regularity finite) sits on
// each coordinate, the regularity in theta is the least of D's scalar
// parameters. The weak-convexity constant rho = sup(-pen'') is the law's own
// (distrib/weak_convexity.hpp); the scale-mixture representation, which D's
// declarations do not say, is written per law in univariate_penalty_reading<D>
// (none by default).
#pragma once

#include <laplace/distrib/enet.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/gaussian2.hpp>
#include <laplace/distrib/independent_product.hpp>
#include <laplace/distrib/laplace1.hpp>
#include <laplace/distrib/laplace2.hpp>
#include <laplace/distrib/mvpowerexp1.hpp>
#include <laplace/distrib/mvpowerexp2.hpp>
#include <laplace/distrib/powerexp.hpp>
#include <laplace/distrib/pseudohuber.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/student_t2.hpp>
#include <laplace/distrib/univariate_as_multivariate.hpp>
#include <laplace/distrib/weak_convexity.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#include <cstring>
#include <initializer_list>
#include <type_traits>

namespace laplace::penalty {

/**
 * \ingroup distrib_independent_product
 * \brief What the declarations of a univariate law `D` do not say about its penalty: the scale mixture and any finite-slope kink.
 *
 * None for a general `D`; specialized for laplace1, laplace2, enet, student_t1, student_t2,
 * pseudohuber, gaussian1, gaussian2 and powerexp. For laplace1, laplace2 and enet the
 * specialization also supplies `kink_slope(theta)`. The weak-convexity constant \f$\rho\f$ is the
 * law's own, `distrib::distrib_weak_convexity_reading<D>` (distrib/weak_convexity.hpp).
 *
 * \tparam D Univariate distribution.
 */
template <class D>
struct univariate_penalty_reading {
  /// None declared.
  static constexpr penalty_scale_mixture scale_mixture = penalty_scale_mixture::none;
};

/// \ingroup distrib_independent_product
/// \brief Lasso, \f$|\beta - \mu| / \sigma\f$: convex, an exponential mixture of normal variances.
template <>
struct univariate_penalty_reading<distrib::laplace1_distrib> {
  /// Exponential law of the variance.
  static constexpr penalty_scale_mixture scale_mixture = penalty_scale_mixture::exponential_variance;
  /// \return The rate \f$1/\sigma\f$ of the kink term \f$|\beta - \mu|/\sigma\f$.
  LAPLACE_HD static double l1_rate(const double* theta) { return 1.0 / theta[0]; }
  /**
   * \brief Kink position relative to \f$\mu\f$ and rate of the Laplace1 penalty.
   * \param theta Hyperparameters holding the scale \f$\sigma\f$.
   * \return Location \f$0\f$ and rate \f$1/\sigma\f$ (the remainder is constant in \f$\beta\f$).
   */
  LAPLACE_HD static penalty_kink_slope kink_slope(const double* theta) { return {0.0, 1.0 / theta[0]}; }
};

/// \ingroup distrib_independent_product
/// \brief Lasso with a rate, \f$\lambda |\beta - \mu|\f$: convex, an exponential mixture of normal variances.
template <>
struct univariate_penalty_reading<distrib::laplace2_distrib> {
  /// Exponential law of the variance.
  static constexpr penalty_scale_mixture scale_mixture = penalty_scale_mixture::exponential_variance;
  /// \return The rate \f$\lambda\f$ of the kink term \f$\lambda |\beta - \mu|\f$.
  LAPLACE_HD static double l1_rate(const double* theta) { return theta[0]; }
  /**
   * \brief Kink position relative to \f$\mu\f$ and rate of the Laplace2 penalty.
   * \param theta Hyperparameters holding the rate \f$\lambda\f$.
   * \return Location \f$0\f$ and rate \f$\lambda\f$ (the remainder is constant in \f$\beta\f$).
   */
  LAPLACE_HD static penalty_kink_slope kink_slope(const double* theta) { return {0.0, theta[0]}; }
};

/// \ingroup distrib_independent_product
/// \brief Elastic net: convex, no scale mixture declared.
template <>
struct univariate_penalty_reading<distrib::enet_distrib> {
  /// None declared.
  static constexpr penalty_scale_mixture scale_mixture = penalty_scale_mixture::none;
  /**
   * \brief Kink position relative to \f$\mu\f$ and rate of the elastic-net penalty.
   *
   * The remainder in \f$\beta\f$ is \f$\frac{1}{2} c z^2\f$ plus a constant, where
   * \f$c = \lambda(1 - \alpha)\f$ and \f$z = \beta - \mu\f$, which is \f$C^\infty\f$.
   *
   * \param theta Hyperparameters \f$(\lambda, \alpha)\f$.
   * \return Location \f$0\f$ and rate \f$a = \lambda\alpha\f$.
   */
  LAPLACE_HD static penalty_kink_slope kink_slope(const double* theta) { return {0.0, theta[0] * theta[1]}; }
};

/// \ingroup distrib_independent_product
/// \brief Pseudo-Huber: convex, no scale mixture declared.
template <>
struct univariate_penalty_reading<distrib::pseudohuber_distrib> {
  /// None declared.
  static constexpr penalty_scale_mixture scale_mixture = penalty_scale_mixture::none;
};

/// \ingroup distrib_independent_product
/// \brief Ridge with standard deviation \f$\sigma\f$: convex.
template <>
struct univariate_penalty_reading<distrib::gaussian1_distrib> {
  /// None declared (a normal is its own mixture).
  static constexpr penalty_scale_mixture scale_mixture = penalty_scale_mixture::none;
};

/// \ingroup distrib_independent_product
/// \brief Ridge with variance \f$v\f$: convex.
template <>
struct univariate_penalty_reading<distrib::gaussian2_distrib> {
  /// None declared (a normal is its own mixture).
  static constexpr penalty_scale_mixture scale_mixture = penalty_scale_mixture::none;
};

/**
 * \ingroup distrib_independent_product
 * \brief Student penalty with scale \f$\sigma\f$: \f$\rho = (\nu + 1)/(8 \nu \sigma^2)\f$.
 *
 * With \f$u = (\beta - \mu)^2 / (\nu \sigma^2)\f$ the second derivative is
 * \f$\mathrm{pen}'' = \frac{\nu + 1}{\nu \sigma^2} \frac{1 - u}{(1 + u)^2}\f$,
 * whose least value, at \f$u = 3\f$, is \f$-(\nu + 1)/(8 \nu \sigma^2)\f$.
 */
template <>
struct univariate_penalty_reading<distrib::student_t1_distrib> {
  /// Inverse-gamma law of the variance.
  static constexpr penalty_scale_mixture scale_mixture = penalty_scale_mixture::inverse_gamma_variance;
};

/**
 * \ingroup distrib_independent_product
 * \brief Student penalty with standard deviation \f$\sigma\f$: \f$\rho = (\nu + 1)/(8 (\nu - 2) \sigma^2)\f$.
 *
 * The scale is \f$s = \sigma\sqrt{(\nu - 2)/\nu}\f$, and \f$\rho = (\nu + 1)/(8 \nu s^2)\f$
 * as for `student_t1_distrib`.
 */
template <>
struct univariate_penalty_reading<distrib::student_t2_distrib> {
  /// Inverse-gamma law of the variance.
  static constexpr penalty_scale_mixture scale_mixture = penalty_scale_mixture::inverse_gamma_variance;
};

/**
 * \ingroup distrib_independent_product
 * \brief Power exponential penalty \f$|(\beta - \mu)/s|^p\f$: \f$\rho = 0\f$ for \f$p \ge 1\f$, \f$+\infty\f$ below (the bridge).
 *
 * For \f$p < 1\f$, \f$\mathrm{pen}'' = p(p-1)|z|^{p-2}/s^2\f$ is unbounded below at the location.
 */
template <>
struct univariate_penalty_reading<distrib::powerexp_distrib> {
  /// None declared.
  static constexpr penalty_scale_mixture scale_mixture = penalty_scale_mixture::none;
};

namespace detail_penalty {
// whether univariate_penalty_reading<D> declares a kink of finite slope; a named
// concept, since nvcc rejects the same requires-expression written inline
template <class D>
concept has_kink_slope_reading = requires(const double* t) { univariate_penalty_reading<D>::kink_slope(t); };

template <class D>
constexpr int least_theta_regularity() {
  int r = distrib::infinitely_smooth;
  for (int j = 1; j < D::n_params; ++j)
    if (D::params[j].regularity < r) r = D::params[j].regularity;
  return r;
}
}  // namespace detail_penalty

/**
 * \ingroup distrib_independent_product
 * \brief Descriptors of the penalty of a univariate law `D` read as a multivariate law of dimension 1.
 * \tparam D Univariate distribution.
 */
template <class D>
struct distrib_penalty_traits<distrib::univariate_as_multivariate<D>> {
  /// Regularity in \f$\beta\f$: that of \f$\log f_D\f$ in \f$y\f$.
  static constexpr int beta_regularity = D::y_regularity;
  /// Kinks: on the coordinate when \f$\log f_D\f$ is not smooth in \f$y\f$.
  static constexpr penalty_kink_geometry kinks =
      D::y_regularity == distrib::infinitely_smooth ? penalty_kink_geometry::none : penalty_kink_geometry::per_coordinate;
  /**
   * \brief Kink slope kind of `univariate_as_multivariate<D>`.
   *
   * Equals `finite` when `univariate_penalty_reading<D>` declares `kink_slope`
   * (`laplace1_distrib`, `laplace2_distrib`, `enet_distrib`), `infinite` for any
   * other law with kinks, and `none` for a smooth law. For `powerexp_distrib` with
   * shape \f$p\f$, `kink_slope_kind` is `infinite` for every \f$p\f$, the worst case,
   * just as `beta_regularity` is: \f$p < 1\f$ has a cusp and \f$1 < p < 2\f$ has an
   * unbounded second derivative at the location. The lasso is written with
   * `laplace1_distrib` or `laplace2_distrib`.
   */
  static constexpr penalty_kink_slope_kind kink_slope_kind =
      kinks == penalty_kink_geometry::none   ? penalty_kink_slope_kind::none
      : detail_penalty::has_kink_slope_reading<D> ? penalty_kink_slope_kind::finite
                                                  : penalty_kink_slope_kind::infinite;
  /**
   * \brief Position relative to \f$\mu\f$ and rate of the kink on coordinate `j`.
   * \param theta Parameters of `D` after the location.
   * \param j Coordinate index (\f$0\f$).
   * \return Location \f$0\f$ and the rate from `univariate_penalty_reading<D>`, or `{0.0, 0.0}` for \f$j \ne 0\f$.
   */
  LAPLACE_HD static penalty_kink_slope kink_slope(const distrib::univariate_as_multivariate<D>&, const double* theta,
                                                  int j)
    requires detail_penalty::has_kink_slope_reading<D>
  {
    if (j != 0) return {0.0, 0.0};
    return univariate_penalty_reading<D>::kink_slope(theta);
  }
  /// Structure: one coordinate.
  static constexpr penalty_structure structure = penalty_structure::separable;
  /// Regularity in \f$\theta\f$: the least over the scalar parameters of `D`.
  static constexpr int theta_regularity = detail_penalty::least_theta_regularity<D>();
  /// Not a quadratic penalty with a linear precision.
  static constexpr bool q_linear_in_theta = false;
  /// Scale mixture, from `univariate_penalty_reading<D>`.
  static constexpr penalty_scale_mixture scale_mixture = univariate_penalty_reading<D>::scale_mixture;
  /**
   * \param m The law, whose prototype holds what is not a parameter.
   * \param theta Parameters of `D` after the location.
   * \return \f$\rho\f$ of `D` at \f$\theta\f$, from `distrib::distrib_weak_convexity_reading<D>` (it does not depend on the location).
   */
  LAPLACE_HD static double weak_convexity(const distrib::univariate_as_multivariate<D>& m, const double* theta)
    requires distrib::has_weak_convexity_reading<D>
  {
    double p[D::n_params];
    p[0] = 0.0;
    for (int j = 1; j < D::n_params; ++j) p[j] = theta[j - 1];
    D d = m.prototype;
    std::memcpy(static_cast<void*>(&d), p, sizeof p);
    return distrib::distrib_weak_convexity(d);
  }
};

namespace detail_penalty {
/// Descriptors shared by the penalties of mvpowerexp1 and mvpowerexp2 (note/penalties.md section 5g).
template <class M>
struct mvpowerexp_penalty_traits {
  /// Regularity in \f$\beta\f$: 0, the worst case over the shape (the radial kink at the location).
  static constexpr int beta_regularity = 0;
  /// Kinks: radial, at the location.
  static constexpr penalty_kink_geometry kinks = penalty_kink_geometry::radial;
  /// Kink slope: `infinite`, the worst case over the shape (a radial kink has no per-coordinate rate).
  static constexpr penalty_kink_slope_kind kink_slope_kind = penalty_kink_slope_kind::infinite;
  /// Structure: coupled through the matrix.
  static constexpr penalty_structure structure = penalty_structure::coupled;
  /// Regularity in \f$\theta\f$: \f$C^\infty\f$.
  static constexpr int theta_regularity = distrib::infinitely_smooth;
  /// Not a quadratic penalty.
  static constexpr bool q_linear_in_theta = false;
  /// Scale mixture: none declared.
  static constexpr penalty_scale_mixture scale_mixture = penalty_scale_mixture::none;
  /**
   * \brief \f$\rho = 0\f$ for a shape \f$\beta \ge 1/2\f$ (convex), \f$+\infty\f$ below.
   * \param m The distribution, whose structure locates the shape in \f$\theta\f$.
   * \param theta Hyperparameters, the shape at index `m.structure.n_params()`.
   * \return \f$\rho\f$.
   */
  LAPLACE_HD static double weak_convexity(const M& m, const double* theta) {
    return theta[m.structure.n_params()] >= 0.5 ? 0.0 : distrib::distrib_infinity;
  }
};
}  // namespace detail_penalty

/**
 * \ingroup penalty_distrib_penalty
 * \brief Descriptors of the penalty of `distrib::mvpowerexp1_distrib<S>`: radial kink, \f$\rho\f$ from the shape.
 * \tparam S Matrix structure.
 */
template <class S>
struct distrib_penalty_traits<distrib::mvpowerexp1_distrib<S>>
    : detail_penalty::mvpowerexp_penalty_traits<distrib::mvpowerexp1_distrib<S>> {};

/**
 * \ingroup penalty_distrib_penalty
 * \brief Descriptors of the penalty of `distrib::mvpowerexp2_distrib<S>`: radial kink, \f$\rho\f$ from the shape.
 * \tparam S Matrix structure.
 */
template <class S>
struct distrib_penalty_traits<distrib::mvpowerexp2_distrib<S>>
    : detail_penalty::mvpowerexp_penalty_traits<distrib::mvpowerexp2_distrib<S>> {};

namespace detail_penalty {
template <class E>
constexpr E largest(std::initializer_list<E> l) {
  E m = *l.begin();
  for (E e : l) m = int(e) > int(m) ? e : m;
  return m;
}
constexpr int least(std::initializer_list<int> l) {
  int m = *l.begin();
  for (int e : l) m = e < m ? e : m;
  return m;
}
}  // namespace detail_penalty

/**
 * \ingroup distrib_independent_product
 * \brief Descriptors of the penalty of an independent product, from those of its components.
 *
 * Regularities are the least over the components; the kink geometry is the
 * most general one present (none, per coordinate, radial, linear map); the kink
 * slope kind is `none` when no component has a kink, `infinite` when any is
 * `infinite`, and `finite` otherwise; the structure is separable when every
 * component is, grouped otherwise; \f$Q\f$ is linear in the weights when it is
 * in every component; the scale mixture is that of the component when there is
 * one component type, none otherwise; \f$\rho\f$ is the largest over the
 * parameter sets of all components.
 *
 * \tparam M Component distributions, each with its `distrib_penalty_traits`.
 */
template <class... M>
struct distrib_penalty_traits<distrib::independent_product_distrib<M...>> {
  /// Regularity in \f$\beta\f$: the least over the components.
  static constexpr int beta_regularity = detail_penalty::least({distrib_penalty_traits<M>::beta_regularity...});
  /// Kinks: the most general geometry among the components.
  static constexpr penalty_kink_geometry kinks = detail_penalty::largest({distrib_penalty_traits<M>::kinks...});
  /// Kink slope: `none` when no component has a kink, `infinite` when any is `infinite`, `finite` otherwise.
  static constexpr penalty_kink_slope_kind kink_slope_kind =
      detail_penalty::largest({distrib_penalty_traits<M>::kink_slope_kind...});

  /**
   * \brief Position relative to the location and rate of the kink on coordinate `j` at `theta`.
   *
   * Present when `kink_slope_kind` is `penalty_kink_slope_kind::finite`. Evaluates the
   * kink of the component and copy holding coordinate `j` at that copy's parameter set.
   * Each set's \f$\theta\f$ is gathered into a buffer of 32 doubles; a component with
   * `theta_size() > 32` gives quiet NaN for both location and rate.
   *
   * \param m The product distribution.
   * \param theta Hyperparameters, param-major, length `m.theta_size()`.
   * \param j Coordinate index, \f$0 \le j <\f$ `m.dim()`.
   * \return Kink position relative to the location and rate, or `{0.0, 0.0}` on a component without a kink.
   */
  LAPLACE_HD static penalty_kink_slope kink_slope(const distrib::independent_product_distrib<M...>& m,
                                                  const double* theta, int j)
    requires(kink_slope_kind == penalty_kink_slope_kind::finite)
  {
    penalty_kink_slope k{0.0, 0.0};
    const double* tk = theta;
    int start = 0;
    bool done = false;
    m.each([&](const auto& c, auto) {
      using Mk = std::remove_cvref_t<decltype(c.distribution)>;
      const int dk = c.distribution.dim(), q = c.distribution.theta_size();
      if (!done && j < start + c.copies * dk) {
        done = true;
        if constexpr (distrib_penalty_traits<Mk>::kink_slope_kind == penalty_kink_slope_kind::finite) {
          const int copy = (j - start) / dk;
          double buf[32];
          if (q > 32) {
            k = {Kokkos::Experimental::quiet_NaN_v<double>, Kokkos::Experimental::quiet_NaN_v<double>};
          } else {
            distrib::independent_product_distrib<M...>::gather_set_theta(c, tk, c.set(copy), buf);
            k = distrib_penalty_traits<Mk>::kink_slope(c.distribution, buf, j - start - copy * dk);
          }
        }
      }
      start += c.copies * dk;
      tk += c.n_sets * q;
    });
    return k;
  }
  /// Structure: separable when every component is, grouped by copies otherwise.
  static constexpr penalty_structure structure =
      ((distrib_penalty_traits<M>::structure == penalty_structure::separable) && ...) ? penalty_structure::separable
                                                                                     : penalty_structure::grouped;
  /// Regularity in \f$\theta\f$: the least over the components.
  static constexpr int theta_regularity = detail_penalty::least({distrib_penalty_traits<M>::theta_regularity...});
  /// \f$Q\f$ linear in the weights when it is in every component.
  static constexpr bool q_linear_in_theta = (distrib_penalty_traits<M>::q_linear_in_theta && ...);
  /// Scale mixture: that of the single component type, none for several.
  static constexpr penalty_scale_mixture scale_mixture =
      sizeof...(M) == 1 ? detail_penalty::largest({distrib_penalty_traits<M>::scale_mixture...})
                        : penalty_scale_mixture::none;

  /**
   * \brief \f$\rho\f$, the largest over the parameter sets of every component.
   *
   * Each set's \f$\theta\f$ is gathered into a buffer of 32 doubles; a
   * component with a longer \f$\theta\f$ gives \f$+\infty\f$ (pen'' not bounded),
   * a safe value.
   *
   * \param m The product.
   * \param theta Its parameters, param-major, length `m.theta_size()`.
   * \return \f$\rho\f$.
   */
  LAPLACE_HD static double weak_convexity(const distrib::independent_product_distrib<M...>& m, const double* theta) {
    double rho = 0.0;
    const double* tk = theta;
    m.each([&](const auto& c, auto) {
      using Mk = std::remove_cvref_t<decltype(c.distribution)>;
      const int q = c.distribution.theta_size();
      // ponytail: fixed 32-double buffer; a component with more theta reports +infinity, a buffer in w if one needs it
      double buf[32];
      for (int h = 0; h < c.n_sets; ++h) {
        double r = distrib::distrib_infinity;
        if (q <= 32) {
          distrib::independent_product_distrib<M...>::gather_set_theta(c, tk, h, buf);
          if constexpr (requires { distrib_penalty_traits<Mk>::weak_convexity(c.distribution, buf); })
            r = distrib_penalty_traits<Mk>::weak_convexity(c.distribution, buf);
          else
            r = distrib_penalty_traits<Mk>::weak_convexity(buf);
        }
        rho = r > rho ? r : rho;
      }
      tk += c.n_sets * q;
    });
    return rho;
  }
};

}  // namespace laplace::penalty
