#pragma once

// The nonlinear pointwise nodes of the general route (laplace::engine): functions
// of a few values of the same unit, walked for each unit with a switch on their
// kind. One function per derivative order, each computing only its own order.
//
//   link  o = g^-1(u), g a scalar_bijector (bijector/scalar.hpp):
//         the inverse link from a predictor to a parameter

#include <laplace/basis/bspline.hpp>
#include <laplace/basis/legendre.hpp>
#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/core/config.hpp>

#include <Kokkos_Core.hpp>

#include <cfloat>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_nodes
 * \brief Kind of a nonlinear pointwise node.
 *
 * Selects whether a pointwise_node evaluates the inverse of a scalar bijector (`link`),
 * a basis expansion of one input value (`smooth_of_value`), the Box-Cox transform of a
 * positive data column (`box_cox_of_data`), the log-Jacobian of that transform
 * (`box_cox_log_jacobian`), a compiled formula expression (`formula`), the Yeo-Johnson
 * transform of a real data column (`yeo_johnson_of_data`), or the log-Jacobian of that
 * transform (`yeo_johnson_log_jacobian`).
 * A `box_cox_of_data` node evaluates \f$(y^\lambda - 1)/\lambda\f$ for data value \f$y > 0\f$
 * and input \f$\lambda\f$. A `box_cox_log_jacobian` node evaluates \f$(\lambda - 1)\log y\f$
 * for data value \f$y > 0\f$ and input \f$\lambda\f$.
 * A `yeo_johnson_of_data` node evaluates \f$((y + 1)^\lambda - 1)/\lambda\f$ for \f$y \ge 0\f$
 * and \f$-((1 - y)^{2 - \lambda} - 1)/(2 - \lambda)\f$ for \f$y < 0\f$. A
 * `yeo_johnson_log_jacobian` node evaluates \f$(\lambda - 1)\,\mathrm{sgn}(y)\log(1 + |y|)\f$
 * with \f$\mathrm{sgn}(y) = 1\f$ for \f$y \ge 0\f$ and \f$-1\f$ for \f$y < 0\f$.
 *
 * \see pointwise_node, smooth_of_value_node_type, box_cox_of_data_node_type, box_cox_log_jacobian_node_type, formula_node_type, yeo_johnson_of_data_node_type, yeo_johnson_log_jacobian_node_type, is_response_transform(), \ref engine
 */
enum class pointwise_node_kind : int {
  link = 0,
  smooth_of_value = 1,
  box_cox_of_data = 2,
  box_cox_log_jacobian = 3,
  formula = 4,
  yeo_johnson_of_data = 5,
  yeo_johnson_log_jacobian = 6
};

/**
 * \ingroup engine_nodes_response
 * \brief Whether `kind` is one of the nodes that feed the response or its log-Jacobian.
 * \param kind Kind of a pointwise node.
 * \return `true` for `box_cox_of_data`, `box_cox_log_jacobian`, `yeo_johnson_of_data`, and
 *         `yeo_johnson_log_jacobian`.
 * \see pointwise_node_kind, \ref engine
 */
LAPLACE_HD constexpr bool is_response_transform(pointwise_node_kind kind) {
  return kind == pointwise_node_kind::box_cox_of_data || kind == pointwise_node_kind::box_cox_log_jacobian ||
         kind == pointwise_node_kind::yeo_johnson_of_data || kind == pointwise_node_kind::yeo_johnson_log_jacobian;
}

/**
 * \ingroup engine_nodes_smooth
 * \brief Basis kind of a `smooth_of_value` node.
 *
 * Selects whether a `smooth_of_value` node evaluates a B-spline basis from `smooth_of_value_block::spline`
 * (`bspline`) or an orthonormal Legendre polynomial basis from `smooth_of_value_block::legendre`
 * (`legendre`).
 *
 * \see pointwise_node, smooth_of_value_block, smooth_of_value_node_type, \ref basis_bspline "B-splines", \ref basis_legendre "Legendre polynomials", \ref engine
 */
enum class smooth_basis_kind : int { bspline = 0, legendre = 1 };

/**
 * \ingroup engine_nodes_smooth
 * \brief Largest number of active columns of a `smooth_of_value` node's basis at one point.
 *
 * Set to `32`. Models whose smooth node has `row_width()` above this limit are refused by
 * build_row_model().
 *
 * \see pointwise_node, smooth_of_value_node_type, build_row_model(), \ref engine
 */
inline constexpr int smooth_row_capacity = 32;

/**
 * \ingroup engine_nodes
 * \brief Largest number of inputs of a pointwise node.
 *
 * The largest number of inputs of a node type; the present types read 1.
 *
 * \see pointwise_node, \ref engine
 */
inline constexpr int pointwise_node_input_capacity = 3;

/**
 * \ingroup engine_nodes
 * \brief Largest number of value inputs (parameters) read by a `formula` node.
 *
 * Set to `8`. A formula with more parameters is refused by add_formula_node() and build_row_model().
 *
 * \see pointwise_node_kind, formula_node_type, \ref engine
 */
inline constexpr int formula_node_input_capacity = 8;

/**
 * \ingroup engine_nodes_smooth
 * \brief Data of a `smooth_of_value` node: its coefficient window and basis.
 *
 * Holds the window of \f$J\f$ global coordinates \f$c\f$ starting at `coefficient_first` and the
 * basis selected by `basis` (`spline` or `legendre`). A model holds one block per such node, in
 * row_model_spec::smooths; keeping it out of pointwise_node keeps every
 * node small where the kernels hold the nodes in an array.
 *
 * \see pointwise_node, smooth_basis_kind, smooth_of_value_node_type, declare_smooth_input(), \ref engine
 */
struct smooth_of_value_block {
  int coefficient_first = -1;                            ///< first global coordinate of the coefficient window \f$c\f$
  smooth_basis_kind basis = smooth_basis_kind::bspline;  ///< which basis is evaluated (`bspline` or `legendre`)
  basis::bspline_basis spline{};                         ///< B-spline basis when `basis` is `bspline` (knots copied to the device by build_row_model())
  basis::legendre_basis legendre{};                      ///< Legendre basis when `basis` is `legendre`
};

/**
 * \ingroup engine_nodes
 * \brief A nonlinear pointwise node: its kind, the values that feed its inputs, and its data column.
 *
 * Values are numbered as in row_model_spec: the linear predictors \f$0, \dots, R - 1\f$, then the
 * output of node \f$k\f$ as value \f$R + k\f$. Every input of node \f$k\f$ must reference an earlier
 * value index \f$< R + k\f$. A `link` node reads `input[0]` and applies `link.inverse()`; a
 * `smooth_of_value` node reads `input[0]` as \f$u\f$ and evaluates \f$\zeta = r(u)^\top c\f$ using
 * its smooth_of_value_block (basis selected by `smooth_of_value_block::basis` and
 * coefficients starting at `smooth_of_value_block::coefficient_first`); `box_cox_of_data` and
 * `box_cox_log_jacobian` read `input[0]` as \f$\lambda\f$ together with positive data column
 * `data_column`; `yeo_johnson_of_data` and `yeo_johnson_log_jacobian` read `input[0]` as
 * \f$\lambda\f$ together with real data column `data_column`; a `formula` node reads its
 * parameters and data columns from its `formula_node_spec` at index `formula`.
 *
 * \see pointwise_node_kind, smooth_basis_kind, smooth_of_value_block, smooth_of_value_node_type, \ref bijector_scalar "Scalar bijectors", \ref engine
 */
struct pointwise_node {
  pointwise_node_kind kind = pointwise_node_kind::link;
  int input[pointwise_node_input_capacity] = {-1, -1, -1};
  int data_column = -1;               ///< data column index for nodes that read a covariate column
  int formula = -1;                   ///< formula: index in row_model_spec::formulas
  bijector::scalar_bijector link{};   ///< link: g, whose inverse is applied

  /**
   * \ingroup engine_nodes
   * \brief Number of value inputs read by this node (`1` for `link`, `smooth_of_value`, `box_cox_of_data`, `box_cox_log_jacobian`, `yeo_johnson_of_data`, and `yeo_johnson_log_jacobian`; `0` for `formula`, whose inputs live in its specification).
   * \return Input count for `kind`.
   */
  LAPLACE_HD int n_inputs() const;
};


/**
 * \ingroup engine_nodes_response
 * \brief Threshold on \f$|\lambda \log y|\f$ below which the Box-Cox node uses its power series.
 *
 * When \f$|\lambda \log y| <\f$ `box_cox_series_threshold`, box_cox_derivatives() and
 * box_cox_value() evaluate the power series in \f$\lambda\f$ instead of the closed form to avoid
 * cancellation near \f$\lambda = 0\f$.
 *
 * \see box_cox_derivatives(), box_cox_value(), box_cox_of_data_node_type, \ref engine
 */
inline constexpr double box_cox_series_threshold = 2.5;

/**
 * \ingroup engine_nodes_response
 * \brief Evaluates \f$B(\lambda, L) = (\exp(\lambda L) - 1)/\lambda\f$ and its derivatives in \f$\lambda\f$ to order \f$K\f$.
 *
 * Writes \f$B^{(0)}(\lambda, L), \dots, B^{(K)}(\lambda, L)\f$ into `h[0..K]` for \f$0 \le K \le 5\f$.
 * When \f$L = 0\f$, every derivative is zero. When \f$|\lambda L| <\f$ `box_cox_series_threshold`,
 * each order \f$k\f$ sums the power series
 * \f$\sum_{m \ge 0} L^{m+k+1}\lambda^m / ((m + k + 1)\,m!)\f$ until the term is at most
 * \f$4\varepsilon\f$ times the running sum or \f$m = 60\f$. Otherwise it evaluates the closed form
 * \f$\exp(\lambda L) \sum_{j=0}^{k} (-1)^{k-j} (k!/j!) L^j \lambda^{j-k-1} - (-1)^k k! \lambda^{-k-1}\f$.
 *
 * \param lambda Transform exponent \f$\lambda\f$.
 * \param L Logarithm argument \f$L\f$.
 * \param K Highest derivative order to compute (\f$0 \le K \le 5\f$).
 * \param h Output array of length at least `K + 1`.
 *
 * \see box_cox_derivatives(), yeo_johnson_derivatives(), box_cox_series_threshold, \ref engine
 */
LAPLACE_HD void box_cox_derivatives_of_log(double lambda, double L, int K, double* h) {
  if (L == 0.0) {
    for (int k = 0; k <= K; ++k) h[k] = 0.0;
    return;
  }
  const double u = lambda * L;
  if (Kokkos::fabs(u) < box_cox_series_threshold) {
    double Lk1 = L;
    for (int k = 0; k <= K; ++k) {
      double a = Lk1;
      double sum = a / static_cast<double>(k + 1);
      for (int m = 1; m <= 60; ++m) {
        a *= u / static_cast<double>(m);
        const double term = a / static_cast<double>(m + k + 1);
        sum += term;
        if (Kokkos::fabs(term) <= 4.0 * DBL_EPSILON * Kokkos::fabs(sum)) break;
      }
      h[k] = sum;
      Lk1 *= L;
    }
  } else {
    const double yl = Kokkos::exp(u);
    const double inv_lam = 1.0 / lambda;
    double inv_lam_pow = inv_lam;
    double u_pow = 1.0;
    double P = 1.0;
    double sgn_fact = 1.0;
    h[0] = (yl - 1.0) * inv_lam_pow;
    for (int k = 1; k <= K; ++k) {
      inv_lam_pow *= inv_lam;
      u_pow *= u;
      P = u_pow - static_cast<double>(k) * P;
      sgn_fact *= -static_cast<double>(k);
      h[k] = (yl * P - sgn_fact) * inv_lam_pow;
    }
  }
}

/**
 * \ingroup engine_nodes_response
 * \brief Evaluates the Box-Cox transform \f$h(\lambda) = (y^\lambda - 1)/\lambda\f$ and its derivatives in \f$\lambda\f$ to order \f$K\f$.
 *
 * Writes \f$h^{(0)}(\lambda), \dots, h^{(K)}(\lambda)\f$ into `h[0..K]` for \f$y > 0\f$ and
 * \f$0 \le K \le 5\f$ by calling box_cox_derivatives_of_log() with \f$L = \log y\f$.
 *
 * \param lambda Transform exponent \f$\lambda\f$.
 * \param y Positive data value \f$y > 0\f$.
 * \param K Highest derivative order to compute (\f$0 \le K \le 5\f$).
 * \param h Output array of length at least `K + 1`.
 *
 * \see box_cox_derivatives_of_log(), box_cox_value(), box_cox_series_threshold, box_cox_of_data_node_type, \ref engine
 */
LAPLACE_HD void box_cox_derivatives(double lambda, double y, int K, double* h) {
  box_cox_derivatives_of_log(lambda, Kokkos::log(y), K, h);
}

/**
 * \ingroup engine_nodes_response
 * \brief Evaluates the Yeo-Johnson transform and its derivatives in \f$\lambda\f$ to order \f$K\f$.
 *
 * Writes \f$h^{(0)}(\lambda), \dots, h^{(K)}(\lambda)\f$ into `h[0..K]` for any real \f$y\f$ and
 * \f$0 \le K \le 5\f$, with \f$L = \log(1 + |y|)\f$. For \f$y \ge 0\f$, \f$h^{(k)}(\lambda) =
 * B^{(k)}(\lambda, L)\f$; for \f$y < 0\f$, \f$h^{(k)}(\lambda) = (-1)^{k+1} B^{(k)}(2 - \lambda, L)\f$,
 * evaluated through box_cox_derivatives_of_log().
 *
 * \param lambda Transform exponent \f$\lambda\f$.
 * \param y Real data value \f$y\f$.
 * \param K Highest derivative order to compute (\f$0 \le K \le 5\f$).
 * \param h Output array of length at least `K + 1`.
 *
 * \see box_cox_derivatives_of_log(), yeo_johnson_of_data_node_type, \ref engine
 */
LAPLACE_HD void yeo_johnson_derivatives(double lambda, double y, int K, double* h) {
  const double L = Kokkos::log1p(Kokkos::fabs(y));
  if (y >= 0.0) {
    box_cox_derivatives_of_log(lambda, L, K, h);
    return;
  }
  box_cox_derivatives_of_log(2.0 - lambda, L, K, h);
  for (int k = 0; k <= K; k += 2) h[k] = -h[k];
}

/**
 * \ingroup engine_nodes_response
 * \brief Evaluates the Box-Cox transform \f$h(\lambda) = (y^\lambda - 1)/\lambda\f$ for \f$y > 0\f$.
 *
 * Extended continuously at \f$\lambda = 0\f$ by \f$\log y\f$, using the same series and closed-form
 * branches as box_cox_derivatives().
 *
 * \param lambda Transform exponent \f$\lambda\f$.
 * \param y Positive data value \f$y > 0\f$.
 * \return Transform value \f$h(\lambda)\f$.
 *
 * \see box_cox_derivatives(), box_cox_series_threshold, box_cox_of_data_node_type, \ref engine
 */
LAPLACE_HD double box_cox_value(double lambda, double y) {
  double h0 = 0.0;
  box_cox_derivatives(lambda, y, 0, &h0);
  return h0;
}


// ---------------------------------------------------------------------------------------------
// The node types (plan, section 7.13; note/engine/composer_design.md, piece 1a). Each kind of
// pointwise_node is a type with its declarations and one function per derivative order; the
// kernels and the host reach a node through the compile-time list library_node_types, never
// through its kind's name.

/**
 * \ingroup engine_nodes
 * \brief Where the kinks of a node's input lie.
 *
 * Distinguishes smooth inputs (`none`) from kinks at fixed input values (`fixed_axis`),
 * at values set by the data (`by_data`), or at values set by other inputs (`by_inputs`).
 *
 * \see node_input_declaration, \ref engine
 */
enum class node_kink_placement : int { none, fixed_axis, by_data, by_inputs };
/**
 * \ingroup engine_nodes
 * \brief Behaviour of a node in an input between its kinks.
 *
 * Selects whether the node is smooth (`smooth`) or piecewise constant (`constant`) between kinks.
 *
 * \see node_input_declaration, \ref engine
 */
enum class node_between_kinks : int { smooth, constant };
/**
 * \ingroup engine_nodes
 * \brief Whether a node is linear in an input.
 *
 * Marks an input as `linear` when the node depends on it affinely and `nonlinear` otherwise.
 *
 * \see node_input_declaration, \ref engine
 */
enum class node_linearity : int { linear, nonlinear };
/**
 * \ingroup engine_nodes
 * \brief Which units a node's output depends on.
 *
 * `by_row` means a unit's output depends on that unit's inputs only; `by_group`, `recursive`,
 * and `whole_sample` form the remaining declared locality vocabulary.
 *
 * \see node_declaration, \ref engine
 */
enum class node_locality : int { by_row, by_group, recursive, whole_sample };

/**
 * \ingroup engine_nodes
 * \brief Regularity and linearity declaration of one input of a node.
 *
 * Returned by declare_node_input() and by each node type's `input_declaration()`.
 *
 * \see declare_node_input(), node_kink_placement, node_between_kinks, node_linearity, \ref engine
 */
struct node_input_declaration {
  int regularity = distrib::infinitely_smooth;                     ///< continuous derivative order at kinks (`distrib::infinitely_smooth` when none)
  node_kink_placement kink_placement = node_kink_placement::none;  ///< where the input's kinks lie
  node_between_kinks between_kinks = node_between_kinks::smooth;   ///< behaviour between kinks
  node_linearity linearity = node_linearity::nonlinear;            ///< whether the node is linear in this input
};

/**
 * \ingroup engine_nodes
 * \brief Kind of a joint kink of a group of a node's inputs.
 *
 * Selects where the joint kink lies for the inputs in the group taken together: `linear_map`
 * places a kink on each row of a linear map of the group's inputs, and `radial` places a kink
 * where the whole image of the map is zero, as for the distance \f$\lVert z_a - z_b \rVert\f$
 * between two positions at \f$z_a = z_b\f$.
 *
 * \see node_group_kink_declaration, declare_node_group_kink(), \ref engine
 */
enum class node_group_kink_kind : int { linear_map, radial };

/**
 * \ingroup engine_nodes
 * \brief Declaration of a joint kink of a group of a node's inputs.
 *
 * Returned by declare_node_group_kink() and by `T::group_kink_declaration(nd, g)` for a node type
 * with `n_group_kinks > 0`. Describes points that are kinks of the group's inputs taken together
 * and are not visible input by input: `kind` selects `node_group_kink_kind::linear_map` or
 * `node_group_kink_kind::radial`, `n_inputs` gives the number of inputs in the group, `input`
 * lists those input indices of the node (up to `pointwise_node_input_capacity`, with unused entries
 * `-1`), and `regularity` gives the number of continuous derivatives at the kink.
 *
 * \see declare_node_group_kink(), node_group_kink_kind, pointwise_node_input_capacity, \ref engine
 */
struct node_group_kink_declaration {
  node_group_kink_kind kind = node_group_kink_kind::radial;
  int n_inputs = 0;                                       ///< inputs in the group
  int input[pointwise_node_input_capacity] = {-1, -1, -1};  ///< the node's inputs in the group
  int regularity = 0;                                     ///< continuous derivatives at the kink
};

/**
 * \ingroup engine_nodes
 * \brief Static capability declaration of a node.
 *
 * Returned by declare_node() from the static members of the node type matching `pointwise_node::kind`.
 *
 * \see declare_node(), node_locality, node_input_declaration, \ref engine
 */
struct node_declaration {
  int n_inputs = 0;                                ///< number of value inputs read by the node
  int max_order = 0;                               ///< highest derivative order provided by the node type
  node_locality locality = node_locality::by_row;  ///< which units the node's output depends on
  bool reads_data_column = false;                  ///< true when the node reads a covariate column from `data_column`
  bool data_column_positive = false;               ///< true when every value of the node's data column must be > 0
  bool has_inverse = false;          ///< one input, and the output determines it: inverse()
  int n_group_kinks = 0;             ///< joint kinks of groups of inputs: declare_node_group_kink()
};

namespace detail_node {
// entries of the packed lexicographic tensor of order k in n inputs: C(n + k - 1, k)
LAPLACE_HD constexpr int packed_size(int n, int k) {
  int c = 1;
  for (int j = 1; j <= k; ++j) c = c * (n + j - 1) / j;
  return c;
}
}  // namespace detail_node

/**
 * \ingroup engine_nodes
 * \brief Node type descriptor for the inverse of a scalar bijector, \f$o = g^{-1}(u)\f$.
 *
 * Reads one input \f$u\f$ (`x[0]`) and evaluates `nd.link.inverse()` and its derivatives up to order 5.
 * Input declarations inspect `nd.link.inverse_kinks()` and `nd.link.map`.
 *
 * \see pointwise_node, node_declaration, node_input_declaration, \ref bijector_scalar "Scalar bijectors", \ref engine
 */
struct link_node_type {
  /// Node kind tag matching `pointwise_node_kind::link`.
  static constexpr pointwise_node_kind kind = pointwise_node_kind::link;
  /// Number of value inputs (`1`).
  static constexpr int n_inputs = 1;
  /// Maximum derivative order implemented (`5`).
  static constexpr int max_order = 5;
  /// Locality of the node (`node_locality::by_row`).
  static constexpr node_locality locality = node_locality::by_row;
  /// Does not read a data column (`false`).
  static constexpr bool reads_data_column = false;
  /// Does not require a positive data column (`false`).
  static constexpr bool data_column_positive = false;
  /// Output determines the single input (`true`).
  static constexpr bool has_inverse = true;
  /// Number of joint kinks of groups of inputs (`0`).
  static constexpr int n_group_kinks = 0;

  /**
   * \ingroup engine_nodes
   * \brief Declares the regularity, kink placement, and linearity of the link input.
   *
   * Reads `nd.link.inverse_kinks()`: when no kink is present, `regularity` is
   * `distrib::infinitely_smooth` and `kink_placement` is `none`; when a kink is present (Yeo-Johnson
   * with exponent other than 1), `regularity` is `continuous_order` (2) and `kink_placement` is
   * `fixed_axis`. `linearity` is `linear` when `nd.link.map` is `identity` or `affine`, and
   * `nonlinear` otherwise.
   *
   * \param nd Link node.
   * \return Input declaration for input 0.
   */
  static node_input_declaration input_declaration(const pointwise_node& nd, int) {
    node_input_declaration d;
    const bijector::bijector_kinks kk = nd.link.inverse_kinks();
    if (kk.count > 0) d.regularity = kk.continuous_order, d.kink_placement = node_kink_placement::fixed_axis;
    if (nd.link.map == bijector::scalar_bijector_map::identity || nd.link.map == bijector::scalar_bijector_map::affine)
      d.linearity = node_linearity::linear;
    return d;
  }
  /**
   * \ingroup engine_nodes
   * \brief Returns the input \f$u = g(o)\f$ producing output `o` via `nd.link.forward(o)`.
   * \param nd Link node.
   * \param o Output value.
   * \return Input value \f$g(o)\f$.
   */
  static double inverse(const pointwise_node& nd, double o) { return nd.link.forward(o); }

  /**
   * \ingroup engine_nodes
   * \brief Evaluates `nd.link.inverse(x[0])`.
   * \param nd Link node.
   * \param x Input array of length 1.
   * \return Node output \f$g^{-1}(x_0)\f$.
   */
  LAPLACE_HD static double value(const pointwise_node& nd, const double* x, double) { return nd.link.inverse(x[0]); }
  /**
   * \ingroup engine_nodes
   * \brief Evaluates the first derivative `nd.link.inverse_d1(x[0])` into `f[0]`.
   * \param nd Link node.
   * \param x Input array of length 1.
   * \param f Output array of length 1.
   */
  LAPLACE_HD static void d1(const pointwise_node& nd, const double* x, double, double* f) { f[0] = nd.link.inverse_d1(x[0]); }
  /**
   * \ingroup engine_nodes
   * \brief Evaluates the second derivative `nd.link.inverse_d2(x[0])` into `f[0]`.
   * \param nd Link node.
   * \param x Input array of length 1.
   * \param f Output array of length 1.
   */
  LAPLACE_HD static void d2(const pointwise_node& nd, const double* x, double, double* f) { f[0] = nd.link.inverse_d2(x[0]); }
  /**
   * \ingroup engine_nodes
   * \brief Evaluates the third derivative `nd.link.inverse_d3(x[0])` into `f[0]`.
   * \param nd Link node.
   * \param x Input array of length 1.
   * \param f Output array of length 1.
   */
  LAPLACE_HD static void d3(const pointwise_node& nd, const double* x, double, double* f) { f[0] = nd.link.inverse_d3(x[0]); }
  /**
   * \ingroup engine_nodes
   * \brief Evaluates the fourth derivative `nd.link.inverse_d4(x[0])` into `f[0]`.
   * \param nd Link node.
   * \param x Input array of length 1.
   * \param f Output array of length 1.
   */
  LAPLACE_HD static void d4(const pointwise_node& nd, const double* x, double, double* f) { f[0] = nd.link.inverse_d4(x[0]); }
  /**
   * \ingroup engine_nodes
   * \brief Evaluates the fifth derivative `nd.link.inverse_d5(x[0])` into `f[0]`.
   * \param nd Link node.
   * \param x Input array of length 1.
   * \param f Output array of length 1.
   */
  LAPLACE_HD static void d5(const pointwise_node& nd, const double* x, double, double* f) { f[0] = nd.link.inverse_d5(x[0]); }
};

/**
 * \ingroup engine_nodes_smooth
 * \brief Node type descriptor for the smooth of one value, \f$\zeta = r(u)^\top c\f$.
 *
 * Evaluates \f$\zeta = r(u)^\top c\f$, where \f$u\f$ is the node's single input (a linear predictor
 * or the output of an earlier node), \f$r(u)\f$ is the row of the basis held in
 * `smooth_of_value_block::spline` (`smooth_basis_kind::bspline`) or `smooth_of_value_block::legendre`
 * (`smooth_basis_kind::legendre`), and \f$c\f$ is the window of \f$J\f$ global coordinates starting
 * at `smooth_of_value_block::coefficient_first` (\f$J\f$ is the basis dimension). The coefficients
 * \f$c\f$ are model coordinates that enter linearly rather than inputs of the node.
 *
 * At a unit with input value \f$u_0\f$, writing \f$\rho_j = r^{(j)}(u_0)^\top c\f$ for
 * \f$j = 0, \dots, K\f$ in a pass of derivative order \f$K \le 5\f$, the kernels represent
 * \f$\zeta\f$ locally at \f$t = 0\f$ through
 * \f[
 * f(u, t_0, \dots, t_{K-1}) = \sum_{j=0}^{K} \rho_j \frac{(u - u_0)^j}{j!} + \sum_{k=0}^{K-1} t_k \frac{(u - u_0)^k}{k!},
 * \f]
 * whose nonzero derivatives at \f$(u_0, 0)\f$ are \f$\partial^j f / \partial u^j = \rho_j\f$ and
 * \f$\partial^{k+1} f / (\partial t_k\, \partial u^k) = 1\f$. Each channel \f$t_k\f$ enters as a
 * base whose leaf row is \f$r^{(k)}(u_0)\f$ on the active columns of \f$c\f$.
 *
 * \see pointwise_node, smooth_of_value_block, smooth_basis_kind, smooth_row_capacity, library_node_types, \ref basis_bspline "B-splines", \ref basis_legendre "Legendre polynomials", \ref engine
 */
struct smooth_of_value_node_type {
  /// Node kind tag matching `pointwise_node_kind::smooth_of_value`.
  static constexpr pointwise_node_kind kind = pointwise_node_kind::smooth_of_value;
  /// Number of value inputs (`1`, for \f$u\f$; the basis coefficients are model coordinates).
  static constexpr int n_inputs = 1;
  /// Maximum derivative order implemented (`5`).
  static constexpr int max_order = 5;
  /// Locality of the node (`node_locality::by_row`).
  static constexpr node_locality locality = node_locality::by_row;
  /// Does not read a data column (`false`).
  static constexpr bool reads_data_column = false;
  /// Does not require a positive data column (`false`).
  static constexpr bool data_column_positive = false;
  /// Not invertible from the output alone (`false`).
  static constexpr bool has_inverse = false;
  /// Number of joint kinks of groups of inputs (`0`).
  static constexpr int n_group_kinks = 0;

  /**
   * \ingroup engine_nodes_smooth
   * \brief Declares the regularity, kink placement, and linearity of the smooth input \f$u\f$.
   *
   * Returns `distrib::infinitely_smooth` with `node_kink_placement::none` for a Legendre basis.
   * For a B-spline basis, takes the minimum `continuity` over `sb.spline.regularity_points()`
   * and sets `node_kink_placement::fixed_axis` when that minimum is finite. The input is always
   * declared `node_linearity::nonlinear`.
   *
   * \param sb Smooth node block.
   * \return Input declaration for input 0.
   */
  static node_input_declaration input_declaration(const smooth_of_value_block& sb) {
    node_input_declaration d;
    if (sb.basis == smooth_basis_kind::bspline) {
      int c = distrib::infinitely_smooth;
      for (const auto& q : sb.spline.regularity_points()) c = q.continuity < c ? q.continuity : c;
      if (c != distrib::infinitely_smooth) d.regularity = c, d.kink_placement = node_kink_placement::fixed_axis;
    }
    return d;
  }
  /**
   * \ingroup engine_nodes_smooth
   * \brief Placeholder inverse returning `0.0`; not called because `has_inverse` is `false`.
   * \return `0.0`.
   */
  static double inverse(const pointwise_node&, double) { return 0.0; }
  /**
   * \ingroup engine_nodes_smooth
   * \brief Throws `std::invalid_argument`; use declare_smooth_input() instead.
   *
   * The regularity of the smooth input depends on the basis, which is held in the model's
   * smooth_of_value_block rather than in pointwise_node.
   *
   * \return Never returns; always throws `std::invalid_argument`.
   * \see declare_smooth_input(), smooth_of_value_block, \ref engine
   */
  static node_input_declaration input_declaration(const pointwise_node&, int) {
    throw std::invalid_argument(
        "declare_node_input: the input of a smooth_of_value node is declared from its basis: declare_smooth_input()");
  }

  /**
   * \ingroup engine_nodes_smooth
   * \brief Returns the total number of basis functions \f$J\f$ of the node's basis.
   * \param sb Smooth node block.
   * \return Basis dimension \f$J\f$.
   */
  LAPLACE_HD static int dimension(const smooth_of_value_block& sb) {
    return sb.basis == smooth_basis_kind::bspline ? sb.spline.dimension() : sb.legendre.dimension();
  }
  /**
   * \ingroup engine_nodes_smooth
   * \brief Returns the number of active columns of the node's basis at one point.
   * \param sb Smooth node block.
   * \return Active row width (`sb.spline.row_width()` or `sb.legendre.row_width()`).
   */
  LAPLACE_HD static int row_width(const smooth_of_value_block& sb) {
    return sb.basis == smooth_basis_kind::bspline ? sb.spline.row_width() : sb.legendre.row_width();
  }
  /**
   * \ingroup engine_nodes_smooth
   * \brief Evaluates \f$r^{(k)}(u)\f$ into `out` on the active columns and returns the first active column.
   *
   * Dispatches to `row()`, `row_d1()`, ..., `row_d5()` on `sb.spline` or `sb.legendre` according
   * to `sb.basis` and derivative order `k`.
   *
   * \param sb Smooth node block.
   * \param k Derivative order (\f$0 \le k \le 5\f$).
   * \param u Evaluation point.
   * \param out Output buffer of length at least `row_width(sb)`.
   * \return Zero-based index of the first active basis column.
   */
  LAPLACE_HD static int row(const smooth_of_value_block& sb, int k, double u, double* out) {
    if (sb.basis == smooth_basis_kind::bspline) {
      const auto& b = sb.spline;
      switch (k) {
        case 0: return b.row(u, out);
        case 1: return b.row_d1(u, out);
        case 2: return b.row_d2(u, out);
        case 3: return b.row_d3(u, out);
        case 4: return b.row_d4(u, out);
        default: return b.row_d5(u, out);
      }
    }
    const auto& b = sb.legendre;
    switch (k) {
      case 0: return b.row(u, out);
      case 1: return b.row_d1(u, out);
      case 2: return b.row_d2(u, out);
      case 3: return b.row_d3(u, out);
      case 4: return b.row_d4(u, out);
      default: return b.row_d5(u, out);
    }
  }
  /**
   * \ingroup engine_nodes_smooth
   * \brief Evaluates \f$r(u)^\top c\f$ from the block's local coordinates `xl`.
   *
   * Evaluates the basis row at `u` and contracts the `row_width(sb)` active entries with `xl`
   * starting at `sb.coefficient_first + f`, where `f` is the first active column.
   *
   * \param sb Smooth node block.
   * \param u Input value.
   * \param xl Block local coordinates holding the global coordinates in their leading slots.
   * \return Smooth value \f$r(u)^\top c\f$.
   */
  LAPLACE_HD static double value_at(const smooth_of_value_block& sb, double u, const double* xl) {
    double r[smooth_row_capacity];
    const int w = row_width(sb), f = row(sb, 0, u, r);
    double v = 0.0;
    for (int j = 0; j < w; ++j) v += r[j] * xl[sb.coefficient_first + f + j];
    return v;
  }
};

namespace detail_node {
struct box_cox_of_column {
  static constexpr bool positive = true;
  LAPLACE_HD static void derivatives(double lambda, double t, int K, double* h) {
    box_cox_derivatives(lambda, t, K, h);
  }
  LAPLACE_HD static double slope(double t) { return Kokkos::log(t); }
};

struct yeo_johnson_of_column {
  static constexpr bool positive = false;
  LAPLACE_HD static void derivatives(double lambda, double t, int K, double* h) {
    yeo_johnson_derivatives(lambda, t, K, h);
  }
  LAPLACE_HD static double slope(double t) { return t >= 0.0 ? Kokkos::log1p(t) : -Kokkos::log1p(-t); }
};
}  // namespace detail_node

/**
 * \ingroup engine_nodes_response
 * \brief Node type descriptor template for a parameterized transform of a data column.
 *
 * Reads one input \f$\lambda\f$ (`x[0]`) and a data column \f$t\f$, evaluating `Map::derivatives`
 * up to order 5. `Map::positive` declares whether the data column must be positive.
 *
 * \tparam Map Map descriptor providing `positive`, `derivatives()`, and `slope()`.
 * \tparam Kind Matching `pointwise_node_kind` enumerator.
 * \see pointwise_node, box_cox_of_data_node_type, yeo_johnson_of_data_node_type, node_declaration, node_input_declaration, \ref engine
 */
template <class Map, pointwise_node_kind Kind>
struct transform_of_data_node_type {
  /// Node kind tag matching `Kind`.
  static constexpr pointwise_node_kind kind = Kind;
  /// Number of value inputs (`1`, for \f$\lambda\f$).
  static constexpr int n_inputs = 1;
  /// Maximum derivative order implemented (`5`).
  static constexpr int max_order = 5;
  /// Locality of the node (`node_locality::by_row`).
  static constexpr node_locality locality = node_locality::by_row;
  /// Reads the data column `t` (`true`).
  static constexpr bool reads_data_column = true;
  /// Whether every value of the data column `t` must be positive (`Map::positive`).
  static constexpr bool data_column_positive = Map::positive;
  /// Not invertible from the output alone (`false`).
  static constexpr bool has_inverse = false;
  /// Number of joint kinks of groups of inputs (`0`).
  static constexpr int n_group_kinks = 0;

  /**
   * \ingroup engine_nodes_response
   * \brief Declares the single input \f$\lambda\f$ as smooth and nonlinear.
   * \return Default smooth, nonlinear `node_input_declaration`.
   */
  static node_input_declaration input_declaration(const pointwise_node&, int) { return node_input_declaration{}; }
  /**
   * \ingroup engine_nodes_response
   * \brief Placeholder inverse returning `0.0`; not called because `has_inverse` is `false`.
   * \return `0.0`.
   */
  static double inverse(const pointwise_node&, double) { return 0.0; }

  /**
   * \ingroup engine_nodes_response
   * \brief Evaluates `Map::derivatives` at `(x[0], t)` with order 0.
   * \param x Input array of length 1 holding \f$\lambda\f$.
   * \param t Data value \f$t\f$.
   * \return Transform value.
   */
  LAPLACE_HD static double value(const pointwise_node&, const double* x, double t) {
    double h0 = 0.0;
    Map::derivatives(x[0], t, 0, &h0);
    return h0;
  }
  /**
   * \ingroup engine_nodes_response
   * \brief Evaluates the first derivative in \f$\lambda\f$ into `f[0]`.
   * \param x Input array of length 1 holding \f$\lambda\f$.
   * \param t Data value \f$t\f$.
   * \param f Output array of length 1.
   */
  LAPLACE_HD static void d1(const pointwise_node&, const double* x, double t, double* f) {
    double h[2];
    Map::derivatives(x[0], t, 1, h);
    f[0] = h[1];
  }
  /**
   * \ingroup engine_nodes_response
   * \brief Evaluates the second derivative in \f$\lambda\f$ into `f[0]`.
   * \param x Input array of length 1 holding \f$\lambda\f$.
   * \param t Data value \f$t\f$.
   * \param f Output array of length 1.
   */
  LAPLACE_HD static void d2(const pointwise_node&, const double* x, double t, double* f) {
    double h[3];
    Map::derivatives(x[0], t, 2, h);
    f[0] = h[2];
  }
  /**
   * \ingroup engine_nodes_response
   * \brief Evaluates the third derivative in \f$\lambda\f$ into `f[0]`.
   * \param x Input array of length 1 holding \f$\lambda\f$.
   * \param t Data value \f$t\f$.
   * \param f Output array of length 1.
   */
  LAPLACE_HD static void d3(const pointwise_node&, const double* x, double t, double* f) {
    double h[4];
    Map::derivatives(x[0], t, 3, h);
    f[0] = h[3];
  }
  /**
   * \ingroup engine_nodes_response
   * \brief Evaluates the fourth derivative in \f$\lambda\f$ into `f[0]`.
   * \param x Input array of length 1 holding \f$\lambda\f$.
   * \param t Data value \f$t\f$.
   * \param f Output array of length 1.
   */
  LAPLACE_HD static void d4(const pointwise_node&, const double* x, double t, double* f) {
    double h[5];
    Map::derivatives(x[0], t, 4, h);
    f[0] = h[4];
  }
  /**
   * \ingroup engine_nodes_response
   * \brief Evaluates the fifth derivative in \f$\lambda\f$ into `f[0]`.
   * \param x Input array of length 1 holding \f$\lambda\f$.
   * \param t Data value \f$t\f$.
   * \param f Output array of length 1.
   */
  LAPLACE_HD static void d5(const pointwise_node&, const double* x, double t, double* f) {
    double h[6];
    Map::derivatives(x[0], t, 5, h);
    f[0] = h[5];
  }
};

/**
 * \ingroup engine_nodes_response
 * \brief Node type descriptor template for the log-Jacobian of a parameterized transform of a data column.
 *
 * Reads one input \f$\lambda\f$ (`x[0]`) and a data column \f$t\f$, evaluating
 * \f$(\lambda - 1)\,\mathrm{Map::slope}(t)\f$. Its first derivative in \f$\lambda\f$ is
 * `Map::slope(t)` and all derivatives of orders 2 through 5 are zero; the input is declared linear.
 *
 * \tparam Map Map descriptor providing `positive`, `derivatives()`, and `slope()`.
 * \tparam Kind Matching `pointwise_node_kind` enumerator.
 * \see pointwise_node, box_cox_log_jacobian_node_type, yeo_johnson_log_jacobian_node_type, node_declaration, node_input_declaration, \ref engine
 */
template <class Map, pointwise_node_kind Kind>
struct transform_log_jacobian_node_type {
  /// Node kind tag matching `Kind`.
  static constexpr pointwise_node_kind kind = Kind;
  /// Number of value inputs (`1`, for \f$\lambda\f$).
  static constexpr int n_inputs = 1;
  /// Maximum derivative order implemented (`5`).
  static constexpr int max_order = 5;
  /// Locality of the node (`node_locality::by_row`).
  static constexpr node_locality locality = node_locality::by_row;
  /// Reads the data column `t` (`true`).
  static constexpr bool reads_data_column = true;
  /// Whether every value of the data column `t` must be positive (`Map::positive`).
  static constexpr bool data_column_positive = Map::positive;
  /// Not invertible from the output alone (`false`).
  static constexpr bool has_inverse = false;
  /// Number of joint kinks of groups of inputs (`0`).
  static constexpr int n_group_kinks = 0;

  /**
   * \ingroup engine_nodes_response
   * \brief Declares the single input \f$\lambda\f$ as smooth and linear.
   * \return Smooth `node_input_declaration` with `linearity = node_linearity::linear`.
   */
  static node_input_declaration input_declaration(const pointwise_node&, int) {
    node_input_declaration d;
    d.linearity = node_linearity::linear;
    return d;
  }
  /**
   * \ingroup engine_nodes_response
   * \brief Placeholder inverse returning `0.0`; not called because `has_inverse` is `false`.
   * \return `0.0`.
   */
  static double inverse(const pointwise_node&, double) { return 0.0; }

  /**
   * \ingroup engine_nodes_response
   * \brief Evaluates \f$(\lambda - 1)\,\mathrm{Map::slope}(t)\f$ at `(x[0], t)`.
   * \param x Input array of length 1 holding \f$\lambda\f$.
   * \param t Data value \f$t\f$.
   * \return Log-Jacobian value.
   */
  LAPLACE_HD static double value(const pointwise_node&, const double* x, double t) { return (x[0] - 1.0) * Map::slope(t); }
  /**
   * \ingroup engine_nodes_response
   * \brief Evaluates the first derivative `Map::slope(t)` into `f[0]`.
   * \param t Data value \f$t\f$.
   * \param f Output array of length 1.
   */
  LAPLACE_HD static void d1(const pointwise_node&, const double*, double t, double* f) { f[0] = Map::slope(t); }
  /**
   * \ingroup engine_nodes_response
   * \brief Evaluates the second derivative (`0.0`) into `f[0]`.
   * \param f Output array of length 1.
   */
  LAPLACE_HD static void d2(const pointwise_node&, const double*, double, double* f) { f[0] = 0.0; }
  /**
   * \ingroup engine_nodes_response
   * \brief Evaluates the third derivative (`0.0`) into `f[0]`.
   * \param f Output array of length 1.
   */
  LAPLACE_HD static void d3(const pointwise_node&, const double*, double, double* f) { f[0] = 0.0; }
  /**
   * \ingroup engine_nodes_response
   * \brief Evaluates the fourth derivative (`0.0`) into `f[0]`.
   * \param f Output array of length 1.
   */
  LAPLACE_HD static void d4(const pointwise_node&, const double*, double, double* f) { f[0] = 0.0; }
  /**
   * \ingroup engine_nodes_response
   * \brief Evaluates the fifth derivative (`0.0`) into `f[0]`.
   * \param f Output array of length 1.
   */
  LAPLACE_HD static void d5(const pointwise_node&, const double*, double, double* f) { f[0] = 0.0; }
};

/**
 * \ingroup engine_nodes_response
 * \brief Node type descriptor for the Box-Cox transform of a positive data column, \f$o = (t^\lambda - 1)/\lambda\f$.
 * \see transform_of_data_node_type, box_cox_derivatives(), \ref engine
 */
struct box_cox_of_data_node_type
    : transform_of_data_node_type<detail_node::box_cox_of_column, pointwise_node_kind::box_cox_of_data> {};

/**
 * \ingroup engine_nodes_response
 * \brief Node type descriptor for the log-Jacobian of the Box-Cox transform, \f$o = (\lambda - 1)\log t\f$.
 * \see transform_log_jacobian_node_type, box_cox_of_data_node_type, \ref engine
 */
struct box_cox_log_jacobian_node_type
    : transform_log_jacobian_node_type<detail_node::box_cox_of_column, pointwise_node_kind::box_cox_log_jacobian> {};

/**
 * \ingroup engine_nodes_response
 * \brief Node type descriptor for the Yeo-Johnson transform of a real data column, \f$o = ((t + 1)^\lambda - 1)/\lambda\f$ for \f$t \ge 0\f$ and \f$-((1 - t)^{2 - \lambda} - 1)/(2 - \lambda)\f$ for \f$t < 0\f$.
 * \see transform_of_data_node_type, yeo_johnson_derivatives(), \ref engine
 */
struct yeo_johnson_of_data_node_type
    : transform_of_data_node_type<detail_node::yeo_johnson_of_column, pointwise_node_kind::yeo_johnson_of_data> {};

/**
 * \ingroup engine_nodes_response
 * \brief Node type descriptor for the log-Jacobian of the Yeo-Johnson transform, \f$o = (\lambda - 1)\,\mathrm{sgn}(t)\log(1 + |t|)\f$.
 * \see transform_log_jacobian_node_type, yeo_johnson_of_data_node_type, \ref engine
 */
struct yeo_johnson_log_jacobian_node_type
    : transform_log_jacobian_node_type<detail_node::yeo_johnson_of_column, pointwise_node_kind::yeo_johnson_log_jacobian> {};

/**
 * \ingroup engine_nodes
 * \brief Node type descriptor for a compiled formula node.
 *
 * Evaluates a straight-line program compiled by `formula::compile_formula` from a textual formula
 * expression; its inputs and data columns are held in its `formula_node_spec` in
 * `row_model_spec::formulas`, indexed by `pointwise_node::formula`.
 *
 * \see pointwise_node, formula_node_input_capacity, declare_formula_input(), \ref engine
 */
struct formula_node_type {
  /// Node kind tag matching `pointwise_node_kind::formula`.
  static constexpr pointwise_node_kind kind = pointwise_node_kind::formula;
  /// Number of fixed inputs (`0`: the inputs of a formula are in its `formula_node_spec`).
  static constexpr int n_inputs = 0;
  /// Maximum derivative order implemented (`5`).
  static constexpr int max_order = 5;
  /// Locality of the node (`node_locality::by_row`).
  static constexpr node_locality locality = node_locality::by_row;
  /// Does not read `pointwise_node::data_column` (`false`; columns are in `formula_node_spec`).
  static constexpr bool reads_data_column = false;
  /// Does not require a positive data column (`false`).
  static constexpr bool data_column_positive = false;
  /// Not invertible from the output alone (`false`).
  static constexpr bool has_inverse = false;
  /// Number of joint kinks of groups of inputs (`0`).
  static constexpr int n_group_kinks = 0;

  /**
   * \ingroup engine_nodes
   * \brief Throws `std::invalid_argument`; use declare_formula_input() instead.
   *
   * The inputs and derivatives of a formula node live in its `formula_node_spec` rather than in
   * `pointwise_node`.
   *
   * \return Never returns; always throws `std::invalid_argument`.
   * \see declare_formula_input(), \ref engine
   */
  static node_input_declaration input_declaration(const pointwise_node&, int) {
    throw std::invalid_argument(
        "declare_node_input: the inputs of a formula node are declared from its specification: declare_formula_input()");
  }
  /**
   * \ingroup engine_nodes
   * \brief Placeholder inverse returning `0.0`; not called because `has_inverse` is `false`.
   * \return `0.0`.
   */
  static double inverse(const pointwise_node&, double) { return 0.0; }
};

/**
 * \ingroup engine_nodes
 * \brief Compile-time list of pointwise node types.
 *
 * \tparam Ts Node type descriptors.
 * \see library_node_types, visit_node_type(), \ref engine
 */
template <class... Ts>
struct node_type_list {};
/**
 * \ingroup engine_nodes
 * \brief Node types of the library in the order of their `pointwise_node_kind` values.
 *
 * Checked at compile time to follow `pointwise_node_kind` order (`link_node_type`,
 * `smooth_of_value_node_type`, `box_cox_of_data_node_type`,
 * `box_cox_log_jacobian_node_type`, `formula_node_type`, `yeo_johnson_of_data_node_type`,
 * `yeo_johnson_log_jacobian_node_type`). Kernels and host helpers dispatch from
 * `pointwise_node::kind` through this list.
 *
 * \see node_type_list, link_node_type, smooth_of_value_node_type, box_cox_of_data_node_type, box_cox_log_jacobian_node_type, formula_node_type, yeo_johnson_of_data_node_type, yeo_johnson_log_jacobian_node_type, visit_node_type(), \ref engine
 */
using library_node_types =
    node_type_list<link_node_type, smooth_of_value_node_type, box_cox_of_data_node_type,
                   box_cox_log_jacobian_node_type, formula_node_type, yeo_johnson_of_data_node_type,
                   yeo_johnson_log_jacobian_node_type>;

namespace detail_node {
template <class... Ts>
constexpr bool kinds_in_order(node_type_list<Ts...>) {
  int k = 0;
  return ((static_cast<int>(Ts::kind) == k++) && ...);
}
static_assert(kinds_in_order(library_node_types{}), "library_node_types must follow pointwise_node_kind");

template <class... Ts>
LAPLACE_HD int n_inputs_in(node_type_list<Ts...>, pointwise_node_kind kind) {
  int n = 0;
  (void)((kind == Ts::kind ? (n = Ts::n_inputs, true) : false) || ...);
  return n;
}
template <class F, class... Ts>
void visit_in(node_type_list<Ts...>, pointwise_node_kind kind, F&& f) {
  (void)((kind == Ts::kind ? (f(static_cast<const Ts*>(nullptr)), true) : false) || ...);
}
}  // namespace detail_node

/**
 * \ingroup engine_nodes
 * \brief Calls `f` on the host with a null `const T*` for the node type `T` matching `kind`.
 *
 * Folds over `library_node_types` and invokes `f(static_cast<const T*>(nullptr))` for the entry
 * whose `T::kind == kind`.
 *
 * \tparam F Host callable taking a null `const T*` pointer.
 * \param kind Kind of the node to dispatch on.
 * \param f Callable invoked with the matching type tag pointer.
 * \see library_node_types, declare_node(), declare_node_input(), node_inverse(), \ref engine
 */
template <class F>
void visit_node_type(pointwise_node_kind kind, F&& f) {
  detail_node::visit_in(library_node_types{}, kind, f);
}

/**
 * \ingroup engine_nodes
 * \brief Returns the static capability declaration of node `nd`, on the host.
 *
 * Dispatches on `nd.kind` via visit_node_type() over `library_node_types`.
 *
 * \param nd Pointwise node.
 * \return `node_declaration` filled from `T::n_inputs`, `T::max_order`, `T::locality`,
 *         `T::reads_data_column`, `T::data_column_positive`, `T::has_inverse`,
 *         and `T::n_group_kinks`.
 * \see node_declaration, declare_node_input(), visit_node_type(), \ref engine
 */
inline node_declaration declare_node(const pointwise_node& nd) {
  node_declaration d;
  visit_node_type(nd.kind, [&](auto p) {
    using T = std::remove_cv_t<std::remove_pointer_t<decltype(p)>>;
    d = {T::n_inputs, T::max_order, T::locality, T::reads_data_column, T::data_column_positive, T::has_inverse,
         T::n_group_kinks};
  });
  return d;
}

/**
 * \ingroup engine_nodes
 * \brief Returns the declaration of input `j` of node `nd`, on the host.
 *
 * Dispatches on `nd.kind` via visit_node_type() to `T::input_declaration(nd, j)`.
 *
 * \param nd Pointwise node.
 * \param j Zero-based input index in \f$[0,\f$ `nd.n_inputs()`\f$)\f$.
 * \return `node_input_declaration` for input `j` of `nd`.
 * \see node_input_declaration, declare_node(), visit_node_type(), \ref engine
 */
inline node_input_declaration declare_node_input(const pointwise_node& nd, int j) {
  node_input_declaration d;
  visit_node_type(nd.kind, [&](auto p) {
    using T = std::remove_cv_t<std::remove_pointer_t<decltype(p)>>;
    d = T::input_declaration(nd, j);
  });
  return d;
}

/**
 * \ingroup engine_nodes_smooth
 * \brief Returns the declaration of the `smooth_of_value` node's input \f$u\f$ from its block, on the host.
 *
 * Returns `distrib::infinitely_smooth` with `node_kink_placement::none` for a Legendre basis.
 * For a B-spline basis, takes the minimum `continuity` over `sb.spline.regularity_points()`
 * and sets `node_kink_placement::fixed_axis` when that minimum is finite. The input is always
 * declared `node_linearity::nonlinear`.
 *
 * \param sb Smooth node block.
 * \return `node_input_declaration` for input \f$u\f$.
 * \see smooth_of_value_block, declare_node_input(), \ref engine
 */
inline node_input_declaration declare_smooth_input(const smooth_of_value_block& sb) {
  return smooth_of_value_node_type::input_declaration(sb);
}

/**
 * \ingroup engine_nodes
 * \brief Returns the declaration of joint kink `g` of node `nd`, on the host.
 *
 * Dispatches on `nd.kind` via visit_node_type() to `T::group_kink_declaration(nd, g)` when
 * `T::n_group_kinks > 0`. Throws `std::invalid_argument` when `g` is outside \f$[0,\f$
 * `declare_node(nd).n_group_kinks`\f$)\f$.
 *
 * \param nd Pointwise node.
 * \param g Zero-based joint kink index, \f$0 \le g <\f$ `declare_node(nd).n_group_kinks`.
 * \return `node_group_kink_declaration` for joint kink `g` of `nd`.
 * \see node_group_kink_declaration, declare_node(), visit_node_type(), \ref engine
 */
inline node_group_kink_declaration declare_node_group_kink(const pointwise_node& nd, int g) {
  if (g < 0 || g >= declare_node(nd).n_group_kinks)
    throw std::invalid_argument("declare_node_group_kink: the node has no joint kink " + std::to_string(g));
  node_group_kink_declaration d;
  visit_node_type(nd.kind, [&](auto p) {
    using T = std::remove_cv_t<std::remove_pointer_t<decltype(p)>>;
    if constexpr (T::n_group_kinks > 0) {
      d = T::group_kink_declaration(nd, g);
    }
  });
  return d;
}

/**
 * \ingroup engine_nodes
 * \brief Returns the input value producing output `o` for a node with `has_inverse`, on the host.
 *
 * Calls `T::inverse(nd, o)` (for a `link` node, `nd.link.forward(o)`). Throws
 * `std::invalid_argument` when `declare_node(nd).has_inverse` is `false`.
 *
 * \param nd Pointwise node.
 * \param o Node output value.
 * \return Input value producing `o`.
 * \see declare_node(), link_node_type::inverse(), \ref engine
 */
inline double node_inverse(const pointwise_node& nd, double o) {
  if (!declare_node(nd).has_inverse) throw std::invalid_argument("node_inverse: the node has no inverse");
  double u = 0.0;
  visit_node_type(nd.kind, [&](auto p) {
    using T = std::remove_cv_t<std::remove_pointer_t<decltype(p)>>;
    u = T::inverse(nd, o);
  });
  return u;
}

LAPLACE_HD int pointwise_node::n_inputs() const { return detail_node::n_inputs_in(library_node_types{}, kind); }

}  // namespace laplace::engine
