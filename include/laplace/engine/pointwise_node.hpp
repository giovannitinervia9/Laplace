#pragma once

// The nonlinear pointwise nodes of the general route (laplace::engine; plan,
// section 7.8): functions of a few values of the same unit, walked for each
// unit with a switch on their kind. One function per derivative order, each
// computing only its own order (plan, section 7.9, point 2).
//
//   link            o = g^-1(u), g a scalar_bijector (bijector/scalar.hpp):
//                   the inverse link from a predictor to a parameter
//   logistic_curve  o = A / (1 + exp((x_m - t) / s)), inputs (A, x_m, s) and a
//                   data column t: the three-parameter logistic growth curve
//
// For the logistic curve, with z = (x_m - t) / s, p = 1 / (1 + e^z),
// q = p (1 - p) and w = 1 - 2p, the derivatives in (A, x_m, s) are
//   f_A = p,  f_xm = -A q / s,  f_s = A q z / s,
//   f_AA = 0, f_A,xm = -q / s, f_A,s = q z / s,
//   f_xm,xm = A q w / s^2, f_xm,s = A q (1 - w z) / s^2, f_s,s = A q z (w z - 2) / s^2;
// orders three to five (logistic_curve_d3, logistic_curve_d4, logistic_curve_d5) follow from
// f = A h(x_m, s), h = g(z), with the derivatives of g = 1 / (1 + e^z)
//   g1 = -q, g2 = w q, g3 = 2 q^2 - w^2 q, g4 = w^3 q - 8 w q^2,
//   g5 = 22 w^2 q^2 - w^4 q - 16 q^3
// (all derived by SymPy in tools/reference/engine_nodes.py, which checks them
// against SymPy's own derivatives).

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
 * the three-parameter logistic growth curve (`logistic_curve`), a basis expansion of one
 * input value (`smooth_of_value`), the Box-Cox transform of a positive data column
 * (`box_cox_of_data`), the log-Jacobian of that transform (`box_cox_log_jacobian`), or a
 * compiled formula expression (`formula`).
 * A `box_cox_of_data` node evaluates \f$(y^\lambda - 1)/\lambda\f$ for data value \f$y > 0\f$
 * and input \f$\lambda\f$. A `box_cox_log_jacobian` node evaluates \f$(\lambda - 1)\log y\f$
 * for data value \f$y > 0\f$ and input \f$\lambda\f$.
 *
 * \see pointwise_node, smooth_of_value_node_type, box_cox_of_data_node_type, box_cox_log_jacobian_node_type, formula_node_type, \ref engine
 */
enum class pointwise_node_kind : int {
  link = 0,
  logistic_curve = 1,
  smooth_of_value = 2,
  box_cox_of_data = 3,
  box_cox_log_jacobian = 4,
  formula = 5
};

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
 * Set to 3 for `logistic_curve` inputs \f$(A, x_m, s)\f$; `link` and `smooth_of_value` nodes use 1 input.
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
 * \brief Data of the model's `smooth_of_value` node: its coefficient window and basis.
 *
 * Holds the window of \f$J\f$ global coordinates \f$c\f$ starting at `coefficient_first` and the
 * basis selected by `basis` (`spline` or `legendre`). A model holds at most one block, in
 * row_model_spec::smooth and row_model_view::smooth; keeping it out of pointwise_node keeps every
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
 * `logistic_curve` node reads `(input[0], input[1], input[2])` as \f$(A, x_m, s)\f$ together with
 * data column `data_column` as \f$t\f$; a `smooth_of_value` node reads `input[0]` as \f$u\f$ and
 * evaluates \f$\zeta = r(u)^\top c\f$ using the model's smooth_of_value_block (basis selected by
 * `smooth_of_value_block::basis` and coefficients starting at `smooth_of_value_block::coefficient_first`).
 *
 * \see pointwise_node_kind, smooth_basis_kind, smooth_of_value_block, smooth_of_value_node_type, logistic_curve_value(), \ref bijector_scalar "Scalar bijectors", \ref engine
 */
struct pointwise_node {
  pointwise_node_kind kind = pointwise_node_kind::link;
  int input[pointwise_node_input_capacity] = {-1, -1, -1};
  int data_column = -1;               ///< logistic_curve: the column of t
  int formula = -1;                   ///< formula: index in row_model_spec::formulas
  bijector::scalar_bijector link{};   ///< link: g, whose inverse is applied

  /**
   * \ingroup engine_nodes
   * \brief Number of value inputs read by this node (`1` for `link` and `smooth_of_value`, `3` for `logistic_curve`).
   * \return Input count for `kind`.
   */
  LAPLACE_HD int n_inputs() const;

  /**
   * \ingroup engine_nodes
   * \brief A start of the node's inputs from the response and the node's data column, on the host.
   *
   * Only `logistic_curve` has one: \f$A = 1.05 \max_i y_i\f$, then the least-squares line
   * \f$z = a + b\,t\f$ of \f$z_i = \mathrm{logit}(y_i / A)\f$ on \f$t_i\f$ over the units with
   * \f$0.05 A < y_i < 0.95 A\f$, which gives \f$s = 1/b\f$ and \f$x_m = -a/b\f$. The response is read
   * as the curve's own scale, so the node must feed the location of the distrib. Throws
   * `std::invalid_argument`, with the reason, for a `link` node (whose input starts from its parameter's
   * moment instead), when \f$\max_i y_i \le 0\f$, when fewer than two units fall in the band, or when
   * their \f$t\f$ do not determine a line with \f$b \ne 0\f$.
   *
   * \param y The response of every unit.
   * \param t The node's data column, one value per unit in the order of `y`.
   * \param inputs Output: the start of each of the node's n_inputs() inputs, \f$(A, x_m, s)\f$.
   * \see pointwise_node_kind, \ref engine
   */
  void start_from_data(const std::vector<double>& y, const std::vector<double>& t, double* inputs) const;
};

namespace detail_node {

struct logistic_state {
  double p, q, w, z, is;
};
LAPLACE_HD logistic_state logistic_curve_state(double xm, double s, double t) {
  logistic_state st;
  st.z = (xm - t) / s;
  // one exponential, of -|z|, so that neither p nor q is formed by a difference (q = p (1 - p) loses the digits of q
  // on the tail z << 0, all of them below z = -36.7, where 1 - p rounds to 0) and neither end overflows
  const double e = Kokkos::exp(-Kokkos::fabs(st.z)), r = 1.0 / (1.0 + e);
  st.p = (st.z > 0.0 ? e : 1.0) * r;
  st.q = e * r * r;
  st.w = 1.0 - 2.0 * st.p;
  st.is = 1.0 / s;
  return st;
}

}  // namespace detail_node

/**
 * \ingroup engine_nodes
 * \brief Evaluates the three-parameter logistic growth curve \f$f(A, x_m, s; t) = A / (1 + e^{(x_m - t)/s})\f$.
 *
 * Requires \f$s \ne 0\f$; division by zero or non-finite inputs follow IEEE 754 arithmetic.
 *
 * \param A Asymptote parameter \f$A\f$.
 * \param xm Inflection point \f$x_m\f$.
 * \param s Scale parameter \f$s\f$.
 * \param t Data covariate \f$t\f$.
 * \return Curve value \f$A / (1 + e^{(x_m - t)/s})\f$.
 *
 * \see logistic_curve_d1(), logistic_curve_d2(), \ref engine
 */
LAPLACE_HD double logistic_curve_value(double A, double xm, double s, double t) {
  return A / (1.0 + Kokkos::exp((xm - t) / s));
}
/**
 * \ingroup engine_nodes
 * \brief Evaluates the first partial derivatives of the logistic growth curve in \f$(A, x_m, s)\f$.
 *
 * With \f$z = (x_m - t)/s\f$, \f$p = 1/(1 + e^z)\f$, and \f$q = p(1 - p)\f$, writes
 * \f$f_A = p\f$, \f$f_{x_m} = -A q / s\f$, and \f$f_s = A q z / s\f$ into `f1[0..2]`.
 *
 * \param A Asymptote parameter \f$A\f$.
 * \param xm Inflection point \f$x_m\f$.
 * \param s Scale parameter \f$s\f$ (\f$s \ne 0\f$).
 * \param t Data covariate \f$t\f$.
 * \param f1 Output array of length 3 receiving \f$(f_A, f_{x_m}, f_s)\f$.
 *
 * \see logistic_curve_value(), logistic_curve_d2(), \ref engine
 */
LAPLACE_HD void logistic_curve_d1(double A, double xm, double s, double t, double* f1) {
  const auto st = detail_node::logistic_curve_state(xm, s, t);
  f1[0] = st.p;
  f1[1] = -A * st.q * st.is;
  f1[2] = A * st.q * st.z * st.is;
}
/**
 * \ingroup engine_nodes
 * \brief Evaluates the second partial derivatives of the logistic growth curve in \f$(A, x_m, s)\f$.
 *
 * With \f$z = (x_m - t)/s\f$, \f$p = 1/(1 + e^z)\f$, \f$q = p(1 - p)\f$, and \f$w = 1 - 2p\f$,
 * writes the six derivatives packed on sorted pairs in lexicographic order into `f2[0..5]`:
 * \f$f_{AA} = 0\f$, \f$f_{A, x_m} = -q / s\f$, \f$f_{A, s} = q z / s\f$,
 * \f$f_{x_m, x_m} = A q w / s^2\f$, \f$f_{x_m, s} = A q (1 - w z) / s^2\f$, and
 * \f$f_{s, s} = A q z (w z - 2) / s^2\f$ (verified against SymPy in `tools/reference/engine_nodes.py`).
 *
 * \param A Asymptote parameter \f$A\f$.
 * \param xm Inflection point \f$x_m\f$.
 * \param s Scale parameter \f$s\f$ (\f$s \ne 0\f$).
 * \param t Data covariate \f$t\f$.
 * \param f2 Output array of length 6 receiving \f$(f_{AA}, f_{A,x_m}, f_{A,s}, f_{x_m,x_m}, f_{x_m,s}, f_{s,s})\f$.
 *
 * \see logistic_curve_value(), logistic_curve_d1(), \ref engine
 */
LAPLACE_HD void logistic_curve_d2(double A, double xm, double s, double t, double* f2) {
  const auto st = detail_node::logistic_curve_state(xm, s, t);
  const double is2 = st.is * st.is;
  f2[0] = 0.0;                                         // A A
  f2[1] = -st.q * st.is;                               // A xm
  f2[2] = st.q * st.z * st.is;                         // A s
  f2[3] = A * st.q * st.w * is2;                       // xm xm
  f2[4] = A * st.q * (1.0 - st.w * st.z) * is2;        // xm s
  f2[5] = A * st.q * st.z * (st.w * st.z - 2.0) * is2; // s s
}

namespace detail_node {

// The derivatives of g(z) = 1 / (1 + e^z) to order four in p, q, w
struct logistic_g {
  double g1, g2, g3, g4;
};
LAPLACE_HD logistic_g logistic_curve_g(const logistic_state& st) {
  const double q = st.q, w = st.w;
  return {-q, w * q, 2.0 * q * q - w * w * q, w * w * w * q - 8.0 * w * q * q};
}

}  // namespace detail_node

/**
 * \ingroup engine_nodes
 * \brief Evaluates the third partial derivatives of the logistic growth curve in \f$(A, x_m, s)\f$.
 *
 * Writes the ten derivatives packed on sorted triples of the inputs \f$(A, x_m, s)\f$ in lexicographic
 * order into `f3[0..9]`. With \f$f = A\,h(x_m, s)\f$, \f$h = g(z)\f$, \f$z = (x_m - t)/s\f$ and
 * \f$g(z) = 1/(1 + e^z)\f$, a triple with two or three \f$A\f$ is zero, one with one \f$A\f$ is a second
 * derivative of \f$h\f$, and the others are \f$A\f$ times a third derivative of \f$h\f$:
 * \f$h_{x_m x_m x_m} = g_3/s^3\f$, \f$h_{x_m x_m s} = -(2 g_2 + g_3 z)/s^3\f$,
 * \f$h_{x_m s s} = (2 g_1 + 4 g_2 z + g_3 z^2)/s^3\f$, \f$h_{sss} = -z (6 g_1 + 6 g_2 z + g_3 z^2)/s^3\f$, where
 * \f$g_1 = -q\f$, \f$g_2 = w q\f$, \f$g_3 = 2 q^2 - w^2 q\f$ are the derivatives of \f$g\f$ (derived by SymPy in
 * `tools/reference/engine_nodes.py`).
 *
 * \param A Asymptote parameter \f$A\f$.
 * \param xm Inflection point \f$x_m\f$.
 * \param s Scale parameter \f$s\f$ (\f$s \ne 0\f$).
 * \param t Data covariate \f$t\f$.
 * \param f3 Output array of length 10.
 *
 * \see logistic_curve_d2(), logistic_curve_d4(), \ref engine
 */
LAPLACE_HD void logistic_curve_d3(double A, double xm, double s, double t, double* f3) {
  const auto st = detail_node::logistic_curve_state(xm, s, t);
  const auto g = detail_node::logistic_curve_g(st);
  const double z = st.z, is2 = st.is * st.is, is3 = is2 * st.is;
  f3[0] = 0.0, f3[1] = 0.0, f3[2] = 0.0;                         // AAA AAxm AAs
  f3[3] = g.g2 * is2;                                            // A xm xm
  f3[4] = -(g.g1 + g.g2 * z) * is2;                              // A xm s
  f3[5] = z * (2.0 * g.g1 + g.g2 * z) * is2;                     // A s s
  f3[6] = A * g.g3 * is3;                                        // xm xm xm
  f3[7] = -A * (2.0 * g.g2 + g.g3 * z) * is3;                    // xm xm s
  f3[8] = A * (2.0 * g.g1 + z * (4.0 * g.g2 + g.g3 * z)) * is3;  // xm s s
  f3[9] = -A * z * (6.0 * g.g1 + z * (6.0 * g.g2 + g.g3 * z)) * is3;  // s s s
}

/**
 * \ingroup engine_nodes
 * \brief Evaluates the fourth partial derivatives of the logistic growth curve in \f$(A, x_m, s)\f$.
 *
 * Writes the fifteen derivatives packed on sorted quadruples of the inputs \f$(A, x_m, s)\f$ in
 * lexicographic order into `f4[0..14]`. In the notation of logistic_curve_d3(), a quadruple with two or
 * more \f$A\f$ is zero, one with one \f$A\f$ is a third derivative of \f$h\f$, and the others are \f$A\f$
 * times \f$h_{x_m^4} = g_4/s^4\f$, \f$h_{x_m^3 s} = -(3 g_3 + g_4 z)/s^4\f$,
 * \f$h_{x_m^2 s^2} = (6 g_2 + 6 g_3 z + g_4 z^2)/s^4\f$,
 * \f$h_{x_m s^3} = -(6 g_1 + 18 g_2 z + 9 g_3 z^2 + g_4 z^3)/s^4\f$ and
 * \f$h_{s^4} = z (24 g_1 + 36 g_2 z + 12 g_3 z^2 + g_4 z^3)/s^4\f$, with \f$g_4 = w^3 q - 8 w q^2\f$
 * (derived by SymPy in `tools/reference/engine_nodes.py`).
 *
 * \param A Asymptote parameter \f$A\f$.
 * \param xm Inflection point \f$x_m\f$.
 * \param s Scale parameter \f$s\f$ (\f$s \ne 0\f$).
 * \param t Data covariate \f$t\f$.
 * \param f4 Output array of length 15.
 *
 * \see logistic_curve_d3(), \ref engine
 */
LAPLACE_HD void logistic_curve_d4(double A, double xm, double s, double t, double* f4) {
  const auto st = detail_node::logistic_curve_state(xm, s, t);
  const auto g = detail_node::logistic_curve_g(st);
  const double z = st.z, is2 = st.is * st.is, is3 = is2 * st.is, is4 = is3 * st.is;
  for (int k = 0; k < 6; ++k) f4[k] = 0.0;                                           // two or more A
  f4[6] = g.g3 * is3;                                                                // A xm xm xm
  f4[7] = -(2.0 * g.g2 + g.g3 * z) * is3;                                            // A xm xm s
  f4[8] = (2.0 * g.g1 + z * (4.0 * g.g2 + g.g3 * z)) * is3;                          // A xm s s
  f4[9] = -z * (6.0 * g.g1 + z * (6.0 * g.g2 + g.g3 * z)) * is3;                     // A s s s
  f4[10] = A * g.g4 * is4;                                                           // xm^4
  f4[11] = -A * (3.0 * g.g3 + g.g4 * z) * is4;                                       // xm^3 s
  f4[12] = A * (6.0 * g.g2 + z * (6.0 * g.g3 + g.g4 * z)) * is4;                     // xm^2 s^2
  f4[13] = -A * (6.0 * g.g1 + z * (18.0 * g.g2 + z * (9.0 * g.g3 + g.g4 * z))) * is4;  // xm s^3
  f4[14] = A * z * (24.0 * g.g1 + z * (36.0 * g.g2 + z * (12.0 * g.g3 + g.g4 * z))) * is4;  // s^4
}

namespace detail_node {

// The fifth derivative of g(z) = 1 / (1 + e^z), apart from logistic_curve_g, which the kernels of order four call
LAPLACE_HD double logistic_curve_g5(const logistic_state& st) {
  const double q = st.q, w2 = st.w * st.w;
  return q * (w2 * (22.0 * q - w2) - 16.0 * q * q);
}

}  // namespace detail_node

/**
 * \ingroup engine_nodes
 * \brief Evaluates the fifth partial derivatives of the logistic growth curve in \f$(A, x_m, s)\f$.
 *
 * Writes the twenty-one derivatives packed on sorted quintuples of the inputs \f$(A, x_m, s)\f$ in
 * lexicographic order into `f5[0..20]`. In the notation of logistic_curve_d3(), a quintuple with two or
 * more \f$A\f$ is zero, one with one \f$A\f$ is a fourth derivative of \f$h\f$ (logistic_curve_d4()), and
 * the others are \f$A\f$ times \f$h_{x_m^5} = g_5/s^5\f$, \f$h_{x_m^4 s} = -(4 g_4 + g_5 z)/s^5\f$,
 * \f$h_{x_m^3 s^2} = (12 g_3 + 8 g_4 z + g_5 z^2)/s^5\f$,
 * \f$h_{x_m^2 s^3} = -(24 g_2 + 36 g_3 z + 12 g_4 z^2 + g_5 z^3)/s^5\f$,
 * \f$h_{x_m s^4} = (24 g_1 + 96 g_2 z + 72 g_3 z^2 + 16 g_4 z^3 + g_5 z^4)/s^5\f$ and
 * \f$h_{s^5} = -z (120 g_1 + 240 g_2 z + 120 g_3 z^2 + 20 g_4 z^3 + g_5 z^4)/s^5\f$, with
 * \f$g_5 = 22 w^2 q^2 - w^4 q - 16 q^3\f$ (derived by SymPy in `tools/reference/engine_nodes.py`).
 *
 * \param A Asymptote parameter \f$A\f$.
 * \param xm Inflection point \f$x_m\f$.
 * \param s Scale parameter \f$s\f$ (\f$s \ne 0\f$).
 * \param t Data covariate \f$t\f$.
 * \param f5 Output array of length 21.
 *
 * \see logistic_curve_d4(), \ref engine
 */
LAPLACE_HD void logistic_curve_d5(double A, double xm, double s, double t, double* f5) {
  const auto st = detail_node::logistic_curve_state(xm, s, t);
  const auto g = detail_node::logistic_curve_g(st);
  const double g5 = detail_node::logistic_curve_g5(st);
  const double z = st.z, is2 = st.is * st.is, is3 = is2 * st.is, is4 = is3 * st.is, is5 = is4 * st.is;
  for (int k = 0; k < 10; ++k) f5[k] = 0.0;                                            // two or more A
  f5[10] = g.g4 * is4;                                                                 // A xm^4
  f5[11] = -(3.0 * g.g3 + g.g4 * z) * is4;                                             // A xm^3 s
  f5[12] = (6.0 * g.g2 + z * (6.0 * g.g3 + g.g4 * z)) * is4;                           // A xm^2 s^2
  f5[13] = -(6.0 * g.g1 + z * (18.0 * g.g2 + z * (9.0 * g.g3 + g.g4 * z))) * is4;      // A xm s^3
  f5[14] = z * (24.0 * g.g1 + z * (36.0 * g.g2 + z * (12.0 * g.g3 + g.g4 * z))) * is4;  // A s^4
  f5[15] = A * g5 * is5;                                                               // xm^5
  f5[16] = -A * (4.0 * g.g4 + g5 * z) * is5;                                           // xm^4 s
  f5[17] = A * (12.0 * g.g3 + z * (8.0 * g.g4 + g5 * z)) * is5;                        // xm^3 s^2
  f5[18] = -A * (24.0 * g.g2 + z * (36.0 * g.g3 + z * (12.0 * g.g4 + g5 * z))) * is5;  // xm^2 s^3
  f5[19] = A * (24.0 * g.g1 + z * (96.0 * g.g2 + z * (72.0 * g.g3 + z * (16.0 * g.g4 + g5 * z)))) * is5;  // xm s^4
  f5[20] = -A * z * (120.0 * g.g1 + z * (240.0 * g.g2 + z * (120.0 * g.g3 + z * (20.0 * g.g4 + g5 * z)))) * is5;  // s^5
}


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
 * \brief Evaluates the Box-Cox transform \f$h(\lambda) = (y^\lambda - 1)/\lambda\f$ and its derivatives in \f$\lambda\f$ to order \f$K\f$.
 *
 * Writes \f$h^{(0)}(\lambda), \dots, h^{(K)}(\lambda)\f$ into `h[0..K]` for \f$y > 0\f$ and
 * \f$0 \le K \le 5\f$, with \f$L = \log y\f$. When \f$L = 0\f$, every derivative is zero. When
 * \f$|\lambda L| <\f$ `box_cox_series_threshold`, each order \f$k\f$ sums the power series
 * \f$\sum_{m \ge 0} L^{m+k+1}\lambda^m / ((m + k + 1)\,m!)\f$ until the term is at most
 * \f$4\varepsilon\f$ times the running sum or \f$m = 60\f$. Otherwise it evaluates the closed form
 * \f$y^\lambda \sum_{j=0}^{k} (-1)^{k-j} (k!/j!) L^j \lambda^{j-k-1} - (-1)^k k! \lambda^{-k-1}\f$
 * with \f$y^\lambda = \exp(\lambda L)\f$.
 *
 * \param lambda Transform exponent \f$\lambda\f$.
 * \param y Positive data value \f$y > 0\f$.
 * \param K Highest derivative order to compute (\f$0 \le K \le 5\f$).
 * \param h Output array of length at least `K + 1`.
 *
 * \see box_cox_value(), box_cox_series_threshold, box_cox_of_data_node_type, \ref engine
 */
LAPLACE_HD void box_cox_derivatives(double lambda, double y, int K, double* h) {
  const double L = Kokkos::log(y);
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
  bool has_start_from_data = false;  ///< start_from_data() exists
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
  /// No separate start from data (`false`).
  static constexpr bool has_start_from_data = false;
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
 * \ingroup engine_nodes
 * \brief Node type descriptor for the three-parameter logistic growth curve \f$o = A / (1 + e^{(x_m - t)/s})\f$.
 *
 * Reads three inputs \f$(A, x_m, s)\f$ in `x[0..2]` and data covariate \f$t\f$, delegating to
 * logistic_curve_value() and logistic_curve_d1() through logistic_curve_d5() with packed tensor sizes
 * 3, 6, 10, 15, and 21.
 *
 * \see pointwise_node, logistic_curve_value(), node_declaration, node_input_declaration, \ref engine
 */
struct logistic_curve_node_type {
  /// Node kind tag matching `pointwise_node_kind::logistic_curve`.
  static constexpr pointwise_node_kind kind = pointwise_node_kind::logistic_curve;
  /// Number of value inputs (`3`).
  static constexpr int n_inputs = 3;
  /// Maximum derivative order implemented (`5`).
  static constexpr int max_order = 5;
  /// Locality of the node (`node_locality::by_row`).
  static constexpr node_locality locality = node_locality::by_row;
  /// Reads the data column `t` (`true`).
  static constexpr bool reads_data_column = true;
  /// Does not require the data column to be positive (`false`).
  static constexpr bool data_column_positive = false;
  /// Not invertible from the output alone (`false`).
  static constexpr bool has_inverse = false;
  /// Provides start_from_data() (`true`).
  static constexpr bool has_start_from_data = true;
  /// Number of joint kinks of groups of inputs (`0`).
  static constexpr int n_group_kinks = 0;

  /**
   * \ingroup engine_nodes
   * \brief Declares input `j` of the logistic curve node.
   *
   * Every input is `distrib::infinitely_smooth` with `kink_placement::none` and
   * `between_kinks::smooth`. Input `0` (\f$A\f$) is `linear` because \f$o = A\,h(x_m, s)\f$, while
   * inputs `1` (\f$x_m\f$) and `2` (\f$s\f$) are `nonlinear`.
   *
   * \param j Zero-based input index (`0`, `1`, or `2`).
   * \return Input declaration for input `j`.
   */
  static node_input_declaration input_declaration(const pointwise_node&, int j) {
    node_input_declaration d;
    if (j == 0) d.linearity = node_linearity::linear;  // o = A h(x_m, s)
    return d;
  }
  /**
   * \ingroup engine_nodes
   * \brief Placeholder inverse returning `0.0`; not called because `has_inverse` is `false`.
   * \return `0.0`.
   */
  static double inverse(const pointwise_node&, double) { return 0.0; }  // never called: has_inverse is false

  /**
   * \ingroup engine_nodes
   * \brief Evaluates logistic_curve_value() at `(x[0], x[1], x[2], t)`.
   * \param x Input array \f$(A, x_m, s)\f$ of length 3.
   * \param t Data covariate \f$t\f$.
   * \return Curve value.
   */
  LAPLACE_HD static double value(const pointwise_node&, const double* x, double t) { return logistic_curve_value(x[0], x[1], x[2], t); }
  /**
   * \ingroup engine_nodes
   * \brief Evaluates logistic_curve_d1() at `(x[0], x[1], x[2], t)` into `f[0..2]`.
   * \param x Input array \f$(A, x_m, s)\f$ of length 3.
   * \param t Data covariate \f$t\f$.
   * \param f Output array of length 3.
   */
  LAPLACE_HD static void d1(const pointwise_node&, const double* x, double t, double* f) { logistic_curve_d1(x[0], x[1], x[2], t, f); }
  /**
   * \ingroup engine_nodes
   * \brief Evaluates logistic_curve_d2() at `(x[0], x[1], x[2], t)` into `f[0..5]`.
   * \param x Input array \f$(A, x_m, s)\f$ of length 3.
   * \param t Data covariate \f$t\f$.
   * \param f Output array of length 6.
   */
  LAPLACE_HD static void d2(const pointwise_node&, const double* x, double t, double* f) { logistic_curve_d2(x[0], x[1], x[2], t, f); }
  /**
   * \ingroup engine_nodes
   * \brief Evaluates logistic_curve_d3() at `(x[0], x[1], x[2], t)` into `f[0..9]`.
   * \param x Input array \f$(A, x_m, s)\f$ of length 3.
   * \param t Data covariate \f$t\f$.
   * \param f Output array of length 10.
   */
  LAPLACE_HD static void d3(const pointwise_node&, const double* x, double t, double* f) { logistic_curve_d3(x[0], x[1], x[2], t, f); }
  /**
   * \ingroup engine_nodes
   * \brief Evaluates logistic_curve_d4() at `(x[0], x[1], x[2], t)` into `f[0..14]`.
   * \param x Input array \f$(A, x_m, s)\f$ of length 3.
   * \param t Data covariate \f$t\f$.
   * \param f Output array of length 15.
   */
  LAPLACE_HD static void d4(const pointwise_node&, const double* x, double t, double* f) { logistic_curve_d4(x[0], x[1], x[2], t, f); }
  /**
   * \ingroup engine_nodes
   * \brief Evaluates logistic_curve_d5() at `(x[0], x[1], x[2], t)` into `f[0..20]`.
   * \param x Input array \f$(A, x_m, s)\f$ of length 3.
   * \param t Data covariate \f$t\f$.
   * \param f Output array of length 21.
   */
  LAPLACE_HD static void d5(const pointwise_node&, const double* x, double t, double* f) { logistic_curve_d5(x[0], x[1], x[2], t, f); }

  /**
   * \ingroup engine_nodes
   * \brief Computes starting values \f$(A, x_m, s)\f$ from response `y` and covariate `t`.
   *
   * Sets \f$A = 1.05 \max_i y_i\f$ and fits the least-squares line \f$z = a + b\,t\f$ of
   * \f$\operatorname{logit}(y_i / A)\f$ on \f$t_i\f$ over \f$0.05 A < y_i < 0.95 A\f$, returning
   * `inputs[0] = A`, `inputs[1] = -a / b`, and `inputs[2] = 1 / b`. Throws `std::invalid_argument`
   * when \f$\max_i y_i \le 0\f$ or when the band does not determine a finite nonzero slope \f$b\f$.
   *
   * \param y Unit response vector.
   * \param t Unit covariate vector matching `y`.
   * \param inputs Output array of length 3 receiving \f$(A, x_m, s)\f$.
   */
  static void start_from_data(const std::vector<double>& y, const std::vector<double>& t, double* inputs) {
    double A = 0.0;
    for (double v : y) A = v > A ? v : A;
    if (!(A > 0.0)) throw std::invalid_argument("pointwise_node::start_from_data: the logistic curve needs a positive response");
    A *= 1.05;
    double n = 0.0, st = 0.0, sz = 0.0, stt = 0.0, stz = 0.0;
    for (std::size_t i = 0; i < y.size(); ++i) {
      const double p = y[i] / A;
      if (!(p > 0.05 && p < 0.95)) continue;
      const double z = std::log(p / (1.0 - p));
      n += 1.0, st += t[i], sz += z, stt += t[i] * t[i], stz += t[i] * z;
    }
    const double den = n * stt - st * st, b = n > 1.0 && den != 0.0 ? (n * stz - st * sz) / den : 0.0;
    if (!(std::isfinite(b) && b != 0.0))
      throw std::invalid_argument("pointwise_node::start_from_data: the logistic curve's band 0.05 A < y < 0.95 A "
                                  "does not determine a line in t");
    const double a = (sz - b * st) / n;
    inputs[0] = A, inputs[1] = -a / b, inputs[2] = 1.0 / b;
  }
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
  /// No separate start from data (`false`).
  static constexpr bool has_start_from_data = false;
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

/**
 * \ingroup engine_nodes_response
 * \brief Node type descriptor for the Box-Cox transform of a positive data column, \f$o = (t^\lambda - 1)/\lambda\f$.
 *
 * Reads one input \f$\lambda\f$ (`x[0]`) and a positive data column \f$t > 0\f$, evaluating
 * \f$h(\lambda) = (t^\lambda - 1)/\lambda\f$ (extended at \f$\lambda = 0\f$ by \f$\log t\f$) and
 * its derivatives in \f$\lambda\f$ up to order 5 through box_cox_value() and
 * box_cox_derivatives(). Uses the power series when \f$|\lambda \log t| <\f$
 * `box_cox_series_threshold` and the closed form otherwise.
 *
 * \see pointwise_node, box_cox_value(), box_cox_derivatives(), box_cox_series_threshold, node_declaration, node_input_declaration, \ref engine
 */
struct box_cox_of_data_node_type {
  /// Node kind tag matching `pointwise_node_kind::box_cox_of_data`.
  static constexpr pointwise_node_kind kind = pointwise_node_kind::box_cox_of_data;
  /// Number of value inputs (`1`, for \f$\lambda\f$).
  static constexpr int n_inputs = 1;
  /// Maximum derivative order implemented (`5`).
  static constexpr int max_order = 5;
  /// Locality of the node (`node_locality::by_row`).
  static constexpr node_locality locality = node_locality::by_row;
  /// Reads the data column `t` (`true`).
  static constexpr bool reads_data_column = true;
  /// Requires every value of the data column `t` to be positive (`true`).
  static constexpr bool data_column_positive = true;
  /// Not invertible from the output alone (`false`).
  static constexpr bool has_inverse = false;
  /// No separate start from data (`false`).
  static constexpr bool has_start_from_data = false;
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
   * \brief Evaluates box_cox_value() at `(x[0], t)`.
   * \param x Input array of length 1 holding \f$\lambda\f$.
   * \param t Positive data value \f$t > 0\f$.
   * \return Transform value \f$(t^\lambda - 1)/\lambda\f$.
   */
  LAPLACE_HD static double value(const pointwise_node&, const double* x, double t) { return box_cox_value(x[0], t); }
  /**
   * \ingroup engine_nodes_response
   * \brief Evaluates the first derivative in \f$\lambda\f$ into `f[0]`.
   * \param x Input array of length 1 holding \f$\lambda\f$.
   * \param t Positive data value \f$t > 0\f$.
   * \param f Output array of length 1.
   */
  LAPLACE_HD static void d1(const pointwise_node&, const double* x, double t, double* f) {
    double h[2];
    box_cox_derivatives(x[0], t, 1, h);
    f[0] = h[1];
  }
  /**
   * \ingroup engine_nodes_response
   * \brief Evaluates the second derivative in \f$\lambda\f$ into `f[0]`.
   * \param x Input array of length 1 holding \f$\lambda\f$.
   * \param t Positive data value \f$t > 0\f$.
   * \param f Output array of length 1.
   */
  LAPLACE_HD static void d2(const pointwise_node&, const double* x, double t, double* f) {
    double h[3];
    box_cox_derivatives(x[0], t, 2, h);
    f[0] = h[2];
  }
  /**
   * \ingroup engine_nodes_response
   * \brief Evaluates the third derivative in \f$\lambda\f$ into `f[0]`.
   * \param x Input array of length 1 holding \f$\lambda\f$.
   * \param t Positive data value \f$t > 0\f$.
   * \param f Output array of length 1.
   */
  LAPLACE_HD static void d3(const pointwise_node&, const double* x, double t, double* f) {
    double h[4];
    box_cox_derivatives(x[0], t, 3, h);
    f[0] = h[3];
  }
  /**
   * \ingroup engine_nodes_response
   * \brief Evaluates the fourth derivative in \f$\lambda\f$ into `f[0]`.
   * \param x Input array of length 1 holding \f$\lambda\f$.
   * \param t Positive data value \f$t > 0\f$.
   * \param f Output array of length 1.
   */
  LAPLACE_HD static void d4(const pointwise_node&, const double* x, double t, double* f) {
    double h[5];
    box_cox_derivatives(x[0], t, 4, h);
    f[0] = h[4];
  }
  /**
   * \ingroup engine_nodes_response
   * \brief Evaluates the fifth derivative in \f$\lambda\f$ into `f[0]`.
   * \param x Input array of length 1 holding \f$\lambda\f$.
   * \param t Positive data value \f$t > 0\f$.
   * \param f Output array of length 1.
   */
  LAPLACE_HD static void d5(const pointwise_node&, const double* x, double t, double* f) {
    double h[6];
    box_cox_derivatives(x[0], t, 5, h);
    f[0] = h[5];
  }
};

/**
 * \ingroup engine_nodes_response
 * \brief Node type descriptor for the log-Jacobian of the Box-Cox transform, \f$o = (\lambda - 1)\log t\f$.
 *
 * Reads one input \f$\lambda\f$ (`x[0]`) and a positive data column \f$t > 0\f$, evaluating
 * \f$(\lambda - 1)\log t\f$ directly for all \f$\lambda\f$ (no series branch is needed). Its
 * first derivative in \f$\lambda\f$ is \f$\log t\f$ and all derivatives of orders 2 through 5
 * are zero; the input is declared linear.
 *
 * \see pointwise_node, box_cox_of_data_node_type, node_declaration, node_input_declaration, \ref engine
 */
struct box_cox_log_jacobian_node_type {
  /// Node kind tag matching `pointwise_node_kind::box_cox_log_jacobian`.
  static constexpr pointwise_node_kind kind = pointwise_node_kind::box_cox_log_jacobian;
  /// Number of value inputs (`1`, for \f$\lambda\f$).
  static constexpr int n_inputs = 1;
  /// Maximum derivative order implemented (`5`).
  static constexpr int max_order = 5;
  /// Locality of the node (`node_locality::by_row`).
  static constexpr node_locality locality = node_locality::by_row;
  /// Reads the data column `t` (`true`).
  static constexpr bool reads_data_column = true;
  /// Requires every value of the data column `t` to be positive (`true`).
  static constexpr bool data_column_positive = true;
  /// Not invertible from the output alone (`false`).
  static constexpr bool has_inverse = false;
  /// No separate start from data (`false`).
  static constexpr bool has_start_from_data = false;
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
   * \brief Evaluates \f$(\lambda - 1)\log t\f$ at `(x[0], t)`.
   * \param x Input array of length 1 holding \f$\lambda\f$.
   * \param t Positive data value \f$t > 0\f$.
   * \return Log-Jacobian \f$(\lambda - 1)\log t\f$.
   */
  LAPLACE_HD static double value(const pointwise_node&, const double* x, double t) { return (x[0] - 1.0) * Kokkos::log(t); }
  /**
   * \ingroup engine_nodes_response
   * \brief Evaluates the first derivative \f$\log t\f$ into `f[0]`.
   * \param t Positive data value \f$t > 0\f$.
   * \param f Output array of length 1.
   */
  LAPLACE_HD static void d1(const pointwise_node&, const double*, double t, double* f) { f[0] = Kokkos::log(t); }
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
  /// No separate start from data (`false`).
  static constexpr bool has_start_from_data = false;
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
 * `logistic_curve_node_type`, `smooth_of_value_node_type`, `box_cox_of_data_node_type`,
 * `box_cox_log_jacobian_node_type`, `formula_node_type`). Kernels and host helpers dispatch from
 * `pointwise_node::kind` through this list.
 *
 * \see node_type_list, link_node_type, logistic_curve_node_type, smooth_of_value_node_type, box_cox_of_data_node_type, box_cox_log_jacobian_node_type, formula_node_type, visit_node_type(), \ref engine
 */
using library_node_types =
    node_type_list<link_node_type, logistic_curve_node_type, smooth_of_value_node_type, box_cox_of_data_node_type,
                   box_cox_log_jacobian_node_type, formula_node_type>;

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
 *         `T::has_start_from_data`, and `T::n_group_kinks`.
 * \see node_declaration, declare_node_input(), visit_node_type(), \ref engine
 */
inline node_declaration declare_node(const pointwise_node& nd) {
  node_declaration d;
  visit_node_type(nd.kind, [&](auto p) {
    using T = std::remove_cv_t<std::remove_pointer_t<decltype(p)>>;
    d = {T::n_inputs, T::max_order, T::locality, T::reads_data_column, T::data_column_positive, T::has_inverse,
         T::has_start_from_data, T::n_group_kinks};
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

inline void pointwise_node::start_from_data(const std::vector<double>& y, const std::vector<double>& t, double* inputs) const {
  bool done = false;
  visit_node_type(kind, [&](auto p) {
    using T = std::remove_cv_t<std::remove_pointer_t<decltype(p)>>;
    if constexpr (T::has_start_from_data) {
      T::start_from_data(y, t, inputs);
      done = true;
    }
  });
  if (!done) throw std::invalid_argument("pointwise_node::start_from_data: this node has no start of its own");
}

}  // namespace laplace::engine
