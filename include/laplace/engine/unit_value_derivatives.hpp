#pragma once

// The first derivatives of the parameters of the law of every unit in the coordinates of the model (laplace::engine), as the
// chain rule through its nodes leaves them: in the linear predictors, and in the coefficients of the smooths of a value.
//
// The kernel reads no law. For unit i it runs the forward pass of the row kernels to order one
// (detail_runtime::rt_forward()), in which the value zeta_s = r(u_s)' c_s of a smooth is a direction of its own, beside the
// predictors. The argument u_s depends on the predictors and on earlier smooths only, so from the last smooth to the first
//
//   d theta_p / d e  +=  (d theta_p / d zeta_s) r'(u_s)' c_s (d u_s / d e),   e a predictor or an earlier smooth,
//
// and d theta_p / d c_s = (d theta_p / d zeta_s) r(u_s).

#include <laplace/core/config.hpp>
#include <laplace/engine/coordinate_chart.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/unit_values.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_unit_values
 * \brief The first derivatives of the parameters of the law of every unit, on the host, in the order of the data.
 *
 * With \f$\theta_{ij}\f$ the parameter \f$j\f$ of unit \f$i\f$, \f$\eta_{ir}\f$ its linear predictors and \f$c_s\f$ the
 * coefficients of smooth \f$s\f$ of a value, the derivative of \f$\theta_{ij}\f$ in \f$c_{sk}\f$ is `in_smooth` at
 * \f$(i, j, s)\f$ times the basis function \f$k\f$ at the argument of the smooth, which `basis_row` holds.
 * \see row_model_value_derivatives(), \ref engine_unit_values
 */
struct unit_value_derivatives {
  int n_units = 0;       ///< \f$n\f$
  int n_params = 0;      ///< \f$P\f$, the parameters of the law
  int n_predictors = 0;  ///< \f$R\f$
  int n_smooths = 0;     ///< \f$S\f$, the smooths of a value
  int row_width = 0;     ///< \f$w\f$, the largest number of basis functions of a smooth that differ from zero at a point

  /// \f$n \times P\f$: the parameters \f$\theta_{ij}\f$ themselves.
  std::vector<double> parameter;
  /// \f$n \times P \times R\f$: \f$\partial \theta_{ij} / \partial \eta_{ir}\f$, the smooths of a value followed through.
  std::vector<double> in_predictor;
  /// \f$n \times P \times S\f$: the derivative in the value of each smooth.
  std::vector<double> in_smooth;
  /// \f$n \times S\f$: the coordinate of the first basis function in `basis_row`.
  std::vector<int> first_coordinate;
  /// \f$n \times S \times w\f$: the basis functions at the argument of the smooth; zero after the last one.
  std::vector<double> basis_row;
};

namespace detail_unit_values {

// the block of smooth s, and its node
LAPLACE_HD const smooth_of_value_block& smooth_block(const row_model_view& M, int s) {
  return M.smooths ? M.smooths->block[s] : M.smooth;
}
LAPLACE_HD int smooth_node_index(const row_model_view& M, int s) { return M.smooths ? M.smooths->node[s] : M.smooth_node; }

inline void evaluate_value_derivatives(const row_model& m, const xview& x, int width, const table& theta, const table& D,
                                       const table& first, const table& basis) {
  const row_model_view M = m.view;
  const int E = M.R + M.n_smooths, P = M.P;
  const int ws_doubles = detail_runtime::rt_forward_ws_doubles(E, M.n_nodes, 1, P + 1);
  for_each_block(
      "laplace::engine::unit_value_derivatives", M, M.n_local() + P + 1 + ws_doubles,
      LAPLACE_KERNEL_LAMBDA(const int b, double* xl) {
        const int L = M.n_local(), S = detail_runtime::rt_value_stride(E, 1);
        for (int s = 0; s < L; ++s) xl[s] = x(M.global_index(s, b));
        double* const th = xl + L;
        double* const ws = th + P + 1;
        for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
          detail_runtime::rt_forward(M, i, xl, 1, P, ws, th);
          for (int p = 0; p < P; ++p) theta(i, p) = th[p];
          double* const d = &D(i, 0);  // P x E
          for (int p = 0; p < P; ++p)
            for (int e = 0; e < E; ++e) d[p * E + e] = ws[M.param_value[p] * S + 1 + e];
          for (int s = M.n_smooths - 1; s >= 0; --s) {
            const smooth_of_value_block& sb = smooth_block(M, s);
            const double* const u = ws + M.nodes[smooth_node_index(M, s)].input[0] * S;
            double r[smooth_row_capacity];
            const int w = smooth_of_value_node_type::row_width(sb), f1 = smooth_of_value_node_type::row(sb, 1, u[0], r);
            double slope = 0.0;
            for (int k = 0; k < w; ++k) slope += r[k] * xl[sb.coefficient_first + f1 + k];
            for (int p = 0; p < P; ++p)
              for (int e = 0; e < E; ++e) d[p * E + e] += d[p * E + M.R + s] * slope * u[1 + e];  // u is flat in s
            const int f = smooth_of_value_node_type::row(sb, 0, u[0], r);
            first(i, s) = sb.coefficient_first + f;
            for (int k = 0; k < w; ++k) basis(i, s * width + k) = r[k];
          }
        }
      });
}

}  // namespace detail_unit_values

/**
 * \ingroup engine_unit_values
 * \brief The first derivatives of the parameters that row_model_unit_law_values() gives, at the coordinates `x`.
 *
 * It evaluates no law, so it takes no list. The derivatives go through every node: links, formulas, transformations of the
 * response and smooths of a value, one inside the other included.
 *
 * Throws `std::invalid_argument` if `x` does not have `m.n_coordinates()` numbers, and for a model with a recursion,
 * whose parameters depend on the past of the series, or with a vector response beyond the capacities of one response
 * (row_model_view::has_wide_layer). Runs on the host.
 * \param m Built model from build_row_model().
 * \param x Coordinates of the model.
 * \return The derivatives, in the order of the data.
 * \see unit_value_derivatives, row_model_unit_law_values(), \ref engine_unit_values
 */
inline unit_value_derivatives row_model_value_derivatives(const row_model& m, const std::vector<double>& x) {
  const row_model_view& M = m.view;
  if (static_cast<int>(x.size()) != M.n_coordinates())
    throw std::invalid_argument("row_model_value_derivatives: x must hold N numbers");
  if (m.rec.n_series > 0) throw std::invalid_argument("row_model_value_derivatives: the model has a recursion");
  if (M.has_wide_layer)
    throw std::invalid_argument("row_model_value_derivatives: the vector response has more parameters or nodes than the "
                                "node layer of one response holds");
  Kokkos::View<double*, row_model_view::mem> xd("laplace::engine::unit_value_derivatives_x", x.size());
  const auto h = Kokkos::create_mirror_view(xd);
  for (std::size_t j = 0; j < x.size(); ++j) h(j) = x[j];
  Kokkos::deep_copy(xd, h);

  unit_value_derivatives out;
  out.n_units = M.n, out.n_params = M.P, out.n_predictors = M.R, out.n_smooths = M.n_smooths;
  for (int s = 0; s < M.n_smooths; ++s) {
    const smooth_of_value_block& sb = M.host_smooths ? M.host_smooths->block[s] : M.smooth;
    out.row_width = std::max(out.row_width, smooth_of_value_node_type::row_width(sb));
  }
  const int E = M.R + M.n_smooths;
  const detail_unit_values::table theta("unit_values", M.n, M.P), D("unit_value_derivatives", M.n, M.P * E), first("unit_smooth_first", M.n, M.n_smooths),
      basis("unit_smooth_basis", M.n, M.n_smooths * out.row_width);
  detail_unit_values::evaluate_value_derivatives(m, xd, out.row_width, theta, D, first, basis);
  out.parameter = detail_unit_values::in_data_order(m, theta);
  const std::vector<double> d = detail_unit_values::in_data_order(m, D);
  for (std::size_t q = 0; q < d.size(); ++q)
    (static_cast<int>(q % static_cast<std::size_t>(E)) < M.R ? out.in_predictor : out.in_smooth).push_back(d[q]);
  for (const double v : detail_unit_values::in_data_order(m, first)) out.first_coordinate.push_back(static_cast<int>(v));
  out.basis_row = detail_unit_values::in_data_order(m, basis);
  return out;
}

}  // namespace laplace::engine
