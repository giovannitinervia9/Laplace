// Builders for the four composed-value and smooth unit models used by the unit-program tests
// and benchmark: nested_gaussian, nested_gamma, smooth_gaussian, and smooth_gamma.
#pragma once

#include <laplace/basis/legendre.hpp>
#include <laplace/engine/row_model.hpp>

#include "engine_models.hpp"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace formula_nested_test {

namespace le = laplace::engine;
namespace lb = laplace::basis;

// Builds the row_model_spec of one of the four unit models:
//   nested_gaussian (R = 4): A = exp(e0), s = exp(e2/2) + 0.1, c = A plogis((t - e1)/s),
//     mu = c + A/(1 + c^2), sigma = exp(e3), law gaussian1.
//   nested_gamma (R = 4): same A, s, c, mu = c + 0.2 A, phi = exp(e3), law gamma1.
//   smooth_gaussian (R = 3): u = e0 exp(-e1 t), f = S(u), sigma = exp(e2),
//     mu = f + 0.1 sigma exp(f/2), law gaussian1.
//   smooth_gamma (R = 3): same u, f, mu = exp(f + e0/4), phi = exp(e2), law gamma1.
// Coordinate r (0 <= r < R) is global with design column e_r, so predictor r equals e_r when x_r = 1.
// For smooth models, the six Legendre smooth coefficients occupy coordinates 3 to 8.
inline le::row_model_spec nested_spec(const std::string& name, const std::vector<std::array<double, 4>>& e,
                                      const std::vector<double>& t, const std::vector<double>& y) {
  const std::size_t n = y.size();
  if (e.size() != n || t.size() != n) {
    throw std::invalid_argument("nested_spec: e, t, and y must have the same length");
  }

  const bool is_nested_gauss = name == "nested_gaussian";
  const bool is_nested_gamma = name == "nested_gamma";
  const bool is_smooth_gauss = name == "smooth_gaussian";
  const bool is_smooth_gamma = name == "smooth_gamma";
  if (!is_nested_gauss && !is_nested_gamma && !is_smooth_gauss && !is_smooth_gamma) {
    throw std::invalid_argument("nested_spec: unknown model " + name);
  }

  const bool smooth = is_smooth_gauss || is_smooth_gamma;
  const int R = smooth ? 3 : 4;

  le::row_model_spec s;
  s.n_predictors = R;
  s.distrib = (is_nested_gauss || is_smooth_gauss) ? engine_test::GAUSS : engine_test::GAMMA;
  s.n_global = smooth ? 9 : 4;
  s.y = y;
  s.data_column = {t};

  for (int r = 0; r < R; ++r) {
    std::vector<double> col(n);
    for (std::size_t i = 0; i < n; ++i) col[i] = e[i][static_cast<std::size_t>(r)];
    s.design.push_back(le::design_column(r, col, r));
  }

  if (!smooth) {
    s.nodes.push_back(engine_test::link_node(0));  // value 4: A = exp(e0)
    const int vA = R;
    const int vs = le::add_formula_node(s, "exp(b / 2) + 0.1", {{"b", 2}});
    const int vc = le::add_formula_node(s, "A * plogis((t - e1) / s)", {{"A", vA}, {"e1", 1}, {"s", vs}}, {{"t", 0}});
    const int vmu = is_nested_gauss ? le::add_formula_node(s, "c + A / (1 + c * c)", {{"c", vc}, {"A", vA}})
                                    : le::add_formula_node(s, "c + 0.2 * A", {{"c", vc}, {"A", vA}});
    s.nodes.push_back(engine_test::link_node(3));  // value 8: sigma or phi = exp(e3)
    const int vscale = R + static_cast<int>(s.nodes.size()) - 1;
    s.param_value = {vmu, vscale};
  } else {
    const int vu = le::add_formula_node(s, "e0 * exp(-e1 * t)", {{"e0", 0}, {"e1", 1}}, {{"t", 0}});
    le::pointwise_node sm;
    sm.kind = le::pointwise_node_kind::smooth_of_value;
    sm.input[0] = vu;
    s.smooths.resize(1);
    s.smooths[0].coefficient_first = 3;
    s.smooths[0].basis = le::smooth_basis_kind::legendre;
    s.smooths[0].legendre = lb::make_legendre_basis(-1.5, 2.5, 5);
    s.nodes.push_back(sm);
    const int vf = R + static_cast<int>(s.nodes.size()) - 1;

    if (is_smooth_gauss) {
      s.nodes.push_back(engine_test::link_node(2));  // sigma = exp(e2)
      const int vsigma = R + static_cast<int>(s.nodes.size()) - 1;
      const int vmu = le::add_formula_node(s, "f + 0.1 * sigma * exp(f / 2)", {{"f", vf}, {"sigma", vsigma}});
      s.param_value = {vmu, vsigma};
    } else {
      const int vmu = le::add_formula_node(s, "exp(f + e0 / 4)", {{"f", vf}, {"e0", 0}});
      s.nodes.push_back(engine_test::link_node(2));  // phi = exp(e2)
      const int vphi = R + static_cast<int>(s.nodes.size()) - 1;
      s.param_value = {vmu, vphi};
    }
  }

  return s;
}

// Returns the coordinate vector x for one of the four unit models: ones for the R global
// predictor coordinates, followed by the six Legendre coefficients for the smooth models.
inline std::vector<double> nested_point(const std::string& name, const std::array<double, 6>& beta) {
  if (name == "nested_gaussian" || name == "nested_gamma") {
    return {1.0, 1.0, 1.0, 1.0};
  }
  if (name == "smooth_gaussian" || name == "smooth_gamma") {
    std::vector<double> x = {1.0, 1.0, 1.0};
    x.insert(x.end(), beta.begin(), beta.end());
    return x;
  }
  throw std::invalid_argument("nested_point: unknown model " + name);
}

}  // namespace formula_nested_test
