// Models with several smooth_of_value nodes, for the tests of the engine and the benchmark of the outer passes.
#pragma once

#include <laplace/basis/bspline.hpp>
#include <laplace/basis/legendre.hpp>
#include <laplace/engine/row_model.hpp>

#include "engine_models.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace multi_smooth_test {

namespace le = laplace::engine;
namespace lb = laplace::basis;
using engine_test::link_node;

inline constexpr int smooth_dimension = 7;

// The knots of the B-splines, on [-3.5, 3.5]: every argument of the models below stays inside at the test points.
// Never destroyed: a static object would release its View after Kokkos::finalize.
inline const lb::bspline_basis_owner& spline_owner() {
  static const auto* const owner =
      new lb::bspline_basis_owner(lb::bspline_basis_owner::uniform_clamped(-3.5, 3.5, smooth_dimension, 3));
  return *owner;
}

// Adds a smooth of `value` whose coefficients follow the coordinates of s; returns the index of its value.
inline int add_smooth(le::row_model_spec& s, int value, bool legendre = false) {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::smooth_of_value;
  nd.input[0] = value;
  s.nodes.push_back(nd);
  le::smooth_of_value_block b;
  b.coefficient_first = s.n_global;
  if (legendre) {
    b.basis = le::smooth_basis_kind::legendre;
    b.legendre = lb::make_legendre_basis(-3.5, 3.5, smooth_dimension - 1);
  } else {
    b.basis = le::smooth_basis_kind::bspline;
    b.spline = spline_owner().host();
  }
  s.smooths.push_back(b);
  s.n_global += smooth_dimension;
  return s.n_predictors + static_cast<int>(s.nodes.size()) - 1;
}

inline int add_link(le::row_model_spec& s, int value) {
  s.nodes.push_back(link_node(value));
  return s.n_predictors + static_cast<int>(s.nodes.size()) - 1;
}

struct multi_smooth_model {
  le::row_model_spec spec;
  std::vector<double> x0;  // a point whose arguments are inside the knots; the group effects, last, are not in it
};

// eta_0 = b0 x + u_g, eta_r = b_r w_r + b_r' z_r for r >= 1, x, w_r in (-2, 2); s_0, s_1, s_2 smooths:
//   one:    gaussian1, mu = s_0(eta_0), log sigma = eta_1
//   two:    gaussian1, mu = s_0(eta_0), log sigma = s_1(eta_1)
//   nested: gaussian1, mu = s_0(eta_0), log sigma = s_1(mu)
//   link:   gamma1, log mu = s_0(eta_0) (Legendre), log phi = s_1(mu)
//   three:  student_t1, mu = s_0(eta_0), log sigma = s_1(eta_1), log nu = s_2(eta_2)
// Coordinates: b0, then b_r, b_r' for r >= 1, the coefficients of the smooths, then u_g.
inline multi_smooth_model make_model(const std::string& name, int n, int G, std::uint64_t seed) {
  engine_test::rng r(seed);
  multi_smooth_model m;
  le::row_model_spec& s = m.spec;
  const bool gamma = name == "link", three = name == "three";
  const int R = three ? 3 : name == "one" || name == "two" ? 2 : 1;
  s.n_predictors = R;
  s.distrib = three ? engine_test::STUDENT : gamma ? engine_test::GAMMA : engine_test::GAUSS;
  s.n_groups = G, s.group_width = 1;
  s.y.resize(n), s.group.resize(n);
  std::vector<double> x(n), one(n, 1.0), u(G);
  std::vector<std::vector<double>> w(R, std::vector<double>(n)), z = w;
  for (auto& v : u) v = 0.3 * r.norm();
  for (int i = 0; i < n; ++i) {
    x[i] = 4.0 * r.unif() - 2.0, s.group[i] = static_cast<int>(r.next() % G);
    for (int q = 1; q < R; ++q) w[q][i] = 4.0 * r.unif() - 2.0, z[q][i] = r.unif() - 0.5;
    const double e0 = x[i] + u[s.group[i]], f = std::sin(1.2 * e0);
    const double e1 = R > 1 ? w[1][i] + 0.4 * z[1][i] : f;
    const double scale = std::exp(-0.8 + 0.3 * std::cos(e1));
    s.y[i] = gamma ? std::exp(0.5 * f) * std::exp(scale * r.norm()) : f + scale * r.norm();
  }
  s.design = {le::design_column(0, x, 0)};
  m.x0 = {1.0};
  s.n_global = 1;
  for (int q = 1; q < R; ++q) {
    s.design.push_back(le::design_column(q, w[q], s.n_global++));
    s.design.push_back(le::design_column(q, z[q], s.n_global++));
    m.x0.push_back(1.0), m.x0.push_back(0.3);
  }
  auto coefficients = [&](double level, double size, bool legendre = false) {
    for (int j = 0; j < smooth_dimension; ++j)
      m.x0.push_back(legendre ? (j == 0 ? level * std::sqrt(7.0) : size * std::cos(1.7 * j + 0.4) / (1 + j))
                              : level + size * std::sin(1.3 * j + 0.5));
  };
  const int s0 = add_smooth(s, 0, gamma);
  coefficients(0.1, 0.7, gamma);
  if (gamma) {
    const int mu = add_link(s, s0);
    const int s1 = add_smooth(s, mu);
    coefficients(-0.8, 0.3);
    s.param_value = {mu, add_link(s, s1)};
  } else if (name == "one") {
    s.param_value = {s0, add_link(s, 1)};
    m.x0[1] = 0.3;
  } else if (name == "two" || name == "nested" || three) {
    const int s1 = add_smooth(s, name == "nested" ? s0 : 1);
    coefficients(-0.6, 0.3);
    s.param_value = {s0, add_link(s, s1)};
    if (three) {
      const int s2 = add_smooth(s, 2);
      coefficients(1.6, 0.2);
      s.param_value.push_back(add_link(s, s2));
    }
  } else {
    throw std::invalid_argument("multi_smooth_test::make_model: unknown model " + name);
  }
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  return m;
}

}  // namespace multi_smooth_test
