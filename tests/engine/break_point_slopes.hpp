#pragma once

// One change of slope with Gaussian units, simulated, and its fit: for the tests of the fit and of its intervals.
#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/engine/break_point_fit.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/pdmat/diagonal.hpp>
#include <laplace/penalty/distrib_penalty.hpp>
#include <doctest/doctest.h>

#include <cmath>
#include <random>
#include <string>
#include <vector>

namespace break_point_slopes_test {
namespace lb = laplace::bijector;
namespace ld = laplace::distrib;
namespace le = laplace::engine;
namespace lpd = laplace::pdmat;
namespace lpen = laplace::penalty;

constexpr bool on_device = !Kokkos::SpaceAccessibility<Kokkos::HostSpace, le::row_model_view::mem>::accessible;
using host_vector = std::vector<double>;
using distribs = le::distrib_list<ld::gaussian1_distrib>;
using law = ld::mvgaussian1_distrib<lpd::diagonal_pdmat>;
using search = laplace::engine::detail_break_point_fit::search<distribs>;
constexpr auto histories = le::break_point_route::merged_histories;
constexpr auto points = le::break_point_route::weighted_points;

struct problem {
  le::row_model_spec spec;
  std::vector<le::break_point_term> terms;
  std::vector<le::penalty_term> laws;
  int n_hyperparameters = 4;
  host_vector start;
};

// G subjects of 18 Gaussian units: a level and a slope of the subject and one change of slope of mean `size` at a
// position 5 + w + 0.7 e. The model reads w + w_shift. Outer vector: log sd of the level, the slope, the change and
// the position (absent when `held`, the last sd being then 0.7); level, slope, coefficient of w, change, position,
// log sd of the units.
inline problem slopes(int seed, int G, double size, double w_shift = 0.0, bool held = false) {
  problem p;
  le::row_model_spec& s = p.spec;
  std::mt19937_64 gen(static_cast<std::uint64_t>(seed));
  const auto uniform = [&]() { return (static_cast<double>(gen() >> 11) + 0.5) * 0x1.0p-53; };
  const auto normal = [&]() { return laplace::math::Phi_inv(uniform()); };
  host_vector z, w, one;
  for (int g = 0; g < G; ++g) {
    const double x = uniform() - 0.5, b0 = 1.0 + 0.4 * normal(), b1 = 0.05 + 0.05 * normal(), d = size + 0.3 * normal(),
                 psi = 5.0 + x + 0.7 * normal();
    w.push_back(x + w_shift);
    for (int j = 0; j < 18; ++j) {
      z.push_back(10.0 * (j + uniform()) / 18.0);
      s.y.push_back(b0 + b1 * z.back() + (z.back() > psi ? d * (z.back() - psi) : 0.0) + 0.5 * normal());
      s.group.push_back(g);
      one.push_back(1.0);
    }
  }
  s.n_predictors = 2;
  s.n_global = 6;
  s.n_groups = G;
  s.group_width = 4;
  s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_group_effect(s, 0, one, 0),
              le::design_group_effect(s, 0, z, 1), le::design_column(1, one, 5)};
  le::pointwise_node node;
  node.kind = le::pointwise_node_kind::link;
  node.input[0] = 1;
  node.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
  s.nodes = {node};
  s.param_value = {0, 2};
  le::break_point_term t;
  t.z = z;
  t.group_effect = {2, 3};
  t.constants = {{0, 3, {}}, {1, 4, {}}, {1, 2, w}};
  p.terms = {t};
  std::vector<std::vector<int>> columns;
  for (int g = 0; g < G; ++g) columns.push_back({6 + 4 * g, 7 + 4 * g, 8 + 4 * g, 9 + 4 * g});
  auto term = le::make_penalty_term(lpen::distrib_penalty<law>{law(lpd::diagonal_pdmat(4))}, columns, {0, 1, 2, held ? -1 : 3});
  if (held) term.theta_value[3] = 0.7;
  p.laws = {term};
  p.n_hyperparameters = held ? 3 : 4;
  p.start = {std::log(0.5), std::log(0.1), std::log(0.5)};
  if (!held) p.start.push_back(std::log(0.5));
  for (const double v : {1.0, 0.0, 0.0, 0.0, 5.0, 0.0}) p.start.push_back(v);
  return p;
}

inline le::break_point_fit_options by_likelihood() {
  le::break_point_fit_options o;
  o.criterion = le::break_point_criterion::maximum_likelihood;
  return o;
}

struct fitted {
  le::row_model model;
  le::break_point_subjects<distribs> c;
  le::break_point_fit_result r;
  fitted(const problem& p, le::break_point_route route, const le::break_point_fit_options& o = by_likelihood())
      : model(le::build_row_model(p.spec, 2, 4)),
        c(model, p.terms, p.laws, std::vector<le::penalty_hyperparameter>(static_cast<std::size_t>(p.n_hyperparameters)), options(route)),
        r(le::fit_break_points(c, {p.start}, o)) {}
  static le::break_point_subjects_options options(le::break_point_route route) {
    le::break_point_subjects_options o;
    o.route = route;
    return o;
  }
};

inline bool says(const std::string& text, const std::string& what) { return text.find(what) != std::string::npos; }
// The largest error of the second derivatives of a restricted likelihood against differences of its gradient, of the
// fourth order in the step, relative to the roots of the two entries of the diagonal; NaN where there are none.
template <class Restricted>
double curvature_error(Restricted& rl, const host_vector& theta) {
  const std::size_t n = theta.size();
  host_vector G, g, up, down, up2, down2;
  if (!std::isfinite(rl.value_gradient(theta, g)) || !rl.curvature(G)) return std::numeric_limits<double>::quiet_NaN();
  double worst = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const auto at = [&](double by, host_vector& out) {
      host_vector x = theta;
      x[i] += by;
      (void)rl.value_gradient(x, out);
    };
    constexpr double step = 1.6e-2;  // a shorter one shows where the inner search stopped
    at(step, up), at(-step, down), at(2.0 * step, up2), at(-2.0 * step, down2);
    for (std::size_t j = 0; j < n; ++j) {
      const double d = (8.0 * (up[j] - down[j]) - (up2[j] - down2[j])) / (12.0 * step);
      const double error = std::abs(G[i * n + j] - d) / std::sqrt(std::abs(G[i * n + i] * G[j * n + j]));
      if (!(error <= worst)) worst = error;
    }
  }
  return worst;
}

}  // namespace break_point_slopes_test
