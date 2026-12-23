// Shared reader, Poisson GLMM model builder, and criterion check for the normal-score
// random-effects engine tests.
// Host code: the Poisson row kernels are declared extern in engine_instances.hpp.
#pragma once

#include <doctest/doctest.h>

#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/penalty/normal_score_penalty.hpp>

#include "engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace normal_score_criterion_test {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
namespace lb = laplace::bijector;
namespace lpen = laplace::penalty;
namespace lpd = laplace::pdmat;

using poisson_list = le::distrib_list<ld::poisson_distrib>;

inline lb::scalar_bijector log_link() { return lb::scalar_bijector{lb::scalar_bijector_map::log}; }
inline lb::scalar_bijector identity_link() { return lb::scalar_bijector{lb::scalar_bijector_map::identity}; }

inline lo::optimizer_vector vec(const std::vector<double>& v) {
  lo::optimizer_vector x("v", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

inline lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  return nt;
}

inline std::map<std::string, std::vector<double>> read_reference_csv() {
  const std::string path = std::string(LAPLACE_REFERENCE_DIR) + "/engine_normal_score.csv";
  std::ifstream in(path);
  REQUIRE_MESSAGE(in.good(), ("could not open " + path));
  std::map<std::string, std::vector<double>> table;
  std::string line;
  REQUIRE(static_cast<bool>(std::getline(in, line)));  // header
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::stringstream ss(line);
    std::string c, ds, field, item;
    REQUIRE(static_cast<bool>(std::getline(ss, c, ',')));
    REQUIRE(static_cast<bool>(std::getline(ss, ds, ',')));
    REQUIRE(static_cast<bool>(std::getline(ss, field, ',')));
    std::vector<double> vals;
    while (std::getline(ss, item, ',')) vals.push_back(std::strtod(item.c_str(), nullptr));
    table[c + "," + ds + "," + field] = std::move(vals);
  }
  return table;
}

// Poisson GLMM: eta_i = b0 + e1_g + e2_g * x_i, 4 groups of 6 rows, x = (-1, -0.6, -0.2, 0.2, 0.6, 1).
inline le::row_model_spec poisson_model_spec(const std::vector<double>& y) {
  constexpr int G = 4;
  constexpr int R = 6;
  constexpr int n = G * R;
  REQUIRE(static_cast<int>(y.size()) == n);
  const double xs[R] = {-1.0, -0.6, -0.2, 0.2, 0.6, 1.0};

  le::row_model_spec m;
  m.n_predictors = 1;
  m.distrib = 0;
  m.n_global = 1;
  m.n_groups = G;
  m.group_width = 2;
  m.group.resize(n);
  m.y = y;

  std::vector<double> one(n, 1.0), x(n);
  for (int g = 0; g < G; ++g) {
    for (int r = 0; r < R; ++r) {
      const int i = g * R + r;
      m.group[i] = g;
      x[i] = xs[r];
    }
  }
  m.design = {le::design_column(0, one, 0), le::design_group_effect(m, 0, one, 0), le::design_group_effect(m, 0, x, 1)};
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::link;
  nd.input[0] = 0;
  nd.link = log_link();
  m.nodes = {nd};
  m.param_value = {1};
  return m;
}

inline std::vector<std::vector<int>> group_replicates(const le::row_model_spec& s) {
  std::vector<std::vector<int>> reps;
  reps.reserve(static_cast<std::size_t>(s.n_groups));
  for (int g = 0; g < s.n_groups; ++g) {
    const int base = s.n_global + g * s.group_width;
    reps.push_back({base, base + 1});
  }
  return reps;
}

template <class Pen>
void criterion_case(const char* name, const char* dataset, const Pen& pen, std::vector<int> theta_source,
                    std::vector<double> theta_value, std::vector<le::penalty_hyperparameter> hyperparameters,
                    const double (&bound)[3]) {
  const auto table = read_reference_csv();
  const std::string prefix = std::string(name) + "," + std::string(dataset) + ",";
  const auto& u = table.at(prefix + "u");
  const auto& y = table.at(prefix + "y");
  const double V_ref = table.at(prefix + "V").at(0);
  const auto& g_ref = table.at(prefix + "g");
  const auto& H_ref = table.at(prefix + "H");
  const double Vexact = table.at(prefix + "Vexact").at(0);

  const auto spec = poisson_model_spec(y);
  const auto model = le::build_row_model(spec, 1, 7);
  const std::vector<le::penalty_term> pens = {
      le::make_penalty_term(pen, group_replicates(spec), std::move(theta_source), std::move(theta_value))};

  const le::latent_inverse_route routes[2] = {le::latent_inverse_route::dense, le::latent_inverse_route::selected};
  for (const auto route : routes) {
    le::laplace_marginal_criterion<poisson_list> crit(model, pens, hyperparameters, {0}, {}, tight());
    crit.set_latent_inverse_route(route);
    const int A = crit.n_outer();
    REQUIRE(A == static_cast<int>(u.size()));
    lo::optimizer_vector g("g", A);
    lo::dense_curvature_matrix H("H", A, A);
    const double V = crit.value_gradient_curvature(vec(u), g, H);
    REQUIRE(std::isfinite(V));

    const double err_V = std::abs(V - V_ref) / std::abs(V_ref);
    double g_err = 0.0, g_scale = 0.0;
    for (int a = 0; a < A; ++a) {
      g_err = std::max(g_err, std::abs(g(a) - g_ref[a]));
      g_scale = std::max(g_scale, std::abs(g_ref[a]));
    }
    const double err_g = g_err / g_scale;

    double H_err = 0.0, H_scale = 0.0;
    int q = 0;
    for (int a = 0; a < A; ++a) {
      for (int b = a; b < A; ++b, ++q) {
        H_err = std::max(H_err, std::abs(H(a, b) - H_ref[q]));
        H_err = std::max(H_err, std::abs(H(b, a) - H_ref[q]));
        H_scale = std::max(H_scale, std::abs(H_ref[q]));
      }
    }
    const double err_H = H_err / H_scale;

    const std::string rname = route == le::latent_inverse_route::dense ? "dense" : "selected";
    MESSAGE(std::string(name), " ", std::string(dataset), " (", rname, "): rel_V=", err_V, ", rel_g=", err_g,
            ", rel_H=", err_H, ", V-Vexact=", (V - Vexact));
    CHECK(err_V <= bound[0]);
    CHECK(err_g <= bound[1]);
    CHECK(err_H <= bound[2]);
  }
}

}  // namespace normal_score_criterion_test
