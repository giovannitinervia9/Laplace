// Shared by the tests of fit() and post-fit tables with random effects joined by a Gaussian coupling.
#pragma once

#include "fit_common.hpp"

#include <cmath>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace coupled_effects_test {

using namespace fit_test;

// 40 groups of 6 rows, with heavy-tailed correlated random intercept and slope.
struct student_data {
  numbers y, x;
  std::vector<int> g;
  labels groups;
  lm::data_table table;

  student_data() {
    et::rng r(77);
    for (int k = 0; k < 40; ++k) {
      groups.push_back("g" + std::to_string(k));
      const double n1 = r.norm(), n2 = r.norm();
      double w = 0.0;
      for (int j = 0; j < 4; ++j) {
        const double z = r.norm();
        w += z * z;
      }
      w /= 4.0;
      const double t1 = n1 / std::sqrt(w), t2 = n2 / std::sqrt(w);
      const double a = 0.7 * t1, b = 0.4 * t1 + 0.4 * t2;
      for (int m = 0; m < 6; ++m) {
        const double xi = r.norm();
        x.push_back(xi);
        g.push_back(k);
        y.push_back(1.0 + a + (0.5 + b) * xi + 0.5 * r.norm());
      }
    }
    table.add_column("y", y);
    table.add_column("x", x);
    table.add_factor("g", g, groups);
  }
};

inline const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-9};

inline double hyper(const lm::fitted_model& f, const std::string& name, const std::string& column = "estimate") {
  const auto& t = f.hyper_table();
  return t.numbers(column)[row_of(t, {{"name", name}})];
}

inline lm::model_description coupled(
    lm::distrib_description law_a, lm::distrib_description law_b,
    lm::coupling_description coupling = lm::gaussian_coupling(lm::unstructured_correlation()),
    std::optional<double> held_nu = {}) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  auto u = m.effects("u", {.by = "g"});
  u.coordinate("a", std::move(law_a));
  u.coordinate("b", std::move(law_b));
  u.joined_by(std::move(coupling));
  if (held_nu) u.hyper("nu") = lm::hold_value(*held_nu);
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                      u["a"] + u["b"] * lm::column("x");
  return m;
}

}  // namespace coupled_effects_test
