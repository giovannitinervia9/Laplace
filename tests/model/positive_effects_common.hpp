// Shared by the tests of random effects with a positive law.
#pragma once

#include "coupled_effects_common.hpp"
#include "refusal_common.hpp"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace positive_effects_test {

using namespace coupled_effects_test;

struct positive_data {
  numbers y, x, z, t;
  std::vector<int> g;
  labels groups;
  lm::data_table table;

  positive_data(int seed, bool slope, bool counts, int n_groups = 40, int per_group = 10) {
    et::rng r(7000 + seed);
    int row = 0;
    for (int k = 0; k < n_groups; ++k) {
      groups.push_back("g" + std::to_string(k));
      const double u1 = r.unif(), u2 = r.unif();
      const double u = -0.5 * (std::log(u1) + std::log(u2));
      for (int m = 0; m < per_group; ++m) {
        const double xi = 2.0 * r.unif() - 1.0;
        const double zi = r.unif();
        x.push_back(xi);
        z.push_back(zi);
        t.push_back(static_cast<double>(++row));
        g.push_back(k);
        const double eta = (counts ? 0.3 : 1.0) + 0.5 * xi + (slope ? xi : 1.0) * u;
        if (!counts) {
          y.push_back(eta + 0.5 * r.norm());
          continue;
        }
        double count = 0.0;
        const double mean = std::exp(eta);
        for (double s = -std::log(r.unif()); s < mean; s -= std::log(r.unif())) ++count;
        y.push_back(count);
      }
    }
    table.add_column("y", y);
    table.add_column("x", x);
    table.add_column("z", z);
    table.add_column("t", t);
    table.add_factor("g", g, groups);
  }

  positive_data(const positive_data&) = delete;
  positive_data& operator=(const positive_data&) = delete;
};

inline lm::plain_term constant(bool on_criterion) {
  lm::plain_term term = lm::intercept_term();
  if (on_criterion) term.role(lm::on_criterion);
  return term;
}

inline lm::plain_term slope_of_x(bool on_criterion) {
  lm::plain_term term = lm::linear_term("x");
  if (on_criterion) term.role(lm::on_criterion);
  return term;
}

inline lm::plain_term effect(const lm::distrib_description& law, bool slope) {
  return slope ? lm::random_term("g", "x", {.law = law}) : lm::random_term("g", {.law = law});
}

inline lm::model_description with_response(bool counts) {
  lm::model_description m;
  m.response("y", lm::named_distrib(counts ? "poisson" : "gaussian1"));
  if (!counts) m.parameter("sigma") = constant(true);
  return m;
}

inline lm::model_description bare(const std::string& law, bool slope, bool ml, bool counts = false) {
  lm::model_description m = with_response(counts);
  m.parameter("mu") = constant(ml) + slope_of_x(ml) + effect(lm::named_distrib(law), slope);
  return m;
}

inline lm::model_description by_formula(const std::string& law, bool slope, bool ml, bool counts = false) {
  lm::model_description m = with_response(counts);
  auto log_gamma = lm::named_distrib("gamma1").transformed(lm::log_map()).hold("mu", 1.0);
  const lm::plain_term inner =
      law == "lognormal1"
          ? lm::random_term("g")
          : lm::random_term("g", {.law = law == "gamma1" ? log_gamma : log_gamma.hold("phi", 1.0)});
  m.parameter("mu") =
      constant(ml) + slope_of_x(ml) + lm::formula_term(slope ? "x * exp(b)" : "exp(b)", {{"b", constant(true) + inner}});
  return m;
}

inline double constant_of_formula(const lm::fitted_model& f) {
  const auto& t = f.coefficient_table();
  const auto& eq = t.text("equation");
  for (std::size_t i = 0; i < t.row_count(); ++i)
    if (eq[i] != "mu" && eq[i] != "sigma") return t.numbers("estimate")[i];
  FAIL("no constant of formula");
  return 0.0;
}

}  // namespace positive_effects_test
