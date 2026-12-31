// fit() with adaptive_quadrature where a group has two modes, or rows of negative information: the search must not end at a
// minimum that the integral does not have. Samples that ended there before, and starts given at such a place.
#include "quadrature_fit_common.hpp"

#include <laplace/distrib/log_gamma1.hpp>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

using namespace quadrature_fit_test;

namespace {

lm::fit_options with_points(int points, std::vector<lm::start_value> starts = {}) {
  lm::fit_options o;
  o.starts = std::move(starts), o.integral = lm::adaptive_quadrature{.points = points};
  return o;
}

}  // namespace

namespace {

// Student t rows with 1.5 degrees of freedom around an effect with standard deviation 3: 60 groups
struct heavy_rows {
  numbers y;  // the table reads it where it is
  std::vector<int> g;
  labels names;
  lm::data_table table;
  heavy_rows(int seed, int rows);
};

heavy_rows::heavy_rows(int seed, int rows) {
  et::rng r(9000 + seed);
  const double nu = 1.5;
  for (int k = 0; k < 60; ++k) {
    names.push_back("g" + std::to_string(k));
    const double b = 3.0 * r.norm();
    for (int m = 0; m < rows; ++m) {
      const double u = r.unif(), v = r.unif();
      y.push_back(1.0 + b + 0.5 * std::sqrt(nu * (std::pow(u, -2.0 / nu) - 1.0)) * std::cos(2.0 * std::numbers::pi * v));
      g.push_back(k);
    }
  }
  table.add_column("y", y), table.add_factor("g", g, names);
}

lm::model_description heavy_model(bool nu_held) {
  const auto one = lm::intercept_term().role(lm::on_criterion);
  lm::model_description d;
  d.response("y", nu_held ? lm::named_distrib("student_t1").hold("nu", 1.5) : lm::named_distrib("student_t1"));
  d.parameter("mu") = one + lm::random_term("g");
  d.parameter("sigma") = one;
  if (!nu_held) d.parameter("nu") = one;
  return d;
}

}  // namespace

TEST_CASE("fit quadrature, two modes: Student t rows") {
  const heavy_rows d(14, 5);
  const lm::fitted_model few = lm::fit(heavy_model(false), d.table, with_points(15));
  const lm::fitted_model many = lm::fit(heavy_model(false), d.table, with_points(41));
  MESSAGE("15 points ", few.criterion().value, ", 41 points ", many.criterion().value);
  CHECK(few.certificate().state == lm::certificate_state::converged);
  CHECK(std::abs(few.criterion().value - many.criterion().value) < 0.2);
  CHECK_FALSE(has_event(few, "points_at_a_lower_mode"));
}

// At the Laplace estimates of this sample the sum over the points is lower than the integral, and a search from there does not
// converge. It must not replace the end that did. The minimum of the integral on a fine grid is 383.7254.
TEST_CASE("fit quadrature, two modes: a lower value where the search does not converge") {
  const heavy_rows d(7, 3);
  const lm::fitted_model f = lm::fit(heavy_model(true), d.table, with_points(41));
  MESSAGE("criterion ", f.criterion().value, ", searches ", f.certificate().starts_tried);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  CHECK(std::abs(f.criterion().value - 383.726) < 0.01);
}

#ifdef LAPLACE_TEST_HAS_FORMULA
namespace {

// Gaussian rows with mean c + x / 2 + u, u a gamma effect of mean `mean` and dispersion `phi`: 60 groups of 5 rows
struct positive_effects {
  numbers y, x;  // the table reads them where they are
  std::vector<int> g;
  labels names;
  lm::data_table table;
  positive_effects(int seed, double c, double mean, double phi);
};

positive_effects::positive_effects(int seed, double c, double mean, double phi) {
  et::rng r(7000 + seed);
  for (int k = 0; k < 60; ++k) {
    names.push_back("g" + std::to_string(k));
    const double u = mean * std::exp(laplace::distrib::log_gamma1_distrib{0.0, phi}.quantile(r.unif()));
    for (int m = 0; m < 5; ++m) {
      x.push_back(2.0 * r.unif() - 1.0), g.push_back(k);
      const double eta = c + 0.5 * x.back() + u;
      y.push_back(eta + 0.5 * r.norm());
    }
  }
  table.add_column("y", y), table.add_column("x", x), table.add_factor("g", g, names);
}

lm::model_description positive_model(bool centred) {
  const auto one = lm::intercept_term().role(lm::on_criterion);
  const auto effect = lm::random_term("g", {.law = lm::named_distrib("gamma1").hold("mu", 1.0).transformed(lm::log_map())});
  const lm::term_sum slope = lm::linear_term("x").role(lm::on_criterion);
  lm::model_description d;
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = centred ? one + slope + lm::formula_term("exp(m) * expm1(b)", {{"m", one}, {"b", effect}})
                              : one + slope + lm::formula_term("exp(b)", {{"b", one + effect}});
  d.parameter("sigma") = one;
  return d;
}

}  // namespace

// The minima are those of the integral on a fine grid of the normal scores: 332.7139, 212.1993 and 227.8975.
TEST_CASE("fit quadrature, two modes: a positive effect by a formula") {
  const struct { int seed; double c, mean, phi, minimum; } samples[] = {
      {1, 0.0, 3.0, 0.5, 332.7139}, {7, 1.0, 0.3, 0.5, 212.1993}, {32, 1.0, 1.0, 0.1, 227.8975}};
  for (const auto& s : samples)
    for (const bool centred : {false, true}) {
      CAPTURE(s.seed);
      CAPTURE(centred);
      const positive_effects d(s.seed, s.c, s.mean, s.phi);
      const lm::fitted_model f = lm::fit(positive_model(centred), d.table, with_points(15));
      MESSAGE("seed ", s.seed, " centred ", centred, ": ", f.criterion().value, " against ", s.minimum);
      CHECK(f.certificate().state == lm::certificate_state::converged);
      CHECK(std::abs(f.criterion().value - s.minimum) < 0.03);
    }
}

// The starts are the estimates of a search that had ended 208.7 above the minimum, and was declared converged.
TEST_CASE("fit quadrature, two modes: starts at a false minimum") {
  const positive_effects d(1, 0.0, 3.0, 0.5);
  const lm::fitted_model f =
      lm::fit(positive_model(false), d.table,
              with_points(15, {{"mu", "intercept", "intercept", 2.40891}, {"mu", "linear(x)", "x", 0.486934},
                               {"mu.b", "intercept", "intercept", -4.85745}, {"sigma", "intercept", "intercept", 0.170206},
                               {"mu.b", "random(g)", "phi", 1377.77}}));
  MESSAGE("criterion ", f.criterion().value, ", starts tried ", f.certificate().starts_tried, ", ", f.certificate().reason);
  CHECK((std::abs(f.criterion().value - 332.7139) < 0.02 || has_event(f, "points_at_a_lower_mode")));
}
#endif
