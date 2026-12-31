// fit() with adaptive_quadrature and a positive effect whose mean is estimated beside a constant, against the integral on a
// fine grid of the logarithm of the effect.
#include "positive_effects_common.hpp"

#include <algorithm>
#include <array>

using namespace positive_effects_test;

namespace {

using three = std::array<double, 3>;  // the constant, the logarithm of the mean, that of phi

constexpr double sigma = 0.5;

// minus the logarithm of the likelihood of y = c + u + e, u gamma, e normal with standard deviation `sigma`: 1601 points a level
double exact_criterion(const numbers& y, int per_group, const three& p) {
  const double mean = std::exp(p[1]), phi = std::exp(p[2]), a = 1.0 / phi, width = std::max(std::sqrt(phi), phi);
  const double low = p[1] - 14.0 * width, step = (14.0 * width + 8.0 * std::sqrt(phi)) / 1600.0;
  double total = 0.0;
  for (std::size_t first = 0; first < y.size(); first += static_cast<std::size_t>(per_group)) {
    numbers at(1601);
    for (std::size_t k = 0; k < at.size(); ++k) {
      const double t = low + step * static_cast<double>(k), u = std::exp(t);
      at[k] = a * (t - std::log(mean * phi)) - u / (mean * phi) - std::lgamma(a) + std::log(step);
      for (int m = 0; m < per_group; ++m) {
        const double z = (y[first + static_cast<std::size_t>(m)] - p[0] - u) / sigma;
        at[k] -= 0.5 * z * z + std::log(sigma * std::sqrt(2.0 * 3.14159265358979323846));
      }
    }
    const double top = *std::ranges::max_element(at);
    double sum = 0.0;
    for (const double v : at) sum += std::exp(v - top);
    total -= top + std::log(sum);
  }
  return total;
}

// the step of Newton from p: how far the minimum of the integral is
three newton_step(const numbers& y, int per_group, const three& p) {
  constexpr double h = 1e-3;
  const auto value = [&](int a, double da, int b, double db) {
    three q = p;
    q[static_cast<std::size_t>(a)] += da, q[static_cast<std::size_t>(b)] += db;
    return exact_criterion(y, per_group, q);
  };
  std::array<std::array<double, 4>, 3> m{};
  for (int a = 0; a < 3; ++a) {
    m[a][3] = -(value(a, h, a, 0.0) - value(a, -h, a, 0.0)) / (2.0 * h);
    for (int b = 0; b < 3; ++b) m[a][b] = (value(a, h, b, h) - value(a, h, b, -h) - value(a, -h, b, h) + value(a, -h, b, -h)) / (4.0 * h * h);
  }
  for (int k = 0; k < 3; ++k)
    for (int a = 0; a < 3; ++a) {
      if (a == k) continue;
      const double factor = m[a][k] / m[k][k];
      for (int b = k; b < 4; ++b) m[a][b] -= factor * m[k][b];
    }
  return {m[0][3] / m[0][0], m[1][3] / m[1][1], m[2][3] / m[2][2]};
}

// the rows of positive_data without their slope, 60 levels of 5 rows
struct level_rows {
  positive_data source;
  numbers y;
  lm::data_table table;

  explicit level_rows(int seed) : source(seed, false, false, 60, 5), y(source.y) {
    for (std::size_t i = 0; i < y.size(); ++i) y[i] -= 0.5 * source.x[i];
    table.add_column("y", y);
    table.add_factor("g", source.g, source.groups);
  }
};

lm::fitted_model fit_by_points(const level_rows& d) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1").hold("sigma", sigma));
  m.parameter("mu") = constant(true) + lm::random_term("g", {.law = lm::named_distrib("gamma1")});
  lm::fit_options options;
  options.integral = lm::adaptive_quadrature{.points = 15};
  return lm::fit(m, d.table, options);
}

// 60 levels of 10 rows, y = 1 + b + e with Gaussian effects b of standard deviation 0.3: a positive law is far from the data
struct gaussian_rows {
  numbers y, x;
  std::vector<int> g;
  labels names;
  lm::data_table table;

  explicit gaussian_rows(int seed) {
    et::rng r(9200 + seed);
    for (int k = 0; k < 60; ++k) {
      names.push_back("g" + std::to_string(k));
      const double b = 0.3 * r.norm();
      for (int m = 0; m < 10; ++m) x.push_back(r.unif()), g.push_back(k), y.push_back(1.0 + b + r.norm());
    }
    table.add_column("x", x);
    table.add_column("y", y);
    table.add_factor("g", g, names);
  }
};

}  // namespace

TEST_CASE("fit quadrature: a positive effect with its mean estimated, against the integral") {
  for (const int seed : {1, 3, 4}) {
    CAPTURE(seed);
    const level_rows d(seed);
    const lm::fitted_model f = fit_by_points(d);
    CHECK(f.certificate().state == lm::certificate_state::converged);
    const numbers hyper = f.hyper_table().numbers("estimate");
    const three at{f.coefficient_table().numbers("estimate")[0], std::log(hyper[0]), std::log(hyper[1])};
    const three step = newton_step(d.y, 5, at);
    const double error = f.criterion().value - exact_criterion(d.y, 5, at);
    MESSAGE("mean ", hyper[0], ", phi ", hyper[1], ", criterion minus the integral ", error, ", to the minimum ", step[0], " ", step[1],
            " ", step[2]);
    // measured: 0.0144, 0.0028 and 0.0105, all of the second sample, whose phi is 0.93; with 41 points below 3e-5
    CHECK(std::abs(error) < 0.02);
    CHECK(std::abs(step[0]) < 0.006);
    CHECK(std::abs(step[1]) < 0.006);
    CHECK(std::abs(step[2]) < 0.02);
  }
}

// The likelihood of this sample grows until the law of the effects is Gaussian, where the points have no value.
TEST_CASE("fit quadrature: a positive effect whose mean has no finite estimate") {
  const level_rows d(6);
  const lm::fitted_model f = fit_by_points(d);
  CHECK(f.certificate().state == lm::certificate_state::boundary);
  CHECK(std::ranges::any_of(f.certificate().events, [](const auto& e) { return e.name == "mean_without_estimate"; }));
}

// The mean and the constant are nearly one number here. The search of the first sample stopped after 200 steps along that line; that
// of the second began, and ended, where the Laplace approximation has no finite mean, 1.35 above the minimum.
TEST_CASE("fit quadrature: a positive law and Gaussian effects") {
  const struct { const char* law; int seed; } samples[] = {{"gamma1", 10}, {"weibull", 8}};
  for (const auto& sample : samples) {
    CAPTURE(std::string(sample.law));
    const gaussian_rows d(sample.seed);
    lm::fit_options few, many;
    few.integral = lm::adaptive_quadrature{.points = 15}, many.integral = lm::adaptive_quadrature{.points = 41};
    const lm::fitted_model f = lm::fit(bare(sample.law, false, true), d.table, few), g = lm::fit(bare(sample.law, false, true), d.table, many);
    MESSAGE("steps ", f.certificate().criterion_search->iterations, ", mean ", f.hyper_table().numbers("estimate")[0], ", criterion ",
            f.criterion().value, ", with 41 points ", g.criterion().value - f.criterion().value);
    CHECK(f.certificate().state == lm::certificate_state::converged);
    CHECK(f.certificate().criterion_search->iterations <= 20);
    CHECK(f.hyper_table().numbers("estimate")[0] < 5.0);
    CHECK(std::abs(g.criterion().value - f.criterion().value) < 1e-5);
  }
}
