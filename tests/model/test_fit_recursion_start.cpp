// fit() on a score-driven recursion of Poisson counts whose free start has explanatory variables, a factor or a random effect.
#include "fit_common.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;

namespace {

// a count with this mean, by inversion of its distribution function
double poisson_draw(et::rng& r, double mean) {
  const double u = r.unif();
  double count = 0.0, p = std::exp(-mean), below = p;
  while (below < u && p > 0.0) count += 1.0, p *= mean / count, below += p;
  return count;
}

struct start_data {
  static constexpr std::size_t n_series = 60, n_steps = 12;
  numbers y, day, v;
  std::vector<int> arm, g;
  lm::data_table table;

  start_data() {
    et::rng r(91);
    const double arm_effect[3] = {0.0, 0.5, -0.4};
    for (std::size_t k = 0; k < n_series; ++k) {
      const double vk = r.norm();
      const int a = static_cast<int>(k % 3);
      double f = 0.8 + 0.5 * vk + arm_effect[a];
      for (std::size_t t = 0; t < n_steps; ++t) {
        const double yt = poisson_draw(r, std::exp(f));
        const double score = yt - std::exp(f);
        y.push_back(yt);
        day.push_back(static_cast<double>(t + 1));
        v.push_back(vk);
        arm.push_back(a);
        g.push_back(static_cast<int>(k));
        f = 0.2 + 0.1 * score + 0.8 * f;
      }
    }
    labels g_labels;
    g_labels.reserve(n_series);
    for (std::size_t k = 0; k < n_series; ++k) g_labels.push_back("s" + std::to_string(k));
    table.add_column("y", y);
    table.add_column("day", day);
    table.add_column("v", v);
    table.add_factor("arm", arm, labels{"a", "b", "c"});
    table.add_factor("g", g, g_labels);
  }
  start_data(const start_data&) = delete;
  start_data& operator=(const start_data&) = delete;
};

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-9};

lm::model_description model_with(lm::term_sum start_equation) {
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu") =
      lm::intercept_term().role(lm::on_criterion) +
      lm::score_driven_term({.order = "day", .series = "g", .start = lm::free_start(std::move(start_equation))})
          .coefficient("kappa[1]", lm::intercept_term().role(lm::on_criterion))
          .coefficient("xi[1]", lm::intercept_term().role(lm::on_criterion));
  return m;
}

// Log-likelihood of the Poisson score-driven recursion with E = 1 + v + linear_term("arm"), the state being the logarithm of the mean.
// Parameters: omega, kappa, atanh(xi), and the start's constant, slope and effects of the arms b and c.
double log_likelihood(const start_data& d, const std::array<double, 7>& p) {
  const double omega = p[0], kappa = p[1], xi = std::tanh(p[2]);
  double total = 0.0;
  for (std::size_t k = 0; k < start_data::n_series; ++k) {
    const std::size_t first = k * start_data::n_steps;
    const int a = d.arm[first];
    double f = p[3] + p[4] * d.v[first] + (a == 1 ? p[5] : a == 2 ? p[6] : 0.0);
    for (std::size_t t = 0; t < start_data::n_steps; ++t) {
      const double y = d.y[first + t], mean = std::exp(f);
      total += y * f - mean - std::lgamma(y + 1.0);
      f = omega + kappa * (y - mean) + xi * f;
    }
  }
  return total;
}

}  // namespace

TEST_CASE("fit: a start with explanatory variables is the maximum of the likelihood written here") {
  const start_data d;
  const lm::fitted_model f = lm::fit(
      model_with(lm::intercept_term().role(lm::on_criterion) + lm::linear_term("v").role(lm::on_criterion) +
                 lm::linear_term("arm").role(lm::on_criterion)),
      d.table, tight);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  REQUIRE(f.coefficient_table().row_count() == 7);

  const std::array<double, 7> theta{
      coefficient(f, "mu", "intercept"),
      coefficient(f, "mu.kappa[1]", "intercept"),
      coefficient(f, "mu.xi[1]", "intercept"),
      coefficient(f, "mu.start", "intercept"),
      coefficient(f, "mu.start", "v"),
      coefficient(f, "mu.start", "arm[b]"),
      coefficient(f, "mu.start", "arm[c]"),
  };
  const double ll = log_likelihood(d, theta);
  check_close("criterion against minus log-likelihood", f.criterion().value, -ll, 1e-11);

  constexpr double h = 1e-5;
  for (std::size_t j = 0; j < theta.size(); ++j) {
    std::array<double, 7> plus = theta, minus = theta;
    plus[j] += h;
    minus[j] -= h;
    const double deriv = (log_likelihood(d, plus) - log_likelihood(d, minus)) / (2.0 * h);
    CAPTURE(j);
    CAPTURE(deriv);
    CHECK(std::fabs(deriv) < 1e-4);
    if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) std::printf("%-60s %.3g\n", "derivative of the log-likelihood", std::fabs(deriv));
  }

  const lm::result_table& rows = f.row_table();
  REQUIRE(rows.row_count() == d.y.size());
  for (std::size_t k = 0; k < start_data::n_series; ++k) {
    const std::size_t i = k * start_data::n_steps;
    const int a = d.arm[i];
    const double expected = std::exp(theta[3] + theta[4] * d.v[i] + (a == 1 ? theta[5] : a == 2 ? theta[6] : 0.0));
    CAPTURE(k);
    check_close("mean of the first row", rows.numbers("mu")[i], expected, 1e-12);
  }
}

TEST_CASE("fit: the starts of the levels of a factor, free or against a reference") {
  const start_data d;
  const lm::fitted_model full =
      lm::fit(model_with(lm::linear_term("arm", {.coding = lm::factor_coding::full}).role(lm::on_criterion)), d.table, tight);
  const lm::fitted_model ref =
      lm::fit(model_with(lm::intercept_term().role(lm::on_criterion) + lm::linear_term("arm").role(lm::on_criterion)),
              d.table, tight);
  CAPTURE(full.certificate().reason);
  CAPTURE(ref.certificate().reason);
  REQUIRE(full.certificate().state == lm::certificate_state::converged);
  REQUIRE(ref.certificate().state == lm::certificate_state::converged);

  check_close("criterion", full.criterion().value, ref.criterion().value, 1e-9);
  const double start_b = coefficient(full, "mu.start", "arm[b]");
  const double ref_b = coefficient(ref, "mu.start", "intercept") + coefficient(ref, "mu.start", "arm[b]");
  check_close("start of arm b", start_b, ref_b, 1e-6);
}

TEST_CASE("fit: a random effect beside an explanatory variable in the start") {
  const start_data d;
  const lm::fitted_model with_re =
      lm::fit(model_with(lm::intercept_term().role(lm::on_criterion) + lm::linear_term("v").role(lm::on_criterion) +
                         lm::random_term("g")),
              d.table, tight);
  CAPTURE(with_re.certificate().reason);
  CHECK(with_re.certificate().state == lm::certificate_state::converged);

  const lm::fitted_model held_re = lm::fit(
      model_with(lm::intercept_term().role(lm::on_criterion) + lm::linear_term("v").role(lm::on_criterion) +
                 lm::random_term("g", {.hyper = {{"sd[1]", lm::hold_value(1e-6)}}})),
      d.table, tight);
  const lm::fitted_model without_re =
      lm::fit(model_with(lm::intercept_term().role(lm::on_criterion) + lm::linear_term("v").role(lm::on_criterion)), d.table,
              tight);
  CAPTURE(held_re.certificate().reason);
  CAPTURE(without_re.certificate().reason);
  REQUIRE(held_re.certificate().state == lm::certificate_state::converged);
  REQUIRE(without_re.certificate().state == lm::certificate_state::converged);

  check_close("criterion with standard deviation held at 1e-6", held_re.criterion().value, without_re.criterion().value, 1e-6);
}
