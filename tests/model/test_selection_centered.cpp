// Shift invariance of a two-equation lasso selection path by the marginal criterion, with both penalized terms centered.
#include "selection_common.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <random>

using namespace selection_test;

namespace {

constexpr int n_rows = 500;
constexpr int p_columns = 10;

constexpr double log_likelihood_bound = 1e-12;

double uniform(std::mt19937& e) { return (static_cast<double>(e()) + 0.5) / 4294967296.0; }

double normal(std::mt19937& e) {
  const double u1 = uniform(e), u2 = uniform(e);
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * std::acos(-1.0) * u2);
}

struct base_data {
  numbers y, x;

  base_data() : y(static_cast<std::size_t>(n_rows)), x(static_cast<std::size_t>(n_rows * p_columns)) {
    std::mt19937 e(20270101u);
    const double root_half = std::sqrt(0.5);
    const auto nrows = static_cast<std::size_t>(n_rows);
    const auto p = static_cast<std::size_t>(p_columns);
    for (std::size_t i = 0; i < nrows; ++i) {
      const double z0 = normal(e);
      for (std::size_t j = 0; j < p; ++j) x[i * p + j] = root_half * z0 + root_half * normal(e);
      const double mean = 1.0 + x[i * p + 0] - 0.5 * x[i * p + 1];
      const double log_sigma = 0.3 * x[i * p + 0] + 0.2 * x[i * p + 2];
      y[i] = mean + std::exp(log_sigma) * normal(e);
    }
  }
};

struct shifted_selection_data {
  numbers y, x, sd;
  lm::data_table table;

  shifted_selection_data(const shifted_selection_data&) = delete;
  shifted_selection_data& operator=(const shifted_selection_data&) = delete;

  shifted_selection_data(const base_data& base, double shift)
      : y(base.y), x(base.x.size()), sd(static_cast<std::size_t>(p_columns)) {
    const auto nrows = static_cast<std::size_t>(n_rows);
    const auto p = static_cast<std::size_t>(p_columns);
    for (std::size_t j = 0; j < p; ++j) {
      double mean = 0.0;
      for (std::size_t i = 0; i < nrows; ++i) {
        const double v = base.x[i * p + j] + shift;
        x[i * p + j] = v;
        mean += v;
      }
      mean /= static_cast<double>(nrows);
      double sum_sq = 0.0;
      for (std::size_t i = 0; i < nrows; ++i) {
        const double d = x[i * p + j] - mean;
        sum_sq += d * d;
      }
      sd[j] = std::sqrt(sum_sq / static_cast<double>(nrows - 1));
    }
    table.add_column("y", y);
    table.add_matrix("X", x, n_rows, p_columns, lm::matrix_order::row_major);
  }
};

lm::model_description two_equation_lasso(const numbers& sd) {
  const lm::hyper_setting rates = lm::candidate_values(lm::grid_from_data(5, 1e-3));
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") =
      lm::intercept_term() + lm::penalized_term("X", lm::lasso_law({.lambda = rates}), {.weights = sd, .centered = true});
  m.parameter("sigma") =
      lm::intercept_term() + lm::penalized_term("X", lm::lasso_law({.lambda = rates}), {.weights = sd, .centered = true});
  return m;
}

}  // namespace

TEST_CASE("selection centered: lasso in mu and in sigma by the marginal criterion") {
  const base_data base;
  const shifted_selection_data d0(base, 0.0);
  const shifted_selection_data d100(base, 100.0);

  lm::fit_options o;
  o.selection = lm::information_criterion("conditional_bic");

  const auto start_0 = std::chrono::steady_clock::now();
  const lm::fitted_model f0 = lm::fit(two_equation_lasso(d0.sd), d0.table, o);
  const double seconds_0 = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_0).count();

  const auto start_100 = std::chrono::steady_clock::now();
  const lm::fitted_model f100 = lm::fit(two_equation_lasso(d100.sd), d100.table, o);
  const double seconds_100 = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_100).count();

  const lm::result_table& t0 = f0.selection_table();
  const lm::result_table& t100 = f100.selection_table();
  REQUIRE(t0.row_count() > 0);
  REQUIRE(t100.row_count() == t0.row_count());

  const labels& s0 = t0.text("state");
  const labels& s100 = t100.text("state");
  const numbers& ll0 = t0.numbers("log_likelihood");
  const numbers& ll100 = t100.numbers("log_likelihood");

  int not_converged_0 = 0;
  int not_converged_100 = 0;
  for (std::size_t i = 0; i < t0.row_count(); ++i) {
    CAPTURE(i);
    if (s0[i] != "converged") ++not_converged_0;
    if (s100[i] != "converged") ++not_converged_100;
    CHECK(s100[i] == s0[i]);
    if (s0[i] == "converged" && s100[i] == "converged") {
      check_close("log-likelihood", ll100[i], ll0[i], log_likelihood_bound);
    }
  }
  CHECK(chosen_row(f100) == chosen_row(f0));
  MESSAGE("not converged: shift 0 = " << not_converged_0 << ", shift 100 = " << not_converged_100
                                      << "; seconds: shift 0 = " << seconds_0 << ", shift 100 = " << seconds_100);
}
