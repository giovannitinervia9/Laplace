// Shared by the tests of penalized_term_options::centered: shifted data with dense columns, tolerances, coefficient accessors
// and the invariance checks.
#pragma once

#include "fit_common.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace centered_test {

using namespace fit_test;

inline constexpr int p_columns = 4;

enum class column_way { as_given, by_hand };
inline constexpr column_way as_given = column_way::as_given;
inline constexpr column_way by_hand = column_way::by_hand;

inline double draw_poisson_cdf(et::rng& r, double lambda) {
  const double u = r.unif();
  double p = std::exp(-lambda);
  double cdf = p;
  int count = 0;
  while (u > cdf && count < 10000) {
    ++count;
    p *= lambda / static_cast<double>(count);
    cdf += p;
  }
  return static_cast<double>(count);
}

// Owns all vectors read by its data_table; not copyable so the table pointers stay valid.
struct shifted_data {
  int n = 0;
  numbers y, k, x, w, z, sd, mean;
  std::vector<int> f;
  lm::data_table table;

  shifted_data(const shifted_data&) = delete;
  shifted_data& operator=(const shifted_data&) = delete;

  explicit shifted_data(int rows, double shift = 0.0, column_way way = as_given)
      : n(rows),
        y(static_cast<std::size_t>(rows)),
        k(static_cast<std::size_t>(rows)),
        x(static_cast<std::size_t>(rows) * static_cast<std::size_t>(p_columns)),
        w(static_cast<std::size_t>(rows)),
        z(static_cast<std::size_t>(rows)),
        sd(static_cast<std::size_t>(p_columns), 0.0),
        mean(static_cast<std::size_t>(p_columns), 0.0),
        f(static_cast<std::size_t>(rows)) {
    et::rng r(104);
    const auto nrows = static_cast<std::size_t>(rows);
    const auto p = static_cast<std::size_t>(p_columns);
    for (std::size_t i = 0; i < nrows; ++i) {
      double raw[p_columns];
      for (int j = 0; j < p_columns; ++j) {
        raw[j] = r.norm();
        x[i * p + static_cast<std::size_t>(j)] = raw[j] + shift;
      }
      f[i] = static_cast<int>(i % 2);
      w[i] = 0.5 + r.unif();
      z[i] = r.unif();
      y[i] = 1.0 + 0.5 * raw[0] + 0.3 * raw[1] + std::exp(-0.2 + 0.4 * raw[0] + 0.2 * raw[2]) * r.norm();
      k[i] = draw_poisson_cdf(r, std::exp(0.3 + 0.3 * raw[0] - 0.2 * raw[1]));
    }
    for (std::size_t j = 0; j < p; ++j) {
      double sum = 0.0;
      for (std::size_t i = 0; i < nrows; ++i) sum += x[i * p + j];
      mean[j] = sum / static_cast<double>(nrows);
      double sum_sq = 0.0;
      for (std::size_t i = 0; i < nrows; ++i) {
        const double d = x[i * p + j] - mean[j];
        sum_sq += d * d;
      }
      sd[j] = std::sqrt(sum_sq / static_cast<double>(nrows - 1));
      if (way == by_hand) {
        for (std::size_t i = 0; i < nrows; ++i) x[i * p + j] -= mean[j];
      }
    }
    table.add_column("y", y);
    table.add_column("k", k);
    table.add_matrix("X", x, static_cast<std::int64_t>(rows), p_columns, lm::matrix_order::row_major);
    table.add_factor("f", f, {"a", "b"});
    table.add_column("w", w);
    table.add_column("z", z);
  }
};

inline lm::fit_options options() {
  lm::fit_options o;
  o.method = lm::fit_method::marginal_laplace;
  o.inner_tolerance = 1e-10;
  o.outer_tolerance = 1e-10;
  return o;
}

inline lm::plain_term mu_intercept(bool ml) {
  lm::plain_term t = lm::intercept_term();
  if (ml) t.role(lm::on_criterion);
  return t;
}

// Column index j is counted from zero (label X[j + 1]).
inline double slope(const lm::fitted_model& f, const std::string& equation, int j,
                    const std::string& column = "estimate") {
  return coefficient(f, equation, "X[" + std::to_string(j + 1) + "]", column);
}

inline double constant_of(const lm::fitted_model& f, const std::string& equation,
                       const std::string& column = "estimate") {
  return coefficient(f, equation, "intercept", column);
}

inline void check_close_or_nan(const std::string& what, double a, double b, double bound) {
  if (std::isnan(b)) {
    CAPTURE(what);
    CHECK(std::isnan(a));
  } else {
    check_close(what, a, b, bound);
  }
}

inline void check_same(const lm::fitted_model& f, const lm::fitted_model& f0, const std::string& equation,
                       double shift, double bound, const labels& constant_labels = {"intercept"}) {
  REQUIRE(f0.certificate().state == lm::certificate_state::converged);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  check_close(equation + ": criterion", f.criterion().value, f0.criterion().value, bound);
  check_close(equation + ": conditional log-likelihood", f.conditional_log_likelihood(), f0.conditional_log_likelihood(),
              bound);

  const lm::result_table& h = f.hyper_table();
  const lm::result_table& h0 = f0.hyper_table();
  REQUIRE(h.row_count() == h0.row_count());
  for (std::size_t i = 0; i < h0.row_count(); ++i) {
    check_close(equation + ": hyper " + h0.text("name")[i], h.numbers("estimate")[i], h0.numbers("estimate")[i], bound);
  }

  double sum_slopes = 0.0;
  for (int j = 0; j < p_columns; ++j) {
    const double b0 = slope(f0, equation, j);
    sum_slopes += b0;
    check_close(equation + ": slope " + std::to_string(j + 1), slope(f, equation, j), b0, bound);
    check_close_or_nan(equation + ": slope error " + std::to_string(j + 1), slope(f, equation, j, "standard_error"),
                       slope(f0, equation, j, "standard_error"), bound);
  }

  const lm::result_table df = f.degrees_of_freedom_table();
  const lm::result_table df0 = f0.degrees_of_freedom_table();
  REQUIRE(df.row_count() == df0.row_count());
  for (std::size_t i = 0; i < df0.row_count(); ++i) {
    check_close_or_nan(equation + ": df " + df0.text("term")[i], df.numbers("degrees_of_freedom")[i],
                       df0.numbers("degrees_of_freedom")[i], bound);
    check_close_or_nan(equation + ": corrected df " + df0.text("term")[i],
                       df.numbers("corrected_degrees_of_freedom")[i], df0.numbers("corrected_degrees_of_freedom")[i],
                       bound);
  }

  for (const std::string& label : constant_labels) {
    check_close(equation + ": " + label, coefficient(f, equation, label),
                coefficient(f0, equation, label) - shift * sum_slopes, bound);
  }
}

}  // namespace centered_test
