// Post-fit operations for a centered ridge in sigma: prediction, linear combinations, Wald intervals, saving and loading,
// refitting from start_from(), profile and likelihood-ratio intervals, and simulation.
#include "centered_columns_common.hpp"
#include "save_common.hpp"

#include <laplace/model/confidence_intervals.hpp>
#include <laplace/model/profile.hpp>
#include <laplace/model/save_fit.hpp>

#include <chrono>
#include <filesystem>
#include <system_error>

using namespace centered_test;

namespace {

constexpr int n_rows = 150;
constexpr int n_new = 10;
constexpr double normal_975 = 1.959963984540054;

constexpr double predict_bound = 1e-13;
constexpr double linear_combination_bound = 1e-13;
constexpr double wald_bound = 1e-13;
constexpr double refit_bound = 1e-13;
constexpr double simulate_bound = 1e-13;

lm::model_description ridge_in_sigma(const numbers& sd) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = mu_intercept(false);
  m.parameter("sigma") =
      lm::intercept_term() + lm::penalized_term("X", lm::ridge_law(), {.weights = sd, .centered = true});
  return m;
}

struct new_row_data {
  numbers x;
  lm::data_table table;

  new_row_data(const new_row_data&) = delete;
  new_row_data& operator=(const new_row_data&) = delete;

  explicit new_row_data(double shift) : x(static_cast<std::size_t>(n_new * p_columns)) {
    et::rng r(204);
    for (double& v : x) v = r.norm() + shift;
    table.add_matrix("X", x, n_new, p_columns, lm::matrix_order::row_major);
  }
};

struct temp_dir {
  std::filesystem::path path;

  temp_dir() {
    static int counter = 0;
    const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
    path = std::filesystem::temp_directory_path() /
           ("laplace_centered_save_test_" + std::to_string(ticks) + "_" + std::to_string(++counter));
    std::filesystem::create_directories(path);
  }
  ~temp_dir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
  temp_dir(const temp_dir&) = delete;
  temp_dir& operator=(const temp_dir&) = delete;
};

}  // namespace

TEST_CASE("centered columns after fit: prediction on new rows, fitted data and an empty sparse matrix") {
  const shifted_data d0(n_rows, 0.0, as_given);
  const shifted_data d50(n_rows, 50.0, as_given);
  const lm::fitted_model f0 = lm::fit(ridge_in_sigma(d0.sd), d0.table, options());
  const lm::fitted_model f50 = lm::fit(ridge_in_sigma(d50.sd), d50.table, options());
  REQUIRE(f0.certificate().state == lm::certificate_state::converged);
  REQUIRE(f50.certificate().state == lm::certificate_state::converged);

  const new_row_data nr0(0.0);
  const new_row_data nr50(50.0);
  const lm::prediction_request req{.quantities = {lm::predicted_parameters()}, .standard_errors = true};
  const lm::result_table p0 = f0.predict(nr0.table, req);
  const lm::result_table p50 = f50.predict(nr50.table, req);
  REQUIRE(p0.row_count() == static_cast<std::size_t>(n_new));
  REQUIRE(p50.row_count() == static_cast<std::size_t>(n_new));
  for (std::size_t i = 0; i < static_cast<std::size_t>(n_new); ++i) {
    check_close("mu", p50.numbers("mu")[i], p0.numbers("mu")[i], predict_bound);
    check_close("sigma", p50.numbers("sigma")[i], p0.numbers("sigma")[i], predict_bound);
    check_close("mu standard error", p50.numbers("mu.standard_error")[i], p0.numbers("mu.standard_error")[i],
                predict_bound);
    check_close("sigma standard error", p50.numbers("sigma.standard_error")[i], p0.numbers("sigma.standard_error")[i],
                predict_bound);
  }

  CHECK(f0.predict(d0.table).columns() == f0.fitted_value_table().columns());
  CHECK(f50.predict(d50.table).columns() == f50.fitted_value_table().columns());

  // Sparse X fitted with centered = true, predicted on a new sparse X with no stored entries.
  std::vector<std::int64_t> offsets{0}, indices;
  numbers values, sd_sparse(static_cast<std::size_t>(p_columns), 0.0);
  numbers x_half = d0.x;
  const auto nrows = static_cast<std::size_t>(n_rows);
  const auto p = static_cast<std::size_t>(p_columns);
  for (std::size_t i = 0; i < nrows; ++i) {
    for (std::size_t j = 0; j < p; ++j) {
      double& v = x_half[i * p + j];
      if (v < 0.0) {
        v = 0.0;
      } else if (v != 0.0) {
        indices.push_back(static_cast<std::int64_t>(j));
        values.push_back(v);
      }
    }
    offsets.push_back(static_cast<std::int64_t>(values.size()));
  }
  for (std::size_t j = 0; j < p; ++j) {
    double mean = 0.0;
    for (std::size_t i = 0; i < nrows; ++i) mean += x_half[i * p + j];
    mean /= static_cast<double>(nrows);
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < nrows; ++i) {
      const double diff = x_half[i * p + j] - mean;
      sum_sq += diff * diff;
    }
    sd_sparse[j] = std::sqrt(sum_sq / static_cast<double>(nrows - 1));
  }
  lm::data_table sparse_fit_table;
  sparse_fit_table.add_column("y", d0.y);
  sparse_fit_table.add_sparse_matrix("X",
                                     {lm::sparse_format::compressed_rows, n_rows, p_columns, offsets, indices, values});
  const lm::fitted_model f_sparse = lm::fit(ridge_in_sigma(sd_sparse), sparse_fit_table, options());
  REQUIRE(f_sparse.certificate().state == lm::certificate_state::converged);

  lm::data_table empty_sparse;
  empty_sparse.add_sparse_matrix(
      "X", {lm::sparse_format::compressed_rows, 3, p_columns, std::vector<std::int64_t>{0, 0, 0, 0},
            std::vector<std::int64_t>{}, numbers{}});
  const lm::result_table p_empty = f_sparse.predict(empty_sparse, req);
  REQUIRE(p_empty.row_count() == 3);
  const double expected_sigma = std::exp(constant_of(f_sparse, "sigma"));
  for (std::size_t i = 0; i < 3; ++i) {
    check_close("empty sparse sigma", p_empty.numbers("sigma")[i], expected_sigma, predict_bound);
    CHECK(p_empty.numbers("sigma.standard_error")[i] > 0.0);
  }
}

TEST_CASE("centered columns after fit: linear combinations recover the constant at shift 0") {
  const shifted_data d0(n_rows, 0.0, as_given);
  const shifted_data d50(n_rows, 50.0, as_given);
  const lm::fitted_model f0 = lm::fit(ridge_in_sigma(d0.sd), d0.table, options());
  const lm::fitted_model f50 = lm::fit(ridge_in_sigma(d50.sd), d50.table, options());
  REQUIRE(f0.certificate().state == lm::certificate_state::converged);
  REQUIRE(f50.certificate().state == lm::certificate_state::converged);

  std::vector<lm::weighted_coefficient> sum{{"sigma", "intercept", "intercept", 1.0}};
  for (int j = 0; j < p_columns; ++j) {
    sum.push_back({"sigma", "penalized(X)", "X[" + std::to_string(j + 1) + "]", 50.0});
  }
  const lm::combination_estimates got = f50.linear_combinations({sum});
  REQUIRE(got.estimates.row_count() == 1);
  REQUIRE(got.covariance.size() == 1);
  check_close("constant estimate", got.estimates.numbers("estimate")[0], constant_of(f0, "sigma"), linear_combination_bound);
  check_close("constant standard error", std::sqrt(got.covariance[0]), constant_of(f0, "sigma", "standard_error"),
              linear_combination_bound);
}

TEST_CASE("centered columns after fit: Wald interval of the constant") {
  const shifted_data d50(n_rows, 50.0, as_given);
  const lm::fitted_model f50 = lm::fit(ridge_in_sigma(d50.sd), d50.table, options());
  REQUIRE(f50.certificate().state == lm::certificate_state::converged);

  const lm::result_table ci = lm::confidence_intervals(f50);
  const std::size_t row = row_of(ci, {{"equation", "sigma"}, {"term", "intercept"}, {"name", "intercept"}});
  const double est = constant_of(f50, "sigma");
  const double se = constant_of(f50, "sigma", "standard_error");
  CHECK(ci.text("lower_state")[row] == "found");
  CHECK(ci.text("upper_state")[row] == "found");
  check_close("Wald lower", ci.numbers("lower")[row], est - normal_975 * se, wald_bound);
  check_close("Wald upper", ci.numbers("upper")[row], est + normal_975 * se, wald_bound);
}

TEST_CASE("centered columns after fit: save and load keep the tables and predictions") {
  const shifted_data d50(n_rows, 50.0, as_given);
  const lm::fitted_model f50 = lm::fit(ridge_in_sigma(d50.sd), d50.table, options());
  REQUIRE(f50.certificate().state == lm::certificate_state::converged);

  const temp_dir dir;
  const std::filesystem::path file = dir.path / "centered.fit";
  lm::save_fitted_model(f50, file);
  const lm::fitted_model loaded = lm::load_fitted_model(file);

  CHECK(save_test::same_table(f50.coefficient_table(), loaded.coefficient_table()));
  CHECK(save_test::same_table(f50.hyper_table(), loaded.hyper_table()));
  CHECK(save_test::same_table(f50.degrees_of_freedom_table(), loaded.degrees_of_freedom_table()));
  CHECK(save_test::same_table(f50.fitted_value_table(), loaded.fitted_value_table()));

  const new_row_data nr50(50.0);
  const lm::prediction_request req{.quantities = {lm::predicted_parameters()}, .standard_errors = true};
  CHECK(f50.predict(nr50.table, req).columns() == loaded.predict(nr50.table, req).columns());
}

TEST_CASE("centered columns after fit: refit from start_from converges in at most 3 outer iterations") {
  const shifted_data d50(n_rows, 50.0, as_given);
  const lm::fitted_model f50 = lm::fit(ridge_in_sigma(d50.sd), d50.table, options());
  REQUIRE(f50.certificate().state == lm::certificate_state::converged);

  lm::fit_options o = options();
  o.starts = lm::start_from(f50);
  const lm::fitted_model refit = lm::fit(ridge_in_sigma(d50.sd), d50.table, o);
  CHECK(refit.certificate().state == lm::certificate_state::converged);
  check_close("refit criterion", refit.criterion().value, f50.criterion().value, refit_bound);
  REQUIRE(refit.certificate().criterion_search.has_value());
  CHECK(refit.certificate().criterion_search->iterations <= 3);
}

TEST_CASE("centered columns after fit: profile and likelihood-ratio intervals refuse the constant and accept another coefficient") {
  const shifted_data d50(n_rows, 50.0, as_given);
  lm::model_description m = ridge_in_sigma(d50.sd);
  lm::plain_term z = lm::linear_term("z");
  z.role(lm::on_criterion);
  m.parameter("sigma") =
      lm::intercept_term() + z + lm::penalized_term("X", lm::ridge_law(), {.weights = d50.sd, .centered = true});
  const lm::fitted_model f50 = lm::fit(m, d50.table, options());
  REQUIRE(f50.certificate().state == lm::certificate_state::converged);

  const lm::fitted_quantity c_sigma{"sigma", "intercept", "intercept"};
  const lm::model_error prof_err = error_of([&] { (void)lm::profile(f50, d50.table, c_sigma); });
  const lm::model_error lrt_err =
      error_of([&] { (void)lm::confidence_intervals(f50, d50.table, {c_sigma}, {.statistic = lm::lrt_statistic{}}); });
  CHECK(prof_err.code() == code::not_applicable);
  CHECK(lrt_err.code() == code::not_applicable);
  CHECK(prof_err.sentence() == lrt_err.sentence());
  CHECK(prof_err.sentence().find("subtracts the means of the columns") != std::string::npos);
  CHECK(prof_err.remedy().find("standardize = FALSE") != std::string::npos);
  CHECK(lrt_err.remedy().find("standardize = FALSE") != std::string::npos);

  const lm::fitted_quantity slope_z{"sigma", "linear(z)", "z"};
  const lm::fitted_profile prof = lm::profile(f50, d50.table, slope_z, {.points = 3});
  CHECK(prof.points.row_count() >= 3);
  CHECK(prof.interval.text("lower_state")[0] == "found");
  CHECK(prof.interval.text("upper_state")[0] == "found");
}

TEST_CASE("centered columns after fit: simulate matches at shifts 0 and 50") {
  const shifted_data d0(n_rows, 0.0, as_given);
  const shifted_data d50(n_rows, 50.0, as_given);
  const lm::fitted_model f0 = lm::fit(ridge_in_sigma(d0.sd), d0.table, options());
  const lm::fitted_model f50 = lm::fit(ridge_in_sigma(d50.sd), d50.table, options());
  REQUIRE(f0.certificate().state == lm::certificate_state::converged);
  REQUIRE(f50.certificate().state == lm::certificate_state::converged);

  const lm::result_table s0 = f0.simulate(d0.table, 2, 17);
  const lm::result_table s50 = f50.simulate(d50.table, 2, 17);
  REQUIRE(s0.row_count() == static_cast<std::size_t>(n_rows));
  REQUIRE(s50.row_count() == static_cast<std::size_t>(n_rows));
  for (const std::string col : {"draw[1]", "draw[2]"}) {
    for (std::size_t i = 0; i < static_cast<std::size_t>(n_rows); ++i) {
      check_close(col, s50.numbers(col)[i], s0.numbers(col)[i], simulate_bound);
    }
  }
}
