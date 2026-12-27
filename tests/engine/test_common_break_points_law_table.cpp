// Search for common break-points on the table of operations per law against the distribution list.

#include <laplace/engine/law_operations.hpp>

#include "censored_fit.hpp"
#include "common_break_point_models.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using namespace common_bp_test;

template <class List>
le::common_break_points check_table_equals_list(const le::common_break_point_problem& problem) {
  constexpr double rounding = 1e-7;
  const le::common_break_points on_list = le::find_common_break_points<List>(problem);

  le::common_break_point_problem carried = problem;
  const auto base_build = problem.build;
  carried.build = [base_build](const le::row_model_spec& s) {
    le::row_model m = base_build(s);
    le::attach_law(m, le::law_operations_on<List>());
    return m;
  };
  const le::common_break_points on_table =
      le::find_common_break_points<le::law_table>(carried, le::common_break_point_options<le::law_table>{});

  CHECK(on_table.status == on_list.status);
  CHECK(on_table.trial_by_scan == on_list.trial_by_scan);
  CHECK(on_table.scans == on_list.scans);

  REQUIRE(on_table.place.size() == on_list.place.size());
  REQUIRE(on_table.share.size() == on_list.share.size());
  for (std::size_t t = 0; t < on_list.place.size(); ++t) {
    REQUIRE(on_table.place[t].size() == on_list.place[t].size());
    REQUIRE(on_table.share[t].size() == on_list.share[t].size());
    for (std::size_t k = 0; k < on_list.place[t].size(); ++k) {
      CHECK(std::abs(on_table.place[t][k] - on_list.place[t][k]) <= rounding);
      CHECK(std::abs(on_table.share[t][k] - on_list.share[t][k]) <= rounding);
    }
  }

  REQUIRE(on_table.x.size() == on_list.x.size());
  for (std::size_t j = 0; j < on_list.x.size(); ++j) {
    CHECK(std::abs(on_table.x[j] - on_list.x[j]) <= rounding);
  }

  REQUIRE(on_table.hyperparameter.size() == on_list.hyperparameter.size());
  for (std::size_t a = 0; a < on_list.hyperparameter.size(); ++a) {
    CHECK(std::abs(on_table.hyperparameter[a] - on_list.hyperparameter[a]) <= rounding);
  }

  CHECK(std::abs(on_table.objective - on_list.objective) <= 1e-9 * (1.0 + std::abs(on_list.objective)));
  if (problem.marginal) {
    CHECK(std::abs(on_table.criterion - on_list.criterion) <= 1e-9 * (1.0 + std::abs(on_list.criterion)));
  }

  return on_table;
}

}  // namespace

TEST_CASE("common break-points law table: Gaussian and Poisson") {
  const ref_data d = load_data();
  const auto cases = all_cases();
  for (int idx : {0, 2, 7}) {
    CAPTURE(idx);
    const built_problem bp = make_reference_problem(d, cases[static_cast<std::size_t>(idx)]);
    const le::common_break_points on_table = check_table_equals_list<bp_distribs>(bp.problem);
    CHECK(on_table.status == le::common_break_point_status::converged);
    CHECK(on_table.scans > 0);
    CHECK(on_table.trial_by_scan);
  }
}

TEST_CASE("common break-points law table: a censored law, whose scan takes the observed information") {
  le::row_model_spec spec = censored_fit_test::censored_spec(censored_fit_test::WEIBULL, 1200, 0, 31u);
  const std::vector<double> z = spec.design[1].value;
  for (std::size_t i = 0; i < spec.y.size(); ++i) {
    const double scale = std::exp(2.0 * std::max(z[i], 0.0));
    if (std::isfinite(spec.y[i])) spec.y[i] *= scale;
    if (std::isfinite(spec.data_column[0][i])) spec.data_column[0][i] *= scale;
  }

  REQUIRE(spec.design.size() == 4);
  const std::vector<double> one(spec.y.size(), 1.0);
  spec.design.push_back(le::design_column(0, one, 4));
  spec.design.push_back(le::design_column(0, one, 5));
  spec.n_global = 6;

  le::common_break_point_problem problem;
  problem.spec = std::move(spec);
  le::common_break_point_term term;
  term.kind = le::break_point_kind::slope;
  term.z = z;
  term.change = {{{4}, {}, 5}};
  problem.terms = {std::move(term)};
  problem.start = {0.5, 0.6, 0.3, 0.4, 0.0, 0.0};
  problem.marginal = false;
  problem.build = [](const le::row_model_spec& s) { return le::build_row_model(s, 2); };

  using censored_list = le::distrib_list<censored_fit_test::cens_weibull>;
  const le::common_break_points on_table = check_table_equals_list<censored_list>(problem);
  CHECK(on_table.status == le::common_break_point_status::converged);
  CHECK(on_table.trial_by_scan);
  CHECK(on_table.scans > 0);
  REQUIRE(on_table.place.size() == 1);
  REQUIRE(on_table.place[0].size() == 1);
  CHECK(std::abs(on_table.place[0][0]) < 0.2);
  REQUIRE(on_table.x.size() == 6);
  CHECK(on_table.x[4] > 1.0);
  CHECK(on_table.x[4] < 3.0);

  const le::row_model_spec spec_rows = le::with_row_effects(problem.spec, 0);
  le::row_model model_rows = le::build_row_model(spec_rows, 2);
  le::attach_law(model_rows, le::law_operations_on<censored_list>());
  CHECK_THROWS_AS(le::row_derivatives_of_predictor<censored_list>(model_rows, problem.start,
                                                                  le::row_quantity::expected_information),
                  std::invalid_argument);
  CHECK_THROWS_AS(le::row_derivatives_of_predictor<le::law_table>(model_rows, problem.start,
                                                                  le::row_quantity::expected_information),
                  std::invalid_argument);
  CHECK_NOTHROW(le::row_derivatives_of_predictor<censored_list>(model_rows, problem.start,
                                                                le::row_quantity::observed_information));
  CHECK_NOTHROW(le::row_derivatives_of_predictor<le::law_table>(model_rows, problem.start,
                                                                le::row_quantity::observed_information));
}
