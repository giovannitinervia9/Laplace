// Model selection by the marginal criterion with a lasso penalty when the curvature H is singular
// (more columns than rows, or two equal columns): convergence, consistent integral and correction
// columns, the singular_curvature certificate event, and save/load preservation of events.

#include <laplace/model/save_fit.hpp>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <string>

#include "selection_common.hpp"

using namespace selection_test;

namespace {

struct singular_data {
  numbers y, X;
  lm::data_table table;

  singular_data(int n, int p, bool equal = false) {
    X.resize(static_cast<std::size_t>(n) * p);
    y.resize(n);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < p; ++j) {
        const int col = equal ? 0 : j;
        X[static_cast<std::size_t>(i) * p + j] = std::sin(1.3 * i + 0.7 * (col + 1) * (col + 1) + 0.11 * i * (col + 1));
      }
      const double x0 = X[static_cast<std::size_t>(i) * p + 0];
      const double x1 = X[static_cast<std::size_t>(i) * p + 1];
      y[i] = 1.0 + x0 - 0.8 * x1 + 0.5 * std::cos(2.9 * i * i);
    }
    table.add_column("y", y);
    table.add_matrix("X", X, n, p, lm::matrix_order::row_major);
  }
};

const lm::certificate_event* find_event(const lm::fitted_model& f, const std::string& name) {
  const lm::certificate_event* found = nullptr;
  int count = 0;
  for (const lm::certificate_event& e : f.certificate().events)
    if (e.name == name) {
      found = &e;
      ++count;
    }
  CHECK(count <= 1);
  return found;
}

}  // namespace

TEST_CASE("selection singular: more columns than rows") {
  const singular_data d(50, 60);
  const lm::model_description m = penalized_model(
      lm::named_distrib("gaussian1"), lm::lasso_law({.lambda = lm::candidate_values({20.0, 8.0, 4.0, 2.0})}));
  lm::fit_options o;
  o.selection = lm::marginal_criterion_rule();

  const lm::fitted_model f = lm::fit(m, d.table, o);
  const lm::result_table& t = f.selection_table();
  REQUIRE(t.row_count() == 4);
  const std::string correction0 = t.text("kink_correction")[0];
  for (std::size_t i = 0; i < t.row_count(); ++i) {
    CAPTURE(i);
    CHECK(t.text("state")[i] == "converged");
    CHECK(t.text("kink_integral")[i] == "expectation_propagation");
    CHECK(t.text("kink_correction")[i] == correction0);
  }
  const lm::certificate_event* ev = find_event(f, "singular_curvature");
  REQUIRE(ev != nullptr);  // 50 rows and 60 columns: X'X is singular at every rate
  CHECK(ev->kind == lm::certificate_event_kind::inexact_integral);
  CHECK(ev->count > 0);
  CHECK(f.certificate().state == lm::certificate_state::converged);

  const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto file = std::filesystem::temp_directory_path() / ("laplace_selection_singular_" + std::to_string(ticks));
  lm::save_fitted_model(f, file);
  const lm::fitted_model again = lm::load_fitted_model(file);
  std::filesystem::remove(file);

  REQUIRE(again.certificate().events.size() == f.certificate().events.size());
  for (std::size_t k = 0; k < f.certificate().events.size(); ++k) {
    CHECK(again.certificate().events[k].name == f.certificate().events[k].name);
    CHECK(again.certificate().events[k].text == f.certificate().events[k].text);
  }
}

TEST_CASE("selection singular: two equal columns") {
  const singular_data d(40, 2, true);
  const lm::model_description m = penalized_model(
      lm::named_distrib("gaussian1"), lm::lasso_law({.lambda = lm::candidate_values({30.0, 3.0})}));
  lm::fit_options o;
  o.selection = lm::marginal_criterion_rule();

  const lm::fitted_model f = lm::fit(m, d.table, o);
  const lm::result_table& t = f.selection_table();
  REQUIRE(t.row_count() == 2);
  for (std::size_t i = 0; i < t.row_count(); ++i) {
    CAPTURE(i);
    CHECK(t.text("kink_integral")[i] == "expectation_propagation");
  }
  const lm::certificate_event* ev = find_event(f, "singular_curvature");
  REQUIRE(ev != nullptr);
  CHECK(ev->kind == lm::certificate_event_kind::inexact_integral);
  CHECK(ev->count > 0);
  MESSAGE("two equal columns: singular_curvature count=", ev->count, " text=\"", ev->text, "\"");
}
